"""Ray-distributed inference using only locally provisioned model files.

Ray owns task scheduling and a dedicated recorder actor owns the telemetry
database.  No provider API or remote model-hub fallback exists in this module.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sqlite3
import subprocess
import sys
import time
import uuid
from collections import deque
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from local_inference_config import LocalInferenceConfig, ModelConfig

SUPPORTED_PYTHON_VERSIONS = {(3, 11), (3, 12)}
PROVENANCE_PACKAGES = (
    "ray",
    "transformers",
    "torch",
    "pandas",
    "numpy",
    "ssvc",
    "termcolor",
    "pytz",
    "scikit-learn",
    "scipy",
    "bokeh",
    "matplotlib",
    "seaborn",
    "adjustText",
)
ACTOR_READY_TIMEOUT_SECONDS = 300

LOCAL_ONLY_ENVIRONMENT = {
    "RAY_USAGE_STATS_ENABLED": "0",
    "HF_HUB_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "WANDB_DISABLED": "true",
}

UNKNOWN_DECISION = {
    "Exploitation": "unknown",
    "Automatable": "unknown",
    "Technical_Impact": "unknown",
    "Mission_Wellbeing": "unknown",
}

ALLOWED_DECISIONS = {
    "Exploitation": {"none", "poc", "active", "unknown"},
    "Automatable": {"yes", "no", "unknown"},
    "Technical_Impact": {"partial", "total", "unknown"},
    "Mission_Wellbeing": {"low", "medium", "high", "unknown"},
}


def enforce_local_only_environment() -> None:
    """Disable outbound usage reporting and model-hub access in this process."""

    for name, value in LOCAL_ONLY_ENVIRONMENT.items():
        os.environ[name] = value


enforce_local_only_environment()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def telemetry_event_id(
    run_id: str,
    query_id: str,
    event: str,
    attempt: int,
    status: str,
) -> str:
    """Identify a logical telemetry event deterministically across retries."""

    identity = {
        "run_id": run_id,
        "query_id": query_id,
        "event": event,
        "attempt": attempt,
        "status": status,
    }
    return _sha256_text(
        json.dumps(identity, sort_keys=True, separators=(",", ":"))
    )


def stable_query_id(
    record: dict[str, Any],
    *,
    model: dict[str, Any] | None = None,
    generation: dict[str, Any] | None = None,
) -> str:
    """Create a stable identifier for retry deduplication and resumption."""

    identity = {
        "cve_id": str(record.get("cve_id", "")),
        "model": str(record.get("llm", "")),
        "prompt_technique": str(record.get("prompt", "")),
        "scenario": str(record.get("scenario_system_role_risk", "")),
        "trial": str(record.get("trial_number", "")),
        "system_prompt": str(record.get("system_role_prompt", "")),
        "user_prompt": str(record.get("user_role_prompt", "")),
        "model_deployment": model or {},
        "generation": generation or {},
    }
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return _sha256_text(canonical)


def stable_seed(base_seed: int, query_id: str) -> int:
    return (base_seed + int(query_id[:16], 16)) % (2**31 - 1)


def normalize_ssvc_response(text: str) -> tuple[str, str | None]:
    """Return canonical SSVC JSON or the all-unknown fallback.

    A local model may surround its object with Markdown or commentary.  The
    first decodable JSON object is accepted, but all four fields and their enum
    values are then validated strictly.
    """

    fallback = json.dumps(UNKNOWN_DECISION, separators=(",", ":"))
    if not isinstance(text, str) or not text.strip():
        return fallback, "empty response"

    decoder = json.JSONDecoder()
    parsed: Any = None
    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        for position, character in enumerate(stripped):
            if character != "{":
                continue
            try:
                parsed, _ = decoder.raw_decode(stripped[position:])
                break
            except json.JSONDecodeError:
                continue

    if not isinstance(parsed, dict):
        return fallback, "response did not contain a JSON object"

    normalized: dict[str, str] = {}
    for field, allowed in ALLOWED_DECISIONS.items():
        value = parsed.get(field)
        if not isinstance(value, str):
            return fallback, f"missing or non-string field: {field}"
        value = value.strip().lower()
        if value not in allowed:
            return fallback, f"invalid {field} value: {value}"
        normalized[field] = value

    return json.dumps(normalized, separators=(",", ":")), None


class FakeBackend:
    """Deterministic backend used by the offline Ray test suite."""

    def __init__(self, model: dict[str, Any]):
        self.model = model
        # The validated application configuration cannot set this private key.
        # Tests inject it through a ModelConfig subclass to exercise retries.
        self._failures_remaining = int(
            model.get("_test_failures_before_success", 0)
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        generation: dict[str, Any],
        seed: int,
    ) -> dict[str, Any]:
        if self._failures_remaining > 0:
            self._failures_remaining -= 1
            raise RuntimeError("Injected fake backend generation failure")

        choices = (
            {
                "Exploitation": "none",
                "Automatable": "no",
                "Technical_Impact": "partial",
                "Mission_Wellbeing": "low",
            },
            {
                "Exploitation": "poc",
                "Automatable": "yes",
                "Technical_Impact": "partial",
                "Mission_Wellbeing": "medium",
            },
            {
                "Exploitation": "active",
                "Automatable": "yes",
                "Technical_Impact": "total",
                "Mission_Wellbeing": "high",
            },
        )
        content = json.dumps(choices[seed % len(choices)], separators=(",", ":"))
        prompt_tokens = len((system_prompt + " " + user_prompt).split())
        completion_tokens = len(content.split())
        return {
            "generated_text": content,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }


class TransformersBackend:
    """Hugging Face Transformers backend with network access disabled."""

    def __init__(self, model: dict[str, Any]):
        enforce_local_only_environment()

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_config = model
        model_path = Path(model["path"])
        if not model_path.is_dir():
            raise FileNotFoundError(f"Local model directory not found: {model_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            local_files_only=True,
            trust_remote_code=False,
        )
        if self.tokenizer.chat_template is None:
            raise ValueError(
                f"Model {model['id']} has no tokenizer chat template; one is required "
                "to preserve the system and user roles"
            )
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is None:
                raise ValueError(f"Model {model['id']} has neither pad nor EOS token")
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_arguments: dict[str, Any] = {
            "local_files_only": True,
            "trust_remote_code": False,
            "torch_dtype": "auto",
        }
        dtype = model.get("dtype", "auto")
        if dtype != "auto":
            load_arguments["torch_dtype"] = getattr(torch, dtype)

        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            **load_arguments,
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        generation: dict[str, Any],
        seed: int,
    ) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = self.tokenizer(
            rendered,
            return_tensors="pt",
            add_special_tokens=False,
        )
        encoded = {name: tensor.to(self.device) for name, tensor in encoded.items()}
        prompt_tokens = int(encoded["input_ids"].shape[-1])
        max_new_tokens = int(generation["max_new_tokens"])
        context_window = int(self.model_config["context_window"])
        if prompt_tokens + max_new_tokens > context_window:
            raise ValueError(
                f"Prompt requires {prompt_tokens + max_new_tokens} tokens but model "
                f"{self.model_config['id']} is configured for {context_window}. "
                "Evidence is not truncated automatically."
            )

        self.torch.manual_seed(seed)
        if self.device == "cuda":
            self.torch.cuda.manual_seed_all(seed)
        generation_arguments: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": bool(generation["do_sample"]),
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if generation_arguments["do_sample"]:
            generation_arguments.update(
                temperature=float(generation["temperature"]),
                top_k=int(generation["top_k"]),
                top_p=float(generation["top_p"]),
            )

        with self.torch.inference_mode():
            generated = self.model.generate(**encoded, **generation_arguments)
        completion = generated[0, prompt_tokens:]
        content = self.tokenizer.decode(completion, skip_special_tokens=True).strip()
        return {
            "generated_text": content,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": int(completion.shape[-1]),
        }


def _runtime_context() -> dict[str, str]:
    context = {
        "hostname": platform.node(),
        "visible_devices": os.getenv("CUDA_VISIBLE_DEVICES", ""),
        "node_id": "",
        "actor_id": "",
        "task_id": "",
    }
    import ray

    runtime = ray.get_runtime_context()
    context.update(
        node_id=str(runtime.get_node_id()),
        actor_id=str(runtime.get_actor_id()),
        task_id=str(runtime.get_task_id()),
    )
    return context


def _raw_response_envelope(
    model_id: str,
    content: str,
    original_text: str,
    prompt_tokens: int,
    completion_tokens: int,
    status: str,
    error_message: str | None,
) -> str:
    return json.dumps(
        {
            "model": model_id,
            "provider": "local-ray",
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "local_inference": {
                "status": status,
                "validation_error": error_message,
                "generated_text": original_text,
            },
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _failed_result(
    record: dict[str, Any],
    model_id: str,
    run_id: str,
    attempt: int,
    error: BaseException,
) -> dict[str, Any]:
    content = json.dumps(UNKNOWN_DECISION, separators=(",", ":"))
    message = str(error)[:1000]
    now = utc_now()
    event = "inference_completed"
    status = "error"
    raw = _raw_response_envelope(
        model_id,
        content,
        "",
        0,
        0,
        "error",
        message,
    )
    telemetry = {
        "schema_version": 1,
        "event_id": telemetry_event_id(
            run_id,
            record["query_id"],
            event,
            attempt,
            status,
        ),
        "event": event,
        "run_id": run_id,
        "query_id": record["query_id"],
        "model_id": model_id,
        "attempt": attempt,
        "status": status,
        "started_at_utc": now,
        "finished_at_utc": now,
        "duration_ms": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "error_type": type(error).__name__,
        "error_message": message,
        "prompt_sha256": _sha256_text(
            str(record.get("system_role_prompt", ""))
            + "\n"
            + str(record.get("user_role_prompt", ""))
        ),
        "response_sha256": _sha256_text(content),
        **_runtime_context(),
    }
    return {
        "query_id": record["query_id"],
        "row_position": record["row_position"],
        "llm_response": content,
        "llm_raw_response": raw,
        "status": "error",
        "model_id": model_id,
        "attempt": attempt,
        "telemetry": telemetry,
    }


class LocalModelWorker:
    """Persistent Ray actor implementation; one instance owns one loaded model."""

    def __init__(
        self,
        model: dict[str, Any],
        generation: dict[str, Any],
        run_id: str,
    ):
        enforce_local_only_environment()
        self.model_config = model
        self.generation = generation
        self.run_id = run_id
        backend_name = model.get("backend", "transformers")
        if backend_name == "fake":
            self.backend = FakeBackend(model)
        elif backend_name == "transformers":
            self.backend = TransformersBackend(model)
        else:
            raise ValueError(f"Unsupported local backend: {backend_name}")

    def ready(self) -> dict[str, Any]:
        """Confirm that this actor loaded its locally provisioned model."""

        return {
            "model_id": self.model_config["id"],
            "backend": self.model_config.get("backend", "transformers"),
            "runtime_provenance": _runtime_provenance(),
            **_runtime_context(),
        }

    def infer_batch(
        self,
        records: list[dict[str, Any]],
        attempt: int,
    ) -> list[dict[str, Any]]:
        batch_id = str(uuid.uuid4())
        batch_size = len(records)
        results: list[dict[str, Any]] = []

        for record in records:
            started_at = utc_now()
            started = time.perf_counter()
            query_id = record["query_id"]
            seed = stable_seed(int(self.generation["base_seed"]), query_id)
            try:
                generated = self.backend.generate(
                    str(record.get("system_role_prompt", "")),
                    str(record.get("user_role_prompt", "")),
                    self.generation,
                    seed,
                )
                original_text = str(generated["generated_text"])
                content, validation_error = normalize_ssvc_response(original_text)
                prompt_tokens = int(generated["prompt_tokens"])
                completion_tokens = int(generated["completion_tokens"])
                status = "ok" if validation_error is None else "invalid_response"
                error_type = "ResponseValidationError" if validation_error else None
                error_message = validation_error
                raw = _raw_response_envelope(
                    self.model_config["id"],
                    content,
                    original_text,
                    prompt_tokens,
                    completion_tokens,
                    status,
                    error_message,
                )
            except Exception as error:  # noqa: BLE001 - model failures become telemetry
                results.append(
                    _failed_result(
                        record,
                        self.model_config["id"],
                        self.run_id,
                        attempt,
                        error,
                    )
                )
                continue

            duration_ms = round((time.perf_counter() - started) * 1000, 3)
            telemetry = {
                "schema_version": 1,
                "event_id": telemetry_event_id(
                    self.run_id,
                    query_id,
                    "inference_completed",
                    attempt,
                    status,
                ),
                "event": "inference_completed",
                "run_id": self.run_id,
                "query_id": query_id,
                "model_id": self.model_config["id"],
                "model_revision": self.model_config.get("revision", "local"),
                "batch_id": batch_id,
                "batch_size": batch_size,
                "attempt": attempt,
                "seed": seed,
                "status": status,
                "started_at_utc": started_at,
                "finished_at_utc": utc_now(),
                "duration_ms": duration_ms,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "tokens_per_second": round(
                    completion_tokens / (duration_ms / 1000), 3
                )
                if duration_ms > 0
                else None,
                "generation": self.generation,
                "error_type": error_type,
                "error_message": error_message,
                "prompt_sha256": _sha256_text(
                    str(record.get("system_role_prompt", ""))
                    + "\n"
                    + str(record.get("user_role_prompt", ""))
                ),
                "response_sha256": _sha256_text(content),
                **_runtime_context(),
            }
            results.append(
                {
                    "query_id": query_id,
                    "row_position": record["row_position"],
                    "llm_response": content,
                    "llm_raw_response": raw,
                    "status": status,
                    "model_id": self.model_config["id"],
                    "attempt": attempt,
                    "telemetry": telemetry,
                }
            )

        return results


class LocalTelemetryRecorder:
    """Single-writer Ray actor implementation for durable local telemetry."""

    def __init__(self, run_directory: str, run_id: str, fsync_each_result: bool):
        self.run_directory = Path(run_directory)
        self.run_directory.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.fsync_each_result = fsync_each_result
        self.database_path = self.run_directory / "telemetry.sqlite3"
        self.connection = sqlite3.connect(self.database_path)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS responses (
                query_id TEXT PRIMARY KEY,
                row_position INTEGER NOT NULL,
                model_id TEXT NOT NULL,
                status TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                llm_response TEXT NOT NULL,
                llm_raw_response TEXT NOT NULL,
                result_json TEXT NOT NULL,
                recorded_at_utc TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS telemetry (
                event_id TEXT PRIMARY KEY,
                query_id TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                status TEXT NOT NULL,
                event_json TEXT NOT NULL,
                recorded_at_utc TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS telemetry_query_id
                ON telemetry(query_id);
            """
        )
        self.connection.commit()

    def write_manifest(self, manifest: dict[str, Any]) -> str:
        path = self.run_directory / "run_manifest.json"
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing.get("run_id") != manifest.get("run_id"):
                raise ValueError(
                    "Run ID changed. Reuse the original run ID or choose a new "
                    "output directory."
                )
            if existing.get("configuration_digest") != manifest.get(
                "configuration_digest"
            ):
                raise ValueError(
                    "Run configuration changed. Use a new run ID/output directory "
                    "instead of mixing experiment configurations."
                )
            if existing.get("provenance_digest") != manifest.get(
                "provenance_digest"
            ):
                raise ValueError(
                    "Run provenance changed. Use a new run ID/output directory "
                    "instead of mixing source or runtime environments."
                )
            return str(path)
        response_count = self.connection.execute(
            "SELECT COUNT(*) FROM responses"
        ).fetchone()[0]
        telemetry_count = self.connection.execute(
            "SELECT COUNT(*) FROM telemetry"
        ).fetchone()[0]
        if response_count or telemetry_count:
            raise ValueError(
                "Run manifest is missing but the telemetry database is not empty. "
                "Use a new output directory; existing results cannot be safely "
                "adopted without their provenance."
            )
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
        return str(path)

    def completed_results(self) -> dict[str, dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT query_id, result_json FROM responses"
        ).fetchall()
        return {query_id: json.loads(result_json) for query_id, result_json in rows}

    def record_event(self, event: dict[str, Any]) -> bool:
        cursor = self.connection.execute(
            """
            INSERT OR IGNORE INTO telemetry
                (event_id, query_id, attempt, status, event_json, recorded_at_utc)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                event["event_id"],
                event["query_id"],
                int(event.get("attempt", 0)),
                event.get("status", "unknown"),
                json.dumps(event, ensure_ascii=False, separators=(",", ":")),
                utc_now(),
            ),
        )
        self.connection.commit()
        return cursor.rowcount == 1

    def record_result(self, result: dict[str, Any]) -> bool:
        persisted = {key: value for key, value in result.items() if key != "telemetry"}
        telemetry = result["telemetry"]
        try:
            self.connection.execute("BEGIN IMMEDIATE")
            cursor = self.connection.execute(
                """
                INSERT OR IGNORE INTO responses
                    (query_id, row_position, model_id, status, attempt,
                     llm_response, llm_raw_response, result_json, recorded_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result["query_id"],
                    int(result["row_position"]),
                    result["model_id"],
                    result["status"],
                    int(result["attempt"]),
                    result["llm_response"],
                    result["llm_raw_response"],
                    json.dumps(persisted, ensure_ascii=False, separators=(",", ":")),
                    utc_now(),
                ),
            )
            if cursor.rowcount == 1:
                self.connection.execute(
                    """
                    INSERT INTO telemetry
                        (event_id, query_id, attempt, status, event_json, recorded_at_utc)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        telemetry["event_id"],
                        telemetry["query_id"],
                        int(telemetry.get("attempt", 0)),
                        telemetry.get("status", "unknown"),
                        json.dumps(
                            telemetry,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                        utc_now(),
                    ),
                )
            self.connection.commit()
            if self.fsync_each_result:
                self.connection.execute("PRAGMA wal_checkpoint(FULL)")
            return cursor.rowcount == 1
        except Exception:
            self.connection.rollback()
            raise

    def summary(self) -> dict[str, Any]:
        response_count = self.connection.execute(
            "SELECT COUNT(*) FROM responses"
        ).fetchone()[0]
        status_counts = dict(
            self.connection.execute(
                "SELECT status, COUNT(*) FROM responses GROUP BY status"
            ).fetchall()
        )
        return {
            "run_id": self.run_id,
            "database_path": str(self.database_path),
            "response_count": response_count,
            "status_counts": status_counts,
        }

    def close(self) -> None:
        self.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self.connection.close()


def _run_git(arguments: list[str]) -> bytes:
    """Run a read-only Git command against the source checkout."""

    return subprocess.run(
        ["git", *arguments],
        cwd=Path(__file__).resolve().parent,
        check=True,
        capture_output=True,
        timeout=10,
    ).stdout


def _git_provenance() -> dict[str, Any]:
    """Return stable source provenance without recording working-tree contents."""

    try:
        commit = _run_git(["rev-parse", "HEAD"]).decode("ascii").strip()
        status = _run_git(
            ["status", "--porcelain=v1", "--untracked-files=all", "-z"]
        )
        diff = _run_git(["diff", "--binary", "HEAD", "--"])
        untracked = _run_git(["ls-files", "--others", "--exclude-standard", "-z"])

        fingerprint = hashlib.sha256()
        fingerprint.update(status)
        fingerprint.update(b"\0tracked-diff\0")
        fingerprint.update(diff)
        checkout = Path(__file__).resolve().parent
        for relative_bytes in sorted(filter(None, untracked.split(b"\0"))):
            relative = relative_bytes.decode("utf-8", errors="surrogateescape")
            candidate = (checkout / relative).resolve()
            try:
                candidate.relative_to(checkout)
                contents = candidate.read_bytes()
            except (OSError, ValueError):
                contents = b"<unreadable>"
            fingerprint.update(b"\0untracked\0")
            fingerprint.update(relative_bytes)
            fingerprint.update(b"\0")
            fingerprint.update(hashlib.sha256(contents).digest())

        return {
            "commit": commit,
            "dirty": bool(status),
            "working_tree_sha256": fingerprint.hexdigest(),
        }
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            "Git provenance could not be established for this checkout. Run from "
            "an intact Git worktree before recording experiment results."
        ) from exc


def _runtime_provenance() -> dict[str, Any]:
    dependencies: dict[str, str | None] = {}
    for package in PROVENANCE_PACKAGES:
        try:
            dependencies[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            dependencies[package] = None
    return {
        "python_implementation": platform.python_implementation(),
        "python_version": platform.python_version(),
        "dependencies": dependencies,
    }


def _chunks(values: list[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    for position in range(0, len(values), size):
        yield values[position : position + size]


def _configuration_identity(config: LocalInferenceConfig) -> dict[str, Any]:
    """Return every persisted setting that can affect scheduling or results."""

    return {
        "models": [model.runtime_dict() for model in config.models],
        "ray": {
            "address": config.ray.address,
            "namespace": config.ray.namespace,
            "batch_size": config.ray.batch_size,
            "max_batch_retries": config.ray.max_batch_retries,
            "actor_max_restarts": config.ray.actor_max_restarts,
            "local_num_cpus": config.ray.local_num_cpus,
            "local_num_gpus": config.ray.local_num_gpus,
            "shutdown_on_finish": config.ray.shutdown_on_finish,
        },
        "generation": config.generation.runtime_dict(),
        "storage": {
            "ray_subdirectory": config.storage.ray_subdirectory,
            "fsync_each_result": config.storage.fsync_each_result,
        },
    }


def _configuration_digest(config: LocalInferenceConfig) -> str:
    return _sha256_text(
        json.dumps(
            _configuration_identity(config),
            sort_keys=True,
            separators=(",", ":"),
        )
    )


def _apply_result(frame: pd.DataFrame, row_position: int, result: dict[str, Any]) -> None:
    frame.at[row_position, "ray-query-id"] = result["query_id"]
    frame.at[row_position, "ray-run-id"] = result["telemetry"]["run_id"] if "telemetry" in result else ""
    frame.at[row_position, "ray-status"] = result["status"]
    frame.at[row_position, "llm-response"] = result["llm_response"]
    frame.at[row_position, "llm-raw-response"] = result["llm_raw_response"]
    frame.at[row_position, "llm-query-processed"] = 1


def _initialize_ray(config: LocalInferenceConfig):
    if sys.version_info[:2] not in SUPPORTED_PYTHON_VERSIONS:
        raise RuntimeError(
            "Python 3.11 or 3.12 is required for the supported Ray and SSVC "
            "dependency set."
        )

    try:
        import ray
    except ImportError as exc:
        raise RuntimeError(
            "Ray is not installed. Use Python 3.11-3.12 and install requirements.txt."
        ) from exc

    if ray.is_initialized():
        raise RuntimeError(
            "Ray is already initialized in this Python process. Start the pipeline "
            "from a fresh process so its private-cluster address and local-only "
            "runtime environment can be enforced."
        )

    if config.ray.address == "auto" and os.getenv("RAY_ADDRESS"):
        raise RuntimeError(
            "RAY_ADDRESS is set while ray.address is 'auto'. Unset RAY_ADDRESS or "
            "put the intended private cluster address directly in configs/local.json."
        )

    project_directory = str(Path(__file__).resolve().parent)
    init_arguments: dict[str, Any] = {
        "address": config.ray.address,
        "namespace": config.ray.namespace,
        "runtime_env": {
            "env_vars": LOCAL_ONLY_ENVIRONMENT,
            "working_dir": project_directory,
        },
        "logging_level": "INFO",
    }
    if config.ray.address == "local":
        init_arguments["include_dashboard"] = False
        if config.ray.local_num_cpus is not None:
            init_arguments["num_cpus"] = config.ray.local_num_cpus
        if config.ray.local_num_gpus is not None:
            init_arguments["num_gpus"] = config.ray.local_num_gpus
    ray.init(**init_arguments)
    return ray, True


def _validate_cluster_capacity(ray: Any, model: ModelConfig) -> None:
    resources = ray.cluster_resources()
    required_cpus = model.num_cpus * model.replicas
    required_gpus = model.num_gpus * model.replicas
    if resources.get("CPU", 0) < required_cpus:
        raise RuntimeError(
            f"Model {model.id} needs {required_cpus} Ray CPUs for its replicas; "
            f"cluster reports {resources.get('CPU', 0)}"
        )
    if resources.get("GPU", 0) < required_gpus:
        raise RuntimeError(
            f"Model {model.id} needs {required_gpus} Ray GPUs for its replicas; "
            f"cluster reports {resources.get('GPU', 0)}"
        )

    available_slots = 0
    for node in ray.nodes():
        if not node.get("Alive", False):
            continue
        node_resources = node.get("Resources", {})
        cpu_slots = int(
            float(node_resources.get("CPU", 0)) / model.num_cpus + 1e-9
        )
        if model.num_gpus > 0:
            gpu_slots = int(
                float(node_resources.get("GPU", 0)) / model.num_gpus + 1e-9
            )
            node_slots = min(cpu_slots, gpu_slots)
        else:
            node_slots = cpu_slots
        available_slots += node_slots

    if available_slots < model.replicas:
        raise RuntimeError(
            f"Model {model.id} needs {model.replicas} actor slots with "
            f"{model.num_cpus} CPU and {model.num_gpus} GPU each, but the live "
            f"Ray nodes can place only {available_slots}. Resources must coexist "
            "on the same node for each actor."
        )


def _wait_for_actors_ready(ray: Any, actors: list[Any], model_id: str) -> None:
    references = [actor.ready.remote() for actor in actors]
    ready, pending = ray.wait(
        references,
        num_returns=len(references),
        timeout=ACTOR_READY_TIMEOUT_SECONDS,
    )
    if pending:
        raise RuntimeError(
            f"Ray actors for model {model_id} did not become ready within "
            f"{ACTOR_READY_TIMEOUT_SECONDS} seconds. Check per-node resources "
            "and local model files."
        )
    reports = ray.get(ready)
    driver_runtime = _runtime_provenance()
    mismatches = [
        report
        for report in reports
        if report.get("runtime_provenance") != driver_runtime
    ]
    if mismatches:
        nodes = sorted(
            {
                str(report.get("hostname") or report.get("node_id") or "unknown")
                for report in mismatches
            }
        )
        raise RuntimeError(
            f"Ray worker runtime mismatch for model {model_id} on: "
            f"{', '.join(nodes)}. Install the same Python and dependency versions "
            "on every worker before inference."
        )


def _driver_failure_event(
    record: dict[str, Any],
    model_id: str,
    run_id: str,
    attempt: int,
    error: BaseException,
    *,
    terminal: bool = False,
) -> dict[str, Any]:
    message = str(error)[:1000]
    event = "batch_attempt_failed"
    status = "failed" if terminal else "retrying"
    return {
        "schema_version": 1,
        "event_id": telemetry_event_id(
            run_id,
            record["query_id"],
            event,
            attempt,
            status,
        ),
        "event": event,
        "run_id": run_id,
        "query_id": record["query_id"],
        "model_id": model_id,
        "attempt": attempt,
        "status": status,
        "terminal": terminal,
        "recorded_at_utc": utc_now(),
        "error_type": type(error).__name__,
        "error_message": message,
        "prompt_sha256": _sha256_text(
            str(record.get("system_role_prompt", ""))
            + "\n"
            + str(record.get("user_role_prompt", ""))
        ),
    }


def Step_5_1_Run_LLM_Queries(
    frame: pd.DataFrame,
    output_directory: str | os.PathLike[str],
    config: LocalInferenceConfig,
) -> pd.DataFrame:
    """Run unprocessed query rows across bounded Ray actor pools.

    Models are processed one at a time so replicas of one large model can use
    the cluster without pinning every configured model in GPU memory at once.
    One batch per actor is in flight, which bounds Ray object-store pressure.
    """

    required_columns = {
        "llm",
        "system_role_prompt",
        "user_role_prompt",
        "llm-query-processed",
    }
    missing = sorted(required_columns - set(frame.columns))
    if missing:
        raise ValueError(f"Step 5 input is missing columns: {', '.join(missing)}")

    result_frame = frame.copy().reset_index(drop=True)
    for column in (
        "ray-query-id",
        "ray-run-id",
        "ray-status",
        "llm-response",
        "llm-raw-response",
    ):
        if column not in result_frame:
            result_frame[column] = ""

    run_id = os.getenv("PROMPTING_PRIORITIES_RUN_ID") or Path(output_directory).name
    run_directory = (
        Path(output_directory).resolve() / config.storage.ray_subdirectory
    )
    run_directory.mkdir(parents=True, exist_ok=True)

    ray, started_here = _initialize_ray(config)
    recorder = None
    try:
        RecorderActor = ray.remote(num_cpus=0)(LocalTelemetryRecorder)
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        node_id = ray.get_runtime_context().get_node_id()
        if not node_id:
            raise RuntimeError("Ray did not report the driver's node ID")
        recorder_options: dict[str, Any] = {
            "scheduling_strategy": NodeAffinitySchedulingStrategy(
                node_id=node_id,
                soft=False,
            )
        }
        recorder = RecorderActor.options(**recorder_options).remote(
            str(run_directory),
            run_id,
            config.storage.fsync_each_result,
        )

        manifest = config.manifest_dict()
        manifest["configuration_digest"] = _configuration_digest(config)
        provenance = {
            "source": _git_provenance(),
            "runtime": _runtime_provenance(),
        }
        manifest.update(
            run_id=run_id,
            provenance=provenance,
            provenance_digest=_sha256_text(
                json.dumps(provenance, sort_keys=True, separators=(",", ":"))
            ),
            cluster_resources=ray.cluster_resources(),
        )
        ray.get(recorder.write_manifest.remote(manifest))
        completed = ray.get(recorder.completed_results.remote())

        model_by_id = config.model_by_id()
        records_by_model: dict[str, list[dict[str, Any]]] = {
            model.id: [] for model in config.models
        }
        for row_position, row in result_frame.iterrows():
            record = row.to_dict()
            model_id = str(record["llm"])
            if model_id not in model_by_id:
                raise ValueError(f"Query references unconfigured local model: {model_id}")
            query_id = stable_query_id(
                record,
                model=model_by_id[model_id].runtime_dict(),
                generation=config.generation.runtime_dict(),
            )
            result_frame.at[row_position, "ray-query-id"] = query_id
            if query_id in completed:
                persisted = completed[query_id]
                persisted["telemetry"] = {"run_id": run_id}
                _apply_result(result_frame, row_position, persisted)
                continue
            if int(record.get("llm-query-processed", 0)) == 1:
                continue

            record["query_id"] = query_id
            record["row_position"] = row_position
            records_by_model[model_id].append(record)

        WorkerActor = ray.remote(
            max_restarts=config.ray.actor_max_restarts,
            max_task_retries=0,
        )(LocalModelWorker)

        for model in config.models:
            records = records_by_model[model.id]
            if not records:
                continue
            _validate_cluster_capacity(ray, model)
            actors = [
                WorkerActor.options(
                    num_cpus=model.num_cpus,
                    num_gpus=model.num_gpus,
                ).remote(
                    model.runtime_dict(),
                    config.generation.runtime_dict(),
                    run_id,
                )
                for _ in range(model.replicas)
            ]
            try:
                # Fail before submitting a large experiment if a worker cannot load
                # its local tokenizer or model weights.
                _wait_for_actors_ready(ray, actors, model.id)
                batches = deque(_chunks(records, config.ray.batch_size))
                pending: dict[Any, tuple[Any, list[dict[str, Any]], int]] = {}

                def submit(
                    actor: Any,
                    batch: list[dict[str, Any]],
                    attempt: int,
                    pending_batches: dict[
                        Any, tuple[Any, list[dict[str, Any]], int]
                    ] = pending,
                ) -> None:
                    reference = actor.infer_batch.remote(batch, attempt)
                    pending_batches[reference] = (actor, batch, attempt)

                for actor in actors:
                    if batches:
                        submit(actor, batches.popleft(), 1)

                while pending:
                    ready, _ = ray.wait(list(pending), num_returns=1)
                    reference = ready[0]
                    actor, batch, attempt = pending.pop(reference)
                    try:
                        results = ray.get(reference)
                    except ray.exceptions.RayError as error:
                        can_retry = attempt <= config.ray.max_batch_retries
                        failure_events = [
                            _driver_failure_event(
                                record,
                                model.id,
                                run_id,
                                attempt,
                                error,
                                terminal=not can_retry,
                            )
                            for record in batch
                        ]
                        ray.get(
                            [
                                recorder.record_event.remote(event)
                                for event in failure_events
                            ]
                        )
                        if can_retry:
                            submit(actor, batch, attempt + 1)
                            continue
                        raise RuntimeError(
                            f"Ray actor for model {model.id} failed after "
                            f"{attempt} attempts; the model run stopped without "
                            "marking that batch as processed."
                        ) from error

                    records_by_query_id = {
                        record["query_id"]: record for record in batch
                    }
                    results_by_query_id: dict[str, dict[str, Any]] = {}
                    for result in results:
                        query_id = str(result.get("query_id", ""))
                        if (
                            query_id not in records_by_query_id
                            or query_id in results_by_query_id
                        ):
                            raise RuntimeError(
                                f"Ray actor for model {model.id} returned an "
                                "unexpected or duplicate query result."
                            )
                        results_by_query_id[query_id] = result
                    if set(results_by_query_id) != set(records_by_query_id):
                        raise RuntimeError(
                            f"Ray actor for model {model.id} returned an incomplete "
                            "batch; no missing query was marked as processed."
                        )

                    terminal_results: list[dict[str, Any]] = []
                    retry_records: list[dict[str, Any]] = []
                    retry_events: list[dict[str, Any]] = []
                    for query_id, result in results_by_query_id.items():
                        if (
                            result["status"] == "error"
                            and attempt <= config.ray.max_batch_retries
                        ):
                            retry_records.append(records_by_query_id[query_id])
                            retry_event_name = "inference_attempt_failed"
                            retry_status = "retrying"
                            retry_events.append(
                                {
                                    **result["telemetry"],
                                    "event_id": telemetry_event_id(
                                        run_id,
                                        query_id,
                                        retry_event_name,
                                        attempt,
                                        retry_status,
                                    ),
                                    "event": retry_event_name,
                                    "status": retry_status,
                                    "terminal": False,
                                }
                            )
                        else:
                            terminal_results.append(result)

                    if retry_events:
                        ray.get(
                            [
                                recorder.record_event.remote(event)
                                for event in retry_events
                            ]
                        )
                    if terminal_results:
                        ray.get(
                            [
                                recorder.record_result.remote(result)
                                for result in terminal_results
                            ]
                        )
                        for result in terminal_results:
                            _apply_result(
                                result_frame,
                                int(result["row_position"]),
                                result,
                            )

                    if retry_records:
                        submit(actor, retry_records, attempt + 1)
                    elif batches:
                        submit(actor, batches.popleft(), 1)
            finally:
                for actor in actors:
                    ray.kill(actor, no_restart=True)

        output_path = Path(output_directory) / "Step_5_1_Run_LLM_Queries.tsv"
        temporary_path = output_path.with_suffix(".tsv.tmp")
        result_frame.to_csv(
            temporary_path,
            sep="\t",
            index=False,
            encoding="utf-8",
        )
        os.replace(temporary_path, output_path)
        summary = ray.get(recorder.summary.remote())
        print(f"Ray inference telemetry: {summary['database_path']}")
        print(f"Ray inference status counts: {summary['status_counts']}")
        ray.get(recorder.close.remote())
        ray.kill(recorder, no_restart=True)
        recorder = None
        return result_frame
    finally:
        if recorder is not None:
            try:
                ray.get(recorder.close.remote())
            except Exception:  # noqa: BLE001,S110 - preserve original run failure
                pass
            try:
                ray.kill(recorder, no_restart=True)
            except Exception:  # noqa: BLE001,S110 - Ray may already be stopping
                pass
        if started_here and config.ray.shutdown_on_finish:
            ray.shutdown()
