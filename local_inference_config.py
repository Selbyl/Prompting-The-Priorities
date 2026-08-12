"""Configuration loading and validation for local Ray inference.

The configuration deliberately accepts model directories rather than model hub
identifiers or URLs.  This keeps model provisioning outside the application and
makes accidental network fallbacks impossible.
"""

from __future__ import annotations

import ipaddress
import json
import os
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

CONFIG_ENV_VAR = "PROMPTING_PRIORITIES_CONFIG"
DEFAULT_CONFIG_PATH = Path("configs/local.json")
SUPPORTED_BACKENDS = {"transformers", "fake"}
SUPPORTED_DTYPES = {"auto", "float16", "bfloat16", "float32"}


class ConfigurationError(ValueError):
    """Raised when the local inference configuration is unsafe or invalid."""


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigurationError(f"{field} must be a JSON object")
    return value


def _positive_int(value: Any, field: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"{field} must be an integer")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        raise ConfigurationError(f"{field} must be at least {minimum}")
    return value


def _non_negative_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ConfigurationError(f"{field} must be a non-negative number")
    return float(value)


def _local_path(value: Any, field: str, base_directory: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{field} must be a non-empty local path")
    if "://" in value:
        raise ConfigurationError(f"{field} must be a local path, not a URL")

    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_directory / path
    return path.resolve()


def _validate_ray_address(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError("ray.address must be a non-empty string")
    address = value.strip()
    if address in {"local", "auto"}:
        return address
    if "://" in address:
        raise ConfigurationError(
            "ray.address must identify a directly connected private cluster, not a URL"
        )

    if address.startswith("["):
        closing_bracket = address.find("]")
        if closing_bracket < 0 or not address[closing_bracket + 1 :].startswith(":"):
            raise ConfigurationError(
                "ray.address must use a literal private IP address and port"
            )
        host = address[1:closing_bracket]
        port = address[closing_bracket + 2 :]
    else:
        host, separator, port = address.rpartition(":")
        if not separator or not host or ":" in host:
            raise ConfigurationError(
                "ray.address must use a literal private IP address and port"
            )

    try:
        parsed_port = int(port)
    except ValueError as exc:
        raise ConfigurationError("ray.address port must be an integer") from exc
    if not 1 <= parsed_port <= 65535:
        raise ConfigurationError("ray.address port must be between 1 and 65535")

    try:
        parsed = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ConfigurationError(
            "ray.address must use a literal private IP address; DNS hostnames "
            "are not accepted"
        ) from exc
    if not (parsed.is_private or parsed.is_loopback or parsed.is_link_local):
        raise ConfigurationError(
            "ray.address must use a private, loopback, or link-local address"
        )
    return address


@dataclass(frozen=True)
class ModelConfig:
    id: str
    path: Path
    cutoff_date: str
    context_window: int
    backend: str = "transformers"
    dtype: str = "auto"
    replicas: int = 1
    num_cpus: float = 1.0
    num_gpus: float = 1.0
    revision: str = "local"

    def experiment_metadata(self) -> dict[str, Any]:
        return {
            "name": self.id,
            "cutoff_date": self.cutoff_date,
            "context_window": self.context_window,
        }

    def runtime_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["path"] = str(self.path)
        return data


@dataclass(frozen=True)
class RaySettings:
    address: str = "local"
    namespace: str = "prompting-priorities"
    batch_size: int = 1
    max_batch_retries: int = 1
    actor_max_restarts: int = 1
    local_num_cpus: int | None = None
    local_num_gpus: int | None = None
    shutdown_on_finish: bool = True


@dataclass(frozen=True)
class GenerationSettings:
    do_sample: bool = True
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.7
    max_new_tokens: int = 160
    base_seed: int = 42

    def runtime_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StorageSettings:
    ray_subdirectory: str = "ray_local"
    fsync_each_result: bool = False


@dataclass(frozen=True)
class LocalInferenceConfig:
    models: tuple[ModelConfig, ...]
    ray: RaySettings
    generation: GenerationSettings
    storage: StorageSettings
    source_path: Path

    def experiment_models(self) -> list[dict[str, Any]]:
        return [model.experiment_metadata() for model in self.models]

    def model_by_id(self) -> dict[str, ModelConfig]:
        return {model.id: model for model in self.models}

    def manifest_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "configuration_file": str(self.source_path),
            "models": [model.runtime_dict() for model in self.models],
            "ray": asdict(self.ray),
            "generation": asdict(self.generation),
            "storage": asdict(self.storage),
            "privacy": {
                "ray_usage_stats_requested_enabled": False,
                "hugging_face_hub_offline": True,
                "hugging_face_telemetry_enabled": False,
                "remote_inference_fallback": False,
            },
        }


def _parse_model(
    raw: Any,
    index: int,
    base_directory: Path,
    validate_model_paths: bool,
) -> ModelConfig:
    data = _mapping(raw, f"models[{index}]")
    model_id = data.get("id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ConfigurationError(f"models[{index}].id must be a non-empty string")

    path = _local_path(data.get("path"), f"models[{index}].path", base_directory)
    if validate_model_paths and not path.is_dir():
        raise ConfigurationError(
            f"models[{index}].path does not exist or is not a directory: {path}"
        )

    cutoff_date = data.get("cutoff_date")
    if not isinstance(cutoff_date, str):
        raise ConfigurationError(f"models[{index}].cutoff_date must use YYYY-MM-DD")
    try:
        date.fromisoformat(cutoff_date)
    except ValueError as exc:
        raise ConfigurationError(
            f"models[{index}].cutoff_date must use YYYY-MM-DD"
        ) from exc

    backend = data.get("backend", "transformers")
    if backend not in SUPPORTED_BACKENDS:
        raise ConfigurationError(
            f"models[{index}].backend must be one of {sorted(SUPPORTED_BACKENDS)}"
        )
    dtype = data.get("dtype", "auto")
    if dtype not in SUPPORTED_DTYPES:
        raise ConfigurationError(
            f"models[{index}].dtype must be one of {sorted(SUPPORTED_DTYPES)}"
        )

    num_cpus = _non_negative_number(data.get("num_cpus", 1), f"models[{index}].num_cpus")
    if num_cpus == 0:
        raise ConfigurationError(f"models[{index}].num_cpus must be greater than zero")

    num_gpus = _non_negative_number(
        data.get("num_gpus", 1), f"models[{index}].num_gpus"
    )
    if num_gpus > 1:
        raise ConfigurationError(
            f"models[{index}].num_gpus cannot exceed 1; this backend does not "
            "implement tensor-parallel model loading"
        )

    revision = data.get("revision")
    if not isinstance(revision, str) or not revision.strip():
        raise ConfigurationError(
            f"models[{index}].revision must identify the local model snapshot"
        )

    return ModelConfig(
        id=model_id,
        path=path,
        cutoff_date=cutoff_date,
        context_window=_positive_int(
            data.get("context_window"), f"models[{index}].context_window"
        ),
        backend=backend,
        dtype=dtype,
        replicas=_positive_int(data.get("replicas", 1), f"models[{index}].replicas"),
        num_cpus=num_cpus,
        num_gpus=num_gpus,
        revision=revision,
    )


def load_local_inference_config(
    path: str | os.PathLike[str] | None = None,
    *,
    validate_model_paths: bool = True,
) -> LocalInferenceConfig:
    """Load a local-only Ray configuration from JSON.

    Relative model paths are resolved from the configuration file's directory.
    Production callers should retain ``validate_model_paths=True`` so a missing
    local model fails before Ray actors are scheduled.
    """

    selected = Path(path or os.getenv(CONFIG_ENV_VAR, DEFAULT_CONFIG_PATH)).expanduser()
    selected = selected.resolve()
    if not selected.is_file():
        raise ConfigurationError(
            f"Configuration file not found: {selected}. Copy "
            "configs/local.example.json to configs/local.json and edit it."
        )

    try:
        raw = json.loads(selected.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigurationError(f"Invalid JSON in {selected}: {exc}") from exc
    data = _mapping(raw, "configuration")

    raw_models = data.get("models")
    if not isinstance(raw_models, list) or not raw_models:
        raise ConfigurationError("models must be a non-empty JSON array")
    models = tuple(
        _parse_model(model, index, selected.parent, validate_model_paths)
        for index, model in enumerate(raw_models)
    )
    model_ids = [model.id for model in models]
    if len(model_ids) != len(set(model_ids)):
        raise ConfigurationError("Every configured model id must be unique")

    ray_data = _mapping(data.get("ray", {}), "ray")
    address = _validate_ray_address(ray_data.get("address", "local"))
    namespace = ray_data.get("namespace", "prompting-priorities")
    if not isinstance(namespace, str) or not namespace.strip():
        raise ConfigurationError("ray.namespace must be a non-empty string")

    local_num_cpus = ray_data.get("local_num_cpus")
    if local_num_cpus is not None:
        local_num_cpus = _positive_int(local_num_cpus, "ray.local_num_cpus")
    local_num_gpus = ray_data.get("local_num_gpus")
    if local_num_gpus is not None:
        local_num_gpus = _positive_int(
            local_num_gpus, "ray.local_num_gpus", allow_zero=True
        )

    ray_settings = RaySettings(
        address=address,
        namespace=namespace,
        batch_size=_positive_int(ray_data.get("batch_size", 1), "ray.batch_size"),
        max_batch_retries=_positive_int(
            ray_data.get("max_batch_retries", 1),
            "ray.max_batch_retries",
            allow_zero=True,
        ),
        actor_max_restarts=_positive_int(
            ray_data.get("actor_max_restarts", 1),
            "ray.actor_max_restarts",
            allow_zero=True,
        ),
        local_num_cpus=local_num_cpus,
        local_num_gpus=local_num_gpus,
        shutdown_on_finish=bool(ray_data.get("shutdown_on_finish", True)),
    )

    generation_data = _mapping(data.get("generation", {}), "generation")
    temperature = _non_negative_number(
        generation_data.get("temperature", 0.7), "generation.temperature"
    )
    top_p = _non_negative_number(
        generation_data.get("top_p", 0.7), "generation.top_p"
    )
    if top_p > 1:
        raise ConfigurationError("generation.top_p must be between 0 and 1")
    generation = GenerationSettings(
        do_sample=bool(generation_data.get("do_sample", True)),
        temperature=temperature,
        top_k=_positive_int(
            generation_data.get("top_k", 50), "generation.top_k", allow_zero=True
        ),
        top_p=top_p,
        max_new_tokens=_positive_int(
            generation_data.get("max_new_tokens", 160),
            "generation.max_new_tokens",
        ),
        base_seed=int(generation_data.get("base_seed", 42)),
    )

    storage_data = _mapping(data.get("storage", {}), "storage")
    subdirectory = storage_data.get("ray_subdirectory", "ray_local")
    if (
        not isinstance(subdirectory, str)
        or not subdirectory.strip()
        or Path(subdirectory).is_absolute()
        or ".." in Path(subdirectory).parts
    ):
        raise ConfigurationError(
            "storage.ray_subdirectory must be a safe relative directory"
        )
    storage = StorageSettings(
        ray_subdirectory=subdirectory,
        fsync_each_result=bool(storage_data.get("fsync_each_result", False)),
    )

    return LocalInferenceConfig(
        models=models,
        ray=ray_settings,
        generation=generation,
        storage=storage,
        source_path=selected,
    )
