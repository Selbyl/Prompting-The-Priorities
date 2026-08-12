from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from local_inference_config import (
    GenerationSettings,
    LocalInferenceConfig,
    ModelConfig,
    RaySettings,
    StorageSettings,
)
from ray_local_inference import (
    LOCAL_ONLY_ENVIRONMENT,
    FakeBackend,
    LocalTelemetryRecorder,
    Step_5_1_Run_LLM_Queries,
    TransformersBackend,
    _configuration_digest,
    _driver_failure_event,
    _git_provenance,
    _initialize_ray,
    _runtime_provenance,
    _validate_cluster_capacity,
    _wait_for_actors_ready,
    normalize_ssvc_response,
    stable_query_id,
    telemetry_event_id,
)


class FailingFakeModelConfig(ModelConfig):
    """Inject a transient fake-backend failure without a production config key."""

    def runtime_dict(self) -> dict[str, object]:
        runtime = super().runtime_dict()
        runtime["_test_failures_before_success"] = 1
        return runtime


class ResponseAndTelemetryTests(unittest.TestCase):
    def test_normalizes_valid_json_embedded_in_text(self) -> None:
        content, error = normalize_ssvc_response(
            "Result: {\"Exploitation\":\"active\",\"Automatable\":\"yes\","
            "\"Technical_Impact\":\"total\",\"Mission_Wellbeing\":\"high\"}"
        )
        self.assertIsNone(error)
        self.assertEqual(json.loads(content)["Exploitation"], "active")

    def test_invalid_enum_fails_closed(self) -> None:
        content, error = normalize_ssvc_response(
            json.dumps(
                {
                    "Exploitation": "maybe",
                    "Automatable": "yes",
                    "Technical_Impact": "total",
                    "Mission_Wellbeing": "high",
                }
            )
        )
        self.assertIn("invalid Exploitation", error)
        self.assertEqual(set(json.loads(content).values()), {"unknown"})

    def test_query_id_is_stable_and_prompt_sensitive(self) -> None:
        record = {
            "cve_id": "CVE-2024-0001",
            "llm": "local-test",
            "prompt": "zero_shot",
            "scenario_system_role_risk": "low",
            "trial_number": 0,
            "system_role_prompt": "system",
            "user_role_prompt": "user",
        }
        original = stable_query_id(record)
        self.assertEqual(original, stable_query_id(dict(record)))
        record["user_role_prompt"] = "changed"
        self.assertNotEqual(original, stable_query_id(record))

    def test_query_id_includes_model_revision_and_generation(self) -> None:
        record = {"llm": "local-test", "system_role_prompt": "s", "user_role_prompt": "u"}
        first = stable_query_id(
            record,
            model={"id": "local-test", "revision": "one"},
            generation={"temperature": 0.7},
        )
        revised = stable_query_id(
            record,
            model={"id": "local-test", "revision": "two"},
            generation={"temperature": 0.7},
        )
        resampled = stable_query_id(
            record,
            model={"id": "local-test", "revision": "one"},
            generation={"temperature": 0.2},
        )
        self.assertNotEqual(first, revised)
        self.assertNotEqual(first, resampled)

    def test_fake_backend_is_deterministic(self) -> None:
        backend = FakeBackend({"id": "local-test"})
        first = backend.generate("system", "user", {}, 123)
        second = backend.generate("system", "user", {}, 123)
        self.assertEqual(first, second)

    def test_recorder_deduplicates_final_result(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            recorder = LocalTelemetryRecorder(temporary, "run-1", False)
            result = {
                "query_id": "query-1",
                "row_position": 0,
                "model_id": "local-test",
                "status": "ok",
                "attempt": 1,
                "llm_response": "{}",
                "llm_raw_response": "{}",
                "telemetry": {
                    "event_id": "event-1",
                    "query_id": "query-1",
                    "attempt": 1,
                    "status": "ok",
                },
            }
            self.assertTrue(recorder.record_result(result))
            duplicate = dict(result)
            duplicate["telemetry"] = dict(result["telemetry"], event_id="event-2")
            self.assertFalse(recorder.record_result(duplicate))
            summary = recorder.summary()
            self.assertEqual(summary["response_count"], 1)
            recorder.close()

    def test_recorder_rejects_configuration_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            recorder = LocalTelemetryRecorder(temporary, "run-1", False)
            recorder.write_manifest({"configuration_digest": "one"})
            recorder.write_manifest({"configuration_digest": "one"})
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                recorder.write_manifest({"configuration_digest": "two"})
            recorder.close()

    def test_recorder_rejects_run_id_and_provenance_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            recorder = LocalTelemetryRecorder(temporary, "run-1", False)
            manifest = {
                "run_id": "run-1",
                "configuration_digest": "config-one",
                "provenance_digest": "provenance-one",
            }
            recorder.write_manifest(manifest)
            with self.assertRaisesRegex(ValueError, "Run ID changed"):
                recorder.write_manifest({**manifest, "run_id": "run-2"})
            with self.assertRaisesRegex(ValueError, "provenance changed"):
                recorder.write_manifest(
                    {**manifest, "provenance_digest": "provenance-two"}
                )
            recorder.close()

    def test_recorder_rejects_nonempty_database_without_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            recorder = LocalTelemetryRecorder(temporary, "run-1", False)
            event = {
                "event_id": "event-1",
                "query_id": "query-1",
                "attempt": 1,
                "status": "retrying",
            }
            recorder.record_event(event)
            with self.assertRaisesRegex(ValueError, "manifest is missing"):
                recorder.write_manifest(
                    {
                        "run_id": "run-1",
                        "configuration_digest": "config-one",
                        "provenance_digest": "provenance-one",
                    }
                )
            recorder.close()

    def test_provenance_includes_source_and_dependency_versions(self) -> None:
        source = _git_provenance()
        runtime = _runtime_provenance()
        self.assertEqual(
            set(source),
            {"commit", "dirty", "working_tree_sha256"},
        )
        self.assertIn("python_version", runtime)
        self.assertIn("ray", runtime["dependencies"])
        self.assertIn("ssvc", runtime["dependencies"])

    def test_logical_telemetry_event_ids_are_deterministic(self) -> None:
        first = telemetry_event_id(
            "run-1",
            "query-1",
            "inference_attempt_failed",
            1,
            "retrying",
        )
        self.assertEqual(
            first,
            telemetry_event_id(
                "run-1",
                "query-1",
                "inference_attempt_failed",
                1,
                "retrying",
            ),
        )
        self.assertNotEqual(
            first,
            telemetry_event_id(
                "run-1",
                "query-1",
                "inference_completed",
                1,
                "retrying",
            ),
        )
        record = {
            "query_id": "query-1",
            "system_role_prompt": "system",
            "user_role_prompt": "user",
        }
        event_one = _driver_failure_event(
            record,
            "model-1",
            "run-1",
            1,
            RuntimeError("first"),
        )
        event_two = _driver_failure_event(
            record,
            "model-1",
            "run-1",
            1,
            RuntimeError("second"),
        )
        self.assertEqual(event_one["event_id"], event_two["event_id"])

    def test_capacity_requires_per_node_actor_fit(self) -> None:
        fake_ray = MagicMock()
        fake_ray.cluster_resources.return_value = {"CPU": 8, "GPU": 2}
        fake_ray.nodes.return_value = [
            {"Alive": True, "Resources": {"CPU": 8}},
            {"Alive": True, "Resources": {"GPU": 2}},
        ]
        model = ModelConfig(
            id="local-test",
            path=Path("model"),
            cutoff_date="2024-01-01",
            context_window=4096,
            backend="fake",
            replicas=1,
            num_cpus=1,
            num_gpus=1,
        )
        with self.assertRaisesRegex(RuntimeError, "same node"):
            _validate_cluster_capacity(fake_ray, model)

    def test_configuration_digest_includes_retry_and_restart_settings(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            model_path = Path(temporary)
            model = ModelConfig(
                id="local-test",
                path=model_path,
                cutoff_date="2024-01-01",
                context_window=4096,
                backend="fake",
                num_gpus=0,
            )

            def config(ray_settings: RaySettings) -> LocalInferenceConfig:
                return LocalInferenceConfig(
                    models=(model,),
                    ray=ray_settings,
                    generation=GenerationSettings(),
                    storage=StorageSettings(),
                    source_path=model_path / "config.json",
                )

            baseline = RaySettings(max_batch_retries=1, actor_max_restarts=1)
            retries_changed = RaySettings(
                max_batch_retries=2,
                actor_max_restarts=1,
            )
            restarts_changed = RaySettings(
                max_batch_retries=1,
                actor_max_restarts=2,
            )
            digest = _configuration_digest(config(baseline))
            self.assertNotEqual(
                digest,
                _configuration_digest(config(retries_changed)),
            )
            self.assertNotEqual(
                digest,
                _configuration_digest(config(restarts_changed)),
            )

    def test_actor_readiness_rejects_worker_runtime_mismatch(self) -> None:
        reference = object()
        actor = MagicMock()
        actor.ready.remote.return_value = reference
        fake_ray = MagicMock()
        fake_ray.wait.return_value = ([reference], [])
        worker_runtime = _runtime_provenance()
        worker_runtime = {
            **worker_runtime,
            "python_version": "0.0.0",
        }
        fake_ray.get.return_value = [
            {
                "hostname": "worker-one",
                "runtime_provenance": worker_runtime,
            }
        ]
        with self.assertRaisesRegex(RuntimeError, "runtime mismatch"):
            _wait_for_actors_ready(fake_ray, [actor], "local-test")

    def test_transformers_auto_dtype_is_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            model_path = Path(temporary)
            tokenizer = MagicMock()
            tokenizer.chat_template = "{{ messages }}"
            tokenizer.pad_token_id = 0
            tokenizer.eos_token_id = 1
            model = MagicMock()

            torch_module = types.ModuleType("torch")
            torch_module.cuda = MagicMock()
            torch_module.cuda.is_available.return_value = False
            transformers_module = types.ModuleType("transformers")
            transformers_module.AutoTokenizer = MagicMock()
            transformers_module.AutoTokenizer.from_pretrained.return_value = tokenizer
            transformers_module.AutoModelForCausalLM = MagicMock()
            transformers_module.AutoModelForCausalLM.from_pretrained.return_value = model

            with patch.dict(
                sys.modules,
                {"torch": torch_module, "transformers": transformers_module},
            ):
                TransformersBackend(
                    {
                        "id": "local-test",
                        "path": str(model_path),
                        "dtype": "auto",
                    }
                )

            _, keyword_arguments = (
                transformers_module.AutoModelForCausalLM.from_pretrained.call_args
            )
            self.assertEqual(keyword_arguments["torch_dtype"], "auto")

    def test_local_only_environment_is_enforced(self) -> None:
        for name, expected in LOCAL_ONLY_ENVIRONMENT.items():
            self.assertEqual(os.environ.get(name), expected)


try:
    import ray
except ImportError:
    ray = None


@unittest.skipIf(ray is None, "Ray is not installed")
class RayIntegrationTests(unittest.TestCase):
    def _config(self, model_path: Path) -> LocalInferenceConfig:
        return LocalInferenceConfig(
            models=(
                ModelConfig(
                    id="local-test",
                    path=model_path,
                    cutoff_date="2024-01-01",
                    context_window=4096,
                    backend="fake",
                    replicas=2,
                    num_cpus=1,
                    num_gpus=0,
                ),
            ),
            ray=RaySettings(
                address="local",
                batch_size=2,
                max_batch_retries=1,
                actor_max_restarts=1,
                local_num_cpus=2,
                local_num_gpus=0,
                shutdown_on_finish=True,
            ),
            generation=GenerationSettings(base_seed=42),
            storage=StorageSettings(ray_subdirectory="ray_local"),
            source_path=model_path / "test-config.json",
        )

    def _frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "cve_id": f"CVE-2024-{index:04d}",
                    "llm": "local-test",
                    "prompt": "zero_shot",
                    "scenario_system_role_risk": "low",
                    "trial_number": index,
                    "system_role_prompt": "Classify this vulnerability.",
                    "user_role_prompt": f"Synthetic vulnerability {index}",
                    "llm-query-processed": 0,
                }
                for index in range(6)
            ]
        )

    def test_distributed_fake_run_and_resume(self) -> None:
        # Ray's Windows support is beta and worker teardown can release file
        # handles asynchronously, so cleanup errors are ignored on Windows only.
        with tempfile.TemporaryDirectory(
            ignore_cleanup_errors=(os.name == "nt")
        ) as temporary:
            run_directory = Path(temporary)
            config = self._config(run_directory)
            previous_run_id = os.environ.get("PROMPTING_PRIORITIES_RUN_ID")
            os.environ["PROMPTING_PRIORITIES_RUN_ID"] = "offline-ray-test"
            try:
                first = Step_5_1_Run_LLM_Queries(
                    self._frame(), run_directory, config
                )
                self.assertEqual(list(first["llm-query-processed"]), [1] * 6)
                self.assertEqual(len(set(first["ray-query-id"])), 6)
                self.assertEqual(list(first.index), list(range(6)))

                database = run_directory / "ray_local" / "telemetry.sqlite3"
                with sqlite3.connect(database) as connection:
                    response_count = connection.execute(
                        "SELECT COUNT(*) FROM responses"
                    ).fetchone()[0]
                    telemetry_rows = connection.execute(
                        "SELECT event_json FROM telemetry"
                    ).fetchall()
                self.assertEqual(response_count, 6)
                self.assertEqual(len(telemetry_rows), 6)
                events = [json.loads(row[0]) for row in telemetry_rows]
                self.assertGreaterEqual(
                    len({event["actor_id"] for event in events}), 2
                )
                self.assertLessEqual(max(event["batch_size"] for event in events), 2)
                for event in events:
                    self.assertNotIn("system_role_prompt", event)
                    self.assertNotIn("user_role_prompt", event)
                    self.assertNotIn("generated_text", event)

                resumed = Step_5_1_Run_LLM_Queries(
                    self._frame(), run_directory, config
                )
                self.assertEqual(list(first["ray-query-id"]), list(resumed["ray-query-id"]))
                with sqlite3.connect(database) as connection:
                    resumed_count = connection.execute(
                        "SELECT COUNT(*) FROM responses"
                    ).fetchone()[0]
                self.assertEqual(resumed_count, 6)
            finally:
                ray.shutdown()
                if previous_run_id is None:
                    os.environ.pop("PROMPTING_PRIORITIES_RUN_ID", None)
                else:
                    os.environ["PROMPTING_PRIORITIES_RUN_ID"] = previous_run_id

    def test_transient_backend_error_is_retried_before_persistence(self) -> None:
        with tempfile.TemporaryDirectory(
            ignore_cleanup_errors=(os.name == "nt")
        ) as temporary:
            run_directory = Path(temporary)
            base = self._config(run_directory)
            model = FailingFakeModelConfig(
                id="local-test",
                path=run_directory,
                cutoff_date="2024-01-01",
                context_window=4096,
                backend="fake",
                replicas=1,
                num_cpus=1,
                num_gpus=0,
            )
            config = LocalInferenceConfig(
                models=(model,),
                ray=RaySettings(
                    address="local",
                    batch_size=1,
                    max_batch_retries=1,
                    actor_max_restarts=0,
                    local_num_cpus=1,
                    local_num_gpus=0,
                    shutdown_on_finish=True,
                ),
                generation=base.generation,
                storage=base.storage,
                source_path=base.source_path,
            )
            previous_run_id = os.environ.get("PROMPTING_PRIORITIES_RUN_ID")
            os.environ["PROMPTING_PRIORITIES_RUN_ID"] = "retry-ray-test"
            try:
                result = Step_5_1_Run_LLM_Queries(
                    self._frame().iloc[:1],
                    run_directory,
                    config,
                )
                self.assertEqual(result.at[0, "ray-status"], "ok")
                self.assertEqual(result.at[0, "llm-query-processed"], 1)

                database = run_directory / "ray_local" / "telemetry.sqlite3"
                with sqlite3.connect(database) as connection:
                    response = connection.execute(
                        "SELECT status, attempt FROM responses"
                    ).fetchone()
                    telemetry = connection.execute(
                        "SELECT status FROM telemetry ORDER BY recorded_at_utc"
                    ).fetchall()
                self.assertEqual(response, ("ok", 2))
                self.assertEqual([row[0] for row in telemetry], ["retrying", "ok"])
            finally:
                ray.shutdown()
                if previous_run_id is None:
                    os.environ.pop("PROMPTING_PRIORITIES_RUN_ID", None)
                else:
                    os.environ["PROMPTING_PRIORITIES_RUN_ID"] = previous_run_id

    def test_rejects_preinitialized_ray(self) -> None:
        with tempfile.TemporaryDirectory(
            ignore_cleanup_errors=(os.name == "nt")
        ) as temporary:
            run_directory = Path(temporary)
            ray.init(
                include_dashboard=False,
                num_cpus=2,
                logging_level="ERROR",
            )
            try:
                with self.assertRaisesRegex(RuntimeError, "already initialized"):
                    _initialize_ray(self._config(run_directory))
            finally:
                ray.shutdown()


if __name__ == "__main__":
    unittest.main()
