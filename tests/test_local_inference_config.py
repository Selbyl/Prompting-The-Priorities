from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from local_inference_config import ConfigurationError, load_local_inference_config
from ray_local_inference import _initialize_ray


class LocalInferenceConfigTests(unittest.TestCase):
    def _write_config(self, directory: Path, model_path: str) -> Path:
        path = directory / "config.json"
        path.write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "id": "local-test-model",
                            "path": model_path,
                            "cutoff_date": "2024-01-01",
                            "context_window": 4096,
                            "revision": "test-checksum",
                            "backend": "llama_cpp",
                            "num_gpus": 1,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        return path

    def test_loads_existing_local_model_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model = directory / "model.gguf"
            model.touch()
            config = load_local_inference_config(
                self._write_config(directory, "model.gguf")
            )
            self.assertEqual(config.models[0].path, model.resolve())
            self.assertEqual(config.models[0].backend, "llama_cpp")
            self.assertEqual(config.experiment_models()[0]["name"], "local-test-model")

    def test_rejects_model_url(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            path = self._write_config(directory, "https://example.test/model")
            with self.assertRaisesRegex(ConfigurationError, "local path"):
                load_local_inference_config(path, validate_model_paths=False)

    def test_rejects_missing_model_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with self.assertRaisesRegex(ConfigurationError, "does not exist"):
                load_local_inference_config(
                    self._write_config(directory, "missing-model")
                )

    def test_rejects_unsafe_storage_subdirectory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model = directory / "model.gguf"
            model.touch()
            path = self._write_config(directory, "model.gguf")
            data = json.loads(path.read_text(encoding="utf-8"))
            data["storage"] = {"ray_subdirectory": "../outside"}
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ConfigurationError, "safe relative"):
                load_local_inference_config(path)

    def test_rejects_public_or_url_ray_address(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model = directory / "model.gguf"
            model.touch()
            path = self._write_config(directory, "model.gguf")
            for address in (
                "ray://example.test:10001",
                "8.8.8.8:6379",
                "head.internal:6379",
                "localhost:6379",
                "auto",
                "192.168.10.5:6379",
            ):
                data = json.loads(path.read_text(encoding="utf-8"))
                data["ray"] = {"address": address}
                path.write_text(json.dumps(data), encoding="utf-8")
                with (
                    self.subTest(address=address),
                    self.assertRaises(ConfigurationError),
                ):
                    load_local_inference_config(path)

    def test_rejects_other_backends_and_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_config(Path(tmp), "model.gguf")
            data = json.loads(path.read_text())
            for override in (
                {"backend": "fake"},
                {"backend": "transformers"},
                {"num_gpus": 0},
                {"num_gpus": 0.5},
                {"path": "model.bin"},
            ):
                with (
                    self.subTest(override=override),
                    self.assertRaises(ConfigurationError),
                ):
                    path.write_text(
                        json.dumps({"models": [data["models"][0] | override]})
                    )
                    load_local_inference_config(path, validate_model_paths=False)

    def test_local_address_rejects_environment_override(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            config = load_local_inference_config(
                self._write_config(directory, "model.gguf"),
                validate_model_paths=False,
            )
            config = type(config)(
                models=config.models,
                ray=type(config.ray)(address="local"),
                generation=config.generation,
                storage=config.storage,
                source_path=config.source_path,
            )
            with (
                patch("ray_local_inference.os.getenv", return_value="8.8.8.8:6379"),
                self.assertRaisesRegex(RuntimeError, "RAY_ADDRESS"),
            ):
                _initialize_ray(config)


if __name__ == "__main__":
    unittest.main()
