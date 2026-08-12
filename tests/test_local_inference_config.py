from __future__ import annotations

import json
import os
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
                            "backend": "fake",
                            "num_gpus": 0,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        return path

    def test_loads_existing_local_model_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model = directory / "model"
            model.mkdir()
            config = load_local_inference_config(
                self._write_config(directory, "model")
            )
            self.assertEqual(config.models[0].path, model.resolve())
            self.assertEqual(config.models[0].backend, "fake")
            self.assertEqual(config.experiment_models()[0]["name"], "local-test-model")

    def test_rejects_model_url(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            path = self._write_config(directory, "https://example.test/model")
            with self.assertRaisesRegex(ConfigurationError, "local path"):
                load_local_inference_config(path, validate_model_paths=False)

    def test_rejects_missing_model_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with self.assertRaisesRegex(ConfigurationError, "does not exist"):
                load_local_inference_config(
                    self._write_config(directory, "missing-model")
                )

    def test_rejects_unsafe_storage_subdirectory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model = directory / "model"
            model.mkdir()
            path = self._write_config(directory, "model")
            data = json.loads(path.read_text(encoding="utf-8"))
            data["storage"] = {"ray_subdirectory": "../outside"}
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ConfigurationError, "safe relative"):
                load_local_inference_config(path)

    def test_rejects_public_or_url_ray_address(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model = directory / "model"
            model.mkdir()
            path = self._write_config(directory, "model")
            for address in (
                "ray://example.test:10001",
                "8.8.8.8:6379",
                "head.internal:6379",
                "localhost:6379",
            ):
                data = json.loads(path.read_text(encoding="utf-8"))
                data["ray"] = {"address": address}
                path.write_text(json.dumps(data), encoding="utf-8")
                with self.subTest(address=address), self.assertRaises(
                    ConfigurationError
                ):
                    load_local_inference_config(path)

    def test_accepts_literal_private_ray_address(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            path = self._write_config(directory, "model")
            data = json.loads(path.read_text(encoding="utf-8"))
            data["ray"] = {"address": "192.168.10.5:6379"}
            path.write_text(json.dumps(data), encoding="utf-8")
            config = load_local_inference_config(
                path,
                validate_model_paths=False,
            )
            self.assertEqual(config.ray.address, "192.168.10.5:6379")

    def test_auto_address_rejects_environment_override(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            config = load_local_inference_config(
                self._write_config(directory, "model"),
                validate_model_paths=False,
            )
            config = type(config)(
                models=config.models,
                ray=type(config.ray)(address="auto"),
                generation=config.generation,
                storage=config.storage,
                source_path=config.source_path,
            )
            with (
                patch.dict(os.environ, {"RAY_ADDRESS": "8.8.8.8:6379"}),
                self.assertRaisesRegex(RuntimeError, "RAY_ADDRESS"),
            ):
                _initialize_ray(config)


if __name__ == "__main__":
    unittest.main()
