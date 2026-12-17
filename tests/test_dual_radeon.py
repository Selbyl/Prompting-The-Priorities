import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from dual_radeon import check_devices
from local_inference_config import ConfigurationError, load_local_inference_config
from ray_local_inference import LlamaCppBackend

REPORT = """GPU0:
    deviceName = AMD Radeon RX 6900 XT (RADV NAVI21)
    driverName = radv
    deviceUUID = aaaa
GPU1:
    deviceName = AMD Radeon RX 6900 XT (RADV NAVI21)
    driverName = radv
    deviceUUID = bbbb
"""


class DualRadeonTests(unittest.TestCase):
    @patch("dual_radeon.subprocess.run")
    def test_requires_two_distinct_radv_cards(self, run):
        run.return_value.returncode = 0
        run.return_value.stdout = REPORT
        self.assertEqual(set(check_devices()), {"0", "1"})
        for report in (
            REPORT.split("GPU1")[0],
            REPORT.replace("bbbb", "aaaa"),
            REPORT.replace("6900", "6800"),
            REPORT.replace("radv", "other"),
        ):
            run.return_value.stdout = report
            with self.assertRaises(RuntimeError):
                check_devices()

    def test_config(self):
        config = Path("configs/dual-radeon.json")
        model = load_local_inference_config(config, validate_model_paths=False).models[
            0
        ]
        self.assertEqual(model.num_gpus, 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            for changes in ({"replicas": 2}, {"num_gpus": 1}, {"num_gpus": 0}):
                data = json.loads(config.read_text())
                data["models"][0].update(changes)
                path.write_text(json.dumps(data))
                with self.assertRaises(ConfigurationError):
                    load_local_inference_config(path, validate_model_paths=False)

    @patch("dual_radeon.check_devices", return_value={"0": {}, "1": {}})
    def test_both_buffers_and_all_layers_required(self, devices):
        lib = MagicMock()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {"llama_cpp": lib}),
        ):
            old = os.environ.get("GGML_VK_VISIBLE_DEVICES")
            if old is None:
                self.addCleanup(os.environ.pop, "GGML_VK_VISIBLE_DEVICES", None)
            else:
                self.addCleanup(os.environ.__setitem__, "GGML_VK_VISIBLE_DEVICES", old)
            path = Path(tmp) / "test.gguf"
            path.touch()
            config = {
                "path": path,
                "backend": "llama_cpp_vulkan",
                "context_window": 512,
                "num_gpus": 2,
            }

            def load(**kwargs):
                print(report, file=sys.stderr)
                return MagicMock()

            lib.Llama.side_effect = load
            good = "Vulkan0 model buffer size = 123.4 MiB\nVulkan1 model buffer size = 111 MiB\noffloaded 29/29 layers to GPU"
            for report in (
                good.replace("111", "0"),
                good.replace("Vulkan1", "CUDA1"),
                good.replace("29/29", "28/29"),
            ):
                with self.assertRaises(RuntimeError):
                    LlamaCppBackend(config)
            report = good
            backend = LlamaCppBackend(config)
            self.assertEqual(len(backend.devices["model_buffers_mib"]), 2)
            self.assertEqual(lib.Llama.call_args.kwargs["tensor_split"], [1, 1])
