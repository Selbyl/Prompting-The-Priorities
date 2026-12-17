"""Headless Mesa device check for the two-card Ubuntu timing pilot."""

import argparse
import re
import subprocess


def check_devices():
    report = subprocess.run(
        ["vulkaninfo", "--summary"],
        check=False,
        capture_output=True,
        text=True,
        timeout=45,
    )
    if report.returncode:
        raise RuntimeError(f"vulkaninfo failed: {report.stderr}")
    devices = {}
    for index, block in re.findall(
        r"(?ms)^GPU(\d+):\s*(.*?)(?=^GPU\d+:|\Z)", report.stdout
    ):
        properties = dict(re.findall(r"(?m)^\s*(\w+)\s*=\s*(.+)$", block))
        name = properties.get("deviceName", "")
        if (
            not re.search(r"RX\s+6900\s+XT\b", name, re.IGNORECASE)
            or "radv" not in properties.get("driverName", "").lower()
        ):
            raise RuntimeError(
                f"Expected RX 6900 XT with RADV at GPU{index}, found {name}. Check VK_DRIVER_FILES."
            )
        devices[index] = {
            key: properties.get(key, "")
            for key in ("deviceName", "deviceUUID", "driverInfo")
        }
    ids = {d["deviceUUID"] for d in devices.values()}
    if set(devices) != {"0", "1"} or len(ids) != 2 or "" in ids:
        raise RuntimeError(
            f"Expected two distinct RX 6900 XT devices at Vulkan indices 0,1: {devices}"
        )
    return devices


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    if parser.parse_args().smoke:
        from local_inference_config import load_local_inference_config
        from ray_local_inference import LlamaCppBackend

        config = load_local_inference_config("configs/dual-radeon.json")
        backend = LlamaCppBackend(config.models[0].runtime_dict())
        generation = config.generation.runtime_dict()
        generation.update(max_new_tokens=16, do_sample=False)
        result = backend.generate(
            "Answer briefly.", "What is two plus two?", generation, 42
        )
        if not result["generated_text"]:
            raise RuntimeError("Empty GPU smoke-test response")
        print(result)
    else:
        print(check_devices())
