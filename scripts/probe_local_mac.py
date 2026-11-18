#!/usr/bin/env python3
"""Read-only Mac hardware, storage and current-Python PyTorch/MPS probe.

Run this on the user's Mac using the Python environment intended for training.
No packages, model weights or datasets are downloaded; no model is constructed,
trained or evaluated. The optional MPS check uses a 2x2 tensor only.
"""
import argparse
from datetime import datetime, timezone
import json
import platform
from pathlib import Path
import shutil
import subprocess
import sys


def command_json(arguments):
    completed = subprocess.run(arguments, check=True, capture_output=True,
                               text=True, timeout=45)
    return json.loads(completed.stdout)


def sysctl(name):
    completed = subprocess.run(["sysctl", "-n", name], check=True,
                               capture_output=True, text=True, timeout=10)
    value = completed.stdout.strip()
    try:
        return int(value)
    except ValueError:
        return value


def collect(storage_path, check_mps_tensor=False):
    report = {
        "schema": "mycarrier-local-mac-probe-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "platform": {"system": platform.system(), "release": platform.release(),
                     "machine": platform.machine(), "macos_version": platform.mac_ver()[0]},
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "executed_on_mac": platform.system() == "Darwin",
        "no_training_or_model_inference": True,
        "package_installation_performed": False,
        "mps_tensor_check_requested": check_mps_tensor,
        "errors": [],
    }
    try:
        usage = shutil.disk_usage(storage_path)
        report["storage"] = {"requested_path": str(storage_path),
                             "total_bytes": usage.total, "used_bytes": usage.used,
                             "free_bytes": usage.free}
    except Exception as error:
        report["errors"].append({"check": "storage", "error": str(error)})
    if not report["executed_on_mac"]:
        report["verification_status"] = "not_a_mac; local_Mac_remains_unverified"
        report["all_required_checks_passed"] = False
        return report
    hardware = {}
    for key, name in (("model_identifier", "hw.model"),
                      ("cpu_brand", "machdep.cpu.brand_string"),
                      ("physical_cpu_cores", "hw.physicalcpu"),
                      ("logical_cpu_cores", "hw.logicalcpu"),
                      ("physical_memory_bytes", "hw.memsize")):
        try:
            hardware[key] = sysctl(name)
        except Exception as error:
            report["errors"].append({"check": name, "error": str(error)})
    report["hardware"] = hardware
    hardware["apple_silicon_detected"] = (
        platform.machine() == "arm64" and str(hardware.get("cpu_brand", "")).startswith("Apple"))
    hardware["physical_memory_is_unified_on_apple_silicon"] = hardware["apple_silicon_detected"]
    try:
        displays = command_json(["system_profiler", "SPDisplaysDataType", "-json"])
        # Do not emit display serial numbers, host serial numbers or account data.
        keys = ("sppci_model", "spdisplays_device-id", "spdisplays_vendor",
                "spdisplays_totalnumcores", "spdisplays_metal", "spdisplays_metal_family",
                "spdisplays_vram", "spdisplays_vram_shared", "spdisplays_ndrvs")
        report["gpus"] = [{key: item[key] for key in keys if key in item}
                          for item in displays.get("SPDisplaysDataType", [])]
    except Exception as error:
        report["errors"].append({"check": "gpu_system_profiler", "error": str(error)})
    try:
        import torch
        backend = getattr(torch.backends, "mps", None)
        mps = {"torch_version": str(torch.__version__),
               "torch_mps_built": bool(backend is not None and backend.is_built()),
               "torch_mps_available": bool(backend is not None and backend.is_available()),
               "tensor_check_performed": False}
        if mps["torch_mps_available"]:
            for key in ("recommended_max_memory", "current_allocated_memory", "driver_allocated_memory"):
                if hasattr(torch.mps, key):
                    mps[key + "_bytes"] = int(getattr(torch.mps, key)())
        if check_mps_tensor and mps["torch_mps_available"]:
            with torch.inference_mode():
                tensor = torch.ones((2, 2), dtype=torch.float32, device="mps")
                result = tensor @ tensor
                if hasattr(torch.mps, "synchronize"):
                    torch.mps.synchronize()
                mps["tensor_check_performed"] = True
                mps["tensor_device"] = str(result.device)
                mps["tensor_result"] = result.cpu().tolist()
                mps["tensor_check_passed"] = mps["tensor_result"] == [[2.0, 2.0], [2.0, 2.0]]
        report["pytorch_mps"] = mps
    except Exception as error:
        report["errors"].append({"check": "pytorch_mps", "error": str(error)})
    report["all_required_checks_passed"] = bool(
        not report["errors"] and report.get("gpus") and
        report.get("pytorch_mps", {}).get("torch_mps_available") and
        (not check_mps_tensor or report.get("pytorch_mps", {}).get("tensor_check_passed")))
    report["verification_status"] = (
        "mac_hardware_and_current_python_mps_verified" if report["all_required_checks_passed"]
        else "mac_probe_incomplete_or_mps_unavailable")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage-path", type=Path, default=Path("."),
                        help="Existing filesystem location intended for data/checkpoints; default current directory")
    parser.add_argument("--check-mps-tensor", action="store_true",
                        help="Optionally validate one inference-only 2x2 float32 matmul on MPS")
    args = parser.parse_args()
    print(json.dumps(collect(args.storage_path, args.check_mps_tensor),
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
