"""Probe one GPU model at a time; keep original architecture on CPU fallback."""

import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def main():
    registry_path = ROOT / "configs/baselines/registry.json"
    registry = json.loads(registry_path.read_text())
    for model_id in registry["models"]:
        choices = ["cuda", "cpu"]
        selected = None
        for device in choices:
            path = ROOT / f"reports/verification/baselines/{model_id}_{device}_512.json"
            report = json.loads(path.read_text()) if path.exists() else {}
            if not report.get("passed"):
                process = subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "scripts/python/baseline_worker.py",
                        "--model",
                        model_id,
                        "--mode",
                        "verify",
                        "--device",
                        device,
                    ],
                    cwd=ROOT,
                )
                report = json.loads(path.read_text()) if path.exists() else {}
                print(f"VERIFY {model_id} {device} exit={process.returncode}", flush=True)
            if report.get("passed"):
                if (
                    device == "cuda"
                    and report.get("peak_gpu_bytes", 0) > 0.85 * torch.cuda.get_device_properties(0).total_memory
                ):
                    print(f"{model_id}: GPU memory overcommit; verifying unchanged model on CPU", flush=True)
                    continue
                selected = device
                break
        registry["models"][model_id]["device"] = selected or "VERIFICATION_FAILED"
        registry["models"][model_id]["verification"] = str(path.relative_to(ROOT))
        temporary = registry_path.with_suffix(".pending.json")
        temporary.write_text(json.dumps(registry, indent=2))
        temporary.replace(registry_path)
        print(f"SELECTED {model_id}: {selected}", flush=True)


if __name__ == "__main__":
    main()
