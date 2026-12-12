"""Bounded full-width training, fair diagnostic scheduling and honest status.

The 150-epoch schedule, complete training manifests and original-scale held-out
evaluation are preserved. A three-hour pause does not imply convergence. Only
passing full-width diagnostics authorize full-data training. Diagnostic chunks
rotate between datasets; full-data training then rotates by complete epochs.
"""

import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from filelock import FileLock

from morphmamba.datasets.data import load_manifest, sha256
from morphmamba.models.network import ModelConfig, MorphMamba

ROOT = Path(__file__).resolve().parents[2]
STATUS = ROOT / "reports/training/full_benchmark_status.json"
BUDGET = ROOT / "reports/training/three_hour_budget.json"
DATASETS = ["CFD", "DeepCrack537", "CRACK500"]
MODEL = {"channels": [64, 128, 256, 512], "depths": [1, 2, 2, 2], "state_dim": 16, "variant": "full"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}


def save(path, value):
    temporary = path.with_suffix(".pending.json")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def final_report():
    """Keep diagnostic losses distinct from complete-manifest training/test."""
    rows = []
    for ds in DATASETS:
        gate = read(ROOT / f"checkpoints/{ds}/overfit_full_seed42/summary.json")
        gate_checkpoint = ROOT / f"checkpoints/{ds}/overfit_full_seed42/latest.pt"
        gate_epochs = (
            torch.load(gate_checkpoint, map_location="cpu", weights_only=True)["epoch"]
            if gate_checkpoint.exists()
            else 0
        )
        train_checkpoint = ROOT / f"checkpoints/{ds}/full_seed42/latest.pt"
        train_epochs = (
            torch.load(train_checkpoint, map_location="cpu", weights_only=True)["epoch"]
            if train_checkpoint.exists()
            else 0
        )
        history = ROOT / f"checkpoints/{ds}/full_seed42/epochs.jsonl"
        records = (
            [json.loads(line) for line in history.read_text().splitlines() if line.strip()] if history.exists() else []
        )
        records = [record for record in records if record["epoch"] <= train_epochs]
        latest = records[-1] if records else {}
        counts = {
            split: sum(r["split"] == split for r in load_manifest(ROOT / f"data/manifests/{ds}.csv"))
            for split in ("train", "val", "test")
        }
        rows.append(
            {
                "model": "Full MorphMamba",
                "parameters": 7618069,
                "dataset": ds,
                "diagnostic_epochs": gate_epochs,
                "diagnostic_passed": gate.get("passed", False),
                "full_data_completed_epochs": train_epochs,
                "target_epochs": 150,
                "train_images_per_epoch": counts["train"],
                "validation_images": counts["val"],
                "held_out_test_images": counts["test"],
                "test_status": "PENDING; no complete held-out evaluation from this bounded run",
                **{
                    f"last_full_training_{name}": latest.get(name)
                    for name in ("loss", "seg", "morph", "boundary", "skeleton", "topology")
                },
            }
        )
    save(
        ROOT / "reports/training/three_hour_final_report.json",
        {"generated_utc": utc(), "budget": read(BUDGET), "datasets": rows},
    )
    with (ROOT / "results/tables/three_hour_full_model_progress.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def launch(state, dataset, overfit, stop_epoch, deadline):
    output = ROOT / "checkpoints" / dataset / ("overfit_full_seed42" if overfit else "full_seed42")
    command = [
        sys.executable,
        "-u",
        "-m",
        "morphmamba.cli",
        "train",
        "--dataset",
        dataset,
        "--manifest",
        f"data/manifests/{dataset}.csv",
        "--seed",
        "42",
        "--device",
        "cpu",
        "--config",
        "configs/training/full_overfit.json" if overfit else "configs/training/default.json",
        "--output",
        str(output),
        "--stop-after-epoch",
        str(stop_epoch),
        "--deadline-utc",
        deadline,
    ]
    if overfit:
        command += ["--overfit", "--early-stop-overfit"]
    if (output / "latest.pt").exists():
        command += ["--resume", str(output / "latest.pt")]
    stage = "full_width_overfit" if overfit else "full_training"
    log = ROOT / "logs/training" / f"budget_{dataset}_{stage}.log"
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"\nSTART {utc()} {json.dumps(command)}\n")
        handle.flush()
        process = subprocess.Popen(
            command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW
        )
        state["active"] = {
            "dataset": dataset,
            "stage": stage,
            "pid": process.pid,
            "output": str(output.relative_to(ROOT)),
            "log": str(log.relative_to(ROOT)),
            "started_utc": utc(),
            "command": command,
        }
        while process.poll() is None:
            state["heartbeat_utc"] = utc()
            save(STATUS, state)
            if time.time() >= datetime.fromisoformat(deadline).timestamp():
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    capture_output=True,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                break
            time.sleep(2)
    code = process.wait()
    summary = read(output / "summary.json")
    state["stages"].append(
        {
            "dataset": dataset,
            "stage": stage,
            "exit_code": code,
            "ended_utc": utc(),
            "completed_epochs": summary.get("completed_epochs"),
            "passed": summary.get("passed"),
            "output": str(output.relative_to(ROOT)),
        }
    )
    state["active"] = None
    save(STATUS, state)
    if code and time.time() < datetime.fromisoformat(deadline).timestamp():
        state["errors"].append(
            {"dataset": dataset, "stage": stage, "exit_code": code, "log": str(log.relative_to(ROOT))}
        )
        return False
    return True


def main():
    os.chdir(ROOT)
    for name, epochs in (("default", 150), ("full_overfit", 120)):
        config = read(ROOT / f"configs/training/{name}.json")
        if (
            config.get("model") != MODEL
            or config.get("training", {}).get("patch_size") != 512
            or config["training"]["epochs"] != epochs
        ):
            raise ValueError("The bounded run must retain the full model, patch and epoch schedule")
    assert sum(p.numel() for p in MorphMamba(ModelConfig()).parameters()) == 7618069
    budget = read(BUDGET)
    deadline = budget["deadline_utc"]
    expires = datetime.fromisoformat(deadline).timestamp()
    # Verified faster on this host. FP32, model and optimizer unchanged.
    os.environ.update(
        MORPHMAMBA_SCAN_BACKEND="numba",
        MORPHMAMBA_CHECKPOINT="off",
        MORPHMAMBA_THREADS="4",
        NUMBA_CACHE_DIR=str(ROOT / ".cache/numba"),
    )
    os.environ.pop("MORPHMAMBA_MEMORY_FORMAT", None)
    for variable, folder in (
        ("MPLCONFIGDIR", "cache/matplotlib"),
        ("TORCH_HOME", "cache/torch"),
        ("TEMP", "cache/temp"),
        ("TMP", "cache/temp"),
    ):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(ROOT / folder)
    state = {
        "status": "RUNNING",
        "supervisor_pid": os.getpid(),
        "started_utc": utc(),
        "deadline_utc": deadline,
        "device": "cpu",
        "precision": "FP32",
        "model_config": MODEL,
        "parameters": 7618069,
        "datasets": DATASETS,
        "seeds": [42],
        "training_epochs_per_dataset": 150,
        "execution": {"scan": "numba", "checkpoint": "off", "threads": 4},
        "stages": [],
        "errors": [],
        "active": None,
        "manifest_hashes": {ds: sha256(ROOT / f"data/manifests/{ds}.csv") for ds in DATASETS},
        "note": "Diagnostic subset scores are not benchmark results. Wall-clock limit may leave training/test incomplete.",
    }
    with FileLock(str(STATUS.with_suffix(".lock")), timeout=0):
        save(STATUS, state)
        save(
            ROOT / "reports/training/three_hour_processes.json",
            [{"pid": os.getpid(), "marker": "run_three_hour_training.py"}],
        )
        budget.update(status="RUNNING", supervisor_pid=os.getpid(), output_root=str(ROOT))
        save(BUDGET, budget)
        final_report()
        failed = set()
        # First rotate bounded diagnostic chunks so all datasets make progress.
        while time.time() < expires - 30:
            pending = []
            for ds in DATASETS:
                path = ROOT / f"checkpoints/{ds}/overfit_full_seed42"
                summary = read(path / "summary.json")
                if summary.get("passed") and summary.get("model_config") == MODEL:
                    continue
                completed = read(path / "progress.json").get("completed_epochs", 0)
                if completed >= 120 or ds in failed:
                    failed.add(ds)
                    continue
                pending.append(ds)
                if not launch(state, ds, True, min(completed + 10, 120), deadline):
                    failed.add(ds)
                if time.time() >= expires - 30:
                    break
            if not pending:
                break
        # All training rows are visited once per epoch; no budget subsampling.
        while time.time() < expires - 30:
            ran = False
            for ds in DATASETS:
                gate = read(ROOT / f"checkpoints/{ds}/{ds}_overfit.json")
                if ds in failed or not gate.get("passed") or gate.get("model_config") != MODEL:
                    continue
                progress = read(ROOT / f"checkpoints/{ds}/full_seed42/progress.json")
                completed = progress.get("completed_epochs", 0)
                if completed >= 150:
                    continue
                ran = True
                if not launch(state, ds, False, completed + 1, deadline):
                    failed.add(ds)
                if time.time() >= expires - 30:
                    break
            if not ran:
                break
        state.update(
            status="TIME_BUDGET_PAUSED" if time.time() >= expires - 30 else "STOPPED_REVIEW_REQUIRED",
            active=None,
            ended_utc=utc(),
        )
        save(STATUS, state)
        budget.update(status=state["status"], ended_utc=utc())
        save(BUDGET, budget)
        final_report()


if __name__ == "__main__":
    main()
