"""Supervise full-width overfit -> 150-epoch train -> held-out evaluation.

Default: seed 42, all three datasets, CPU FP32. No reduced checkpoints are reused.
Training resumes from completed epochs. An interrupted evaluation is archived
before restarting; it does not silently reuse incomplete prediction metrics.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock

from morphmamba.datasets.data import DATASETS, sha256
from morphmamba.models.network import ModelConfig
from morphmamba.training.engine import TrainConfig

ROOT = Path(__file__).resolve().parents[2]
STATUS = ROOT / "reports/training/full_benchmark_status.json"
EXPECTED_MODEL = {"channels": [64, 128, 256, 512], "depths": [1, 2, 2, 2], "state_dim": 16, "variant": "full"}


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_status(state: dict) -> None:
    state["heartbeat_utc"] = utc()
    temporary = STATUS.with_suffix(".pending.json")
    temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
    temporary.replace(STATUS)


def commands(dataset: str, seed: int, device: str) -> list[dict]:
    manifest = f"data/manifests/{dataset}.csv"
    parent = f"checkpoints/{dataset}"
    gate = f"{parent}/overfit_full_seed{seed}"
    full = f"{parent}/full_seed{seed}"
    test = f"results/metrics/full_seed{seed}/{dataset}"
    prefix = [sys.executable, "-u", "-m", "morphmamba.cli"]
    return [
        {
            "stage": "full_width_overfit",
            "output": gate,
            "command": prefix
            + [
                "train",
                "--dataset",
                dataset,
                "--manifest",
                manifest,
                "--seed",
                str(seed),
                "--device",
                device,
                "--config",
                "configs/training/full_overfit.json",
                "--overfit",
                "--output",
                gate,
            ],
        },
        {
            "stage": "full_training",
            "output": full,
            "command": prefix
            + [
                "train",
                "--dataset",
                dataset,
                "--manifest",
                manifest,
                "--seed",
                str(seed),
                "--device",
                device,
                "--config",
                "configs/training/default.json",
                "--output",
                full,
            ],
        },
        {
            "stage": "held_out_test",
            "output": test,
            "command": prefix
            + [
                "evaluate",
                "--dataset",
                dataset,
                "--manifest",
                manifest,
                "--checkpoint",
                f"{full}/best.pt",
                "--device",
                device,
                "--tile",
                "512",
                "--output",
                test,
            ],
        },
    ]


def run_stage(stage: dict, state: dict, dataset: str, seed: int) -> None:
    output = (ROOT / stage["output"]).resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("Stage output is outside project")
    summary = read_json(output / ("metrics.json" if stage["stage"] == "held_out_test" else "summary.json"))
    expected_epochs = 120 if stage["stage"] == "full_width_overfit" else 150
    if summary:
        if stage["stage"] == "full_width_overfit" and not summary.get("passed"):
            raise RuntimeError(f"The full-width overfit check did not pass: {output}")
        valid_epochs = summary.get("completed_epochs") == expected_epochs
        if stage["stage"] == "full_width_overfit" and summary.get("early_stop_overfit") and summary.get("passed"):
            valid_epochs = 0 < summary.get("completed_epochs", 0) <= expected_epochs
        if stage["stage"] != "held_out_test" and (summary.get("model_config") != EXPECTED_MODEL or not valid_epochs):
            raise RuntimeError("Existing summary does not match the requested full experiment")
        state["stages"].append(
            {
                "dataset": dataset,
                "seed": seed,
                "stage": stage["stage"],
                "status": "completed_existing",
                "output": stage["output"],
            }
        )
        save_status(state)
        return
    command = stage["command"].copy()
    if stage["stage"] != "held_out_test" and (output / "latest.pt").exists():
        command += ["--resume", str(output / "latest.pt")]
    elif stage["stage"] == "held_out_test" and output.exists():
        archive = (ROOT / "archive/partial_evaluations" / f"{dataset}_seed{seed}_{time.time_ns()}").resolve()
        if not archive.is_relative_to((ROOT / "archive").resolve()):
            raise ValueError("Unsafe partial-evaluation archive target")
        archive.parent.mkdir(parents=True, exist_ok=True)
        output.rename(archive)
    log = ROOT / "logs/training" / f"full_{dataset}_seed{seed}_{stage['stage']}.log"
    start = utc()
    print(f"{start} START {dataset} seed={seed} {stage['stage']}", flush=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"\nSTART {start}\nCOMMAND {json.dumps(command)}\n")
        handle.flush()
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        state["active"] = {
            "dataset": dataset,
            "seed": seed,
            "stage": stage["stage"],
            "pid": process.pid,
            "started_utc": start,
            "output": stage["output"],
            "log": str(log.relative_to(ROOT)),
            "command": command,
        }
        save_status(state)
        try:
            while True:
                try:
                    code = process.wait(timeout=5)
                    break
                except subprocess.TimeoutExpired:
                    save_status(state)
        except BaseException:
            process.terminate()
            process.wait(timeout=30)
            raise
    state["stages"].append(
        {
            "dataset": dataset,
            "seed": seed,
            "stage": stage["stage"],
            "exit_code": code,
            "status": "completed" if code == 0 else "failed",
            "started_utc": start,
            "ended_utc": utc(),
            "output": stage["output"],
            "log": str(log.relative_to(ROOT)),
        }
    )
    save_status(state)
    if code != 0:
        raise RuntimeError(f"{stage['stage']} exited {code}; see {log}")
    summary = read_json(output / ("metrics.json" if stage["stage"] == "held_out_test" else "summary.json"))
    if not summary:
        raise RuntimeError("Stage exited without its required result artifact")
    if stage["stage"] == "full_width_overfit" and not summary.get("passed"):
        raise RuntimeError("Full-width subset check did not meet its loss/F1 criteria; full training was not started")


def comparison(datasets: list[str], seeds: list[int]) -> None:
    rows = []
    for dataset in datasets:
        for seed in seeds:
            path = ROOT / f"results/metrics/full_seed{seed}/{dataset}/metrics.json"
            metrics = read_json(path)
            rows.append(
                {
                    "model": "Full MorphMamba",
                    "parameters": 7618069,
                    "dataset": dataset,
                    "seed": seed,
                    "status": "TEST EVALUATED" if metrics else "PENDING",
                    "test_images": metrics.get("images"),
                    **{
                        f"test_{key}": metrics.get("micro", {}).get(key)
                        for key in ("precision", "recall", "f1", "foreground_iou", "miou")
                    },
                    "metrics_path": str(path.relative_to(ROOT)) if metrics else "",
                }
            )
    target = ROOT / "results/tables/full_morphmamba_test_comparison.csv"
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["CFD", "DeepCrack537", "CRACK500"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for config_path in ("configs/training/default.json", "configs/training/full_overfit.json"):
        config = read_json(ROOT / config_path)
        if config["model"] != EXPECTED_MODEL or config["training"]["patch_size"] != 512:
            raise ValueError("Configuration must preserve the full-width 512-pixel model")
        ModelConfig(**config["model"])
        TrainConfig(**config["training"])
    state = {
        "status": "PLANNED" if args.dry_run else "RUNNING",
        "supervisor_pid": os.getpid(),
        "started_utc": utc(),
        "device": args.device,
        "precision": "FP32",
        "model_config": EXPECTED_MODEL,
        "parameters": 7618069,
        "datasets": args.datasets,
        "seeds": args.seeds,
        "training_epochs_per_dataset": 150,
        "stages": [],
        "errors": [],
        "manifest_hashes": {ds: sha256(ROOT / f"data/manifests/{ds}.csv") for ds in args.datasets},
        "plan": [
            dict(dataset=ds, seed=seed, **stage)
            for ds in args.datasets
            for seed in args.seeds
            for stage in commands(ds, seed, args.device)
        ],
    }
    if args.dry_run:
        print(json.dumps(state, indent=2))
        return
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(STATUS.with_suffix(".lock")), timeout=0):
        save_status(state)
        comparison(args.datasets, args.seeds)
        for dataset in args.datasets:
            for seed in args.seeds:
                try:
                    for stage in commands(dataset, seed, args.device):
                        run_stage(stage, state, dataset, seed)
                    comparison(args.datasets, args.seeds)
                except Exception as error:
                    state["errors"].append({"dataset": dataset, "seed": seed, "message": str(error), "utc": utc()})
                    save_status(state)
                    print(f"FAILED {dataset} seed={seed}: {error}", flush=True)
        state["active"] = None
        state["status"] = "COMPLETED" if not state["errors"] else "COMPLETED_WITH_FAILURES"
        state["ended_utc"] = utc()
        save_status(state)
        comparison(args.datasets, args.seeds)
        if state["errors"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
