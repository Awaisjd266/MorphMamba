"""Supervise complete seed-42 comparison runs on CPU/GPU until finished.

One training process per device, complete epochs, restartable evaluation and
automatic matched-image exports. No three-hour deadline applies to this run.
"""

import argparse
import copy
import csv
import ctypes
import json
import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from export_model_comparisons import training_output
from filelock import FileLock

from morphmamba.datasets.data import sha256
from morphmamba.models.baselines import BASELINE_IDS, DISPLAY_NAMES
from morphmamba.models.network import ModelConfig, MorphMamba

ROOT = Path(__file__).resolve().parents[2]
STATUS = ROOT / "reports/training/model_comparison_status.json"
DATASETS = ("CFD", "DeepCrack537", "CRACK500")
VARIANTS = ("full", "cnn", "ssm", "plain", "generic", "morph")


def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    except json.JSONDecodeError:
        return {}


def utc():
    return datetime.now(timezone.utc).isoformat()


def wait_adopted_process(pid):
    if not pid:
        return
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x00100000 | 0x1000, False, pid)
    if handle:
        try:
            while kernel.WaitForSingleObject(handle, 2000) == 258:
                pass
        finally:
            kernel.CloseHandle(handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adopt-cpu-pid", type=int)
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.update(
        MORPHMAMBA_SCAN_BACKEND="numba",
        MORPHMAMBA_CHECKPOINT="off",
        MORPHMAMBA_THREADS="4",
        NUMBA_CACHE_DIR=str(ROOT / ".cache/numba"),
    )
    for variable, directory in (
        ("HF_HOME", "cache/huggingface"),
        ("TORCH_HOME", "cache/torch"),
        ("MPLCONFIGDIR", "cache/matplotlib"),
        ("TEMP", "cache/temp"),
        ("TMP", "cache/temp"),
    ):
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(ROOT / directory)
    registry = read(ROOT / "configs/baselines/registry.json")["models"]
    variant_counts = {
        key: sum(p.numel() for p in MorphMamba(ModelConfig(variant=key)).parameters()) for key in VARIANTS
    }
    if any(spec.get("device") not in ("cpu", "cuda") for spec in registry.values()):
        raise ValueError("Finish full-size device verification for every baseline before launching")
    lock = threading.RLock()
    exports = queue.Queue()
    failed = set()
    gpu_done = threading.Event()
    cpu_done = threading.Event()
    state = {
        "status": "RUNNING",
        "supervisor_pid": os.getpid(),
        "started_utc": utc(),
        "authorization": "User explicitly requested continuing until all comparison runs finish",
        "deadline_utc": None,
        "seeds": [42],
        "epochs_per_run": 150,
        "validation_every": 5,
        "datasets": list(DATASETS),
        "models": [*BASELINE_IDS, *VARIANTS],
        "total_runs": 39,
        "active": {},
        "errors": [],
        "export_errors": [],
        "completed_stages": [],
        "adopted_cpu_pid": args.adopt_cpu_pid,
        "manifest_hashes": {ds: sha256(ROOT / f"data/manifests/{ds}.csv") for ds in DATASETS},
        "comparison_order": [*BASELINE_IDS, "cnn", "ssm", "plain", "generic", "morph", "full"],
        "note": "Initial seed 42 starts after full-size numerical checks. Additional seeds are not claimed. Interim images are labeled; final test metrics require all held-out images.",
    }

    def rows():
        result = []
        for model_id in state["models"]:
            parameters = registry[model_id]["parameters"] if model_id in registry else variant_counts[model_id]
            for dataset in DATASETS:
                output = training_output(model_id, dataset)
                summary = read(output / "summary.json")
                progress = read(output / "progress.json")
                completed = max(summary.get("completed_epochs", 0), progress.get("completed_epochs", 0))
                metrics_path = ROOT / f"results/metrics/model_comparison_seed42/{model_id}/{dataset}/metrics.json"
                metrics = read(metrics_path)
                record = {}
                history = output / "epochs.jsonl"
                if history.exists():
                    lines = history.read_text().splitlines()
                    for line in reversed(lines):
                        try:
                            candidate = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if candidate["epoch"] <= completed:
                            record = candidate
                            break
                result.append(
                    {
                        "model": DISPLAY_NAMES.get(model_id, f"MorphMamba {model_id}"),
                        "model_id": model_id,
                        "parameters": parameters,
                        "dataset": dataset,
                        "completed_epochs": completed,
                        "target_epochs": 150,
                        "status": "FAILED"
                        if (model_id, dataset) in failed
                        else (
                            "TEST EVALUATED"
                            if metrics
                            else ("TRAINED; TEST PENDING" if completed >= 150 else "TRAINING/QUEUED")
                        ),
                        "training_loss": record.get("loss"),
                        "training_f1": record.get("train_micro", {}).get("f1"),
                        "validation_f1": record.get("validation_micro", {}).get("f1")
                        if record.get("validation_micro")
                        else None,
                        "test_f1": metrics.get("micro", {}).get("f1"),
                        "test_foreground_iou": metrics.get("micro", {}).get("foreground_iou"),
                        "test_images": metrics.get("images"),
                        "output": str(output.relative_to(ROOT)),
                    }
                )
        return result

    def save_status():
        with lock:
            snapshot = copy.deepcopy(state)
            snapshot["heartbeat_utc"] = utc()
            snapshot["runs"] = rows()
            snapshot["pending_preview_exports"] = exports.qsize()
            snapshot["fully_evaluated_runs"] = sum(row["status"] == "TEST EVALUATED" for row in snapshot["runs"])
            temporary = STATUS.with_suffix(".pending.json")
            temporary.write_text(json.dumps(snapshot, indent=2))
            temporary.replace(STATUS)
            table = ROOT / "results/tables/all_model_comparison_progress.csv"
            with table.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(snapshot["runs"][0]))
                writer.writeheader()
                writer.writerows(snapshot["runs"])

    def run_job(lane, model_id, dataset, stage, command, output=None):
        if shutil_free() < 5 * 1024**3:
            raise RuntimeError("Less than 5 GiB free; preserving checkpoints and stopping this stage")
        log = ROOT / f"logs/training/comparisons/{model_id}_{dataset}_{stage}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"\nSTART {utc()} {json.dumps(command)}\n")
            handle.flush()
            process = subprocess.Popen(
                command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW
            )
            with lock:
                state["active"][lane] = {
                    "model_id": model_id,
                    "dataset": dataset,
                    "stage": stage,
                    "pid": process.pid,
                    "log": str(log.relative_to(ROOT)),
                    "started_utc": utc(),
                    "output": str(output.relative_to(ROOT)) if output else None,
                }
            code = process.wait()
        with lock:
            state["active"].pop(lane, None)
            state["completed_stages"].append(
                {"model_id": model_id, "dataset": dataset, "stage": stage, "exit_code": code, "ended_utc": utc()}
            )
            state["completed_stages"] = state["completed_stages"][-100:]
        if code:
            raise RuntimeError(f"{model_id} {dataset} {stage} exited {code}; {log.relative_to(ROOT)}")

    def drain_export():
        try:
            model_id, dataset = exports.get_nowait()
        except queue.Empty:
            return False
        try:
            run_job(
                "cpu_export",
                model_id,
                dataset,
                "preview",
                [
                    sys.executable,
                    "-u",
                    "scripts/python/export_model_comparisons.py",
                    "--model",
                    model_id,
                    "--dataset",
                    dataset,
                ],
            )
        except Exception as error:
            with lock:
                state["export_errors"].append(
                    {"model_id": model_id, "dataset": dataset, "error": str(error), "utc": utc()}
                )
        finally:
            exports.task_done()
        return True

    def worker(lane, model_ids, adopted=None):
        try:
            wait_adopted_process(adopted)
            if adopted:
                for ds in DATASETS:
                    if read(training_output("full", ds) / "summary.json").get("completed_epochs", 0) > 0:
                        exports.put(("full", ds))
            while True:
                did_work = False
                epoch_counts = [
                    max(
                        read(training_output(key, ds) / "summary.json").get("completed_epochs", 0),
                        read(training_output(key, ds) / "progress.json").get("completed_epochs", 0),
                    )
                    for key in model_ids
                    for ds in DATASETS
                    if (key, ds) not in failed
                ]
                round_epoch = min(epoch_counts, default=150)
                for model_id in model_ids:
                    device = registry[model_id]["device"] if model_id in registry else "cpu"
                    if model_id in VARIANTS:
                        verification = ROOT / f"reports/verification/comparison_models/{model_id}_cpu_512.json"
                        if not read(verification).get("passed"):
                            run_job(
                                lane,
                                model_id,
                                "CFD",
                                "verify",
                                [
                                    sys.executable,
                                    "-u",
                                    "scripts/python/verify_comparison_variant.py",
                                    "--variant",
                                    model_id,
                                ],
                            )
                    for dataset in DATASETS:
                        if (model_id, dataset) in failed:
                            continue
                        output = training_output(model_id, dataset)
                        completed = max(
                            read(output / "summary.json").get("completed_epochs", 0),
                            read(output / "progress.json").get("completed_epochs", 0),
                        )
                        metrics = ROOT / f"results/metrics/model_comparison_seed42/{model_id}/{dataset}"
                        if completed >= 150 and (metrics / "metrics.json").exists():
                            continue
                        if completed > round_epoch and completed < 150:
                            continue
                        did_work = True
                        try:
                            if completed < 150:
                                if model_id in BASELINE_IDS:
                                    command = [
                                        sys.executable,
                                        "-u",
                                        "scripts/python/baseline_worker.py",
                                        "--model",
                                        model_id,
                                        "--mode",
                                        "train",
                                        "--dataset",
                                        dataset,
                                        "--device",
                                        device,
                                        "--initial-seed42",
                                        "--stop-after-epoch",
                                        str(completed + 1),
                                    ]
                                else:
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
                                        "--variant",
                                        model_id,
                                        "--device",
                                        "cpu",
                                        "--output",
                                        str(output),
                                        "--initial-seed42",
                                        "--validate-every",
                                        "5",
                                        "--stop-after-epoch",
                                        str(completed + 1),
                                    ]
                                    if (output / "latest.pt").exists():
                                        command += ["--resume", str(output / "latest.pt")]
                                run_job(lane, model_id, dataset, "train", command, output)
                                completed = read(output / "summary.json").get("completed_epochs", 0)
                                exports.put((model_id, dataset))
                            if completed >= 150:
                                run_job(
                                    lane,
                                    model_id,
                                    dataset,
                                    "test",
                                    [
                                        sys.executable,
                                        "-u",
                                        "-m",
                                        "morphmamba.cli",
                                        "evaluate",
                                        "--dataset",
                                        dataset,
                                        "--manifest",
                                        f"data/manifests/{dataset}.csv",
                                        "--checkpoint",
                                        str(output / "best.pt"),
                                        "--device",
                                        device,
                                        "--tile",
                                        "512",
                                        "--output",
                                        str(metrics),
                                        "--resume-evaluation",
                                        "--no-prediction-export",
                                    ],
                                    metrics,
                                )
                        except Exception as error:
                            with lock:
                                failed.add((model_id, dataset))
                                state["errors"].append(
                                    {"model_id": model_id, "dataset": dataset, "error": str(error), "utc": utc()}
                                )
                if not did_work:
                    break
        except Exception as error:
            with lock:
                state["errors"].append({"lane": lane, "error": str(error), "utc": utc()})
        finally:
            if lane == "gpu":
                gpu_done.set()
            else:
                cpu_done.set()

    def export_worker():
        while not gpu_done.is_set() or not cpu_done.is_set() or not exports.empty():
            if not drain_export():
                time.sleep(2)

    with FileLock(str(STATUS.with_suffix(".lock")), timeout=0):
        for model_id in state["models"]:
            for dataset in DATASETS:
                completed = read(training_output(model_id, dataset) / "summary.json").get("completed_epochs", 0)
                exported = read(
                    ROOT / f"results/qualitative/model_comparisons/{dataset}/{model_id}/prediction_source.json"
                )
                if completed > exported.get("completed_training_epochs", 0):
                    exports.put((model_id, dataset))
        cpu_models = [*VARIANTS, *[key for key, spec in registry.items() if spec["device"] == "cpu"]]
        gpu_models = [key for key, spec in registry.items() if spec["device"] == "cuda"]
        threads = [
            threading.Thread(target=worker, args=("gpu", gpu_models)),
            threading.Thread(target=worker, args=("cpu", cpu_models, args.adopt_cpu_pid)),
            threading.Thread(target=export_worker),
        ]
        for thread in threads:
            thread.start()
        while any(thread.is_alive() for thread in threads):
            save_status()
            time.sleep(15)
        for thread in threads:
            thread.join()
        state.update(
            status="COMPLETED" if not state["errors"] and not state["export_errors"] else "REVIEW_REQUIRED",
            ended_utc=utc(),
        )
        save_status()


def shutil_free():
    import shutil

    return shutil.disk_usage(ROOT).free


if __name__ == "__main__":
    main()
