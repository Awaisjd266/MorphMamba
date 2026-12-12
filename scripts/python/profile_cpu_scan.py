"""Measure equal full-size real-data steps before choosing execution settings."""

import argparse
import json
import os
import time
from pathlib import Path

import torch

from morphmamba.datasets.data import CrackDataset
from morphmamba.models.network import ModelConfig, MorphMamba
from morphmamba.training.losses import complete_loss
from morphmamba.utils.reproducibility import save_json, seed_everything

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = CrackDataset(
        ROOT / "data/manifests/CFD.csv", "train", 512, augment=False, dataset="CFD", foreground_crop=True
    )
    batch = {k: v[None] for k, v in data[0].items()}
    records = []
    settings = (("reference", "on"), ("numba", "on"), ("numba", "off"))
    settings = [(b, c, 4) for b, c in settings]
    if args.tune:
        settings = [("numba", "off", t) for t in (1, 2, 4)]
    for backend, checkpoint, threads in settings:
        torch.set_num_threads(threads)
        os.environ["MORPHMAMBA_SCAN_BACKEND"] = backend
        os.environ["MORPHMAMBA_CHECKPOINT"] = checkpoint
        seed_everything(42)
        model = MorphMamba(ModelConfig()).train()
        start = time.perf_counter()
        result = model(batch["image"], eta=1.0)
        loss, components = complete_loss(result, batch)
        loss.backward()
        elapsed = time.perf_counter() - start
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        record = {
            "backend": backend,
            "checkpoint": checkpoint,
            "threads": threads,
            "memory_format": "contiguous",
            "parameters": sum(p.numel() for p in model.parameters()),
            "patch_size": 512,
            "dataset": "CFD",
            "eta": 1.0,
            "loss": float(loss.detach()),
            "seconds": elapsed,
            "components": {k: float(v.detach()) for k, v in components.items()},
            "gradient_checks": "all parameters active and finite",
        }
        records.append(record)
        save_json(ROOT / "reports/training/cpu_scan_profile.json", {"steps": records})
        print(json.dumps(record), flush=True)
        del model, result, loss
    assert max(r["loss"] for r in records) - min(r["loss"] for r in records) < 1e-5


if __name__ == "__main__":
    main()
