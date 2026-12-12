"""Verify a full-width MorphMamba variant before its initial seed-42 run."""

import argparse
import os
import time
from pathlib import Path

import torch

from morphmamba.datasets.data import CrackDataset
from morphmamba.models.network import VARIANTS, ModelConfig, MorphMamba
from morphmamba.training.losses import complete_loss
from morphmamba.utils.reproducibility import save_json, seed_everything

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.update(
        MORPHMAMBA_SCAN_BACKEND="numba", MORPHMAMBA_CHECKPOINT="off", NUMBA_CACHE_DIR=str(ROOT / ".cache/numba")
    )
    seed_everything(42)
    torch.set_num_threads(4)
    model = MorphMamba(ModelConfig(variant=args.variant)).train()
    data = CrackDataset(
        ROOT / "data/manifests/CFD.csv", "train", 512, augment=False, dataset="CFD", foreground_crop=True
    )
    batch = {key: value[None] for key, value in data[0].items()}
    started = time.perf_counter()
    output = model(batch["image"], eta=1.0)
    loss, components = complete_loss(output, batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    report = {
        **model.metadata(),
        "passed": True,
        "device": "cpu",
        "patch_size": 512,
        "fixture": "real CFD foreground crop; numerical verification only",
        "seconds_forward_backward": time.perf_counter() - started,
        "loss": float(loss.detach()),
        "components": {key: float(value.detach()) for key, value in components.items()},
    }
    save_json(ROOT / f"reports/verification/comparison_models/{args.variant}_cpu_512.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
