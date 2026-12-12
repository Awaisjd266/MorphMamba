"""Real, preliminary full-model previews on fixed held-out images.

Missing baseline predictions are recorded explicitly. This script never creates
substitute model outputs and never uses test masks to tune a threshold or pick
the best-looking examples. Dataset-derived images stay local.
"""

import argparse
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

from morphmamba.datasets.data import load_manifest, read_mask, sha256
from morphmamba.inference.predict import load_checkpoint, predict_image
from morphmamba.models.network import ModelConfig
from morphmamba.utils.reproducibility import save_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
BASELINES = ("U-Net", "HRNet", "SegFormer", "DeepCrack", "Crackmer", "DeepLabV3+", "SECrackSeg")
VARIANTS = ("cnn", "ssm", "plain", "generic", "morph")


def render_board(directory, report):
    heights = [3 * record["image_size"][1] / record["image_size"][0] + 0.35 for record in report["images"]]
    height = sum(heights) + 1
    fig, axes = plt.subplots(
        len(heights), 4, figsize=(13, height), squeeze=False, gridspec_kw={"height_ratios": heights}
    )
    for index, record in enumerate(report["images"]):
        sample = ROOT / record["output"]
        panels = (
            (f"Input: {record['original_id']}", "input.png"),
            ("Ground truth", "ground_truth.png"),
            ("Full MorphMamba — preliminary", "morphmamba_mask.png"),
            ("Green: TP / Red: FP / Blue: FN", "error_overlay.png"),
        )
        for col, (title, filename) in enumerate(panels):
            image = Image.open(sample / filename)
            axes[index, col].imshow(image, cmap="gray", vmin=0, vmax=255)
            axes[index, col].set_title(title, fontsize=10)
            axes[index, col].axis("off")
    fig.suptitle(
        f"{report['dataset']} | Full MorphMamba | checkpoint epoch {report['checkpoint_epoch']} | 7,618,069 parameters",
        fontsize=13,
        y=1 - 0.05 / height,
    )
    fig.text(0.5, 0.34 / height, report["phase"], ha="center", fontsize=10, color="#a00000")
    fig.text(
        0.5,
        0.1 / height,
        "Fixed threshold 0.5; complete original images. Other model predictions unavailable. Not a completed benchmark.",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.6 / height, bottom=0.7 / height, wspace=0.04, hspace=0.2)
    board = directory / f"{report['dataset']}_morphmamba_preview.png"
    fig.savefig(board, dpi=160, facecolor="white")
    plt.close(fig)
    return board


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--render-only", type=Path, help="Rebuild figures from an existing local preview folder")
    args = parser.parse_args()
    if args.render_only:
        directory = args.render_only.resolve()
        if not directory.is_relative_to(ROOT / "results/qualitative/full_model_previews"):
            raise ValueError("Preview directory must stay inside the project preview folder")
        for dataset in ("CRACK500", "DeepCrack537", "CFD"):
            report = json.loads((directory / dataset / "metadata.json").read_text())
            print(render_board(directory / dataset, report))
        return
    if args.samples < 1 or args.threads < 1:
        raise ValueError("Positive sample/thread counts required")
    os.chdir(ROOT)
    os.environ.update(
        MORPHMAMBA_SCAN_BACKEND="numba",
        MORPHMAMBA_THREADS=str(args.threads),
        NUMBA_CACHE_DIR=str(ROOT / ".cache/numba"),
        MPLCONFIGDIR=str(ROOT / "cache/matplotlib"),
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output = ROOT / "results/qualitative/full_model_previews" / stamp
    output.mkdir(parents=True)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection": "First test-manifest rows, before inspecting predictions; no threshold tuning",
        "threshold": 0.5,
        "tile": 512,
        "overlap": 64,
        "coverage": "Selected complete original-resolution images, not a full-dataset benchmark",
        "baseline_status": {name: "UNAVAILABLE: no trained checkpoint/prediction supplied" for name in BASELINES},
        "variant_status": {name: "UNAVAILABLE: no trained checkpoint/prediction supplied" for name in VARIANTS},
        "datasets": [],
    }
    for dataset in ("CRACK500", "DeepCrack537", "CFD"):
        source = ROOT / f"checkpoints/{dataset}/full_seed42/latest.pt"
        phase = "FULL-DATA TRAINING INCOMPLETE"
        if not source.exists():
            source = ROOT / f"checkpoints/{dataset}/overfit_full_seed42/latest.pt"
            phase = "TWO-CROP DIAGNOSTIC CHECKPOINT; FULL-DATA TRAINING NOT STARTED"
        directory = output / dataset
        directory.mkdir()
        snapshot = ROOT / ".cache/comparison_snapshots" / stamp / f"{dataset}.pt"
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        # Immutable local snapshot: preview inference never changes live weights.
        shutil.copy2(source, snapshot)
        model, metadata = load_checkpoint(snapshot, "cpu")
        assert model.config == ModelConfig()
        assert sum(p.numel() for p in model.parameters()) == 7618069
        rows = [
            row
            for row in load_manifest(ROOT / f"data/manifests/{dataset}.csv")
            if row["dataset"] == dataset and row["split"] == "test"
        ][: args.samples]
        report = {
            "dataset": dataset,
            "phase": phase,
            "parameters": 7618069,
            "source_checkpoint": str(source.relative_to(ROOT)),
            "checkpoint_sha256": sha256(snapshot),
            "checkpoint_epoch": metadata["epoch"],
            "images": [],
        }
        for index, row in enumerate(rows):
            image = Image.open(row["image_path"]).convert("RGB")
            truth = read_mask(
                Path(row["mask_path"]), row["foreground"], int(row["threshold"]) if row.get("threshold") else None
            )
            started = time.perf_counter()
            prediction = predict_image(model, image, "cpu", 512, 64)
            probability = prediction["probability"]
            if not np.isfinite(probability).all() or probability.shape != truth.shape:
                raise ValueError("Invalid real-model prediction")
            mask = probability >= 0.5
            overlay = np.asarray(image).copy()
            errors = np.zeros_like(overlay)
            errors[mask & truth] = (20, 220, 60)
            errors[mask & ~truth] = (255, 30, 30)
            errors[~mask & truth] = (20, 130, 255)
            marked = mask | truth
            overlay[marked] = (0.35 * overlay[marked] + 0.65 * errors[marked]).astype(np.uint8)
            sample_dir = directory / f"sample_{index + 1:02d}"
            sample_dir.mkdir()
            image.save(sample_dir / "input.png")
            Image.fromarray(truth.astype(np.uint8) * 255).save(sample_dir / "ground_truth.png")
            Image.fromarray(mask.astype(np.uint8) * 255).save(sample_dir / "morphmamba_mask.png")
            Image.fromarray((probability * 65535).round().astype(np.uint16)).save(sample_dir / "probability.png")
            Image.fromarray(overlay).save(sample_dir / "error_overlay.png")
            record = {
                "original_id": row["original_id"],
                "split": "test",
                "image_size": list(image.size),
                "image_sha256": sha256(Path(row["image_path"])),
                "mask_sha256": sha256(Path(row["mask_path"])),
                "seconds": time.perf_counter() - started,
                "output": str(sample_dir.relative_to(ROOT)),
            }
            report["images"].append(record)
            save_json(directory / "metadata.json", report)
            print(json.dumps({"dataset": dataset, "checkpoint_epoch": metadata["epoch"], **record}), flush=True)
        board = render_board(directory, report)
        report["comparison_image"] = str(board.relative_to(ROOT))
        save_json(directory / "metadata.json", report)
        summary["datasets"].append(report)
        save_json(output / "summary.json", summary)
        del model
    save_json(
        ROOT / "reports/training/latest_qualitative_preview.json", {"path": str(output.relative_to(ROOT)), **summary}
    )
    print(f"OUTPUT {output}", flush=True)


if __name__ == "__main__":
    main()
