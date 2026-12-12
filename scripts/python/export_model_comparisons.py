"""Generate matched-image figures from real full-data training checkpoints.

Every baseline/ablation column precedes Full MorphMamba. Missing predictions are
explicitly pending. The case manifest is fixed before training outcomes are seen.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import matplotlib
import numpy as np
from filelock import FileLock
from PIL import Image

from morphmamba.datasets.data import load_manifest, sha256
from morphmamba.inference.predict import load_checkpoint, overlay_image, predict_image
from morphmamba.models.baselines import BASELINE_IDS, DISPLAY_NAMES
from morphmamba.utils.reproducibility import save_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ("cnn", "ssm", "plain", "generic", "morph")
ORDER = (*BASELINE_IDS, *VARIANTS, "full")
BASELINE_ORDER = (*BASELINE_IDS, "full")
ERROR_COLORS = {
    "Correct crack": (78, 213, 218),
    "False positive": (255, 155, 46),
    "Missed crack": (239, 108, 176),
}


def training_output(model_id, dataset):
    if model_id in BASELINE_IDS:
        return ROOT / f"checkpoints/baselines/{model_id}/{dataset}/full_seed42"
    if model_id == "full":
        return ROOT / f"checkpoints/{dataset}/full_seed42"
    return ROOT / f"checkpoints/ablations/{model_id}/{dataset}/full_seed42"


def resolve_cases(rows, cases, dataset):
    """Original IDs can identify groups of different test images."""
    matches = []
    for case in cases:
        matching = [
            row
            for row in rows
            if row["dataset"] == dataset
            and row["split"] == "test"
            and row["original_id"] == case["original_id"]
            and sha256(Path(row["image_path"])) == case["image_sha256"]
            and sha256(Path(row["mask_path"])) == case["mask_sha256"]
        ]
        if not matching:
            raise ValueError(f"No unchanged test image and mask match {dataset}/{case['original_id']}")
        matches.append(matching[0])
    return matches


def error_overlay(image, truth, prediction):
    """Blend the saved binary mask categories onto the original test image."""
    if image.shape[:2] != truth.shape or truth.shape != prediction.shape:
        raise ValueError("Input, label, and prediction must share pixel coordinates")
    display = image.copy()
    regions = (prediction & truth, prediction & ~truth, ~prediction & truth)
    for region, color in zip(regions, ERROR_COLORS.values(), strict=True):
        display[region] = (0.2 * display[region] + 0.8 * np.asarray(color)).astype(np.uint8)
    return display


def render_enhanced(directory, dataset, cases, *, detections_only=False):
    sources = {}
    case_ids = [case["original_id"] for case in cases]
    image_hashes = [case["image_sha256"] for case in cases]
    for model_id in BASELINE_ORDER:
        path = directory / model_id / "prediction_source.json"
        if path.is_file():
            source = json.loads(path.read_text(encoding="utf-8"))
            if source["case_ids"] != case_ids or source.get("case_image_sha256", image_hashes) != image_hashes:
                raise ValueError(f"Saved {model_id} predictions do not match the fixed {dataset} test images")
            sources[model_id] = source
    complete = all(sources.get(key, {}).get("completed_training_epochs", 0) >= 150 for key in BASELINE_ORDER)
    status = "All 150-epoch runs complete" if complete else "Interim predictions · training in progress"
    names = {**DISPLAY_NAMES, "secrackseg": "SECrackSeg (reimplementation)", "full": "Full MorphMamba"}
    for index, case in enumerate(cases, start=1):
        case_dir = directory / f"case_{index:02d}"
        with Image.open(case_dir / "input.png") as input_file:
            original_photo = input_file.convert("RGB")
            original = np.asarray(original_photo)
        with Image.open(case_dir / "ground_truth.png") as mask_file:
            truth = np.asarray(mask_file) != 0
        aspect = original.shape[0] / original.shape[1]
        height = max(6.2, 4.3 * aspect + 2.3)
        fig, axes = plt.subplots(2, 5, figsize=(15.5, height), facecolor="#f3f7fa")
        fig.subplots_adjust(
            left=0.026, right=0.974, bottom=0.9 / height, top=1 - 1.18 / height, hspace=0.34, wspace=0.075
        )
        axes[0, 0].imshow(original)
        axes[0, 0].set_title("Original image", fontsize=12, loc="left", pad=10)
        axes[1, 0].imshow(truth, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[1, 0].set_title("Ground truth", fontsize=12, loc="left", pad=10)
        for position, model_id in enumerate(BASELINE_ORDER):
            row, col = divmod(position, 4)
            ax = axes[row, col + 1]
            ax.set_title(
                names[model_id], loc="left", fontsize=11, pad=10, color="#14624d" if model_id == "full" else "#14263b"
            )
            if model_id in sources:
                mask_path = directory / model_id / f"case_{index:02d}_mask.png"
                with Image.open(mask_path) as mask_file:
                    prediction = np.asarray(mask_file) != 0
                if detections_only:
                    if prediction.shape != original.shape[:2]:
                        raise ValueError("Predicted cracks must align with the original image")
                    display = overlay_image(original_photo, prediction)
                else:
                    display = error_overlay(original, truth, prediction)
                ax.imshow(display, interpolation="nearest")
                meta = sources[model_id]
                ax.text(
                    0,
                    -0.035,
                    f"Trained {meta['completed_training_epochs']}/150 · checkpoint {meta['checkpoint_epoch']}",
                    transform=ax.transAxes,
                    va="top",
                    fontsize=9,
                    color="#354e62",
                )
                if detections_only:
                    ax.text(
                        1,
                        0.025,
                        f"{np.mean(prediction):.1%} marked as crack",
                        transform=ax.transAxes,
                        va="bottom",
                        ha="right",
                        fontsize=8,
                        color="#14263b",
                        bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none", "pad": 3},
                    )
            else:
                # Match the real panel aspect ratio without displaying a substitute mask.
                ax.set_box_aspect(aspect)
                ax.set_facecolor("#e7edf2")
                ax.text(
                    0.5,
                    0.5,
                    "Prediction pending",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="#425668",
                )
        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])
            for edge in ax.spines.values():
                edge.set_color("#cad5df")
                edge.set_linewidth(0.75)
        fig.text(
            0.026,
            1 - 0.27 / height,
            f"{dataset}  ·  {case.get('image_name', case['original_id'])}",
            fontsize=19,
            weight="bold",
            color="#14263b",
            va="top",
        )
        fig.text(0.026, 1 - 0.64 / height, status, fontsize=10, color="#425668", va="top")
        legend = (
            [Patch(facecolor="#ff2828", alpha=0.45, label="Model-detected crack pixels")]
            if detections_only
            else [Patch(facecolor=np.asarray(color) / 255, label=label) for label, color in ERROR_COLORS.items()]
        )
        fig.legend(
            handles=legend,
            loc="lower left",
            bbox_to_anchor=(0.02, 0.28 / height),
            ncol=3,
            frameon=False,
            fontsize=10,
        )
        prefix = "original_color" if detections_only else "enhanced"
        target = directory / f"{prefix}_case_{index:02d}.png"
        temporary = target.with_suffix(".pending.png")
        fig.savefig(temporary, dpi=180)
        plt.close(fig)
        temporary.replace(target)


def render(dataset, cases):
    directory = ROOT / f"results/qualitative/model_comparisons/{dataset}"
    names = {**DISPLAY_NAMES, **{key: f"MorphMamba {key}" for key in VARIANTS}, "full": "Full MorphMamba (ours)"}
    available = [name for name in ORDER if name == "full" or (directory / name / "prediction_source.json").exists()]
    groups = {
        "all_models": list(ORDER),
        "published_baselines": BASELINE_ORDER,
        "ablations": [*VARIANTS, "full"],
        "available_models": available,
    }
    for group, models in groups.items():
        if not models:
            continue
        columns = len(models) + 2
        aspect = [case["height"] / case["width"] for case in cases]
        heights = [2.4 * value + 0.4 for value in aspect]
        height = sum(heights) + 1.1
        fig, axes = plt.subplots(
            len(cases), columns, figsize=(2.6 * columns, height), squeeze=False, gridspec_kw={"height_ratios": heights}
        )
        complete = True
        for row, case in enumerate(cases):
            for col, filename in ((0, "input.png"), (1, "ground_truth.png")):
                axes[row, col].imshow(
                    Image.open(directory / f"case_{row + 1:02d}" / filename), cmap="gray", vmin=0, vmax=255
                )
                axes[row, col].set_title(
                    f"Input\n{case.get('image_name', case['original_id'])}" if col == 0 else "Ground truth", fontsize=10
                )
            for col, model_id in enumerate(models, start=2):
                model_dir = directory / model_id
                meta_path = model_dir / "prediction_source.json"
                if meta_path.exists():
                    meta = json.loads(meta_path.read_text())
                    with Image.open(model_dir / f"case_{row + 1:02d}_mask.png") as mask_file:
                        mask = np.array(mask_file)
                    axes[row, col].imshow(mask, cmap="gray", vmin=0, vmax=255)
                    positive = np.count_nonzero(mask) / mask.size
                    if positive >= 0.999 or positive == 0:
                        axes[row, col].text(
                            0.5,
                            0.04,
                            f"{positive:.2%} predicted crack",
                            transform=axes[row, col].transAxes,
                            ha="center",
                            va="bottom",
                            fontsize=8,
                            color="#202020",
                            bbox={"facecolor": "#f4f4f4", "edgecolor": "#aaa", "alpha": 0.92},
                        )
                    label = f"{names[model_id]}\ntrain {meta['completed_training_epochs']}/150; best {meta['checkpoint_epoch']}"
                    complete = complete and meta["completed_training_epochs"] >= 150
                else:
                    axes[row, col].set_facecolor("#eeeeee")
                    axes[row, col].text(
                        0.5, 0.5, "PENDING TRAINING\nNo prediction available", ha="center", va="center", fontsize=10
                    )
                    label, complete = names[model_id], False
                axes[row, col].set_title(label, fontsize=9, color="#125a23" if model_id == "full" else "black")
            for ax in axes[row]:
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_color("#a1a1a1")
                    spine.set_linewidth(0.6)
        status = "150-EPOCH TRAINING COMPLETE" if complete else "PROVISIONAL — TRAINING INCOMPLETE"
        fig.suptitle(f"{dataset}: same held-out images | {status} | MorphMamba last", fontsize=13, y=1 - 0.05 / height)
        fig.text(
            0.5,
            0.22 / height,
            "White marks crack pixels. Masks use validation-selected thresholds. Each row shows the same held-out image for every model.",
            ha="center",
            fontsize=10,
        )
        fig.subplots_adjust(
            left=0.008, right=0.992, top=1 - 0.75 / height, bottom=0.65 / height, wspace=0.07, hspace=0.28
        )
        target = directory / f"{group}_comparison.png"
        temporary = directory / f"{group}_comparison.pending.png"
        fig.savefig(temporary, dpi=150, facecolor="white")
        plt.close(fig)
        temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", choices=ORDER)
    mode.add_argument("--render-enhanced", action="store_true", help="Render color overlays from saved masks")
    mode.add_argument("--render-original", action="store_true", help="Highlight detections on original-color photos")
    parser.add_argument("--dataset", choices=("CFD", "DeepCrack537", "CRACK500"), required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.update(
        MORPHMAMBA_SCAN_BACKEND="numba",
        MORPHMAMBA_THREADS=str(args.threads),
        NUMBA_CACHE_DIR=str(ROOT / ".cache/numba"),
    )
    cases = json.loads((ROOT / "configs/evaluation/comparison_cases.json").read_text())[args.dataset]
    rows = resolve_cases(load_manifest(ROOT / f"data/manifests/{args.dataset}.csv"), cases, args.dataset)
    cases = [dict(case, image_name=Path(row["image_path"]).name) for case, row in zip(cases, rows, strict=True)]
    directory = ROOT / f"results/qualitative/model_comparisons/{args.dataset}"
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / ".export.lock")):
        if args.render_enhanced or args.render_original:
            render_enhanced(directory, args.dataset, cases, detections_only=args.render_original)
        else:
            export(args.model, args.dataset, directory, rows, cases)


def export(model_id, dataset, directory, rows, cases):
    from morphmamba.datasets.data import read_mask

    for index, row in enumerate(rows):
        sample = directory / f"case_{index + 1:02d}"
        sample.mkdir(exist_ok=True)
        Image.open(row["image_path"]).convert("RGB").save(sample / "input.png")
        truth = read_mask(
            Path(row["mask_path"]), row["foreground"], int(row["threshold"]) if row.get("threshold") else None
        )
        Image.fromarray(truth.astype(np.uint8) * 255).save(sample / "ground_truth.png")
    training = training_output(model_id, dataset)
    summary = json.loads((training / "summary.json").read_text())
    if summary.get("completed_epochs", 0) < 1:
        raise ValueError("A complete full-data epoch is required; diagnostic checkpoints are excluded")
    checkpoint = training / "best.pt"
    digest = sha256(checkpoint)
    model_dir = directory / model_id
    model_dir.mkdir(exist_ok=True)
    meta_path = model_dir / "prediction_source.json"
    previous = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    case_hashes = [case["image_sha256"] for case in cases]
    changed = previous.get("checkpoint_sha256") != digest or previous.get("case_image_sha256") not in (
        None,
        case_hashes,
    )
    if changed:
        snapshot = ROOT / f".cache/comparison_snapshots/full_data/{model_id}_{dataset}.pt"
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(checkpoint, snapshot)
        if sha256(snapshot) != digest:
            raise ValueError("Checkpoint changed during preview snapshot")
        model, metadata = load_checkpoint(snapshot, "cpu")
        threshold = float(metadata["threshold"])
        for index, case in enumerate(cases):
            image = Image.open(directory / f"case_{index + 1:02d}/input.png").convert("RGB")
            probability = predict_image(model, image, "cpu", 512, 64, include_morphology=False)["probability"]
            if not np.isfinite(probability).all():
                raise ValueError("Non-finite model prediction")
            Image.fromarray((probability >= threshold).astype(np.uint8) * 255).save(
                model_dir / f"case_{index + 1:02d}_mask.png"
            )
            Image.fromarray((probability * 65535).round().astype(np.uint16)).save(
                model_dir / f"case_{index + 1:02d}_probability.png"
            )
        previous = {
            "model_id": model_id,
            "dataset": dataset,
            "checkpoint_sha256": digest,
            "checkpoint_epoch": metadata["epoch"],
            "threshold": threshold,
            "case_ids": [case["original_id"] for case in cases],
            "scope": "full-data training checkpoint; fixed selected held-out examples",
        }
    previous["completed_training_epochs"] = summary["completed_epochs"]
    previous["case_image_sha256"] = case_hashes
    previous["case_image_names"] = [case["image_name"] for case in cases]
    save_json(meta_path, previous)
    render(dataset, cases)
    if model_id in BASELINE_ORDER and (
        changed
        or summary["completed_epochs"] == 150
        or not (directory / "enhanced_case_01.png").exists()
        or not (directory / "original_color_case_01.png").exists()
    ):
        render_enhanced(directory, dataset, cases)
        render_enhanced(directory, dataset, cases, detections_only=True)
    print(json.dumps(previous), flush=True)


if __name__ == "__main__":
    main()
