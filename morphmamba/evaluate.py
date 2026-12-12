"""Generate held-out metrics, saved predictions and PR/confusion figures."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from morphmamba.datasets.data import audit_manifest_cached, load_manifest, read_mask, sha256
from morphmamba.inference.predict import export_prediction, load_checkpoint, predict_image
from morphmamba.metrics.evaluation import Sweep, confusion, count_metrics, geometry_metrics
from morphmamba.utils.reproducibility import save_json


def evaluate(
    checkpoint: Path,
    manifest: Path,
    dataset: str,
    output: Path,
    device: str = "cpu",
    split: str = "test",
    tile: int = 512,
    threshold: float | None = None,
    oracle: bool = False,
    resume_existing: bool = False,
    export_images: bool = True,
) -> dict:
    if output.exists() and not resume_existing:
        raise FileExistsError("Choose a new evaluation output directory")
    output.mkdir(parents=True, exist_ok=resume_existing)
    model, metadata = load_checkpoint(checkpoint, device)
    threshold = float(metadata.get("threshold", 0.5)) if threshold is None else threshold
    rows = [r for r in load_manifest(manifest) if r["dataset"] == dataset and r["split"] == split]
    if not rows:
        raise ValueError("No evaluation examples")
    audit = audit_manifest_cached(manifest, Path("cache/audits"))
    content_hash = hashlib.sha256(
        json.dumps([(row["image_sha256"], row["mask_sha256"]) for row in audit["annotations"]]).encode()
    ).hexdigest()
    identity = {
        "checkpoint_sha256": sha256(checkpoint),
        "manifest_sha256": sha256(manifest),
        "dataset_content_sha256": content_hash,
        "dataset": dataset,
        "split": split,
        "tile": tile,
        "threshold": threshold,
        "device": device,
        "original_ids": [row["original_id"] for row in rows],
        "oracle": oracle,
        "export_images": export_images,
    }
    identity_path = output / "evaluation_identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError("Evaluation resume identity changed")
        if (output / "metrics.json").exists():
            existing = json.loads((output / "metrics.json").read_text())
            if existing.get("images") == len(rows):
                return existing
    else:
        save_json(identity_path, identity)
    total: np.ndarray = np.zeros(4, np.int64)
    sweep, per_image, latencies = Sweep(), [], []
    partial_path = output / "partial.jsonl"
    if partial_path.exists():
        partial_records = []
        lines = partial_path.read_text().splitlines()
        for index, line in enumerate(lines):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if index != len(lines) - 1:
                    raise
                break
            if record["metrics"]["original_id"] != rows[index]["original_id"]:
                raise ValueError("Partial evaluation order changed")
            partial_records.append(record)
            total += np.asarray(record["counts"], dtype=np.int64)
            sweep.counts += np.asarray(record["sweep_counts"], dtype=np.int64)
            sweep.ois.append(record["ois"])
            per_image.append(record["metrics"])
            latencies.append(record["metrics"]["seconds"])
        if len(partial_records) != len(lines):
            partial_path.write_text("".join(json.dumps(record) + "\n" for record in partial_records))
    # Warmup is measured separately and excluded from latency statistics.
    if not per_image:
        predict_image(
            model, Image.open(rows[0]["image_path"]), device, tile, min(64, tile // 4), include_morphology=False
        )
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    for index, row in enumerate(rows[len(per_image) :], start=len(per_image)):
        save_json(
            output / "progress.json",
            {
                "stage": "held_out_test",
                "dataset": dataset,
                "completed_images": index,
                "total_images": len(rows),
                "original_id": row["original_id"],
            },
        )
        image = Image.open(row["image_path"]).convert("RGB")
        mask = read_mask(
            Path(row["mask_path"]), row["foreground"], int(row["threshold"]) if row.get("threshold") else None
        )
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        prediction = predict_image(model, image, device, tile, min(64, tile // 4), include_morphology=export_images)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        latencies.append(time.perf_counter() - start)
        binary = prediction["probability"] >= threshold
        counts = confusion(binary, mask)
        total += counts
        previous_sweep = sweep.counts.copy()
        sweep.update(prediction["probability"], mask)
        per_image.append(
            {
                "original_id": row["original_id"],
                **count_metrics(counts),
                **geometry_metrics(binary, mask),
                "seconds": latencies[-1],
                "brier_score": float(np.mean((prediction["probability"] - mask) ** 2)),
            }
        )
        if export_images:
            image_output = output / f"image_{index:04d}"
            if not image_output.exists():
                export_prediction(image, prediction, image_output, threshold, metadata)
        with partial_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "metrics": per_image[-1],
                        "counts": counts.tolist(),
                        "sweep_counts": (sweep.counts - previous_sweep).tolist(),
                        "ois": sweep.ois[-1],
                    }
                )
                + "\n"
            )
    curves = sweep.results(oracle=oracle)
    report = {
        "dataset": dataset,
        "split": split,
        "images": len(rows),
        "checkpoint_sha256": sha256(checkpoint),
        "manifest_sha256": sha256(manifest),
        "checkpoint_metadata": metadata,
        "deployment_threshold": threshold,
        "micro": count_metrics(total),
        "confusion_tp_fp_fn_tn": total.tolist(),
        "image_macro": {
            key: float(np.mean([r[key] for r in per_image]))
            for key in ("f1", "foreground_iou", "precision", "recall", "boundary_f1", "cldice")
        },
        "pr_auc_101_threshold_trapezoid": curves["pr_auc_101_threshold_trapezoid"],
        "boundary_tolerance_pixels": 2,
        "hd95_empty_protocol": "both empty=0; one empty=null; undefined count retained",
        "hd95_undefined_images": sum(r["hd95_undefined"] for r in per_image),
        "latency_seconds_p50": float(np.median(latencies)),
        "latency_seconds_p95": float(np.percentile(latencies, 95)),
        "fps_whole_image": 1 / float(np.mean(latencies)),
        "device": device,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated() if device.startswith("cuda") else 0,
        "flops": None,
        "flops_status": "NOT MEASURED; recurrence, scan/indexing need explicit accounting",
        "per_image": per_image,
        "resumable_evaluation": True,
        "prediction_exports": export_images,
    }
    if oracle:
        report["oracle_ods_pixel_micro_f1_101_grid"] = curves["best_micro_f1"]
        report["oracle_ois_image_macro_f1_101_grid"] = curves["ois_image_macro_f1"]
        report["oracle_protocol"] = "pixel threshold grid only; does not implement benchmark NMS/tolerance matching"
    save_json(output / "metrics.json", report)
    save_json(output / "pr_curve.json", {"thresholds": curves["thresholds"], "scores": curves["scores"]})
    import matplotlib
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pd.DataFrame(per_image).to_csv(output / "per_image.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].plot([s["recall"] for s in curves["scores"]], [s["precision"] for s in curves["scores"]])
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Pixel PR curve (101 thresholds)")
    tp, fp, fn, tn = total
    axes[1].imshow([[tn, fp], [fn, tp]], cmap="Blues")
    for y, values in enumerate([[tn, fp], [fn, tp]]):
        for x, value in enumerate(values):
            axes[1].text(x, y, str(value), ha="center", va="center")
    axes[1].set(
        xlabel="Prediction", ylabel="Ground truth", xticks=[0, 1], yticks=[0, 1], title="Pixel confusion matrix"
    )
    fig.tight_layout()
    fig.savefig(output / "evaluation.png", dpi=160)
    plt.close(fig)
    save_json(
        output / "progress.json",
        {"stage": "completed", "dataset": dataset, "completed_images": len(rows), "total_images": len(rows)},
    )
    return report
