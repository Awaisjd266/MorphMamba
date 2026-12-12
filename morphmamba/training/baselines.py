"""Checkpointed, complete-manifest baseline training and validation selection."""

import hashlib
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from morphmamba.datasets.data import CrackDataset, audit_manifest_cached, sha256
from morphmamba.metrics.evaluation import confusion, count_metrics
from morphmamba.models.baselines import build_baseline
from morphmamba.training.engine import TrainConfig, learning_rate_factor, validate
from morphmamba.training.losses import segmentation_loss
from morphmamba.utils.reproducibility import commit_sha, restore_rng, rng_state, save_json, seed_everything

LOGGER = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]


def baseline_loss(output, target, model_id):
    heads = output.get("supervision_logits", [output["logits"]])
    segmentation = segmentation_loss(output["logits"], target)
    if model_id == "secrackseg":
        weights = 1 + 5 * (F.avg_pool2d(target, 31, stride=1, padding=15) - target).abs()
        values = []
        for logits in heads:
            bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weights).sum(
                (2, 3)
            ) / weights.sum((2, 3))
            probability = logits.sigmoid()
            intersection = (probability * target * weights).sum((2, 3))
            union = ((probability + target) * weights).sum((2, 3))
            values.append((bce + 1 - (intersection + 1) / (union - intersection + 1)).mean())
        loss = sum(values)
    else:
        loss = sum(segmentation_loss(head, target) for head in heads) / len(heads)
    return loss, {"seg_bce_dice": segmentation, "optimization_loss": loss}


def train_baseline(
    model_id,
    dataset,
    output: Path,
    config: TrainConfig,
    device="cpu",
    overfit=False,
    stop_after_epoch=None,
    validate_every=5,
    initial_seed42=False,
):
    manifest = ROOT / f"data/manifests/{dataset}.csv"
    audit = audit_manifest_cached(manifest, ROOT / "cache/audits")
    registry = json.loads((ROOT / "configs/baselines/registry.json").read_text())
    spec = {key: value for key, value in registry["models"][model_id].items() if key not in ("device", "verification")}
    seed_everything(42)
    torch.set_num_threads(2 if device.startswith("cuda") else 4)
    checkpoint_path = output / "latest.pt"
    resumed = checkpoint_path.exists()
    model = build_baseline(model_id, initialize_pretrained=not resumed).to(device)
    if sum(p.numel() for p in model.parameters()) != spec["parameters"]:
        raise ValueError("Architecture parameter count differs from the verified registry")
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: learning_rate_factor(epoch, config))
    generator = torch.Generator().manual_seed(42)
    epoch_start, best, threshold, step = 0, -1.0, 0.5, 0
    snapshot = None
    if resumed:
        snapshot = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        for key, expected in (
            ("model_id", model_id),
            ("dataset", dataset),
            ("train_config", asdict(config)),
            ("manifest_sha256", sha256(manifest)),
            ("model_spec", spec),
        ):
            if snapshot[key] != expected:
                raise ValueError(f"Resume mismatch: {key}")
        model.load_state_dict(snapshot["model"])
        optimizer.load_state_dict(snapshot["optimizer"])
        scheduler.load_state_dict(snapshot["scheduler"])
        restore_rng(snapshot["rng"])
        generator.set_state(snapshot["sampler_rng"])
        epoch_start, best, threshold, step = (
            snapshot["epoch"],
            snapshot["best_f1"],
            snapshot["threshold"],
            snapshot["step"],
        )
    gate_path = output.parent / "overfit_gate.json"
    if not overfit and not initial_seed42:
        gate = json.loads(gate_path.read_text()) if gate_path.exists() else {}
        if not gate.get("passed") or gate.get("model_spec") != spec or gate.get("manifest_sha256") != sha256(manifest):
            raise ValueError("A matching passing full-width, real-data diagnostic is required")
    if not overfit and initial_seed42:
        verification = ROOT / f"reports/verification/baselines/{model_id}_{device}_{config.patch_size}.json"
        checked = json.loads(verification.read_text()) if verification.exists() else {}
        if not checked.get("passed") or checked.get("parameters") != spec["parameters"]:
            raise ValueError("Initial seed-42 training requires the matching full-size finite-gradient verification")
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "model_id": model_id,
        "model_spec": spec,
        "dataset": dataset,
        "seed": 42,
        "manifest_sha256": audit["manifest_sha256"],
        "train_config": asdict(config),
        "device": device,
        "source_commit": commit_sha(),
        "source_tree_sha256": hashlib.sha256(
            b"".join(
                str(path.relative_to(ROOT)).encode() + path.read_bytes()
                for path in sorted((ROOT / "morphmamba").rglob("*.py"))
            )
        ).hexdigest(),
        "validation_every": validate_every,
        "loss_protocol": "sum of 3 weighted BCE/IoU heads"
        if model_id == "secrackseg"
        else "mean BCE+Dice over main/auxiliary logits",
        "singleton_bn": "running-statistics fallback only for N*H*W=1",
        "initial_seed42": initial_seed42,
    }
    save_json(output / "run.json", report)
    data = CrackDataset(
        manifest,
        "train",
        config.patch_size,
        augment=not overfit,
        dataset=dataset,
        foreground_crop=overfit,
        include_geometry=False,
    )
    data = Subset(data, list(range(min(2, len(data))))) if overfit else data
    positive = [int(data[index]["mask"].sum()) for index in range(len(data))] if overfit else []
    if overfit and not all(value > 0 for value in positive):
        raise ValueError("Diagnostic crops must contain crack pixels")
    loader = DataLoader(data, batch_size=1, shuffle=not overfit, generator=generator, num_workers=0)
    history = output / "epochs.jsonl"
    records = (
        [json.loads(line) for line in history.read_text().splitlines() if line.strip()] if history.exists() else []
    )
    committed = [r for r in records if r["epoch"] <= epoch_start]
    if snapshot and snapshot.get("last_epoch_record") and (not committed or committed[-1]["epoch"] < epoch_start):
        committed.append(snapshot["last_epoch_record"])
    if len(records) != len(committed):
        temporary = history.with_suffix(".pending.jsonl")
        temporary.write_text("".join(json.dumps(r) + "\n" for r in committed))
        temporary.replace(history)
    initial_loss = snapshot.get("initial_loss") if snapshot else (committed[0]["loss"] if committed else None)
    final_loss = committed[-1]["loss"] if committed else None
    f1 = committed[-1]["train_micro"]["f1"] if committed else 0.0
    completed = epoch_start
    target = min(config.epochs, stop_after_epoch) if stop_after_epoch else config.epochs
    for epoch in range(epoch_start, target):
        started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        sums: dict[str, float] = {}
        samples = 0
        counts: np.ndarray = np.zeros(4, np.int64)
        for index, batch in enumerate(loader):
            save_json(
                output / "progress.json",
                {
                    "stage": "forward_backward",
                    "model_id": model_id,
                    "dataset": dataset,
                    "completed_epochs": epoch,
                    "current_epoch": epoch + 1,
                    "target_epochs": config.epochs,
                    "completed_batches": index,
                    "batches_per_epoch": len(loader),
                    "device": device,
                },
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            prediction = model(batch["image"])
            loss, components = baseline_loss(prediction, batch["mask"], model_id)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite baseline loss")
            group = (index // config.effective_batch) * config.effective_batch
            denominator = min(config.effective_batch, len(data) - group)
            (loss / denominator).backward()
            if (index + 1) % config.effective_batch == 0 or index + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
            samples += 1
            for name, value in {"loss": loss, **components}.items():
                sums[name] = sums.get(name, 0.0) + float(value.detach())
            counts += confusion(
                prediction["logits"].detach().sigmoid().cpu().numpy() >= 0.5, batch["mask"].cpu().numpy() > 0.5
            )
            LOGGER.info(
                "model=%s dataset=%s epoch=%d batch=%d/%d loss=%.6f",
                model_id,
                dataset,
                epoch + 1,
                index + 1,
                len(loader),
                float(loss.detach()),
            )
        final_loss = sums["loss"] / samples
        initial_loss = final_loss if initial_loss is None else initial_loss
        f1 = count_metrics(counts)["f1"]
        validation_due = not overfit and (epoch == 0 or (epoch + 1) % validate_every == 0 or epoch + 1 == config.epochs)
        if validation_due:
            save_json(
                output / "progress.json",
                {
                    "stage": "validation",
                    "model_id": model_id,
                    "dataset": dataset,
                    "completed_epochs": epoch,
                    "current_epoch": epoch + 1,
                    "target_epochs": config.epochs,
                },
            )
        scores, selected = (
            (count_metrics(counts), 0.5)
            if overfit
            else (
                validate(model, manifest, dataset, device, config.patch_size) if validation_due else (None, threshold)
            )
        )
        improved = scores is not None and scores["f1"] > best
        if scores is not None:
            best, threshold = max(best, scores["f1"]), selected
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        record = {
            "epoch": epoch + 1,
            "step": step,
            "lr": lr,
            **{k: v / samples for k, v in sums.items()},
            "train_micro": count_metrics(counts),
            "validation_micro": None if overfit else scores,
            "threshold": threshold,
            "training_images_seen": samples,
            "elapsed_seconds": time.perf_counter() - started,
        }
        snapshot = {
            "model": model.state_dict(),
            "model_id": model_id,
            "model_spec": spec,
            "train_config": asdict(config),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": rng_state(),
            "sampler_rng": generator.get_state(),
            "epoch": epoch + 1,
            "step": step,
            "best_f1": best,
            "threshold": threshold,
            "dataset": dataset,
            "seed": 42,
            "manifest_sha256": sha256(manifest),
            "validation_every": validate_every,
            "source_commit": report["source_commit"],
            "source_tree_sha256": report["source_tree_sha256"],
            "initial_loss": initial_loss,
            "last_epoch_record": record,
            "status": "DIAGNOSTIC ONLY" if overfit else "full-data training; convergence not established",
        }
        temporary = output / "latest.pending.pt"
        torch.save(snapshot, temporary)
        temporary.replace(checkpoint_path)
        with history.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if improved:
            temporary = output / "best.pending.pt"
            torch.save(snapshot, temporary)
            temporary.replace(output / "best.pt")
        completed = epoch + 1
        save_json(
            output / "progress.json",
            {
                "stage": "epoch_checkpoint_saved",
                "model_id": model_id,
                "dataset": dataset,
                "completed_epochs": completed,
                "target_epochs": config.epochs,
                "joint_loss": final_loss,
                "train_micro_f1": f1,
                "validation_micro_f1": scores["f1"] if validation_due and scores is not None else None,
            },
        )
        LOGGER.info(
            "COMPLETED %s %s epoch=%d loss=%.6f f1=%.6f seconds=%.1f",
            model_id,
            dataset,
            completed,
            final_loss,
            f1,
            record["elapsed_seconds"],
        )
        if overfit and final_loss < 0.6 * initial_loss and f1 >= 0.8:
            break
    passed = bool(overfit and initial_loss and final_loss is not None and final_loss < 0.6 * initial_loss and f1 >= 0.8)
    report.update(
        completed_epochs=completed,
        initial_loss=initial_loss,
        final_loss=final_loss,
        train_f1=f1,
        status="diagnostic" if overfit else ("training_completed" if completed == config.epochs else "epoch_paused"),
    )
    if overfit:
        report["passed"] = passed
    save_json(output / "summary.json", report)
    if overfit and (passed or completed == config.epochs):
        save_json(gate_path, report)
    return report
