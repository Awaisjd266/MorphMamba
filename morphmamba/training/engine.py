"""AdamW/AMP/accumulation training with epoch-boundary deterministic resume."""

import hashlib
import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from morphmamba.datasets.data import CrackDataset, audit_manifest_cached, load_manifest, read_mask, sha256
from morphmamba.inference.predict import predict_image
from morphmamba.metrics.evaluation import Sweep, confusion, count_metrics
from morphmamba.models.network import ModelConfig, MorphMamba
from morphmamba.training.losses import complete_loss
from morphmamba.utils.reproducibility import commit_sha, restore_rng, rng_state, save_json, seed_everything

LOGGER = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    epochs: int = 150
    patch_size: int = 512
    effective_batch: int = 8
    microbatch: int = 1
    lr: float = 1e-4
    weight_decay: float = 1e-4
    warmup: int = 5
    workers: int = 0
    amp: str = "off"

    def __post_init__(self) -> None:
        if min(self.epochs, self.patch_size, self.effective_batch, self.microbatch) < 1:
            raise ValueError("Epochs, patch and batches must be positive")
        if self.patch_size < 32 or self.effective_batch % self.microbatch:
            raise ValueError("patch >=32; effective_batch must be divisible by microbatch")
        if self.amp not in ("off", "fp16", "bf16") or self.workers < 0 or self.lr <= 0:
            raise ValueError("Invalid AMP, workers or learning rate")


def learning_rate_factor(epoch: int, config: TrainConfig) -> float:
    if epoch < config.warmup:
        return (epoch + 1) / max(config.warmup, 1)
    phase = min((epoch - config.warmup) / max(config.epochs - config.warmup, 1), 1.0)
    return 0.5 * (1 + math.cos(math.pi * phase))


def validate(model: torch.nn.Module, manifest: Path, dataset: str, device: str, tile: int) -> tuple[dict, float]:
    model.eval()
    sweep = Sweep()
    rows = [row for row in load_manifest(manifest) if row["split"] == "val" and row["dataset"] == dataset]
    if not rows:
        raise ValueError("Validation set is required and must be distinct from training")
    for row in rows:
        prediction = predict_image(
            model, Image.open(row["image_path"]), device, tile, min(64, tile // 4), include_morphology=False
        )
        mask = read_mask(
            Path(row["mask_path"]), row["foreground"], int(row["threshold"]) if row.get("threshold") else None
        )
        sweep.update(prediction["probability"], mask)
    result = sweep.results()
    best = int(np.argmax([score["f1"] for score in result["scores"]]))
    return result["scores"][best], result["selected_threshold"]


def train(
    manifest: Path,
    output: Path,
    dataset: str,
    seed: int,
    model_config: ModelConfig,
    config: TrainConfig,
    device: str = "cpu",
    resume: Path | None = None,
    overfit: bool = False,
    dry_run: bool = False,
    stop_after_epoch: int | None = None,
    deadline_utc: str | None = None,
    early_stop_overfit: bool = False,
    validate_every: int = 1,
    initial_seed42: bool = False,
) -> dict:
    if validate_every < 1:
        raise ValueError("Validation interval must be positive")
    audit = audit_manifest_cached(manifest, Path("cache/audits"))
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; select --device cpu")
    if config.amp != "off" and (
        not device.startswith("cuda") or (config.amp == "bf16" and not torch.cuda.is_bf16_supported())
    ):
        raise ValueError("Requested AMP is unsupported on this device; use --amp off")
    seed_everything(seed)
    torch.set_num_threads(int(os.environ.get("MORPHMAMBA_THREADS", "4")))
    model = MorphMamba(model_config).to(device)
    report = {
        **model.metadata(),
        "train_config": asdict(config),
        "dataset": dataset,
        "seed": seed,
        "manifest_sha256": audit["manifest_sha256"],
        "device": device,
        "dry_run": dry_run,
        "source_commit": commit_sha(),
        "source_tree_sha256": hashlib.sha256(
            b"".join(
                str(path.relative_to(Path(__file__).resolve().parents[1])).encode() + path.read_bytes()
                for path in sorted(Path(__file__).resolve().parents[1].rglob("*.py"))
            )
        ).hexdigest(),
        "execution": {
            "scan_backend": os.environ.get("MORPHMAMBA_SCAN_BACKEND", "reference"),
            "activation_checkpointing": os.environ.get("MORPHMAMBA_CHECKPOINT", "on"),
            "cpu_threads": torch.get_num_threads(),
            "deadline_utc": deadline_utc,
            "validation_every": validate_every,
        },
    }
    if dry_run:
        return report
    gate = output.parent / f"{dataset}_overfit.json"
    if not overfit and not initial_seed42:
        gate_info = json.loads(gate.read_text()) if gate.exists() else {}
        if (
            not gate_info.get("passed")
            or gate_info.get("model_config") != json.loads(json.dumps(asdict(model_config)))
            or gate_info.get("train_config", {}).get("patch_size") != config.patch_size
            or gate_info.get("manifest_sha256") != audit["manifest_sha256"]
        ):
            raise ValueError(f"Run --overfit with the same model, patch size and manifest first: {gate}")
    if not overfit and initial_seed42:
        verification = Path(f"reports/verification/comparison_models/{model_config.variant}_{device}_512.json")
        checked = json.loads(verification.read_text()) if verification.exists() else {}
        if (
            seed != 42
            or not checked.get("passed")
            or checked.get("model_config") != json.loads(json.dumps(asdict(model_config)))
        ):
            raise ValueError("Initial seed-42 training requires matching full-size finite-gradient verification")
        report["initial_seed42"] = True
    if output.exists() and any(output.iterdir()) and resume is None:
        raise FileExistsError("Output contains existing work. Use a new path or --resume.")
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "run.json", report)
    dataset_object = CrackDataset(
        manifest, "train", config.patch_size, augment=not overfit, dataset=dataset, foreground_crop=overfit
    )
    training_data = Subset(dataset_object, list(range(min(2, len(dataset_object))))) if overfit else dataset_object
    positive_counts = [int(training_data[i]["mask"].sum()) for i in range(len(training_data))] if overfit else []
    if overfit:
        report["foreground_pixels_per_fixture"] = positive_counts
        report["fixture_original_ids"] = [row["original_id"] for row in dataset_object.rows[: len(training_data)]]
        save_json(output / "run.json", report)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: learning_rate_factor(epoch, config))
    scaler = torch.amp.GradScaler("cuda", enabled=config.amp == "fp16")
    epoch_start, best, threshold, step = 0, -1.0, 0.5, 0
    generator = torch.Generator().manual_seed(seed)
    if resume:
        snapshot = torch.load(resume, map_location="cpu", weights_only=True)
        if snapshot["manifest_sha256"] != sha256(manifest) or snapshot["model_config"] != asdict(model_config):
            raise ValueError("Resume manifest or model configuration differs")
        if snapshot["dataset"] != dataset or snapshot["seed"] != seed or snapshot["train_config"] != asdict(config):
            raise ValueError("Resume dataset, seed or training configuration differs")
        model.load_state_dict(snapshot["model"])
        optimizer.load_state_dict(snapshot["optimizer"])
        scheduler.load_state_dict(snapshot["scheduler"])
        scaler.load_state_dict(snapshot["scaler"])
        restore_rng(snapshot["rng"])
        generator.set_state(snapshot["sampler_rng"])
        epoch_start, step = snapshot["epoch"], snapshot["step"]
        best, threshold = snapshot["best_f1"], snapshot["threshold"]
        if epoch_start >= config.epochs and (output / "summary.json").exists():
            existing_summary = json.loads((output / "summary.json").read_text())
            if existing_summary.get("completed_epochs") == config.epochs:
                return existing_summary
    loader = DataLoader(
        training_data,
        batch_size=config.microbatch,
        shuffle=not overfit,
        num_workers=config.workers,
        generator=generator,
        pin_memory=device.startswith("cuda"),
    )
    history_path = output / "epochs.jsonl"
    initial_loss, final_loss, final_train_f1 = None, None, 0.0
    if epoch_start and history_path.exists():
        records = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        # A hard stop may occur after logging an epoch but before its atomic
        # checkpoint replacement. Discard such uncommitted log records.
        committed = [record for record in records if record["epoch"] <= epoch_start]
        if len(committed) != len(records):
            temporary_history = history_path.with_suffix(".pending.jsonl")
            temporary_history.write_text("".join(json.dumps(record) + "\n" for record in committed), encoding="utf-8")
            temporary_history.replace(history_path)
        if committed:
            initial_loss = float(committed[0]["loss"])
            final_loss = float(committed[-1]["loss"])
            final_train_f1 = float(committed[-1]["train_micro"]["f1"])
    deadline = datetime.fromisoformat(deadline_utc).timestamp() if deadline_utc else float("inf")
    completed_epochs = epoch_start
    gate_passed = False
    epoch_limit = min(config.epochs, stop_after_epoch) if stop_after_epoch is not None else config.epochs
    for epoch in range(epoch_start, epoch_limit):
        start = time.perf_counter()
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        model.train()
        totals: dict[str, float] = {}
        counts: np.ndarray = np.zeros(4, np.int64)
        samples = 0
        optimizer.zero_grad(set_to_none=True)
        accumulation = config.effective_batch // config.microbatch
        eta = float(np.clip(((epoch + 1) - 20) / 30, 0, 1))
        for index, batch in enumerate(loader):
            if time.time() >= deadline:
                report.update(
                    status="time_budget_paused",
                    completed_epochs=completed_epochs,
                    incomplete_epoch=epoch + 1,
                    incomplete_epoch_batches=index,
                    note="Only the last complete epoch is resumable; incomplete epoch is not counted as coverage.",
                )
                save_json(output / "summary.json", report)
                save_json(output / "progress.json", report)
                return report
            save_json(
                output / "progress.json",
                {
                    "stage": "forward_backward",
                    "dataset": dataset,
                    "completed_epochs": epoch,
                    "target_epochs": config.epochs,
                    "current_epoch": epoch + 1,
                    "completed_batches": index,
                    "batches_per_epoch": len(loader),
                    "full_width": list(model_config.channels) == [64, 128, 256, 512],
                    "device": device,
                },
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            # Last accumulation group uses its actual number of microbatches.
            group_start = (index // accumulation) * accumulation
            group_samples = min(config.effective_batch, len(training_data) - group_start * config.microbatch)
            dtype = torch.float16 if config.amp == "fp16" else torch.bfloat16
            with torch.autocast(
                device_type="cuda" if device.startswith("cuda") else "cpu", dtype=dtype, enabled=config.amp != "off"
            ):
                result = model(batch["image"], eta)
                loss, components = complete_loss(result, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            scaler.scale(loss * batch["image"].shape[0] / group_samples).backward()
            if (index + 1) % accumulation == 0 or index + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step += 1
            size = batch["image"].shape[0]
            samples += size
            for name, value in {"loss": loss, **components}.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach()) * size
            counts += confusion(
                result["logits"].detach().sigmoid().cpu().numpy() >= 0.5, batch["mask"].cpu().numpy() > 0.5
            )
            LOGGER.info(
                "epoch=%d/%d batch=%d/%d joint_loss=%.6f",
                epoch + 1,
                config.epochs,
                index + 1,
                len(loader),
                float(loss.detach()),
            )
            save_json(
                output / "progress.json",
                {
                    "stage": "training_batch_completed",
                    "dataset": dataset,
                    "completed_epochs": epoch,
                    "target_epochs": config.epochs,
                    "current_epoch": epoch + 1,
                    "completed_batches": index + 1,
                    "batches_per_epoch": len(loader),
                    "joint_loss": float(loss.detach()),
                    "elapsed_epoch_seconds": time.perf_counter() - start,
                    "device": device,
                },
            )
        final_loss = totals["loss"] / samples
        initial_loss = final_loss if initial_loss is None else initial_loss
        final_train_f1 = count_metrics(counts)["f1"]
        validation_due = not overfit and (epoch == 0 or (epoch + 1) % validate_every == 0 or epoch + 1 == config.epochs)
        if validation_due:
            save_json(
                output / "progress.json",
                {
                    "stage": "validation",
                    "dataset": dataset,
                    "completed_epochs": epoch,
                    "target_epochs": config.epochs,
                    "current_epoch": epoch + 1,
                },
            )
        if overfit:
            scores, threshold = count_metrics(counts), 0.5
        elif validation_due:
            scores, threshold = validate(model, manifest, dataset, device, config.patch_size)
        else:
            scores = None
        improved = scores is not None and scores["f1"] > best
        if scores is not None:
            best = max(best, scores["f1"])
        lr_used = optimizer.param_groups[0]["lr"]
        scheduler.step()
        record = {
            "epoch": epoch + 1,
            "step": step,
            "eta": eta,
            "lr": lr_used,
            **{k: v / samples for k, v in totals.items()},
            "train_micro": count_metrics(counts),
            "validation_micro": scores if not overfit else None,
            "threshold": threshold,
            "elapsed_seconds": time.perf_counter() - start,
            "peak_gpu_bytes": torch.cuda.max_memory_allocated() if device.startswith("cuda") else 0,
            "training_images_seen": samples,
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        LOGGER.info(
            "epoch=%d loss=%.6f train_f1=%.6f elapsed=%.1fs",
            epoch + 1,
            final_loss,
            final_train_f1,
            record["elapsed_seconds"],
        )
        snapshot = {
            "model": model.state_dict(),
            "model_config": asdict(model_config),
            "train_config": asdict(config),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "rng": rng_state(),
            "sampler_rng": generator.get_state(),
            "epoch": epoch + 1,
            "step": step,
            "best_f1": best,
            "threshold": threshold,
            "dataset": dataset,
            "seed": seed,
            "manifest_sha256": sha256(manifest),
            "source_commit": report["source_commit"],
            "source_tree_sha256": report["source_tree_sha256"],
            "status": "SMOKE ONLY" if overfit else "trained; evaluate held-out data separately",
            "execution": report["execution"],
        }
        temp = output / "latest.pending.pt"
        torch.save(snapshot, temp)
        temp.replace(output / "latest.pt")
        if improved:
            torch.save(snapshot, output / "best.pt")
        save_json(
            output / "progress.json",
            {
                "stage": "epoch_checkpoint_saved",
                "dataset": dataset,
                "completed_epochs": epoch + 1,
                "target_epochs": config.epochs,
                "joint_loss": final_loss,
                "train_micro_f1": final_train_f1,
                "validation_micro_f1": scores["f1"] if validation_due and scores is not None else None,
                "elapsed_epoch_seconds": record["elapsed_seconds"],
                "device": device,
            },
        )
        completed_epochs = epoch + 1
        gate_passed = bool(
            overfit
            and initial_loss
            and final_loss < 0.6 * initial_loss
            and final_train_f1 >= 0.8
            and all(count > 0 for count in positive_counts)
        )
        if overfit and early_stop_overfit and gate_passed:
            break
    gate_passed = bool(
        overfit
        and initial_loss
        and final_loss is not None
        and final_loss < 0.6 * initial_loss
        and final_train_f1 >= 0.8
        and all(count > 0 for count in positive_counts)
    )
    report.update(
        {
            "completed_epochs": completed_epochs,
            "best_validation_f1": best if not overfit else None,
            "status": "overfit_fixture"
            if overfit
            else ("training_completed" if completed_epochs == config.epochs else "epoch_budget_paused"),
        }
    )
    if overfit:
        report.update(
            {
                "initial_loss": initial_loss,
                "final_loss": final_loss,
                "train_f1": final_train_f1,
                "passed": gate_passed,
                "early_stop_overfit": early_stop_overfit,
                "criterion": "each crop contains crack pixels; final joint loss <60% of initial and training micro F1 >=0.8 at threshold 0.5",
                "gate_scope": "subset/crop/model configuration in this report; not a full-width overfit claim",
            }
        )
        if gate_passed or completed_epochs == config.epochs:
            save_json(gate, report)
    save_json(output / "summary.json", report)
    save_json(
        output / "progress.json",
        {
            "stage": "completed" if completed_epochs == config.epochs or gate_passed else "epoch_budget_paused",
            "dataset": dataset,
            "completed_epochs": completed_epochs,
            "target_epochs": config.epochs,
            "overfit": overfit,
            "overfit_passed": report.get("passed"),
            "device": device,
        },
    )
    return report
