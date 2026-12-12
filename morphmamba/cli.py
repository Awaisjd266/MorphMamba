"""Documented CLI: environment, audit, verify, train, evaluate, predict, video."""

import argparse
import json
import logging
from pathlib import Path

from morphmamba.datasets.data import DATASETS, audit_manifest
from morphmamba.models.network import VARIANTS, ModelConfig
from morphmamba.training.engine import TrainConfig
from morphmamba.utils.reproducibility import environment, save_json


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    sub.add_parser("environment", help="Save hardware/software manifest")
    audit = sub.add_parser("audit", help="Validate annotation policies, pairing and split leakage")
    audit.add_argument("--manifest", type=Path, required=True)
    verification = sub.add_parser("verify", help="Complete-loss forward/backward numerical fixture")
    verification.add_argument("--device", default="cpu")
    verification.add_argument("--size", type=int, default=512)
    verification.add_argument("--tiny", action="store_true")
    training = sub.add_parser("train", help="Train/resume; full runs require a passing real subset overfit")
    training.add_argument("--manifest", type=Path, required=True)
    training.add_argument("--dataset", choices=DATASETS, required=True)
    training.add_argument("--variant", choices=VARIANTS)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--epochs", type=int)
    training.add_argument("--effective-batch", type=int)
    training.add_argument("--microbatch", type=int)
    training.add_argument("--amp", choices=("off", "fp16", "bf16"))
    training.add_argument("--device", default="cpu")
    training.add_argument("--resume", type=Path)
    training.add_argument("--config", type=Path, default=Path("configs/training/default.json"))
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--dry-run", action="store_true")
    training.add_argument("--workers", type=int)
    training.add_argument("--overfit", action="store_true")
    training.add_argument(
        "--stop-after-epoch", type=int, help="Pause after this complete epoch; preserve the configured schedule"
    )
    training.add_argument("--deadline-utc", help="Absolute ISO timestamp; pause between batches")
    training.add_argument(
        "--initial-seed42",
        action="store_true",
        help="Initial full-data seed 42 run after matching full-size numerical verification",
    )
    training.add_argument(
        "--validate-every", type=int, default=1, help="Complete validation at epoch 1, each N epochs and final epoch"
    )
    training.add_argument(
        "--early-stop-overfit", action="store_true", help="Stop the diagnostic once its unchanged loss/F1 criteria pass"
    )
    evaluation = sub.add_parser("evaluate", help="Full-resolution evaluation with source validation threshold")
    evaluation.add_argument("--manifest", type=Path, required=True)
    evaluation.add_argument("--dataset", choices=DATASETS, required=True)
    evaluation.add_argument("--split", choices=("val", "test"), default="test")
    evaluation.add_argument("--resume-evaluation", action="store_true")
    evaluation.add_argument(
        "--no-prediction-export", action="store_true", help="Score every image while saving metrics only"
    )
    evaluation.add_argument(
        "--oracle", action="store_true", help="Label optional test threshold sweeps as oracle analysis"
    )
    prediction = sub.add_parser("predict", help="Tiled image inference and PNG/JSON export")
    prediction.add_argument("--image", type=Path, required=True)
    video = sub.add_parser("video", help="Streaming video inference without loading all frames")
    video.add_argument("--video", type=Path, required=True)
    video.add_argument("--sample-every", type=int, default=1)
    for item in (evaluation, prediction, video):
        item.add_argument("--checkpoint", type=Path, required=True)
        item.add_argument("--output", type=Path, required=True)
        item.add_argument("--device", default="cpu")
        item.add_argument("--tile", type=int, default=512)
        item.add_argument("--threshold", type=float)
    return root


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parser().parse_args()
    root = Path.cwd()
    if args.command == "environment":
        result = environment(root)
        save_json(root / "reports/environment.json", result)
    elif args.command == "audit":
        result = audit_manifest(args.manifest)
        save_json(root / "reports/dataset_cards" / f"{args.manifest.stem}_audit.json", result)
    elif args.command == "verify":
        from morphmamba.verification import verify

        result = verify(root, args.device, args.size, args.tiny)
    elif args.command == "train":
        from morphmamba.training.engine import train

        config = json.loads(args.config.read_text())
        for field, option in (
            ("epochs", "epochs"),
            ("effective_batch", "effective_batch"),
            ("microbatch", "microbatch"),
            ("amp", "amp"),
            ("workers", "workers"),
        ):
            if getattr(args, option) is not None:
                config["training"][field] = getattr(args, option)
        if args.variant:
            config["model"]["variant"] = args.variant
        result = train(
            args.manifest,
            args.output,
            args.dataset,
            args.seed,
            ModelConfig(**config["model"]),
            TrainConfig(**config["training"]),
            args.device,
            args.resume,
            args.overfit,
            args.dry_run,
            args.stop_after_epoch,
            args.deadline_utc,
            args.early_stop_overfit,
            args.validate_every,
            args.initial_seed42,
        )
    elif args.command == "evaluate":
        from morphmamba.evaluate import evaluate

        result = evaluate(
            args.checkpoint,
            args.manifest,
            args.dataset,
            args.output,
            args.device,
            args.split,
            args.tile,
            args.threshold,
            args.oracle,
            args.resume_evaluation,
            not args.no_prediction_export,
        )
    else:
        from PIL import Image

        from morphmamba.inference.predict import export_prediction, load_checkpoint, predict_image, predict_video

        model, metadata = load_checkpoint(args.checkpoint, args.device)
        threshold = args.threshold if args.threshold is not None else metadata.get("threshold", 0.5)
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0,1]")
        if args.command == "predict":
            image = Image.open(args.image).convert("RGB")
            prediction = predict_image(model, image, args.device, args.tile, min(64, args.tile // 4))
            export_prediction(image, prediction, args.output, threshold, metadata)
            result = {"output": str(args.output), **metadata}
        else:
            result = predict_video(model, args.video, args.output, args.device, threshold, args.sample_every, args.tile)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
