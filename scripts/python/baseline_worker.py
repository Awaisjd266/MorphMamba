"""Isolated baseline verification/training process; upstream code stays local."""

import argparse
import json
import logging
import os
import time
from pathlib import Path

import torch

from morphmamba.datasets.data import CrackDataset
from morphmamba.models.baselines import BASELINE_IDS, build_baseline
from morphmamba.training.baselines import baseline_loss, train_baseline
from morphmamba.training.engine import TrainConfig
from morphmamba.utils.reproducibility import save_json, seed_everything

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=BASELINE_IDS, required=True)
    parser.add_argument("--mode", choices=("verify", "train"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dataset", choices=("CFD", "DeepCrack537", "CRACK500"), default="CFD")
    parser.add_argument("--overfit", action="store_true")
    parser.add_argument("--initial-seed42", action="store_true")
    parser.add_argument("--stop-after-epoch", type=int)
    parser.add_argument("--size", type=int, default=512)
    args = parser.parse_args()
    os.chdir(ROOT)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for key, directory in (
        ("HF_HOME", "cache/huggingface"),
        ("TORCH_HOME", "cache/torch"),
        ("TEMP", "cache/temp"),
        ("TMP", "cache/temp"),
    ):
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(ROOT / directory)
    if args.mode == "verify":
        report = {
            "model_id": args.model,
            "device": args.device,
            "patch_size": args.size,
            "fixture": "real CFD foreground crop; numerical verification, not test accuracy",
            "concurrent_morphmamba_training": True,
        }
        try:
            seed_everything(42)
            torch.set_num_threads(4 if args.device == "cpu" else 2)
            model = build_baseline(args.model).to(args.device).train()
            data = CrackDataset(
                ROOT / "data/manifests/CFD.csv",
                "train",
                args.size,
                augment=False,
                dataset="CFD",
                foreground_crop=True,
                include_geometry=False,
            )
            item = {key: value[None].to(args.device) for key, value in data[0].items()}
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            started = time.perf_counter()
            output = model(item["image"])
            loss, _ = baseline_loss(output, item["mask"], args.model)
            loss.backward()
            if args.device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            trainable = [p for p in model.parameters() if p.requires_grad]
            report["output_shape"] = list(output["logits"].shape)
            report["missing_gradients"] = [
                name for name, p in model.named_parameters() if p.requires_grad and p.grad is None
            ]
            allowed = [
                name
                for name in report["missing_gradients"]
                if args.model == "crackmer" and name.startswith("core.encoder1.conv2_3.")
            ]
            report["known_upstream_inactive_parameters"] = allowed
            report["unexpected_missing_gradients"] = [
                name for name in report["missing_gradients"] if name not in allowed
            ]
            report["gradient_connected_parameters"] = sum(p.numel() for p in model.parameters() if p.grad is not None)
            report["nonfinite_gradients"] = [
                name for name, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()
            ]
            assert output["logits"].shape == (1, 1, args.size, args.size)
            assert torch.isfinite(loss)
            assert not report["unexpected_missing_gradients"] and not report["nonfinite_gradients"], str(report)
            report.update(
                passed=True,
                parameters=sum(p.numel() for p in model.parameters()),
                trainable_parameters=sum(p.numel() for p in trainable),
                loss=float(loss.detach()),
                seconds_forward_backward=elapsed,
                peak_gpu_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
            )
        except Exception as error:
            report.update(passed=False, error=f"{type(error).__name__}: {error}")
        save_json(ROOT / f"reports/verification/baselines/{args.model}_{args.device}_{args.size}.json", report)
        print(json.dumps(report, indent=2), flush=True)
        if not report["passed"]:
            raise SystemExit(1)
    else:
        config = TrainConfig(epochs=120, effective_batch=2, lr=0.001) if args.overfit else TrainConfig()
        directory = (
            ROOT
            / f"checkpoints/baselines/{args.model}/{args.dataset}"
            / ("overfit_seed42" if args.overfit else "full_seed42")
        )
        result = train_baseline(
            args.model,
            args.dataset,
            directory,
            config,
            args.device,
            args.overfit,
            args.stop_after_epoch,
            validate_every=5,
            initial_seed42=args.initial_seed42,
        )
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
