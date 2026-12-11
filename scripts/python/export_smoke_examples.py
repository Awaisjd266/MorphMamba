"""Local qualitative exports from two training crops; never benchmark evidence."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from morphmamba.datasets.data import CrackDataset
from morphmamba.inference.predict import export_prediction, load_checkpoint, predict_image
from morphmamba.metrics.evaluation import confusion, count_metrics
from morphmamba.utils.reproducibility import save_json

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    torch.set_num_threads(2)
    records = []
    for dataset in ("CRACK500", "DeepCrack537", "CFD"):
        checkpoint = ROOT / "experiments" / dataset / "smoke_seed42/best.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(f"Complete the real foreground overfit first: {checkpoint}")
        model, metadata = load_checkpoint(checkpoint)
        data = CrackDataset(
            ROOT / "data/manifests" / f"{dataset}.csv",
            "train",
            patch_size=64,
            augment=False,
            dataset=dataset,
            foreground_crop=True,
        )
        for index in range(2):
            item = data[index]
            image = Image.fromarray((item["image"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
            output = ROOT / "results/qualitative" / f"{dataset}_smoke_{index}"
            prediction = predict_image(model, image, tile=64, overlap=16)
            export_prediction(image, prediction, output, 0.5, {**metadata, "evidence": "training crop; SMOKE ONLY"})
            image.save(output / "input.png")
            Image.fromarray((item["mask"][0].numpy() * 255).astype(np.uint8)).save(output / "ground_truth.png")
            counts = confusion(prediction["probability"] >= 0.5, item["mask"][0].numpy() > 0)
            records.append(
                {
                    "dataset": dataset,
                    "training_crop_index": index,
                    "foreground_pixels": int(item["mask"].sum()),
                    "checkpoint_epoch": metadata["epoch"],
                    "scores": count_metrics(counts),
                    "status": "TRAINING CROP ONLY; not held-out accuracy",
                }
            )
    save_json(ROOT / "reports/verification/smoke_inference.json", {"fixtures": records})
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
