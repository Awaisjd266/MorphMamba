"""Original-resolution sliding-window inference and bounded-memory video."""

import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from morphmamba.models.network import ModelConfig, MorphMamba


def load_checkpoint(path: Path, device: str = "cpu") -> tuple[nn.Module, dict]:
    # weights_only avoids arbitrary pickle execution from user-supplied checkpoint files.
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    if "model_id" in snapshot:
        from morphmamba.models.baselines import build_baseline

        model = build_baseline(snapshot["model_id"], initialize_pretrained=False)
    else:
        model = MorphMamba(ModelConfig(**snapshot["model_config"]))
    model.load_state_dict(snapshot["model"])
    model.to(device).eval()
    torch.set_num_threads(int(os.environ.get("MORPHMAMBA_THREADS", "4")))
    return model, {
        k: snapshot[k]
        for k in (
            "epoch",
            "dataset",
            "seed",
            "threshold",
            "status",
            "model_id",
            "model_spec",
            "model_config",
            "validation_every",
        )
        if k in snapshot
    }


def positions(length: int, tile: int, stride: int) -> list[int]:
    return list(range(0, max(length - tile, 0), stride)) + [max(length - tile, 0)]


@torch.inference_mode()
def predict_image(
    model: nn.Module,
    image: Image.Image,
    device: str = "cpu",
    tile: int = 512,
    overlap: int = 64,
    include_morphology: bool = True,
) -> dict[str, np.ndarray]:
    if tile < 32 or not 0 <= overlap < tile:
        raise ValueError("tile >=32 and 0 <= overlap < tile required")
    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    total = np.zeros((height, width), np.float32)
    geometry = None
    normalizer = np.zeros((height, width), np.float32)
    window = np.outer(np.hanning(tile), np.hanning(tile)).astype(np.float32).clip(1e-3)
    model.eval()
    for y in positions(height, tile, tile - overlap):
        for x in positions(width, tile, tile - overlap):
            crop = rgb[y : y + tile, x : x + tile]
            h, w = crop.shape[:2]
            tensor = torch.from_numpy(crop.copy()).permute(2, 0, 1)[None].float().to(device) / 255
            tensor = F.pad(tensor, (0, tile - w, 0, tile - h))
            output = model(tensor, eta=1.0)
            probability = output["logits"].sigmoid()[0, 0, :h, :w].cpu().numpy()
            if include_morphology and "morphology" in output:
                if geometry is None:
                    geometry = np.zeros((7, height, width), np.float32)
                morph = (
                    F.interpolate(output["morphology"], size=(tile, tile), mode="bilinear", align_corners=False)[
                        0, :, :h, :w
                    ]
                    .cpu()
                    .numpy()
                )
            weight = window[:h, :w]
            total[y : y + h, x : x + w] += probability * weight
            if geometry is not None:
                geometry[:, y : y + h, x : x + w] += morph * weight
            normalizer[y : y + h, x : x + w] += weight
    result = {"probability": total / normalizer}
    if geometry is not None:
        result["morphology"] = geometry / normalizer[None]
    return result


def overlay_image(image: Image.Image, mask: np.ndarray) -> Image.Image:
    rgb = np.asarray(image.convert("RGB")).copy()
    rgb[mask] = (0.55 * rgb[mask] + 0.45 * np.array([255, 40, 40])).astype(np.uint8)
    return Image.fromarray(rgb)


def export_prediction(image: Image.Image, prediction: dict, output: Path, threshold: float, metadata: dict) -> None:
    output.mkdir(parents=True, exist_ok=False)
    mask = prediction["probability"] >= threshold
    Image.fromarray(mask.astype(np.uint8) * 255).save(output / "mask.png")
    Image.fromarray((prediction["probability"] * 65535).astype(np.uint16)).save(output / "probability.png")
    overlay_image(image, mask).save(output / "overlay.png")
    if "morphology" in prediction:
        np.savez_compressed(output / "morphology.npz", geometry=prediction["morphology"])
    (output / "metadata.json").write_text(
        json.dumps(
            {
                **metadata,
                "threshold": threshold,
                "width_proxy_unit": "image pixels; width channel multiplied by 32",
                "image_size": image.size,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def predict_video(
    model: nn.Module,
    source: Path,
    output: Path,
    device: str = "cpu",
    threshold: float = 0.5,
    sample_every: int = 1,
    tile: int = 512,
    progress=None,
) -> dict:
    import cv2

    if sample_every < 1:
        raise ValueError("sample_every must be positive")
    if output.exists():
        raise FileExistsError(output)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError("Cannot decode input video")
    fps = capture.get(cv2.CAP_PROP_FPS)
    width, height = int(capture.get(3)), int(capture.get(4))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError("Video has invalid FPS metadata")
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter.fourcc(*"mp4v"), fps / sample_every, (width, height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError("MP4 encoder unavailable")
    index, processed = 0, 0
    try:
        with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
            rows = csv.DictWriter(
                handle, fieldnames=["source_frame", "timestamp_seconds", "crack_fraction", "processing_seconds"]
            )
            rows.writeheader()
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if index % sample_every == 0:
                    start = time.perf_counter()
                    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    prediction = predict_image(model, image, device, tile, min(64, tile // 4))
                    mask = prediction["probability"] >= threshold
                    annotated = np.asarray(overlay_image(image, mask))
                    writer.write(cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
                    rows.writerow(
                        {
                            "source_frame": index,
                            "timestamp_seconds": index / fps,
                            "crack_fraction": float(mask.mean()),
                            "processing_seconds": time.perf_counter() - start,
                        }
                    )
                    processed += 1
                    if progress:
                        progress(min((index + 1) / max(frames, 1), 1.0))
                index += 1
    finally:
        capture.release()
        writer.release()
    if processed == 0:
        raise ValueError("Video has no decodable frames")
    return {
        "source_frames_read": index,
        "processed_frames": processed,
        "output": str(output),
        "audio": "not copied",
        "sample_every": sample_every,
    }
