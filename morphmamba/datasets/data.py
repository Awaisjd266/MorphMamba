"""Explicit binary annotation policies, paired transforms and leakage auditing."""

import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from morphmamba.morphology.targets import morphology_targets

DATASETS = ("CRACK500", "DeepCrack537", "CFD")


def sha256(path: Path) -> str:
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def read_mask(path: Path, foreground: str = "white", threshold: int | None = None) -> np.ndarray:
    """Reject ambiguous labels; polarity is explicit, never silently inferred."""
    image = Image.open(path)
    if image.mode == "P":
        image = image.convert("RGB")
    array = np.array(image)
    if array.ndim == 3:
        if not np.all(array[..., :3] == array[..., :1]):
            raise ValueError(f"Colored annotation requires an explicit palette conversion: {path}")
        array = array[..., 0]
    values = np.unique(array)
    if threshold is None:
        if not (set(values.tolist()) <= {0, 1} or set(values.tolist()) <= {0, 255}):
            raise ValueError(f"Ambiguous/antialiased annotation values {values[:20]}: specify threshold")
        binary = array > 0
    else:
        binary = array >= threshold
    if foreground not in ("white", "black"):
        raise ValueError("foreground must be white or black")
    return binary if foreground == "white" else ~binary


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Manifest is empty")
    required = {"image_path", "mask_path", "dataset", "split", "original_id", "foreground"}
    if not required <= rows[0].keys():
        raise ValueError(f"Required columns: {sorted(required)}")
    for row in rows:
        if row["dataset"] not in DATASETS or row["split"] not in ("train", "val", "test"):
            raise ValueError("Unknown dataset/split")
        for key in ("image_path", "mask_path"):
            candidate = Path(row[key])
            row[key] = str((path.parent / candidate).resolve() if not candidate.is_absolute() else candidate)
    return rows


def audit_manifest(path: Path) -> dict:
    rows = load_manifest(path)
    seen_ids: dict[object, str] = {}
    seen_hashes: dict[object, str] = {}
    counts: dict[str, int] = {}
    annotations = []
    seen_perceptual: dict[object, str] = {}
    for row in rows:
        image_path, mask_path = Path(row["image_path"]), Path(row["mask_path"])
        with Image.open(image_path) as image:
            size = image.size
            gray = np.asarray(image.convert("L").resize((9, 8)), dtype=np.int16)
        with Image.open(mask_path) as annotation:
            if annotation.size != size:
                raise ValueError(f"Image/mask dimensions differ: {image_path}")
            unique = np.unique(np.asarray(annotation)).tolist()
            mode = annotation.mode
        mask = read_mask(mask_path, row["foreground"], int(row["threshold"]) if row.get("threshold") else None)
        digest = sha256(image_path)
        perceptual = np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes()
        for mapping, key in (
            (seen_ids, (row["dataset"], row["original_id"])),
            (seen_hashes, digest),
            (seen_perceptual, (row["dataset"], perceptual)),
        ):
            if key in mapping and mapping[key] != row["split"]:
                raise ValueError(f"Cross-split original/content/perceptual duplicate: {image_path}")
            mapping[key] = row["split"]
        count_key = f"{row['dataset']}/{row['split']}"
        counts[count_key] = counts.get(count_key, 0) + 1
        annotations.append(
            {
                "original_id": row["original_id"],
                "width": size[0],
                "height": size[1],
                "image_sha256": digest,
                "mask_sha256": sha256(mask_path),
                "mode": mode,
                "unique_values": unique,
                "foreground_fraction": float(mask.mean()),
                "foreground_policy": row["foreground"],
                "threshold": row.get("threshold"),
            }
        )
    return {
        "manifest_sha256": sha256(path),
        "counts": counts,
        "annotations": annotations,
        "perceptual_check": "exact 64-bit dHash collisions rejected across splits; not exhaustive near-duplicate detection",
    }


def _audit_manifest_cached_locked(path: Path, cache_directory: Path) -> dict:
    """Reuse a full content audit only while every file's size/mtime is unchanged.

    Manifest bytes are hashed every time. Image/mask hashes remain those of the
    full audit; any stat change forces fresh content/dimension/leakage checks.
    """

    def signature():
        rows = load_manifest(path)
        stats = []
        for row in rows:
            for field in ("image_path", "mask_path"):
                file = Path(row[field])
                info = file.stat()
                stats.append((str(file), info.st_size, info.st_mtime_ns))
        return hashlib.sha256(json.dumps([sha256(path), stats]).encode()).hexdigest()

    before = signature()
    cache_directory.mkdir(parents=True, exist_ok=True)
    cache = cache_directory / f"{sha256(path)}.json"
    if cache.exists():
        try:
            saved = json.loads(cache.read_text(encoding="utf-8"))
            if saved["signature"] == before:
                return saved["audit"]
        except (ValueError, KeyError):
            pass
    audit = audit_manifest(path)
    if signature() != before:
        raise RuntimeError("Dataset files changed during the content audit")
    temporary = cache.with_suffix(".pending.json")
    temporary.write_text(json.dumps({"signature": before, "audit": audit}), encoding="utf-8")
    temporary.replace(cache)
    return audit


def audit_manifest_cached(path: Path, cache_directory: Path) -> dict:
    cache_directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cache_directory / f"{sha256(path)}.lock")):
        return _audit_manifest_cached_locked(path, cache_directory)


class CrackDataset(Dataset):
    def __init__(
        self,
        manifest: Path,
        split: str,
        patch_size: int = 512,
        augment: bool = True,
        dataset: str | None = None,
        foreground_crop: bool = False,
        include_geometry: bool = True,
    ) -> None:
        self.rows = [
            r for r in load_manifest(manifest) if r["split"] == split and (dataset is None or r["dataset"] == dataset)
        ]
        if not self.rows:
            raise ValueError(f"No {split} examples found")
        self.patch_size, self.augment = patch_size, augment
        self.foreground_crop = foreground_crop
        self.include_geometry = include_geometry

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        image = Image.open(row["image_path"]).convert("RGB")
        mask = Image.fromarray(
            read_mask(
                Path(row["mask_path"]), row["foreground"], int(row["threshold"]) if row.get("threshold") else None
            ).astype(np.uint8)
            * 255
        )
        # Preserve original pixel scale; pad small images, then crop before augmentation.
        pad_w, pad_h = max(0, self.patch_size - image.width), max(0, self.patch_size - image.height)
        image, mask = ImageOps.expand(image, (0, 0, pad_w, pad_h)), ImageOps.expand(mask, (0, 0, pad_w, pad_h))
        left = (
            random.randint(0, image.width - self.patch_size) if self.augment else (image.width - self.patch_size) // 2
        )
        top = (
            random.randint(0, image.height - self.patch_size) if self.augment else (image.height - self.patch_size) // 2
        )
        if self.foreground_crop:
            points = np.argwhere(np.asarray(mask) > 0)
            if len(points) == 0:
                raise ValueError("Overfit fixture requires a foreground annotation in each selected image")
            yy, xx = points[len(points) // 2]
            left = int(np.clip(xx - self.patch_size // 2, 0, image.width - self.patch_size))
            top = int(np.clip(yy - self.patch_size // 2, 0, image.height - self.patch_size))
        box = (left, top, left + self.patch_size, top + self.patch_size)
        image, mask = image.crop(box), mask.crop(box)
        if self.augment:
            for operation in (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM):
                if random.random() < 0.5:
                    image, mask = image.transpose(operation), mask.transpose(operation)
            rotation = random.choice(
                (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)
            )
            if rotation is not None:
                image, mask = image.transpose(rotation), mask.transpose(rotation)
        binary = np.asarray(mask) > 0
        targets = morphology_targets(binary) if self.include_geometry else {}
        return {
            "image": torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255,
            "mask": torch.from_numpy(binary.astype(np.float32)[None]),
            **{key: torch.from_numpy(value.copy()) for key, value in targets.items()},
        }
