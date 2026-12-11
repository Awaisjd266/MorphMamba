"""Dataset-specific conversion and split policies; all data remain local."""

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat

from morphmamba.datasets.data import DATASETS, audit_manifest, sha256
from morphmamba.utils.reproducibility import save_json


def record(
    image: Path,
    mask: Path,
    dataset: str,
    split: str,
    original_id: str,
    root: Path,
    annotation_format: str = "binary PNG",
) -> dict:
    with Image.open(image) as picture:
        width, height = picture.size
    base = root / "data/manifests"
    return {
        "image_path": Path(__import__("os").path.relpath(image, base)).as_posix(),
        "mask_path": Path(__import__("os").path.relpath(mask, base)).as_posix(),
        "dataset": dataset,
        "split": split,
        "original_id": original_id,
        "width": width,
        "height": height,
        "sha256": sha256(image),
        "annotation_format": annotation_format,
        "foreground": "white",
        "threshold": "",
    }


def prepare(dataset: str, root: Path) -> dict:
    raw = root / "data/raw" / dataset
    rows, notes = [], []
    rng = random.Random(42)
    if dataset == "CFD":
        source = next(raw.glob("CrackForest-dataset-*"))
        images = sorted(
            p for p in (source / "image").glob("*.jpg") if (source / "groundTruth" / f"{p.stem}.mat").exists()
        )
        if len(images) != 118:
            raise ValueError(f"Expected 118 CFD images; found {len(images)}")
        ids = [p.stem for p in images]
        rng.shuffle(ids)
        # No split files in this original archive: explicit, custom and reproducible.
        splits = {key: "train" if i < 58 else "val" if i < 72 else "test" for i, key in enumerate(ids)}
        processed = root / "data/processed/CFD/masks"
        processed.mkdir(parents=True, exist_ok=True)
        for image in images:
            annotation = loadmat(source / "groundTruth" / f"{image.stem}.mat", simplify_cells=True)["groundTruth"][
                "Segmentation"
            ]
            if not set(np.unique(annotation)).issubset({1, 2, 3, 4}):
                raise ValueError("Unexpected CFD annotation labels")
            mask = processed / f"{image.stem}.png"
            if not mask.exists():
                Image.fromarray(np.isin(annotation, [2, 4]).astype(np.uint8) * 255).save(mask)
            if image.stem == "042":
                continue
            rows.append(
                record(
                    image,
                    mask,
                    dataset,
                    splits[image.stem],
                    image.stem,
                    root,
                    "MAT: 2 crack +4 thin crack foreground; 1 sound +3 enclosed area background",
                )
            )
        notes = [
            "CUSTOM fixed seed-42 initial split: 58 train/14 validation/46 test before exclusions; not an official benchmark split.",
            "118 annotated pairs selected from 155 source JPEGs; unannotated extras excluded.",
            "Explicit custom semantic policy: labels 2 and 4 foreground; labels 1 and 3 background.",
            "042 excluded due to image-mask mismatch reported in https://www.mdpi.com/1424-8220/20/9/2557 (Section 3.1).",
            "Original source terms: non-commercial research only; dataset bytes excluded from releases.",
        ]
    elif dataset == "DeepCrack537":
        training, testing = sorted((raw / "train_img").glob("*.jpg")), sorted((raw / "test_img").glob("*.jpg"))
        if (len(training), len(testing)) != (300, 237):
            raise ValueError(f"Expected official 300/237, found {len(training)}/{len(testing)}")
        ids = [p.stem for p in training]
        rng.shuffle(ids)
        val_ids = set(ids[:30])
        for group, images in (("train", training), ("test", testing)):
            for image in images:
                split = "val" if group == "train" and image.stem in val_ids else group
                mask = raw / f"{group}_lab" / f"{image.stem}.png"
                rows.append(record(image, mask, dataset, split, image.stem.split("-")[0], root))
        notes = [
            "Initial official 300 training/237 test; fixed initial 30-image validation subset from training only.",
            "All official test examples retained. Lower-priority development examples from overlapping parent groups quarantined.",
            "Parent original ID inferred from filename prefix before '-' (conservative grouping, not independently verified camera provenance).",
            "Dataset redistribution permission not established. Report actual post-audit counts; this is a modified protocol.",
        ]
    else:
        # Use original full images; provided crop directories are excluded to avoid duplication.
        for split, directory in (("train", "traindata"), ("val", "valdata"), ("test", "testdata")):
            images = sorted(raw.glob(f"**/{directory}/{directory}/*.jpg"))
            if not images:
                raise ValueError(f"No CRACK500 {directory} originals found")
            for image in images:
                mask = image.with_name(image.stem + "_mask.png")
                if not mask.exists():
                    raise ValueError(f"Missing original annotation: {mask}")
                rows.append(record(image, mask, dataset, split, image.stem, root))
        notes = [
            "User-specified Kaggle mirror; supplied original train/val/test folders preserved.",
            "Uses original images with scale-preserving crop/pad and tiled evaluation, not published crop-level/NMS scoring.",
            "Excluded traincrop/valcrop/testcrop and supplied prior model predictions from manifests.",
            "Dataset redistribution permission not established; archive and labels excluded from software release.",
        ]
    # Quarantine conflicting sources rather than repairing geometry by guessing.
    # Higher-priority held-out rows are retained: test > val > train.
    retained, excluded = [], []
    seen: list[dict[object, str]] = [{}, {}, {}]
    for row in sorted(rows, key=lambda r: {"test": 0, "val": 1, "train": 2}[r["split"]]):
        image_path = (root / "data/manifests" / row["image_path"]).resolve()
        mask_path = (root / "data/manifests" / row["mask_path"]).resolve()
        with Image.open(image_path) as picture, Image.open(mask_path) as annotation:
            if picture.size != annotation.size:
                excluded.append({**row, "reason": "image-mask dimension mismatch; no inferred rotation"})
                continue
            rgb = picture.convert("RGB")
            pixel_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
            gray = np.asarray(rgb.convert("L").resize((9, 8)), dtype=np.int16)
            dhash = np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes()
        keys = (row["original_id"], pixel_hash, dhash)
        conflicts = [
            f"{label}: overlaps retained {mapping[key]}"
            for label, mapping, key in zip(("original group", "decoded pixel SHA", "exact dHash"), seen, keys)
            if key in mapping and mapping[key] != row["split"]
        ]
        if conflicts:
            excluded.append({**row, "reason": "; ".join(conflicts)})
            continue
        for mapping, key in zip(seen, keys):
            mapping[key] = row["split"]
        retained.append(row)
    rows = sorted(retained, key=lambda r: (r["split"], r["original_id"], r["image_path"]))
    notes += [
        "Leakage hygiene: test > val > train; conflicting lower-priority examples quarantined, never moved into training.",
        "Exact dHash collisions conservatively quarantined; this check does not prove absence of all near-duplicate imagery.",
    ]
    save_json(
        root / "reports/dataset_cards" / f"{dataset}_exclusions.json",
        {"excluded_count": len(excluded), "excluded": excluded},
    )
    manifest = root / "data/manifests" / f"{dataset}.csv"
    if manifest.exists():
        raise FileExistsError(f"Refusing to replace existing manifest: {manifest}")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    candidate = manifest.with_suffix(".candidate.csv")
    with candidate.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    audit = audit_manifest(candidate)
    candidate.replace(manifest)
    audit["protocol_notes"] = notes
    save_json(root / "reports/dataset_cards" / f"{dataset}_audit.json", audit)
    return {"dataset": dataset, "counts": audit["counts"], "manifest_sha256": audit["manifest_sha256"], "notes": notes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    for dataset in DATASETS if args.dataset == "all" else [args.dataset]:
        print(json.dumps(prepare(dataset, args.root.resolve())), flush=True)


if __name__ == "__main__":
    main()
