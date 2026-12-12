import csv
from dataclasses import asdict

import numpy as np
import pytest
import torch
from PIL import Image

from morphmamba.datasets.data import CrackDataset, audit_manifest, read_mask
from morphmamba.metrics.evaluation import confusion, count_metrics, geometry_metrics
from morphmamba.models.network import ModelConfig
from morphmamba.training.engine import TrainConfig, train


def make_manifest(tmp_path):
    rows = []
    for i in range(2):
        image = np.random.default_rng(i).integers(0, 256, (32, 32, 3), dtype=np.uint8)
        mask = np.zeros((32, 32), np.uint8)
        mask[10 + i, 3:28] = 255
        Image.fromarray(image).save(tmp_path / f"i{i}.png")
        Image.fromarray(mask).save(tmp_path / f"m{i}.png")
        rows.append(
            {
                "image_path": f"i{i}.png",
                "mask_path": f"m{i}.png",
                "dataset": "CFD",
                "split": "train",
                "original_id": str(i),
                "foreground": "white",
            }
        )
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def test_annotation_polarity_and_ambiguity(tmp_path):
    path = tmp_path / "mask.png"
    Image.fromarray(np.array([[0, 255]], dtype=np.uint8)).save(path)
    assert read_mask(path).tolist() == [[False, True]]
    assert read_mask(path, "black").tolist() == [[True, False]]
    Image.fromarray(np.array([[0, 127, 255]], dtype=np.uint8)).save(path)
    with pytest.raises(ValueError, match="Ambiguous"):
        read_mask(path)


def test_leakage_rejected(tmp_path):
    manifest = make_manifest(tmp_path)
    contents = manifest.read_text()
    manifest.write_text(contents.replace("m1.png,CFD,train,1", "m1.png,CFD,test,0"))
    with pytest.raises(ValueError, match="Cross-split"):
        audit_manifest(manifest)


def test_overfit_crop_contains_real_foreground(tmp_path):
    manifest = make_manifest(tmp_path)
    dataset = CrackDataset(manifest, "train", patch_size=32, augment=False, foreground_crop=True)
    assert all(int(dataset[i]["mask"].sum()) > 0 for i in range(len(dataset)))


def test_hand_computed_metrics_and_empty_geometry():
    score = count_metrics(np.array([2, 1, 1, 4]))
    assert score["f1"] == pytest.approx(2 / 3)
    assert score["foreground_iou"] == 0.5
    empty = np.zeros((3, 3), bool)
    assert geometry_metrics(empty, empty)["cldice"] == 1
    assert geometry_metrics(~empty, empty)["hd95_pixels"] is None
    assert confusion(empty, empty).tolist() == [0, 0, 0, 9]


def test_epoch_boundary_resume_matches_uninterrupted(tmp_path, monkeypatch):
    manifest = make_manifest(tmp_path)
    model_config = ModelConfig(channels=(8, 16, 24, 32), depths=(1, 1, 1, 1), state_dim=2)
    config = TrainConfig(epochs=2, patch_size=32, effective_batch=2, microbatch=1, warmup=1)
    uninterrupted, interrupted = tmp_path / "uninterrupted", tmp_path / "interrupted"
    train(manifest, uninterrupted, "CFD", 42, model_config, config, overfit=True)
    original_save = torch.save

    class PowerFailure(Exception):
        pass

    def crash_after_complete_epoch(snapshot, path):
        original_save(snapshot, path)
        if str(path).endswith("best.pt") and snapshot["epoch"] == 1:
            raise PowerFailure("Simulated process interruption after a completed epoch")

    monkeypatch.setattr(torch, "save", crash_after_complete_epoch)
    with pytest.raises(PowerFailure):
        train(manifest, interrupted, "CFD", 42, model_config, config, overfit=True)
    monkeypatch.setattr(torch, "save", original_save)
    train(manifest, interrupted, "CFD", 42, model_config, config, resume=interrupted / "latest.pt", overfit=True)
    expected = torch.load(uninterrupted / "latest.pt", weights_only=True)
    actual = torch.load(interrupted / "latest.pt", weights_only=True)
    assert actual["epoch"] == 2 and actual["train_config"] == asdict(config)
    assert actual["scheduler"] == expected["scheduler"]
    uninterrupted_report = __import__("json").loads((uninterrupted / "summary.json").read_text())
    resumed_report = __import__("json").loads((interrupted / "summary.json").read_text())
    assert resumed_report["initial_loss"] == uninterrupted_report["initial_loss"]
    assert resumed_report["passed"] == uninterrupted_report["passed"]
    for name, weight in expected["model"].items():
        torch.testing.assert_close(actual["model"][name], weight, rtol=0, atol=0)
