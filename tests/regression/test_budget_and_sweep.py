import json

import numpy as np
import pytest
import torch
from test_data_and_resume import make_manifest

from morphmamba.metrics.evaluation import Sweep, confusion
from morphmamba.models.network import ModelConfig
from morphmamba.training.engine import TrainConfig, train


def test_histogram_sweep_preserves_every_threshold():
    sweep = Sweep()
    probability = np.r_[np.linspace(0, 1, 101), -1, 2, np.nan, np.inf, -np.inf].astype(np.float32)
    truth = np.arange(len(probability)) % 3 == 0
    expected = np.stack([confusion(probability >= t, truth) for t in sweep.thresholds])
    sweep.update(probability, truth)
    np.testing.assert_array_equal(sweep.counts, expected)


def test_runtime_epoch_pause_keeps_schedule_and_resume(tmp_path):
    manifest = make_manifest(tmp_path)
    model = ModelConfig(channels=(8, 16, 24, 32), depths=(1, 1, 1, 1), state_dim=2)
    config = TrainConfig(epochs=2, patch_size=32, effective_batch=2, microbatch=1, warmup=1)
    path = tmp_path / "budget"
    first = train(manifest, path, "CFD", 42, model, config, overfit=True, stop_after_epoch=1)
    assert first["completed_epochs"] == 1
    assert first["train_config"]["epochs"] == 2
    resumed = train(manifest, path, "CFD", 42, model, config, resume=path / "latest.pt", overfit=True)
    assert resumed["completed_epochs"] == 2
    checkpoint = torch.load(path / "latest.pt", weights_only=True)
    assert checkpoint["epoch"] == 2
    assert [json.loads(line)["training_images_seen"] for line in (path / "epochs.jsonl").read_text().splitlines()] == [
        2,
        2,
    ]


def test_resume_discards_epoch_logged_before_failed_checkpoint(tmp_path, monkeypatch):
    manifest = make_manifest(tmp_path)
    model = ModelConfig(channels=(8, 16, 24, 32), depths=(1, 1, 1, 1), state_dim=2)
    config = TrainConfig(epochs=3, patch_size=32, effective_batch=2, microbatch=1, warmup=1)
    expected_path, interrupted_path = tmp_path / "expected", tmp_path / "interrupted"
    train(manifest, expected_path, "CFD", 42, model, config, overfit=True)
    original_save = torch.save

    def interrupted_save(snapshot, path):
        if str(path).endswith("latest.pending.pt") and snapshot["epoch"] == 2:
            raise RuntimeError("Power loss after epoch logging, before checkpoint commit")
        return original_save(snapshot, path)

    monkeypatch.setattr(torch, "save", interrupted_save)
    with pytest.raises(RuntimeError, match="Power loss"):
        train(manifest, interrupted_path, "CFD", 42, model, config, overfit=True)
    monkeypatch.setattr(torch, "save", original_save)
    train(manifest, interrupted_path, "CFD", 42, model, config, overfit=True, resume=interrupted_path / "latest.pt")
    expected = torch.load(expected_path / "latest.pt", weights_only=True)
    actual = torch.load(interrupted_path / "latest.pt", weights_only=True)
    assert [json.loads(line)["epoch"] for line in (interrupted_path / "epochs.jsonl").read_text().splitlines()] == [
        1,
        2,
        3,
    ]
    for name, value in expected["model"].items():
        torch.testing.assert_close(actual["model"][name], value, atol=0, rtol=0)


def test_resume_recovers_summary_after_final_checkpoint(tmp_path):
    manifest = make_manifest(tmp_path)
    model = ModelConfig(channels=(8, 16, 24, 32), depths=(1, 1, 1, 1), state_dim=2)
    config = TrainConfig(epochs=1, patch_size=32, effective_batch=2, microbatch=1, warmup=1)
    path = tmp_path / "completed"
    expected = train(manifest, path, "CFD", 42, model, config, overfit=True)
    (path / "summary.json").unlink()
    actual = train(manifest, path, "CFD", 42, model, config, overfit=True, resume=path / "latest.pt")
    for name in ("initial_loss", "final_loss", "train_f1", "passed", "completed_epochs"):
        assert actual[name] == expected[name]
