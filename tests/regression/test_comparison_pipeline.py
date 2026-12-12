import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from test_data_and_resume import make_manifest

from morphmamba.datasets.data import CrackDataset, audit_manifest_cached, sha256
from morphmamba.models.baselines import CheckpointModule, SingletonSafeBatchNorm2d, safe_batch_norm


def test_comparison_case_resolves_duplicate_group_ids(tmp_path):
    script = Path(__file__).resolve().parents[2] / "scripts/python/export_model_comparisons.py"
    spec = importlib.util.spec_from_file_location("comparison_export_test", script)
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    sample_paths = [tmp_path / name for name in ("first.jpg", "second.jpg", "first.png", "second.png")]
    for path in sample_paths:
        path.write_bytes(path.name.encode())
    rows = [
        {
            "dataset": "DeepCrack537",
            "split": "test",
            "original_id": "group",
            "image_path": str(image),
            "mask_path": str(mask),
        }
        for image, mask in zip(sample_paths[:2], sample_paths[2:], strict=True)
    ]
    case = {"original_id": "group", "image_sha256": sha256(sample_paths[0]), "mask_sha256": sha256(sample_paths[2])}
    assert exporter.resolve_cases(rows, [case], "DeepCrack537") == [rows[0]]
    sample_paths[2].write_bytes(b"changed label")
    with pytest.raises(ValueError, match="No unchanged test image and mask"):
        exporter.resolve_cases(rows, [case], "DeepCrack537")


def test_error_overlay_distinguishes_the_four_pixel_categories():
    from scripts.python.export_model_comparisons import error_overlay

    original = np.zeros((2, 2, 3), dtype=np.uint8)
    label = np.array([[True, False], [True, False]])
    prediction = np.array([[True, True], [False, False]])
    overlay = error_overlay(original, label, prediction)
    np.testing.assert_array_equal(overlay, [[[62, 170, 174], [204, 124, 36]], [[191, 86, 140], [0, 0, 0]]])
    assert not original.any()
    with pytest.raises(ValueError, match="share pixel coordinates"):
        error_overlay(original, label, prediction[:, :1])


def test_cached_audit_invalidates_changed_annotation(tmp_path):
    manifest = make_manifest(tmp_path)
    cache = tmp_path / "audit_cache"
    first = audit_manifest_cached(manifest, cache)
    assert audit_manifest_cached(manifest, cache) == first
    Image.fromarray(np.full((32, 32), 127, np.uint8)).save(tmp_path / "m0.png")
    with pytest.raises(ValueError, match="Ambiguous"):
        audit_manifest_cached(manifest, cache)


def test_mask_only_baseline_data_preserves_image_and_mask(tmp_path):
    manifest = make_manifest(tmp_path)
    normal = CrackDataset(manifest, "train", 32, augment=False)[0]
    baseline = CrackDataset(manifest, "train", 32, augment=False, include_geometry=False)[0]
    assert set(baseline) == {"image", "mask"}
    torch.testing.assert_close(normal["image"], baseline["image"], atol=0, rtol=0)
    torch.testing.assert_close(normal["mask"], baseline["mask"], atol=0, rtol=0)


def test_batch_norm_compatibility_preserves_shared_module_identity():
    norm = torch.nn.BatchNorm2d(4)
    module = torch.nn.Module()
    module.norm = norm
    module.first = torch.nn.Sequential(torch.nn.Conv2d(4, 4, 1), norm)
    module.second = torch.nn.Sequential(norm)
    before = sum(p.numel() for p in module.parameters())
    safe_batch_norm(module)
    assert module.norm is module.first[1] is module.second[0]
    assert isinstance(module.norm, SingletonSafeBatchNorm2d)
    assert sum(p.numel() for p in module.parameters()) == before
    singleton = torch.randn(1, 4, 1, 1, requires_grad=True)
    module.norm(singleton).sum().backward()
    assert torch.isfinite(singleton.grad).all()


def test_batch_norm_normal_batches_match_reference():
    source = torch.nn.BatchNorm2d(4)
    wrapped = SingletonSafeBatchNorm2d(4)
    wrapped.load_state_dict(source.state_dict())
    value = torch.randn(2, 4, 3, 5)
    torch.testing.assert_close(source(value), wrapped(value), atol=0, rtol=0)
    torch.testing.assert_close(source.running_mean, wrapped.running_mean, atol=0, rtol=0)


def test_resumable_evaluation_matches_uninterrupted(tmp_path, monkeypatch):
    import morphmamba.evaluate as evaluation

    manifest = make_manifest(tmp_path)
    manifest.write_text(manifest.read_text().replace(",CFD,train,", ",CFD,test,"))
    checkpoint = tmp_path / "fixture.pt"
    checkpoint.write_bytes(b"evaluation fixture; model loader is mocked")

    class Model(torch.nn.Module):
        def forward(self, image, eta=1.0):
            return {"logits": image[:, :1] * 4 - 2}

    monkeypatch.setattr(evaluation, "load_checkpoint", lambda path, device: (Model(), {"threshold": 0.5}))
    reference = evaluation.evaluate(checkpoint, manifest, "CFD", tmp_path / "reference", tile=32, export_images=False)
    original_geometry = evaluation.geometry_metrics
    calls = 0

    def interrupt_on_second_image(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("Simulated interrupted evaluation")
        return original_geometry(*args, **kwargs)

    monkeypatch.setattr(evaluation, "geometry_metrics", interrupt_on_second_image)
    with pytest.raises(RuntimeError, match="Simulated"):
        evaluation.evaluate(checkpoint, manifest, "CFD", tmp_path / "resumed", tile=32, export_images=False)
    monkeypatch.setattr(evaluation, "geometry_metrics", original_geometry)
    resumed = evaluation.evaluate(
        checkpoint, manifest, "CFD", tmp_path / "resumed", tile=32, export_images=False, resume_existing=True
    )
    assert resumed["images"] == 2
    assert resumed["confusion_tp_fp_fn_tn"] == reference["confusion_tp_fp_fn_tn"]
    assert resumed["micro"] == reference["micro"]
    assert resumed["image_macro"] == reference["image_macro"]
    assert resumed["pr_auc_101_threshold_trapezoid"] == reference["pr_auc_101_threshold_trapezoid"]
    checkpoint.write_bytes(b"changed checkpoint")
    with pytest.raises(ValueError, match="identity"):
        evaluation.evaluate(
            checkpoint, manifest, "CFD", tmp_path / "resumed", tile=32, export_images=False, resume_existing=True
        )


def test_upstream_deepcrack_fusion_recomputation_parity():
    from morphmamba.models.baselines import ROOT, build_baseline, load_source

    path = ROOT / "external/DeepCrack-Zou/codes/model/deepcrack.py"
    if not path.exists():
        pytest.skip("Optional upstream source not installed")
    module = load_source("_morphmamba_upstream_deepcrack", path)
    torch.manual_seed(42)
    reference = module.DeepCrack().train()
    torch.manual_seed(42)
    wrapped = build_baseline("deepcrack").train()
    for name in ("fuse1", "fuse2", "fuse3", "fuse4", "fuse5"):
        getattr(wrapped.core, name).force = True
    assert isinstance(wrapped.core.fuse1, CheckpointModule)
    image = torch.randn(1, 3, 32, 32)
    expected = reference(image)
    actual = wrapped(image)["supervision_logits"]
    for a, b in zip(expected, actual):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    sum(x.square().mean() for x in expected).backward()
    sum(x.square().mean() for x in actual).backward()
    gradients = {name: p.grad for name, p in reference.named_parameters()}
    for name, p in wrapped.core.named_parameters():
        torch.testing.assert_close(p.grad, gradients[name.replace(".inner.", ".")], atol=1e-6, rtol=1e-5)


def test_baseline_full_training_resume_recovers_unlogged_checkpoint(tmp_path, monkeypatch):
    import morphmamba.training.baselines as training
    from morphmamba.datasets.data import sha256
    from morphmamba.training.engine import TrainConfig

    directory = tmp_path / "data/manifests"
    directory.mkdir(parents=True)
    manifest = make_manifest(directory)
    manifest.rename(directory / "CFD.csv")
    manifest = directory / "CFD.csv"
    spec = {"model_id": "unet", "parameters": 4, "display_name": "UNIT TEST FIXTURE"}
    registry = tmp_path / "configs/baselines/registry.json"
    registry.parent.mkdir(parents=True)
    registry.write_text(json.dumps({"models": {"unet": spec}}))

    class Fixture(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 1, 1)

        def forward(self, image):
            return {"logits": self.conv(torch.nn.functional.dropout(image, p=0.2, training=self.training))}

    monkeypatch.setattr(training, "ROOT", tmp_path)
    monkeypatch.setattr(training, "build_baseline", lambda *args, **kwargs: Fixture())
    monkeypatch.setattr(training, "validate", lambda *args, **kwargs: ({"f1": 0.5}, 0.4))
    config = TrainConfig(epochs=3, patch_size=32, effective_batch=2, warmup=1)
    reference, interrupted = tmp_path / "reference/full_seed42", tmp_path / "interrupted/full_seed42"
    for output in (reference, interrupted):
        output.parent.mkdir()
        (output.parent / "overfit_gate.json").write_text(
            json.dumps({"passed": True, "model_spec": spec, "manifest_sha256": sha256(manifest)})
        )
    training.train_baseline("unet", "CFD", reference, config, validate_every=5)
    original_open = type(manifest).open

    def interrupted_open(path, *args, **kwargs):
        if path == interrupted / "epochs.jsonl" and args and args[0] == "a":
            snapshot = torch.load(interrupted / "latest.pt", weights_only=True)
            if snapshot["epoch"] == 2:
                raise RuntimeError("Power failure after atomic checkpoint, before log append")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(type(manifest), "open", interrupted_open)
    with pytest.raises(RuntimeError, match="Power failure"):
        training.train_baseline("unet", "CFD", interrupted, config, validate_every=5)
    monkeypatch.setattr(type(manifest), "open", original_open)
    training.train_baseline("unet", "CFD", interrupted, config, validate_every=5)
    expected, actual = [torch.load(path / "latest.pt", weights_only=True) for path in (reference, interrupted)]
    assert expected["scheduler"] == actual["scheduler"]
    for name, value in expected["model"].items():
        torch.testing.assert_close(actual["model"][name], value, atol=0, rtol=0)
    history = [json.loads(line) for line in (interrupted / "epochs.jsonl").read_text().splitlines()]
    assert [record["epoch"] for record in history] == [1, 2, 3]
    assert history[1]["validation_micro"] is None
