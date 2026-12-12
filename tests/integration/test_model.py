import numpy as np
import pytest
import torch
from PIL import Image

from morphmamba.inference.predict import load_checkpoint, predict_image
from morphmamba.models.network import VARIANTS, ModelConfig, MorphMamba
from morphmamba.morphology.targets import morphology_targets
from morphmamba.training.losses import complete_loss, topology_loss


@pytest.mark.parametrize("variant", VARIANTS)
def test_model_loss_gradient_roundtrip(variant, tmp_path):
    config = ModelConfig(channels=(8, 16, 24, 32), depths=(1, 1, 1, 1), state_dim=2, variant=variant)
    model = MorphMamba(config)
    image = torch.randn(1, 3, 33, 47)
    mask = np.zeros((33, 47), bool)
    mask[16, 4:40] = 1
    target = {k: torch.from_numpy(v[None]) for k, v in morphology_targets(mask).items()}
    target["mask"] = torch.from_numpy(mask[None, None].astype(np.float32))
    output = model(image)
    assert output["logits"].shape == (1, 1, 33, 47)
    loss, components = complete_loss(output, target)
    assert len(components) == 5 and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    path = tmp_path / "model.pt"
    torch.save({"model_config": model.metadata()["model_config"], "model": model.state_dict()}, path)
    restored, _ = load_checkpoint(path)
    model.eval()
    torch.testing.assert_close(model(image)["logits"], restored(image)["logits"])


def test_tiling_restores_resolution():
    class Dummy(torch.nn.Module):
        def forward(self, image, eta=1.0):
            return {"logits": torch.zeros_like(image[:, :1]), "morphology": image.new_zeros((1, 7, 8, 8))}

    result = predict_image(Dummy(), Image.new("RGB", (77, 39)), tile=32, overlap=8)
    assert result["probability"].shape == (39, 77)
    np.testing.assert_allclose(result["probability"], 0.5, atol=1e-6)


def test_empty_topology_is_finite_zero():
    x = torch.rand(2, 1, 32, 32, requires_grad=True)
    loss = topology_loss(x, torch.zeros_like(x))
    assert float(loss) == 0
    loss.backward()
    assert torch.isfinite(x.grad).all()
