"""Persist full-size complete-loss forward/backward and timing evidence."""

import time
from pathlib import Path

import numpy as np
import torch

from morphmamba.models.network import ModelConfig, MorphMamba
from morphmamba.morphology.targets import morphology_targets
from morphmamba.training.losses import complete_loss
from morphmamba.utils.reproducibility import environment, save_json, seed_everything


def verify(root: Path, device: str = "cpu", size: int = 512, tiny: bool = False) -> dict:
    seed_everything(42)
    torch.set_num_threads(4)
    config = ModelConfig(channels=(8, 16, 24, 32), depths=(1, 1, 1, 1), state_dim=2) if tiny else ModelConfig()
    model = MorphMamba(config).to(device).train()
    mask: np.ndarray = np.zeros((size, size), bool)
    mask[size // 2, size // 8 : 7 * size // 8] = True
    mask[size // 3 : 2 * size // 3, size // 2] = True
    target = {k: torch.from_numpy(v[None]).to(device) for k, v in morphology_targets(mask).items()}
    target["mask"] = torch.from_numpy(mask[None, None].astype(np.float32)).to(device)
    image = torch.rand(1, 3, size, size, device=device)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    output = model(image, eta=1.0)
    loss, components = complete_loss(output, target)
    loss.backward()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    active = sum(p.numel() for p in model.parameters() if p.grad is not None)
    assert output["logits"].shape == (1, 1, size, size)
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    info = {
        "torch_version": str(torch.__version__),
        **model.metadata(),
        "device": device,
        "input_shape": list(image.shape),
        "passed": True,
        "fixture": "SYNTHETIC geometry; numerical verification only",
        "full_benchmark_configuration": not tiny and size == 512,
        "loss": float(loss.detach()),
        "components": {k: float(v.detach()) for k, v in components.items()},
        "active_parameters": active,
        "elapsed_seconds_forward_and_backward": time.perf_counter() - start,
        "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated() if device.startswith("cuda") else 0,
        "peak_reserved_gpu_bytes": torch.cuda.max_memory_reserved() if device.startswith("cuda") else 0,
    }
    save_json(
        root
        / "reports"
        / "verification"
        / f"full_model_{device.replace(':', '_')}_{size}_{'tiny' if tiny else 'full'}.json",
        info,
    )
    save_json(root / "reports" / "environment.json", environment(root))
    return info
