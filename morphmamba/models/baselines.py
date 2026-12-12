"""Named, pinned upstream architectures; no proxy networks under baseline names."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
BASELINE_IDS = ("unet", "hrnet", "segformer", "deepcrack", "crackmer", "deeplabv3plus", "secrackseg")
DISPLAY_NAMES = {
    "unet": "U-Net (64-base)",
    "hrnet": "HRNetV2-W32",
    "segformer": "SegFormer-B2",
    "deepcrack": "DeepCrack-Zou",
    "crackmer": "Crackmer",
    "deeplabv3plus": "DeepLabV3+ R50",
    "secrackseg": "SECrackSeg (paper reimplementation)",
}
SOURCES = {
    "unet": ("Pytorch-UNet", "https://github.com/milesial/Pytorch-UNet", "GPL-3.0"),
    "hrnet": ("HRNet-Semantic-Segmentation", "https://github.com/HRNet/HRNet-Semantic-Segmentation", "MIT"),
    "deepcrack": (
        "DeepCrack-Zou",
        "https://github.com/qinnzou/DeepCrack",
        "No repository license identified; local source only",
    ),
    "crackmer": (
        "crackmer",
        "https://github.com/zZhiG/crackmer",
        "No repository license identified; local source only",
    ),
    "deeplabv3plus": ("DeepLabV3Plus-Pytorch", "https://github.com/VainF/DeepLabV3Plus-Pytorch", "MIT"),
    "secrackseg": (
        "sam2",
        "https://github.com/facebookresearch/sam2",
        "Apache-2.0 backbone; local paper reconstruction",
    ),
}


def load_source(name: str, path: Path, package: bool = False):
    if not path.exists():
        raise FileNotFoundError(f"Missing upstream source: {path}. Run the baseline setup script.")
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=[str(path.parent)] if package else None
    )
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class SingletonSafeBatchNorm2d(nn.BatchNorm2d):
    """Retain upstream parameters/statistics; use running stats only for N*H*W=1.

    This explicitly documented microbatch compatibility fallback affects the
    DeepLab global-pooling branch. Spatial BN otherwise trains normally.
    """

    def forward(self, x):
        if self.training and x.numel() // x.shape[1] == 1:
            return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, False, 0.0, self.eps)
        return super().forward(x)


def safe_batch_norm(module, memo=None):
    if memo is None:
        memo = {id(module): module}
    for name, child in list(module._modules.items()):
        if child is None:
            continue
        if id(child) in memo:
            setattr(module, name, memo[id(child)])
            continue
        if type(child) is nn.BatchNorm2d:
            replacement = SingletonSafeBatchNorm2d(
                child.num_features, child.eps, child.momentum, child.affine, child.track_running_stats
            )
            replacement.load_state_dict(child.state_dict())
            memo[id(child)] = replacement
            setattr(module, name, replacement)
        else:
            memo[id(child)] = child
            safe_batch_norm(child, memo)


class CheckpointModule(nn.Module):
    """Recompute memory-heavy, BN-free upstream fusion modules exactly."""

    def __init__(self, module, force=False):
        super().__init__()
        self.inner = module
        self.force = force

    def forward(self, *args, **kwargs):
        if self.training and torch.is_grad_enabled() and (self.force or next(self.inner.parameters()).is_cuda):
            from torch.utils.checkpoint import checkpoint

            return checkpoint(self.inner, *args, use_reentrant=False, **kwargs)
        return self.inner(*args, **kwargs)


class Baseline(nn.Module):
    def __init__(self, model_id: str, core: nn.Module):
        super().__init__()
        self.model_id, self.core = model_id, core
        safe_batch_norm(core)

    def forward(self, image, eta=1.0):
        result = self.core(pixel_values=image).logits if self.model_id == "segformer" else self.core(image)
        if isinstance(result, dict):
            return result
        heads = list(result) if isinstance(result, (tuple, list)) else [result]
        heads = [
            F.interpolate(head, size=image.shape[-2:], mode="bilinear", align_corners=False)
            if head.shape[-2:] != image.shape[-2:]
            else head
            for head in heads
        ]
        return {"logits": heads[0], "supervision_logits": heads}


def build_baseline(model_id: str, initialize_pretrained: bool = True) -> Baseline:
    if model_id == "unet":
        package = load_source("_morphmamba_upstream_unet", ROOT / "external/Pytorch-UNet/unet/__init__.py", True)
        core = package.UNet(n_channels=3, n_classes=1, bilinear=False)
    elif model_id == "hrnet":
        import yaml
        from yacs.config import CfgNode

        directory = ROOT / "external/HRNet-Semantic-Segmentation"
        module = load_source("_morphmamba_upstream_hrnet", directory / "lib/models/seg_hrnet.py")
        # NumPy removed np.int. A module-local compatibility alias changes no math.
        module.np = SimpleNamespace(int=int, sum=np.sum)
        cfg = CfgNode(
            yaml.safe_load(
                (
                    directory
                    / "experiments/cityscapes/seg_hrnet_w48_train_512x1024_sgd_lr1e-2_wd5e-4_bs_12_epoch484.yaml"
                ).read_text()
            )
        )
        cfg.DATASET.NUM_CLASSES, cfg.MODEL.PRETRAINED = 1, ""
        for stage, branches in ((2, 2), (3, 3), (4, 4)):
            cfg.MODEL.EXTRA[f"STAGE{stage}"].NUM_CHANNELS = [32 * 2**i for i in range(branches)]
        core = module.get_seg_model(cfg)
    elif model_id == "segformer":
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        config = SegformerConfig(
            num_labels=1,
            depths=[3, 4, 6, 3],
            hidden_sizes=[64, 128, 320, 512],
            decoder_hidden_size=768,
            num_attention_heads=[1, 2, 5, 8],
            sr_ratios=[8, 4, 2, 1],
            classifier_dropout_prob=0.1,
        )
        core = SegformerForSemanticSegmentation(config)
    elif model_id == "deepcrack":
        module = load_source("_morphmamba_upstream_deepcrack", ROOT / "external/DeepCrack-Zou/codes/model/deepcrack.py")
        core = module.DeepCrack()
        for name in ("fuse1", "fuse2", "fuse3", "fuse4", "fuse5"):
            setattr(core, name, CheckpointModule(getattr(core, name)))
    elif model_id == "crackmer":
        path = ROOT / "external/crackmer/src"
        sys.path.insert(0, str(path))
        try:
            module = load_source("_morphmamba_upstream_crackmer", path / "Net.py")
            core = module.Net()
        finally:
            sys.path.remove(str(path))
    elif model_id == "deeplabv3plus":
        package = load_source(
            "_morphmamba_upstream_deeplab", ROOT / "external/DeepLabV3Plus-Pytorch/network/__init__.py", True
        )
        core = package.deeplabv3plus_resnet50(num_classes=1, output_stride=16, pretrained_backbone=False)
    elif model_id == "secrackseg":
        from morphmamba.models.secrackseg import SECrackSegReimplementation

        core = SECrackSegReimplementation(initialize_pretrained)
    else:
        raise ValueError(f"Unknown baseline: {model_id}")
    return Baseline(model_id, core)
