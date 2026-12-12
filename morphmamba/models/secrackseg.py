"""Paper-guided SECrackSeg reconstruction, DOI 10.3390/s25092642.

This is explicitly NOT an author-released implementation. The paper's Hiera-L
backbone, 64-wide adapters, five dilation rates, hybrid upsampling, Laplacian
edge attention and three supervised heads are implemented here. Unspecified
choices: 64 decoder/branch channels, attention ratio 16, spatial kernel 7,
three heads at the decoder stages, and align_corners=False. Record these in
every experiment. The frozen encoder uses original SAM2 (not SAM2.1) weights.
"""

import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[2]


def double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class AdapterBlock(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block
        dim = block.norm1.normalized_shape[0]
        self.adapter = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, dim), nn.GELU())

    def forward(self, x):
        def apply(value):
            return self.block(value + self.adapter(value))

        return checkpoint(apply, x, use_reentrant=False) if self.training and torch.is_grad_enabled() else apply(x)


class MSDC(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Conv2d(channels, 64, 3, padding=rate, dilation=rate) for rate in (1, 3, 6, 12, 24)
        )
        self.fuse = nn.Sequential(nn.Conv2d(320, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU())

    def forward(self, x):
        return self.fuse(torch.cat([F.relu(branch(x)) for branch in self.branches], 1))


class HybridUpsampling(nn.Module):
    def __init__(self):
        super().__init__()
        self.slice = nn.Sequential(nn.Conv2d(64, 256, 1), nn.PixelShuffle(2))
        self.deconv = nn.ConvTranspose2d(64, 64, 3, stride=2, padding=1, output_padding=1)
        self.fuse = nn.Conv2d(192, 64, 1)

    def forward(self, x):
        bilinear = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.fuse(torch.cat((self.slice(x), bilinear, self.deconv(x)), 1))


class EdgeAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.channel = nn.Sequential(nn.Conv2d(64, 4, 1), nn.ReLU(), nn.Conv2d(4, 64, 1))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3)
        self.first, self.second = double_conv(64, 64), double_conv(64, 64)

    def forward(self, x, edge):
        fused = x * F.interpolate(edge, size=x.shape[-2:], mode="bilinear", align_corners=False)
        alpha = (
            self.channel(F.adaptive_avg_pool2d(fused, 1)) + self.channel(F.adaptive_max_pool2d(fused, 1))
        ).sigmoid()
        first = alpha * self.first(fused)
        beta = self.spatial(torch.cat((first.amax(1, keepdim=True), first.mean(1, keepdim=True)), 1)).sigmoid()
        return fused + beta * self.second(first)


class SECrackSegReimplementation(nn.Module):
    def __init__(self, initialize_pretrained=True):
        super().__init__()
        upstream = ROOT / "external/sam2"
        if str(upstream) not in sys.path:
            sys.path.insert(0, str(upstream))
        from sam2.modeling.backbones.hieradet import Hiera

        self.encoder = Hiera(
            embed_dim=144,
            num_heads=2,
            stages=(2, 6, 36, 4),
            global_att_blocks=(23, 33, 43),
            window_pos_embed_bkg_spatial_size=(7, 7),
            window_spec=(8, 4, 16, 8),
        )
        if initialize_pretrained:
            path = ROOT / "cache/weights/sam2_hiera_large.pt"
            snapshot = torch.load(path, map_location="cpu", weights_only=True)
            prefix = "image_encoder.trunk."
            weights = {key[len(prefix) :]: value for key, value in snapshot["model"].items() if key.startswith(prefix)}
            self.encoder.load_state_dict(weights, strict=True)
        self.encoder.requires_grad_(False)
        self.encoder.blocks = nn.ModuleList(AdapterBlock(block) for block in self.encoder.blocks)
        self.skip = nn.ModuleList(MSDC(channels) for channels in (144, 288, 576, 1152))
        self.upsample = nn.ModuleList(HybridUpsampling() for _ in range(3))
        self.decoder = nn.ModuleList(double_conv(128, 64) for _ in range(3))
        self.attention = nn.ModuleList(EdgeAttention() for _ in range(3))
        self.heads = nn.ModuleList(nn.Conv2d(64, 1, 1) for _ in range(3))
        self.register_buffer(
            "laplacian", torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]])[None, None]
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, image):
        gray = 0.299 * image[:, :1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]
        edge = F.conv2d(gray, self.laplacian, padding=1).abs()
        features = [module(value) for module, value in zip(self.skip, self.encoder((image - self.mean) / self.std))]
        value, heads = features[-1], []
        for index in range(3):
            value = self.upsample[index](value)
            reference = features[2 - index]
            value = F.interpolate(value, size=reference.shape[-2:], mode="bilinear", align_corners=False)
            value = self.decoder[index](torch.cat((value, reference), 1))
            value = self.attention[index](value, edge)
            heads.append(
                F.interpolate(self.heads[index](value), size=image.shape[-2:], mode="bilinear", align_corners=False)
            )
        return {"logits": heads[-1], "supervision_logits": heads}
