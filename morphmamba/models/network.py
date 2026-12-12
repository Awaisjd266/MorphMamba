"""Seven-component MorphMamba architecture from the supplied methodology."""

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from morphmamba.ssm.scan import SelectiveSSM

VARIANTS = ("cnn", "ssm", "plain", "generic", "morph", "full")


@dataclass
class ModelConfig:
    channels: tuple[int, ...] = (64, 128, 256, 512)
    depths: tuple[int, ...] = (1, 2, 2, 2)
    state_dim: int = 16
    variant: str = "full"

    def __post_init__(self) -> None:
        self.channels, self.depths = tuple(self.channels), tuple(self.depths)
        if len(self.channels) != 4 or len(self.depths) != 4:
            raise ValueError("Exactly four encoder stages are required")
        if any(v <= 0 or v % 8 for v in self.channels) or any(v < 1 for v in self.depths):
            raise ValueError("Widths must be positive multiples of 8; depths must be positive")
        if self.state_dim < 1 or self.variant not in VARIANTS:
            raise ValueError("Invalid state dimension or variant")


def conv(in_channels: int, out_channels: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride, 1), nn.GroupNorm(8, out_channels), nn.GELU())


def resize(x: Tensor, reference: Tensor) -> Tensor:
    return F.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=False)


def decode_morphology(raw: Tensor) -> Tensor:
    orientation = raw[:, 1:3] / raw[:, 1:3].norm(dim=1, keepdim=True).clamp_min(1e-6)
    return torch.cat((raw[:, :1].sigmoid(), orientation, raw[:, 3:].sigmoid()), 1)


def pool_morphology(g: Tensor, size: tuple[int, int]) -> Tensor:
    p = F.adaptive_avg_pool2d(g[:, :1], size)
    other = F.adaptive_avg_pool2d(g[:, :1] * g[:, 1:], size) / p.clamp_min(1e-6)
    magnitude = other[:, :2].norm(dim=1, keepdim=True)
    return torch.cat(
        (p, other[:, :2] / magnitude.clamp_min(1e-6), other[:, 2:5], other[:, 5:6] * magnitude.clamp(0, 1)), 1
    )


class MorphologyConvolution(nn.Module):
    def __init__(self, channels: int, guided: bool = True) -> None:
        super().__init__()
        self.guided = guided
        self.kernels = nn.ModuleList(
            [
                nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
                nn.Conv2d(channels, channels, (1, 5), padding=(0, 2), groups=channels),
                nn.Conv2d(channels, channels, (5, 1), padding=(2, 0), groups=channels),
            ]
        )
        # Only support weights are trainable, avoiding inactive off-diagonal parameters.
        self.diagonal = nn.Parameter(torch.empty(2, channels, 5))
        nn.init.kaiming_uniform_(self.diagonal, a=math.sqrt(5))
        self.register_buffer("supports", torch.stack((torch.eye(5), torch.eye(5).flip(1))))
        self.gate = nn.Conv2d(channels + (7 if guided else 0), 5, 1)
        self.project = nn.Conv2d(channels, channels, 1)

    def forward(self, x: Tensor, g: Tensor) -> Tensor:
        weights = self.gate(torch.cat((x, g), 1) if self.guided else x).softmax(1)
        responses = [kernel(x) for kernel in self.kernels]
        for direction in range(2):
            kernel = self.diagonal[direction, :, :, None] * self.supports[direction]
            responses.append(F.conv2d(x, kernel[:, None], padding=2, groups=x.shape[1]))
        local = sum(weights[:, k : k + 1] * response for k, response in enumerate(responses))
        return self.project(F.gelu(local))


class EncoderBlock(nn.Module):
    def __init__(self, channels: int, state_dim: int, variant: str, stage: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.use_local = stage == 0 or variant != "ssm"
        self.use_ssm = stage > 0 and variant != "cnn"
        self.guided = variant in ("morph", "full")
        if self.use_local:
            self.local = MorphologyConvolution(channels, guided=variant == "full")
        if self.use_ssm:
            mode = "morph" if self.guided else ("generic" if variant == "generic" else "plain")
            self.ssm = SelectiveSSM(channels, state_dim, mode)
        if self.use_local and self.use_ssm:
            self.fusion = nn.Conv2d(2 * channels + (7 if variant == "full" else 0), channels, 1)
        self.output = nn.Conv2d(channels, channels, 1)

    def forward(self, x: Tensor, g: Tensor, eta: float) -> Tensor:
        normalized = self.norm(x)
        local = self.local(normalized, g) if self.use_local else None
        context = self.ssm(normalized, g, eta) if self.use_ssm else None
        if local is not None and context is not None:
            parts = [local, context] + ([g] if self.guided and self.local.guided else [])
            gate = self.fusion(torch.cat(parts, 1)).sigmoid()
            combined = gate * local + (1 - gate) * context
        else:
            combined = local if local is not None else context
        return x + self.output(F.gelu(combined))


class MorphMamba(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        c, depths = self.config.channels, self.config.depths
        self.shallow, self.stem = conv(3, 16), conv(16, 32, 2)
        self.morphology = nn.Sequential(conv(32, 32), nn.Conv2d(32, 7, 1))
        self.down = nn.ModuleList([conv(32 if i == 0 else c[i - 1], c[i], 2) for i in range(4)])
        self.blocks = nn.ModuleList(
            [
                nn.ModuleList(
                    [EncoderBlock(c[i], self.config.state_dim, self.config.variant, i) for _ in range(depths[i])]
                )
                for i in range(4)
            ]
        )
        self.deep = conv(c[3] + 7, 128)
        self.decoder = nn.ModuleList([conv(128 + c[i] + 7, 128) for i in range(3)])
        self.stem_decoder, self.shallow_decoder = conv(128 + 32, 64), conv(64 + 16, 32)
        self.heads = nn.Conv2d(32, 3, 1)
        self.refine = nn.Conv2d(34, 1, 3, padding=1)

    def forward(self, image: Tensor, eta: float = 1.0) -> dict[str, Tensor]:
        shallow = self.shallow(image)
        stem = self.stem(shallow)
        raw = self.morphology(stem)
        morphology = decode_morphology(raw)
        features, geometries, x = [], [], stem
        for down, blocks in zip(self.down, self.blocks):
            x = down(x)
            g = pool_morphology(morphology, x.shape[-2:])
            for block in blocks:
                x = block(x, g, eta)
            features.append(x)
            geometries.append(g)
        decoded = self.deep(torch.cat((x, geometries[-1]), 1))
        for i in (2, 1, 0):
            decoded = self.decoder[i](torch.cat((resize(decoded, features[i]), features[i], geometries[i]), 1))
        decoded = self.stem_decoder(torch.cat((resize(decoded, stem), stem), 1))
        decoded = self.shallow_decoder(torch.cat((resize(decoded, shallow), shallow), 1))
        mask, boundary, skeleton = self.heads(decoded).split(1, 1)
        refined = mask + self.refine(torch.cat((decoded, boundary.sigmoid(), skeleton.sigmoid()), 1))
        return {
            "logits": refined,
            "boundary": boundary,
            "skeleton": skeleton,
            "morphology": morphology,
            "morphology_raw": raw,
        }

    def metadata(self) -> dict:
        return {
            "model_config": asdict(self.config),
            "total_parameters": sum(p.numel() for p in self.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }
