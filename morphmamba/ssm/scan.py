"""Independent scan lines and exact diagonal ZOH selective recurrence.

Coordinates are (y, x); axial orientation channels encode (cos(2θ), sin(2θ))
where θ is measured from the positive x axis. Hillis–Steele has O(L log L)
work. This portable implementation is a reference, not a fused CUDA kernel.
"""

import math
import os
from functools import lru_cache

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

DIRECTIONS = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1))


@lru_cache(maxsize=32)
def line_groups(height: int, width: int) -> tuple[tuple[Tensor, Tensor], ...]:
    """Group equal-length boundary-started lines; no padding or shared states."""
    groups: dict[int, list[tuple[list[int], int]]] = {}
    for direction, (dy, dx) in enumerate(DIRECTIONS):
        for y in range(height):
            for x in range(width):
                if 0 <= y - dy < height and 0 <= x - dx < width:
                    continue
                line, yy, xx = [], y, x
                while 0 <= yy < height and 0 <= xx < width:
                    line.append(yy * width + xx)
                    yy, xx = yy + dy, xx + dx
                groups.setdefault(len(line), []).append((line, direction))
    return tuple(
        (
            torch.tensor([line for line, _ in group], dtype=torch.long),
            torch.tensor([d for _, d in group], dtype=torch.long),
        )
        for _, group in sorted(groups.items())
    )


def discrepancy(g: Tensor, angles: Tensor) -> Tensor:
    """Equation 13, g=(batch_lines, length, 7). First predecessor is self."""
    previous = torch.cat((g[:, :1], g[:, :-1]), dim=1)
    p, u, v, curvature, width, junction, reliability = g.unbind(-1)
    pp, pu, pv, _, pw, pj, pc = previous.unbind(-1)
    compatibility = ((1 + u * torch.cos(2 * angles[:, None]) + v * torch.sin(2 * angles[:, None])) / 2).clamp(0, 1)
    q, pq = p * reliability * (1 - junction), pp * pc * (1 - pj)
    similarity = (u * pu + v * pv).clamp(-1, 1)
    return (
        (
            q * (1 - compatibility) * (1 - curvature)
            + q * pq * (1 - similarity) / 2
            + (p - pp).abs()
            + p * pp * (width - pw).abs()
        )
        / 4
    ).clamp(0, 1)


def affine_scan(alpha: Tensor, forcing: Tensor, initial: Tensor, parallel: bool = True) -> Tensor:
    """Inclusive scan of h[t]=alpha[t]*h[t-1]+forcing[t], time dimension 1."""
    if parallel and alpha.device.type == "cpu" and os.environ.get("MORPHMAMBA_SCAN_BACKEND") == "numba":
        from morphmamba.ssm.cpu_scan import affine_scan_cpu

        return affine_scan_cpu(alpha, forcing, initial)
    if not parallel:
        state, outputs = initial, []
        for a, b in zip(alpha.unbind(1), forcing.unbind(1)):
            state = a * state + b
            outputs.append(state)
        return torch.stack(outputs, 1)
    a, b, offset = alpha, forcing, 1
    while offset < a.shape[1]:
        old_a, old_b = a, b
        a = torch.cat((old_a[:, :offset], old_a[:, offset:] * old_a[:, :-offset]), 1)
        b = torch.cat((old_b[:, :offset], old_b[:, offset:] + old_a[:, offset:] * old_b[:, :-offset]), 1)
        offset *= 2
    return b + a * initial[:, None]


def selective_chunk(
    x: Tensor,
    delta: Tensor,
    b: Tensor,
    c: Tensor,
    a: Tensor,
    skip: Tensor,
    rho: Tensor,
    initial: Tensor,
    parallel: bool = True,
) -> tuple[Tensor, Tensor]:
    """Float32 recurrence preserves current forcing when history is attenuated."""
    z = delta[..., None].float() * a.float()
    alpha = rho[..., None].float() * z.exp()
    forcing = z.expm1() / a.float() * b[:, :, None, :].float() * x[..., None].float()
    states = affine_scan(alpha, forcing, initial.float(), parallel)
    y = (states * c[:, :, None, :].float()).sum(-1) + skip.float() * x.float()
    return y, states[:, -1]


class SelectiveSSM(nn.Module):
    """Eight shared-parameter scans, checkpointed token/line chunks."""

    def __init__(
        self, channels: int, state_dim: int = 16, mode: str = "morph", chunk_size: int = 32, line_batch: int = 32
    ) -> None:
        super().__init__()
        self.channels, self.state_dim, self.mode = channels, state_dim, mode
        self.chunk_size, self.line_batch = chunk_size, line_batch
        self.delta = nn.Linear(channels, channels)
        self.bc = nn.Linear(channels, 2 * state_dim)
        self.a_log = nn.Parameter(torch.arange(1, state_dim + 1).float().log().repeat(channels, 1))
        self.skip = nn.Parameter(torch.ones(channels))
        if mode != "plain":
            self.gamma = nn.Parameter(torch.zeros(channels))
        if mode == "generic":
            self.generic = nn.Linear(channels, 1)
        self.direction_gate = nn.Conv2d(channels + 7, 8, 1)
        self.projection = nn.Conv2d(channels, channels, 1)

    def forward(self, feature: Tensor, morphology: Tensor, eta: float = 1.0) -> Tensor:
        if not 0 <= eta <= 1:
            raise ValueError("eta must be in [0,1]")
        batch, channels, height, width = feature.shape
        x = feature.flatten(2).transpose(1, 2)
        g = morphology.flatten(2).transpose(1, 2)
        delta = F.softplus(self.delta(x)).clamp(1e-4, 1)
        b, c = self.bc(x).chunk(2, -1)
        a = -self.a_log.clamp(-12, 12).exp()
        weights = self.direction_gate(torch.cat((feature, morphology), 1)).softmax(1).flatten(2)
        output = feature.new_zeros((batch, height * width, channels), dtype=torch.float32)
        angles = feature.new_tensor([math.atan2(dy, dx) for dy, dx in DIRECTIONS])
        # Group all directions together; gather/scatter is an exact inverse per direction.
        for cpu_indices, cpu_directions in line_groups(height, width):
            for start in range(0, len(cpu_indices), self.line_batch):
                indices = cpu_indices[start : start + self.line_batch].to(feature.device)
                directions = cpu_directions[start : start + self.line_batch].to(feature.device)
                lines, length = indices.shape
                xx = x[:, indices].reshape(batch * lines, length, channels)
                dd = delta[:, indices].reshape_as(xx)
                bb = b[:, indices].reshape(batch * lines, length, self.state_dim)
                cc = c[:, indices].reshape_as(bb)
                gg = g[:, indices].reshape(batch * lines, length, 7)
                if self.mode == "plain":
                    rho = xx.new_ones((*xx.shape[:2], channels))
                else:
                    mismatch = (
                        self.generic(xx).sigmoid().squeeze(-1)
                        if self.mode == "generic"
                        else discrepancy(gg, angles[directions].repeat(batch))
                    )
                    rho = torch.exp(-eta * F.softplus(self.gamma.float()) * mismatch[..., None].float())
                state = xx.new_zeros((batch * lines, channels, self.state_dim), dtype=torch.float32)
                ys = []
                chunk_size = self.chunk_size
                for pos in range(0, length, chunk_size):
                    args = (
                        xx[:, pos : pos + chunk_size],
                        dd[:, pos : pos + chunk_size],
                        bb[:, pos : pos + chunk_size],
                        cc[:, pos : pos + chunk_size],
                        a,
                        self.skip,
                        rho[:, pos : pos + chunk_size],
                        state,
                    )
                    if (
                        self.training
                        and torch.is_grad_enabled()
                        and os.environ.get("MORPHMAMBA_CHECKPOINT", "on") != "off"
                    ):
                        yy, state = checkpoint(selective_chunk, *args, use_reentrant=False)
                    else:
                        yy, state = selective_chunk(*args)
                    ys.append(yy)
                yy = torch.cat(ys, 1).reshape(batch, lines, length, channels)
                ww = weights[:, directions[:, None], indices].unsqueeze(-1)
                flat_index = indices.flatten()[None, :, None].expand(batch, -1, channels)
                output = output.scatter_add(1, flat_index, (yy * ww).reshape(batch, -1, channels))
        return self.projection(output.transpose(1, 2).reshape(batch, channels, height, width).to(feature.dtype))
