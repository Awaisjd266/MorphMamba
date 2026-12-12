"""Joint segmentation, validity-aware morphology, boundary and topology loss."""

import torch
from torch import Tensor
from torch.nn import functional as F


def segmentation_loss(logits: Tensor, target: Tensor) -> Tensor:
    p = logits.sigmoid()
    dice = (2 * (p * target).sum((1, 2, 3)) + 1e-6) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1e-6)
    return F.binary_cross_entropy_with_logits(logits, target) + (1 - dice).mean()


def soft_erode(x: Tensor) -> Tensor:
    return torch.minimum(-F.max_pool2d(-x, (3, 1), 1, (1, 0)), -F.max_pool2d(-x, (1, 3), 1, (0, 1)))


def soft_skeleton(x: Tensor, iterations: int = 10) -> Tensor:
    opened = F.max_pool2d(soft_erode(x), 3, 1, 1)
    skeleton = F.relu(x - opened)
    for _ in range(iterations):
        x = soft_erode(x)
        delta = F.relu(x - F.max_pool2d(soft_erode(x), 3, 1, 1))
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return skeleton


def topology_loss(probability: Tensor, target: Tensor) -> Tensor:
    dims = (1, 2, 3)
    predicted, actual = soft_skeleton(probability), soft_skeleton(target)
    tp = ((predicted * target).sum(dims) + 1e-6) / (predicted.sum(dims) + 1e-6)
    ts = ((actual * probability).sum(dims) + 1e-6) / (actual.sum(dims) + 1e-6)
    nonempty = (target.sum(dims) > 0).to(probability.dtype)
    value = 1 - 2 * tp * ts / (tp + ts + 1e-6)
    return (value * nonempty).sum() / nonempty.sum().clamp_min(1)


def weighted_mean(value: Tensor, weight: Tensor) -> Tensor:
    return (value * weight).sum() / weight.sum().clamp_min(1)


def morphology_loss(prediction: Tensor, raw: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    size = prediction.shape[-2:]

    def pool(value: Tensor) -> Tensor:
        return F.adaptive_avg_pool2d(value, size)

    occupancy = pool(target[:, :1])
    occupancy_loss = segmentation_loss(raw[:, :1], occupancy)
    # Pool each target only over its valid pixels. Invalid geometry never dilutes regression.
    orientation_weight = valid[:, :1] * target[:, 6:7]
    oweight = pool(orientation_weight)
    orientation = pool(target[:, 1:3] * orientation_weight) / oweight.clamp_min(1e-6)
    norm = orientation.norm(dim=1, keepdim=True)
    orientation = orientation / norm.clamp_min(1e-6)
    oweight = oweight * (norm > 1e-6)
    orientation_loss = weighted_mean((1 - (prediction[:, 1:3] * orientation).sum(1, keepdim=True)).clamp(0, 2), oweight)
    regressions = []
    for channel, validity in ((3, 1), (4, 2), (6, 3)):
        weight = pool(valid[:, validity : validity + 1])
        reference = pool(target[:, channel : channel + 1] * valid[:, validity : validity + 1]) / weight.clamp_min(1e-6)
        regressions.append(
            weighted_mean(F.smooth_l1_loss(prediction[:, channel : channel + 1], reference, reduction="none"), weight)
        )
    junction = F.adaptive_max_pool2d(target[:, 5:6], size)
    bce = F.binary_cross_entropy_with_logits(raw[:, 5:6], junction, reduction="none")
    junction_loss = ((1 - (-bce).exp()).square() * bce).mean()
    return occupancy_loss + (orientation_loss + sum(regressions) + junction_loss) / 5


def complete_loss(output: dict[str, Tensor], target: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
    losses = {
        "seg": segmentation_loss(output["logits"], target["mask"]),
        "morph": morphology_loss(output["morphology"], output["morphology_raw"], target["geometry"], target["valid"]),
        "boundary": segmentation_loss(output["boundary"], target["boundary"]),
        "skeleton": segmentation_loss(output["skeleton"], target["skeleton"]),
        "topology": topology_loss(output["logits"].sigmoid(), target["mask"]),
    }
    total = sum(
        losses[name] * weight
        for name, weight in (("seg", 1), ("morph", 0.3), ("boundary", 0.5), ("skeleton", 0.3), ("topology", 0.3))
    )
    return total, losses
