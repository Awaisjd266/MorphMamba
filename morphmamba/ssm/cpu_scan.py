"""Optional compiled FP32 scan with an analytic first-order adjoint.

No fast-math, approximation, padding, parameter or direction changes. Time is
sequential within each independent line. Torch differentiates the ZOH inputs.
Install the ``cpu`` extra and opt in with MORPHMAMBA_SCAN_BACKEND=numba.
"""

import numpy as np
import torch
from numba import njit


@njit(cache=True, nogil=True, fastmath=False)
def _forward(alpha, forcing, initial):
    lines, length, channels, states = alpha.shape
    output = np.empty_like(alpha)
    for line in range(lines):
        for time in range(length):
            for channel in range(channels):
                for state in range(states):
                    previous = initial[line, channel, state] if time == 0 else output[line, time - 1, channel, state]
                    output[line, time, channel, state] = (
                        alpha[line, time, channel, state] * previous + forcing[line, time, channel, state]
                    )
    return output


@njit(cache=True, nogil=True, fastmath=False)
def _backward(alpha, output, initial, gradient):
    lines, length, channels, states = alpha.shape
    da, db, carry = np.empty_like(alpha), np.empty_like(alpha), np.zeros_like(initial)
    for line in range(lines):
        for time in range(length - 1, -1, -1):
            for channel in range(channels):
                for state in range(states):
                    accumulated = gradient[line, time, channel, state] + carry[line, channel, state]
                    previous = initial[line, channel, state] if time == 0 else output[line, time - 1, channel, state]
                    da[line, time, channel, state] = accumulated * previous
                    db[line, time, channel, state] = accumulated
                    carry[line, channel, state] = accumulated * alpha[line, time, channel, state]
    return da, db, carry


class _CPUScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, alpha, forcing, initial):
        alpha, forcing, initial = (x.contiguous() for x in (alpha, forcing, initial))
        output = torch.from_numpy(_forward(alpha.detach().numpy(), forcing.detach().numpy(), initial.detach().numpy()))
        ctx.save_for_backward(alpha, output, initial)
        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gradient):
        alpha, output, initial = ctx.saved_tensors
        arrays = _backward(
            alpha.detach().numpy(), output.detach().numpy(), initial.detach().numpy(), gradient.contiguous().numpy()
        )
        return tuple(torch.from_numpy(x) for x in arrays)


def affine_scan_cpu(alpha, forcing, initial):
    if any(x.device.type != "cpu" or x.dtype != torch.float32 for x in (alpha, forcing, initial)):
        raise ValueError("The compiled CPU scan requires CPU float32 inputs")
    return _CPUScan.apply(alpha, forcing, initial)
