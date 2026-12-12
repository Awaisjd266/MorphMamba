"""Compiled scan must preserve values, every input gradient and chunk carry."""

import pytest
import torch

pytest.importorskip("numba")

from morphmamba.ssm.scan import SelectiveSSM, selective_chunk


@pytest.mark.parametrize("length", [1, 7, 32, 37])
@pytest.mark.parametrize("eta", [0.0, 1.0])
@pytest.mark.parametrize("compiled_backend", ["numba"])
def test_compiled_chunk_matches_reference(monkeypatch, length, eta, compiled_backend):
    torch.manual_seed(51)
    lines, channels, state = 3, 5, 4
    args = (
        torch.randn(lines, length, channels),
        torch.rand(lines, length, channels).clamp_min(1e-4),
        torch.randn(lines, length, state),
        torch.randn(lines, length, state),
        -torch.rand(channels, state).clamp_min(0.05),
        torch.randn(channels),
        torch.exp(-eta * torch.rand(lines, length, channels)),
        torch.randn(lines, channels, state),
    )
    values, gradients = [], []
    gy, gh = torch.randn_like(args[0]), torch.randn_like(args[-1])
    for backend in ("reference", compiled_backend):
        monkeypatch.setenv("MORPHMAMBA_SCAN_BACKEND", backend)
        inputs = [v.clone().requires_grad_() for v in args]
        ys, carry = [], inputs[-1]
        for pos in range(0, length, 11):
            y, carry = selective_chunk(
                *(v[:, pos : pos + 11] if i in (0, 1, 2, 3, 6) else v for i, v in enumerate(inputs[:-1])), carry
            )
            ys.append(y)
        y = torch.cat(ys, 1)
        ((y * gy).sum() + (carry * gh).sum()).backward()
        values.append((y.detach(), carry.detach()))
        gradients.append([v.grad for v in inputs])
    for reference, compiled in zip(values[0] + tuple(gradients[0]), values[1] + tuple(gradients[1])):
        torch.testing.assert_close(compiled, reference, atol=2e-5, rtol=3e-5)


@pytest.mark.parametrize("eta", [0.0, 1.0])
@pytest.mark.parametrize("backend", ["numba"])
def test_all_eight_directions_parameter_gradients(monkeypatch, eta, backend):
    torch.manual_seed(41)
    source = SelectiveSSM(8, 4)
    feature, morphology = torch.randn(2, 8, 7, 9), torch.rand(2, 7, 7, 9)
    outputs, gradients = [], []
    for mode in ("reference", backend):
        monkeypatch.setenv("MORPHMAMBA_SCAN_BACKEND", mode)
        monkeypatch.setenv("MORPHMAMBA_CHECKPOINT", "off")
        inputs = [v.clone().requires_grad_() for v in (feature, morphology)]
        source.zero_grad(set_to_none=True)
        output = source(*inputs, eta=eta)
        output.square().mean().backward()
        outputs.append(output.detach())
        gradients.append([x.grad.clone() for x in inputs] + [p.grad.clone() for p in source.parameters()])
    torch.testing.assert_close(outputs[1], outputs[0], atol=2e-5, rtol=3e-5)
    for reference, compiled in zip(gradients[0], gradients[1]):
        torch.testing.assert_close(compiled, reference, atol=3e-5, rtol=5e-4)
