import math

import pytest
import torch

from morphmamba.ssm.scan import DIRECTIONS, affine_scan, discrepancy, line_groups, selective_chunk


@pytest.mark.parametrize("shape", [(1, 1), (3, 7), (7, 5), (8, 8)])
def test_scans_are_permutations(shape):
    height, width = shape
    for direction, (dy, dx) in enumerate(DIRECTIONS):
        ids = []
        for indices, directions in line_groups(height, width):
            for line in indices[directions == direction]:
                ids.extend(line.tolist())
                yy, xx = int(line[0]) // width, int(line[0]) % width
                assert not (0 <= yy - dy < height and 0 <= xx - dx < width)
                for before, after in zip(line[:-1], line[1:]):
                    assert int(after // width - before // width) == dy
                    assert int(after % width - before % width) == dx
        assert sorted(ids) == list(range(height * width))


@pytest.mark.parametrize("eta", [0.0, 1.0])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_selective_forward_and_gradients(eta, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(42)
    shape = (2, 9, 3)
    x = torch.randn(shape, device=device, requires_grad=True)
    delta = torch.rand(shape, device=device, requires_grad=True)
    b = torch.randn(2, 9, 4, device=device, requires_grad=True)
    c = torch.randn_like(b, requires_grad=True)
    a = (-torch.rand(3, 4, device=device) - 0.1).requires_grad_()
    skip = torch.randn(3, device=device, requires_grad=True)
    gamma = torch.zeros(3, device=device, requires_grad=True)
    mismatch = torch.rand(2, 9, device=device)
    rho = torch.exp(-eta * torch.nn.functional.softplus(gamma) * mismatch[..., None])
    initial = torch.randn(2, 3, 4, device=device, requires_grad=True)
    variables = (x, delta, b, c, a, skip, gamma, initial)
    reference, _ = selective_chunk(x, delta, b, c, a, skip, rho, initial, False)
    parallel, _ = selective_chunk(x, delta, b, c, a, skip, rho, initial, True)
    torch.testing.assert_close(parallel, reference, rtol=3e-5, atol=3e-6)
    grad_reference = torch.autograd.grad(reference.square().sum(), variables, retain_graph=True)
    grad_parallel = torch.autograd.grad(parallel.square().sum(), variables)
    for expected, actual in zip(grad_reference, grad_parallel):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, rtol=5e-4, atol=3e-5)
    if eta == 0:
        assert torch.equal(rho, torch.ones_like(rho))
    assert (rho > 0).all() and (rho <= 1).all()


def test_discrepancy_bounds_first_token_and_axial_orientation():
    g = torch.rand(3, 13, 7)
    theta = torch.rand(3, 13) * math.pi
    g[..., 1], g[..., 2] = (2 * theta).cos(), (2 * theta).sin()
    angles = torch.tensor([0.0, math.pi / 4, math.pi / 2])
    mismatch = discrepancy(g, angles)
    assert (mismatch >= 0).all() and (mismatch <= 1).all()
    horizontal = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.2, 0.0, 1.0]).expand(1, 6, 7)
    torch.testing.assert_close(discrepancy(horizontal, torch.tensor([0.0])), torch.zeros(1, 6))
    torch.testing.assert_close(discrepancy(horizontal, torch.tensor([math.pi])), torch.zeros(1, 6), atol=1e-7, rtol=0)


def test_contraction_and_independent_initial_state():
    alpha = torch.full((2, 100, 3, 4), 0.9)
    forcing = torch.ones_like(alpha)
    output = affine_scan(alpha, forcing, torch.zeros(2, 3, 4))
    assert output.max() <= 1 / (1 - 0.9) + 1e-5
    forcing[1] = 0
    output = affine_scan(alpha, forcing, torch.zeros(2, 3, 4))
    assert torch.equal(output[1], torch.zeros_like(output[1]))
