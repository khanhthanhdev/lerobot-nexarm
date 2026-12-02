import pytest

pytest.importorskip("lerobot_policy_dem", reason="install the `dem` extra")

import torch  # noqa: E402
from lerobot_policy_dem.curve_clock import (  # noqa: E402
    clock_from_logits,
    cubic_basis,
    decode,
    demo_clock,
    demo_curve,
    fit_matrix,
    uniform_clock,
)


def test_fit_then_uniform_decode_is_a_projection():
    fit = fit_matrix(16, 12)
    basis = cubic_basis(torch.linspace(0, 1, 16), 12)
    proj = basis @ fit
    assert torch.allclose(proj @ proj, proj, atol=1e-4)
    # A cubic polynomial lies in the spline space, so the projection keeps it.
    s = torch.linspace(0, 1, 16)
    cubic = (2 * s**3 - s**2 + 0.5 * s - 1)[:, None]
    assert torch.allclose(proj @ cubic, cubic, atol=1e-4)


def test_clock_is_strictly_increasing_from_zero_to_one_even_for_extreme_logits():
    logits = torch.tensor([[50.0, -50.0, 50.0, -50.0, 0.0], [-50.0] * 4 + [50.0]])
    phi = clock_from_logits(logits, 16)
    assert phi.shape == (2, 16)
    assert torch.all(phi[:, 0] == 0) and torch.allclose(phi[:, -1], torch.ones(2))
    assert torch.all(phi.diff(dim=-1) > 0)


def test_free_clock_matches_secd_equations():
    eps, logits = 1e-4, torch.randn(3, 15)
    increments = eps + (1 - 15 * eps) * logits.exp() / logits.exp().sum(-1, keepdim=True)
    expected = torch.cat([torch.zeros(3, 1), increments.cumsum(-1)], dim=-1)
    assert torch.allclose(clock_from_logits(logits, 16, eps), expected, atol=1e-6)


def test_zero_logits_give_the_uniform_clock():
    assert torch.allclose(clock_from_logits(torch.zeros(2, 5), 16), uniform_clock(2, 16), atol=1e-6)


def test_demo_clock_by_hand():
    # Steps of length 3 and 1: the middle command sits at 3/4 of the progress (up to the floors).
    actions = torch.tensor([[[0.0, 0.0], [3.0, 0.0], [3.0, 1.0]]])
    assert demo_clock(actions)[0, 1].item() == pytest.approx(0.75, abs=1e-3)


def test_demo_curve_resamples_at_uniform_progress():
    actions = torch.tensor([[[0.0, 0.0], [3.0, 0.0], [3.0, 1.0]]])
    curve = demo_curve(actions, demo_clock(actions))
    # Progress 0.5 is two thirds of the way along the first step.
    assert torch.allclose(curve[0, 1], torch.tensor([2.0, 0.0]), atol=1e-2)
    assert torch.allclose(curve[0, [0, 2]], actions[0, [0, 2]], atol=1e-4)


def test_decode_passes_gradients_and_jvp_to_the_clock():
    fit = fit_matrix(16, 12).double()
    samples = torch.randn(2, 16, 3, dtype=torch.float64)

    def chunk_of(logits):
        return decode(samples, clock_from_logits(logits, 16), fit)[0]

    logits, tangent = torch.randn(2, 5, dtype=torch.float64), torch.randn(2, 5, dtype=torch.float64)
    _, jvp = torch.func.jvp(chunk_of, (logits,), (tangent,))
    h = 1e-3
    finite = (chunk_of(logits + h * tangent) - chunk_of(logits - h * tangent)) / (2 * h)
    assert torch.allclose(jvp, finite, atol=1e-3)
    assert jvp.abs().sum() > 0
