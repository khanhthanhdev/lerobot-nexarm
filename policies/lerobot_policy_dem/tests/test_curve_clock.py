import pytest

pytest.importorskip("lerobot_policy_dem", reason="install the `dem` extra")

import torch  # noqa: E402
from lerobot_policy_dem.curve_clock import (  # noqa: E402
    clock_from_logits,
    cubic_basis,
    cubic_basis_and_deriv,
    cubic_basis_deriv,
    decode,
    demo_clock,
    demo_curve,
    eval_curve_at_phase,
    fit_matrix,
    linear_basis,
    project_to_curve_phase,
    uniform_clock,
)


def test_fit_then_uniform_decode_is_a_projection():
    fit = fit_matrix(16, 12)
    basis = cubic_basis(torch.linspace(0, 1, 16), 12)
    # Clamped cubic B-spline interpolates endpoints and stays well conditioned.
    assert basis[0, 0].item() == pytest.approx(1.0)
    assert basis[-1, -1].item() == pytest.approx(1.0)
    sv = torch.linalg.svdvals(basis)
    assert (sv[0] / sv[-1]).item() < 10.0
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
    # Zeroing the second dimension (e.g. a binary gripper jump) keeps progress driven by the first only.
    with_jump = torch.tensor([[[0.0, 0.0], [1.0, 10.0], [2.0, 10.0]]])
    weighted = demo_clock(with_jump, dim_weights=torch.tensor([1.0, 0.0]))
    assert weighted[0, 1].item() == pytest.approx(0.5, abs=1e-3)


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


def test_unclamped_clock_stays_monotone_and_in_bounds():
    logits = torch.randn(3, 5, requires_grad=True)
    horizon_logit = torch.tensor([-50.0, 0.0, 50.0], requires_grad=True)
    phi = clock_from_logits(logits, 16, horizon_logit=horizon_logit, horizon_min=0.25)
    assert phi.shape == (3, 16)
    assert torch.all(phi[:, 0] == 0.0)
    assert torch.all(phi.diff(dim=-1) > 0)
    assert phi[0, -1].item() == pytest.approx(0.25, abs=1e-4)
    assert 0.25 < phi[1, -1].item() < 1.0
    assert phi[2, -1].item() == pytest.approx(1.0, abs=1e-4)
    phi.sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert horizon_logit.grad is not None and horizon_logit.grad[1].abs() > 1e-3


def test_cubic_basis_and_deriv_matches_finite_diff_and_jvp():
    phi = torch.linspace(0.02, 0.98, 25, dtype=torch.float64)
    basis, dbasis = cubic_basis_and_deriv(phi, 12)
    assert torch.allclose(basis, cubic_basis(phi, 12))
    assert torch.allclose(dbasis, cubic_basis_deriv(phi, 12))
    h = 1e-5
    fd = (cubic_basis(phi + h, 12) - cubic_basis(phi - h, 12)) / (2 * h)
    assert torch.allclose(dbasis, fd, atol=1e-4)

    endpoints = torch.tensor([0.0, 1.0, -0.1, 1.1], dtype=torch.float64)
    _, d_end = cubic_basis_and_deriv(endpoints, 12)
    h_end = 1e-7
    fd0 = (
        cubic_basis(torch.tensor([h_end], dtype=torch.float64), 12)
        - cubic_basis(torch.tensor([0.0], dtype=torch.float64), 12)
    ) / h_end
    fd1 = (
        cubic_basis(torch.tensor([1.0], dtype=torch.float64), 12)
        - cubic_basis(torch.tensor([1.0 - h_end], dtype=torch.float64), 12)
    ) / h_end
    assert torch.allclose(d_end[:1], fd0, atol=1e-3)
    assert torch.allclose(d_end[1:2], fd1, atol=1e-3)
    assert torch.allclose(d_end[2:], torch.zeros_like(d_end[2:]))

    _, jvp_b = torch.func.jvp(lambda p: cubic_basis(p, 12), (phi,), (torch.ones_like(phi),))
    assert torch.allclose(jvp_b, dbasis, atol=1e-6)
    _, jvp_db = torch.func.jvp(lambda p: cubic_basis_deriv(p, 12), (phi,), (torch.ones_like(phi),))
    assert torch.isfinite(jvp_db).all()


def test_linear_basis_identity_zero_overshoot_and_jvp():
    unif = torch.linspace(0.0, 1.0, 16)
    assert torch.allclose(linear_basis(unif, 16), torch.eye(16), atol=2e-6)
    phi = torch.linspace(-0.1, 1.1, 100)
    b = linear_basis(phi, 16)
    assert (b >= 0).all()
    assert torch.allclose(b.sum(dim=-1), torch.ones(100), atol=1e-6)

    # Zero overshoot on a binary step transition vs cubic spline ringing.
    knots = torch.where(torch.arange(16) >= 7, 1.0, -1.0)[None, :, None].float()
    decoded_lin = linear_basis(torch.linspace(0.0, 1.0, 100)[None, :], 16) @ knots
    assert decoded_lin.min().item() >= -1.0 - 1e-5 and decoded_lin.max().item() <= 1.0 + 1e-5
    cub, _ = decode(knots, torch.linspace(0.0, 1.0, 16)[None, :], fit_matrix(16, 12))
    decoded_cub = cubic_basis(torch.linspace(0.0, 1.0, 100)[None, :], 12) @ (fit_matrix(16, 12) @ knots)
    assert decoded_cub.max().item() > 1.05 or cub.max().item() > 1.01

    p = torch.tensor([0.12, 0.43, 0.77], dtype=torch.float64)
    _, jvp_lin = torch.func.jvp(lambda s: linear_basis(s, 8), (p,), (torch.ones_like(p),))
    h = 1e-6
    fd_lin = (linear_basis(p + h, 8) - linear_basis(p - h, 8)) / (2 * h)
    assert torch.allclose(jvp_lin, fd_lin, atol=1e-6)


def test_eval_curve_at_phase_and_project_to_curve_phase():
    torch.manual_seed(7)
    s_grid = torch.linspace(0.0, 1.0, 16)
    arm_samples = torch.stack(
        [
            torch.stack([torch.sin(2.5 * s_grid + 0.3 * j) for j in range(7)], dim=-1),
            torch.stack([torch.cos(2.0 * s_grid - 0.2 * j) for j in range(7)], dim=-1),
        ],
        dim=0,
    )
    fit = fit_matrix(16, 12)
    ctrl = fit @ arm_samples
    direct_knots = torch.where(torch.arange(16) >= 8, 1.0, -1.0)[None, :, None].repeat(2, 1, 1)
    alpha = torch.tensor([0.70, 0.92])
    s_true = torch.tensor([0.38, 0.74])

    act, deriv = eval_curve_at_phase(
        ctrl,
        direct_knots,
        s_true,
        curve_dims=list(range(7)),
        exclude_dims=[7],
        inv_perm=list(range(8)),
        phase_direct=True,
    )
    assert act.shape == (2, 8) and deriv.shape == (2, 7)
    h = 1e-4
    act_p, _ = eval_curve_at_phase(ctrl, direct_knots, s_true + h, list(range(7)), [7], list(range(8)))
    act_m, _ = eval_curve_at_phase(ctrl, direct_knots, s_true - h, list(range(7)), [7], list(range(8)))
    assert torch.allclose(deriv, (act_p[:, :7] - act_m[:, :7]) / (2 * h), atol=1e-3)

    s_rec, dist = project_to_curve_phase(
        ctrl, act[:, :7], alpha=alpha, tie_phase=s_true + 0.04, tie_weight=0.05
    )
    assert (s_rec - s_true).abs().max().item() < 1e-3
    assert dist.max().item() < 1e-3

    # Off-curve displacement produces a matching Euclidean residual.
    perturbed = act[:, :7].clone()
    perturbed[:, 0] += 0.6
    _, off_dist = project_to_curve_phase(ctrl, perturbed, alpha=alpha, tie_phase=None, tie_weight=0.0)
    assert off_dist.min().item() > 0.25
