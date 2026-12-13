"""Curve + monotone clock decoding of an action chunk (research option `action_param="curve"`).

A chunk of `H` actions is decoded from a progress-indexed curve and a clock (SECD, arXiv 2609.23305):

    x_hat[h] = Q(phi[h]),   Q(s) = B(s) C,   0 = phi[0] < phi[1] < ... < phi[H - 1] = 1

- `C` holds the `L` control points of a clamped (open-uniform) cubic B-spline on progress `s` in [0, 1],
  so endpoints interpolate `C[0]` and `C[L - 1]` and `fit_matrix` stays well conditioned. The head does
  not output `C` directly: it outputs the curve sampled at `H` uniform progress points, and the fixed
  least-squares matrix of `fit_matrix` maps those samples to `C`. The head keeps its `H` action tokens.
- `phi` is built from `K` logits: interpolated to `H - 1` logits, a softmax with a floor `eps` gives
  positive increments, and their cumulative sum is the clock (SECD Eq. 3-4 when `K = H - 1`). Fewer knots
  give a smoother clock: SECD's free 15-step clock made decoded chunks jerkier than the demonstrations.
- The demonstration clock of SECD Eq. 7-8 (normalized arc length with optional diagonal weight `W`) and
  the demonstration curve resampled at uniform progress are the targets of the optional alignment losses.

Every operation is written with pure elementwise ops so the MeanFlow Jacobian-vector product passes through.
"""

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

DEGREE = 3


def cubic_basis_and_deriv(phi: Tensor, n_ctrl: int) -> tuple[Tensor, Tensor]:
    """Clamped cubic B-spline basis and derivative `[..., H, n_ctrl]` wrt `phi` on `[0, 1]`."""
    m = n_ctrl - DEGREE
    interior = torch.linspace(0.0, 1.0, m + 1, device=phi.device, dtype=phi.dtype)
    zeros = torch.zeros(DEGREE, device=phi.device, dtype=phi.dtype)
    ones = torch.ones(DEGREE, device=phi.device, dtype=phi.dtype)
    knots = torch.cat([zeros, interior, ones])
    u = phi.clamp(0.0, 1.0)[..., None]
    t0, t1 = knots[:-1], knots[1:]
    basis = ((u >= t0) & (u < t1)).to(phi.dtype)
    last_span = torch.arange(t0.shape[0], device=phi.device) == (n_ctrl - 1)
    basis = torch.where((u >= 1.0) & last_span, torch.ones_like(basis), basis)
    dbasis = torch.zeros(*phi.shape, n_ctrl, device=phi.device, dtype=phi.dtype)
    for d in range(1, DEGREE + 1):
        denom1 = knots[d:-1] - knots[: -d - 1]
        denom2 = knots[d + 1 :] - knots[1:-d]
        if d == DEGREE:
            dw1 = torch.where(denom1 > 0, DEGREE / denom1.clamp_min(1e-12), torch.zeros_like(denom1))
            dw2 = torch.where(denom2 > 0, DEGREE / denom2.clamp_min(1e-12), torch.zeros_like(denom2))
            dbasis = dw1 * basis[..., :-1] - dw2 * basis[..., 1:]
        w1 = torch.where(denom1 > 0, (u - knots[: -d - 1]) / denom1.clamp_min(1e-12), torch.zeros_like(u))
        w2 = torch.where(denom2 > 0, (knots[d + 1 :] - u) / denom2.clamp_min(1e-12), torch.zeros_like(u))
        basis = w1 * basis[..., :-1] + w2 * basis[..., 1:]
    in_bounds = ((phi >= 0.0) & (phi <= 1.0))[..., None]
    dbasis = torch.where(in_bounds, dbasis, torch.zeros_like(dbasis))
    return basis, dbasis


def cubic_basis(phi: Tensor, n_ctrl: int) -> Tensor:
    """Clamped cubic B-spline weights `[..., H, n_ctrl]` at progress `phi` `[..., H]` (clamped to [0, 1])."""
    return cubic_basis_and_deriv(phi, n_ctrl)[0]


def cubic_basis_deriv(phi: Tensor, n_ctrl: int) -> Tensor:
    """Analytical derivative `dB/dphi` `[..., H, n_ctrl]` of the clamped cubic B-spline basis."""
    return cubic_basis_and_deriv(phi, n_ctrl)[1]


def linear_basis(phi: Tensor, n_knots: int) -> Tensor:
    """Piecewise-linear hat basis `[..., H, n_knots]` on `[0, 1]` (zero overshoot on binary steps)."""
    if n_knots < 2:
        raise ValueError(f"Need n_knots >= 2 for linear_basis, got {n_knots}.")
    knots = torch.linspace(0.0, 1.0, n_knots, device=phi.device, dtype=phi.dtype)
    spacing = 1.0 / (n_knots - 1)
    u = phi.clamp(0.0, 1.0)[..., None]
    return (1.0 - (u - knots).abs() / spacing).clamp_min(0.0)


def fit_matrix(chunk: int, n_ctrl: int) -> Tensor:
    """`[n_ctrl, chunk]` least-squares map from curve samples at uniform progress to control points.

    Needs `4 <= n_ctrl <= chunk`, where the sampled basis has full column rank.
    """
    if not DEGREE + 1 <= n_ctrl <= chunk:
        raise ValueError(f"Need {DEGREE + 1} <= n_ctrl <= chunk={chunk}. Got {n_ctrl}.")
    basis = cubic_basis(torch.linspace(0.0, 1.0, chunk, dtype=torch.float64), n_ctrl)
    return torch.linalg.pinv(basis).float()


def clock_from_logits(
    logits: Tensor,
    chunk: int,
    eps: float = 1e-4,
    horizon_logit: Tensor | None = None,
    horizon_min: float = 1.0,
    horizon_init_bias: float = 1.5,
) -> Tensor:
    """Clock `[B, chunk]` from `[B, K]` logits: 0 at the first step, strictly increasing.

    When `horizon_min < 1.0` and `horizon_logit` (`[B]`) is given, the endpoint progress is unclamped in
    `(horizon_min, 1.0)`: `alpha = horizon_min + (1 - horizon_min) * sigmoid(horizon_logit + bias)`.
    Otherwise the endpoint is fixed at 1.0 (SECD Eq. 3-4 when `K = chunk - 1`).
    """
    if logits.shape[-1] != chunk - 1:
        logits = F.interpolate(logits[:, None], size=chunk - 1, mode="linear", align_corners=True)[:, 0]
    increments = eps + (1 - (chunk - 1) * eps) * torch.softmax(logits, dim=-1)
    phi = torch.cat([torch.zeros_like(increments[:, :1]), torch.cumsum(increments, dim=-1)], dim=-1)
    if horizon_logit is not None and horizon_min < 1.0:
        alpha = horizon_min + (1.0 - horizon_min) * torch.sigmoid(horizon_logit + horizon_init_bias)
        phi = phi * alpha[:, None]
    return phi


def uniform_clock(batch_size: int, chunk: int, device: torch.device | str = "cpu") -> Tensor:
    """The uniform clock `[B, chunk]`."""
    return torch.linspace(0.0, 1.0, chunk, device=device).expand(batch_size, -1)


def demo_clock(
    actions: Tensor,
    eps: float = 1e-4,
    eta: float = 1e-4,
    dim_weights: Tensor | None = None,
) -> Tensor:
    """SECD's demonstration clock (Eq. 7-8) of normalized chunks `[B, H, A]`, as `[B, H]`.

    Optional `dim_weights` `[A]` applies diagonal scaling `W = diag(dim_weights)` to per-step action
    increments (e.g. downweighting or zeroing a binary gripper channel).
    """
    chunk = actions.shape[1]
    diff = actions[:, 1:] - actions[:, :-1]
    if dim_weights is not None:
        diff = diff * dim_weights.to(diff)
    steps = diff.norm(dim=-1) + eta
    increments = eps + (1 - (chunk - 1) * eps) * steps / steps.sum(dim=-1, keepdim=True)
    return torch.cat([torch.zeros_like(increments[:, :1]), torch.cumsum(increments, dim=-1)], dim=-1)


def demo_curve(actions: Tensor, clock: Tensor) -> Tensor:
    """Chunks `[B, H, A]` interpolated over `clock` `[B, H]` and resampled at `H` uniform progress points."""
    batch, chunk, dim = actions.shape
    s = torch.linspace(0.0, 1.0, chunk, device=actions.device).expand(batch, -1).contiguous()
    idx = (torch.searchsorted(clock.contiguous(), s, right=True) - 1).clamp(0, chunk - 2)
    p0, p1 = torch.gather(clock, 1, idx), torch.gather(clock, 1, idx + 1)
    u = ((s - p0) / (p1 - p0)).clamp(0.0, 1.0)[..., None]
    g = idx[..., None].expand(-1, -1, dim)
    return (1 - u) * torch.gather(actions, 1, g) + u * torch.gather(actions, 1, g + 1)


def decode(samples: Tensor, clock: Tensor, fit: Tensor) -> tuple[Tensor, Tensor]:
    """Chunk `[B, H, A]` and control points `[B, L, A]` from curve samples `[B, H, A]` and a clock `[B, H]`."""
    ctrl = fit.to(samples) @ samples
    return cubic_basis(clock, fit.shape[0]).to(samples) @ ctrl, ctrl


def eval_curve_at_phase(
    ctrl: Tensor,
    direct_knots: Tensor | None,
    phase: Tensor,
    curve_dims: list[int],
    exclude_dims: list[int],
    inv_perm: list[int],
    phase_direct: bool = True,
    direct_phase: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Evaluate continuous curve and analytical arm tangent at execution `phase` (`[B]` or `[B, M]`).

    Returns `(action, arm_deriv)` where `action` has shape `[B, A]` (or `[B, M, A]`) and `arm_deriv`
    is `dQ_arm/ds` of shape `[B, A_arm]` (or `[B, M, A_arm]`).
    """
    del curve_dims, exclude_dims
    squeeze_out = phase.ndim == 1
    phase_seq = phase[:, None] if squeeze_out else phase
    basis, dbasis = cubic_basis_and_deriv(phase_seq, ctrl.shape[1])
    arm = basis.to(ctrl) @ ctrl
    arm_deriv = dbasis.to(ctrl) @ ctrl
    if direct_knots is not None:
        dir_phase = (
            phase_seq
            if phase_direct or direct_phase is None
            else (direct_phase[:, None] if direct_phase.ndim == 1 else direct_phase)
        )
        direct = linear_basis(dir_phase, direct_knots.shape[1]).to(direct_knots) @ direct_knots
        action = torch.cat([arm, direct], dim=-1)[..., inv_perm]
    else:
        action = arm
    if squeeze_out:
        return action[:, 0], arm_deriv[:, 0]
    return action, arm_deriv


def project_to_curve_phase(
    ctrl: Tensor,
    target_arm: Tensor,
    alpha: Tensor | None = None,
    tie_phase: Tensor | None = None,
    tie_weight: float = 0.05,
    n_grid: int = 65,
) -> tuple[Tensor, Tensor]:
    """Project `target_arm` `[B, A_arm]` onto continuous spline `ctrl` `[B, L, A_arm]` over `[0, alpha]`.

    Uses a coarse uniform grid over `[0, alpha]` (with optional quadratic tie-breaker around `tie_phase`
    to disambiguate self-intersecting or stationary segments) followed by 1 damped Gauss-Newton step.
    Returns `(s_star [B], min_dist [B])` where `min_dist` is the unweighted Euclidean distance.
    """
    batch = ctrl.shape[0]
    alpha_hi = (
        torch.ones(batch, device=ctrl.device, dtype=ctrl.dtype)
        if alpha is None
        else alpha.to(device=ctrl.device, dtype=ctrl.dtype).clamp(1e-4, 1.0)
    )
    u = torch.linspace(0.0, 1.0, n_grid, device=ctrl.device, dtype=ctrl.dtype)[None, :]
    s_grid = u * alpha_hi[:, None]
    q_grid = cubic_basis(s_grid, ctrl.shape[1]).to(ctrl) @ ctrl
    dist_sq = (q_grid - target_arm[:, None, :]).pow(2).sum(dim=-1)
    tie: Tensor | None = None
    if tie_phase is not None and tie_weight > 0.0:
        tie = tie_phase.to(device=ctrl.device, dtype=ctrl.dtype)[:, None]
        obj = dist_sq + tie_weight * (s_grid - tie).pow(2)
    else:
        obj = dist_sq
    s0 = torch.gather(s_grid, 1, obj.argmin(dim=-1, keepdim=True)).squeeze(-1)

    b0, db0 = cubic_basis_and_deriv(s0[:, None], ctrl.shape[1])
    q0 = (b0.to(ctrl) @ ctrl)[:, 0]
    qdot0 = (db0.to(ctrl) @ ctrl)[:, 0]
    grad = ((q0 - target_arm) * qdot0).sum(dim=-1)
    if tie is not None:
        grad = grad + tie_weight * (s0 - tie[:, 0])
    hess = qdot0.pow(2).sum(dim=-1) + (tie_weight if tie is not None else 0.0) + 1e-3
    s_star = torch.minimum((s0 - grad / hess).clamp_min(0.0), alpha_hi)

    q_star = (cubic_basis(s_star[:, None], ctrl.shape[1]).to(ctrl) @ ctrl)[:, 0]
    min_dist = (q_star - target_arm).norm(dim=-1)
    return s_star, min_dist
