"""Curve + monotone clock decoding of an action chunk (research option `action_param="curve"`).

A chunk of `H` actions is decoded from a progress-indexed curve and a clock (SECD, arXiv 2609.23305):

    x_hat[h] = Q(phi[h]),   Q(s) = B(s) C,   0 = phi[0] < phi[1] < ... < phi[H - 1] = 1

- `C` holds the `L` control points of a uniform cubic B-spline on progress `s` in [0, 1]. The head does not
  output `C` directly: it outputs the curve sampled at `H` uniform progress points, and the fixed
  least-squares matrix of `fit_matrix` maps those samples to `C`. The head keeps its `H` action tokens.
- `phi` is built from `K` logits: interpolated to `H - 1` logits, a softmax with a floor `eps` gives
  positive increments, and their cumulative sum is the clock (SECD Eq. 3-4 when `K = H - 1`). Fewer knots
  give a smoother clock: SECD's free 15-step clock made decoded chunks jerkier than the demonstrations.
- The demonstration clock of SECD Eq. 7-8 (normalized arc length with weight `I`, gripper included) and
  the demonstration curve resampled at uniform progress are the targets of the optional alignment losses.

Every operation is written with elementwise ops so the MeanFlow Jacobian-vector product passes through it.
"""

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

DEGREE = 3


def cubic_basis(phi: Tensor, n_ctrl: int) -> Tensor:
    """Uniform cubic B-spline weights `[..., H, n_ctrl]` at progress `phi` `[..., H]` (clamped to [0, 1])."""
    x = phi.clamp(0.0, 1.0) * (n_ctrl - DEGREE)
    knots = torch.arange(n_ctrl, device=phi.device, dtype=phi.dtype) - 1.0
    d = (x[..., None] - knots).abs()
    return torch.where(d < 1, (4 - 6 * d**2 + 3 * d**3) / 6, torch.relu(2 - d) ** 3 / 6)


def fit_matrix(chunk: int, n_ctrl: int) -> Tensor:
    """`[n_ctrl, chunk]` least-squares map from curve samples at uniform progress to control points.

    Needs `4 <= n_ctrl <= chunk`, where the sampled basis has full column rank.
    """
    if not DEGREE + 1 <= n_ctrl <= chunk:
        raise ValueError(f"Need {DEGREE + 1} <= n_ctrl <= chunk={chunk}. Got {n_ctrl}.")
    basis = cubic_basis(torch.linspace(0.0, 1.0, chunk, dtype=torch.float64), n_ctrl)
    return torch.linalg.pinv(basis).float()


def clock_from_logits(logits: Tensor, chunk: int, eps: float = 1e-4) -> Tensor:
    """Clock `[B, chunk]` from `[B, K]` logits: 0 at the first step, 1 at the last, strictly increasing."""
    if logits.shape[-1] != chunk - 1:
        logits = F.interpolate(logits[:, None], size=chunk - 1, mode="linear", align_corners=True)[:, 0]
    increments = eps + (1 - (chunk - 1) * eps) * torch.softmax(logits, dim=-1)
    return torch.cat([torch.zeros_like(increments[:, :1]), torch.cumsum(increments, dim=-1)], dim=-1)


def uniform_clock(batch_size: int, chunk: int, device: torch.device | str = "cpu") -> Tensor:
    """The uniform clock `[B, chunk]`."""
    return torch.linspace(0.0, 1.0, chunk, device=device).expand(batch_size, -1)


def demo_clock(actions: Tensor, eps: float = 1e-4, eta: float = 1e-4) -> Tensor:
    """SECD's demonstration clock (Eq. 7-8, `W = I`) of normalized chunks `[B, H, A]`, as `[B, H]`."""
    chunk = actions.shape[1]
    steps = (actions[:, 1:] - actions[:, :-1]).norm(dim=-1) + eta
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
