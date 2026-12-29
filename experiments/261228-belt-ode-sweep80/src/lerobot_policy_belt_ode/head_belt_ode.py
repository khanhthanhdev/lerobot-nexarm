"""Speed-blind two-variable Belt-ODE head and parameter-free 20 Hz Jacobian-coupled executor."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from dem.head.layers import ManualCrossAttention
from lerobot_policy_dem.curve_clock import cubic_basis, fit_matrix, linear_basis
from lerobot_policy_dem.head_dem import GlobalCondMeanFlowHead
from torch import Tensor, nn

from .panda_kinematics import panda_belt_pinv_column


def _inv_softplus(y: float) -> float:
    """Inverse of `softplus(x) = log(1 + exp(x))` for positive `y`."""
    y = max(float(y), 1e-4)
    return math.log(math.expm1(y)) if y < 20.0 else y


@dataclass
class BeltODEPlan:
    """Speed-blind trajectory plan predicted by the network from a single observation.

    Every tensor is completely independent of belt speed `v`.
    """

    ctrl_arm: Tensor  # [B, L, A_arm] normalized arm B-spline control points
    direct_knots: Tensor | None  # [B, H, A_direct] normalized direct-channel knots (e.g. gripper)
    rho_r_knots: Tensor  # [B, K_rate] non-negative time phase rate (1/s)
    rho_b_knots: Tensor  # [B, K_rate] non-negative belt-displacement phase rate (1/m)
    sigma_knots: Tensor  # [B, K_rate] signed scalar Jacobian belt coupling (unitless)


class BeltODEHead(GlobalCondMeanFlowHead):
    """Deterministic speed-blind head predicting `(C_arm, C_grip, rho_r, rho_b, sigma)` on `phi in [0, 1]`.

    Reuses the exact `GlobalCondMeanFlowHead` transformer backbone (`new100m` / `small` / `large`,
    `cross_attention` or `mot`), evaluated deterministically on learned chunk queries with no MeanFlow noise
    or JVP.
    """

    def __init__(
        self,
        *args: Any,
        arm_dims: list[int] | tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6),
        direct_dims: list[int] | tuple[int, ...] = (7,),
        curve_ctrl_points: int = 12,
        rate_knots: int = 8,
        init_rho_r: float = 0.45,
        init_rho_b: float = 1.0,
        sigma_max: float = 2.5,
        **kwargs: Any,
    ) -> None:
        """Initialize the deterministic speed-blind curve, rate, and coupling head."""
        super().__init__(*args, **kwargs)
        self.arm_dims = list(arm_dims)
        self.direct_dims = list(direct_dims)
        order = self.arm_dims + self.direct_dims
        inv_perm = [0] * self.action_dim
        for pos, dim_idx in enumerate(order):
            inv_perm[dim_idx] = pos
        self._inv_perm = inv_perm

        self.curve_ctrl_points = curve_ctrl_points
        self.rate_knots = rate_knots
        self.sigma_max = float(sigma_max)

        self.register_buffer("fit", fit_matrix(self.chunk, curve_ctrl_points), persistent=False)

        # Learned deterministic input tokens replacing noisy z (so a_in receives clean gradients too).
        self.chunk_queries = nn.Parameter(torch.randn(1, self.chunk, self.action_dim) * 0.02)

        # Dedicated observation-only rate & coupling branch reading visual+lang+state context and global cond.
        self.rate_queries = nn.Parameter(torch.randn(1, rate_knots, self.dim) * 0.02)
        self.rate_q_norm = nn.LayerNorm(self.dim)
        self.rate_attn = ManualCrossAttention(self.dim, self.heads)
        self.rate_mlp = nn.Sequential(
            nn.LayerNorm((rate_knots + 1) * self.dim),
            nn.Linear((rate_knots + 1) * self.dim, self.dim),
            nn.SiLU(),
        )
        # Predict [rho_r, rho_b, sigma] per knot.
        self.rate_out = nn.Linear(self.dim, rate_knots * 3)
        nn.init.zeros_(self.rate_out.weight)
        with torch.no_grad():
            bias = torch.zeros(rate_knots, 3)
            bias[:, 0] = _inv_softplus(init_rho_r)
            bias[:, 1] = _inv_softplus(init_rho_b)
            bias[:, 2] = 0.0  # start with zero Jacobian coupling and learn smoothly from data
            self.rate_out.bias.copy_(bias.reshape(-1))

    def predict_plan(self, cond: dict[str, Any]) -> BeltODEPlan:
        """Predict the speed-blind `(C_arm, C_grip, rho_r, rho_b, sigma)` plan in one forward pass."""
        ctx, mask = cond["_ctx"] if "_ctx" in cond else self.build_ctx(cond)
        g = cond["_g"] if "_g" in cond else self.global_cond(cond)
        batch = g.shape[0]
        device, dtype = g.device, g.dtype

        queries = self.chunk_queries.expand(batch, -1, -1).to(dtype=dtype)
        zero = torch.zeros(batch, device=device, dtype=dtype)
        one = torch.ones(batch, device=device, dtype=dtype)
        h, _ = self.hidden(queries, zero, one, cond)
        samples = self.out(h)  # [B, H, A]

        samples_arm = samples[..., self.arm_dims]
        ctrl_arm = self.fit.to(samples_arm) @ samples_arm  # [B, L, A_arm]
        direct_knots = samples[..., self.direct_dims] if self.direct_dims else None

        # Cross-attend into the context to read spatial layout (wait vs intercept vs grasp vs place).
        ctx_for_rate = ctx[:, -1] if self.context_fusion == "mot" else ctx
        if self.context_fusion == "mot":
            # In MoT mode, `ctx` stores stacked [K, V] per layer; pool via `g` + final action hidden `h`.
            pooled = F.adaptive_avg_pool1d(h.transpose(1, 2), self.rate_knots).transpose(1, 2)
            rate_hidden = self.rate_mlp(torch.cat([pooled.flatten(1), g], dim=-1))
        else:
            rq = self.rate_q_norm(self.rate_queries.expand(batch, -1, -1).to(dtype=dtype) + g[:, None, :])
            feat = rq + self.rate_attn(rq, ctx_for_rate, mask)
            rate_hidden = self.rate_mlp(torch.cat([feat.flatten(1), g], dim=-1))

        raw = self.rate_out(rate_hidden).view(batch, self.rate_knots, 3)
        rho_r_knots = F.softplus(raw[:, :, 0]) + 1e-4
        rho_b_knots = F.softplus(raw[:, :, 1])
        sigma_knots = self.sigma_max * torch.tanh(raw[:, :, 2])
        return BeltODEPlan(
            ctrl_arm=ctrl_arm,
            direct_knots=direct_knots,
            rho_r_knots=rho_r_knots,
            rho_b_knots=rho_b_knots,
            sigma_knots=sigma_knots,
        )

    def eval_at_phase(self, plan: BeltODEPlan, phi: Tensor, offset_norm: Tensor) -> Tensor:
        """Evaluate full normalized action `[B, A]` at scalar phase `phi` `[B]` and arm offset `[B, A_arm]`."""
        phi_seq = phi[:, None]  # [B, 1]
        arm_basis = cubic_basis(phi_seq, plan.ctrl_arm.shape[1]).to(plan.ctrl_arm)  # [B, 1, L]
        arm = (arm_basis @ plan.ctrl_arm)[:, 0] + offset_norm  # [B, A_arm]
        if plan.direct_knots is not None:
            dir_basis = linear_basis(phi_seq, plan.direct_knots.shape[1]).to(plan.direct_knots)
            direct = (dir_basis @ plan.direct_knots)[:, 0]
            return torch.cat([arm, direct], dim=-1)[..., self._inv_perm]
        return arm

    def eval_rates(self, plan: BeltODEPlan, phi: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Evaluate `(rho_r, rho_b, sigma)` each `[B]` at phase `phi` `[B]`."""
        w = linear_basis(phi[:, None], plan.rho_r_knots.shape[1]).to(plan.rho_r_knots)[:, 0]  # [B, K]
        rho_r = (w * plan.rho_r_knots).sum(dim=-1)
        rho_b = (w * plan.rho_b_knots).sum(dim=-1)
        sigma = (w * plan.sigma_knots).sum(dim=-1)
        return rho_r, rho_b, sigma

    def rollout_plan(
        self,
        plan: BeltODEPlan,
        belt_speed_mps: Tensor,
        *,
        action_mean_arm: Tensor,
        action_std_arm: Tensor,
        dt: float = 0.05,
        use_jacobian: bool = True,
        belt_axis: int = 1,
        jacobian_damping: float = 0.05,
        jacobian_max_norm: float = 15.0,
        jacobian_update_stride: int = 1,
        signed_belt_speed: bool = False,
        horizon: int | None = None,
    ) -> dict[str, Tensor]:
        """Parameter-free 20 Hz ODE rollout of `plan` under belt speed `belt_speed_mps`.

        Args:
            plan: Speed-blind trajectory plan from `predict_plan`.
            belt_speed_mps: Belt speed in m/s, shape `[B]`, `[B, 1]`, or `[B, H]` (supports `--accel`).
            action_mean_arm: `[A_arm]` raw action mean in radians.
            action_std_arm: `[A_arm]` raw action std in radians.
            dt: Control period in seconds (0.05 s = 20 Hz).
            use_jacobian: Multiply `sigma(phi)` by analytical Panda Jacobian `J_y^#(q_k)`.
            belt_axis: World axis of belt motion (`1` = Y in SWEEP-Bench).
            jacobian_damping: Damped least-squares damping `lambda`.
            jacobian_max_norm: Clamp on `||J_y^#(q)||_2` for numerical safety.
            jacobian_update_stride: Recompute `J_y^#(q_k)` every `stride` steps (1 = every step).
            signed_belt_speed: If True, use signed `belt_speed_mps` for tracking; otherwise use `|v|`.
            horizon: Number of steps to roll out (defaults to `self.chunk`).

        Returns:
            Dict containing:
            - `actions`: `[B, H, A]` normalized actions
            - `phi`: `[B, H]` phase trajectory (unclamped, so overflow can be penalized cleanly)
            - `offset_raw`: `[B, H, A_arm]` accumulated Jacobian joint offset in radians
            - `rho_r`, `rho_b`, `sigma`: `[B, H - 1]` evaluated step rates
        """
        h_steps = self.chunk if horizon is None else horizon
        batch = plan.ctrl_arm.shape[0]
        device, dtype = plan.ctrl_arm.device, plan.ctrl_arm.dtype

        v = belt_speed_mps.to(device=device, dtype=dtype)
        if v.ndim == 0:
            v = v.view(1, 1).expand(batch, h_steps)
        elif v.ndim == 1:
            v = v[:, None].expand(batch, h_steps)
        elif v.ndim == 2 and v.shape[1] == 1:
            v = v.expand(batch, h_steps)
        elif v.ndim != 2 or v.shape[1] < h_steps:
            raise ValueError(
                f"Expected `belt_speed_mps` broadcastable to [{batch}, {h_steps}], got {tuple(v.shape)}."
            )

        v_abs = v.abs()
        v_track = v if signed_belt_speed else v_abs

        mean_arm = action_mean_arm.to(device=device, dtype=dtype)
        std_arm = action_std_arm.to(device=device, dtype=dtype).clamp_min(1e-6)
        inv_std_arm = 1.0 / std_arm

        phi = torch.zeros(batch, device=device, dtype=dtype)
        offset_raw = torch.zeros(batch, len(self.arm_dims), device=device, dtype=dtype)

        actions_list: list[Tensor] = []
        phi_list: list[Tensor] = [phi]
        offset_list: list[Tensor] = [offset_raw]
        rho_r_list: list[Tensor] = []
        rho_b_list: list[Tensor] = []
        sigma_list: list[Tensor] = []

        a0 = self.eval_at_phase(plan, phi, offset_raw * inv_std_arm)
        actions_list.append(a0)

        dq_ds: Tensor | None = None
        for k in range(h_steps - 1):
            rho_r_k, rho_b_k, sigma_k = self.eval_rates(plan, phi)
            rho_r_list.append(rho_r_k)
            rho_b_list.append(rho_b_k)
            sigma_list.append(sigma_k)

            dphi = (rho_r_k + rho_b_k * v_abs[:, k]) * dt
            phi = phi + dphi

            if use_jacobian:
                ds_k = (sigma_k * v_track[:, k] * dt)[:, None]
                if dq_ds is None or (k % jacobian_update_stride == 0):
                    a_arm_norm_k = actions_list[-1][..., self.arm_dims]
                    q_raw_k = (a_arm_norm_k * std_arm + mean_arm).detach()
                    j1 = panda_belt_pinv_column(
                        q_raw_k,
                        axis=belt_axis,
                        damping=jacobian_damping,
                        max_norm=jacobian_max_norm,
                    ).to(dtype=dtype)
                    q_mid = (q_raw_k + 0.5 * ds_k.detach() * j1).detach()
                    dq_ds = panda_belt_pinv_column(
                        q_mid,
                        axis=belt_axis,
                        damping=jacobian_damping,
                        max_norm=jacobian_max_norm,
                    ).to(dtype=dtype)
                offset_raw = offset_raw + ds_k * dq_ds

            a_next = self.eval_at_phase(plan, phi, offset_raw * inv_std_arm)
            actions_list.append(a_next)
            phi_list.append(phi)
            offset_list.append(offset_raw)

        return {
            "actions": torch.stack(actions_list, dim=1),
            "phi": torch.stack(phi_list, dim=1),
            "offset_raw": torch.stack(offset_list, dim=1),
            "rho_r": torch.stack(rho_r_list, dim=1),
            "rho_b": torch.stack(rho_b_list, dim=1),
            "sigma": torch.stack(sigma_list, dim=1),
        }


class BeltODERuntime:
    """Stateful 20 Hz parameter-free executor for live closed-loop stepping (supports `--accel` & phase replan).

    Calls the slow speed-blind network only when starting a new chunk or when either:
    - `step >= n_action_steps`, or
    - `phi >= replan_phase` (automatic phase-triggered replanning before `phi = 1.0` saturation).

    Between replans, each 20 Hz step advances `phi` and `offset` using the live belt speed `v_k` and
    analytical Panda Jacobian `J_y^#(q_k)` with zero neural network evaluations.
    """

    def __init__(
        self,
        head: BeltODEHead,
        *,
        action_mean_arm: Tensor,
        action_std_arm: Tensor,
        n_action_steps: int = 8,
        replan_phase: float = 0.85,
        dt: float = 0.05,
        use_jacobian: bool = True,
        belt_axis: int = 1,
        jacobian_damping: float = 0.05,
        jacobian_max_norm: float = 15.0,
        jacobian_update_stride: int = 1,
        signed_belt_speed: bool = False,
    ) -> None:
        """Initialize the stateful 20 Hz parameter-free ODE runtime."""
        self.head = head
        self.action_mean_arm = action_mean_arm
        self.action_std_arm = action_std_arm
        self.n_action_steps = n_action_steps
        self.replan_phase = replan_phase
        self.dt = dt
        self.use_jacobian = use_jacobian
        self.belt_axis = belt_axis
        self.jacobian_damping = jacobian_damping
        self.jacobian_max_norm = jacobian_max_norm
        self.jacobian_update_stride = jacobian_update_stride
        self.signed_belt_speed = signed_belt_speed
        self.reset()

    def reset(self) -> None:
        """Clear cached plan, phase, Jacobian offset, and episode telemetry."""
        self.plan: BeltODEPlan | None = None
        self.phi: Tensor | None = None
        self.offset_raw: Tensor | None = None
        self.last_action_norm: Tensor | None = None
        self.dq_ds: Tensor | None = None
        self.step_in_chunk: int = 0
        self.stats: dict[str, int] = {
            "fast_steps": 0,
            "slow_replans": 0,
            "phase_replans": 0,
            "cap_replans": 0,
        }

    def needs_replan(self) -> bool:
        """Return whether step cap or phase threshold requires a fresh network plan."""
        if self.plan is None or self.phi is None:
            return True
        if self.step_in_chunk >= self.n_action_steps:
            return True
        return bool((self.phi >= self.replan_phase).any().item())

    @torch.no_grad()
    def step(
        self,
        belt_speed_mps: Tensor,
        plan_fn: Any,
    ) -> Tensor:
        """Advance one 20 Hz control step, replanning via `plan_fn()` only when needed."""
        self.stats["fast_steps"] += 1
        need = self.needs_replan()
        if need:
            if self.plan is not None:
                if self.phi is not None and bool((self.phi >= self.replan_phase).any().item()):
                    self.stats["phase_replans"] += 1
                else:
                    self.stats["cap_replans"] += 1
            self.plan = plan_fn()
            self.stats["slow_replans"] += 1
            batch = self.plan.ctrl_arm.shape[0]
            device, dtype = self.plan.ctrl_arm.device, self.plan.ctrl_arm.dtype
            self.phi = torch.zeros(batch, device=device, dtype=dtype)
            self.offset_raw = torch.zeros(batch, len(self.head.arm_dims), device=device, dtype=dtype)
            self.dq_ds = None
            self.step_in_chunk = 1
            inv_std = 1.0 / self.action_std_arm.to(device=device, dtype=dtype).clamp_min(1e-6)
            action = self.head.eval_at_phase(self.plan, self.phi, self.offset_raw * inv_std)
            self.last_action_norm = action
            return action

        assert self.plan is not None and self.phi is not None and self.offset_raw is not None
        assert self.last_action_norm is not None
        device, dtype = self.plan.ctrl_arm.device, self.plan.ctrl_arm.dtype
        batch = self.plan.ctrl_arm.shape[0]
        v = belt_speed_mps.to(device=device, dtype=dtype).reshape(-1)
        if v.shape[0] == 1 and batch > 1:
            v = v.expand(batch)
        v_abs = v.abs()
        v_track = v if self.signed_belt_speed else v_abs

        rho_r, rho_b, sigma = self.head.eval_rates(self.plan, self.phi)
        self.phi = self.phi + (rho_r + rho_b * v_abs) * self.dt

        std_arm = self.action_std_arm.to(device=device, dtype=dtype).clamp_min(1e-6)
        mean_arm = self.action_mean_arm.to(device=device, dtype=dtype)
        if self.use_jacobian:
            k = self.step_in_chunk - 1
            ds_k = (sigma * v_track * self.dt)[:, None]
            if self.dq_ds is None or (k % self.jacobian_update_stride == 0):
                q_raw = self.last_action_norm[..., self.head.arm_dims] * std_arm + mean_arm
                j1 = panda_belt_pinv_column(
                    q_raw,
                    axis=self.belt_axis,
                    damping=self.jacobian_damping,
                    max_norm=self.jacobian_max_norm,
                ).to(dtype=dtype)
                q_mid = q_raw + 0.5 * ds_k * j1
                self.dq_ds = panda_belt_pinv_column(
                    q_mid,
                    axis=self.belt_axis,
                    damping=self.jacobian_damping,
                    max_norm=self.jacobian_max_norm,
                ).to(dtype=dtype)
            self.offset_raw = self.offset_raw + ds_k * self.dq_ds

        action = self.head.eval_at_phase(self.plan, self.phi, self.offset_raw / std_arm)
        self.last_action_norm = action
        self.step_in_chunk += 1
        return action
