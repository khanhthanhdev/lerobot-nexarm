"""MeanFlow head whose AdaLN conditioning also carries the instruction and the state.

In the paper's head the observation reaches the action tokens only through gated cross-attention into
the context, where the instruction is 32 of several hundred tokens and the state is one. On NexArm
stack-bowls (three cameras, 801 context tokens) a head trained that way ignored both: the six stacking
orders, which only the prompt tells apart, gave the same chunk. This head adds a global vector to the
interval embedding `c` that modulates every block:

    g = MLP(LayerNorm([attention-pool_k(L W) for k in 1..K] || q W_q))
    c = r_emb(r) + t_emb(t) + g

Learned queries pool the language tokens (a plain mean is dominated by the words the prompts share),
and the z-scored state enters directly. The last layer of the MLP is zero-initialised, so at step 0 the
head computes exactly what `MeanFlowTokenHead` computes. The attention is `dem`'s explicit-matmul
implementation, which the MeanFlow Jacobian-vector product requires.

Two optional inputs, read from `cond`:

- **Action history** (TEMPO-ACT, `num_history_buckets > 0`): `history` `[B, K, A]` bucket means of past
  normalized actions (oldest first) and `history_mask` `[B, K]` (True = the bucket holds at least one
  action). The buckets join the cross-attention context as K tokens with a learned position each, and
  the masked buckets, with the mask itself, enter `g` through a second zero-initialised MLP.
- **View masking**: `vis_mask` `[B, Nv]` hides vision tokens (False = hidden) from the cross-attention.
"""

from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from dem.head import MeanFlowTokenHead
from dem.head.layers import ManualCrossAttention
from torch import Tensor, nn

from .curve_clock import (
    clock_from_logits,
    cubic_basis,
    decode,
    fit_matrix,
    linear_basis,
    uniform_clock,
)


class GlobalCondMeanFlowHead(MeanFlowTokenHead):
    """`MeanFlowTokenHead` plus instruction and state conditioning through AdaLN."""

    def __init__(
        self, *args: Any, num_language_queries: int = 4, num_history_buckets: int = 0, **kwargs: Any
    ) -> None:
        """Build the paper's head, then the global conditioning branch and the optional history inputs."""
        super().__init__(*args, **kwargs)
        dim = self.dim
        self.num_history_buckets = num_history_buckets
        if num_history_buckets:
            self.history_proj = nn.Linear(self.action_dim, dim)
            self.history_pos = nn.Parameter(torch.randn(num_history_buckets, dim) * 0.02)
            self.global_history_mlp = nn.Sequential(
                nn.Linear(num_history_buckets * (self.action_dim + 1), dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
            )
            nn.init.zeros_(self.global_history_mlp[-1].weight)
            nn.init.zeros_(self.global_history_mlp[-1].bias)
        self.global_lang_proj = nn.Linear(self.lang_dim, dim)
        self.global_lang_queries = nn.Parameter(torch.randn(num_language_queries, dim) * 0.02)
        self.global_lang_pool = ManualCrossAttention(dim, self.heads)
        self.global_prop_proj = nn.Linear(self.proprio_dim, dim)
        self.global_mlp = nn.Sequential(
            nn.LayerNorm((num_language_queries + 1) * dim),
            nn.Linear((num_language_queries + 1) * dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        nn.init.zeros_(self.global_mlp[-1].weight)
        nn.init.zeros_(self.global_mlp[-1].bias)

    def global_cond(self, cond: dict) -> Tensor:
        """Instruction and state vector `[B, dim]` added to the interval embedding."""
        lang = self.global_lang_proj(cond["lang_tokens"])
        batch = lang.shape[0]
        mask = cond.get("lang_mask")
        if mask is None:
            mask = torch.ones(lang.shape[:2], dtype=torch.bool, device=lang.device)
        queries = self.global_lang_queries.expand(batch, -1, -1)
        pooled = self.global_lang_pool(queries, lang, mask.bool()).flatten(1)
        prop = self.global_prop_proj(cond["proprio"])
        g = self.global_mlp(torch.cat([pooled, prop], dim=-1))
        if self.num_history_buckets:
            valid = cond["history_mask"].to(lang.dtype)
            history = (cond["history"] * valid[..., None]).flatten(1)
            g = g + self.global_history_mlp(torch.cat([history, valid], dim=-1))
        return g

    def build_ctx(self, cond: dict) -> tuple[Tensor, Tensor]:
        """The paper's context, with `vis_mask` applied and the history buckets appended."""
        ctx, mask = super().build_ctx(cond)
        vis_mask = cond.get("vis_mask")
        if vis_mask is not None:
            mask = torch.cat([vis_mask.bool(), mask[:, vis_mask.shape[1] :]], dim=1)
        if self.num_history_buckets:
            history = self.history_proj(cond["history"]) + self.history_pos
            ctx = torch.cat([ctx, history], dim=1)
            mask = torch.cat([mask, cond["history_mask"].bool()], dim=1)
        return ctx, mask

    def hidden(self, z: Tensor, r: Tensor, t: Tensor, cond: dict) -> tuple[Tensor, Tensor]:
        """Normalized last hidden state `[B, H, dim]` and the hidden state after block `depth // 2`."""
        ctx, mask = cond["_ctx"] if "_ctx" in cond else self.build_ctx(cond)
        g = cond["_g"] if "_g" in cond else self.global_cond(cond)
        c = self.r_emb(r) + self.t_emb(t) + g
        h = self.a_in(z) + self.pos
        mid = h
        for i, blk in enumerate(self.blocks):
            h = blk(h, c, ctx, mask)
            if i == len(self.blocks) // 2:
                mid = h
        return self.out_norm(h), mid

    def forward(self, z: Tensor, r: Tensor, t: Tensor, cond: dict, return_hidden: bool = False):
        """`MeanFlowTokenHead.forward` with `global_cond` added to the AdaLN conditioning."""
        h, mid = self.hidden(z, r, t, cond)
        u = self.out(h)
        return (u, mid) if return_hidden else u


class CurveClockHead(GlobalCondMeanFlowHead):
    """`GlobalCondMeanFlowHead` that outputs a clean chunk and returns the MeanFlow velocity it implies.

    `decode` gives the chunk `x`: the output layer's `[B, H, A]` directly (`action_param="action"`), or read as
    the curve sampled at uniform progress and decoded through a clock (`"curve"`, `curve_clock.py`).
    `forward` returns `u = (z - x) / max(t, t_floor)`, so `dem`'s MeanFlow objective trains it unchanged and
    its one-step sample `z - u(z, 0, 1)` is exactly `x`.

    Clock modes:
    - `conditioned`: pools the noisy action tokens `h` to `clock_knots` features, passes them through a small
      MLP and a zero-initialised bias-free projection so training starts from the uniform clock.
    - `obs`: observation-only clock module with `clock_knots` learned queries cross-attending into `ctx` and
      a joint-knot MLP conditioned on `g` (proprio + belt speed + pooled instruction). Independent of `(z, r, t)`.
    - `global`: one learned observation-independent clock for every observation.
    - `uniform`: fixed uniform clock.

    `demo_clock_mean` is the running mean of the demonstration clocks, kept for `clock_override="demo_mean"`.
    """

    def __init__(
        self,
        *args: Any,
        action_param: str = "action",
        curve_ctrl_points: int = 12,
        curve_exclude_dims: list[int] | tuple[int, ...] = (),
        curve_phase_direct: bool = False,
        clock: str = "uniform",
        clock_knots: int = 5,
        clock_horizon_min: float = 1.0,
        clock_override: str = "none",
        t_floor: float = 0.05,
        **kwargs: Any,
    ) -> None:
        """Build the globally conditioned head, then the curve and clock parts."""
        super().__init__(*args, **kwargs)
        self.action_param, self.clock, self.clock_override, self.t_floor = (
            action_param,
            clock,
            clock_override,
            t_floor,
        )
        self.curve_phase_direct = curve_phase_direct
        self.clock_horizon_min = clock_horizon_min
        self.clock_knots = clock_knots
        exclude = sorted({d + self.action_dim if d < 0 else d for d in curve_exclude_dims})
        self.exclude_dims: list[int] = exclude
        self.curve_dims: list[int] = [i for i in range(self.action_dim) if i not in exclude]
        order = self.curve_dims + self.exclude_dims
        inv_perm = [0] * self.action_dim
        for pos, dim_idx in enumerate(order):
            inv_perm[dim_idx] = pos
        self._inv_perm: list[int] = inv_perm

        if action_param in ("curve", "curve_vel"):
            uniform_s = torch.linspace(0.0, 1.0, self.chunk, dtype=torch.float64)
            self.register_buffer("fit", fit_matrix(self.chunk, curve_ctrl_points), persistent=False)
            self.register_buffer(
                "uniform_basis", cubic_basis(uniform_s, curve_ctrl_points).float(), persistent=False
            )
            self.register_buffer("demo_clock_mean", torch.linspace(0.0, 1.0, self.chunk))
            unclamped = clock_horizon_min < 1.0
            if clock == "conditioned":
                self.clock_mlp = nn.Sequential(nn.Linear(self.dim, self.dim), nn.SiLU())
                self.clock_out = nn.Linear(self.dim, 1, bias=False)
                nn.init.zeros_(self.clock_out.weight)
                if unclamped:
                    self.clock_horizon_out = nn.Linear(self.dim, 1)
                    nn.init.zeros_(self.clock_horizon_out.weight)
                    nn.init.zeros_(self.clock_horizon_out.bias)
            elif clock == "obs":
                self.clock_queries = nn.Parameter(torch.randn(1, clock_knots, self.dim) * 0.02)
                self.clock_q_norm = nn.LayerNorm(self.dim)
                self.clock_attn = ManualCrossAttention(self.dim, self.heads)
                self.clock_mlp = nn.Sequential(
                    nn.LayerNorm((clock_knots + 1) * self.dim),
                    nn.Linear((clock_knots + 1) * self.dim, self.dim),
                    nn.SiLU(),
                )
                self.clock_out = nn.Linear(self.dim, clock_knots, bias=False)
                nn.init.zeros_(self.clock_out.weight)
                if unclamped:
                    self.clock_horizon_out = nn.Linear(self.dim, 1)
                    nn.init.zeros_(self.clock_horizon_out.weight)
                    nn.init.zeros_(self.clock_horizon_out.bias)
            elif clock == "global":
                self.global_clock_logits = nn.Parameter(torch.zeros(clock_knots))
                if unclamped:
                    self.global_horizon_logit = nn.Parameter(torch.zeros(1))

    def _split_curved(self, x: Tensor) -> tuple[Tensor, Tensor | None]:
        if not self.exclude_dims:
            return x, None
        return x[..., self.curve_dims], x[..., self.exclude_dims]

    def _merge_curved(self, curved: Tensor, direct: Tensor | None) -> Tensor:
        if direct is None:
            return curved
        return torch.cat([curved, direct], dim=-1)[..., self._inv_perm]

    def predict_clock(self, cond: dict) -> Tensor:
        """Observation-only clock `[B, H]` for `uniform`, `global` and `obs` modes."""
        ctx, mask = cond["_ctx"] if "_ctx" in cond else self.build_ctx(cond)
        batch, device = ctx.shape[0], ctx.device
        if not self.training and self.clock_override == "uniform":
            return uniform_clock(batch, self.chunk, device)
        if not self.training and self.clock_override == "demo_mean":
            return self.demo_clock_mean.expand(batch, -1)
        if self.clock == "obs":
            g = cond["_g"] if "_g" in cond else self.global_cond(cond)
            queries = self.clock_q_norm(self.clock_queries.expand(batch, -1, -1) + g[:, None, :])
            feat = queries + self.clock_attn(queries, ctx, mask)
            hidden = self.clock_mlp(torch.cat([feat.flatten(1), g], dim=-1))
            logits = self.clock_out(hidden)
            horizon_logit = (
                self.clock_horizon_out(hidden).squeeze(-1) if self.clock_horizon_min < 1.0 else None
            )
            return clock_from_logits(
                logits, self.chunk, horizon_logit=horizon_logit, horizon_min=self.clock_horizon_min
            )
        if self.clock == "global":
            horizon_logit = self.global_horizon_logit.expand(batch) if self.clock_horizon_min < 1.0 else None
            return clock_from_logits(
                self.global_clock_logits.expand(batch, -1),
                self.chunk,
                horizon_logit=horizon_logit,
                horizon_min=self.clock_horizon_min,
            )
        return uniform_clock(batch, self.chunk, device)

    def _clock(self, h: Tensor, cond: dict) -> Tensor:
        batch = h.shape[0]
        if not self.training and self.clock_override == "uniform":
            return uniform_clock(batch, self.chunk, h.device)
        if not self.training and self.clock_override == "demo_mean":
            return self.demo_clock_mean.expand(batch, -1)
        if self.clock == "conditioned":
            pooled = F.adaptive_avg_pool1d(h.transpose(1, 2), self.clock_knots).transpose(1, 2)
            feat = self.clock_mlp(pooled)
            logits = self.clock_out(feat).squeeze(-1)
            horizon_logit = (
                self.clock_horizon_out(feat.mean(dim=1)).squeeze(-1) if self.clock_horizon_min < 1.0 else None
            )
            return clock_from_logits(
                logits, self.chunk, horizon_logit=horizon_logit, horizon_min=self.clock_horizon_min
            )
        if "_clock" in cond:
            return cond["_clock"]
        return self.predict_clock(cond)

    def _decode_samples(self, samples: Tensor, clock: Tensor) -> tuple[Tensor, Tensor, Tensor | None]:
        """Decode curve samples `[B, H, A]` through `clock` `[B, H]` (and phase-couple direct knots if enabled)."""
        samples_curve, samples_direct = self._split_curved(samples)
        x_curve, ctrl = decode(samples_curve, clock, self.fit)
        if samples_direct is not None and self.curve_phase_direct:
            x_direct = linear_basis(clock, self.chunk).to(samples_direct) @ samples_direct
        else:
            x_direct = samples_direct
        return self._merge_curved(x_curve, x_direct), ctrl, samples_direct

    def decode(self, z: Tensor, r: Tensor, t: Tensor, cond: dict) -> dict[str, Tensor]:
        """`x` `[B, H, A]`, `mid` (the dispersive regularizer's hidden state) and, for a curve, `clock` and `ctrl`."""
        h, mid = self.hidden(z, r, t, cond)
        samples = self.out(h)
        if self.action_param != "curve":
            return {"x": samples, "mid": mid}
        clock = self._clock(h, cond)
        x, ctrl, direct_knots = self._decode_samples(samples, clock)
        out: dict[str, Tensor] = {"x": x, "mid": mid, "clock": clock, "ctrl": ctrl}
        if direct_knots is not None:
            out["direct_knots"] = direct_knots
        return out

    def forward(self, z: Tensor, r: Tensor, t: Tensor, cond: dict, return_hidden: bool = False):
        """MeanFlow average velocity implied by the decoded chunk."""
        out = self.decode(z, r, t, cond)
        u = (z - out["x"]) / t.clamp_min(self.t_floor)[:, None, None]
        return (u, out["mid"]) if return_hidden else u


class CurveClockVelocityHead(CurveClockHead):
    """Clock-DEM v2: hybrid x/v MeanFlow head with an observation-only B-spline + clock decoder.

    Eliminates the `1 / t` and `1 / t^2` JVP singularities of x-prediction (`u = (z - x) / t`) while
    cancelling initial noise algebraically at one-step inference (`t = 1`):

        x_arm = B(phi(cond)) F q_arm(z, r, t),   x_direct = q_direct(z, r, t)
        u(z, r, t) = t * (z - x) + (1 - t^2) * v_aux(z, r, t)

    Properties:
    - At `t = 1` (one-step inference): `1 - t^2 = 0`, so `eps - u(eps, 0, 1) = x` identically — exact
      cubic B-spline + clock output on curved dims and un-smoothed direct output on excluded dims (e.g.
      gripper), with zero residual Gaussian noise leakage.
    - At `t -> 0`: `u -> v_aux` smoothly with no `1 / t` division, matching velocity MeanFlow's gradient
      and JVP conditioning.
    - Exact MeanFlow fixed point: for `x = x*` and `v_aux = v = eps - x*`, `u = t*(t*v) + (1 - t^2)*v = v`
      and `du/dt = (z - x*) + t*v - 2*t*v = 0` hold identically for all `(r, t)` in `[0, 1]^2`.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Build the Clock-DEM v2 head and its zero-initialised auxiliary velocity branch."""
        kwargs["action_param"] = "curve_vel"
        super().__init__(*args, **kwargs)
        self.out_vel = nn.Linear(self.dim, self.action_dim)
        nn.init.zeros_(self.out_vel.weight)
        nn.init.zeros_(self.out_vel.bias)

    def decode(self, z: Tensor, r: Tensor, t: Tensor, cond: dict) -> dict[str, Tensor]:
        """Decoded clean chunk `x`, `mid`, `clock`, curved control points `ctrl`, and auxiliary `v_aux`."""
        h, mid = self.hidden(z, r, t, cond)
        samples = self.out(h)
        clock = cond["_clock"] if "_clock" in cond else self.predict_clock(cond)
        x, ctrl, direct_knots = self._decode_samples(samples, clock)
        out: dict[str, Tensor] = {
            "x": x,
            "mid": mid,
            "clock": clock,
            "ctrl": ctrl,
            "v_aux": self.out_vel(h),
        }
        if direct_knots is not None:
            out["direct_knots"] = direct_knots
        return out

    def forward(self, z: Tensor, r: Tensor, t: Tensor, cond: dict, return_hidden: bool = False):
        """Singularity-free hybrid MeanFlow average velocity: `t * (z - x) + (1 - t^2) * v_aux`."""
        out = self.decode(z, r, t, cond)
        t_ = t[:, None, None]
        u = t_ * (z - out["x"]) + (1.0 - t_ * t_) * out["v_aux"]
        return (u, out["mid"]) if return_hidden else u
