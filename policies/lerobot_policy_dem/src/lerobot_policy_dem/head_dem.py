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

`context_fusion="mot"` replaces the gated cross-attention by a context expert whose keys and values every
block's self-attention reads (`mot.py`). The context, the masks and the AdaLN conditioning stay the same.
"""

import torch
import torch.nn.functional as F  # noqa: N812
from dem.head import MeanFlowTokenHead
from dem.head.layers import ManualCrossAttention
from torch import Tensor, nn

from .curve_clock import clock_from_logits, decode, fit_matrix, uniform_clock
from .mot import MoTActionBlock, MoTContextBlock


class GlobalCondMeanFlowHead(MeanFlowTokenHead):
    """`MeanFlowTokenHead` plus instruction and state conditioning through AdaLN."""

    def __init__(
        self,
        *args: object,
        num_language_queries: int = 4,
        num_history_buckets: int = 0,
        context_fusion: str = "cross_attention",
        context_bf16_autocast: bool = True,
        **kwargs: object,
    ) -> None:
        """Build the paper's head, then the global conditioning branch and the optional history inputs."""
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        dim = self.dim
        self.context_fusion, self.context_bf16_autocast = context_fusion, context_bf16_autocast
        if context_fusion == "mot":
            self.blocks = nn.ModuleList(MoTActionBlock(dim, self.heads) for _ in range(self.depth))
            self.context_blocks = nn.ModuleList(
                MoTContextBlock(dim, self.heads, last=i == self.depth - 1) for i in range(self.depth)
            )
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
        """The paper's context, with `vis_mask` applied and the history buckets appended.

        With `context_fusion="mot"` the context expert then runs on it, and the context returned is the
        keys and values of every layer `[B, depth, S, 2 * dim]` (`mot.py`).
        """
        ctx, mask = super().build_ctx(cond)
        vis_mask = cond.get("vis_mask")
        if vis_mask is not None:
            mask = torch.cat([vis_mask.bool(), mask[:, vis_mask.shape[1] :]], dim=1)
        if self.num_history_buckets:
            history = self.history_proj(cond["history"]) + self.history_pos
            ctx = torch.cat([ctx, history], dim=1)
            mask = torch.cat([mask, cond["history_mask"].bool()], dim=1)
        if self.context_fusion == "mot":
            # The context expert carries no tangent of the Jacobian-vector product, so unlike the action
            # expert it can run in bf16; its keys and values come back in the head's dtype.
            device_type, dtype = ctx.device.type, ctx.dtype
            layers = []
            with torch.autocast(
                device_type,
                dtype=torch.bfloat16,
                enabled=self.context_bf16_autocast and device_type == "cuda",
            ):
                for blk in self.context_blocks:
                    ctx, kv = blk(ctx, mask)
                    layers.append(kv)
            ctx = torch.stack(layers, dim=1).to(dtype)
        return ctx, mask

    def hidden(self, z: Tensor, r: Tensor, t: Tensor, cond: dict) -> tuple[Tensor, Tensor]:
        """Normalized last hidden state `[B, H, dim]` and the hidden state after block `depth // 2`."""
        ctx, mask = cond["_ctx"] if "_ctx" in cond else self.build_ctx(cond)
        layers = ctx.unbind(dim=1) if self.context_fusion == "mot" else [ctx] * len(self.blocks)
        c = self.r_emb(r) + self.t_emb(t) + self.global_cond(cond)
        h = self.a_in(z) + self.pos
        mid = h
        for i, blk in enumerate(self.blocks):
            h = blk(h, c, layers[i], mask)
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
    its one-step sample `z - u(z, 0, 1)` is exactly `x`. A `conditioned` clock reads its `clock_knots`
    logits from a zero-initialised projection of the action tokens (pooled over the chunk), so training
    starts from the uniform clock. `demo_clock_mean` is the running mean of the demonstration clocks, kept
    for `clock_override="demo_mean"`.
    """

    def __init__(
        self,
        *args: object,
        action_param: str = "action",
        curve_ctrl_points: int = 12,
        clock: str = "uniform",
        clock_knots: int = 5,
        clock_override: str = "none",
        t_floor: float = 1e-3,
        **kwargs: object,
    ) -> None:
        """Build the globally conditioned head, then the curve and clock parts."""
        super().__init__(*args, **kwargs)
        self.action_param, self.clock, self.clock_override, self.t_floor = (
            action_param,
            clock,
            clock_override,
            t_floor,
        )
        if action_param == "curve":
            self.register_buffer("fit", fit_matrix(self.chunk, curve_ctrl_points), persistent=False)
            self.register_buffer("demo_clock_mean", torch.linspace(0.0, 1.0, self.chunk))
        if clock == "conditioned":
            self.clock_out = nn.Linear(self.dim, 1)
            nn.init.zeros_(self.clock_out.weight)
            nn.init.zeros_(self.clock_out.bias)
            self.clock_knots = clock_knots
        elif clock == "global":
            self.global_clock_logits = nn.Parameter(torch.zeros(clock_knots))

    def _clock(self, h: Tensor) -> Tensor:
        batch = h.shape[0]
        if not self.training and self.clock_override == "uniform":
            return uniform_clock(batch, self.chunk, h.device)
        if not self.training and self.clock_override == "demo_mean":
            return self.demo_clock_mean.expand(batch, -1)
        if self.clock == "conditioned":
            logits = F.adaptive_avg_pool1d(self.clock_out(h).transpose(1, 2), self.clock_knots)[:, 0]
            return clock_from_logits(logits, self.chunk)
        if self.clock == "global":
            return clock_from_logits(self.global_clock_logits.expand(batch, -1), self.chunk)
        return uniform_clock(batch, self.chunk, h.device)

    def decode(self, z: Tensor, r: Tensor, t: Tensor, cond: dict) -> dict[str, Tensor]:
        """`x` `[B, H, A]`, `mid` (the dispersive regularizer's hidden state) and, for a curve, `clock` and `ctrl`."""
        h, mid = self.hidden(z, r, t, cond)
        samples = self.out(h)
        if self.action_param != "curve":
            return {"x": samples, "mid": mid}
        clock = self._clock(h)
        x, ctrl = decode(samples, clock, self.fit)
        return {"x": x, "mid": mid, "clock": clock, "ctrl": ctrl}

    def forward(self, z: Tensor, r: Tensor, t: Tensor, cond: dict, return_hidden: bool = False):
        """MeanFlow average velocity implied by the decoded chunk."""
        out = self.decode(z, r, t, cond)
        u = (z - out["x"]) / t.clamp_min(self.t_floor)[:, None, None]
        return (u, out["mid"]) if return_hidden else u
