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

import torch
from dem.head import MeanFlowTokenHead
from dem.head.layers import ManualCrossAttention
from torch import Tensor, nn


class GlobalCondMeanFlowHead(MeanFlowTokenHead):
    """`MeanFlowTokenHead` plus instruction and state conditioning through AdaLN."""

    def __init__(
        self, *args: object, num_language_queries: int = 4, num_history_buckets: int = 0, **kwargs: object
    ) -> None:
        """Build the paper's head, then the global conditioning branch and the optional history inputs."""
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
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

    def forward(self, z: Tensor, r: Tensor, t: Tensor, cond: dict, return_hidden: bool = False):
        """`MeanFlowTokenHead.forward` with `global_cond` added to the AdaLN conditioning."""
        ctx, mask = cond["_ctx"] if "_ctx" in cond else self.build_ctx(cond)
        c = self.r_emb(r) + self.t_emb(t) + self.global_cond(cond)
        h = self.a_in(z) + self.pos
        mid = None
        for i, blk in enumerate(self.blocks):
            h = blk(h, c, ctx, mask)
            if return_hidden and i == len(self.blocks) // 2:
                mid = h
        u = self.out(self.out_norm(h))
        return (u, mid) if return_hidden else u
