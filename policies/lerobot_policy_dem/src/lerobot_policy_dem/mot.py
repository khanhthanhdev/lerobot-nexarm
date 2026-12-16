"""Mixture-of-Transformers (MoT) blocks: the context and the action tokens share attention, not weights.

The paper's head reads the observation through a gated cross-attention after every block, into context
tokens that are one linear projection of the encoder outputs. With MoT (as in pi0) the context has its
own transformer, the context expert, and each layer of the action expert attends jointly over

    [ context keys and values of the same layer || action keys and values ]

Each expert keeps its own projections, norms and MLP. The context tokens attend to the context only, so
the context expert does not depend on the noisy chunk or on `(r, t)`: one pass serves every head call on
an observation (the MeanFlow Jacobian-vector product, the dispersive pass and every sampling step).

The action expert's attention is written with explicit matmuls, which the forward-mode Jacobian-vector
product requires. The context expert carries no tangent, so it uses the fused attention kernel. On CUDA
that kernel cannot be backpropagated when it ran inside `torch.func.jvp`, so build the context before the
product (`cond["_ctx"] = head.build_ctx(cond)`), as the policy and `objective.py` do.
"""

import math

import torch
import torch.nn.functional as F  # noqa: N812
from dem.head.layers import AdaLNBlock
from torch import Tensor, nn


class MoTContextBlock(nn.Module):
    """Pre-norm block of the context expert, which also returns the keys and values the action expert reads.

    The action expert's last layer reads the keys and values of the last context block and nothing after
    them, so a `last` block has no query, output projection or MLP.
    """

    def __init__(self, dim: int, heads: int, last: bool = False) -> None:
        """Build the block; `last` keeps only the norm and the key and value projection."""
        super().__init__()
        self.heads, self.last = heads, last
        self.norm1 = nn.LayerNorm(dim)
        self.kv = nn.Linear(dim, dim * 2)
        if not last:
            self.q = nn.Linear(dim, dim)
            self.proj = nn.Linear(dim, dim)
            self.norm2 = nn.LayerNorm(dim)
            self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def _split(self, x: Tensor) -> Tensor:
        return x.view(x.shape[0], x.shape[1], self.heads, -1).transpose(1, 2)

    def forward(self, x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """Context `[B, S, dim]` and key mask `[B, S]` to the next context and this layer's keys and values.

        The keys and values are one tensor `[B, S, 2 * dim]`, keys first.
        """
        h = self.norm1(x)
        kv = self.kv(h)
        if self.last:
            return x, kv
        q, k, v = (self._split(part) for part in (self.q(h), *kv.chunk(2, dim=-1)))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        x = x + self.proj(out.transpose(1, 2).reshape(x.shape))
        return x + self.mlp(self.norm2(x)), kv


class MoTActionBlock(AdaLNBlock):
    """`AdaLNBlock` whose self-attention also reads the context expert's keys and values of its layer.

    The AdaLN modulation starts at zero like the paper's, so each block begins as the identity.
    """

    def forward(self, x: Tensor, c: Tensor, ctx_kv: Tensor, ctx_mask: Tensor) -> Tensor:
        """Action tokens `[B, H, dim]`, conditioning `[B, dim]`, context `[B, S, 2 * dim]` and key mask `[B, S]`."""
        s1, b1, g1, s2, b2, g2 = self.ada(c).chunk(6, dim=-1)
        h = self.norm1(x) * (1 + s1[:, None]) + b1[:, None]
        x = x + g1[:, None] * self._joint_attention(h, ctx_kv, ctx_mask)
        h = self.norm2(x) * (1 + s2[:, None]) + b2[:, None]
        return x + g2[:, None] * self.mlp(h)

    def _joint_attention(self, h: Tensor, ctx_kv: Tensor, ctx_mask: Tensor) -> Tensor:
        attn = self.attn
        batch, tokens, dim = h.shape
        q, k, v = attn.qkv(h).chunk(3, dim=-1)
        ctx_k, ctx_v = ctx_kv.chunk(2, dim=-1)
        q, k, v = (
            part.view(batch, -1, attn.h, attn.dk).transpose(1, 2)
            for part in (q, torch.cat([ctx_k, k], dim=1), torch.cat([ctx_v, v], dim=1))
        )
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(attn.dk)
        visible = F.pad(ctx_mask, (0, tokens), value=True)  # every action token is visible
        out = scores.masked_fill(~visible[:, None, None, :], float("-inf")).softmax(-1) @ v
        return attn.proj(out.transpose(1, 2).reshape(batch, tokens, dim))
