"""RTPolicy's flow-matching DiT: action tokens self-attend and cross-attend to the scene tokens.

Copied from RTPolicy (https://github.com/D-Robotics-AI-Lab/RTPolicy, commit 2a090e5, Apache-2.0):
`DiT` from `module/conditional_dit_head.py`; `TimestepEmbedder`, `CrossAttention`, `Block`,
`FinalLayer` and the sin-cos embeddings from `module/blocks.py`, which credit DiT
(facebookresearch/DiT), GLIDE and MAE. The block variants RTPolicy does not use are left out.
Changes: `DiT` keeps its parameters in fp32 (`dtype`); RTPolicy stores them in bf16 and relies on
autocast, which `RTPolicyPolicy` applies instead. The position embeddings take `np.arange` where
RTPolicy passes `torch.arange` to NumPy (same values).
"""

import functools
import math
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from timm.models.vision_transformer import Attention, Mlp, RmsNorm, use_fused_attn
from torch import nn


class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256, dtype=torch.float32) -> None:
        """Sinusoidal features of `frequency_embedding_size`, then a two-layer MLP."""
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.dtype = dtype

    def timestep_embedding(self, t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        """Sinusoidal embeddings (N, dim) of N possibly fractional timesteps."""
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
            / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding.to(self.dtype)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Timesteps (N,) to embeddings (N, hidden_size)."""
        return self.mlp(self.timestep_embedding(t, self.frequency_embedding_size))


class CrossAttention(nn.Module):
    """Multi-head attention from `x` to the condition tokens `c`."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        attn_drop: float = 0,
        proj_drop: float = 0,
        norm_layer: type[nn.Module] = nn.LayerNorm,
    ) -> None:
        """Query, key-value and output projections, with optional per-head query/key norms."""
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.fused_attn = use_fused_attn()
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, c: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Attend from `x` (B, N, C) to `c` (B, L, C); `mask` (B, L) marks valid condition tokens."""
        b, n, ch = x.shape
        _, length, _ = c.shape
        q = self.q(x).reshape(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        kv = self.kv(c).reshape(b, length, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if mask is not None:
            mask = mask.reshape(b, 1, 1, length).expand(-1, -1, n, -1)
        if self.fused_attn:
            x = F.scaled_dot_product_attention(
                query=q, key=k, value=v, dropout_p=self.attn_drop.p if self.training else 0.0, attn_mask=mask
            )
        else:
            attn = (q * self.scale) @ k.transpose(-2, -1)
            if mask is not None:
                attn = attn.masked_fill_(mask.logical_not(), float("-inf"))
            attn = self.attn_drop(attn.softmax(dim=-1))
            x = attn @ v
        x = x.permute(0, 2, 1, 3).reshape(b, n, ch)
        return self.proj_drop(self.proj(x))


class Block(nn.Module):
    """Self-attention, cross-attention to the scene tokens and an MLP, each pre-RMSNorm with a residual."""

    def __init__(self, hidden_size: int, num_heads: int, self_attn_first: bool = True) -> None:
        """`self_attn_first` orders self-attention before cross-attention."""
        super().__init__()
        self.norm1 = RmsNorm(hidden_size, eps=1e-6)
        self.self_attn_first = self_attn_first
        self.attn = Attention(
            dim=hidden_size, num_heads=num_heads, qkv_bias=True, qk_norm=True, norm_layer=RmsNorm
        )
        self.cross_attn = CrossAttention(
            hidden_size, num_heads=num_heads, qkv_bias=True, qk_norm=True, norm_layer=RmsNorm
        )
        self.norm2 = RmsNorm(hidden_size, eps=1e-6)
        self.ffn = Mlp(
            in_features=hidden_size,
            hidden_features=hidden_size,
            act_layer=lambda: nn.GELU(approximate="tanh"),
            drop=0,
        )
        self.norm3 = RmsNorm(hidden_size, eps=1e-6)

    def forward(self, x: torch.Tensor, c: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """One block over the token sequence `x` with condition tokens `c`."""
        cross = functools.partial(self.cross_attn, c=c, mask=mask)
        attn1, attn2 = (self.attn, cross) if self.self_attn_first else (cross, self.attn)
        x = x + attn1(self.norm1(x))
        x = x + attn2(self.norm2(x))
        return x + self.ffn(self.norm3(x))


class FinalLayer(nn.Module):
    """RMSNorm and an MLP to the output dimension."""

    def __init__(self, hidden_size: int, out_channels: int) -> None:
        """Norm and MLP from `hidden_size` to `out_channels`."""
        super().__init__()
        self.norm_final = RmsNorm(hidden_size, eps=1e-6)
        self.ffn_final = Mlp(
            in_features=hidden_size,
            hidden_features=hidden_size,
            out_features=out_channels,
            act_layer=lambda: nn.GELU(approximate="tanh"),
            drop=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project hidden states to outputs."""
        return self.ffn_final(self.norm_final(x))


def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos) -> np.ndarray:
    """MAE's 1-D sin-cos embedding (M, embed_dim) of positions `pos` (M,)."""
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    if not isinstance(pos, np.ndarray):
        pos = np.array(pos, dtype=np.float64)
    out = np.einsum("m,d->md", pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def get_nd_sincos_pos_embed_from_grid(embed_dim: int, grid_sizes: tuple) -> np.ndarray:
    """Sin-cos embedding (*grid_sizes, embed_dim), the dimensions split evenly over the grid axes > 1."""
    num_valid_sizes = len([x for x in grid_sizes if x > 1])
    emb = np.zeros((*grid_sizes, embed_dim))
    dim_for_each_grid = embed_dim // num_valid_sizes
    if dim_for_each_grid % 2 != 0:
        dim_for_each_grid -= 1
    valid_size_idx = 0
    for size_idx, grid_size in enumerate(grid_sizes):
        if grid_size <= 1:
            continue
        posemb_shape = [1] * len(grid_sizes) + [dim_for_each_grid]
        posemb_shape[size_idx] = -1
        start = valid_size_idx * dim_for_each_grid
        emb[..., start : start + dim_for_each_grid] += get_1d_sincos_pos_embed_from_grid(
            dim_for_each_grid, np.arange(grid_size)
        ).reshape(posemb_shape)
        valid_size_idx += 1
    return emb


def get_multimodal_cond_pos_embed(
    embed_dim: int, mm_cond_lens: OrderedDict, embed_modality: bool = True
) -> np.ndarray:
    """Position embeddings for (modality, length) pairs; an `image` length may be a grid tuple."""
    num_modalities = len(mm_cond_lens)
    modality_pos_embed = np.zeros((num_modalities, embed_dim))
    if embed_modality:
        modality_pos_embed[:, : embed_dim // 2] = get_1d_sincos_pos_embed_from_grid(
            embed_dim // 2, np.arange(num_modalities)
        )
        pos_embed_dim = embed_dim // 2
    else:
        pos_embed_dim = embed_dim
    c_pos_emb = np.zeros((0, embed_dim))
    for idx, (modality, cond_len) in enumerate(mm_cond_lens.items()):
        if modality == "image" and isinstance(cond_len, tuple | list):
            all_grid_sizes = tuple(abs(x) for x in cond_len)
            embed_grid_sizes = tuple(x if x > 0 else 1 for x in cond_len)
            cond_sincos_embed = get_nd_sincos_pos_embed_from_grid(pos_embed_dim, embed_grid_sizes)
            cond_pos_embed = np.zeros((*all_grid_sizes, embed_dim))
            cond_pos_embed[..., -pos_embed_dim:] += cond_sincos_embed
            cond_pos_embed = cond_pos_embed.reshape((-1, embed_dim))
        else:
            cond_sincos_embed = get_1d_sincos_pos_embed_from_grid(
                pos_embed_dim, np.arange(cond_len if cond_len > 0 else 1)
            )
            cond_pos_embed = np.zeros((abs(cond_len), embed_dim))
            cond_pos_embed[:, -pos_embed_dim:] += cond_sincos_embed
        cond_pos_embed += modality_pos_embed[idx]
        c_pos_emb = np.concatenate([c_pos_emb, cond_pos_embed], axis=0)
    return c_pos_emb


class DiT(nn.Module):
    """Predicts the flow velocity of a (B, horizon, D) trajectory from its tokens, a timestep and scene tokens."""

    def __init__(
        self,
        output_dim: int,
        horizon: int,
        hidden_size: int = 1152,
        depth: int = 28,
        num_heads: int = 16,
        self_attn_first: bool = True,
        scene_cond_len: int = 4096,
        scene_pos_embed_config: list | None = None,
        dtype=torch.float32,
    ) -> None:
        """`scene_pos_embed_config` is `[("image", (steps, views, tokens_per_view))]`, `scene_cond_len` their product."""
        super().__init__()
        self.horizon = horizon
        self.hidden_size = hidden_size
        self.scene_cond_len = scene_cond_len
        self.dtype = dtype
        self.scene_pos_embed_config = scene_pos_embed_config
        self.t_embedder = TimestepEmbedder(hidden_size, dtype=dtype)
        # [timestep; trajectory] tokens, then the image condition tokens.
        self.x_pos_embed = nn.Parameter(torch.zeros(1, horizon + 1, hidden_size))
        self.scene_cond_pos_embed = nn.Parameter(torch.zeros(1, scene_cond_len, hidden_size))
        self.blocks = nn.ModuleList([Block(hidden_size, num_heads, self_attn_first) for _ in range(depth)])
        self.final_layer = FinalLayer(hidden_size, output_dim)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        """Xavier linears, sin-cos position embeddings and a zero output layer, as in RTPolicy."""

        def _basic_init(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)
        x_pos_embed = get_multimodal_cond_pos_embed(
            embed_dim=self.hidden_size, mm_cond_lens=OrderedDict([("timestep", 1), ("action", self.horizon)])
        )
        self.x_pos_embed.data.copy_(torch.from_numpy(x_pos_embed).float().unsqueeze(0))
        scene_cond_pos_embed = get_multimodal_cond_pos_embed(
            embed_dim=self.hidden_size,
            mm_cond_lens=OrderedDict(self.scene_pos_embed_config),
            embed_modality=False,
        )
        self.scene_cond_pos_embed.data.copy_(torch.from_numpy(scene_cond_pos_embed).float().unsqueeze(0))
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        nn.init.constant_(self.final_layer.ffn_final.fc2.weight, 0)
        nn.init.constant_(self.final_layer.ffn_final.fc2.bias, 0)
        self.to(self.dtype)

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, scene_c: torch.Tensor, scene_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Trajectory tokens `x` (B, horizon, hidden), timesteps `t` (B,), scene tokens (B, L, hidden) -> (B, horizon, D)."""
        t = self.t_embedder(t).unsqueeze(1)
        if t.shape[0] == 1:
            t = t.expand(x.shape[0], -1, -1)
        x = torch.cat([t, x], dim=1) + self.x_pos_embed
        scene_c = scene_c + self.scene_cond_pos_embed
        for block in self.blocks:
            x = block(x, scene_c, scene_mask)
        x = self.final_layer(x)
        return x[:, -self.horizon :]
