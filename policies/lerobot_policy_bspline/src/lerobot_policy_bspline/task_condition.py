"""Task-text conditioning for the B-spline policies (`task_condition="hash"`).

LIBERO suites hold several tasks per scene, so a policy without the instruction cannot succeed. The
instruction is lowercased, split into words (punctuation and underscores separate words and are dropped),
and each word is hashed into `task_hash_buckets` ids (``zlib.crc32``, stable across processes). The ids are
embedded and mean-pooled, and appended to the observation features that condition the UNet. No text model
is downloaded, and any instruction string works. Mean pooling keeps no word order: two instructions with the
same words in another order give the same condition, and so do two words that hash to the same id.
"""

from __future__ import annotations

import re
import zlib
from collections.abc import Sequence
from functools import lru_cache

import torch
from torch import Tensor, nn

from lerobot.policies.diffusion.modeling_diffusion import DiffusionConditionalUnet1d

TASK_TOKENS = "task_tokens"
TASK_EMBED_DIM = 128
# Letters and digits; punctuation, whitespace and underscores separate words.
_WORD = re.compile(r"[^\W_]+")


@lru_cache(maxsize=1024)
def task_ids(task: str, buckets: int, max_tokens: int) -> tuple[int, ...]:
    """Hashed word ids of one instruction, at most `max_tokens` (cached: the same few texts repeat)."""
    words = _WORD.findall(task.lower())[:max_tokens]
    return tuple(zlib.crc32(word.encode()) % (buckets - 1) + 1 for word in words)


def tokenize_tasks(tasks: Sequence[str], buckets: int, max_tokens: int) -> Tensor:
    """Hashed word ids ``(B, max_tokens)`` of each instruction; 0 is padding."""
    ids = torch.zeros(len(tasks), max_tokens, dtype=torch.long)
    for row, task in enumerate(tasks):
        row_ids = task_ids(task, buckets, max_tokens)
        ids[row, : len(row_ids)] = torch.tensor(row_ids, dtype=torch.long)
    return ids


class TaskConditionMixin:
    """Put before `DiffusionModel` in the bases: appends the task embedding to the global condition."""

    def __init__(self, config):
        """Build the diffusion modules; with a task condition, rebuild the UNet for the wider condition.

        The UNet is built twice (once by `DiffusionModel`) so a training seed still gives the initial weights
        it gave before; the rebuilt UNet is compiled the way `DiffusionModel` compiles its own.
        """
        super().__init__(config)
        self.current_tokens: Tensor | None = None
        if config.task_condition == "none":
            return
        cond_dim = config.robot_state_feature.shape[0]
        if config.image_features:
            encoder = self.rgb_encoder[0] if config.use_separate_rgb_encoder_per_camera else self.rgb_encoder
            cond_dim += encoder.feature_dim * len(config.image_features)
        if config.env_state_feature:
            cond_dim += config.env_state_feature.shape[0]
        self.task_embed = nn.Embedding(config.task_hash_buckets, TASK_EMBED_DIM, padding_idx=0)
        self.unet = DiffusionConditionalUnet1d(
            config, global_cond_dim=cond_dim * config.n_obs_steps + TASK_EMBED_DIM
        )
        if config.compile_model:
            self.unet = torch.compile(self.unet, mode=config.compile_mode)

    def _prepare_global_conditioning(self, batch: dict[str, Tensor]) -> Tensor:
        cond = super()._prepare_global_conditioning(batch)
        if self.config.task_condition == "none":
            return cond
        # DiffusionPolicy rebuilds the batch from its queues and drops extra keys, so the policy also parks
        # the latest tokens on the model.
        tokens = batch.get(TASK_TOKENS, self.current_tokens)
        if tokens is None:
            raise KeyError(TASK_TOKENS)
        tokens = tokens.to(cond.device)
        mask = (tokens > 0).unsqueeze(-1).to(cond.dtype)
        pooled = (self.task_embed(tokens) * mask).sum(1) / mask.sum(1).clamp_min(1)
        return torch.cat([cond, pooled], dim=-1)
