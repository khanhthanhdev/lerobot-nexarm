"""Pre/post-processors for ACT with camera masking: ACT's own."""

from typing import Any

import torch

from lerobot.policies.act.processor_act import make_act_pre_post_processors
from lerobot.processor import PolicyAction, PolicyProcessorPipeline

from .configuration_act_mask import ACTMaskConfig


def make_act_mask_pre_post_processors(
    config: ACTMaskConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """ACT's pipelines: normalize the inputs, unnormalize the actions."""
    return make_act_pre_post_processors(config, dataset_stats)
