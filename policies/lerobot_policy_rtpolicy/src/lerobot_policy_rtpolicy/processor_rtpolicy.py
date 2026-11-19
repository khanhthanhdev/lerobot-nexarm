"""Pre/post-processors for RTPolicy.

Pre-processing: rename, batch, scale state and action to [-1, 1], move to device. Camera frames stay float
in [0, 1]; the policy resizes them to multiples of 32 and applies ImageNet normalization. Post-processing:
undo the action scaling.
"""

from typing import Any

import torch

from lerobot.processor import (
    PolicyAction,
    PolicyProcessorPipeline,
    ProcessorStep,
    make_default_policy_processor_steps,
    make_policy_processor_pipelines,
)

from .configuration_rtpolicy import RTPolicyConfig


def make_rtpolicy_pre_post_processors(
    config: RTPolicyConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """Rename, batch, normalize, move to device; then unnormalize and move to CPU."""
    steps = make_default_policy_processor_steps(config, dataset_stats)
    input_steps: list[ProcessorStep] = [
        steps.rename_observations,
        steps.add_batch_dim,
        steps.normalize,
        steps.to_device,
    ]
    output_steps: list[ProcessorStep] = [steps.unnormalize, steps.to_cpu]
    return make_policy_processor_pipelines(input_steps=input_steps, output_steps=output_steps)
