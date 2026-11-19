"""ACT with camera masking: resizes and masks the normalized camera frames, then runs LeRobot's ACT."""

from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from lerobot.policies.act.modeling_act import ACTPolicy

from .configuration_act_mask import ACTMaskConfig


class ACTMaskPolicy(ACTPolicy):
    """LeRobot's ACT; `forward` and `predict_action_chunk` see the frames after `ACTMaskConfig`'s masks."""

    config_class = ACTMaskConfig
    name = "act_mask"

    def __init__(self, config: ACTMaskConfig, **kwargs: Any) -> None:
        """ACT's model, unchanged."""
        super().__init__(config, **kwargs)
        self.config: ACTMaskConfig = config

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        """ACT's loss on the resized frames, masked in training mode."""
        return super().forward(self.prepare_images(batch, train=self.training))

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        """ACT's action chunk on the resized frames, with only `blank_camera_keys` blanked."""
        return super().predict_action_chunk(self.prepare_images(batch, train=False))

    def prepare_images(self, batch: dict[str, Tensor], train: bool) -> dict[str, Tensor]:
        """Resize, then blank the configured cameras of normalized (batch, C, H, W) frames.

        Every frame is resized to `image_width`, `blank_camera_keys` are blanked, and when `train`, random cells
        or all of each `mask_camera_keys` frame. Blanked pixels are set to 0.
        """
        config = self.config
        rows, cols = config.mask_patch_grid
        num_cells = round(config.mask_patch_ratio * rows * cols)
        masking = train and (num_cells > 0 or config.mask_view_prob > 0)
        batch = dict(batch)
        for key in config.image_features:
            frames = batch[key]
            if config.image_width:
                height, width = frames.shape[-2:]
                size = (round(height * config.image_width / width), config.image_width)
                frames = F.interpolate(
                    frames, size=size, mode="bilinear", antialias=True, align_corners=False
                )
            if key in config.blank_camera_keys:
                frames = torch.zeros_like(frames)
            elif masking and key in config.mask_camera_keys:
                batch_size = frames.shape[0]
                # Exactly `num_cells` random cells per frame, as MaskVLA masks, or the whole frame.
                ranks = torch.rand(batch_size, rows * cols, device=frames.device).argsort(-1).argsort(-1)
                cells = ranks < num_cells
                cells |= torch.rand(batch_size, 1, device=frames.device) < config.mask_view_prob
                mask = F.interpolate(cells.view(batch_size, 1, rows, cols).float(), size=frames.shape[-2:])
                frames = frames.masked_fill(mask.bool(), 0.0)
            batch[key] = frames
        return batch
