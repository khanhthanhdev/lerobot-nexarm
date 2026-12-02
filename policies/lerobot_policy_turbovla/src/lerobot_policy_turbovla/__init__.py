"""LeRobot plugin for TurboVLA. Importing it registers the `turbovla` policy type and its processor steps."""

import torch
from transformers import BertModel

from .configuration_turbovla import TurboVLAConfig
from .processor_turbovla import make_turbovla_pre_post_processors


def _patch_bert_attention_mask_helpers() -> None:
    """Restore attention-mask helpers removed in transformers 5.22 that pinned `turbovla` expects."""
    if not hasattr(BertModel, "get_extended_attention_mask"):

        def _get_extended_attention_mask(
            self: BertModel,
            attention_mask: torch.Tensor,
            input_shape: tuple[int, ...],
            dtype: torch.dtype | None = None,
        ) -> torch.Tensor:
            if dtype is None:
                dtype = self.dtype
            if attention_mask.dim() == 3:
                extended = attention_mask[:, None, :, :]
            elif attention_mask.dim() == 2:
                extended = attention_mask[:, None, None, :]
            else:
                raise ValueError(f"Unsupported attention_mask shape: {tuple(attention_mask.shape)}")
            extended = extended.to(dtype=dtype)
            return (1.0 - extended) * torch.finfo(dtype).min

        BertModel.get_extended_attention_mask = _get_extended_attention_mask  # type: ignore[attr-defined]

    if not hasattr(BertModel, "invert_attention_mask"):

        def _invert_attention_mask(self: BertModel, encoder_attention_mask: torch.Tensor) -> torch.Tensor:
            if encoder_attention_mask.dim() == 3:
                extended = encoder_attention_mask[:, None, :, :]
            elif encoder_attention_mask.dim() == 2:
                extended = encoder_attention_mask[:, None, None, :]
            else:
                raise ValueError(
                    f"Unsupported encoder_attention_mask shape: {tuple(encoder_attention_mask.shape)}"
                )
            extended = extended.to(dtype=self.dtype)
            return (1.0 - extended) * torch.finfo(self.dtype).min

        BertModel.invert_attention_mask = _invert_attention_mask  # type: ignore[attr-defined]


_patch_bert_attention_mask_helpers()

__all__ = ["TurboVLAConfig", "make_turbovla_pre_post_processors"]
