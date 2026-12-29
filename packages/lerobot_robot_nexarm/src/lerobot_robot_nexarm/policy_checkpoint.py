"""Which tensors a local policy checkpoint holds, read from the safetensors header."""

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lerobot.configs import PreTrainedConfig


def _backbone_tensors(config: Any) -> set[str]:
    """Checkpoint names of the ResNet tensors that ``pretrained_backbone_weights`` initialises."""
    import torch
    import torchvision

    with torch.device("meta"):  # names only, no memory
        resnet = getattr(torchvision.models, config.vision_backbone)(weights=None)
    if config.type == "act":
        # ACT keeps the layer names and freezes the batch norms, which then count no batches.
        return {
            f"model.backbone.{name}"
            for name in resnet.state_dict()
            if not name.startswith("fc.") and not name.endswith(".num_batches_tracked")
        }
    # Diffusion puts the layers, without pooling and classifier, into one nn.Sequential per encoder.
    names = torch.nn.Sequential(*list(resnet.children())[:-2]).state_dict()
    encoders = ["diffusion.rgb_encoder"]
    if config.use_separate_rgb_encoder_per_camera:
        encoders = [f"diffusion.rgb_encoder.{i}" for i in range(len(config.image_features))]
    return {f"{encoder}.backbone.{name}" for encoder in encoders for name in names}


def backbone_download_is_redundant(config: "PreTrainedConfig", checkpoint: str | Path) -> bool:
    """Whether the checkpoint replaces every weight that ``pretrained_backbone_weights`` would download.

    LeRobot downloads the ImageNet backbone to build the policy, then loads the checkpoint over it. That load
    is not strict: a tensor the checkpoint lacks keeps its initial value, which without the download is
    random. So this is True only when each backbone tensor is in the file, for the policy types whose tensor
    names are known here. A Hub id is always False: its files may change between this check and the load.
    """
    from safetensors import safe_open

    weights = Path(checkpoint) / "model.safetensors"
    if (
        config.type not in ("act", "diffusion", "bspline")
        or not getattr(config, "pretrained_backbone_weights", None)
        or not config.image_features
        or config.use_peft  # the weights are the base model's, stored elsewhere
        or getattr(config, "use_group_norm", False)  # LeRobot refuses it together with pretrained weights
        or not weights.is_file()
    ):
        return False
    with safe_open(weights, framework="numpy") as file:
        return _backbone_tensors(config) <= set(file.keys())
