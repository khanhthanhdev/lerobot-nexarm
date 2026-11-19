"""Configuration of ACT with camera masking."""

from dataclasses import dataclass, field

from lerobot.configs import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig


@PreTrainedConfig.register_subclass("act_mask")
@dataclass
class ACTMaskConfig(ACTConfig):
    """LeRobot's ACT, plus masks on chosen cameras and an optional smaller camera input.

    With the defaults it is ACT unchanged. The masks target the arm hiding the gripper from the third-person
    cameras: masking those views in training pushes the policy toward the wrist camera, which keeps seeing
    the jaws. Masked pixels are set to 0 after normalization, which is the dataset's mean colour.

    Args:
        image_width: Width every camera frame is resized to before the backbone, height scaled to match;
            0 keeps the camera's width. ResNet-18 makes one token per 32 x 32 pixels, so 320 on 480 x 640
            frames gives 80 tokens per camera instead of 300.
        blank_camera_keys: Cameras blanked on every frame, in training and inference. Set it in a trained
            policy's `config.json` to test how much the policy needs that camera.
        mask_camera_keys: Cameras the training-time masks below apply to, such as the front and top cameras.
            Inference always sees them whole.
        mask_view_prob: In training, the probability that each masked camera is blanked whole for a sample
            (view dropout, as in M3, arXiv 2608.22419).
        mask_patch_ratio: In training, the fraction of the cells of each masked camera blanked for a sample
            (MaskVLA, arXiv 2609.23565, masks about 10 % of the main camera).
        mask_patch_grid: Rows and columns of cells a frame is split into for `mask_patch_ratio`; (6, 8) makes
            80 x 80 cells on 480 x 640 frames, about the size of the arm in the front view.
    """

    image_width: int = 0
    blank_camera_keys: list[str] = field(default_factory=list)
    mask_camera_keys: list[str] = field(default_factory=list)
    mask_view_prob: float = 0.0
    mask_patch_ratio: float = 0.0
    mask_patch_grid: tuple[int, int] = (6, 8)

    def __post_init__(self) -> None:
        """Validate ACT's options and the masking ones."""
        super().__post_init__()
        if self.image_width < 0:
            raise ValueError(f"`image_width` must be 0 (camera width) or positive. Got {self.image_width}.")
        for name in ("mask_view_prob", "mask_patch_ratio"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"`{name}` must be in [0, 1]. Got {getattr(self, name)}.")
        if min(self.mask_patch_grid) < 1:
            raise ValueError(f"`mask_patch_grid` must be positive. Got {self.mask_patch_grid}.")

    def validate_features(self) -> None:
        """ACT's checks, and the masked cameras must be image features."""
        super().validate_features()
        for name in ("blank_camera_keys", "mask_camera_keys"):
            unknown = [key for key in getattr(self, name) if key not in self.image_features]
            if unknown:
                raise ValueError(f"`{name}` {unknown} are not image features: {list(self.image_features)}")
