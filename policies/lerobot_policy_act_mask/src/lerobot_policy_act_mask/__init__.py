"""LeRobot plugin for ACT with camera masking. Importing it registers the `act_mask` policy type."""

from .configuration_act_mask import ACTMaskConfig
from .processor_act_mask import make_act_mask_pre_post_processors

__all__ = ["ACTMaskConfig", "make_act_mask_pre_post_processors"]
