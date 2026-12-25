"""LeRobot plugin for the Hiwonder NexArm.

Importing it registers the `nexarm_follower` and `nexarm_sim` robot types. The servo
driver is in `lerobot_robot_nexarm.motors`.
"""

from .motors import NexArmMotorsBus
from .nexarm_follower import NexArmFollower, NexArmFollowerConfig
from .nexarm_sim import NexArmSim, NexArmSimConfig

__all__ = [
    "NexArmFollower",
    "NexArmFollowerConfig",
    "NexArmMotorsBus",
    "NexArmSim",
    "NexArmSimConfig",
]
