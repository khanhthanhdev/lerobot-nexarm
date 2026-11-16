# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig
from lerobot.robots.config import RobotConfig
from lerobot_robot_nexarm.motors.nexarm import JOINT_NAMES


@RobotConfig.register_subclass("nexarm_follower")
@dataclass
class NexArmFollowerConfig(RobotConfig):
    # Serial port for the slave ESP32 (e.g. "COM19", "/dev/ttyUSB1")
    port: str

    # Serial baud rate — NexArm uses 1 Mbps
    baudrate: int = 1_000_000

    disable_torque_on_disconnect: bool = True

    # Servo acceleration (0–254) and speed (0–3400 raw units/s) sent via CMD 56 after connect. The firmware
    # stores them, but CMD 97 position writes ignore both (they reach the servos with zero acceleration and
    # speed), so neither limits how fast the arm follows actions; see NexArmMotorsBus.write_motion_params.
    motion_acc: int = 100
    motion_speed: int = 2000

    # Auto-relax idle timeout in seconds (0 to disable). Protects the HX servos from overheating when idle.
    idle_timeout_s: float = 20.0

    # Safety guards for policy rollouts, in raw servo ticks (4096 per turn). All are off by default, so
    # teleoperation and recording are unchanged; examples/nexarm/rollout.py turns them on.
    # Largest move per command from the last observed (or commanded) position; farther targets are clipped.
    # One value for every joint, or one per joint name. CMD 97 writes ignore motion_speed, so this is the
    # only speed limit on policy commands.
    max_relative_target: float | dict[str, float] | None = None
    # Per-joint (low, high) target range, e.g. {"shoulder_lift": [280, 2100]}; targets outside are clamped.
    # Joints left out keep the full 0..4095 range.
    joint_limits: dict[str, tuple[float, float]] | None = None
    # Stop when an arm joint's requested target changes by more than this between consecutive commands,
    # `jump_steps` commands in a row: the policy is outputting erratic actions.
    max_requested_jump: float | None = None
    jump_steps: int = 3
    # Stop when an arm joint stays farther than this from its last target for `stall_steps` observations
    # in a row: the arm is blocked by a collision or a stalled servo. The gripper is not checked, since
    # holding an object keeps it short of its target.
    max_tracking_error: float | None = None
    stall_steps: int = 20

    # cameras
    cameras: dict[str, CameraConfig] = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__post_init__()
        for option in ("max_relative_target", "joint_limits"):
            value = getattr(self, option)
            unknown = set(value) - set(JOINT_NAMES) if isinstance(value, dict) else set()
            if unknown:
                raise ValueError(f"{option} names unknown joints {sorted(unknown)}; use {list(JOINT_NAMES)}")
        for name, (low, high) in (self.joint_limits or {}).items():
            if not low < high:
                raise ValueError(
                    f"joint_limits[{name!r}] must be (low, high) with low < high, got ({low}, {high})"
                )
