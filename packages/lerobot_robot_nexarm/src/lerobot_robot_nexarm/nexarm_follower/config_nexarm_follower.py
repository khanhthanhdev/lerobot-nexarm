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

import math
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
        if not math.isfinite(self.idle_timeout_s) or self.idle_timeout_s < 0:
            raise ValueError(f"idle_timeout_s must be finite and >= 0, got {self.idle_timeout_s}")
        for option in ("max_relative_target", "joint_limits"):
            value = getattr(self, option)
            unknown = set(value) - set(JOINT_NAMES) if isinstance(value, dict) else set()
            if unknown:
                raise ValueError(f"{option} names unknown joints {sorted(unknown)}; use {list(JOINT_NAMES)}")
        if isinstance(self.max_relative_target, dict):
            for name, step in self.max_relative_target.items():
                if not math.isfinite(step) or step <= 0:
                    raise ValueError(f"max_relative_target[{name!r}] must be finite and > 0, got {step}")
        elif self.max_relative_target is not None and (
            not math.isfinite(self.max_relative_target) or self.max_relative_target <= 0
        ):
            raise ValueError(f"max_relative_target must be finite and > 0, got {self.max_relative_target}")
        for name, (low, high) in (self.joint_limits or {}).items():
            if not (math.isfinite(low) and math.isfinite(high)) or not low < high:
                raise ValueError(
                    f"joint_limits[{name!r}] must be finite (low, high) with low < high, got ({low}, {high})"
                )
        if self.max_requested_jump is not None and (
            not math.isfinite(self.max_requested_jump) or self.max_requested_jump < 0
        ):
            raise ValueError(f"max_requested_jump must be finite and >= 0, got {self.max_requested_jump}")
        if self.max_tracking_error is not None and (
            not math.isfinite(self.max_tracking_error) or self.max_tracking_error < 0
        ):
            raise ValueError(f"max_tracking_error must be finite and >= 0, got {self.max_tracking_error}")
        if self.jump_steps < 1:
            raise ValueError(f"jump_steps must be >= 1, got {self.jump_steps}")
        if self.stall_steps < 1:
            raise ValueError(f"stall_steps must be >= 1, got {self.stall_steps}")
