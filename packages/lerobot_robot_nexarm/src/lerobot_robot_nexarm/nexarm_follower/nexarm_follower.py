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

"""NexArm follower (slave) robot — LeRobot Robot subclass.

Connects to the slave ESP32 via USB serial. Uses CMD 68 to enter bridge
mode, then CMD 96/97/98 through the AT32 co-processor to read/write
6-DOF servo positions.
"""

from __future__ import annotations

import contextlib
import logging
import math
import time
from functools import cached_property
from typing import NoReturn

from lerobot.cameras import make_cameras_from_configs
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.motors import MotorCalibration
from lerobot.robots.robot import Robot
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot_robot_nexarm.motors import NexArmMotorsBus
from lerobot_robot_nexarm.motors.nexarm import JOINT_NAMES, POSITION_CENTER, POSITION_MAX, POSITION_MIN

from .config_nexarm_follower import NexArmFollowerConfig

logger = logging.getLogger(__name__)


class NexArmFollower(Robot):
    """
    NexArm 6-DOF desktop robot arm (follower/slave).

    The follower connects to a slave ESP32 via USB serial at 1 Mbps. The ESP32
    forwards commands through an AT32F421 co-processor to HX-series serial bus
    servos. CMD 68 enters LeRobot bridge mode for direct servo access via
    CMD 96 (read positions) and CMD 97 (write positions).
    """

    config_class = NexArmFollowerConfig
    name = "nexarm_follower"

    def __init__(self, config: NexArmFollowerConfig):
        super().__init__(config)
        self.config = config
        self.bus = NexArmMotorsBus(port=config.port, baudrate=config.baudrate)
        self.cameras = make_cameras_from_configs(config.cameras)
        self._last_action_time: float = time.monotonic()
        self._is_idle_relaxed: bool = False
        self._torque_enabled: bool = False
        self._prev_positions: list[int] | None = None
        self._fault: str | None = None
        self._reference: list[float] = [float(POSITION_CENTER)] * len(JOINT_NAMES)
        self._last_goal: list[int] | None = None
        self._last_requested: list[float] | None = None
        self._jump_count: int = 0
        self._stall_count: int = 0
        self._tracking_error: int = 0
        self._clipping: bool = False

    @property
    def _motors_ft(self) -> dict[str, type]:
        return {f"{name}.pos": float for name in JOINT_NAMES}

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3) for cam in self.cameras
        }

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    @property
    def is_connected(self) -> bool:
        return self.bus.is_connected and all(cam.is_connected for cam in self.cameras.values())

    @property
    def is_calibrated(self) -> bool:
        return len(self.calibration) > 0 or self.calibration_fpath.is_file()

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        self.bus.connect()
        try:
            self.bus.enter_lerobot_mode()

            if calibrate and not self.is_calibrated:
                self.calibrate()
            elif self.calibration_fpath.is_file() and not self.calibration:
                self._load_calibration()

            for cam in self.cameras.values():
                cam.connect()

            self.configure()
        except Exception:
            # is_connected stays False while setup is incomplete, so disconnect() would refuse: undo here.
            for cam in self.cameras.values():
                with contextlib.suppress(Exception):
                    if cam.is_connected:
                        cam.disconnect()
            if self._torque_enabled:
                with contextlib.suppress(Exception):
                    self.bus.set_torque(False)
                self._torque_enabled = False
            with contextlib.suppress(Exception):
                self.bus.exit_lerobot_mode()
            self.bus.disconnect()
            raise

        logger.info(f"{self} connected.")

    def calibrate(self) -> None:
        for i, name in enumerate(JOINT_NAMES):
            self.calibration[name] = MotorCalibration(
                id=i + 1,
                drive_mode=0,
                homing_offset=POSITION_CENTER,
                range_min=POSITION_MIN,
                range_max=POSITION_MAX,
            )
        self._save_calibration()
        logger.info(f"Calibration saved to {self.calibration_fpath}")

    def configure(self) -> None:
        self._torque_enabled = False
        self.bus.write_motion_params(acc=self.config.motion_acc, speed=self.config.motion_speed)
        self.bus.set_torque(True)
        self._torque_enabled = True
        self._last_action_time = time.monotonic()
        self._is_idle_relaxed = False
        # After this setup the AT32 answers the first CMD 96 or so with garbage (e.g. shoulder_pan 2 or 828)
        # in about a quarter of connects, and it became frame 0 of the first episode. Read until two
        # consecutive readings agree, so the first observation is real and has a previous value to check against.
        prev = self.bus.read_positions()
        positions = prev
        for _ in range(5):
            positions = self.bus.read_positions()
            if max(abs(a - b) for a, b in zip(positions, prev, strict=True)) <= self._MAX_SETTLE_DELTA:
                break
            prev = positions
        self._prev_positions = positions
        # Rollout safety state (see the guards in NexArmFollowerConfig); reconnecting clears a safety stop.
        self._fault = None
        self._reference = [float(p) for p in positions]  # newest observed or commanded pose
        self._last_goal = None
        self._last_requested = None
        self._jump_count = 0
        self._stall_count = 0
        self._tracking_error = 0
        self._clipping = False

    # Velocity watchdog: warn when a joint jumps more than this per tick.
    _MAX_POS_DELTA = 300
    # Two settle reads at connect agree when no joint differs by more than this.
    _MAX_SETTLE_DELTA = 20

    # Positions suspiciously close to 0 or 4095 are treated as corrupt reads.
    # The firmware occasionally returns these on a dropped/corrupted packet.
    _CORRUPT_MARGIN = 5

    def _sanitize_positions(self, raw: list[int], prev: list[int] | None) -> list[int]:
        """Replace corrupt edge reads (<=margin or >=4095-margin) with ``prev`` when available."""
        positions = list(raw)
        for i, name in enumerate(JOINT_NAMES):
            p = raw[i]
            is_corrupt = p <= self._CORRUPT_MARGIN or p >= POSITION_MAX - self._CORRUPT_MARGIN
            if is_corrupt and prev is not None:
                logger.warning(
                    "servo %s corrupt read %d — using previous value %d",
                    name,
                    p,
                    prev[i],
                )
                positions[i] = prev[i]
            elif prev is not None:
                delta = abs(p - prev[i])
                if delta > self._MAX_POS_DELTA:
                    logger.warning(
                        "servo %s jumped %d raw units (prev=%d now=%d) - possible slip or lost packet",
                        name,
                        delta,
                        prev[i],
                        p,
                    )
        return positions

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        start = time.perf_counter()
        raw = self.bus.read_positions()
        dt_ms = (time.perf_counter() - start) * 1e3

        prev = self._prev_positions
        positions = self._sanitize_positions(raw, prev)

        logger.debug(
            "servo_pos [%s]  read=%.1fms",
            " ".join(f"{name}={positions[i]}" for i, name in enumerate(JOINT_NAMES)),
            dt_ms,
        )

        self._prev_positions = positions
        self._reference = [float(p) for p in positions]
        if (
            self.config.max_tracking_error is not None
            and self._last_goal is not None
            and not self._is_idle_relaxed
        ):
            # Arm joints only: a gripper holding an object stays short of its target.
            self._tracking_error = max(
                abs(p - g) for p, g in zip(positions[:-1], self._last_goal[:-1], strict=True)
            )
            stalled = self._tracking_error > self.config.max_tracking_error
            self._stall_count = self._stall_count + 1 if stalled else 0
        obs_dict: RobotObservation = {
            f"{name}.pos": float(positions[i]) for i, name in enumerate(JOINT_NAMES)
        }

        for cam_key, cam in self.cameras.items():
            start = time.perf_counter()
            obs_dict[cam_key] = cam.read_latest()
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read {cam_key}: {dt_ms:.1f}ms")

        # Auto-relax idle protection: cut holding torque if no action received within idle_timeout_s
        if (
            self.config.idle_timeout_s > 0
            and not self._is_idle_relaxed
            and (time.monotonic() - self._last_action_time) > self.config.idle_timeout_s
        ):
            logger.info(
                "NexArm follower idle for >%.1fs — disabling torque to prevent servo overheating.",
                self.config.idle_timeout_s,
            )
            with contextlib.suppress(Exception):
                self.bus.set_torque(False)
                self._torque_enabled = False
                self._is_idle_relaxed = True

        return obs_dict

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        """Command arm to move to a target joint configuration.

        The safety guards in the config clip the target or stop the arm; a stop raises ``RuntimeError``
        and refuses every later command until the follower reconnects.

        Args:
            action (RobotAction): The goal positions for the motors.

        Returns:
            RobotAction: The action sent to the motors, after clipping.
        """
        if self._fault is not None:
            raise RuntimeError(f"NexArm safety stop ({self._fault}); reconnect the follower to resume")
        requested = [float(action[f"{name}.pos"]) for name in JOINT_NAMES]
        if not all(math.isfinite(value) for value in requested):
            # Stop sending: the servos keep holding the last finite target.
            self._safety_stop(f"non-finite action {requested}")
        self._check_erratic_actions(requested)
        if self._stall_count >= self.config.stall_steps:
            self._safety_stop(
                f"an arm joint stayed {self._tracking_error:.0f} ticks from its target for "
                f"{self._stall_count} observations (collision or stalled servo)",
                hold=self._prev_positions,
            )

        goal = self._safe_goal(requested)

        self._last_action_time = time.monotonic()
        if self._is_idle_relaxed:
            logger.info("NexArm follower received new action — re-enabling servo torque.")
            self.bus.set_torque(True)
            self._torque_enabled = True
            self._is_idle_relaxed = False

        self.bus.write_positions(goal)
        self._last_goal = goal
        self._reference = [float(g) for g in goal]
        return {f"{name}.pos": float(goal[i]) for i, name in enumerate(JOINT_NAMES)}

    def _safe_goal(self, requested: list[float]) -> list[int]:
        """Clamp to the joint limits, then clip each joint's move from the reference pose."""
        cap = self.config.max_relative_target
        limits = self.config.joint_limits or {}
        goal = []
        clipped = []
        for i, name in enumerate(JOINT_NAMES):
            low, high = limits.get(name, (POSITION_MIN, POSITION_MAX))
            target = min(max(requested[i], low), high)
            max_step = cap.get(name) if isinstance(cap, dict) else cap
            if max_step is not None:
                ref = self._reference[i]
                step = min(max(target - ref, -max_step), max_step)
                if ref + step != target:
                    clipped.append(name)
                target = ref + step
            goal.append(max(POSITION_MIN, min(POSITION_MAX, int(round(target)))))
        if clipped and not self._clipping:
            logger.warning("Targets exceed max_relative_target on %s; moving there in capped steps", clipped)
        self._clipping = bool(clipped)
        return goal

    def _check_erratic_actions(self, requested: list[float]) -> None:
        """Stop after ``jump_steps`` consecutive large changes of an arm joint's requested target."""
        previous, self._last_requested = self._last_requested, requested
        if self.config.max_requested_jump is None or previous is None:
            return
        jump = max(abs(a - b) for a, b in zip(requested[:-1], previous[:-1], strict=True))
        self._jump_count = self._jump_count + 1 if jump > self.config.max_requested_jump else 0
        if self._jump_count >= self.config.jump_steps:
            self._safety_stop(
                f"requested arm targets jumped by more than {self.config.max_requested_jump:.0f} ticks "
                f"{self._jump_count} commands in a row (last jump {jump:.0f})"
            )

    def _safety_stop(self, reason: str, hold: list[int] | None = None) -> NoReturn:
        """Latch a safety stop, optionally command ``hold`` so the servos stop pushing, and raise."""
        self._fault = reason
        logger.error("NexArm safety stop: %s", reason)
        if hold is not None:
            with contextlib.suppress(Exception):
                self.bus.write_positions(list(hold))
        raise RuntimeError(f"NexArm safety stop: {reason}")

    def _safe_disconnect_hold_positions(self, raw: list[int]) -> list[int] | None:
        """Validate a disconnect read so a corrupt packet cannot slam the arm before torque-off."""
        prev = self._prev_positions
        if prev is None:
            if any(p <= self._CORRUPT_MARGIN or p >= POSITION_MAX - self._CORRUPT_MARGIN for p in raw):
                return None
            return list(raw)
        positions = self._sanitize_positions(raw, prev)
        if any(abs(p - old) > self._MAX_POS_DELTA for p, old in zip(positions, prev, strict=True)):
            logger.warning(
                "Disconnect position read jumped beyond %d ticks; holding last known safe pose",
                self._MAX_POS_DELTA,
            )
            return list(prev)
        return positions

    @check_if_not_connected
    def disconnect(self) -> None:
        for cam in self.cameras.values():
            with contextlib.suppress(Exception):
                cam.disconnect()

        if self.config.disable_torque_on_disconnect:
            with contextlib.suppress(Exception):
                # Hold current position briefly before killing torque.
                # Without this the servos lose power mid-air and drop.
                try:
                    raw = self.bus.read_positions()
                    hold = self._safe_disconnect_hold_positions(raw)
                    if hold is not None:
                        self.bus.write_positions(hold)
                        time.sleep(0.4)
                except Exception:
                    logger.debug("Failed to hold NexArm position before torque-off.", exc_info=True)

                self.bus.set_torque(False)
                self._torque_enabled = False

        with contextlib.suppress(Exception):
            self.bus.exit_lerobot_mode()

        self.bus.disconnect()
        self._torque_enabled = False
        logger.info(f"{self} disconnected.")
