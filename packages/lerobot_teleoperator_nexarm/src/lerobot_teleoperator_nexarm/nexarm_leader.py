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

"""NexArm leader (master) teleoperator — LeRobot Teleoperator subclass.

Connects to the master ESP32 via USB serial. Reads servo positions via
CMD 96, maps them from leader space to follower space. The master runs
in torque-off mode so the operator can freely drag the arm.
"""

from __future__ import annotations

import contextlib
import logging
import math
from typing import Any

from lerobot.motors import MotorCalibration
from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot_robot_nexarm.motors import NexArmMotorsBus
from lerobot_robot_nexarm.motors.nexarm import (
    JOINT_NAMES,
    POSITION_CENTER,
    POSITION_MAX,
    POSITION_MIN,
    map_follower_to_leader,
    map_leader_to_follower,
)

from .config_nexarm_leader import NexArmLeaderConfig

logger = logging.getLogger(__name__)


class NexArmLeader(Teleoperator):
    config_class = NexArmLeaderConfig
    name = "nexarm_leader"
    _CORRUPT_MARGIN = 5

    def __init__(self, config: NexArmLeaderConfig):
        super().__init__(config)
        self.config = config
        self.bus = NexArmMotorsBus(port=config.port, baudrate=config.baudrate)
        self._prev_positions: list[int] | None = None

    @property
    def action_features(self) -> dict[str, type]:
        return {f"{name}.pos": float for name in JOINT_NAMES}

    @property
    def feedback_features(self) -> dict[str, type]:
        # The leader can be driven to a follower pose (CMD 97 with torque on, CMD 98), which is what
        # DAgger uses to hand control back and forth without a jerk.
        return {f"{name}.pos": float for name in JOINT_NAMES}

    @property
    def is_connected(self) -> bool:
        return self.bus.is_connected

    @property
    def is_calibrated(self) -> bool:
        return len(self.calibration) > 0 or self.calibration_fpath.is_file()

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        self.bus.connect()
        try:
            if calibrate and not self.is_calibrated:
                self.calibrate()
            elif self.calibration_fpath.is_file() and not self.calibration:
                self._load_calibration()

            self.configure()
        except Exception:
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
        # CMD 68 on the leader only silences its once-a-second [POS] debug text, which otherwise lands in
        # the CMD 96 replies; torque and the ESP-NOW broadcast are unchanged.
        self.bus.enter_lerobot_mode()
        self.bus.set_torque(False)
        self._prev_positions = None

    @check_if_not_connected
    def get_action(self) -> dict[str, float]:
        raw = self.bus.read_positions()
        leader_pos = list(raw)
        if self._prev_positions is not None:
            for i, name in enumerate(JOINT_NAMES):
                p = raw[i]
                if p <= self._CORRUPT_MARGIN or p >= POSITION_MAX - self._CORRUPT_MARGIN:
                    logger.warning(
                        "leader servo %s corrupt read %d — using previous value %d",
                        name,
                        p,
                        self._prev_positions[i],
                    )
                    leader_pos[i] = self._prev_positions[i]
        self._prev_positions = leader_pos
        follower_pos = map_leader_to_follower(leader_pos)
        if self.calibration:
            for i, name in enumerate(JOINT_NAMES):
                if name in self.calibration:
                    cal = self.calibration[name]
                    if cal.drive_mode == 1:
                        follower_pos[i] = 4096 - follower_pos[i]
                    offset = cal.homing_offset - POSITION_CENTER
                    follower_pos[i] = max(POSITION_MIN, min(POSITION_MAX, follower_pos[i] + offset))
        return {f"{name}.pos": float(follower_pos[i]) for i, name in enumerate(JOINT_NAMES)}

    @check_if_not_connected
    def send_feedback(self, feedback: dict[str, Any]) -> None:
        """Drive the leader arm to a follower-space pose (``<joint>.pos`` ticks). Needs torque enabled."""
        follower_pos = [float(feedback[f"{name}.pos"]) for name in JOINT_NAMES]
        if not all(math.isfinite(value) for value in follower_pos):
            raise ValueError(f"Non-finite feedback action: {follower_pos}")
        if self.calibration:
            for i, name in enumerate(JOINT_NAMES):
                if name in self.calibration:
                    cal = self.calibration[name]
                    follower_pos[i] -= cal.homing_offset - POSITION_CENTER
                    if cal.drive_mode == 1:
                        follower_pos[i] = 4096 - follower_pos[i]
        self.bus.write_positions(map_follower_to_leader(follower_pos))

    @check_if_not_connected
    def enable_torque(self) -> None:
        """Hold the arm (so it can follow send_feedback); the operator cannot move it by hand."""
        self.bus.set_torque(True)

    @check_if_not_connected
    def disable_torque(self) -> None:
        """Free the arm for the operator to drag."""
        self.bus.set_torque(False)

    @check_if_not_connected
    def disconnect(self) -> None:
        # A leader torqued for DAgger (enable_torque) would otherwise keep holding against the operator.
        with contextlib.suppress(Exception):
            self.bus.set_torque(False)
        with contextlib.suppress(Exception):
            self.bus.exit_lerobot_mode()
        self.bus.disconnect()
        logger.info(f"{self} disconnected.")
