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

"""NexArm serial motor bus driver.

NexArm uses a custom CommProtocol over USB serial at 1 Mbps.
Frame format: [0xFF][0xFF][ID][LEN][CMD][ARGS...][CHECKSUM]

The master ESP32 directly controls the HX-series bus servos (leader arm).
The slave ESP32 forwards commands through an AT32F421 co-processor (follower arm).

Supported commands:
    CMD 68  — Enter/exit LeRobot mode (follower: USB-to-AT32 bridge; leader: no debug text on USB)
    CMD 96  — Read 6 servo positions (reply: 12 bytes, 6 × int16 LE)
    CMD 97  — Write 6 servo positions (12 bytes, sync-write, no reply)
    CMD 98  — Enable/disable torque on all 6 servos
"""

from __future__ import annotations

import contextlib
import logging
import math
import struct
import threading
import time
from collections.abc import Sequence

import serial

logger = logging.getLogger(__name__)

SYSTEM_ID = 0xFF

CMD_LEROBOT_MODE = 68
CMD_READ_POS = 96
CMD_WRITE_POS = 97
CMD_TORQUE = 98
CMD_SET_MOTION_PARAMS = 56  # sets arm.move_acc only; NOT used by CMD_LR_WRITE_POS
CMD_SET_TORQUE_ALL = 61  # normal mode only: the ESP32 broadcasts a torque-enable write to every servo

# HX-30HM register layout (used by reg_write path, cmd=3)
SERVO_CMD_WRITE = 3
REG_TORQUE_ENABLE = 40
REG_ACC = 41  # acceleration (1 byte)
REG_GOAL_POS = 42  # goal position (2 bytes LE)
REG_GOAL_SPEED = 46  # goal speed    (2 bytes LE)

JOINT_COUNT = 6
JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

POSITION_MIN = 0
POSITION_MAX = 4095
POSITION_CENTER = 2048
# HX-30HM / HX-65HM servos map 4096 raw ticks onto one full 360° revolution.
TICKS_PER_REVOLUTION = 4096

# Follower gripper raw range: 1195 is fully open, 2833 is fully closed.
GRIPPER_OPEN_POS = 1195
GRIPPER_CLOSED_POS = 2833
GRIPPER_MID_POS = (GRIPPER_OPEN_POS + GRIPPER_CLOSED_POS) / 2


def raw_to_radians(raw_position: float) -> float:
    """Convert an arm-joint raw servo position to radians relative to the 2048 center."""
    return (float(raw_position) - POSITION_CENTER) * 2.0 * math.pi / TICKS_PER_REVOLUTION


def radians_to_raw(angle: float) -> float:
    """Inverse of :func:`raw_to_radians`."""
    return POSITION_CENTER + float(angle) * TICKS_PER_REVOLUTION / (2.0 * math.pi)


# Control, record and rollout rate of the real arms. The cameras capture faster (camera_config.CAMERA_FPS)
# and each step takes the newest frame: the wrist camera tops out at about 22.6 fps and the D435i colour
# stream has no 20 fps mode, so 20 Hz is the highest rate at which every step gets a fresh image from all three.
DEFAULT_FPS = 20

DEFAULT_BAUDRATE = 1_000_000
DEFAULT_TIMEOUT = 0.05
REPLY_TIMEOUT = 0.15


def build_frame(device_id: int, cmd: int, args: bytes = b"") -> bytes:
    length = len(args) + 2
    data_raw = bytes([device_id & 0xFF, length & 0xFF, cmd & 0xFF]) + args
    checksum = (~sum(data_raw)) & 0xFF
    return b"\xff\xff" + data_raw + bytes([checksum])


def parse_frame(data: bytes) -> tuple[int, int, bytes] | None:
    """Parse a CommProtocol frame. Returns (id, cmd, args) or None.

    Accepts both the correct full-range checksum and the short checksum of the
    vendor leader firmware, whose tx_packet_complete used rx_packet.elements.length
    instead of tx_packet.elements.length; the leader sketch in firmware/ sends the full one.
    """
    if len(data) < 6 or data[0] != 0xFF or data[1] != 0xFF:
        return None
    device_id = data[2]
    length = data[3]
    total = 4 + length
    if length < 2 or len(data) < total:  # a frame carries at least its command and checksum
        return None
    cmd = data[4]
    n = length - 2
    args = data[5 : 5 + n]
    checksum_byte = data[total - 1]
    expected_full = (~sum(data[2 : total - 1])) & 0xFF
    expected_short = (~sum(data[2:5])) & 0xFF
    if checksum_byte != expected_full and checksum_byte != expected_short:
        return None
    return (device_id, cmd, bytes(args))


def map_leader_to_follower(leader_pos: Sequence[int | float]) -> list[int]:
    """Map leader (master) raw positions to follower (slave) positions.

    ID2 (shoulder_lift): mirrored → 4096 - pos
    ID6 (gripper): remapped → 2833 + (pos - 2048) * 4, clamped to [1195, 2833]
    """
    result = []
    for idx, pos in enumerate(leader_pos):
        p = max(POSITION_MIN, min(POSITION_MAX, int(round(pos))))
        if idx == 1:
            p = 4096 - p
        elif idx == 5:
            p = GRIPPER_CLOSED_POS + (p - POSITION_CENTER) * 4
            p = max(GRIPPER_OPEN_POS, min(GRIPPER_CLOSED_POS, p))
        result.append(max(POSITION_MIN, min(POSITION_MAX, p)))
    return result


class NexArmMotorsBus:
    """Serial bus driver for NexArm 6-DOF robot arms.

    Handles USB serial communication at 1 Mbps with CommProtocol framing.
    Thread-safe — all serial I/O goes through a lock.
    """

    def __init__(
        self,
        port: str,
        baudrate: int = DEFAULT_BAUDRATE,
        timeout: float = DEFAULT_TIMEOUT,
    ):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self._serial: serial.Serial | None = None
        self._lock = threading.Lock()

    @property
    def is_connected(self) -> bool:
        return self._serial is not None and self._serial.is_open

    def connect(self) -> None:
        if self.is_connected:
            return
        self._serial = serial.Serial(
            port=self.port,
            baudrate=self.baudrate,
            timeout=self.timeout,
            write_timeout=self.timeout,
        )
        time.sleep(0.1)
        self._serial.reset_input_buffer()
        logger.info(f"NexArmMotorsBus connected on {self.port}")

    def disconnect(self) -> None:
        with self._lock:
            if self._serial is not None:
                with contextlib.suppress(Exception):
                    self._serial.close()
                self._serial = None
                logger.info(f"NexArmMotorsBus disconnected from {self.port}")

    def _send(
        self,
        frame: bytes,
        expect_reply: bool = True,
        reply_timeout: float = REPLY_TIMEOUT,
        expected_cmd: int | None = None,
    ) -> tuple[int, bytes] | None:
        with self._lock:
            if self._serial is None or not self._serial.is_open:
                raise ConnectionError("Serial port not open")
            self._serial.reset_input_buffer()
            self._serial.write(frame)
            if not expect_reply:
                return None
            return self._read_reply(reply_timeout, expected_cmd=expected_cmd)

    def _read_reply(
        self,
        timeout: float,
        expected_cmd: int | None = None,
    ) -> tuple[int, bytes] | None:
        assert self._serial is not None
        buf = bytearray()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            avail = self._serial.in_waiting
            if avail:
                buf.extend(self._serial.read(avail))
                while True:
                    result = self._try_parse(buf)
                    if result is None:
                        break
                    cmd, args = result
                    if expected_cmd is None or cmd == expected_cmd:
                        return (cmd, args)
            else:
                time.sleep(0.001)
        return None

    def _try_parse(self, buf: bytearray) -> tuple[int, bytes] | None:
        while len(buf) >= 6:
            idx = bytes(buf).find(b"\xff\xff")
            if idx < 0:
                if buf and buf[-1] == 0xFF:
                    del buf[:-1]
                else:
                    buf.clear()
                return None
            if idx > 0:
                del buf[:idx]
            if len(buf) < 4:
                return None
            if buf[2] == 0xFF and buf[3] == 0xFF:
                # A stray 0xFF before a SYSTEM_ID frame: read as the header, it would give length 255 and wait out
                # the reply timeout for 259 bytes. No frame is that long, so resync one byte later.
                del buf[:1]
                continue
            length = buf[3]
            total = 4 + length
            if len(buf) < total:
                return None
            parsed = parse_frame(bytes(buf[:total]))
            if parsed is not None:
                del buf[:total]
                return (parsed[1], parsed[2])
            else:
                del buf[:1]
        return None

    def read_positions(self, retries: int = 3) -> list[int]:
        """Read 6 servo positions via CMD 96.

        Retries on timeout to handle firmware debug prints that corrupt the stream.
        """
        for attempt in range(retries):
            frame = build_frame(SYSTEM_ID, CMD_READ_POS)
            result = self._send(frame, reply_timeout=REPLY_TIMEOUT, expected_cmd=CMD_READ_POS)
            if result is not None:
                cmd, args = result
                if cmd == CMD_READ_POS and len(args) >= JOINT_COUNT * 2:
                    return [
                        max(POSITION_MIN, min(POSITION_MAX, struct.unpack_from("<h", args, i * 2)[0]))
                        for i in range(JOINT_COUNT)
                    ]
            if attempt < retries - 1:
                time.sleep(0.005)
        raise TimeoutError(
            f"No position reply from NexArm on {self.port}. Check that the leader and follower ports are "
            "not swapped (USB numbering follows plug-in order), then press the controller's reset button "
            "or power-cycle the arm."
        )

    def write_positions(self, positions: list[int]) -> None:
        """Write 6 servo positions via CMD 97 (sync write, no reply)."""
        if len(positions) != JOINT_COUNT:
            raise ValueError(f"Expected {JOINT_COUNT} joint positions, got {len(positions)}")
        args = b""
        for p in positions:
            args += struct.pack("<h", max(POSITION_MIN, min(POSITION_MAX, int(p))))
        frame = build_frame(SYSTEM_ID, CMD_WRITE_POS, args)
        self._send(frame, expect_reply=False)

    def set_torque(self, enable: bool) -> None:
        """Enable/disable torque on all 6 servos."""
        frame = build_frame(SYSTEM_ID, CMD_TORQUE, bytes([1 if enable else 0]))
        self._send(frame, expect_reply=False)
        time.sleep(0.02)

    def release_torque_all(self) -> None:
        """Turn all servos' torque off with system CMD 61, as the vendor desktop app's "All off" does.

        Normal mode only: in bridge mode the ESP32 hands every frame to the AT32 instead.
        """
        self._send(build_frame(SYSTEM_ID, CMD_SET_TORQUE_ALL, b"\x00"), expect_reply=False)
        time.sleep(0.02)

    def release_torque_each(self, gap_s: float = 0.06) -> None:
        """Write torque-enable 0 to servos 1..6 one by one, as the vendor desktop app's calibration page does.

        Normal mode only, like :meth:`release_torque_all`.
        """
        for servo_id in range(1, JOINT_COUNT + 1):
            frame = build_frame(servo_id, SERVO_CMD_WRITE, bytes([REG_TORQUE_ENABLE, 0]))
            self._send(frame, expect_reply=False)
            time.sleep(gap_s)

    def enter_lerobot_mode(self) -> None:
        """Enter LeRobot mode (CMD 68): the follower bridges USB to the AT32, the leader stops its debug text."""
        frame = build_frame(SYSTEM_ID, CMD_LEROBOT_MODE, bytes([1]))
        self._send(frame, expect_reply=False)
        time.sleep(0.1)

    def exit_lerobot_mode(self) -> None:
        """Exit LeRobot mode (CMD 68). The vendor follower firmware ignores this in bridge mode and needs a restart."""
        frame = build_frame(SYSTEM_ID, CMD_LEROBOT_MODE, bytes([0]))
        self._send(frame, expect_reply=False)
        time.sleep(0.1)

    def write_motion_params(self, acc: int, speed: int = 0) -> None:
        """Send LeRobot-mode servo acceleration and speed (CMD 56).

        acc:   0-254, stored by the firmware as arm.move_acc.
        speed: 0-3400 raw units/s.

        CMD 97 position writes do not use either value: they reach the servos as raw sync writes with zero
        acceleration and speed. Real demos recorded at ``motion_speed=2000`` move wrist flex at about
        3050 ticks/s, so this call does not cap teleoperation speed.
        """
        acc = max(0, min(254, int(acc)))
        speed = max(0, min(3400, int(speed)))
        args = bytes([acc & 0xFF, speed & 0xFF, (speed >> 8) & 0xFF])
        frame = build_frame(SYSTEM_ID, CMD_SET_MOTION_PARAMS, args)
        self._send(frame, expect_reply=False)


def map_follower_to_leader(follower_pos: list[int | float]) -> list[int]:
    """Inverse of :func:`map_leader_to_follower`: where the leader must be for the follower to read ``follower_pos``.

    ID2 (shoulder_lift) is mirrored (4096 - pos). ID6 (gripper) inverts the x4 remap: the follower range
    [1195, 2833] lands on the leader range [1638, 2048]. Used to drive the leader arm to follow a policy.
    """
    result = []
    for idx, pos in enumerate(follower_pos):
        p = max(POSITION_MIN, min(POSITION_MAX, float(pos)))
        if idx == 1:
            p = 4096 - p
        elif idx == 5:
            p = max(GRIPPER_OPEN_POS, min(GRIPPER_CLOSED_POS, p))
            p = POSITION_CENTER + (p - GRIPPER_CLOSED_POS) / 4
        result.append(max(POSITION_MIN, min(POSITION_MAX, int(round(p)))))
    return result
