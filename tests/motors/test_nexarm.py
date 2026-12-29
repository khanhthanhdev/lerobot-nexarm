#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Hardware-free tests for the NexArm CommProtocol motor bus."""

import struct
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("serial", reason="pyserial is required (install lerobot[hardware])")

import serial  # noqa: E402

from lerobot_robot_nexarm.motors.nexarm import (  # noqa: E402
    CMD_LEROBOT_MODE,
    CMD_READ_POS,
    CMD_SET_MOTION_PARAMS,
    CMD_TORQUE,
    CMD_WRITE_POS,
    DEFAULT_BAUDRATE,
    JOINT_COUNT,
    JOINT_NAMES,
    POSITION_MAX,
    POSITION_MIN,
    SYSTEM_ID,
    NexArmMotorsBus,
    build_frame,
    encode_pwm,
    map_leader_to_follower,
    parse_frame,
)


def test_frame_round_trip_and_checksum() -> None:
    payload = bytes([1, 2, 3])
    frame = build_frame(SYSTEM_ID, CMD_TORQUE, payload)

    assert frame[:2] == b"\xff\xff"
    assert frame[3] == len(payload) + 2
    assert frame[-1] == (~sum(frame[2:-1])) & 0xFF
    assert parse_frame(frame) == (SYSTEM_ID, CMD_TORQUE, payload)


@pytest.mark.parametrize(
    "frame",
    [
        b"\xff\xff\x01",
        b"\x00\x00\xff\x02\x60\x9e",
        b"\xff\xff\xff\x00\x12\x34",  # length 0: its "checksum" is the length byte itself
        build_frame(SYSTEM_ID, CMD_READ_POS, bytes(12))[:-3],
    ],
)
def test_parse_frame_rejects_malformed_frames(frame: bytes) -> None:
    assert parse_frame(frame) is None


def test_parse_frame_rejects_bad_checksum() -> None:
    frame = bytearray(build_frame(SYSTEM_ID, CMD_READ_POS))
    frame[-1] ^= 0xFF
    assert parse_frame(bytes(frame)) is None


def test_parse_frame_accepts_firmware_short_checksum() -> None:
    args = bytes(range(JOINT_COUNT * 2))
    length = len(args) + 2
    data = bytes([SYSTEM_ID, length, CMD_READ_POS]) + args
    firmware_checksum = (~sum(data[:3])) & 0xFF

    assert parse_frame(b"\xff\xff" + data + bytes([firmware_checksum])) == (
        SYSTEM_ID,
        CMD_READ_POS,
        args,
    )


def test_leader_to_follower_mapping() -> None:
    result = map_leader_to_follower([100, 1000, 300, 400, 500, 2048])

    assert result == [100, 3096, 300, 400, 500, 2833]
    assert map_leader_to_follower([-100, 5000, 2048, 2048, 2048, 2500]) == [
        POSITION_MIN,
        1,
        2048,
        2048,
        2048,
        2833,
    ]


def test_constants_match_six_joint_protocol() -> None:
    assert JOINT_NAMES == (
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    )
    assert len(JOINT_NAMES) == JOINT_COUNT == 6
    assert (POSITION_MIN, POSITION_MAX) == (0, 4095)


def test_bus_connect_disconnect() -> None:
    mock_serial = MagicMock(is_open=True)
    with (
        patch("lerobot_robot_nexarm.motors.nexarm.serial.Serial", return_value=mock_serial) as serial_cls,
        patch("lerobot_robot_nexarm.motors.nexarm.time.sleep"),
    ):
        bus = NexArmMotorsBus("/dev/null")
        bus.connect()

        assert bus.is_connected
        serial_cls.assert_called_once_with(
            port="/dev/null",
            baudrate=DEFAULT_BAUDRATE,
            timeout=bus.timeout,
            write_timeout=bus.timeout,
        )

        bus.disconnect()

    assert not bus.is_connected
    mock_serial.close.assert_called_once()


def test_read_positions_decodes_and_clamps_reply() -> None:
    bus = NexArmMotorsBus("/dev/null")
    positions = [-100, 1024, 3072, 512, 5000, 2000]
    reply = b"".join(struct.pack("<h", position) for position in positions)

    with patch.object(bus, "_send", return_value=(CMD_READ_POS, reply)):
        assert bus.read_positions() == [0, 1024, 3072, 512, 4095, 2000]


def test_read_positions_retries_then_times_out() -> None:
    bus = NexArmMotorsBus("/dev/null")
    with (
        patch.object(bus, "_send", return_value=None) as send,
        patch("lerobot_robot_nexarm.motors.nexarm.time.sleep"),
        pytest.raises(TimeoutError, match="No position reply"),
    ):
        bus.read_positions(retries=3)

    assert send.call_count == 3


def _bus_with_reply(positions: list[int]) -> NexArmMotorsBus:
    """A bus whose port already holds the reply to a position read."""
    reply = build_frame(SYSTEM_ID, CMD_READ_POS, struct.pack("<6h", *positions))
    bus = NexArmMotorsBus("/dev/null")
    bus._serial = MagicMock(is_open=True, in_waiting=len(reply))
    bus._serial.read.return_value = reply
    return bus


def test_a_late_write_is_sent_again_and_a_blocked_port_still_fails() -> None:
    """pyserial raises "Write timeout" for bytes that left in time if the thread got to run again late."""
    bus = _bus_with_reply([2048] * 6)
    late = serial.SerialTimeoutException("Write timeout")
    bus._serial.write.side_effect = [late, None, late, None]
    bus.write_positions([2048] * 6)
    assert bus.read_positions() == [2048] * 6

    bus._serial.write.side_effect = late
    with pytest.raises(serial.SerialTimeoutException):
        bus.write_positions([2048] * 6)


def test_leaving_lerobot_mode_is_never_sent_twice() -> None:
    """The first CMD 68/0 leaves bridge mode; in normal mode a second one restarts the follower's ESP32."""
    bus = _bus_with_reply([2048] * 6)
    bus._serial.write.side_effect = serial.SerialTimeoutException("Write timeout")
    with pytest.raises(serial.SerialTimeoutException):
        bus.exit_lerobot_mode()
    bus._serial.write.assert_called_once()


def test_a_reply_that_came_in_time_is_read_by_a_thread_that_wakes_up_late() -> None:
    bus = _bus_with_reply([2000] * 6)
    with patch("lerobot_robot_nexarm.motors.nexarm.time.monotonic", side_effect=[0.0, 1.0]):
        assert bus.read_positions(retries=1) == [2000] * 6


def test_write_positions_clamps_and_encodes() -> None:
    bus = NexArmMotorsBus("/dev/null")
    with patch.object(bus, "_send") as send:
        bus.write_positions([-100, 5000, 100, 200, 300, 400])

    frame = send.call_args.args[0]
    assert send.call_args.kwargs == {"expect_reply": False}
    _, cmd, args = parse_frame(frame)  # type: ignore[misc]
    assert cmd == CMD_WRITE_POS
    assert list(struct.unpack("<6h", args)) == [0, 4095, 100, 200, 300, 400]


@pytest.mark.parametrize(
    ("method", "value", "command", "expected_args"),
    [
        ("set_torque", True, CMD_TORQUE, b"\x01"),
        ("set_torque", False, CMD_TORQUE, b"\x00"),
        ("enter_lerobot_mode", None, CMD_LEROBOT_MODE, b"\x01"),
        ("exit_lerobot_mode", None, CMD_LEROBOT_MODE, b"\x00"),
    ],
)
def test_control_commands(method: str, value: bool | None, command: int, expected_args: bytes) -> None:
    bus = NexArmMotorsBus("/dev/null")
    with patch.object(bus, "_send") as send, patch("lerobot_robot_nexarm.motors.nexarm.time.sleep"):
        if value is None:
            getattr(bus, method)()
        else:
            getattr(bus, method)(value)

    _, cmd, args = parse_frame(send.call_args.args[0])  # type: ignore[misc]
    assert (cmd, args) == (command, expected_args)
    assert send.call_args.kwargs["expect_reply"] is False


def test_torque_release_frames_match_the_vendor_desktop_app() -> None:
    """Byte-for-byte the frames the vendor desktop app sends for "All off" and per-servo torque off."""
    bus = NexArmMotorsBus("/dev/null")
    with patch.object(bus, "_send") as send, patch("lerobot_robot_nexarm.motors.nexarm.time.sleep"):
        bus.release_torque_all()
        bus.release_torque_each()

    frames = [c.args[0] for c in send.call_args_list]
    assert frames[0] == bytes.fromhex("FF FF FF 03 3D 00 C0")
    assert frames[4] == bytes.fromhex("FF FF 04 04 03 28 00 CC")
    assert [f[2] for f in frames[1:]] == [1, 2, 3, 4, 5, 6]
    assert all(c.kwargs == {"expect_reply": False} for c in send.call_args_list)


def test_write_pwm_is_one_raw_sync_write_with_sign_magnitude_duty() -> None:
    """Servo frame (ID 0xFE, sync-write 131) at register 44: -300 is 300 with direction bit 10 set (0x052C)."""
    bus = NexArmMotorsBus("/dev/null")
    with patch.object(bus, "_send") as send:
        bus.write_pwm({3: -300, 4: 120})

    assert send.call_args.args[0] == bytes.fromhex("FF FF FE 0A 83 2C 02 03 2C 05 04 78 00 96")
    assert send.call_args.kwargs == {"expect_reply": False}
    assert encode_pwm(-5000) == 1000 | 1024
    assert encode_pwm(-0.4) == 0


def test_write_motion_params_clamps_and_encodes() -> None:
    bus = NexArmMotorsBus("/dev/null")
    with patch.object(bus, "_send") as send:
        bus.write_motion_params(acc=999, speed=9999)

    _, cmd, args = parse_frame(send.call_args.args[0])  # type: ignore[misc]
    assert cmd == CMD_SET_MOTION_PARAMS
    assert args == bytes([254, 0x48, 0x0D])
    assert send.call_args.kwargs == {"expect_reply": False}


@pytest.mark.parametrize("stray", [b"\xff", b"\x00\xff", b"\xff\xff"])
def test_try_parse_skips_stray_0xff_before_a_frame(stray: bytes) -> None:
    """Stray 0xFF bytes before a reply must not read as a 255-byte length and stall until the reply timeout."""
    reply = bytes(range(JOINT_COUNT * 2))
    buf = bytearray(stray + build_frame(SYSTEM_ID, CMD_READ_POS, reply))
    assert NexArmMotorsBus("/dev/null")._try_parse(buf) == (CMD_READ_POS, reply)
    assert buf == bytearray()


def test_read_requires_connection() -> None:
    bus = NexArmMotorsBus("/dev/null")
    with pytest.raises(ConnectionError, match="Serial port not open"):
        bus.read_positions(retries=1)


def test_try_parse_preserves_split_header_and_resyncs_on_stray_ff() -> None:
    bus = NexArmMotorsBus("/dev/null")
    reply = bytes(range(JOINT_COUNT * 2))
    frame = build_frame(SYSTEM_ID, CMD_READ_POS, reply)

    # First read ends with the first 0xFF of the header; it must survive into the next read.
    buf = bytearray(b"\x01\x02\x03\x04\x05\xff")
    assert bus._try_parse(buf) is None
    assert buf == bytearray(b"\xff")
    buf.extend(frame[1:])
    assert bus._try_parse(buf) == (CMD_READ_POS, reply)

    # A stray 0xFF before a non-SYSTEM_ID frame with a bad first parse must resync by 1 byte, not 2.
    non_system_frame = build_frame(0x01, CMD_READ_POS, reply)
    buf2 = bytearray(b"\xff" + non_system_frame)
    assert bus._try_parse(buf2) == (CMD_READ_POS, reply)
    assert buf2 == bytearray()


def test_write_positions_validates_joint_count() -> None:
    bus = NexArmMotorsBus("/dev/null")
    with pytest.raises(ValueError, match="Expected 6 joint positions"):
        bus.write_positions([2048, 2048])


def test_bus_disconnect_and_send_are_serialized() -> None:
    import threading

    bus = NexArmMotorsBus("/dev/null")
    entered = threading.Event()
    release = threading.Event()
    mock_serial = MagicMock(is_open=True)

    def slow_write(_frame: bytes) -> None:
        entered.set()
        release.wait(timeout=2.0)

    mock_serial.write.side_effect = slow_write
    bus._serial = mock_serial

    t = threading.Thread(target=bus.write_positions, args=([2048] * 6,))
    t.start()
    assert entered.wait(timeout=2.0)

    done_disconnect = threading.Event()

    def do_disconnect() -> None:
        bus.disconnect()
        done_disconnect.set()

    td = threading.Thread(target=do_disconnect)
    td.start()
    # disconnect() must wait for the in-flight _send() lock rather than clearing _serial mid-write
    assert not done_disconnect.wait(timeout=0.05)
    release.set()
    t.join(timeout=2.0)
    td.join(timeout=2.0)
    assert not bus.is_connected
