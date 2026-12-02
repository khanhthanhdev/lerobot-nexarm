#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Hardware-free lifecycle and safety tests for NexArmFollower."""

from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("serial", reason="pyserial is required (install lerobot[hardware])")

from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError  # noqa: E402
from lerobot_robot_nexarm.motors.nexarm import JOINT_NAMES  # noqa: E402
from lerobot_robot_nexarm.nexarm_follower import NexArmFollower, NexArmFollowerConfig  # noqa: E402


def make_bus(positions: list[int] | None = None) -> MagicMock:
    bus = MagicMock(name="NexArmMotorsBus")
    bus.is_connected = False
    bus.read_positions.return_value = list(positions or [2048] * 6)
    bus.connect.side_effect = lambda: setattr(bus, "is_connected", True)
    bus.disconnect.side_effect = lambda: setattr(bus, "is_connected", False)
    return bus


@pytest.fixture
def follower(tmp_path):
    bus = make_bus()
    with (
        patch("lerobot_robot_nexarm.nexarm_follower.nexarm_follower.NexArmMotorsBus", return_value=bus),
        patch("lerobot_robot_nexarm.nexarm_follower.nexarm_follower.time.sleep"),
    ):
        config = NexArmFollowerConfig(port="/dev/null", id="test", calibration_dir=tmp_path)
        robot = NexArmFollower(config)
        yield robot, bus
        if robot.is_connected:
            robot.disconnect()


def connect(robot: NexArmFollower) -> None:
    robot.connect(calibrate=False)


def test_connect_configures_bridge_motion_and_torque(follower) -> None:
    robot, bus = follower
    connect(robot)

    assert robot.is_connected
    bus.connect.assert_called_once()
    bus.enter_lerobot_mode.assert_called_once()
    bus.write_motion_params.assert_called_once_with(acc=100, speed=2000)
    bus.set_torque.assert_called_once_with(True)


def test_camera_failure_at_connect_releases_the_bus(tmp_path) -> None:
    """A camera that fails to connect must not leave the bus open in LeRobot mode with disconnect() refusing."""
    bus = make_bus()
    good, bad = MagicMock(name="front", is_connected=False), MagicMock(name="wrist", is_connected=False)
    good.connect.side_effect = lambda: setattr(good, "is_connected", True)
    bad.connect.side_effect = OSError("camera not found")
    with (
        patch("lerobot_robot_nexarm.nexarm_follower.nexarm_follower.NexArmMotorsBus", return_value=bus),
        patch(
            "lerobot_robot_nexarm.nexarm_follower.nexarm_follower.make_cameras_from_configs",
            return_value={"front": good, "wrist": bad},
        ),
        patch("lerobot_robot_nexarm.nexarm_follower.nexarm_follower.time.sleep"),
    ):
        robot = NexArmFollower(NexArmFollowerConfig(port="/dev/null", id="test", calibration_dir=tmp_path))
        with pytest.raises(OSError, match="camera not found"):
            connect(robot)

    bus.exit_lerobot_mode.assert_called_once()
    bus.disconnect.assert_called_once()
    assert not bus.is_connected
    good.disconnect.assert_called_once()
    bus.set_torque.assert_not_called()


def test_connection_state_guards(follower) -> None:
    robot, _ = follower
    action = {f"{name}.pos": 2048.0 for name in JOINT_NAMES}

    with pytest.raises(DeviceNotConnectedError):
        robot.get_observation()
    with pytest.raises(DeviceNotConnectedError):
        robot.send_action(action)
    with pytest.raises(DeviceNotConnectedError):
        robot.disconnect()

    connect(robot)
    with pytest.raises(DeviceAlreadyConnectedError):
        connect(robot)


def test_observation_returns_float_joint_values(follower) -> None:
    robot, bus = follower
    bus.read_positions.return_value = [100, 200, 300, 400, 500, 600]
    connect(robot)

    observation = robot.get_observation()

    assert observation == {
        f"{name}.pos": float(position)
        for name, position in zip(JOINT_NAMES, [100, 200, 300, 400, 500, 600], strict=True)
    }


def test_observation_reuses_previous_values_for_corrupt_reads(follower) -> None:
    robot, bus = follower
    bus.read_positions.side_effect = [
        [100, 200, 300, 400, 500, 600],
        [100, 200, 300, 400, 500, 600],
        [0, 4095, 301, 401, 501, 601],
    ]
    connect(robot)

    observation = robot.get_observation()

    assert observation["shoulder_pan.pos"] == 100.0
    assert observation["shoulder_lift.pos"] == 200.0
    assert observation["elbow_flex.pos"] == 301.0


def test_connect_discards_garbage_reads_before_the_first_observation(follower) -> None:
    # The AT32 sometimes answers the first CMD 96 after connect with garbage; it must not become frame 0.
    robot, bus = follower
    real = [2856, 1591, 1630, 2212, 1740, 2784]
    bus.read_positions.side_effect = [
        [2, 0, 4095, 4095, 544, 4095],
        [828, 1591, 1630, 2212, 1740, 2784],
        real,
        real,
        real,
    ]
    connect(robot)

    observation = robot.get_observation()

    assert [observation[f"{name}.pos"] for name in JOINT_NAMES] == real


def test_send_action_clamps_rounds_and_returns_command(follower) -> None:
    robot, bus = follower
    connect(robot)
    bus.read_positions.reset_mock()
    values = [-100.0, 5000.0, 2048.7, 400.0, 500.0, 600.0]
    action = {f"{name}.pos": value for name, value in zip(JOINT_NAMES, values, strict=True)}

    result = robot.send_action(action)

    expected = [0, 4095, 2049, 400, 500, 600]
    bus.write_positions.assert_called_once_with(expected)
    assert result == {f"{name}.pos": float(value) for name, value in zip(JOINT_NAMES, expected, strict=True)}
    bus.read_positions.assert_not_called()


def action_of(values: list[float]) -> dict[str, float]:
    return {f"{name}.pos": value for name, value in zip(JOINT_NAMES, values, strict=True)}


def test_send_action_caps_each_move_and_clamps_to_joint_limits(follower) -> None:
    robot, bus = follower
    bus.read_positions.return_value = [2000, 1000, 2048, 2048, 2048, 1500]
    robot.config.max_relative_target = 100.0
    robot.config.joint_limits = {"elbow_flex": (1500.0, 2010.0), "gripper": (1195.0, 2833.0)}
    connect(robot)
    robot.get_observation()

    # Pan +1000 and lift -1000 are capped to 100 ticks in their own direction; elbow is clamped to its
    # limit first (2010, within the cap); the gripper's out-of-range target is clamped, then capped.
    first = robot.send_action(action_of([3000, 0, 2500, 2050, 2048, 4000]))
    assert list(first.values()) == [2100, 900, 2010, 2050, 2048, 1600]
    # Without a new observation the next step starts from the last command, so moves keep progressing.
    second = robot.send_action(action_of([3000, 0, 2500, 2050, 2048, 4000]))
    assert list(second.values()) == [2200, 800, 2010, 2050, 2048, 1700]
    # A new observation becomes the reference again: the arm has not moved, so neither does the goal.
    robot.get_observation()
    third = robot.send_action(action_of([3000, 0, 2500, 2050, 2048, 4000]))
    assert list(third.values()) == [2100, 900, 2010, 2050, 2048, 1600]


def test_erratic_actions_stop_the_arm_until_reconnect(follower) -> None:
    robot, bus = follower
    robot.config.max_requested_jump = 300.0
    robot.config.jump_steps = 3
    connect(robot)
    # A single large change (a new action chunk) and gripper toggles do not stop the arm.
    for values in ([2048] * 6, [2500, 2048, 2048, 2048, 2048, 2048], [2500, 2048, 2048, 2048, 2048, 1195]):
        robot.send_action(action_of(values))
    bus.write_positions.reset_mock()

    robot.send_action(action_of([2000, 2048, 2048, 2048, 2048, 1195]))
    robot.send_action(action_of([2500, 2048, 2048, 2048, 2048, 1195]))
    with pytest.raises(RuntimeError, match="safety stop"):
        robot.send_action(action_of([2000, 2048, 2048, 2048, 2048, 1195]))
    assert bus.write_positions.call_count == 2  # the tripping target is never sent
    with pytest.raises(RuntimeError, match="reconnect"):
        robot.send_action(action_of([2048] * 6))

    robot.disconnect()
    connect(robot)
    robot.send_action(action_of([2048] * 6))


def test_stalled_arm_stops_and_holds_where_it_is(follower) -> None:
    robot, bus = follower
    blocked = [2048, 2048, 2048, 2048, 2048, 2833]
    bus.read_positions.return_value = blocked
    robot.config.max_tracking_error = 200.0
    robot.config.stall_steps = 3
    connect(robot)
    # The gripper is 1000 ticks short of its target (holding an object): not a stall.
    for _ in range(4):
        robot.get_observation()
        robot.send_action(action_of([2048, 2048, 2048, 2048, 2048, 3833]))

    target = [2048, 2048, 2300, 2048, 2048, 2833]  # the elbow cannot get there
    robot.send_action(action_of(target))
    for _ in range(2):
        robot.get_observation()
        robot.send_action(action_of(target))
    robot.get_observation()
    bus.write_positions.reset_mock()
    with pytest.raises(RuntimeError, match="stalled servo"):
        robot.send_action(action_of(target))
    bus.write_positions.assert_called_once_with(blocked)


def test_non_finite_action_stops_without_sending(follower) -> None:
    robot, bus = follower
    connect(robot)

    with pytest.raises(RuntimeError, match="non-finite"):
        robot.send_action(action_of([2048, float("nan"), 2048, 2048, 2048, 2048]))
    bus.write_positions.assert_not_called()


def test_disconnect_holds_position_before_disabling_torque(follower) -> None:
    robot, bus = follower
    positions = [100, 200, 300, 400, 500, 600]
    bus.read_positions.return_value = positions
    connect(robot)
    bus.reset_mock()

    robot.disconnect()

    bus.read_positions.assert_called_once()
    bus.write_positions.assert_called_once_with(positions)
    bus.set_torque.assert_called_once_with(False)
    bus.exit_lerobot_mode.assert_called_once()
    bus.disconnect.assert_called_once()
    assert not robot.is_connected


def test_config_defaults() -> None:
    config = NexArmFollowerConfig(port="COM19")

    assert config.port == "COM19"
    assert config.baudrate == 1_000_000
    assert config.disable_torque_on_disconnect is True
    assert (config.motion_acc, config.motion_speed) == (100, 2000)
    assert config.idle_timeout_s == 20.0
    assert config.cameras == {}
    # Rollout safety guards are off unless asked for, so teleoperation and recording are unchanged.
    assert config.max_relative_target is None
    assert config.joint_limits is None
    assert config.max_requested_jump is None
    assert config.max_tracking_error is None


def test_idle_torque_protection(follower) -> None:
    robot, bus = follower
    robot.config.idle_timeout_s = 0.5
    connect(robot)
    bus.reset_mock()

    assert not robot._is_idle_relaxed

    # Simulate idle past timeout
    robot._last_action_time = robot._last_action_time - 1.0

    robot.get_observation()
    assert robot._is_idle_relaxed
    bus.set_torque.assert_called_with(False)

    bus.reset_mock()
    action = {f"{name}.pos": 2048.0 for name in JOINT_NAMES}
    robot.send_action(action)
    assert not robot._is_idle_relaxed
    bus.set_torque.assert_called_with(True)


def test_disconnect_sanitizes_corrupt_read_before_holding(follower) -> None:
    robot, bus = follower
    safe = [1500, 1600, 1700, 1800, 1900, 2000]
    bus.read_positions.return_value = safe
    connect(robot)
    bus.reset_mock()

    bus.read_positions.return_value = [0, 4095, 1701, 1801, 1901, 2001]
    robot.disconnect()

    bus.write_positions.assert_called_once_with([1500, 1600, 1701, 1801, 1901, 2001])


def test_configure_failure_at_connect_disables_torque_and_releases_resources(tmp_path) -> None:
    bus = make_bus()
    cam = MagicMock(name="front", is_connected=False)
    cam.connect.side_effect = lambda: setattr(cam, "is_connected", True)
    bus.read_positions.side_effect = TimeoutError("no reply")
    with (
        patch("lerobot_robot_nexarm.nexarm_follower.nexarm_follower.NexArmMotorsBus", return_value=bus),
        patch(
            "lerobot_robot_nexarm.nexarm_follower.nexarm_follower.make_cameras_from_configs",
            return_value={"front": cam},
        ),
        patch("lerobot_robot_nexarm.nexarm_follower.nexarm_follower.time.sleep"),
    ):
        robot = NexArmFollower(NexArmFollowerConfig(port="/dev/null", id="test", calibration_dir=tmp_path))
        with pytest.raises(TimeoutError, match="no reply"):
            connect(robot)

    cam.disconnect.assert_called_once()
    bus.set_torque.assert_any_call(False)
    bus.exit_lerobot_mode.assert_called_once()
    bus.disconnect.assert_called_once()


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"max_relative_target": -10.0},
        {"max_relative_target": float("nan")},
        {"max_relative_target": {"shoulder_pan": 0.0}},
        {"joint_limits": {"shoulder_pan": (float("nan"), 2000.0)}},
        {"max_requested_jump": -1.0},
        {"max_tracking_error": float("inf")},
        {"jump_steps": 0},
        {"stall_steps": 0},
        {"idle_timeout_s": -1.0},
    ],
)
def test_invalid_safety_config_raises(bad_kwargs) -> None:
    with pytest.raises(ValueError):
        NexArmFollowerConfig(port="/dev/null", **bad_kwargs)


def test_idle_wakeup_torque_failure_surfaces(follower) -> None:
    robot, bus = follower
    robot.config.idle_timeout_s = 0.5
    connect(robot)
    robot._last_action_time = robot._last_action_time - 1.0
    robot.get_observation()
    assert robot._is_idle_relaxed

    bus.set_torque.side_effect = OSError("serial write failed")
    bus.write_positions.reset_mock()
    with pytest.raises(OSError, match="serial write failed"):
        robot.send_action(action_of([2048] * 6))
    bus.write_positions.assert_not_called()
