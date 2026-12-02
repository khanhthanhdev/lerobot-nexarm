# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Hardware-free tests for NexArm gravity compensation."""

from __future__ import annotations

from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from lerobot_robot_nexarm.gravity_compensation import (
    ARM_JOINTS,
    Breakaway,
    GravityCompensator,
    JointGains,
    default_gains,
    estimate_joint_gains,
    pwm_mode,
)
from lerobot_robot_nexarm.motors import NexArmKinematicsDynamics
from lerobot_robot_nexarm.motors.mujoco_mapping import DEFAULT_JOINT_MAPPING_PATH, load_joint_mapping


def test_raw_frame_gravity_torques_hold_the_unpowered_sim_arm() -> None:
    """Torques reported in the servos' raw direction, mapped back through the joint signs, hold the arm still.

    The standard mapping flips elbow_flex and wrist_roll, so a sign mistake in either direction makes it fall.
    """
    kd = NexArmKinematicsDynamics(joint_mapping=load_joint_mapping(DEFAULT_JOINT_MAPPING_PATH))
    compensator = GravityCompensator(kd, default_gains())
    model, data = kd.model, mujoco.MjData(kd.model)
    model.actuator_gainprm[:] = 0  # servos off
    model.actuator_biasprm[:] = 0
    model.dof_frictionloss[:] = 0
    for name, addr in zip(ARM_JOINTS, kd.qpos_addrs, strict=True):
        data.qpos[addr] = kd.raw_to_control(name, 2048)
    start = data.qpos[kd.qpos_addrs].copy()

    for _ in range(int(0.5 / model.opt.timestep)):
        raw = [kd.control_to_raw(n, data.qpos[a]) for n, a in zip(ARM_JOINTS, kd.qpos_addrs, strict=True)]
        tau = compensator.gravity_torques([*raw, 2833])
        for name, dof in zip(ARM_JOINTS, kd.dof_addrs, strict=True):
            data.qfrc_applied[dof] = kd.joint_mapping.sign(name) * tau[name]
        mujoco.mj_step(model, data)

    assert np.degrees(np.abs(data.qpos[kd.qpos_addrs] - start)).max() < 0.1


def test_estimate_joint_gains_recovers_sign_gain_and_friction() -> None:
    # True joint: pwm_sign -1, 150 PWM/N·m, static friction 60 PWM, gravity 0.5 N·m -> holding duty u = 75.
    # It moves up once u > 135 (pwm -135) and down once u < 15 (pwm -15); both ramps start at pwm -85.
    up_ramp = Breakaway(pwm=-15, direction=-1)
    down_ramp = Breakaway(pwm=-135, direction=1)

    gains = estimate_joint_gains(up_ramp, down_ramp, gravity_nm=0.5, current=JointGains(pwm_per_nm=200))

    assert gains.pwm_sign == -1
    assert gains.pwm_per_nm == pytest.approx(150)
    assert gains.stiction_pwm == pytest.approx(60)
    assert gains.friction_pwm == pytest.approx(30)


def test_estimate_joint_gains_refuses_ramps_that_moved_the_same_way() -> None:
    with pytest.raises(ValueError, match="same way"):
        estimate_joint_gains(Breakaway(40, 1), Breakaway(-40, 1), gravity_nm=0.5, current=JointGains())


class FakeBus:
    """Elbow (servo 3) reads 500 ticks high in PWM mode, as an STS3215 drops its homing offset there."""

    def __init__(self) -> None:
        self.modes: dict[int, int] = {}
        self.goals: list[dict[int, int]] = []

    def read_positions(self) -> list[int]:
        positions = [2048, 2048, 2100, 2048, 2048, 2833]
        if self.modes.get(3) == 2:
            positions[2] += 500
        return positions

    def write_servo_modes(self, mode: int, servo_ids: list[int]) -> None:
        self.modes.update(dict.fromkeys(servo_ids, mode))

    def write_goal_positions(self, positions: dict[int, int]) -> None:
        assert self.modes.get(3) != 0 or not self.goals, "hold goal must be written before position mode"
        self.goals.append(dict(positions))

    def write_pwm(self, pwm: dict[int, float]) -> None:
        pass

    def write_torque_limits(self, limits: dict[int, int]) -> None:
        pass


def test_pwm_mode_corrects_the_frame_shift_and_holds_in_position_mode_on_error() -> None:
    bus = FakeBus()
    with (
        patch("lerobot_robot_nexarm.gravity_compensation.time.sleep"),
        pytest.raises(RuntimeError),
        pwm_mode(bus, ("elbow_flex",), {"elbow_flex": 0.0}, {"elbow_flex": 300}) as state,  # type: ignore[arg-type]
    ):
        assert state.to_position_frame(bus.read_positions())[2] == 2100
        raise RuntimeError("fault in the loop")

    assert bus.modes[3] == 0
    assert bus.goals and all(goal[3] == 2100 for goal in bus.goals)
