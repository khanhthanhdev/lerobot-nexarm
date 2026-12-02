# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

"""Gravity compensation for the NexArm follower: move the arm by hand and it stays where you leave it.

A port of PrinceP/xlerobot-gravity-compensation (SO-101, Feetech STS3215) to the NexArm. The HX servos have
no torque mode but share the STS register map, including the open-loop PWM mode (register 33 = 2, duty in
register 44), so the duty is the torque command: at low speed torque is roughly duty x stall torque. Each
cycle reads the joints (CMD 96), computes the gravity torque g(q) of the MuJoCo model, and writes

    pwm = pwm_sign * (scale * pwm_per_nm * tau_g + friction_pwm * tanh(v / friction_vel) + viscous_pwm * v)

plus a virtual wall near each end of the joint range, capped at ``max_pwm``. ``tau_g`` is about the servo's
raw direction: the model's torque times the joint mapping's sign. The gripper stays in position mode.

The PWM and mode registers are reached with raw servo frames, which the follower forwards in bridge mode from
firmware 1.0.3 (``firmware/README.md``). Every exit, fault and Ctrl+C writes the present position as the goal and
switches back to position mode, so the arm holds instead of dropping. Gears give high static friction, so the
arm feels lighter rather than weightless. ``identify`` measures each joint's PWM sign, gain and friction.

    lerobot-nexarm-gravcomp probe --port /dev/ttyUSB1                       # read-only: angles and torques
    lerobot-nexarm-gravcomp identify --port /dev/ttyUSB1 --joint elbow_flex  # one joint, about a degree
    lerobot-nexarm-gravcomp run --port /dev/ttyUSB1 --scale 0.5
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import signal
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
from lerobot_robot_nexarm.motors.kinematics_dynamics import NexArmKinematicsDynamics
from lerobot_robot_nexarm.motors.mujoco_mapping import DEFAULT_JOINT_MAPPING_PATH, load_joint_mapping
from lerobot_robot_nexarm.motors.nexarm import (
    DEFAULT_BAUDRATE,
    JOINT_NAMES,
    PWM_MAX,
    SERVO_MODE_OPEN_LOOP,
    SERVO_MODE_POSITION,
    TICKS_PER_REVOLUTION,
    NexArmMotorsBus,
)

logger = logging.getLogger(__name__)

ARM_JOINTS = JOINT_NAMES[:-1]
SERVO_IDS = {name: index + 1 for index, name in enumerate(JOINT_NAMES)}
RAD_PER_TICK = 2.0 * math.pi / TICKS_PER_REVOLUTION
DEG_PER_TICK = 360.0 / TICKS_PER_REVOLUTION

DEFAULT_GAINS_PATH = HF_LEROBOT_CALIBRATION / "robots" / "nexarm_follower" / "gravity_compensation.json"
MIN_FIRMWARE = (1, 0, 3)

# Stall torques of the follower's servos (hardware/README.md). The default gain is half of full duty over
# stall torque, as the SO-101 port measured on its STS3215s (170 against the datasheet's 340 PWM per N·m).
STALL_TORQUE_NM = {
    "shoulder_pan": 2.94,
    "shoulder_lift": 6.37,
    "elbow_flex": 2.94,
    "wrist_flex": 2.94,
    "wrist_roll": 1.18,
}
DEFAULT_MAX_PWM = {
    "shoulder_pan": 200,
    "shoulder_lift": 400,
    "elbow_flex": 350,
    "wrist_flex": 250,
    "wrist_roll": 150,
}

# A reading that moves more than this across the switch to PWM mode is a change of frame, not motion: the
# STS3215 drops its homing offset from Present_Position in PWM mode. In the ~10 ms between the two readings
# a joint at the 4 rad/s speed limit moves 26 ticks.
FRAME_SHIFT_TICKS = 40
# After switching back to position mode, a fresh reading replaces the hold goal only if it agrees this well.
HOLD_AGREE_TICKS = 60
# identify computes the gain only where the model's gravity torque on the joint is at least this.
MIN_IDENTIFY_LOAD_NM = 0.15


@dataclass
class JointGains:
    """Per-joint conversion from N·m to PWM duty (-1000..1000)."""

    # +1 when positive PWM increases the raw position. None until `identify` measures it; `run` refuses without.
    pwm_sign: int | None = None
    pwm_per_nm: float = 170.0
    # Coulomb (along the velocity) and viscous (per rad/s) feedforward. Start at half the static friction:
    # the full value makes a joint creep on its own.
    friction_pwm: float = 0.0
    viscous_pwm: float = 0.0
    max_pwm: float = 250.0
    # Measured break-away friction, for reference.
    stiction_pwm: float | None = None


def default_gains() -> dict[str, JointGains]:
    return {
        name: JointGains(
            pwm_per_nm=round(0.5 * PWM_MAX / STALL_TORQUE_NM[name], 1), max_pwm=DEFAULT_MAX_PWM[name]
        )
        for name in ARM_JOINTS
    }


def load_gains(path: Path | str) -> dict[str, JointGains]:
    """The defaults, updated by the per-joint entries of the JSON at ``path`` if it exists."""
    gains = default_gains()
    path = Path(path)
    if path.is_file():
        for name, values in json.loads(path.read_text(encoding="utf-8"))["joints"].items():
            gains[name] = replace(gains[name], **values)
    return gains


def save_gains(path: Path | str, gains: Mapping[str, JointGains]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"joints": {name: asdict(joint) for name, joint in gains.items()}}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


@dataclass
class SafetyLimits:
    max_speed_radps: float = 4.0  # faster for `bad_readings` cycles in a row -> hold
    limit_margin_deg: float = 6.0  # virtual wall this far inside the model's joint range
    wall_pwm_per_deg: float = 25.0
    fault_margin_deg: float = 5.0  # this far outside the joint range -> hold
    bad_readings: int = (
        3  # consecutive overspeed or failed readings before holding (one corrupt reply is not)
    )


@dataclass
class GravityCompensator:
    """Pure part of the controller: positions and velocities in, PWM per joint out. No I/O."""

    model: NexArmKinematicsDynamics
    gains: Mapping[str, JointGains]
    joints: Sequence[str] = ARM_JOINTS
    scale: float = 1.0
    friction_vel_radps: float = 0.2
    safety: SafetyLimits = field(default_factory=SafetyLimits)

    def __post_init__(self) -> None:
        unknown = set(self.joints) - set(ARM_JOINTS)
        if unknown:
            raise ValueError(f"Unknown arm joints {sorted(unknown)}; use {list(ARM_JOINTS)}")
        self.raw_limits = {name: self.model.raw_range(name) for name in ARM_JOINTS}

    def gravity_torques(self, positions: Sequence[float]) -> dict[str, float]:
        """Torque (N·m) each servo must apply in its raw-increasing direction to hold the arm at ``positions``."""
        tau = self.model.gravity_compensation_torques(
            {f"{name}.pos": float(p) for name, p in zip(JOINT_NAMES, positions, strict=True)}
        )
        return {name: self.model.joint_mapping.sign(name) * tau[name] for name in ARM_JOINTS}

    def command(
        self,
        positions: Sequence[float],
        velocities: Mapping[str, float],
        gravity_fraction: float = 1.0,
        friction_fraction: float = 1.0,
    ) -> dict[str, float]:
        """PWM per compensated joint. ``positions``: all six raw; ``velocities``: rad/s in the raw direction."""
        tau = self.gravity_torques(positions)
        margin = self.safety.limit_margin_deg / DEG_PER_TICK
        wall = self.safety.wall_pwm_per_deg * DEG_PER_TICK
        pwm = {}
        for name in self.joints:
            gains = self.gains[name]
            if gains.pwm_sign is None:
                raise ValueError(
                    f"{name} has no pwm_sign; run `lerobot-nexarm-gravcomp identify --joint {name}`"
                )
            raw = float(positions[JOINT_NAMES.index(name)])
            v = velocities.get(name, 0.0)
            u = gravity_fraction * self.scale * gains.pwm_per_nm * tau[name]
            u += friction_fraction * (
                gains.friction_pwm * math.tanh(v / self.friction_vel_radps) + gains.viscous_pwm * v
            )
            low, high = self.raw_limits[name]
            u += wall * max(0.0, low + margin - raw) - wall * max(0.0, raw - (high - margin))
            pwm[name] = max(-gains.max_pwm, min(gains.max_pwm, gains.pwm_sign * u))
        return pwm

    def range_fault(self, positions: Sequence[float]) -> str | None:
        margin = self.safety.fault_margin_deg / DEG_PER_TICK
        for name in self.joints:
            raw = positions[JOINT_NAMES.index(name)]
            low, high = self.raw_limits[name]
            if not low - margin <= raw <= high + margin:
                return f"{name} at raw {raw:.0f} is outside its range [{low:.0f}, {high:.0f}]"
        return None


@dataclass
class PwmModeState:
    """Joints in PWM mode, the frame shift of their readings, and where they hold on exit (position frame)."""

    joints: tuple[str, ...]
    shift: dict[str, int]
    hold_target: list[float]

    def to_position_frame(self, raw: Sequence[int]) -> list[float]:
        return [float(p) - self.shift.get(name, 0) for name, p in zip(JOINT_NAMES, raw, strict=True)]


@contextmanager
def _defer_termination_signals() -> Iterator[None]:
    """Ignore SIGINT/SIGTERM while switching servos back to position mode so teardown cannot be cut short."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    signals = [signal.SIGINT]
    if hasattr(signal, "SIGTERM"):
        signals.append(signal.SIGTERM)
    previous = {sig: signal.getsignal(sig) for sig in signals}
    for sig in signals:
        signal.signal(sig, signal.SIG_IGN)
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextmanager
def _sigterm_to_exit() -> Iterator[None]:
    """Turn SIGTERM into SystemExit while servos are in PWM mode so ``finally`` still holds the arm."""
    if not hasattr(signal, "SIGTERM") or threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.getsignal(signal.SIGTERM)

    def _handle_sigterm(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


@contextmanager
def pwm_mode(
    bus: NexArmMotorsBus,
    joints: Sequence[str],
    initial_pwm: Mapping[str, float],
    max_pwm: Mapping[str, float],
) -> Iterator[PwmModeState]:
    """Switch ``joints`` to open-loop PWM mode with torque on, and always back to position mode, holding.

    The duty is written before the mode flips, so the joint never runs at zero duty. On exit the hold goal is
    written in the position-mode frame before the mode flips back, then rewritten from a fresh position-mode
    reading if that agrees with it.
    """
    start = bus.read_positions()
    state = PwmModeState(tuple(joints), shift={}, hold_target=[float(p) for p in start])
    ids = [SERVO_IDS[name] for name in joints]
    with _sigterm_to_exit():
        try:
            bus.write_torque_limits({SERVO_IDS[name]: max_pwm[name] for name in joints})
            bus.write_pwm({SERVO_IDS[name]: initial_pwm[name] for name in joints})
            bus.write_servo_modes(SERVO_MODE_OPEN_LOOP, ids)
            after = bus.read_positions()
            for name in joints:
                index = JOINT_NAMES.index(name)
                jump = after[index] - start[index]
                if abs(jump) > FRAME_SHIFT_TICKS:
                    logger.warning(
                        "%s reads %+d ticks in PWM mode; correcting for the shifted frame", name, jump
                    )
                    state.shift[name] = jump
            yield state
        finally:
            _hold(bus, state)


def _hold(bus: NexArmMotorsBus, state: PwmModeState) -> None:
    ids = [SERVO_IDS[name] for name in state.joints]
    goal = {SERVO_IDS[name]: round(state.hold_target[JOINT_NAMES.index(name)]) for name in state.joints}
    # Defer SIGINT/SIGTERM (e.g. a second Ctrl+C forwarded by uv) so the mode switch always finishes.
    with _defer_termination_signals():
        # Each step runs even if the one before failed: the mode switch matters most.
        try:
            bus.write_goal_positions(goal)
        except Exception:
            logger.exception("Writing the hold goal failed; switching to position mode anyway")
        try:
            bus.write_servo_modes(SERVO_MODE_POSITION, ids)
        except Exception:
            logger.exception("Switching back to position mode failed: cut the power if the arm keeps moving")
            raise
        time.sleep(0.05)
        try:
            fresh = bus.read_positions()
            refreshed = {
                servo_id: fresh[servo_id - 1]
                for servo_id, target in goal.items()
                if abs(fresh[servo_id - 1] - target) <= HOLD_AGREE_TICKS
            }
            if refreshed:
                bus.write_goal_positions(refreshed)
            if len(refreshed) < len(goal):
                logger.warning(
                    "Kept the computed hold goal for servos %s", sorted(set(goal) - set(refreshed))
                )
        except Exception:
            logger.exception("Could not re-read the hold position; the arm holds the computed goal")
        with contextlib.suppress(Exception):
            bus.write_torque_limits(dict.fromkeys(ids, PWM_MAX))


@dataclass
class RunStats:
    cycles: int = 0
    cycle_s: list[float] = field(default_factory=list)
    fault: str | None = None


def run_gravity_compensation(
    bus: NexArmMotorsBus,
    compensator: GravityCompensator,
    rate_hz: float = 50.0,
    duration_s: float = 0.0,
    ramp_s: float = 1.5,
    ramp_from: float = 0.8,
) -> RunStats:
    """Compensate until ``duration_s`` (0 = until Ctrl+C) or a fault, then hold in position mode.

    The gravity term fades in from ``ramp_from`` and the friction terms from 0 over ``ramp_s``.
    """
    safety = compensator.safety
    joints = tuple(compensator.joints)
    max_pwm = {name: compensator.gains[name].max_pwm for name in joints}
    start = bus.read_positions()
    initial = compensator.command(start, {}, gravity_fraction=ramp_from, friction_fraction=0.0)
    stats = RunStats()
    with pwm_mode(bus, joints, initial, max_pwm) as state:
        previous = list(state.hold_target)
        last_time = t0 = time.perf_counter()
        period = 1.0 / rate_hz
        bad = 0
        try:
            while duration_s <= 0 or time.perf_counter() - t0 < duration_s:
                cycle_start = time.perf_counter()
                try:
                    positions = state.to_position_frame(bus.read_positions())
                except TimeoutError:
                    positions = None
                now = time.perf_counter()
                dt = max(now - last_time, 1e-3)
                velocities = (
                    {
                        name: (positions[i] - previous[i]) * RAD_PER_TICK / dt
                        for i, name in enumerate(JOINT_NAMES)
                        if name in joints
                    }
                    if positions is not None
                    else {}
                )
                if positions is None or any(abs(v) > safety.max_speed_radps for v in velocities.values()):
                    # Keep `previous`: a corrupt reply passes, a real runaway keeps failing against it.
                    bad += 1
                    if bad >= safety.bad_readings:
                        stats.fault = (
                            "no reply from the follower"
                            if positions is None
                            else f"joint speed above {safety.max_speed_radps} rad/s: {velocities}"
                        )
                        break
                else:
                    bad = 0
                    stats.fault = compensator.range_fault(positions)
                    if stats.fault:
                        break
                    ramp = min(1.0, (now - t0) / ramp_s) if ramp_s > 0 else 1.0
                    pwm = compensator.command(
                        positions, velocities, ramp_from + (1.0 - ramp_from) * ramp, friction_fraction=ramp
                    )
                    bus.write_pwm({SERVO_IDS[name]: value for name, value in pwm.items()})
                    previous = positions
                    last_time = now
                    state.hold_target = positions
                stats.cycles += 1
                stats.cycle_s.append(time.perf_counter() - cycle_start)
                time.sleep(max(0.0, period - (time.perf_counter() - cycle_start)))
        except KeyboardInterrupt:
            logger.info("Ctrl+C: holding the arm")
    if stats.fault:
        logger.error("Gravity compensation stopped, arm holding: %s", stats.fault)
    return stats


@dataclass
class Breakaway:
    """PWM at which a ramp first moved the joint, and the raw direction it moved (0: it never moved)."""

    pwm: float
    direction: int


def estimate_joint_gains(
    up: Breakaway, down: Breakaway, gravity_nm: float, current: JointGains
) -> JointGains:
    """Gains from one rising and one falling PWM ramp, started from the same duty at the same pose.

    In the raw direction the joint moves up once ``u > k*g + F`` and down once ``u < k*g - F``, where
    ``u = pwm_sign * pwm``, ``g`` is the model's gravity torque, ``k`` the gain and ``F`` the static friction.
    """
    if up.direction == 0 or down.direction == 0:
        raise ValueError(f"No break-away within max_pwm (rising {up}, falling {down}); raise max_pwm")
    if up.direction == down.direction:
        raise ValueError(
            f"Both ramps moved the joint the same way ({up.direction:+d}): gravity outweighed friction at the "
            "start duty, or the PWM direction bit is wrong. Repeat in a pose with less load on this joint "
            "(with the link vertical) to measure the sign first."
        )
    pwm_sign = up.direction
    moved_up, moved_down = (up, down) if up.direction > 0 else (down, up)
    break_up, break_down = pwm_sign * moved_up.pwm, pwm_sign * moved_down.pwm
    stiction = 0.5 * (break_up - break_down)
    hold = 0.5 * (break_up + break_down)
    pwm_per_nm = current.pwm_per_nm
    if abs(gravity_nm) >= MIN_IDENTIFY_LOAD_NM:
        if hold / gravity_nm <= 0:
            raise ValueError(
                f"The measured holding duty ({hold:+.0f}) opposes the model's gravity torque ({gravity_nm:+.3f} N·m): "
                "check the joint mapping (sim/calibration/joint_mapping.json)"
            )
        pwm_per_nm = hold / gravity_nm
    return replace(
        current,
        pwm_sign=pwm_sign,
        pwm_per_nm=round(pwm_per_nm, 1),
        friction_pwm=round(0.5 * stiction, 1),
        stiction_pwm=round(stiction, 1),
    )


def _ramp_until_moved(
    bus: NexArmMotorsBus,
    state: PwmModeState,
    name: str,
    start_pwm: float,
    step: float,
    max_pwm: float,
    move_ticks: float,
    rate_hz: float,
) -> Breakaway:
    index = JOINT_NAMES.index(name)
    origin = state.hold_target[index]
    pwm = start_pwm
    while abs(pwm) <= max_pwm:
        bus.write_pwm({SERVO_IDS[name]: pwm})
        time.sleep(1.0 / rate_hz)
        moved = state.to_position_frame(bus.read_positions())[index] - origin
        if abs(moved) >= move_ticks:
            return Breakaway(pwm, 1 if moved > 0 else -1)
        pwm += step
    return Breakaway(pwm - step, 0)


def identify_joint(
    bus: NexArmMotorsBus,
    compensator: GravityCompensator,
    name: str,
    ramp_pwm_per_s: float = 40.0,
    move_deg: float = 0.7,
    rate_hz: float = 50.0,
) -> JointGains:
    """Ramp one joint's duty up, then down, from the gravity feedforward until it moves ``move_deg``.

    The other joints hold in position mode, and the joint returns to its start pose after each ramp.
    """
    gains = compensator.gains[name]
    start = bus.read_positions()
    gravity = compensator.gravity_torques(start)[name]
    start_pwm = gains.pwm_sign * gains.pwm_per_nm * gravity if gains.pwm_sign is not None else 0.0
    start_pwm = max(-gains.max_pwm, min(gains.max_pwm, start_pwm))
    step = ramp_pwm_per_s / rate_hz
    ramps = []
    for direction in (1, -1):
        with pwm_mode(bus, (name,), {name: start_pwm}, {name: gains.max_pwm}) as state:
            result = _ramp_until_moved(
                bus, state, name, start_pwm, direction * step, gains.max_pwm, move_deg / DEG_PER_TICK, rate_hz
            )
            state.hold_target = [float(p) for p in start]  # back to the start pose
        logger.info("%s %s ramp: %s", name, "rising" if direction > 0 else "falling", result)
        ramps.append(result)
        time.sleep(1.0)
    return estimate_joint_gains(ramps[0], ramps[1], gravity, gains)


@contextmanager
def connect_follower(port: str, baudrate: int) -> Iterator[NexArmMotorsBus]:
    """Follower in LeRobot bridge mode with torque on, after checking it forwards servo frames."""
    bus = NexArmMotorsBus(port=port, baudrate=baudrate)
    bus.connect()
    try:
        version = bus.read_firmware_version()
        if version is None:
            # Still in bridge mode from an earlier session, where CMD 1 goes to the AT32. Leave it first: firmware
            # 1.0.2+ does so without a reboot (in normal mode CMD 68 with 0 would restart the ESP32).
            bus.exit_lerobot_mode()
            version = bus.read_firmware_version()
        if version is None or version < MIN_FIRMWARE:
            raise RuntimeError(
                f"Follower firmware {version} does not forward servo frames in bridge mode; flash "
                f"firmware/esp32/follower/Nex_Arm ({'.'.join(map(str, MIN_FIRMWARE))} or newer, firmware/README.md)"
            )
        bus.enter_lerobot_mode()
        bus.set_torque(True)
        # The AT32 answers the first readings after setup with garbage now and then (see NexArmFollower.configure).
        previous = bus.read_positions()
        for _ in range(5):
            positions = bus.read_positions()
            if max(abs(a - b) for a, b in zip(positions, previous, strict=True)) <= 20:
                break
            previous = positions
        yield bus
    finally:
        with contextlib.suppress(Exception):
            bus.exit_lerobot_mode()
        bus.disconnect()


def _probe(bus: NexArmMotorsBus, compensator: GravityCompensator) -> None:
    positions = bus.read_positions()
    tau = compensator.gravity_torques(positions)
    print(f"{'joint':<14}{'raw':>6}{'sim deg':>9}{'tau N·m':>9}{'ff PWM':>8}")
    for name in ARM_JOINTS:
        raw = positions[JOINT_NAMES.index(name)]
        angle = math.degrees(compensator.model.raw_to_control(name, raw))
        gains = compensator.gains[name]
        ff = f"{gains.pwm_sign * gains.pwm_per_nm * tau[name]:8.0f}" if gains.pwm_sign else "       ?"
        print(f"{name:<14}{raw:>6}{angle:>9.1f}{tau[name]:>9.3f}{ff}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["probe", "identify", "run"])
    parser.add_argument("--port", required=True, help="Follower serial port, e.g. /dev/ttyUSB1 or COM5")
    parser.add_argument("--baudrate", type=int, default=DEFAULT_BAUDRATE)
    parser.add_argument("--gains", type=Path, default=DEFAULT_GAINS_PATH, help="Per-arm gains (JSON)")
    parser.add_argument("--joint-mapping", default=str(DEFAULT_JOINT_MAPPING_PATH))
    parser.add_argument("--joint", choices=ARM_JOINTS, help="identify: the joint to measure")
    parser.add_argument(
        "--joints", nargs="+", choices=ARM_JOINTS, default=list(ARM_JOINTS), help="run: joints"
    )
    parser.add_argument("--scale", type=float, default=0.5, help="run: gravity term scale; start at 0.5")
    parser.add_argument("--rate-hz", type=float, default=50.0)
    parser.add_argument("--duration", type=float, default=0.0, help="run: seconds, 0 = until Ctrl+C")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    model = NexArmKinematicsDynamics(joint_mapping=load_joint_mapping(args.joint_mapping))
    gains = load_gains(args.gains)
    joints = [args.joint] if args.command == "identify" else args.joints
    if args.command == "identify" and args.joint is None:
        parser.error("identify needs --joint")
    compensator = GravityCompensator(model, gains, joints=joints, scale=args.scale)

    with connect_follower(args.port, args.baudrate) as bus:
        if args.command == "probe":
            _probe(bus, compensator)
        elif args.command == "identify":
            gains[args.joint] = identify_joint(bus, compensator, args.joint, rate_hz=args.rate_hz)
            save_gains(args.gains, gains)
            print(f"{args.joint}: {gains[args.joint]} -> {args.gains}")
        else:
            stats = run_gravity_compensation(bus, compensator, rate_hz=args.rate_hz, duration_s=args.duration)
            if stats.cycle_s:
                cycles = sorted(stats.cycle_s)
                print(
                    f"{stats.cycles} cycles, median {1e3 * cycles[len(cycles) // 2]:.1f} ms, "
                    f"p99 {1e3 * cycles[int(0.99 * (len(cycles) - 1))]:.1f} ms"
                )
    print("The arm holds its pose in position mode (torque on).")


if __name__ == "__main__":
    main()
