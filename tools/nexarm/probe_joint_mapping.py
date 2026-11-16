#!/usr/bin/env python

"""Measure how the real follower's raw servo angles map onto the MuJoCo model's joints.

The identity mapping puts ``rad = (raw - 2048) * 2*pi / 4096`` on each joint with no sign or offset, so raw 2048
lands on the exported CAD pose, which need not match the real arm's pose at 2048 (the vendor Home pose). The sim
defaults to the standard mapping this probe measured, ``sim/calibration/joint_mapping.json``; replacing that file
changes the mapping version, so update ``DEFAULT_JOINT_MAPPING_VERSION`` and regenerate the sim datasets and
calibrations made with the old one. This guided check
records the real arm posed straight up by hand, which the sim can reproduce exactly, and after a turn of each
joint. It then derives a per-joint sign and zero offset that make the sim pose match the real one at any raw
value:

    qpos = sign * (raw - 2048) * 2*pi / 4096 + offset_rad

Each turn only gives the sign, so its size does not matter: anything from about 45 to 135 degrees works. The
offsets come from the upright pose alone. You return to upright after every turn, and the probe takes the median
of those six upright readings and warns when most of them disagree, so take care with the upright pose instead.

The probe turns the follower's motors off first, the way the vendor desktop app does, so you can pose it by
hand. Support the
arm while you move it. Directions are named from the robot's point of view:

- front: toward the work area;
- back: away from it;
- left and right: the robot's own left and right.

Example:
    uv run python tools/nexarm/probe_joint_mapping.py --port /dev/ttyUSB1
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import mujoco
import numpy as np

from lerobot_robot_nexarm.motors import NexArmMotorsBus
from lerobot_robot_nexarm.motors.mujoco_mapping import MUJOCO_JOINTS
from lerobot_robot_nexarm.motors.nexarm import JOINT_NAMES, POSITION_CENTER, TICKS_PER_REVOLUTION
from lerobot_robot_nexarm.nexarm_sim.mujoco_backend import resolve_model_path

ARM_JOINTS = JOINT_NAMES[:-1]
FLEX_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")
# The sim robot faces -y, so its left is +x.
DIRECTIONS = {"front": (0.0, -1.0), "back": (0.0, 1.0), "left": (1.0, 0.0), "right": (-1.0, 0.0)}
QUARTER_TURN_TICKS = TICKS_PER_REVOLUTION / 4
# A joint whose upright readings typically sit further than this from their median was not posed repeatably.
UPRIGHT_SPREAD_LIMIT_DEG = 1.5
JAW_CENTER_OFFSET = np.array([0.0, 0.033, 0.0])  # jaw pad centre in gripper_frame, as in the bowl generator

PROMPTS = {
    "upright": (
        "Pose the arm straight up by hand: arm squarely facing the work area, upper arm, forearm and gripper "
        "all vertical, gripper pointing up, wrist camera squarely on one side. This is not the vendor Home "
        "pose. This pose sets every offset, so hold a level or a phone level app against each link, and "
        "keep the arm still while it reads."
    ),
    "shoulder_lift": "From upright, tilt only the shoulder, either way, roughly to horizontal (45-135 degrees).",
    "elbow_flex": "From upright, bend only the elbow, either way, roughly to horizontal (45-135 degrees).",
    "wrist_flex": "From upright, bend only the wrist, either way, roughly to horizontal (45-135 degrees).",
    "shoulder_pan": "From upright, turn only the base counter-clockwise, seen from above, by roughly 90 degrees.",
    "wrist_roll": "From upright, turn only the wrist counter-clockwise, seen from above, by roughly 90 degrees.",
}
RETURN_PROMPT = "Return the arm to upright, as exactly as the first time (level each link). Press Enter."
# The link whose direction the user reports after each flex move.
FLEX_LINK = {"shoulder_lift": "upper arm", "elbow_flex": "forearm", "wrist_flex": "gripper"}


class SimArm:
    """Forward kinematics of the arm joints in the MuJoCo model, in sim qpos."""

    def __init__(self, model_path: Path) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.joint_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, MUJOCO_JOINTS[n]) for n in ARM_JOINTS
        ]
        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripper_frame")
        self.camera_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")

    def forward(self, qpos: Sequence[float]) -> None:
        for joint_id, value in zip(self.joint_ids, qpos, strict=True):
            self.data.qpos[self.model.jnt_qposadr[joint_id]] = value
        mujoco.mj_forward(self.model, self.data)

    def anchor(self, index: int) -> np.ndarray:
        return self.data.xanchor[self.joint_ids[index]].copy()

    def axis(self, index: int) -> np.ndarray:
        return self.data.xaxis[self.joint_ids[index]].copy()

    def jaw(self) -> np.ndarray:
        rotation = self.data.site_xmat[self.site_id].reshape(3, 3)
        return self.data.site_xpos[self.site_id] + rotation @ JAW_CENTER_OFFSET

    def upright_offsets(self, iterations: int = 3) -> np.ndarray:
        """Sim qpos that stands the arm straight up: shoulder, elbow and wrist links all vertical."""
        qpos = np.zeros(len(ARM_JOINTS))
        for _ in range(iterations):
            for index in (1, 2, 3):
                self.forward(qpos)
                tip = self.anchor(index + 1) if index < 3 else self.jaw()
                axis = self.axis(index)
                link = tip - self.anchor(index)
                # Rotate the link about the joint axis onto +z, both projected onto the plane normal to the axis.
                current = link - axis * (link @ axis)
                wanted = np.array([0.0, 0.0, 1.0]) - axis * axis[2]
                angle = np.arctan2(axis @ np.cross(current, wanted), current @ wanted)
                qpos[index] += angle
        return qpos


def mapped_qpos(raw: Sequence[float], mapping: Mapping[str, Mapping[str, float]] | None) -> np.ndarray:
    """Arm joint qpos for raw ticks; ``mapping`` is the probe's ``joints`` entry, or None for the identity."""
    radians = (np.asarray(raw[: len(ARM_JOINTS)], dtype=np.float64) - POSITION_CENTER) * 2 * np.pi
    radians /= TICKS_PER_REVOLUTION
    if mapping is None:
        return radians
    sign = np.array([mapping[name]["sign"] for name in ARM_JOINTS], dtype=np.float64)
    offset = np.array([mapping[name]["offset_rad"] for name in ARM_JOINTS], dtype=np.float64)
    return sign * radians + offset


def direction_of(vector: Sequence[float]) -> str:
    """Closest of front/back/left/right for a horizontal direction."""
    xy = np.asarray(vector[:2], dtype=np.float64)
    return max(DIRECTIONS, key=lambda name: float(np.dot(DIRECTIONS[name], xy)))


def rotate_direction(name: str, quarter_turns: int) -> str:
    """Rotate a direction counter-clockwise (seen from above) by whole quarter turns."""
    order = ("front", "left", "back", "right")  # counter-clockwise seen from above when facing -y
    return order[(order.index(name) + quarter_turns) % 4]


def solve_mapping(
    sim: SimArm,
    upright_raw: Sequence[float],
    moved_raw: Mapping[str, Sequence[float]],
    flex_directions: Mapping[str, str],
    camera_side: str,
) -> dict:
    """Per-joint sign and zero offset from the probe readings.

    ``upright_raw`` is the reading with the arm posed straight up, ``moved_raw[joint]`` the reading after the
    turn of that joint (only its sign is used), ``flex_directions[joint]`` where the moved link points, and ``camera_side``
    where the wrist camera sits in the upright pose. The offset maps ``upright_raw`` onto the sim's upright
    qpos, so it holds whatever pose the arm takes at raw 2048.
    """
    upright = sim.upright_offsets()
    sim.forward(upright)
    up = np.array([0.0, 0.0, 1.0])
    joints: dict[str, dict] = {}
    warnings: list[str] = []
    for index, name in enumerate(ARM_JOINTS):
        delta = float(moved_raw[name][index] - upright_raw[index])
        if abs(delta) < QUARTER_TURN_TICKS / 2:
            raise ValueError(f"{name} moved only {delta:+.0f} ticks; redo its turn, by 45 degrees or more")
        axis = sim.axis(index)
        if name in FLEX_JOINTS:
            # A positive sim rotation about ``axis`` tilts a vertical link toward axis × z.
            sim_direction = direction_of(np.cross(axis, up))
            real_direction = flex_directions[name]
            if real_direction == sim_direction:
                sim_sign = 1.0
            elif real_direction == rotate_direction(sim_direction, 2):
                sim_sign = -1.0
            else:
                raise ValueError(
                    f"{name} tilts {real_direction}, but the sim joint only tilts front/back here "
                    f"({sim_direction}); the base pan is probably offset by a quarter turn, redo its turn"
                )
        else:
            # Counter-clockwise seen from above is a positive rotation about +z.
            sim_sign = float(np.sign(axis @ up))
        sign = int(np.sign(delta) * sim_sign)
        upright_rad = (upright_raw[index] - POSITION_CENTER) * 2 * np.pi / TICKS_PER_REVOLUTION
        offset = float(upright[index] - sign * upright_rad)
        joints[name] = {"sign": sign, "offset_rad": offset, "turn_ticks": abs(delta)}
        low, high = sim.model.jnt_range[sim.joint_ids[index]]
        if not low <= offset <= high:
            warnings.append(
                f"{name}: raw 2048 is at sim qpos {offset:+.2f} rad, outside the joint range "
                f"[{low:+.2f}, {high:+.2f}]; re-centre the range on the new zero when applying this mapping"
            )

    # Pan and roll both turn about vertical when upright, so the wrist camera side fixes the roll zero.
    camera = sim.data.cam_xpos[sim.camera_id] - sim.jaw()
    sim_camera_side = direction_of(camera)
    order = ("front", "left", "back", "right")
    quarter_turns = (order.index(camera_side) - order.index(sim_camera_side)) % 4
    if quarter_turns == 3:
        quarter_turns = -1
    roll_axis_up = float(np.sign(sim.axis(4) @ up))
    joints["wrist_roll"]["offset_rad"] += roll_axis_up * quarter_turns * np.pi / 2

    return {
        "formula": "qpos = sign * (raw - 2048) * 2*pi/4096 + offset_rad",
        "joints": joints,
        "upright_raw_ticks": dict(zip(ARM_JOINTS, map(float, upright_raw[: len(ARM_JOINTS)]), strict=True)),
        "sim_upright_qpos": upright.tolist(),
        "sim_camera_side_at_upright": sim_camera_side,
        "camera_side_at_upright": camera_side,
        "warnings": warnings,
    }


def combine_upright(readings: Sequence[Sequence[float]]) -> tuple[list[float], dict[str, float], list[str]]:
    """Median of the upright readings, each arm joint's spread across them in degrees, and spread warnings.

    The spread is the median distance of the readings from their median, so like the median itself it ignores
    up to two badly posed returns out of six and grows only when most poses disagree.
    """
    ticks = np.asarray(readings, dtype=np.float64)
    median = np.median(ticks, axis=0)
    spread = np.median(np.abs(ticks - median), axis=0)[: len(ARM_JOINTS)] * 360 / TICKS_PER_REVOLUTION
    spread_deg = dict(zip(ARM_JOINTS, map(float, spread), strict=True))
    warnings = [
        f"{name}: the upright readings typically sit {deg:.1f} deg from their median; its offset is only as "
        "good as the upright pose, so repeat the probe with each link levelled"
        for name, deg in spread_deg.items()
        if deg > UPRIGHT_SPREAD_LIMIT_DEG
    ]
    return median.tolist(), spread_deg, warnings


def read_average(bus, samples: int = 5) -> list[float]:
    readings = np.array([bus.read_positions() for _ in range(samples)], dtype=np.float64)
    return np.median(readings, axis=0).tolist()


def ask_direction(question: str, ask: Callable[[str], str]) -> str:
    keys = {name[0]: name for name in DIRECTIONS}
    while True:
        answer = ask(f"{question} [f]ront/[b]ack/[l]eft/[r]ight: ").strip().lower()[:1]
        if answer in keys:
            return keys[answer]
        print("Answer f, b, l or r.")


def release_arm(bus, ask: Callable[[str], str] = input) -> str:
    """Turn the follower's motors off the way the vendor desktop app does; returns the method that worked.

    Must run before the bus enters LeRobot bridge mode: in bridge mode the ESP32 hands every frame to the
    AT32, whose own torque command does not free the arm.
    """
    ask(
        "Close the vendor desktop app. Support the arm with one hand: its motors turn off when you press "
        "Enter."
    )
    for label, release in (
        ("the all-servo torque-off (CMD 61)", bus.release_torque_all),
        ("per-servo torque-off writes", bus.release_torque_each),
    ):
        release()
        if ask(f"Sent {label}. Does the arm move freely by hand? [Y/n]: ").strip().lower()[:1] != "n":
            print(f"Released by {label}.")
            return label
    raise RuntimeError(
        "The follower kept its motors on. Power-cycle it (follower firmware older than 1.0.2 leaves bridge "
        "mode only on a restart), close any other program on its serial port, and run the probe again."
    )


def run_probe(bus, ask: Callable[[str], str] = input) -> tuple[list[list[float]], dict, dict, str]:
    """Interactive readings: upright, then a turn per joint, returning to upright and reading it after each."""
    ask(PROMPTS["upright"] + " Press Enter.")
    upright = [read_average(bus)]
    camera_side = ask_direction("When upright, which side of the gripper is the wrist camera on?", ask)
    moved, directions = {}, {}
    for name in ("shoulder_pan", *FLEX_JOINTS, "wrist_roll"):
        ask(PROMPTS[name] + " Press Enter.")
        moved[name] = read_average(bus)
        if name in FLEX_JOINTS:
            directions[name] = ask_direction(f"Which way does the {FLEX_LINK[name]} point now?", ask)
        ask(RETURN_PROMPT)
        upright.append(read_average(bus))
    return upright, moved, directions, camera_side


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", default="/dev/ttyUSB1", help="Follower serial port")
    parser.add_argument("--baudrate", type=int, default=1_000_000)
    parser.add_argument("--model", type=Path, default=Path("sim/description/mjcf/scene.xml"))
    parser.add_argument("--out", type=Path, default=Path("outputs/nexarm/joint_mapping_probe.json"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    sim = SimArm(resolve_model_path(args.model))
    bus = NexArmMotorsBus(port=args.port, baudrate=args.baudrate)
    bus.connect()
    try:
        bus.exit_lerobot_mode()  # follower firmware 1.0.2+ leaves bridge mode, so the torque-off can work
        release_arm(bus)
        bus.enter_lerobot_mode()  # for the CMD 96 position reads
        upright_readings, moved, directions, camera_side = run_probe(bus)
        bus.exit_lerobot_mode()
    finally:
        bus.disconnect()
    upright, spread_deg, spread_warnings = combine_upright(upright_readings)
    result = solve_mapping(sim, upright, moved, directions, camera_side)
    result["warnings"] = spread_warnings + result["warnings"]
    result["upright_spread_deg"] = spread_deg
    result["readings"] = {"upright": upright_readings, "moved": moved, "flex_directions": directions}

    print(f"\n{result['formula']}")
    for name, joint in result["joints"].items():
        print(
            f"{name:<14} sign {joint['sign']:+d}  offset {np.rad2deg(joint['offset_rad']):+8.2f} deg  "
            f"upright spread {spread_deg[name]:.1f} deg"
        )
    for warning in result["warnings"]:
        print(f"WARNING: {warning}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
