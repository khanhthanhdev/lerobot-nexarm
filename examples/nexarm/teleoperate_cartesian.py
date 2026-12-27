#!/usr/bin/env python

"""Interactive 6-DOF Cartesian Teleoperation for NexArm (Simulation & Real Follower).

Enables intuitive end-effector Cartesian control (X/Y/Z translation, Roll/Pitch/Yaw
orientation, and gripper toggle) without requiring a physical leader arm. Solves
real-time inverse kinematics and displays live gravity compensation torques.

Usage:
    # 1. Teleoperate simulated follower in MuJoCo
    uv run python examples/nexarm/teleoperate_cartesian.py --robot sim

    # 2. Teleoperate physical follower arm
    uv run python examples/nexarm/teleoperate_cartesian.py --robot real --follower-port /dev/ttyUSB1

    # 3. Dry-run test (headless validation)
    uv run python examples/nexarm/teleoperate_cartesian.py --robot sim --dry-run
"""

from __future__ import annotations

import argparse
import os
import re
import select
import sys
import time

import numpy as np

from lerobot_robot_nexarm.motors import NexArmKinematicsDynamics
from lerobot_robot_nexarm.motors.kinematics_dynamics import HOME_POSITIONS, JOINT_NAMES
from lerobot_robot_nexarm.motors.mujoco_mapping import DEFAULT_JOINT_MAPPING_PATH, load_joint_mapping
from lerobot_robot_nexarm.motors.nexarm import (
    DEFAULT_FPS,
    GRIPPER_CLOSED_POS,
    GRIPPER_MID_POS,
    GRIPPER_OPEN_POS,
)
from lerobot_robot_nexarm.nexarm_sim import NexArmSim, NexArmSimConfig

OPPOSITE_KEYS = dict(zip("wsadrfikjluo", "swdafrkiljou", strict=True))

# Arrow and function keys send several bytes; their letters and digits are not key presses.
ESCAPE_SEQUENCE = re.compile(rb"\x1b(?:\[\[?+[0-?]*[ -/]*[@-~]|O[ -~])")
PARTIAL_ESCAPE = re.compile(rb"\x1b(?:O|\[\[?[0-?]*[ -/]*)?\Z")

# A slow link delivers key repeats in clumps, and a terminal does not report a release. Bridging the gap to the
# next clump keeps a held key moving, but the arm also moves on for up to this long after a release.
BRIDGE_S = 0.2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NexArm 6-DOF Cartesian Teleoperation")
    parser.add_argument("--robot", choices=["sim", "real"], default="sim", help="Target robot (sim or real)")
    parser.add_argument(
        "--follower-port",
        "--port",
        dest="follower_port",
        default="/dev/ttyUSB1",
        help="Serial port for real follower arm",
    )
    parser.add_argument(
        "--fps", type=int, default=DEFAULT_FPS, help="Control loop rate (Hz, default: %(default)s)"
    )
    parser.add_argument("--step-mm", type=float, default=5.0, help="Default translation step (mm)")
    parser.add_argument("--step-deg", type=float, default=3.0, help="Default rotation step (degrees)")
    parser.add_argument(
        "--dry-run", action="store_true", help="Execute 5 sample steps and exit (for automated testing)"
    )
    return parser.parse_args()


class RawTerminal:
    """Context manager for unbuffered key input.

    cbreak, not raw: Ctrl+C still interrupts and newlines still return the cursor, so the HUD draws properly.
    """

    def __init__(self) -> None:
        self.fd = sys.stdin.fileno() if os.name == "posix" and sys.stdin.isatty() else None
        self.old_settings: list | None = None
        self.pending: list[str] = []
        self.partial_escape = b""
        self.reads_since_gap = 0
        self.bridge_key = ""
        self.bridge_steps = 0
        self.bridge_until = 0.0

    def __enter__(self) -> RawTerminal:
        if self.fd is not None:
            import termios
            import tty

            self.old_settings = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        return self

    def __exit__(self, *args) -> None:
        if self.fd is not None and self.old_settings is not None:
            import termios

            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_settings)

    def read_key(self, timeout_s: float = 0.03) -> str | None:
        if not sys.stdin.isatty():
            return None
        if os.name != "posix":
            raise RuntimeError("Interactive keyboard teleoperation requires POSIX termios; pass --dry-run.")
        if self.fd is None:
            return None
        bridging = self.bridge_steps > 0 and time.monotonic() < self.bridge_until
        rlist, _, _ = select.select([self.fd], [], [], 0 if self.pending or bridging else timeout_s)
        if rlist:
            # Not sys.stdin.read: it buffers keys where select cannot see them.
            # NUL marks where an escape sequence was, so that it still counts as another key.
            data = ESCAPE_SEQUENCE.sub(b"\0", self.partial_escape + os.read(self.fd, 4096))
            tail = PARTIAL_ESCAPE.search(data)
            self.partial_escape = tail.group() if tail else b""
            keys = data.removesuffix(self.partial_escape).replace(b"\0", b"")
            self._queue_keys(keys.decode("ascii", errors="ignore").lower())
            self.reads_since_gap += 1
            self._set_bridge(data.lower())
        else:
            self.partial_escape = b""  # A lone Esc press, not the start of an arrow key.
            self.reads_since_gap = 0
        if self.pending:
            return self.pending.pop(0)
        if bridging and not rlist:
            self.bridge_steps -= 1
            return self.bridge_key
        return None

    def _set_bridge(self, data: bytes) -> None:
        """Let the motion key that ends a clump act again, at most once per repeat; any other input cancels that.

        Only a clump that follows a tick without keys counts: a smooth terminal has no gaps to bridge. The first
        read may catch only the start of a clump, so the second read after a gap counts too.
        """
        self.bridge_key = data[-1:].decode("ascii", errors="ignore")
        self.bridge_steps = 0
        if self.bridge_key in OPPOSITE_KEYS and self.reads_since_gap <= 2 and b"q" not in data:
            self.bridge_steps = len(data) - len(data.rstrip(data[-1:])) - 1
            self.bridge_until = time.monotonic() + BRIDGE_S

    def _queue_keys(self, keys: str) -> None:
        """Queue distinct keys in order, without the repeats that autorepeat sends faster than the loop acts."""
        for key in keys:
            if key == "q":
                self.pending = ["q"]
                return
            # The newest direction wins, so a reversal does not first take another step the old way.
            opposite = OPPOSITE_KEYS.get(key)
            self.pending = [k for k in self.pending if k != opposite]
            if self.pending[-1:] != [key]:
                self.pending.append(key)


def gripper_is_closed(gripper_raw: float) -> bool:
    """Raw 2833 (GRIPPER_CLOSED_POS) is closed and 1195 (GRIPPER_OPEN_POS) is open."""
    return (gripper_raw > GRIPPER_MID_POS) == (GRIPPER_CLOSED_POS > GRIPPER_OPEN_POS)


def format_hud(
    target_xyz: np.ndarray,
    target_rpy_deg: np.ndarray,
    current_q: dict[str, float],
    grav_torques: dict[str, float],
    gripper_raw: float,
    step_m: float,
    step_rad: float,
    ik_ok: bool,
) -> str:
    lines = [
        "\033[2J\033[H",  # Clear screen and move cursor home
        "================================================================================",
        "                     NEXARM 6-DOF CARTESIAN TELEOPERATION                       ",
        "================================================================================",
        f" Target EE Pose (World):  X: {target_xyz[0] * 1000:+6.1f} mm | Y: {target_xyz[1] * 1000:+6.1f} mm | Z: {target_xyz[2] * 1000:+6.1f} mm",
        f" Orientation (RPY deg):   R: {target_rpy_deg[0]:+6.1f}°  | P: {target_rpy_deg[1]:+6.1f}°  | Y: {target_rpy_deg[2]:+6.1f}°",
        f" Step Resolution:         {step_m * 1000:.1f} mm / {np.rad2deg(step_rad):.1f}°   | IK Status: {'[OK]' if ik_ok else '[REACH LIMIT]'}",
        "--------------------------------------------------------------------------------",
        " Joint Positions (Raw 0..4095):",
        "   " + " | ".join(f"{name[:8]}: {current_q[f'{name}.pos']:4.0f}" for name in JOINT_NAMES[:-1]),
        " Gravity Compensation Torques g(q) [Nm]:",
        "   " + " | ".join(f"{name[:8]}: {grav_torques.get(name, 0.0):+5.2f}" for name in JOINT_NAMES[:-1]),
        f" Gripper Status:          Raw: {gripper_raw:4.0f} ({'CLOSED' if gripper_is_closed(gripper_raw) else 'OPEN'})",
        "================================================================================",
        " Controls:",
        "   [W/S] : +/- X (Forward/Back)      [I/K] : +/- Pitch (Tilt Up/Down)",
        "   [A/D] : +/- Y (Left/Right)        [J/L] : +/- Yaw   (Pan Left/Right)",
        "   [R/F] : +/- Z (Up/Down)           [U/O] : +/- Roll  (Wrist Twist)",
        "   [SPACE/G] : Toggle Gripper        [1/2/3] : Fine/Medium/Coarse Step",
        "   [H]   : Return to Home            [Q]   : Quit Teleoperation",
        "================================================================================",
    ]
    return "\n".join(lines)


def main() -> int:
    args = parse_args()

    # 1. Initialize Kinematics & Dynamics solver
    # The standard mapping the sim uses, so raw targets reach the same pose on the sim and the real arm.
    kd = NexArmKinematicsDynamics(joint_mapping=load_joint_mapping(DEFAULT_JOINT_MAPPING_PATH))
    fk_home = kd.forward_kinematics(HOME_POSITIONS)

    target_xyz = fk_home["position"].copy()
    target_rpy = fk_home["rpy_rad"].copy()
    gripper_raw = float(GRIPPER_OPEN_POS)  # Open by default

    current_q = {f"{name}.pos": HOME_POSITIONS[name] for name in JOINT_NAMES}
    current_q["gripper.pos"] = gripper_raw

    # 2. Connect Robot
    robot = None
    if args.robot == "sim":
        config = NexArmSimConfig(id="cartesian_teleop", fps=args.fps)
        robot = NexArmSim(config)
        robot.connect()
    else:
        from lerobot_robot_nexarm.nexarm_follower import NexArmFollower, NexArmFollowerConfig

        config = NexArmFollowerConfig(port=args.follower_port, id="cartesian_teleop")
        robot = NexArmFollower(config)
        robot.connect()

    step_m = args.step_mm / 1000.0
    step_rad = np.deg2rad(args.step_deg)

    print(f"Teleoperation started on {args.robot.upper()} robot. Press Ctrl+C or 'q' to exit.")

    step_count = 0
    running = True

    try:
        with RawTerminal() as term:
            while running:
                start_loop = time.perf_counter()

                # In dry-run mode, simulate 5 moves and exit cleanly
                if args.dry_run:
                    step_count += 1
                    target_xyz[0] += 0.002
                    target_xyz[2] += 0.001
                    if step_count >= 5:
                        running = False
                else:
                    key = term.read_key(timeout_s=1.0 / args.fps)
                    if key is not None:
                        key = key.lower()
                        if key == "q":
                            break
                        elif key == "w":
                            target_xyz[0] += step_m
                        elif key == "s":
                            target_xyz[0] -= step_m
                        elif key == "a":
                            target_xyz[1] += step_m
                        elif key == "d":
                            target_xyz[1] -= step_m
                        elif key == "r":
                            target_xyz[2] += step_m
                        elif key == "f":
                            target_xyz[2] -= step_m
                        elif key == "i":
                            target_rpy[1] += step_rad
                        elif key == "k":
                            target_rpy[1] -= step_rad
                        elif key == "j":
                            target_rpy[2] += step_rad
                        elif key == "l":
                            target_rpy[2] -= step_rad
                        elif key == "u":
                            target_rpy[0] -= step_rad
                        elif key == "o":
                            target_rpy[0] += step_rad
                        elif key in (" ", "g"):
                            # Toggle gripper between open and closed
                            if gripper_is_closed(gripper_raw):
                                gripper_raw = float(GRIPPER_OPEN_POS)
                            else:
                                gripper_raw = float(GRIPPER_CLOSED_POS)
                            current_q["gripper.pos"] = gripper_raw
                        elif key == "1":
                            step_m, step_rad = 0.001, np.deg2rad(1.0)
                        elif key == "2":
                            step_m, step_rad = 0.005, np.deg2rad(3.0)
                        elif key == "3":
                            step_m, step_rad = 0.015, np.deg2rad(8.0)
                        elif key == "h":
                            target_xyz = fk_home["position"].copy()
                            target_rpy = fk_home["rpy_rad"].copy()

                # Solve IK for updated target
                ik_solution = kd.inverse_kinematics(
                    target_xyz,
                    target_rpy=target_rpy,
                    current_joint_positions=current_q,
                    tolerance_m=0.003,
                )

                ik_ok = ik_solution is not None
                if ik_ok:
                    for name in JOINT_NAMES[:-1]:
                        current_q[f"{name}.pos"] = ik_solution[name]
                    robot.send_action(current_q)

                # Compute gravity compensation torques
                grav_torques = kd.gravity_compensation_torques(current_q)

                # Render terminal HUD (skip HUD in dry-run to keep log clean)
                if not args.dry_run and sys.stdin.isatty():
                    hud_text = format_hud(
                        target_xyz,
                        np.rad2deg(target_rpy),
                        current_q,
                        grav_torques,
                        gripper_raw,
                        step_m,
                        step_rad,
                        ik_ok,
                    )
                    sys.stdout.write(hud_text + "\n")
                    sys.stdout.flush()

                elapsed = time.perf_counter() - start_loop
                sleep_t = max(0.0, (1.0 / args.fps) - elapsed)
                time.sleep(sleep_t)

    except KeyboardInterrupt:
        pass
    finally:
        if robot is not None and robot.is_connected:
            robot.disconnect()
        print("\nTeleoperation session ended cleanly.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
