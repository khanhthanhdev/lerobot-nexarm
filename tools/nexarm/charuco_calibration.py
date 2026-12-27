#!/usr/bin/env python

"""ChArUco calibration of the NexArm cameras and arm, with the charuco-calibration skill's runner.

One printed ChArUco board lies flat on the table, centred on the middle bowl slot (0, -0.26 m). The follower
sweeps the wrist camera over it, which gives the wrist camera's mount on the gripper, the board's pose in the sim
world frame, each fixed camera's pose in that frame, the table height, the camera-to-encoder lag and small
per-joint zero offsets on top of the standard joint mapping. Lens intrinsics (K, D) come first: the RealSense
`top` reads them from the camera; the `front` and `wrist` webcams get them from `wave-calibrate`, the board waved
by hand in front of the camera (the arm stays still). The sweep could fit the wrist lens itself, but in
simulation that left centimetre errors, against about a millimetre with the lens calibrated first.

The arm's joint angles are the sim's (``sim/calibration/joint_mapping.json`` applied to the raw servo ticks),
and its base frame is the MJCF world: origin on the table under the pan axis, +z up. The NexArm has 5 arm joints,
so the IK places the wrist camera's position and viewing direction and leaves the roll about the view free.

Commands, in order (the arm only moves in ``park`` and ``sweep-capture``;
``scripts/nexarm/calibrate.sh`` runs them with the rig's ports and cameras):

    uv run python tools/nexarm/charuco_calibration.py generate-board --output outputs/charuco/board_a4.pdf
    uv run python tools/nexarm/charuco_calibration.py wave-calibrate --camera front=0
    uv run python tools/nexarm/charuco_calibration.py wave-calibrate --camera wrist=1 --fourcc ""
    uv run python tools/nexarm/charuco_calibration.py park --port /dev/ttyUSB1
    S=outputs/charuco/session
    uv run python tools/nexarm/charuco_calibration.py discover --port /dev/ttyUSB1 \
        --wrist-cam wrist=1:$S/intrinsics_wrist.json --world-cam front=0:$S/intrinsics_front.json --world-cam top=rs://
    uv run python tools/nexarm/charuco_calibration.py sweep-capture --port /dev/ttyUSB1 --confirm-motion \
        --wrist-cam wrist=1:$S/intrinsics_wrist.json --world-cam front=0:$S/intrinsics_front.json --world-cam top=rs://
    uv run python tools/nexarm/charuco_calibration.py solve   # re-solve offline; works on Windows too

Camera specs are ``name=source[:intrinsics.json]``: an OpenCV index or device path, or ``rs://[serial]`` for a
RealSense. Every camera runs at 640x480, the rig's recording resolution, so the intrinsics match the datasets.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares

from lerobot_robot_nexarm.motors.mujoco_mapping import (
    DEFAULT_JOINT_MAPPING_PATH,
    MUJOCO_JOINTS,
    JointMapping,
    joint_position_to_raw,
    load_joint_mapping,
    raw_to_joint_position,
)
from lerobot_robot_nexarm.motors.nexarm import GRIPPER_OPEN_POS, JOINT_NAMES, NexArmMotorsBus
from lerobot_robot_nexarm.nexarm_sim.mujoco_backend import resolve_model_path
from lerobot_robot_nexarm.nexarm_sim.workspace_calibration import (
    WorkspaceCalibration,
    apply_workspace_to_mjcf,
    charuco_session_intrinsics,
)


def _resolve_skill_scripts() -> Path:
    """Locate the charuco-calibration skill's scripts directory."""
    candidates: list[Path] = []
    env_override = os.environ.get("CHARUCO_SKILL_SCRIPTS")
    if env_override:
        candidates.append(Path(env_override))
    candidates.append(Path(__file__).resolve().parents[2] / ".agents/skills/charuco-calibration/scripts")
    candidates.append(
        Path.home()
        / ".gemini/config/plugins/robotics-planning-and-control/skills/charuco-calibration/scripts"
    )
    for candidate in candidates:
        if (candidate / "charuco_lib.py").is_file() and (candidate / "calibration_runner.py").is_file():
            return candidate
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Could not find charuco-calibration skill scripts (searched: {searched}). "
        "Set CHARUCO_SKILL_SCRIPTS to the directory containing charuco_lib.py."
    )


SKILL_SCRIPTS = _resolve_skill_scripts()
sys.path.insert(0, str(SKILL_SCRIPTS))
import calibration_runner as cr  # noqa: E402
import charuco_lib as clib  # noqa: E402


def _windows_dir_fd_shim() -> None:
    """charuco_lib reads session files through directory descriptors, which Windows lacks; use paths there.

    Each opened "directory" is a real descriptor on the null device, so the library's ``os.close`` stays valid.
    """
    dirs: dict[int, Path] = {}
    read_bytes = clib.read_bytes_safe

    def open_dir(path: Path) -> int:
        fd = os.open(os.devnull, os.O_RDONLY)
        dirs[fd] = Path(path)
        return fd

    def read_bytes_safe(
        path: str | Path, max_bytes: int = clib._DEFAULT_MAX_BYTES, *, dir_fd: int | None = None
    ) -> bytes:
        if dir_fd in dirs:
            return read_bytes(dirs[dir_fd] / path, max_bytes)
        return read_bytes(path, max_bytes, dir_fd=dir_fd)

    clib._open_dir_safe = open_dir
    clib.read_bytes_safe = read_bytes_safe


if os.name == "nt":
    _windows_dir_fd_shim()

ARM_JOINTS = JOINT_NAMES[:-1]
DEFAULT_XML = Path("sim/description/mjcf/nexarm.xml")
EE_SITE = "gripper_frame"
WRIST_CAMERA = "wrist"
# Raw ticks (standard mapping) that hold the wrist camera 0.34 m above the table at (0, -0.10), looking down at
# the middle bowl slot (0, -0.26), where the board goes. At vendor Home the camera looks along the jaws and
# cannot see the table.
DEFAULT_PARK_RAW = (2075, 2420, 1667, 2334, 2060)
# The sweep is planned from the park pose: allow for sag, not for an arm left somewhere else.
PARK_TOLERANCE_DEG = 5.0
PARK_CLEARANCE_M = 0.03
WORKCELL_XML = Path("sim/description/mjcf/bowl_stack_scene.xml")
# Distance kept from the table, the frame and the posts: covers sag, the board and the model's few centimetres.
WORKCELL_CLEARANCE_M = 0.05
MAX_SWEEP_RMSE_PX = 5.0  # good servos leave about 1 px in simulation, poor ones (0.3 deg) about 4
TURRET_CLEARANCE_M = 0.02  # between the hand, camera included, and the arm's own base
# 7x5 squares of 35 mm fill an A4 page in landscape and stay readable from the top camera 0.77 m up.
BOARD_DEFAULTS = {"square_mm": 35.0, "marker_mm": 26.0}
# MuJoCo cameras look along -z with +y up; OpenCV cameras look along +z with +y down.
GL_TO_CV = np.diag([1.0, -1.0, -1.0])


class NexArmKinematics:
    """MJCF forward kinematics and a 5-DoF damped least-squares IK that aims the wrist camera."""

    def __init__(self, xml_path: Path = DEFAULT_XML, joint_offset_sigma_deg: float = 0.5) -> None:
        self.xml_path = str(resolve_model_path(xml_path))
        self.joint_offset_sigma_deg = joint_offset_sigma_deg
        self.ee_site = EE_SITE
        self._model = mujoco.MjModel.from_xml_path(self.xml_path)
        self._data = mujoco.MjData(self._model)
        joint_ids = [
            mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, MUJOCO_JOINTS[n]) for n in ARM_JOINTS
        ]
        self.arm_dof = len(joint_ids)
        self._qpos_adr = self._model.jnt_qposadr[joint_ids]
        self._dof_adr = self._model.jnt_dofadr[joint_ids]
        self._range = self._model.jnt_range[joint_ids].copy()
        self._site = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE)
        self._site_body = int(self._model.site_bodyid[self._site])
        self._camera = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, WRIST_CAMERA)
        self._t_ee_cam = self._nominal_t_ee_cam()

    def joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        return self._range[:, 0].copy(), self._range[:, 1].copy()

    def _forward(self, q_arm: np.ndarray) -> None:
        self._data.qpos[:] = 0.0
        self._data.qpos[self._qpos_adr] = q_arm
        mujoco.mj_fwdPosition(self._model, self._data)

    def fk(self, q_arm: np.ndarray) -> np.ndarray:
        self._forward(clib.validate_finite_array(q_arm, "q_arm", ndim=1, length=self.arm_dof))
        return clib.make_se3(self._data.site_xmat[self._site].reshape(3, 3), self._data.site_xpos[self._site])

    def lowest_point(self, q_arm: np.ndarray) -> float:
        """Height above the table (m) of the lowest collision box from the upper arm to the closed jaws."""
        self._forward(q_arm)
        model, data = self._model, self._data
        heights = []
        for geom in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
            if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX or not model.geom_contype[geom]:
                continue
            if name.startswith(("base_link", "link_1_")):  # the base, and the turret that only pans
                continue
            half_height = np.abs(data.geom_xmat[geom].reshape(3, 3)[2]) @ model.geom_size[geom]
            heights.append(data.geom_xpos[geom][2] - half_height)
        return float(min(heights))

    def _nominal_t_ee_cam(self) -> np.ndarray:
        t_base_ee = self.fk(np.zeros(self.arm_dof))
        r_cam = self._data.cam_xmat[self._camera].reshape(3, 3) @ GL_TO_CV
        return clib.invert_se3(t_base_ee) @ clib.make_se3(r_cam, self._data.cam_xpos[self._camera])

    def t_ee_cam_prior(self) -> np.ndarray:
        return self._t_ee_cam.copy()

    def calibration_priors(self) -> Any:
        """Trust the probed joint mapping: with 5 joints, loose offsets trade off against the camera mount."""
        return clib.CalibrationPriors(joint_offset_sigma_deg=self.joint_offset_sigma_deg)

    def solve_ik(self, t_base_ee: np.ndarray, q_seed: np.ndarray) -> np.ndarray | None:
        """Joint angles that put the wrist camera at the target's position and viewing direction, or None.

        Five joints cannot reach every 6-DoF pose, so the roll about the viewing axis is left free; the runner
        checks the pose ``fk`` reaches, not the requested one.
        """
        t_target_cam = clib.validate_finite_array(t_base_ee, "t_base_ee", ndim=2) @ self._t_ee_cam
        p_target, z_target = t_target_cam[:3, 3], t_target_cam[:3, 2]
        low, high = self.joint_limits()
        jacp = np.zeros((3, self._model.nv))
        jacr = np.zeros((3, self._model.nv))
        for seed in (np.asarray(q_seed, float)[: self.arm_dof], np.zeros(self.arm_dof)):
            q = np.clip(seed, low, high)
            for _ in range(200):
                t_cam = self.fk(q) @ self._t_ee_cam
                p_err = p_target - t_cam[:3, 3]
                axes = t_cam[:3, :3]
                w_err = np.cross(axes[:, 2], z_target)
                if np.linalg.norm(p_err) < 5e-4 and np.linalg.norm(w_err) < np.sin(np.deg2rad(0.3)):
                    return q
                mujoco.mj_jac(self._model, self._data, jacp, jacr, t_cam[:3, 3], self._site_body)
                # Position rows, then rotation rows about the camera's own x and y (its roll stays free).
                jac = np.vstack([jacp[:, self._dof_adr], axes[:, :2].T @ jacr[:, self._dof_adr]])
                err = np.concatenate([p_err, axes[:, :2].T @ w_err])
                dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(5), err)
                dq *= min(1.0, 0.2 / max(float(np.abs(dq).max()), 1e-12))
                q = np.clip(q + dq, low, high)
        return None


class NexArmArm:
    """The follower as the runner's ArmBackend: sim joint angles (rad) for the arm, the jaw slide (m) last."""

    def __init__(
        self,
        port: str,
        mapping: JointMapping,
        kinematics: NexArmKinematics,
        park_raw: Sequence[float] = DEFAULT_PARK_RAW,
        torque_off_on_exit: bool = False,
    ) -> None:
        self.port = port
        self.mapping = mapping
        self.arm_dof = len(ARM_JOINTS)
        model = mujoco.MjModel.from_xml_path(kinematics.xml_path)
        self._ranges = {
            name: model.jnt_range[
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, MUJOCO_JOINTS[name])
            ].copy()
            for name in JOINT_NAMES
        }
        self._park = np.array(
            [
                raw_to_joint_position(n, r, self._ranges[n], mapping)
                for n, r in zip(ARM_JOINTS, park_raw, strict=True)
            ]
        )
        self.torque_off_on_exit = torque_off_on_exit
        self._robot: Any = None

    def to_q(self, raw: dict[str, float]) -> np.ndarray:
        return np.array(
            [raw_to_joint_position(n, raw[f"{n}.pos"], self._ranges[n], self.mapping) for n in JOINT_NAMES]
        )

    def to_raw(self, q_full: np.ndarray) -> dict[str, float]:
        return {
            f"{n}.pos": joint_position_to_raw(n, float(q), self._ranges[n], self.mapping)
            for n, q in zip(JOINT_NAMES, q_full, strict=True)
        }

    def open(self) -> None:
        if self._robot is not None:
            return
        from lerobot_robot_nexarm.nexarm_follower import NexArmFollower, NexArmFollowerConfig

        config = NexArmFollowerConfig(
            port=self.port,
            # The runner holds poses for seconds without commands; idle relax would drop the raised arm.
            idle_timeout_s=0.0,
            disable_torque_on_disconnect=self.torque_off_on_exit,
            # The runner streams steps of about 10 ticks; anything far larger is a bug, so clip it.
            max_relative_target=60.0,
            # An arm joint held 200 ticks (17 deg) off its target for 20 reads is a collision: stop.
            max_tracking_error=200.0,
        )
        robot = NexArmFollower(config)
        robot.connect(calibrate=False)
        self._robot = robot

    def close(self) -> None:
        if self._robot is not None:
            try:
                self._robot.disconnect()
            finally:
                self._robot = None
            if not self.torque_off_on_exit:
                print(
                    "Follower torque left on at the park pose; lower the arm before turning it off.",
                    flush=True,
                )

    def get_joint_pos(self) -> np.ndarray:
        if self._robot is None:
            raise RuntimeError("NexArm follower is not open.")
        return self.to_q(self._robot.get_observation())

    def command_joint_pos(self, q_full: np.ndarray) -> None:
        if self._robot is None:
            raise RuntimeError("NexArm follower is not open.")
        self._robot.send_action(self.to_raw(clib.validate_finite_array(q_full, "q_full", ndim=1, length=6)))

    def read_still(self) -> np.ndarray:
        """Arm joint angles (rad), read without turning the servos on or commanding them."""
        bus = NexArmMotorsBus(port=self.port)
        bus.connect()
        try:
            bus.enter_lerobot_mode()
            # The first replies after entering the mode can be garbage: wait for two that agree.
            previous = bus.read_positions()
            for _ in range(5):
                raw = bus.read_positions()
                if max(abs(a - b) for a, b in zip(raw, previous, strict=True)) <= 20:
                    return self.to_q({f"{n}.pos": float(r) for n, r in zip(JOINT_NAMES, raw, strict=True)})[
                        : self.arm_dof
                    ]
                previous = raw
            raise RuntimeError(f"Joint readings on {self.port} do not settle; is the arm moving?")
        finally:
            bus.exit_lerobot_mode()
            bus.disconnect()

    def park_pose(self) -> np.ndarray:
        return self._park.copy()

    def open_end_effector(
        self, duration_s: float = 1.0, sleep_fn: Callable[[float], None] = time.sleep
    ) -> None:
        """Open the jaws smoothly, so the wrist camera sees their edges for the wireframe check."""
        q = self.get_joint_pos()
        start = q[-1]
        target = raw_to_joint_position("gripper", GRIPPER_OPEN_POS, self._ranges["gripper"])
        steps = max(1, round(duration_s / 0.03))
        for i in range(1, steps + 1):
            u = i / steps
            q[-1] = start + u * u * u * (10 + u * (-15 + 6 * u)) * (target - start)
            self.command_joint_pos(q)
            sleep_fn(0.03)


def check_park_path(kinematics: NexArmKinematics, q_start: np.ndarray, q_park: np.ndarray) -> None:
    """Refuse a straight joint move to park that dips toward the table."""
    heights = [kinematics.lowest_point(q_start + s * (q_park - q_start)) for s in np.linspace(0.0, 1.0, 50)]
    # An arm that starts lower than the clearance may still rise from there.
    if min(heights) < min(PARK_CLEARANCE_M, heights[0] - 0.002):
        raise SystemExit(
            f"Moving to park from here would bring the arm to {min(heights) * 100:.1f} cm above the table. "
            "Support the arm, turn its servos off, raise it by hand near the vendor Home pose and try again."
        )


def require_park(arm: NexArmArm) -> np.ndarray:
    """The measured arm pose, after checking that it is the park pose the sweep is planned from."""
    q = arm.read_still()
    off_deg = np.degrees(q - arm.park_pose())
    if np.abs(off_deg).max() > PARK_TOLERANCE_DEG:
        joints = ", ".join(f"{n} {d:+.1f}" for n, d in zip(ARM_JOINTS, off_deg, strict=True))
        raise SystemExit(f"The arm is not at the park pose (degrees off: {joints}). Run `park` first.")
    return q


def run_park(arm: NexArmArm, kinematics: NexArmKinematics, max_vel_rad_s: float) -> None:
    """Move slowly to the look-down park pose, after a typed confirmation, and stay there energised."""
    q_start, q_park = arm.read_still(), arm.park_pose()
    check_park_path(kinematics, q_start, q_park)
    for name, start, goal in zip(ARM_JOINTS, np.degrees(q_start), np.degrees(q_park), strict=True):
        print(f"{name:<14} {start:+7.1f} -> {goal:+7.1f} deg")
    print("The path is checked against the table only: clear everything else and keep a hand on the power.")
    if input("Type YES to move the arm to park: ").strip() != "YES":
        raise SystemExit("Cancelled; the arm did not move.")
    arm.open()
    try:
        cr.move_arm_smooth(arm, q_park, joint_limits=kinematics.joint_limits(), max_vel_rad_s=max_vel_rad_s)
        cr.wait_settled(arm)
        off_deg = np.degrees(arm.get_joint_pos()[: arm.arm_dof] - q_park)
        print(f"At park, largest joint error {np.abs(off_deg).max():.1f} deg.")
    finally:
        arm.close()


def run_check(ports: Sequence[str], cameras: Sequence[Any], spec: Any, session_dir: Path) -> int:
    """Report the serial ports and what each camera sees of the board, without any motion."""
    ok = True
    for port in ports:
        bus = NexArmMotorsBus(port=port)
        try:
            bus.connect()
            # Only the follower answers with a three-part version; the leader sends a single byte.
            version = bus.read_firmware_version()
        except OSError as error:
            ok = False
            print(f"FAIL {port}: {error}")
            continue
        finally:
            bus.disconnect()
        if version is not None:
            print(f"OK   {port}: follower, firmware {'.'.join(map(str, version))}")
        else:
            print(f"??   {port}: leader, or a follower still in bridge mode (power-cycle it to tell)")
    for camera in cameras:
        try:
            camera.open()
            try:
                camera.flush(10)
                image, _ = camera.read()
            finally:
                camera.close()
        except (TimeoutError, RuntimeError, OSError) as error:
            ok = False
            print(f"FAIL {camera.name}: {error}")
            continue
        path = clib.atomic_write_image(session_dir / f"check_{camera.name}.png", image)
        corners = clib.detect_charuco(image, spec).n_corners
        lens = "measured" if camera.intrinsics else "not measured yet (wave-calibrate)"
        print(f"OK   {camera.name}: {corners} board corners (6 needed), lens {lens}, {path}")
    return 0 if ok else 1


def workcell_clearance(xml_path: Path = WORKCELL_XML) -> Callable[[np.ndarray], bool]:
    """Whether an arm pose, jaws open, stays clear of itself, the table, the frame and the fixed cameras."""
    model = mujoco.MjModel.from_xml_path(str(resolve_model_path(xml_path)))
    data = mujoco.MjData(model)
    bodies = np.array([model.body(int(b)).name for b in model.geom_bodyid])
    solid = model.geom_contype > 0
    fixed = np.isin(bodies, ("world", "workcell"))
    bowls = np.char.startswith(bodies, "bowl")
    turret = np.isin(bodies, ("base_link", "link_1"))  # stands on the frame and only pans
    moving = solid & ~fixed & ~bowls & ~turret
    hand = moving & ~np.isin(bodies, ("link_2", "link_3"))
    pairs = [
        (int(a), int(b), gap)
        for mine, theirs, gap in (
            (moving, solid & fixed, WORKCELL_CLEARANCE_M),
            (hand, solid & turret, TURRET_CLEARANCE_M),
        )
        for a in np.flatnonzero(mine)
        for b in np.flatnonzero(theirs)
    ]
    radius = np.linalg.norm(model.geom_size, axis=1)[moving]
    joints = [model.joint(MUJOCO_JOINTS[n]).qposadr[0] for n in ARM_JOINTS]
    jaws = [
        model.joint(j).qposadr[0]
        for j in range(model.njnt)
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE
    ]

    def clear(q_arm: np.ndarray) -> bool:
        data.qpos[:] = model.qpos0
        data.qpos[joints] = q_arm
        data.qpos[jaws] = model.jnt_range[model.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE, 1]
        mujoco.mj_fwdPosition(model, data)
        # Contacts miss boxes that are near but do not touch, so they only tell when the arm hits itself.
        if any(moving[c.geom].any() and not (fixed | bowls)[c.geom].any() for c in data.contact[: data.ncon]):
            return False
        if any(mujoco.mj_geomDistance(model, data, a, b, gap, None) < gap for a, b, gap in pairs):
            return False
        spots = data.geom_xpos[moving]
        # Top camera above, front camera ahead, leader arm to the side: not in the scene's collision model.
        return bool(
            (spots[:, 2] + radius).max() < 0.66
            and (spots[:, 1] - radius).min() > -0.50
            and (spots[:, 0] + radius).max() < 0.27
        )

    return clear


def path_is_clear(clear: Callable[[np.ndarray], bool], q_from: np.ndarray, q_to: np.ndarray) -> bool:
    steps = max(2, int(np.ceil(np.degrees(np.abs(q_to - q_from).max()) / 2)) + 1)
    return all(clear(q_from + s * (q_to - q_from)) for s in np.linspace(0.0, 1.0, steps))


def _project(points: np.ndarray, t_cam_points: np.ndarray, lens: Sequence[float]) -> np.ndarray:
    """Pixels of 3D points through a lens ``(f, cx, cy, k1, k2)``."""
    f, cx, cy, k1, k2 = lens
    k = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64)
    pixels, _ = cv2.projectPoints(
        points, *clib.rvec_tvec_from_se3(t_cam_points), k, np.array([k1, k2, 0, 0, 0.0])
    )
    return pixels.reshape(-1, 2)


def estimate_wrist_start(
    kinematics: NexArmKinematics, q_arm: np.ndarray, det: Any, spec: Any, board_xy_yaw: np.ndarray
) -> dict[str, Any]:
    """Rough wrist lens and mount from one view of the board, to plan the sweep with.

    The camera's height comes from the joint angles and the board's place on the table from the top camera; the
    rig's camera looks about 25 degrees away from the CAD mount, so the model alone would aim it past the board.
    """
    if det.n_corners < 16:
        raise SystemExit(
            f"The wrist camera sees {det.n_corners} board corners, 16 needed: raise the arm over it."
        )
    points = spec.corner_obj_points()
    centre = points.mean(axis=0)
    t_base_ee, t_ee_cam = kinematics.fk(q_arm), kinematics.t_ee_cam_prior()

    def poses(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        turn, _ = cv2.Rodrigues(np.array([0, 0, board_xy_yaw[2] + x[11]]))
        board = clib.make_se3(turn @ GL_TO_CV, np.zeros(3))
        board[:3, 3] = [board_xy_yaw[0] + x[9], board_xy_yaw[1] + x[10], 0.002]
        board[:3, 3] -= board[:3, :3] @ centre
        mount = clib.make_se3(t_ee_cam[:3, :3] @ cv2.Rodrigues(x[3:6])[0], t_ee_cam[:3, 3] + x[6:9])
        return mount, board

    def residuals(x: np.ndarray) -> np.ndarray:
        mount, board = poses(x)
        pixels = _project(
            points[det.corner_ids],
            clib.invert_se3(t_base_ee @ mount) @ board,
            (400 * x[0], 320, 240, x[1], x[2]),
        )
        # Loose knowledge: mount position 1 cm, board place 2 cm, and a lens no fit from one view may invent.
        known = [
            *(x[6:9] / 0.01),
            *(x[9:11] / 0.02),
            x[11] / 0.05,
            (x[0] - 1.05) / 0.2,
            (x[1] + 0.3) / 0.2,
            x[2] / 0.1,
        ]
        return np.r_[(pixels - np.reshape(det.corners_px, (-1, 2))).ravel(), known]

    # A negative focal length with a half-turned camera draws the same picture, so keep it positive.
    bounds = np.full((2, 12), [[-np.inf], [np.inf]])
    bounds[:, 0] = 0.4, 2.5
    fits = [
        least_squares(residuals, np.r_[1.05, -0.3, 0, tilt, np.zeros(6)], bounds=bounds, x_scale="jac")
        for tilt in ([0.0, 0, 0], [0.45, 0, 0], [-0.45, 0, 0])
    ]
    fit = min(fits, key=lambda s: s.cost)
    error = float(np.sqrt(2 * np.mean(fit.fun[: 2 * det.n_corners] ** 2)))
    turned = float(np.degrees(np.linalg.norm(fit.x[3:6])))
    if error > 4.0 or turned > 45:
        raise SystemExit(
            f"The wrist view does not fit the arm's pose ({error:.1f} px, camera turned {turned:.0f} deg from the "
            "model): is the board flat on the table, and has nothing moved?"
        )
    mount, board = poses(fit.x)
    return {
        "lens": [400 * fit.x[0], 320.0, 240.0, fit.x[1], fit.x[2]],
        "T_ee_cam": mount.tolist(),
        "T_base_board": board.tolist(),
        "q_start": np.asarray(q_arm).tolist(),
        "rmse_px": error,
    }


def plan_wrist_sweep(
    kinematics: NexArmKinematics,
    start: dict[str, Any],
    spec: Any,
    clear: Callable[[np.ndarray], bool],
    n_poses: int = 24,
    seed: int = 0,
) -> dict[str, Any]:
    """Arm poses that measure the wrist lens and mount together, and a collision-checked order to visit them.

    The runner's planner aims by IK and finds 8 poses with the rig's camera, too alike to measure anything. This
    draws joint angles instead and greedily takes the views that add most information about lens, mount and board.
    """
    rng = np.random.default_rng(seed)
    points, lens = spec.corner_obj_points(), np.array(start["lens"])
    q_start, t_ee_cam, board = (np.array(start[k]) for k in ("q_start", "T_ee_cam", "T_base_board"))
    floor = board[2, 3] + cr.TABLE_CLEARANCE_M + 0.01

    def safe(q: np.ndarray) -> bool:
        # The runner refuses a gripper or camera lower than this, so plan above it.
        t_base_ee = kinematics.fk(q)
        return min(t_base_ee[2, 3], (t_base_ee @ t_ee_cam)[2, 3]) > floor and clear(q)

    if not safe(q_start):
        raise SystemExit(
            "The arm is too close to itself, the table or the frame: raise it by hand and try again."
        )
    low, high = kinematics.joint_limits()
    low, high = low + 0.1, high - 0.1
    # The wrist camera's cable allows a quarter turn each way; the board is in front of the base.
    low[0], high[0] = -np.radians(45), np.radians(45)
    low[4], high[4] = max(low[4], q_start[4] - np.pi / 2), min(high[4], q_start[4] + np.pi / 2)

    def view(q: np.ndarray) -> np.ndarray | None:
        """Mask of the corners in view, or None when the pose is of no use."""
        t_base_cam = kinematics.fk(q) @ t_ee_cam
        if t_base_cam[2, 2] > -0.45:
            return None
        t_cam_board = clib.invert_se3(t_base_cam) @ board
        seen = points @ t_cam_board[:3, :3].T + t_cam_board[:3, 3]
        if seen[:, 2].min() < 0.15 or seen[:, 2].max() > 0.45:
            return None
        pixels = _project(points, t_cam_board, lens)
        # The jaws hide the image below row 360, and the lens model folds back past 45 degrees off axis.
        inside = (np.abs(pixels - [320, 185]) < [300, 170]).all(axis=1)
        inside &= np.hypot(seen[:, 0], seen[:, 1]) < seen[:, 2]
        return inside if inside.sum() >= 14 else None

    candidates = []
    for q in rng.uniform(low, high, size=(150_000, 5)):
        inside = view(q)
        if inside is not None and safe(q):
            candidates.append((q, inside))
            if len(candidates) == 1500:
                break
    if len(candidates) < n_poses:
        raise SystemExit(
            f"Only {len(candidates)} arm poses see the board: move it closer to 0.2-0.3 m from the base."
        )

    unit = np.r_[np.full(12, 0.05), 60, 20, 20, 0.2, 0.2]  # what is already known of mount, board and lens
    step = np.r_[np.full(12, 1e-5), 1e-2, 1e-2, 1e-2, 1e-4, 1e-4]

    def information(q: np.ndarray, inside: np.ndarray) -> np.ndarray:
        def pixels(x: np.ndarray) -> np.ndarray:
            t_cam_board = clib.invert_se3(kinematics.fk(q) @ t_ee_cam @ clib.se3_exp(x[:6])) @ board
            return _project(points[inside], t_cam_board @ clib.se3_exp(x[6:12]), lens + x[12:]).ravel()

        base = pixels(np.zeros(17))
        jac = np.stack([(pixels(row) - base) / h for row, h in zip(np.diag(step), step, strict=True)], axis=1)
        # Servo error moves a whole view by about 3 px, so more corners do not make it more certain.
        return (jac * unit).T @ (jac * unit) / (9 * inside.mean())

    gains = np.array([information(q, inside) for q, inside in candidates])
    total, chosen = np.eye(17), []
    for _ in range(n_poses):
        score = np.linalg.slogdet(total + gains)[1]
        score[chosen] = -np.inf
        chosen.append(int(np.argmax(score)))
        total = total + gains[chosen[-1]]

    # Nearest pose first. The runner goes straight back to the start when it is stopped, so check that way too.
    left = [candidates[i][0] for i in chosen]
    left = [q for q in left if path_is_clear(safe, q, q_start)]
    order = [q_start]
    while left:
        left.sort(key=lambda q: np.abs(q - order[-1]).max())
        index = next((i for i, q in enumerate(left) if path_is_clear(safe, order[-1], q)), None)
        if index is None:
            break
        order.append(left.pop(index))
    q_poses = np.array(order[1:])
    if len(q_poses) < 16:
        raise SystemExit(
            f"Only {len(q_poses)} arm poses can be reached safely, 16 needed: move the board and retry."
        )
    views = [view(q) for q in q_poses]
    tilt = np.degrees([np.arccos(-(kinematics.fk(q) @ t_ee_cam)[2, 2]) for q in q_poses])
    return {
        "q_poses": q_poses,
        "tilt_deg": tilt,
        "max_tilt_deg": float(tilt.max()),
        "grid_coverage": float(np.mean([v.mean() for v in views if v is not None])),
        "joint_spans_deg": np.degrees(np.ptp(q_poses, axis=0)).tolist(),
        "warnings": [],
    }


def fit_wide_lens(
    detections: Sequence[Any], spec: Any, img_wh: tuple[int, int], *, prior_k: np.ndarray | None = None
) -> dict[str, Any]:
    """Wrist lens from the sweep's views alone, so an arm that differs from its model cannot distort it.

    One focal length, the optical centre and two radial terms: with a slightly curled board the full model's
    extra terms made it up to three times wrong in simulation.
    """
    points = spec.corner_obj_points()
    seen = [d for d in detections if d.n_corners >= 8]
    if len(seen) < 8:
        raise ValueError(f"The wrist camera saw the board in {len(seen)} sweep poses, 8 needed.")
    objects = [points[d.corner_ids].astype(np.float32).reshape(-1, 1, 3) for d in seen]
    images = [np.asarray(d.corners_px, dtype=np.float32).reshape(-1, 1, 2) for d in seen]
    width, height = img_wh
    guess = np.array([[0.7 * width, 0, width / 2], [0, 0.7 * width, height / 2], [0, 0, 1]])
    rmse, k, d, _, _ = cv2.calibrateCamera(
        objects,
        images,
        (width, height),
        guess,
        np.array([-0.3, 0.05, 0, 0, 0]),
        flags=cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_ZERO_TANGENT_DIST
        | cv2.CALIB_FIX_K3,
    )
    coverage, _ = clib.grid_coverage_score([i.reshape(-1, 2) for i in images], (width, height))
    return {
        "K": k,
        "D": d.reshape(-1),
        "width": width,
        "height": height,
        "reproj_rmse_px": float(rmse),
        "n_views": len(seen),
        "grid_coverage": coverage,
    }


def reject_bad_result(session_dir: Path) -> None:
    """Rename a solution whose board misses the pictures, so that no later step can write it to the sim."""
    path = session_dir / "calibration_result.json"
    error = json.loads(path.read_text(encoding="utf-8")).get("eye_in_hand", {}).get("reproj_rmse_px", np.inf)
    if error > MAX_SWEEP_RMSE_PX:
        path.replace(path.with_suffix(".rejected"))
        raise SystemExit(
            f"REJECTED: the board misses the pictures by {error:.1f} px, above {MAX_SWEEP_RMSE_PX:.0f}. The arm "
            "does not move like its model: check for loose screws and play, or a board or camera that moved."
        )


def use_wrist_start(session_dir: Path, kinematics: NexArmKinematics) -> dict[str, Any] | None:
    """Continue a session whose wrist lens comes from the sweep: set its planned mount and lens fit, if it is one."""
    path = session_dir / "wrist_start.json"
    if not path.is_file():
        return None
    start = json.loads(path.read_text(encoding="utf-8"))
    kinematics._t_ee_cam = np.array(start["T_ee_cam"])
    clib.calibrate_intrinsics_from_detections = fit_wide_lens
    return start


def locate_board(camera: Any, spec: Any) -> np.ndarray:
    """Board centre on the table and its yaw (x, y, rad) from the top camera, at its pose in the sim scene."""
    camera.open()
    try:
        camera.flush(10)
        image, _ = camera.read()
        k, d = np.array(camera.intrinsics["K"]), np.array(camera.intrinsics["D"])
    finally:
        camera.close()
    det = clib.detect_charuco(image, spec, k, d)
    if det.t_cam_board is None or det.n_corners < 8:
        raise SystemExit(
            f"The top camera sees {det.n_corners} board corners, 8 needed: move the arm off the board."
        )
    model = mujoco.MjModel.from_xml_path(str(resolve_model_path(WORKCELL_XML)))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    top = data.camera("top")
    t_base_cam = clib.make_se3(top.xmat.reshape(3, 3) @ GL_TO_CV, top.xpos)
    t_base_board = t_base_cam @ det.t_cam_board
    x, y, *_ = t_base_board @ np.r_[spec.corner_obj_points().mean(axis=0), 1]
    return np.array([x, y, np.arctan2(t_base_board[1, 0], t_base_board[0, 0])])


def export_observations(session_dir: Path) -> Path:
    """Write the session's board corners as ``observations.json`` for ``roboras_calibrate.py fit-from-charuco``.

    That fit models each camera as a centred pinhole, like MuJoCo, so the pixels are undistorted onto one with
    the measured fy.
    """
    result = json.loads((session_dir / "calibration_result.json").read_text(encoding="utf-8"))
    if "eye_in_hand" not in result:
        raise SystemExit("The wrist camera saw the board in too few poses to solve; see the report above.")
    info = json.loads((session_dir / "session_info.json").read_text(encoding="utf-8"))
    sweep = json.loads((session_dir / "sweep/samples.json").read_text(encoding="utf-8"))
    intrinsics = charuco_session_intrinsics(session_dir)
    spec = clib.CharucoBoardSpec.from_dict(info["board_spec"])
    t_base_board = np.asarray(result["eye_in_hand"]["T_base_board"], dtype=np.float64)
    points = spec.corner_obj_points() @ t_base_board[:3, :3].T + t_base_board[:3, 3]
    observations: list[dict[str, Any]] = []

    def observe(
        camera: str, cluster_id: str, image_path: Path, q_arm: Sequence[float]
    ) -> dict[str, Any] | None:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        k = np.asarray(intrinsics[camera]["K"], dtype=np.float64).reshape(3, 3)
        d = np.asarray(intrinsics[camera].get("D", np.zeros(5)), dtype=np.float64).reshape(-1)
        detection = clib.detect_charuco(image, spec, k, d)
        if detection.t_cam_board is None:
            return None
        height, width = image.shape[:2]
        pinhole = np.array([[k[1, 1], 0.0, width / 2], [0.0, k[1, 1], height / 2], [0.0, 0.0, 1.0]])
        corners = np.asarray(detection.corners_px, dtype=np.float64).reshape(-1, 1, 2)
        return {
            "cluster_id": cluster_id,
            "camera": camera,
            "q_arm": list(q_arm),
            "points_world": points[np.asarray(detection.corner_ids).reshape(-1)].tolist(),
            "uv": cv2.undistortPoints(corners, k, d, P=pinhole).reshape(-1, 2).tolist(),
            "width": width,
            "height": height,
        }

    for sample in sweep["samples"]:
        if sample["stage"] == "park":  # the solver leaves it out too
            continue
        seen = observe(
            sweep["camera"], sample["image"], session_dir / "sweep" / sample["image"], sample["q_mid"]
        )
        if seen:
            observations.append(seen)
    for camera in info["world_cameras"]:
        name = camera["name"]
        if name not in intrinsics:
            continue
        # The frames of a fixed camera repeat one view of a still board, so the clearest one stands for them.
        views = [
            observe(name, name, session_dir / f"world_{name}" / f, info["q_park"]) for f in camera["images"]
        ]
        best = max((v for v in views if v), key=lambda v: len(v["uv"]), default=None)
        if best:
            observations.append(best)
    path = session_dir / "observations.json"
    path.write_text(json.dumps(observations), encoding="utf-8")
    return path


class Webcam(cr.V4L2CameraStream):
    """A webcam that is ready once open: the front C270 sends black frames for about its first second.

    Data lost on the USB bus slides the rest of a raw YUYV frame sideways, and recent kernels still deliver such
    frames. The wrist camera's own jaws show it: they are dark and always in the same place at the bottom.
    """

    _jaws: np.ndarray | None = None

    def open(self) -> None:
        if self._worker is not None:
            return
        super().open()
        ready = time.monotonic() + 2.0
        try:
            strips = []
            while time.monotonic() < ready:
                strips.append(super().read()[0][-20:].mean(axis=2))
        except Exception:
            self.close()
            raise
        jaws = np.median(strips[len(strips) // 2 :], axis=0) < 50
        self._jaws = jaws if self.name == WRIST_CAMERA and jaws.mean() > 0.1 else None

    def read(self) -> tuple[np.ndarray, float]:
        for _ in range(10):
            image, stamp = super().read()
            if self._jaws is None or (image[-20:].mean(axis=2)[self._jaws] > 80).mean() < 0.03:
                return image, stamp
        # Ten in a row is not a glitch: something really moved in front of the jaws.
        self._jaws = None
        return image, stamp


def fit_oblique_lens(
    detections: Sequence[Any], spec: Any, img_wh: tuple[int, int], *, prior_k: np.ndarray | None = None
) -> dict[str, Any]:
    """Lens of a fixed camera from a board lying flat at several places on the table it looks at obliquely.

    Boards in one plane cannot separate the full lens model, so this fits what MuJoCo has, one focal length
    with the image centre as the optical centre, plus the first radial distortion term. All boards share the
    table's plane, so a board held by hand or curled raises the error instead of bending the focal length.
    """
    points = spec.corner_obj_points()
    seen = [d for d in detections if d.n_corners >= 12]
    if len(seen) < 4:
        raise ValueError(f"Need 4 views with at least 12 corners, got {len(seen)}.")
    objects = [points[d.corner_ids].astype(np.float32).reshape(-1, 1, 3) for d in seen]
    images = [np.asarray(d.corners_px, dtype=np.float32).reshape(-1, 1, 2) for d in seen]
    width, height = img_wh
    guess = np.array([[width, 0, width / 2], [0, width, height / 2], [0, 0, 1]], dtype=np.float64)
    _, k, d, rotations, translations = cv2.calibrateCamera(
        objects,
        images,
        (width, height),
        guess,
        np.zeros(5),
        flags=cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_PRINCIPAL_POINT
        | cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_ZERO_TANGENT_DIST
        | cv2.CALIB_FIX_K2
        | cv2.CALIB_FIX_K3,
    )
    tilts = [np.degrees(np.arccos(min(1.0, abs(cv2.Rodrigues(r)[0][2, 2])))) for r in rotations]
    if np.median(tilts) < 25:
        raise ValueError("The camera looks too straight down at the table to measure its lens this way.")

    # Refine with the first board's plane as the table: every other board only slides and turns in it.
    table, origin = cv2.Rodrigues(rotations[0])[0], translations[0].reshape(3)
    slides = []
    for r, t in zip(rotations[1:], translations[1:], strict=True):
        turn = table.T @ cv2.Rodrigues(r)[0]
        slides.append([*(table.T @ (t.reshape(3) - origin))[:2], np.arctan2(turn[1, 0], turn[0, 0])])

    def residuals(x: np.ndarray) -> np.ndarray:
        camera = np.array([[x[0] * width, 0, width / 2], [0, x[0] * width, height / 2], [0, 0, 1]])
        errors = []
        for (dx, dy, turn), board, image in zip(
            [(0.0, 0.0, 0.0), *x[8:].reshape(-1, 3)], objects, images, strict=True
        ):
            c, s = np.cos(turn), np.sin(turn)
            flat = board.reshape(-1, 3) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [dx, dy, 0]
            seen_px, _ = cv2.projectPoints(flat, x[2:5], x[5:8], camera, np.array([x[1], 0, 0, 0, 0]))
            errors.append((seen_px - image).ravel())
        return np.concatenate(errors)

    start = [k[0, 0] / width, d.ravel()[0], *rotations[0].ravel(), *origin, *np.ravel(slides)]
    fit = least_squares(residuals, start, x_scale="jac")
    k = np.array([[fit.x[0] * width, 0, width / 2], [0, fit.x[0] * width, height / 2], [0, 0, 1]])
    d = np.array([fit.x[1], 0, 0, 0, 0])
    rmse = np.sqrt(2 * np.mean(fit.fun**2))
    coverage, _ = clib.grid_coverage_score([i.reshape(-1, 2) for i in images], (width, height))
    return {
        "K": k,
        "D": d.reshape(-1),
        "width": width,
        "height": height,
        "reproj_rmse_px": float(rmse),
        "n_views": len(seen),
        "grid_coverage": coverage,
    }


class StillGate:
    """Takes a view once a flat board has lain still for a second, which a board held by hand rarely does."""

    # The rig's board measures 0.2 px from a plane when flat and 0.9 px when its paper has curled.
    def __init__(self, hold_s: float = 1.0, max_motion_px: float = 0.7, *, max_curl_px: float) -> None:
        self.hold_s = hold_s
        self.max_motion_px = max_motion_px
        self.max_curl_px = max_curl_px
        self._corners: dict[int, np.ndarray] = {}
        self._since = self._last = -np.inf

    def __call__(
        self, state: Any, _gate: Any, det: Any, _center: Any, _img_wh: Any, *, now_s: float
    ) -> dict[str, Any]:
        corners = dict(
            zip(np.ravel(det.corner_ids).tolist(), np.reshape(det.corners_px, (-1, 2)), strict=True)
        )
        motion = [
            np.linalg.norm(corners[i] - self._corners[i]) for i in corners.keys() & self._corners.keys()
        ]
        if len(motion) < 6 or np.median(motion) > self.max_motion_px or now_s - self._last > 0.5:
            self._corners, self._since = corners, now_s
        self._last = now_s
        held = (now_s - self._since) / self.hold_s
        reason, curl = "Lay the board flat, show all of it and take your hands off", 0.0
        if len(corners) >= 12:
            plane = state.spec.corner_obj_points()[list(corners), :2].astype(np.float32).reshape(-1, 1, 2)
            image = np.array(list(corners.values()), dtype=np.float32).reshape(-1, 1, 2)
            homography, _ = cv2.findHomography(plane, image)
            error = cv2.perspectiveTransform(plane, homography) - image
            curl = float(np.sqrt(2 * np.mean(error**2)))
            if curl > self.max_curl_px:
                reason = f"The board is curled ({curl:.1f} px, at most {self.max_curl_px:.1f}): flatten it"
        capture = held >= 1 and len(corners) >= 12 and curl <= self.max_curl_px
        return {
            "capture": capture,
            "gate_status": "captured" if capture else "settling",
            "gate_reason": reason,
            "hold_progress": min(1.0, held),
            "alignment": None,
            "tilted_inc": 1,
        }


def _show_instruction(instruction: str) -> None:
    """Replace the dashboard's guided targets, which it draws even when guiding is off."""
    import wave_dashboard

    page = wave_dashboard._DASHBOARD_HTML
    for old, new in (
        (
            "} else if (s.guidance) {",
            "} else if (s.guided === false) {\n"
            f"    pMain.textContent = {json.dumps(instruction)};\n    pHint.textContent = '';\n"
            "  } else if (s.guidance) {",
        ),
        ("'Move to next blue target'", "'Move the board to a new place'"),
    ):
        if page.count(old) != 1:
            raise RuntimeError(f"The ChArUco skill's dashboard changed: {old!r} not found once.")
        page = page.replace(old, new)
    wave_dashboard._DASHBOARD_HTML = page

    # Drop the target from the data too: a tab left open from an earlier session still runs the old page.
    get_state = wave_dashboard.WaveDashboardState.get_state_json

    def without_target(self: Any) -> dict[str, Any]:
        state = get_state(self)
        return state if state["guided"] else {**state, "guidance": None}

    wave_dashboard.WaveDashboardState.get_state_json = without_target


def _lighten_dashboard_video() -> None:
    """Make the dashboard usable over a slow link: small live frames, each fetched after the last one arrived.

    Its own stream queues frames, which showed the board seconds late over the lab's Wi-Fi. Captured views and
    the fit keep the full image.
    """
    import wave_dashboard

    encode = wave_dashboard._encode_jpeg

    def encode_small(image: np.ndarray, quality: int = 82) -> bytes:
        if quality == 80:  # the live frame; thumbnails and captured views ask for other qualities
            return encode(cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), 45)
        return encode(image, quality)

    wave_dashboard._encode_jpeg = encode_small
    page = wave_dashboard._DASHBOARD_HTML
    page = page.replace('src="/stream.mjpg"', 'src="/frame.jpg"')
    page = page.replace(
        "img.src = `/stream.mjpg?s=${sid}&t=${Date.now()}`;",
        "const next = () => { img.src = `/frame.jpg?s=${sid}&t=${Date.now()}`; };\n"
        "  img.onload = () => setTimeout(next, 40);\n  next();",
    )
    wave_dashboard._DASHBOARD_HTML = page.replace(
        "function toggleSound() {", "reloadStream('');\n\nfunction toggleSound() {", 1
    )


def parse_camera(spec: str, mount: str, args: argparse.Namespace, fourcc: str) -> Any:
    """``name=source[:intrinsics.json]``: an OpenCV index or path, or ``rs://[serial]``."""
    name, rest = spec.split("=", 1)
    if rest.startswith("rs://"):
        return cr.RealSenseCameraStream(
            name,
            serial=rest[5:] or None,
            mount=mount,
            width=640,
            height=480,
            fps=args.cam_fps,
            timeout_s=args.cam_timeout_s,
        )
    # Split at the last colon only before a .json path, so Windows drive letters survive.
    source, intrinsics_path = rest.rsplit(":", 1) if rest.endswith(".json") else (rest, "")
    intrinsics = clib.read_json_safe(intrinsics_path) if intrinsics_path else None
    return Webcam(
        name,
        int(source) if source.isdigit() else source,
        mount=mount,
        width=640,
        height=480,
        fps=args.cam_fps,
        intrinsics=intrinsics,
        fourcc=fourcc or None,
        timeout_s=args.cam_timeout_s,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    def board_args(p: argparse.ArgumentParser) -> None:
        clib.add_board_args(p)
        p.set_defaults(**BOARD_DEFAULTS)

    def camera_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--cam-fps", type=int, default=30)
        p.add_argument("--cam-timeout-s", type=float, default=cr.DEFAULT_CAM_TIMEOUT_S)

    def pose_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--port", default="/dev/ttyUSB1", help="Follower serial port")
        p.add_argument("--xml-path", type=Path, default=DEFAULT_XML)
        p.add_argument("--mapping", type=Path, default=DEFAULT_JOINT_MAPPING_PATH)
        p.add_argument("--park-raw", type=float, nargs=len(ARM_JOINTS), default=list(DEFAULT_PARK_RAW))

    def arm_args(p: argparse.ArgumentParser) -> None:
        board_args(p)
        pose_args(p)
        camera_args(p)
        # The rig's front C270 streams MJPG and the icSpring wrist camera YUYV (its native format, "").
        p.add_argument("--world-fourcc", default="MJPG")
        p.add_argument("--wrist-fourcc", default="")
        # The standard mapping is probed to about a degree; looser offsets trade off against the camera mount.
        p.add_argument("--joint-offset-sigma-deg", type=float, default=0.5)
        p.add_argument("--session-dir", default="outputs/charuco/session")
        p.add_argument("--wrist-cam", default="wrist=1")
        p.add_argument("--world-cam", action="append", default=[])

    p_board = sub.add_parser("generate-board", help="Write the exact-scale board PDF")
    board_args(p_board)
    p_board.add_argument("--output", default="outputs/charuco/board_a4.pdf")
    p_board.add_argument("--paper", choices=("a4", "letter"), default="a4")
    p_board.add_argument("--dpi", type=int, default=300)

    p_wave = sub.add_parser("wave-calibrate", help="Lens of a fixed camera, board waved by hand (no motion)")
    board_args(p_wave)
    camera_args(p_wave)
    p_wave.add_argument("--camera", required=True)
    p_wave.add_argument("--fourcc", default="MJPG", help='"" for the wrist camera\'s native YUYV')
    p_wave.add_argument("--output-dir", default="outputs/charuco/session")
    p_wave.add_argument(
        "--free",
        action="store_true",
        help="Accept any new sharp view instead of guiding the board to near, middle and far targets",
    )
    p_wave.add_argument(
        "--flat",
        action="store_true",
        help="Fixed oblique camera: slide the board flat over the table; each view is taken once it lies still",
    )
    p_wave.add_argument(
        "--max-curl-px", type=float, default=0.5, help="With --flat: how far the board may be from a plane"
    )
    cr.add_wave_calibrate_args(p_wave)
    cr.add_dashboard_args(p_wave)

    p_check = sub.add_parser("check", help="Report ports and what each camera sees (no motion)")
    arm_args(p_check)
    p_check.add_argument("--leader-port", default="/dev/ttyUSB0")

    p_park = sub.add_parser("park", help="Move slowly to the look-down park pose, after a typed YES")
    pose_args(p_park)
    p_park.add_argument("--max-vel-rad-s", type=float, default=0.25)

    p_discover = sub.add_parser("discover", help="Detect the board and plan an IK-verified sweep (no motion)")
    arm_args(p_discover)
    # In simulation, 14 poses with 60 deg of wrist roll left the hand-eye solve without enough rotation;
    # 20 poses with 90 deg of roll and 55 deg of board tilt recovered the wrist camera to about a millimetre.
    p_discover.add_argument("--target-poses", type=int, default=20)
    p_discover.add_argument("--max-wrist-roll-deg", type=float, default=90.0)
    p_discover.add_argument("--max-tilt-deg", type=float, default=cr.HARD_MAX_TILT_DEG)
    p_discover.add_argument("--board-hint-xyz", type=float, nargs=3, default=None)

    p_sweep = sub.add_parser("sweep-capture", help="Run the planned sweep on the follower and solve")
    arm_args(p_sweep)
    p_sweep.add_argument("--confirm-motion", action="store_true")
    p_sweep.add_argument("--max-vel-rad-s", type=float, default=cr.DEFAULT_MAX_VEL_RAD_S)
    p_sweep.add_argument("--wave-joint", type=int, nargs=2, default=None)
    p_sweep.add_argument("--with-repeatability", action="store_true")
    p_sweep.add_argument("--robot-cal", default="outputs/charuco/robot_calibration.json")
    p_sweep.add_argument(
        "--torque-off-on-exit",
        action="store_true",
        help="Turn the servos off after parking; only when the park pose rests on something",
    )

    p_solve = sub.add_parser("solve", help="Solve a captured session again, offline")
    p_solve.add_argument("--session-dir", default="outputs/charuco/session")
    p_solve.add_argument("--xml-path", type=Path, default=DEFAULT_XML)
    p_solve.add_argument("--robot-cal", default="outputs/charuco/robot_calibration.json")
    p_solve.add_argument("--joint-offset-sigma-deg", type=float, default=0.5)

    p_apply = sub.add_parser("apply-mjcf", help="Apply a ChArUco calibration_result.json to MJCF XMLs")
    p_apply.add_argument(
        "--result", type=Path, default=Path("outputs/charuco/session/calibration_result.json")
    )
    p_apply.add_argument(
        "--scene-xml",
        action="append",
        type=Path,
        default=None,
        help="Scene XML to update (repeatable; defaults to sim/description/mjcf/bowl_stack_scene.xml)",
    )
    p_apply.add_argument("--nexarm-xml", type=Path, default=DEFAULT_XML)
    p_apply.add_argument("--apply-wrist", action="store_true")
    p_apply.add_argument("--apply-table-z", action="store_true")
    p_apply.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.cmd == "apply-mjcf":
        result = json.loads(args.result.read_text(encoding="utf-8"))
        ws_cal = WorkspaceCalibration.from_charuco_result(
            result,
            xml_path=args.nexarm_xml,
            intrinsics_by_cam=charuco_session_intrinsics(args.result.parent),
        )
        scene_paths = args.scene_xml or [Path("sim/description/mjcf/bowl_stack_scene.xml")]
        changes = apply_workspace_to_mjcf(
            ws_cal,
            scene_paths,
            nexarm_xml_path=args.nexarm_xml if args.apply_wrist or args.apply_table_z else None,
            apply_wrist=args.apply_wrist,
            apply_table_z=args.apply_table_z,
            dry_run=args.dry_run,
        )
        for line in changes:
            print(line)
        return 0
    if args.cmd == "solve":
        kinematics = NexArmKinematics(args.xml_path, args.joint_offset_sigma_deg)
        use_wrist_start(Path(args.session_dir), kinematics)
        report = clib.solve_session(
            args.session_dir,
            robot_cal_path=args.robot_cal,
            fk_fn=kinematics.fk,
            xml_path=kinematics.xml_path,
            priors=kinematics.calibration_priors(),
        )
        print(clib.format_plain_english_report(report))
        reject_bad_result(Path(args.session_dir))
        export_observations(Path(args.session_dir))
        return 0
    if args.cmd == "park":
        kinematics = NexArmKinematics(args.xml_path)
        arm = NexArmArm(args.port, load_joint_mapping(args.mapping), kinematics, args.park_raw)
        run_park(arm, kinematics, args.max_vel_rad_s)
        return 0
    spec = clib.board_spec_from_args(args)
    if args.cmd == "generate-board":
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        print(f"Wrote {clib.generate_board_pdf(spec, args.output, paper=args.paper, dpi=args.dpi)}")
        print("Print at 100 % (Actual size) and check that the ruler bar measures 100.0 mm.")
        return 0
    if args.cmd == "wave-calibrate":
        _lighten_dashboard_video()
        if args.flat:
            import wave_dashboard

            clib.calibrate_intrinsics_from_detections = fit_oblique_lens
            wave_dashboard.evaluate_frame_for_capture = StillGate(max_curl_px=args.max_curl_px)
            _show_instruction(
                "Lay the board flat on the table, hands off, wait for the capture, then slide it"
            )
        elif args.free:
            _show_instruction("Show the sharp board from a new angle or place")
        result = cr.run_wave_calibrate(
            parse_camera(args.camera, "world", args, args.fourcc),
            spec,
            args.output_dir,
            target_views=args.target_views,
            min_coverage=args.min_coverage,
            max_rmse_px=args.max_rmse_px,
            min_sharpness=args.min_sharpness,
            min_center_shift_px=args.min_center_shift_px,
            max_duration_s=args.max_duration_s,
            dashboard=args.dashboard,
            dashboard_host=args.dashboard_host,
            dashboard_port=args.dashboard_port,
            dashboard_linger_s=args.dashboard_linger_s,
            guided=False if args.free or args.flat else None,
        )
        print(
            json.dumps({k: result.get(k) for k in ("saved_path", "overlay_path", "reproj_rmse_px")}, indent=2)
        )
        if result["reproj_rmse_px"] > args.max_rmse_px:
            # The runner saves its last fit even when it never converged; keep later steps from using it.
            saved = Path(result["saved_path"])
            saved.replace(saved.with_suffix(".rejected"))
            print(
                f"REJECTED: {result['reproj_rmse_px']:.2f} px, above {args.max_rmse_px:.2f}. Fix the board to "
                "something rigid and flat, hold it still for each view and run this step again."
            )
            return 1
        return 0

    mapping = load_joint_mapping(args.mapping)
    kinematics = NexArmKinematics(args.xml_path, args.joint_offset_sigma_deg)
    wrist = parse_camera(args.wrist_cam, "link", args, args.wrist_fourcc)
    world = [parse_camera(spec_str, "world", args, args.world_fourcc) for spec_str in args.world_cam]
    if args.cmd == "check":
        return run_check((args.leader_port, args.port), [*world, wrist], spec, Path(args.session_dir))
    arm = NexArmArm(
        args.port,
        mapping,
        kinematics,
        args.park_raw,
        getattr(args, "torque_off_on_exit", False),
    )
    session = Path(args.session_dir)
    # A lens file written by an earlier sweep is a result, not a measurement to start from.
    lens_from_sweep = wrist.intrinsics is None or wrist.intrinsics.get("source") == "sweep"
    if lens_from_sweep:
        wrist.intrinsics = None
        if args.cmd == "discover":
            tops = [camera for camera in world if camera.name == "top"]
            if not tops:
                raise SystemExit("Planning the sweep needs the top camera: --world-cam top=rs://")
            q_now = arm.read_still()
            board_xy_yaw = locate_board(tops[0], spec)
            wrist.open()
            try:
                wrist.flush(5)
                image, _ = wrist.read()
            finally:
                wrist.close()
            start = estimate_wrist_start(
                kinematics, q_now, clib.detect_charuco(image, spec), spec, board_xy_yaw
            )
            clib.atomic_write_json(session / "wrist_start.json", start)
            f, cx, cy, k1, k2 = start["lens"]
            wrist.intrinsics = {"K": [[f, 0, cx], [0, f, cy], [0, 0, 1]], "D": [k1, k2, 0, 0, 0]}
            clear = workcell_clearance()
            cr.plan_verified_sweep = lambda *_args, **_kwargs: plan_wrist_sweep(
                kinematics, start, spec, clear
            )
        started = use_wrist_start(session, kinematics)
        if started is None:
            raise SystemExit("Run `discover` first.")
        # The sweep starts from and returns to the pose the arm was raised to by hand.
        arm._park = np.array(started["q_start"])
    q_now = require_park(arm)
    if args.cmd == "discover":
        out = cr.run_discover(
            [wrist, *world],
            kinematics,
            spec,
            args.session_dir,
            q_now,
            base_type="fixed",
            target_poses=args.target_poses,
            wrist_roll_joint=-1,
            max_wrist_roll_deg=args.max_wrist_roll_deg,
            max_tilt_deg=args.max_tilt_deg,
            board_hint_xyz=args.board_hint_xyz,
        )
        print(cr.format_discover_summary(out, args.session_dir), flush=True)
        return 0
    report = cr.run_sweep_capture(
        arm,
        kinematics,
        wrist,
        world,
        spec,
        args.session_dir,
        base_type="fixed",
        confirm_motion=args.confirm_motion,
        max_vel_rad_s=args.max_vel_rad_s,
        # The lag wave leaves the checked path; `calibrate_sim.py` measures the lag from recorded episodes.
        latency_duration_s=0.0 if lens_from_sweep else 3.5,
        wave_joints=args.wave_joint,
        with_repeatability=args.with_repeatability,
        robot_cal_path=args.robot_cal,
    )
    print(clib.format_plain_english_report(report))
    reject_bad_result(session)
    export_observations(session)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
