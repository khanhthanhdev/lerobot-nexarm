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

Commands, in order (the arm only moves in ``sweep-capture``):

    uv run python tools/nexarm/charuco_calibration.py generate-board --output outputs/charuco/board_a4.pdf
    uv run python tools/nexarm/charuco_calibration.py wave-calibrate --camera front=0
    uv run python tools/nexarm/charuco_calibration.py wave-calibrate --camera wrist=1 --fourcc ""
    S=outputs/charuco/session
    uv run python tools/nexarm/charuco_calibration.py discover --wrist-cam wrist=1:$S/intrinsics_wrist.json \
        --world-cam front=0:$S/intrinsics_front.json --world-cam top=rs://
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

import mujoco
import numpy as np

from lerobot_robot_nexarm.motors.mujoco_mapping import (
    DEFAULT_JOINT_MAPPING_PATH,
    MUJOCO_JOINTS,
    JointMapping,
    joint_position_to_raw,
    load_joint_mapping,
    raw_to_joint_position,
)
from lerobot_robot_nexarm.motors.nexarm import GRIPPER_OPEN_POS, JOINT_NAMES
from lerobot_robot_nexarm.nexarm_sim.mujoco_backend import resolve_model_path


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
    return cr.V4L2CameraStream(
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

    def arm_args(p: argparse.ArgumentParser) -> None:
        board_args(p)
        camera_args(p)
        # The rig's front C270 streams MJPG and the icSpring wrist camera YUYV (its native format, "").
        p.add_argument("--world-fourcc", default="MJPG")
        p.add_argument("--wrist-fourcc", default="")
        # The standard mapping is probed to about a degree; looser offsets trade off against the camera mount.
        p.add_argument("--joint-offset-sigma-deg", type=float, default=0.5)
        p.add_argument("--session-dir", default="outputs/charuco/session")
        p.add_argument("--wrist-cam", default="wrist=1")
        p.add_argument("--world-cam", action="append", default=[])
        p.add_argument("--xml-path", type=Path, default=DEFAULT_XML)
        p.add_argument("--mapping", type=Path, default=DEFAULT_JOINT_MAPPING_PATH)
        p.add_argument("--park-raw", type=float, nargs=len(ARM_JOINTS), default=list(DEFAULT_PARK_RAW))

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
    cr.add_wave_calibrate_args(p_wave)
    cr.add_dashboard_args(p_wave)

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
    p_sweep.add_argument("--port", default="/dev/ttyUSB1")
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
        from lerobot_robot_nexarm.nexarm_sim.workspace_calibration import (
            WorkspaceCalibration,
            apply_workspace_to_mjcf,
        )

        result = json.loads(args.result.read_text(encoding="utf-8"))
        ws_cal = WorkspaceCalibration.from_charuco_result(result, xml_path=args.nexarm_xml)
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
        report = clib.solve_session(
            args.session_dir,
            robot_cal_path=args.robot_cal,
            fk_fn=kinematics.fk,
            xml_path=kinematics.xml_path,
            priors=kinematics.calibration_priors(),
        )
        print(clib.format_plain_english_report(report))
        return 0
    spec = clib.board_spec_from_args(args)
    if args.cmd == "generate-board":
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        print(f"Wrote {clib.generate_board_pdf(spec, args.output, paper=args.paper, dpi=args.dpi)}")
        print("Print at 100 % (Actual size) and check that the ruler bar measures 100.0 mm.")
        return 0
    if args.cmd == "wave-calibrate":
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
        )
        print(
            json.dumps({k: result.get(k) for k in ("saved_path", "overlay_path", "reproj_rmse_px")}, indent=2)
        )
        return 0

    mapping = load_joint_mapping(args.mapping)
    kinematics = NexArmKinematics(args.xml_path, args.joint_offset_sigma_deg)
    wrist = parse_camera(args.wrist_cam, "link", args, args.wrist_fourcc)
    world = [parse_camera(spec_str, "world", args, args.world_fourcc) for spec_str in args.world_cam]
    if wrist.intrinsics is None:
        print(
            "WARNING: the wrist camera has no intrinsics. Fitted from the sweep alone, a 1 % focal error moved "
            "the solved poses by centimetres in simulation; run wave-calibrate on it first and pass "
            "--wrist-cam wrist=<source>:<intrinsics_wrist.json>.",
            flush=True,
        )
    arm = NexArmArm(
        getattr(args, "port", ""),
        mapping,
        kinematics,
        args.park_raw,
        getattr(args, "torque_off_on_exit", False),
    )
    if args.cmd == "discover":
        out = cr.run_discover(
            [wrist, *world],
            kinematics,
            spec,
            args.session_dir,
            arm.park_pose(),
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
        wave_joints=args.wave_joint,
        with_repeatability=args.with_repeatability,
        robot_cal_path=args.robot_cal,
    )
    print(clib.format_plain_english_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
