#!/usr/bin/env python

"""RoboRAS-inspired workspace calibration CLI for NexArm.

Subcommands:
  fit-from-charuco  Run joint MAP + Godambe covariance + SAEP projection on a ChArUco session.
  smoke-test        Zero-hardware synthetic verification in MuJoCo (no robot/cameras required).
  apply-mjcf        Apply a WorkspaceCalibration JSON safely into MJCF scene/arm XML files.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from lerobot_robot_nexarm.motors.mujoco_mapping import MUJOCO_JOINTS
from lerobot_robot_nexarm.nexarm_sim.calibration import apply_workspace_calibration
from lerobot_robot_nexarm.nexarm_sim.mujoco_backend import NexArmMujocoBackend, resolve_model_path
from lerobot_robot_nexarm.nexarm_sim.workspace_calibration import (
    ARM_JOINTS,
    GL_TO_CV,
    CameraPoseCalibration,
    WorkspaceCalibration,
    apply_workspace_to_mjcf,
    charuco_session_intrinsics,
    cv_pose_to_mjcf_pos_xyaxes,
    fit_joint_workspace_and_saep,
    mjcf_pos_xyaxes_to_cv_pose,
)

DEFAULT_SCENE_XML = Path("sim/description/mjcf/bowl_stack_scene.xml")
DEFAULT_NEXARM_XML = Path("sim/description/mjcf/nexarm.xml")
DEFAULT_OUT = Path("outputs/calibration/nexarm_workspace_calibration.json")


def _extract_nominal_cameras(scene_xml: Path) -> dict[str, CameraPoseCalibration]:
    resolved = resolve_model_path(scene_xml)
    model = mujoco.MjModel.from_xml_path(str(resolved))
    data = mujoco.MjData(model)
    mujoco.mj_fwdPosition(model, data)
    mount_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cam_mount")
    t_world_mount = np.eye(4, dtype=np.float64)
    t_world_mount[:3, :3] = data.xmat[mount_body_id].reshape(3, 3)
    t_world_mount[:3, 3] = data.xpos[mount_body_id]

    cameras: dict[str, CameraPoseCalibration] = {}
    for cid in range(model.ncam):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, cid)
        if not name:
            continue
        t_world_cam_cv = np.eye(4, dtype=np.float64)
        t_world_cam_cv[:3, :3] = data.cam_xmat[cid].reshape(3, 3) @ GL_TO_CV
        t_world_cam_cv[:3, 3] = data.cam_xpos[cid]
        if int(model.cam_bodyid[cid]) == mount_body_id:
            t_local = np.linalg.inv(t_world_mount) @ t_world_cam_cv
            mount = "link"
        else:
            t_local = t_world_cam_cv
            mount = "world"
        pos, xyaxes = cv_pose_to_mjcf_pos_xyaxes(t_local)
        cameras[name] = CameraPoseCalibration(
            name=name,
            mount=mount,
            pos_m=pos.tolist(),
            xyaxes=xyaxes.tolist(),
            fovy_deg=float(model.cam_fovy[cid]),
        )
    return cameras


def _camera_k(fovy_deg: float, width: int = 640, height: int = 480) -> np.ndarray:
    fy = (height / 2.0) / np.tan(np.deg2rad(fovy_deg) / 2.0)
    return np.array([[fy, 0.0, width / 2.0], [0.0, fy, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _project_cv(pts_cam: np.ndarray, k_mat: np.ndarray) -> np.ndarray:
    u = k_mat[0, 0] * (pts_cam[:, 0] / pts_cam[:, 2]) + k_mat[0, 2]
    v = k_mat[1, 1] * (pts_cam[:, 1] / pts_cam[:, 2]) + k_mat[1, 2]
    return np.column_stack([u, v])


def _print_report(ws_cal: WorkspaceCalibration) -> None:
    src = ws_cal.source
    print("RoboRAS Workspace Calibration Report")
    print(f"  Source kind:                  {src.get('kind')}")
    if "n_observations" in src:
        print(f"  Observations / clusters:      {src.get('n_observations')} / {src.get('n_clusters')}")
        print(f"  Solver converged:             {src.get('success')} (cost={src.get('cost', 0.0):.4f})")
        print(
            f"  Godambe / naive std med/max:  "
            f"{src.get('godambe_to_naive_std_median', 0.0):.3f}x / "
            f"{src.get('godambe_to_naive_std_max', 0.0):.3f}x"
        )
        print(f"  SAEP residual RMS (norm px):  {src.get('saep_residual_rms', 0.0):.6f}")
    print("  Cameras:")
    for name, cam in sorted(ws_cal.cameras.items()):
        rmse_str = f"{cam.reproj_rmse_px:.3f} px" if cam.reproj_rmse_px is not None else "n/a"
        pos_str = " ".join(f"{v:+.4f}" for v in cam.pos_m)
        print(
            f"    {name:6s} ({cam.mount:5s}) pos=[{pos_str}] m  fovy={cam.fovy_deg:.2f} deg  rmse={rmse_str}"
        )
    if ws_cal.joint_zero_offsets_rad:
        offsets_deg = ", ".join(
            f"{k}={np.degrees(v):+.3f}deg" for k, v in ws_cal.joint_zero_offsets_rad.items()
        )
        print(f"  Joint offsets: {offsets_deg}")


def run_smoke_test(scene_xml: Path = DEFAULT_SCENE_XML, seed: int = 42) -> int:
    rng = np.random.default_rng(seed)
    resolved = resolve_model_path(scene_xml)
    nominal_cams = _extract_nominal_cameras(resolved)
    cam_names = [c for c in ("front", "top", "wrist") if c in nominal_cams]
    if not cam_names:
        raise RuntimeError(f"No standard cameras found in {resolved}")

    model = mujoco.MjModel.from_xml_path(str(resolved))
    data = mujoco.MjData(model)
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, MUJOCO_JOINTS[n]) for n in ARM_JOINTS]
    qpos_adr = model.jnt_qposadr[joint_ids]
    mount_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cam_mount")

    # Ground-truth perturbations away from nominal.
    gt_dq = np.deg2rad(np.array([0.35, -0.40, 0.25, -0.30, 0.45]))
    gt_cams: dict[str, tuple[np.ndarray, float]] = {}
    for idx, cn in enumerate(cam_names):
        t_nom = mjcf_pos_xyaxes_to_cv_pose(nominal_cams[cn].pos_m, nominal_cams[cn].xyaxes)
        pos_shift = np.array([0.008, -0.006, 0.005]) * (1 if idx % 2 == 0 else -1)
        rot_shift = Rotation.from_rotvec(np.deg2rad([0.8, -0.6, 0.5]) * (1 if idx % 2 == 0 else -1))
        t_gt = np.eye(4, dtype=np.float64)
        t_gt[:3, :3] = rot_shift.as_matrix() @ t_nom[:3, :3]
        t_gt[:3, 3] = t_nom[:3, 3] + pos_shift
        fovy_gt = nominal_cams[cn].fovy_deg + (0.6 if idx % 2 == 0 else -0.5)
        gt_cams[cn] = (t_gt, fovy_gt)

    # Synthetic tabletop calibration grid (7x5 corners, 35 mm spacing).
    xs = np.linspace(-0.105, 0.105, 7)
    ys = np.linspace(-0.33, -0.19, 5)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    board_pts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])

    # 12 diverse arm poses around the look-down park pose (DEFAULT_PARK_RAW under standard mapping)
    # with both pixel noise and pose-level systematic bias.
    observations: list[dict[str, Any]] = []
    park_q = np.array([0.0, 0.8447, 0.7437, 0.5172, 0.0], dtype=np.float64)
    for pose_idx in range(12):
        delta_q = rng.uniform(-0.28, 0.28, size=len(ARM_JOINTS))
        delta_q[4] = rng.uniform(-0.8, 0.8)  # extra wrist roll for hand-eye observability
        q_arm = park_q + delta_q
        data.qpos[:] = 0.0
        data.qpos[qpos_adr] = q_arm + gt_dq
        mujoco.mj_fwdPosition(model, data)
        t_mount = np.eye(4, dtype=np.float64)
        t_mount[:3, :3] = data.xmat[mount_body_id].reshape(3, 3)
        t_mount[:3, 3] = data.xpos[mount_body_id]

        # Pose-level shared systematic bias mimics board flatness / encoder backlash.
        pose_bias_px = rng.normal(0.0, 0.9, size=2)
        for cn in cam_names:
            t_gt, fovy_gt = gt_cams[cn]
            t_world_cam = t_mount @ t_gt if nominal_cams[cn].mount == "link" else t_gt
            t_cam_world = np.linalg.inv(t_world_cam)
            pts_cam = (t_cam_world[:3, :3] @ board_pts.T).T + t_cam_world[:3, 3]
            visible = pts_cam[:, 2] > 0.08
            if np.count_nonzero(visible) < 8:
                continue
            k_mat = _camera_k(fovy_gt)
            uv = _project_cv(pts_cam[visible], k_mat)
            in_bounds = (uv[:, 0] >= 5) & (uv[:, 0] <= 635) & (uv[:, 1] >= 5) & (uv[:, 1] <= 475)
            if np.count_nonzero(in_bounds) < 8:
                continue
            pts_vis = board_pts[visible][in_bounds]
            uv_noisy = uv[in_bounds] + pose_bias_px + rng.normal(0.0, 0.35, size=(len(pts_vis), 2))
            observations.append(
                {
                    "cluster_id": pose_idx,
                    "camera": cn,
                    "q_arm": q_arm,
                    "points_world": pts_vis,
                    "uv": uv_noisy,
                }
            )

    ws_cal = fit_joint_workspace_and_saep(
        observations,
        resolved,
        {c: nominal_cams[c] for c in cam_names},
    )
    _print_report(ws_cal)

    # Verify camera position recovery & Godambe non-collapse.
    pos_errors_mm: dict[str, float] = {}
    for cn in cam_names:
        t_gt, _ = gt_cams[cn]
        pos_gt, _ = cv_pose_to_mjcf_pos_xyaxes(t_gt)
        pos_est = np.asarray(ws_cal.cameras[cn].pos_m, dtype=np.float64)
        pos_errors_mm[cn] = float(np.linalg.norm(pos_est - pos_gt) * 1000.0)
        print(f"  Recovery pos error [{cn}]: {pos_errors_mm[cn]:.2f} mm")

    # Verify backend integration + SAEP DR draw.
    backend = NexArmMujocoBackend(
        model_path=resolved,
        fps=20,
        camera_width=64,
        camera_height=48,
        camera_names=tuple(cam_names),
        enable_domain_randomization=True,
    )
    try:
        apply_workspace_calibration(backend, ws_cal)
        params = backend.randomize_domain(np.random.default_rng(7))
        assert params.get("saep") is True, "SAEP flag missing from randomize_domain output"
    finally:
        backend.close()

    max_err_mm = max(pos_errors_mm.values())
    godambe_max = float(ws_cal.source.get("godambe_to_naive_std_max", 0.0))
    ok = max_err_mm < 15.0 and godambe_max >= 1.0 and ws_cal.saep is not None
    print(
        f"Smoke test: {'PASS' if ok else 'FAIL'} "
        f"(max_pos_err={max_err_mm:.2f} mm, godambe_max={godambe_max:.2f}x)"
    )
    return 0 if ok else 1


def _load_charuco_observations(
    session_dir: Path, xml_path: Path
) -> tuple[list[dict[str, Any]], dict[str, CameraPoseCalibration]]:
    result_path = session_dir / "calibration_result.json"
    if not result_path.is_file():
        raise FileNotFoundError(
            f"No calibration_result.json found at {result_path}. Run charuco_calibration.py sweep-capture/solve first."
        )
    result = json.loads(result_path.read_text(encoding="utf-8"))
    ws_init = WorkspaceCalibration.from_charuco_result(
        result, xml_path=xml_path, intrinsics_by_cam=charuco_session_intrinsics(session_dir)
    )
    obs_path = session_dir / "observations.json"
    if not obs_path.is_file():
        raise FileNotFoundError(
            f"No observations.json found at {obs_path}. "
            "charuco_calibration.py sweep-capture and solve write it."
        )
    raw_obs = json.loads(obs_path.read_text(encoding="utf-8"))
    return list(raw_obs), ws_init.cameras


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_smoke = sub.add_parser("smoke-test", help="Run zero-hardware synthetic calibration smoke test")
    p_smoke.add_argument("--scene-xml", type=Path, default=DEFAULT_SCENE_XML)
    p_smoke.add_argument("--seed", type=int, default=42)

    p_fit = sub.add_parser("fit-from-charuco", help="Fit joint MAP + Godambe + SAEP from a ChArUco session")
    p_fit.add_argument("--session-dir", type=Path, default=Path("outputs/charuco/session"))
    p_fit.add_argument("--xml-path", type=Path, default=DEFAULT_NEXARM_XML)
    p_fit.add_argument("--out", type=Path, default=DEFAULT_OUT)

    p_apply = sub.add_parser("apply-mjcf", help="Apply a WorkspaceCalibration JSON to MJCF XML files")
    p_apply.add_argument("--calibration", type=Path, default=DEFAULT_OUT)
    p_apply.add_argument(
        "--scene-xml",
        action="append",
        type=Path,
        default=None,
        help="Scene XML to update (repeatable; defaults to sim/description/mjcf/bowl_stack_scene.xml)",
    )
    p_apply.add_argument("--nexarm-xml", type=Path, default=DEFAULT_NEXARM_XML)
    p_apply.add_argument("--apply-wrist", action="store_true")
    p_apply.add_argument("--apply-table-z", action="store_true")
    p_apply.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.cmd == "smoke-test":
        return run_smoke_test(scene_xml=args.scene_xml, seed=args.seed)
    if args.cmd == "fit-from-charuco":
        obs, nominal_cams = _load_charuco_observations(args.session_dir, args.xml_path)
        # The lenses are measured, and the fixed cameras' single view cannot tell fovy from distance.
        ws_cal = fit_joint_workspace_and_saep(obs, args.xml_path, nominal_cams, cam_fovy_sigma_deg=0.3)
        ws_cal.save(args.out)
        _print_report(ws_cal)
        print(f"Saved {args.out}")
        return 0
    if args.cmd == "apply-mjcf":
        ws_cal = WorkspaceCalibration.load(args.calibration)
        scene_paths = args.scene_xml or [DEFAULT_SCENE_XML]
        lines = apply_workspace_to_mjcf(
            ws_cal,
            scene_paths,
            nexarm_xml_path=args.nexarm_xml if args.apply_wrist or args.apply_table_z else None,
            apply_wrist=args.apply_wrist,
            apply_table_z=args.apply_table_z,
            dry_run=args.dry_run,
        )
        for line in lines:
            print(line)
        return 0
    print(f"Unknown command: {args.cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
