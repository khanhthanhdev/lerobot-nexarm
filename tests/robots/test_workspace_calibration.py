"""Tests for RoboRAS-inspired workspace calibration (Godambe, SAEP, MJCF updater)."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from lerobot_robot_nexarm.nexarm_sim import (
    CameraPoseCalibration,
    SaepDistribution,
    WorkspaceCalibration,
    apply_workspace_calibration,
    apply_workspace_to_mjcf,
    compute_godambe_covariance,
    compute_saep_projection,
    cv_pose_to_mjcf_pos_xyaxes,
    fovy_deg_from_intrinsics,
    mjcf_pos_xyaxes_to_cv_pose,
)
from lerobot_robot_nexarm.nexarm_sim.mujoco_backend import NexArmMujocoBackend, resolve_model_path
from lerobot_robot_nexarm.nexarm_sim.workspace_calibration import charuco_session_intrinsics
from tools.nexarm import roboras_calibrate as rc


def test_cv_mjcf_pose_roundtrip_and_mujoco_agreement():
    scene_path = resolve_model_path("sim/description/mjcf/bowl_stack_scene.xml")
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    mujoco.mj_fwdPosition(model, data)

    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front")
    r_mj = data.cam_xmat[cid].reshape(3, 3)
    p_mj = data.cam_xpos[cid]

    # Build OpenCV pose from MuJoCo camera frame
    gl_to_cv = np.diag([1.0, -1.0, -1.0])
    t_cv = np.eye(4)
    t_cv[:3, :3] = r_mj @ gl_to_cv
    t_cv[:3, 3] = p_mj

    pos, xyaxes = cv_pose_to_mjcf_pos_xyaxes(t_cv)
    np.testing.assert_allclose(pos, p_mj, atol=1e-9)
    np.testing.assert_allclose(xyaxes[:3], r_mj[:, 0], atol=1e-9)
    np.testing.assert_allclose(xyaxes[3:], r_mj[:, 1], atol=1e-9)

    t_back = mjcf_pos_xyaxes_to_cv_pose(pos, xyaxes)
    np.testing.assert_allclose(t_back, t_cv, atol=1e-9)


def test_fovy_deg_from_intrinsics():
    fovy = fovy_deg_from_intrinsics(fy=240.0, height=480)
    assert pytest.approx(fovy, abs=1e-9) == 90.0


def test_godambe_covariance_avoids_collapse_under_cluster_bias():
    rng = np.random.default_rng(123)
    n_clusters = 25
    obs_per_cluster = 10
    residuals = []
    jacobians = []
    for _ in range(n_clusters):
        # Shared bias inside each cluster mimics board flatness / encoder backlash.
        cluster_bias = rng.normal(0.0, 2.5, size=2)
        jac = rng.normal(0.0, 1.0, size=(obs_per_cluster, 2))
        res = np.repeat(cluster_bias[None, :], obs_per_cluster, axis=0).ravel()[:obs_per_cluster]
        res = res + rng.normal(0.0, 0.2, size=obs_per_cluster)
        residuals.append(res)
        jacobians.append(jac)

    cov_g, cov_n = compute_godambe_covariance(residuals, jacobians)
    assert cov_g.shape == (2, 2)
    assert cov_n.shape == (2, 2)
    np.testing.assert_allclose(cov_g, cov_g.T, atol=1e-10)
    assert np.all(np.linalg.eigvalsh(cov_g) >= -1e-12)

    std_g = np.sqrt(np.diag(cov_g))
    std_n = np.sqrt(np.diag(cov_n))
    assert np.all(std_g > std_n)


def test_saep_projection_exact_and_residual():
    rng = np.random.default_rng(7)
    a_mat = rng.normal(size=(12, 3))
    delta = np.array([0.2, -0.3, 0.1])
    cov = np.diag([0.04, 0.09, 0.01])

    # Exact recovery when sim space equals full space (B = A).
    mean_sim, cov_sim, resid_rms = compute_saep_projection(delta, cov, a_mat, a_mat, ridge=1e-12)
    np.testing.assert_allclose(mean_sim, delta, atol=1e-6)
    np.testing.assert_allclose(cov_sim, cov, atol=1e-6)
    assert resid_rms < 1e-6

    # Non-zero residual when B drops a column of A.
    b_reduced = a_mat[:, :2]
    _, cov_red, resid_red = compute_saep_projection(delta, cov, a_mat, b_reduced, ridge=1e-12)
    assert cov_red.shape == (2, 2)
    assert resid_red > 1e-3


def test_workspace_calibration_save_load_and_mapping_check(tmp_path: Path):
    ws = WorkspaceCalibration(
        cameras={
            "front": CameraPoseCalibration(
                name="front",
                mount="world",
                pos_m=[0.0, -0.6, 0.5],
                xyaxes=[1.0, 0.0, 0.0, 0.0, 0.7, 0.7141428],
                fovy_deg=38.0,
                reproj_rmse_px=0.5,
            )
        },
        joint_zero_offsets_rad={"shoulder_pan": 0.01},
        table_z_m=0.002,
        saep=SaepDistribution(
            param_names=["front.pos_x", "front.pos_y"],
            mean_delta=[0.0, 0.0],
            cov_matrix=[[1e-4, 5e-5], [5e-5, 1e-4]],
        ),
    )
    out = tmp_path / "ws_cal.json"
    ws.save(out)
    loaded = WorkspaceCalibration.load(out)
    assert loaded.cameras["front"].fovy_deg == 38.0
    assert loaded.saep is not None
    assert loaded.table_z_m == 0.002

    with pytest.raises(ValueError, match="joint mapping"):
        WorkspaceCalibration.load(out, joint_mapping_version="wrong-version-v0")


def test_charuco_session_uses_measured_lenses_and_only_accepted_offsets(tmp_path: Path):
    def lens(fy: float) -> dict:
        return {"K": [[fy, 0, 320], [0, fy, 240], [0, 0, 1]], "D": [0] * 5}

    (tmp_path / "sweep").mkdir()
    (tmp_path / "sweep/samples.json").write_text(json.dumps({"camera": "wrist", "intrinsics": None}))
    (tmp_path / "intrinsics_wrist.json").write_text(json.dumps(lens(240.0)))
    world = [{"name": "front", "intrinsics": lens(480.0)}, {"name": "top", "intrinsics": None}]
    (tmp_path / "session_info.json").write_text(json.dumps({"world_cameras": world}))
    result = {
        "eye_in_hand": {"T_ee_cam": np.eye(4).tolist()},
        "world_cameras": {"front": {"T_base_cam": np.eye(4).tolist()}},
        "joint_zero_offsets": {"accepted": False, "dq_rad": [0.1] * 5},
    }
    intrinsics = charuco_session_intrinsics(tmp_path)
    ws = WorkspaceCalibration.from_charuco_result(result, intrinsics_by_cam=intrinsics)
    assert ws.cameras["wrist"].fovy_deg == pytest.approx(90.0)
    assert ws.cameras["front"].fovy_deg == pytest.approx(53.1301, abs=1e-3)
    assert ws.joint_zero_offsets_rad == {}
    result["joint_zero_offsets"]["accepted"] = True
    assert WorkspaceCalibration.from_charuco_result(result).joint_zero_offsets_rad["elbow_flex"] == 0.1


def test_apply_workspace_calibration_and_saep_randomize_domain():
    scene_path = resolve_model_path("sim/description/mjcf/bowl_stack_scene.xml")
    backend = NexArmMujocoBackend(
        model_path=scene_path,
        fps=20,
        camera_width=64,
        camera_height=48,
        camera_names=("front", "top"),
        enable_domain_randomization=True,
    )
    try:
        # Without SAEP, default DR has no "saep" key.
        p_default = backend.randomize_domain(np.random.default_rng(0))
        assert "saep" not in p_default

        # Build a strongly correlated SAEP distribution for front.pos_x and front.pos_y.
        cov = np.array([[0.0004, 0.00039], [0.00039, 0.0004]])
        ws = WorkspaceCalibration(
            cameras={
                "front": CameraPoseCalibration(
                    name="front",
                    mount="world",
                    pos_m=[0.0, -0.6, 0.5],
                    xyaxes=[1.0, 0.0, 0.0, 0.0, 0.70710678, 0.70710678],
                    fovy_deg=40.0,
                )
            },
            saep=SaepDistribution(
                param_names=["front.pos_x", "front.pos_y"],
                mean_delta=[0.0, 0.0],
                cov_matrix=cov.tolist(),
            ),
        )
        apply_workspace_calibration(backend, ws)
        rng = np.random.default_rng(1)
        samples = []
        for _ in range(40):
            p = backend.randomize_domain(rng)
            assert p.get("saep") is True
            d = p["saep_draw"]
            assert isinstance(d, dict)
            samples.append([d["front.pos_x"], d["front.pos_y"]])
        arr = np.asarray(samples)
        corr = np.corrcoef(arr[:, 0], arr[:, 1])[0, 1]
        assert corr > 0.85
    finally:
        backend.close()


def test_apply_workspace_to_mjcf_preserves_comments_and_respects_dry_run():
    src_scene = resolve_model_path("sim/description/mjcf/scene.xml")
    target_scene = src_scene.parent / "scene_roboras_test_tmp.xml"
    try:
        original_text = src_scene.read_text(encoding="utf-8")
        target_scene.write_text(original_text, encoding="utf-8")
        assert "<!-- Environment as in bowl_stack_scene.xml:" in original_text

        t_rot = Rotation.from_euler("x", 45.0, degrees=True).as_matrix()
        t_cv = np.eye(4)
        t_cv[:3, :3] = t_rot
        t_cv[:3, 3] = [0.01, -0.70, 0.60]
        pos, xyaxes = cv_pose_to_mjcf_pos_xyaxes(t_cv)
        ws = WorkspaceCalibration(
            cameras={
                "front": CameraPoseCalibration(
                    name="front",
                    mount="world",
                    pos_m=pos.tolist(),
                    xyaxes=xyaxes.tolist(),
                    fovy_deg=39.5,
                )
            }
        )

        # Dry run must not modify the file.
        dry_lines = apply_workspace_to_mjcf(ws, [target_scene], dry_run=True)
        assert any("DRY-RUN" in line for line in dry_lines)
        assert target_scene.read_text(encoding="utf-8") == original_text

        # Real write updates attributes, keeps comments, and validates cleanly in MuJoCo.
        lines = apply_workspace_to_mjcf(ws, [target_scene], dry_run=False)
        assert any("UPDATED" in line for line in lines)
        new_text = target_scene.read_text(encoding="utf-8")
        assert "<!-- Environment as in bowl_stack_scene.xml:" in new_text
        assert 'fovy="39.500"' in new_text
        model = mujoco.MjModel.from_xml_path(str(target_scene))
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front")
        np.testing.assert_allclose(model.cam_pos[cid], pos, atol=1e-5)
    finally:
        target_scene.unlink(missing_ok=True)


def test_roboras_smoke_test_end_to_end():
    rc_code = rc.run_smoke_test()
    assert rc_code == 0
