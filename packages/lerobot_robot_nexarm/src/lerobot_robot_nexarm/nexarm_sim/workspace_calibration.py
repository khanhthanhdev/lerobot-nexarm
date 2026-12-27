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

"""RoboRAS-inspired workspace calibration for NexArm.

Implements:
- Coordinate conversions between OpenCV camera poses and MuJoCo ``pos`` / ``xyaxes`` / ``fovy``.
- Two-level Godambe sandwich covariance calibration (separating pixel noise from pose-level systematic bias).
- Sim-Admissible Equivalent Projection (SAEP) mapping full calibration uncertainty into simulator-tunable
  domain randomization distributions.
- Joint MAP workspace calibration (arm joint zero offsets + camera SE(3)/fovy extrinsics & intrinsics).
- Safe, comment-preserving MJCF XML updater validated by ``mujoco.MjModel``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import numpy.typing as npt
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from lerobot_robot_nexarm.motors.mujoco_mapping import DEFAULT_JOINT_MAPPING_VERSION, MUJOCO_JOINTS
from lerobot_robot_nexarm.motors.nexarm import JOINT_NAMES

from .mujoco_backend import resolve_model_path

__all__ = [
    "ARM_JOINTS",
    "DEFAULT_NEXARM_XML",
    "DEFAULT_WORKSPACE_POINTS",
    "GL_TO_CV",
    "CameraPoseCalibration",
    "SaepDistribution",
    "WorkspaceCalibration",
    "apply_workspace_to_mjcf",
    "charuco_session_intrinsics",
    "compute_godambe_covariance",
    "compute_saep_projection",
    "cv_pose_to_mjcf_pos_xyaxes",
    "fit_joint_workspace_and_saep",
    "fovy_deg_from_intrinsics",
    "mjcf_pos_xyaxes_to_cv_pose",
    "wrist_ee_pose_to_cam_mount_pose",
]

# MuJoCo cameras look along -z with +y up; OpenCV cameras look along +z with +y down.
GL_TO_CV = np.diag([1.0, -1.0, -1.0])
ARM_JOINTS: tuple[str, ...] = JOINT_NAMES[:-1]
DEFAULT_NEXARM_XML = Path("sim/description/mjcf/nexarm.xml")


def _default_workspace_points() -> npt.NDArray[np.float64]:
    xs = np.linspace(-0.15, 0.15, 5)
    ys = np.linspace(-0.34, -0.16, 4)
    zs = np.linspace(0.0, 0.12, 3)
    grid = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack([g.ravel() for g in grid])


DEFAULT_WORKSPACE_POINTS = _default_workspace_points()


def _symmetrize_psd(mat: npt.ArrayLike, min_eig: float = 0.0) -> npt.NDArray[np.float64]:
    arr = np.asarray(mat, dtype=np.float64)
    sym = 0.5 * (arr + arr.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, min_eig)
    return (eigvecs * eigvals) @ eigvecs.T


def cv_pose_to_mjcf_pos_xyaxes(t_parent_cam_cv: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Convert a 4x4 OpenCV camera-to-parent SE(3) matrix to MuJoCo ``pos`` (3,) and ``xyaxes`` (6,)."""
    t = np.asarray(t_parent_cam_cv, dtype=np.float64)
    if t.shape != (4, 4) or not np.all(np.isfinite(t)):
        raise ValueError(f"Expected finite 4x4 SE(3) matrix, got shape {t.shape}")
    r_mj = t[:3, :3] @ GL_TO_CV
    pos = t[:3, 3].copy()
    xyaxes = np.concatenate([r_mj[:, 0], r_mj[:, 1]])
    return pos, xyaxes


def mjcf_pos_xyaxes_to_cv_pose(pos: npt.ArrayLike, xyaxes: npt.ArrayLike) -> np.ndarray:
    """Convert MuJoCo ``pos`` (3,) and ``xyaxes`` (6,) back to a 4x4 OpenCV camera-to-parent SE(3) matrix."""
    p = np.asarray(pos, dtype=np.float64).reshape(3)
    xy = np.asarray(xyaxes, dtype=np.float64).reshape(6)
    x_axis = xy[:3] / np.linalg.norm(xy[:3])
    y_raw = xy[3:] - np.dot(xy[3:], x_axis) * x_axis
    y_axis = y_raw / np.linalg.norm(y_raw)
    z_axis = np.cross(x_axis, y_axis)
    r_mj = np.column_stack([x_axis, y_axis, z_axis])
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = r_mj @ GL_TO_CV
    t[:3, 3] = p
    return t


def fovy_deg_from_intrinsics(fy: float, height: int) -> float:
    """Compute vertical field of view in degrees from pinhole focal length ``fy`` and image height."""
    if fy <= 0 or height <= 0:
        raise ValueError(f"fy and height must be positive, got fy={fy}, height={height}")
    return float(2.0 * np.degrees(np.arctan((height / 2.0) / fy)))


def wrist_ee_pose_to_cam_mount_pose(
    xml_path: Path | str,
    t_ee_cam_cv: npt.ArrayLike,
    *,
    ee_site: str = "gripper_frame",
    mount_body: str = "cam_mount",
) -> tuple[np.ndarray, np.ndarray]:
    """Convert ``T_ee_cam`` (OpenCV, relative to ``ee_site``) into ``mount_body`` local ``(pos, xyaxes)``."""
    resolved = resolve_model_path(xml_path)
    model = mujoco.MjModel.from_xml_path(str(resolved))
    data = mujoco.MjData(model)
    mujoco.mj_fwdPosition(model, data)

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, ee_site)
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, mount_body)
    if site_id < 0:
        raise ValueError(f"Model {resolved} is missing site {ee_site!r}")
    if body_id < 0:
        raise ValueError(f"Model {resolved} is missing body {mount_body!r}")

    t_world_ee = np.eye(4, dtype=np.float64)
    t_world_ee[:3, :3] = data.site_xmat[site_id].reshape(3, 3)
    t_world_ee[:3, 3] = data.site_xpos[site_id]

    t_world_mount = np.eye(4, dtype=np.float64)
    t_world_mount[:3, :3] = data.xmat[body_id].reshape(3, 3)
    t_world_mount[:3, 3] = data.xpos[body_id]

    t_mount_cam_cv = np.linalg.inv(t_world_mount) @ t_world_ee @ np.asarray(t_ee_cam_cv, dtype=np.float64)
    return cv_pose_to_mjcf_pos_xyaxes(t_mount_cam_cv)


@dataclass
class CameraPoseCalibration:
    """Calibrated MuJoCo camera pose and vertical field of view."""

    name: str
    mount: str  # "world" or "link"
    pos_m: list[float]
    xyaxes: list[float]
    fovy_deg: float
    reproj_rmse_px: float | None = None

    def __post_init__(self) -> None:
        if len(self.pos_m) != 3:
            raise ValueError(f"Camera {self.name!r}: pos_m must have 3 elements")
        if len(self.xyaxes) != 6:
            raise ValueError(f"Camera {self.name!r}: xyaxes must have 6 elements")
        if self.fovy_deg <= 0 or self.fovy_deg >= 180:
            raise ValueError(f"Camera {self.name!r}: fovy_deg must be in (0, 180), got {self.fovy_deg}")


@dataclass
class SaepDistribution:
    """Joint Gaussian perturbation distribution produced by SAEP projection."""

    param_names: list[str]
    mean_delta: list[float]
    cov_matrix: list[list[float]]
    confidence_scale: float = 1.0
    clip_sigma: float = 2.5

    def __post_init__(self) -> None:
        n = len(self.param_names)
        if len(self.mean_delta) != n:
            raise ValueError(f"mean_delta length ({len(self.mean_delta)}) != param_names length ({n})")
        cov = np.asarray(self.cov_matrix, dtype=np.float64)
        if cov.shape != (n, n):
            raise ValueError(f"cov_matrix shape {cov.shape} != ({n}, {n})")
        if not np.all(np.isfinite(cov)):
            raise ValueError("cov_matrix must contain only finite values")
        if not np.allclose(cov, cov.T, atol=1e-8, rtol=1e-6):
            raise ValueError("cov_matrix must be symmetric")
        if self.confidence_scale < 0:
            raise ValueError("confidence_scale must be non-negative")
        if self.clip_sigma <= 0:
            raise ValueError("clip_sigma must be positive")

    def sample(self, rng: np.random.Generator | None = None) -> dict[str, float]:
        """Draw a correlated perturbation vector using symmetric eigendecomposition."""
        if rng is None:
            rng = np.random.default_rng()
        n = len(self.param_names)
        if n == 0:
            return {}
        cov = np.asarray(self.cov_matrix, dtype=np.float64)
        sym = 0.5 * (cov + cov.T)
        eigvals, eigvecs = np.linalg.eigh(sym)
        eigvals = np.maximum(eigvals, 0.0)
        z = np.clip(rng.standard_normal(n), -self.clip_sigma, self.clip_sigma)
        mean = np.asarray(self.mean_delta, dtype=np.float64)
        draw = mean + self.confidence_scale * (eigvecs @ (np.sqrt(eigvals) * z))
        return {name: float(val) for name, val in zip(self.param_names, draw, strict=True)}


@dataclass
class WorkspaceCalibration:
    """Calibrated workspace geometry, camera poses, joint offsets, and SAEP DR distribution."""

    cameras: dict[str, CameraPoseCalibration]
    joint_zero_offsets_rad: dict[str, float] = field(default_factory=dict)
    table_z_m: float = 0.0
    saep: SaepDistribution | None = None
    joint_mapping: str = DEFAULT_JOINT_MAPPING_VERSION
    source: dict[str, Any] = field(default_factory=dict)

    def save(self, path: Path | str) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(
        cls,
        path: Path | str,
        joint_mapping_version: str = DEFAULT_JOINT_MAPPING_VERSION,
    ) -> WorkspaceCalibration:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        jm = raw.get("joint_mapping")
        if jm != joint_mapping_version:
            raise ValueError(
                f"Workspace calibration {path} was fitted with joint mapping {jm!r} "
                f"but the sim uses {joint_mapping_version!r}."
            )
        cameras = {name: CameraPoseCalibration(**entry) for name, entry in (raw.get("cameras") or {}).items()}
        saep_raw = raw.get("saep")
        saep = SaepDistribution(**saep_raw) if saep_raw is not None else None
        return cls(
            cameras=cameras,
            joint_zero_offsets_rad={
                k: float(v) for k, v in (raw.get("joint_zero_offsets_rad") or {}).items()
            },
            table_z_m=float(raw.get("table_z_m", 0.0)),
            saep=saep,
            joint_mapping=jm,
            source=dict(raw.get("source") or {}),
        )

    @classmethod
    def from_charuco_result(
        cls,
        result: dict[str, Any],
        *,
        xml_path: Path | str = DEFAULT_NEXARM_XML,
        intrinsics_by_cam: dict[str, dict[str, Any]] | None = None,
        default_fovy_by_cam: dict[str, float] | None = None,
        joint_mapping_version: str = DEFAULT_JOINT_MAPPING_VERSION,
    ) -> WorkspaceCalibration:
        """Build a ``WorkspaceCalibration`` from ``charuco_lib.solve_session``'s ``calibration_result.json``."""
        intr_map = intrinsics_by_cam or {}
        fovy_defaults = {"front": 37.6, "top": 42.6, "wrist": 92.2}
        if default_fovy_by_cam:
            fovy_defaults.update(default_fovy_by_cam)

        def _resolve_fovy(cam_name: str, entry: dict[str, Any]) -> float:
            intr = entry.get("intrinsics") or intr_map.get(cam_name)
            if intr and "K" in intr:
                k = np.asarray(intr["K"], dtype=np.float64).reshape(3, 3)
                height = int(intr.get("height", intr.get("image_height", 480)))
                return fovy_deg_from_intrinsics(float(k[1, 1]), height)
            return float(fovy_defaults.get(cam_name, 45.0))

        cameras: dict[str, CameraPoseCalibration] = {}
        eih = result.get("eye_in_hand")
        if eih and "T_ee_cam" in eih:
            wrist_name = str(eih.get("camera") or "wrist")
            pos, xyaxes = wrist_ee_pose_to_cam_mount_pose(xml_path, eih["T_ee_cam"])
            cameras[wrist_name] = CameraPoseCalibration(
                name=wrist_name,
                mount="link",
                pos_m=pos.tolist(),
                xyaxes=xyaxes.tolist(),
                fovy_deg=_resolve_fovy(wrist_name, eih),
                reproj_rmse_px=(
                    float(eih["reproj_rmse_px"]) if eih.get("reproj_rmse_px") is not None else None
                ),
            )

        for name, wr in (result.get("world_cameras") or {}).items():
            if "T_base_cam" not in wr:
                continue
            pos, xyaxes = cv_pose_to_mjcf_pos_xyaxes(wr["T_base_cam"])
            cameras[name] = CameraPoseCalibration(
                name=name,
                mount="world",
                pos_m=pos.tolist(),
                xyaxes=xyaxes.tolist(),
                fovy_deg=_resolve_fovy(name, wr),
                reproj_rmse_px=(
                    float(wr["reproj_rmse_px"]) if wr.get("reproj_rmse_px") is not None else None
                ),
            )

        table_z = 0.0
        tbl = result.get("tabletop_plane")
        if tbl and "table_z_m" in tbl:
            table_z = float(tbl["table_z_m"])

        offsets: dict[str, float] = {}
        jzo = result.get("joint_zero_offsets") or {}
        # The solver reports rejected offsets too; its camera poses then assume none.
        if jzo.get("accepted") and jzo.get("dq_rad"):
            dq = list(jzo["dq_rad"])
            for joint_name, val in zip(ARM_JOINTS, dq, strict=False):
                offsets[joint_name] = float(val)

        return cls(
            cameras=cameras,
            joint_zero_offsets_rad=offsets,
            table_z_m=table_z,
            saep=None,
            joint_mapping=joint_mapping_version,
            source={"kind": "charuco_result"},
        )


def charuco_session_intrinsics(session_dir: Path | str) -> dict[str, dict[str, Any]]:
    """Each camera's lens (``K``, ``D``) in a ChArUco session; ``calibration_result.json`` does not hold them."""
    session = Path(session_dir)
    info = json.loads((session / "session_info.json").read_text(encoding="utf-8"))
    sweep = json.loads((session / "sweep" / "samples.json").read_text(encoding="utf-8"))
    lenses = {cam["name"]: cam.get("intrinsics") for cam in info.get("world_cameras") or []}
    lenses[sweep["camera"]] = sweep.get("intrinsics")
    if not lenses[sweep["camera"]]:
        # Without a lens calibrated beforehand, the solver fits one from the sweep and saves it here.
        fitted = session / f"intrinsics_{sweep['camera']}.json"
        if fitted.is_file():
            lenses[sweep["camera"]] = json.loads(fitted.read_text(encoding="utf-8"))
    return {name: lens for name, lens in lenses.items() if lens and "K" in lens}


def compute_godambe_covariance(
    residuals_by_cluster: Sequence[npt.ArrayLike],
    jacobians_by_cluster: Sequence[npt.ArrayLike],
    weights_by_cluster: Sequence[npt.ArrayLike] | None = None,
    prior_precision: npt.ArrayLike | None = None,
    ridge: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute two-level Godambe sandwich covariance ``H^-1 J H^-1`` and naive inverse Hessian ``H^-1``.

    Clustering by capture pose / trajectory prevents posterior collapse caused by shared systematic bias
    within each cluster (frame/pose).
    """
    n_clusters = len(residuals_by_cluster)
    if n_clusters == 0 or n_clusters != len(jacobians_by_cluster):
        raise ValueError("residuals_by_cluster and jacobians_by_cluster must be non-empty and same length")

    j0 = np.asarray(jacobians_by_cluster[0], dtype=np.float64)
    n_params = j0.shape[1]
    hess = np.zeros((n_params, n_params), dtype=np.float64)
    scores: list[np.ndarray] = []

    for idx, (res_raw, jac_raw) in enumerate(zip(residuals_by_cluster, jacobians_by_cluster, strict=True)):
        r = np.asarray(res_raw, dtype=np.float64).reshape(-1)
        jac = np.asarray(jac_raw, dtype=np.float64)
        if jac.shape != (len(r), n_params):
            raise ValueError(
                f"Cluster {idx}: Jacobian shape {jac.shape} incompatible with ({len(r)}, {n_params})"
            )
        if weights_by_cluster is None:
            wr = r
            w_jac = jac
        else:
            w = np.asarray(weights_by_cluster[idx], dtype=np.float64)
            if w.ndim == 1:
                wr = w * r
                w_jac = w[:, None] * jac
            else:
                wr = w @ r
                w_jac = w @ jac
        hess += jac.T @ w_jac
        scores.append(jac.T @ wr)

    if prior_precision is not None:
        hess += np.asarray(prior_precision, dtype=np.float64)
    hess += ridge * np.eye(n_params, dtype=np.float64)

    score_mat = np.stack(scores, axis=0)  # (C, P)
    scale = n_clusters / max(n_clusters - 1, 1)
    meat = scale * (score_mat.T @ score_mat)

    cov_naive = np.linalg.inv(hess)
    cov_godambe = cov_naive @ meat @ cov_naive
    return _symmetrize_psd(cov_godambe), _symmetrize_psd(cov_naive)


def compute_saep_projection(
    full_param_delta: npt.ArrayLike,
    full_cov: npt.ArrayLike,
    jacobian_full_to_task: npt.ArrayLike,
    jacobian_sim_to_task: npt.ArrayLike,
    task_weights: npt.ArrayLike | None = None,
    ridge: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Sim-Admissible Equivalent Projection (SAEP) onto simulator-tunable parameters.

    Returns ``(mean_delta_sim, cov_sim, residual_rms)`` where:
    - ``P = (B^T W B + ridge * I)^-1 B^T W A``
    - ``mean_delta_sim = P @ full_param_delta``
    - ``cov_sim = P @ full_cov @ P^T``
    - ``residual_rms = rms((I - B @ P) @ A @ full_param_delta)``
    """
    delta_full = np.asarray(full_param_delta, dtype=np.float64).reshape(-1)
    cov_full = np.asarray(full_cov, dtype=np.float64)
    a_mat = np.asarray(jacobian_full_to_task, dtype=np.float64)
    b_mat = np.asarray(jacobian_sim_to_task, dtype=np.float64)
    n_task, n_sim = b_mat.shape

    if task_weights is None:
        w_a = a_mat
        w_b = b_mat
    else:
        w = np.asarray(task_weights, dtype=np.float64)
        if w.ndim == 1:
            w_a = w[:, None] * a_mat
            w_b = w[:, None] * b_mat
        else:
            w_a = w @ a_mat
            w_b = w @ b_mat

    btwb = b_mat.T @ w_b + ridge * np.eye(n_sim, dtype=np.float64)
    proj = np.linalg.solve(btwb, b_mat.T @ w_a)
    mean_sim = proj @ delta_full
    cov_sim = _symmetrize_psd(proj @ cov_full @ proj.T)
    task_resid = a_mat @ delta_full - b_mat @ mean_sim
    residual_rms = float(np.sqrt(np.mean(task_resid**2))) if n_task > 0 else 0.0
    return mean_sim, cov_sim, residual_rms


def _camera_k_from_fovy(fovy_deg: float, width: int = 640, height: int = 480) -> np.ndarray:
    fy = (height / 2.0) / np.tan(np.deg2rad(fovy_deg) / 2.0)
    return np.array([[fy, 0.0, width / 2.0], [0.0, fy, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _apply_se3_tangent(t_nominal: np.ndarray, pos_delta: np.ndarray, rotvec: np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix() @ t_nominal[:3, :3]
    t[:3, 3] = t_nominal[:3, 3] + pos_delta
    return t


def _project_points_cv(
    pts_cam: np.ndarray,
    k_mat: np.ndarray,
) -> np.ndarray:
    z = np.maximum(pts_cam[:, 2], 1e-4)
    u = k_mat[0, 0] * (pts_cam[:, 0] / z) + k_mat[0, 2]
    v = k_mat[1, 1] * (pts_cam[:, 1] / z) + k_mat[1, 2]
    return np.column_stack([u, v])


def _numerical_jacobian(
    fn: Any,
    x0: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    f0 = fn(x0)
    jac: npt.NDArray[np.float64] = np.zeros((len(f0), len(x0)), dtype=np.float64)
    for j in range(len(x0)):
        step = eps * max(1.0, abs(float(x0[j])))
        xp = x0.copy()
        xm = x0.copy()
        xp[j] += step
        xm[j] -= step
        jac[:, j] = (fn(xp) - fn(xm)) / (2.0 * step)
    return jac


def fit_joint_workspace_and_saep(
    observations: Sequence[dict[str, Any]],
    xml_path: Path | str,
    nominal_cameras: dict[str, CameraPoseCalibration],
    *,
    joint_offset_sigma_rad: float = float(np.deg2rad(1.0)),
    cam_pos_sigma_m: float = 0.05,
    cam_rot_sigma_rad: float = 0.15,
    cam_fovy_sigma_deg: float = 5.0,
    pixel_sigma_px: float = 1.0,
    workspace_points: npt.ArrayLike | None = None,
    joint_mapping_version: str = DEFAULT_JOINT_MAPPING_VERSION,
) -> WorkspaceCalibration:
    """Joint MAP calibration of arm joint zero offsets and camera SE(3)+fovy, with Godambe + SAEP.

    Each entry in ``observations`` is a dict representing one capture pose/cluster:
    - ``cluster_id``: hashable pose/frame identifier (defaults to observation index).
    - ``camera``: camera name present in ``nominal_cameras``.
    - ``q_arm``: 5-element arm joint angles (rad) in sim frame.
    - ``points_world`` (optional): (N, 3) 3D points in world frame (for world or wrist cameras).
    - ``points_ee`` (optional): (N, 3) 3D points in gripper_frame site local frame.
    - ``uv``: (N, 2) observed pixel coordinates.
    - ``width``, ``height`` (optional): image dimensions (default 640x480).
    """
    if not observations:
        raise ValueError("observations must be non-empty")

    resolved_xml = resolve_model_path(xml_path)
    model = mujoco.MjModel.from_xml_path(str(resolved_xml))
    data = mujoco.MjData(model)
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, MUJOCO_JOINTS[n]) for n in ARM_JOINTS]
    qpos_adr = model.jnt_qposadr[joint_ids]
    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper_frame")
    mount_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cam_mount")

    def _fk_ee_and_mount(q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        data.qpos[:] = 0.0
        data.qpos[qpos_adr] = q_arm
        mujoco.mj_fwdPosition(model, data)
        t_ee = np.eye(4, dtype=np.float64)
        t_ee[:3, :3] = data.site_xmat[ee_site_id].reshape(3, 3)
        t_ee[:3, 3] = data.site_xpos[ee_site_id]
        t_mount = np.eye(4, dtype=np.float64)
        t_mount[:3, :3] = data.xmat[mount_body_id].reshape(3, 3)
        t_mount[:3, 3] = data.xpos[mount_body_id]
        return t_ee, t_mount

    cam_names = sorted({str(obs["camera"]) for obs in observations})
    for cn in cam_names:
        if cn not in nominal_cameras:
            raise ValueError(f"Camera {cn!r} in observations missing from nominal_cameras")

    # Parameter vector layout:
    # [joint_offsets (5), per cam: (pos_delta (3), rotvec (3), fovy_delta (1))]
    param_names = [f"joint_offset.{j}" for j in ARM_JOINTS]
    for cn in cam_names:
        param_names.extend(
            [
                f"{cn}.pos_x",
                f"{cn}.pos_y",
                f"{cn}.pos_z",
                f"{cn}.rot_x",
                f"{cn}.rot_y",
                f"{cn}.rot_z",
                f"{cn}.fovy_deg",
            ]
        )
    n_params = len(param_names)

    nominal_t_cv: dict[str, np.ndarray] = {}
    nominal_fovy: dict[str, float] = {}
    for cn in cam_names:
        cam = nominal_cameras[cn]
        nominal_t_cv[cn] = mjcf_pos_xyaxes_to_cv_pose(cam.pos_m, cam.xyaxes)
        nominal_fovy[cn] = float(cam.fovy_deg)

    def _unpack(x: np.ndarray) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, float]]]:
        dq = x[: len(ARM_JOINTS)]
        cams: dict[str, tuple[np.ndarray, float]] = {}
        offset = len(ARM_JOINTS)
        for cn in cam_names:
            pos_d = x[offset : offset + 3]
            rot_d = x[offset + 3 : offset + 6]
            fovy_d = float(x[offset + 6])
            cams[cn] = (_apply_se3_tangent(nominal_t_cv[cn], pos_d, rot_d), nominal_fovy[cn] + fovy_d)
            offset += 7
        return dq, cams

    def _obs_residuals(x: np.ndarray, obs: dict[str, Any]) -> np.ndarray:
        dq, cams = _unpack(x)
        cn = str(obs["camera"])
        cam_cfg = nominal_cameras[cn]
        t_cam, fovy = cams[cn]
        fovy = float(np.clip(fovy, 10.0, 150.0))
        width = int(obs.get("width", 640))
        height = int(obs.get("height", 480))
        k_mat = _camera_k_from_fovy(fovy, width=width, height=height)
        uv_obs = np.asarray(obs["uv"], dtype=np.float64)
        q_arm = np.asarray(obs["q_arm"], dtype=np.float64) + dq

        t_ee, t_mount = _fk_ee_and_mount(q_arm)
        t_world_cam = t_mount @ t_cam if cam_cfg.mount == "link" else t_cam
        t_cam_world = np.linalg.inv(t_world_cam)

        if "points_world" in obs and obs["points_world"] is not None:
            pts_world = np.asarray(obs["points_world"], dtype=np.float64)
        elif "points_ee" in obs and obs["points_ee"] is not None:
            pts_ee = np.asarray(obs["points_ee"], dtype=np.float64)
            pts_world = (t_ee[:3, :3] @ pts_ee.T).T + t_ee[:3, 3]
        else:
            raise ValueError("Each observation must supply points_world or points_ee")

        pts_cam = (t_cam_world[:3, :3] @ pts_world.T).T + t_cam_world[:3, 3]
        uv_pred = _project_points_cv(pts_cam, k_mat)
        return ((uv_pred - uv_obs) / pixel_sigma_px).ravel()

    prior_sigmas = np.array(
        [joint_offset_sigma_rad] * len(ARM_JOINTS)
        + ([cam_pos_sigma_m] * 3 + [cam_rot_sigma_rad] * 3 + [cam_fovy_sigma_deg]) * len(cam_names),
        dtype=np.float64,
    )

    def _total_residual(x: np.ndarray) -> np.ndarray:
        parts = [_obs_residuals(x, obs) for obs in observations]
        parts.append(x / prior_sigmas)
        return np.concatenate(parts)

    x0: npt.NDArray[np.float64] = np.zeros(n_params, dtype=np.float64)
    sol = least_squares(
        _total_residual,
        x0,
        method="trf",
        loss="soft_l1",
        f_scale=2.0,
        max_nfev=200,
    )
    x_hat = sol.x

    # Cluster residuals and Jacobians by cluster_id for two-level Godambe covariance.
    clusters: dict[Any, list[dict[str, Any]]] = {}
    for idx, obs in enumerate(observations):
        cid = obs.get("cluster_id", idx)
        clusters.setdefault(cid, []).append(obs)

    res_by_cluster: list[np.ndarray] = []
    jac_by_cluster: list[np.ndarray] = []
    for obs_list in clusters.values():

        def _cluster_fn(x: np.ndarray, items: list[dict[str, Any]] = obs_list) -> np.ndarray:
            return np.concatenate([_obs_residuals(x, item) for item in items])

        res_by_cluster.append(_cluster_fn(x_hat))
        jac_by_cluster.append(_numerical_jacobian(_cluster_fn, x_hat))

    prior_prec = np.diag(1.0 / (prior_sigmas**2))
    cov_godambe, cov_naive = compute_godambe_covariance(
        res_by_cluster,
        jac_by_cluster,
        prior_precision=prior_prec,
    )

    # Evaluate SAEP projection over 3D workspace probe points projected into each camera.
    ws_pts = DEFAULT_WORKSPACE_POINTS if workspace_points is None else np.asarray(workspace_points, float)
    q_ref: npt.NDArray[np.float64] = np.zeros(len(ARM_JOINTS), dtype=np.float64)

    def _task_map(x: np.ndarray) -> np.ndarray:
        dq, cams = _unpack(x)
        _, t_mount = _fk_ee_and_mount(q_ref + dq)
        outs: list[np.ndarray] = []
        for cn in cam_names:
            cam_cfg = nominal_cameras[cn]
            t_cam, fovy = cams[cn]
            t_world_cam = t_mount @ t_cam if cam_cfg.mount == "link" else t_cam
            t_cam_world = np.linalg.inv(t_world_cam)
            k_mat = _camera_k_from_fovy(float(np.clip(fovy, 10.0, 150.0)))
            pts_cam = (t_cam_world[:3, :3] @ ws_pts.T).T + t_cam_world[:3, 3]
            # Normalize pixel coordinates so image-space residuals are O(1).
            uv = _project_points_cv(pts_cam, k_mat) / np.array([640.0, 480.0])
            outs.append(uv.ravel())
        return np.concatenate(outs)

    j_full_to_task = _numerical_jacobian(_task_map, x_hat)
    # In this formulation the sim tunable space equals the calibrated tangent space around x_hat.
    saep_mean, saep_cov, saep_resid_rms = compute_saep_projection(
        np.zeros(n_params, dtype=np.float64),
        cov_godambe,
        j_full_to_task,
        j_full_to_task,
    )

    dq_hat, cams_hat = _unpack(x_hat)
    fitted_cameras: dict[str, CameraPoseCalibration] = {}
    for cn in cam_names:
        t_cam_hat, fovy_hat = cams_hat[cn]
        pos_hat, xy_hat = cv_pose_to_mjcf_pos_xyaxes(t_cam_hat)
        cam_res = [
            _obs_residuals(x_hat, obs) * pixel_sigma_px for obs in observations if str(obs["camera"]) == cn
        ]
        rmse_px = float(np.sqrt(np.mean(np.concatenate(cam_res) ** 2))) if cam_res else None
        fitted_cameras[cn] = CameraPoseCalibration(
            name=cn,
            mount=nominal_cameras[cn].mount,
            pos_m=pos_hat.tolist(),
            xyaxes=xy_hat.tolist(),
            fovy_deg=float(np.clip(fovy_hat, 10.0, 150.0)),
            reproj_rmse_px=rmse_px,
        )

    godambe_std = np.sqrt(np.maximum(np.diag(cov_godambe), 0.0))
    naive_std = np.sqrt(np.maximum(np.diag(cov_naive), 1e-18))
    std_ratios = godambe_std / naive_std
    ratio_median = float(np.median(std_ratios))
    ratio_max = float(np.max(std_ratios))

    return WorkspaceCalibration(
        cameras=fitted_cameras,
        joint_zero_offsets_rad={j: float(v) for j, v in zip(ARM_JOINTS, dq_hat, strict=True)},
        table_z_m=0.0,
        saep=SaepDistribution(
            param_names=param_names,
            mean_delta=saep_mean.tolist(),
            cov_matrix=saep_cov.tolist(),
            confidence_scale=1.0,
            clip_sigma=2.5,
        ),
        joint_mapping=joint_mapping_version,
        source={
            "kind": "roboras_joint_map_godambe_saep",
            "n_observations": len(observations),
            "n_clusters": len(clusters),
            "success": bool(sol.success),
            "cost": float(sol.cost),
            "godambe_to_naive_std_median": ratio_median,
            "godambe_to_naive_std_max": ratio_max,
            "saep_residual_rms": saep_resid_rms,
        },
    )


def _fmt_floats(vals: Sequence[float], precision: int = 6) -> str:
    return " ".join(f"{float(v):.{precision}f}" for v in vals)


def _replace_xml_attr(tag_text: str, attr: str, value: str) -> str:
    pattern = re.compile(rf'(\b{re.escape(attr)}\s*=\s*")[^"]*(")')
    if pattern.search(tag_text):
        return pattern.sub(rf"\g<1>{value}\g<2>", tag_text, count=1)
    # Insert before closing '/>' or '>'
    close = "/>" if tag_text.rstrip().endswith("/>") else ">"
    idx = tag_text.rfind(close)
    return f'{tag_text[:idx]} {attr}="{value}"{tag_text[idx:]}'


def _update_camera_tag(xml_text: str, cam: CameraPoseCalibration) -> tuple[str, bool]:
    pattern = re.compile(rf'<camera\b[^>]*\bname="{re.escape(cam.name)}"[^>]*/>')
    match = pattern.search(xml_text)
    if not match:
        return xml_text, False
    tag = match.group(0)
    tag = _replace_xml_attr(tag, "pos", _fmt_floats(cam.pos_m, 6))
    tag = _replace_xml_attr(tag, "xyaxes", _fmt_floats(cam.xyaxes, 6))
    tag = _replace_xml_attr(tag, "fovy", f"{cam.fovy_deg:.3f}")
    updated = xml_text[: match.start()] + tag + xml_text[match.end() :]
    return updated, True


def _update_mount_table_z(xml_text: str, table_z_m: float) -> tuple[str, bool]:
    pattern = re.compile(r'<body\b[^>]*\bname="nexarm_mount"[^>]*>')
    match = pattern.search(xml_text)
    if not match:
        return xml_text, False
    tag = match.group(0)
    pos_match = re.search(r'\bpos="([^"]*)"', tag)
    if not pos_match:
        return xml_text, False
    parts = [float(p) for p in pos_match.group(1).split()]
    if len(parts) != 3:
        return xml_text, False
    # Shift mount z by -table_z_m so the calibrated tabletop sits at z = 0 in MuJoCo.
    parts[2] -= float(table_z_m)
    tag = _replace_xml_attr(tag, "pos", _fmt_floats(parts, 6))
    updated = xml_text[: match.start()] + tag + xml_text[match.end() :]
    return updated, True


def apply_workspace_to_mjcf(
    ws_cal: WorkspaceCalibration,
    scene_xml_paths: Sequence[Path | str],
    *,
    nexarm_xml_path: Path | str | None = None,
    apply_wrist: bool = False,
    apply_table_z: bool = False,
    dry_run: bool = False,
) -> list[str]:
    """Update camera poses and optional mount height in MJCF XML files without stripping comments.

    Validates each modified XML by loading it via ``mujoco.MjModel``. When ``dry_run=True``, no files are
    written to disk.
    """
    summary: list[str] = []

    def _validate_and_write(path: Path, new_text: str) -> None:
        if dry_run:
            # Validate via temporary sibling so relative <include> and meshdir paths resolve properly.
            tmp = path.with_suffix(".roboras_dryrun.xml")
            try:
                tmp.write_text(new_text, encoding="utf-8")
                mujoco.MjModel.from_xml_path(str(tmp))
            finally:
                tmp.unlink(missing_ok=True)
        else:
            path.write_text(new_text, encoding="utf-8")
            mujoco.MjModel.from_xml_path(str(path))

    for scene_raw in scene_xml_paths:
        scene_path = resolve_model_path(scene_raw)
        text = scene_path.read_text(encoding="utf-8")
        changed = False
        for cam in ws_cal.cameras.values():
            if cam.mount != "world":
                continue
            text, hit = _update_camera_tag(text, cam)
            if hit:
                changed = True
                summary.append(
                    f"[{'DRY-RUN' if dry_run else 'UPDATED'}] {scene_path}: camera={cam.name} "
                    f"pos={_fmt_floats(cam.pos_m, 4)} fovy={cam.fovy_deg:.2f}"
                )
        if changed:
            _validate_and_write(scene_path, text)
        else:
            summary.append(f"[UNCHANGED] {scene_path}: no matching world cameras found")

    if nexarm_xml_path is not None and (apply_wrist or apply_table_z):
        arm_path = resolve_model_path(nexarm_xml_path)
        text = arm_path.read_text(encoding="utf-8")
        changed = False
        if apply_wrist:
            for cam in ws_cal.cameras.values():
                if cam.mount != "link":
                    continue
                text, hit = _update_camera_tag(text, cam)
                if hit:
                    changed = True
                    summary.append(
                        f"[{'DRY-RUN' if dry_run else 'UPDATED'}] {arm_path}: camera={cam.name} "
                        f"pos={_fmt_floats(cam.pos_m, 4)} fovy={cam.fovy_deg:.2f}"
                    )
        if apply_table_z and abs(ws_cal.table_z_m) > 1e-6:
            text, hit = _update_mount_table_z(text, ws_cal.table_z_m)
            if hit:
                changed = True
                summary.append(
                    f"[{'DRY-RUN' if dry_run else 'UPDATED'}] {arm_path}: nexarm_mount z shifted by {-ws_cal.table_z_m:+.6f} m"
                )
        if changed:
            _validate_and_write(arm_path, text)
        else:
            summary.append(f"[UNCHANGED] {arm_path}: no matching wrist camera or table_z change")

    return summary
