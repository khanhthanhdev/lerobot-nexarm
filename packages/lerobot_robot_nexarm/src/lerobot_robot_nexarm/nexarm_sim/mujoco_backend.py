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

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from .workspace_calibration import SaepDistribution

from lerobot_robot_nexarm.motors.mujoco_mapping import (
    HOME_POSITIONS,
    IDENTITY_MAPPING,
    MUJOCO_JOINTS,
    RAW_RANGES,
    JointMapping,
    joint_position_to_raw,
    raw_to_joint_position,
)
from lerobot_robot_nexarm.motors.nexarm import GRIPPER_CLOSED_POS, GRIPPER_OPEN_POS, JOINT_NAMES

__all__ = [
    "DEFAULT_CAMERA_COLOR_PATH",
    "HOME_POSITIONS",
    "MUJOCO_JOINTS",
    "RAW_RANGES",
    "SERVO_MAX_ACCEL_TICKS_S2",
    "SERVO_MAX_SPEED_TICKS_S",
    "SIM_DYNAMICS_MODEL",
    "DomainRandomizationRanges",
    "NexArmMujocoBackend",
    "load_camera_color",
    "resolve_model_path",
]

# Per-camera colour transforms applied to rendered frames (tools/nexarm/fit_camera_color.py). The scenes are lit
# and coloured to match the front webcam; the RealSense top camera renders the same scene with a blue, washed-out
# cast, which its transform reproduces.
DEFAULT_CAMERA_COLOR_PATH = Path("sim/calibration/camera_color.json")

# Names the servo model (MJCF servo classes plus the setpoint speed and acceleration caps). Calibrations and sim dataset reports
# record it, so data and fits made under other dynamics are detected.
SIM_DYNAMICS_MODEL = "hx_servo_v2"

# Fastest the servo setpoint may move, in raw ticks per second, in JOINT_NAMES order. Arm joints use the HX servo
# spec (0.2 s/60 deg = 3413 ticks/s): lag-aligned real demos never saturate them. The real gripper saturates at
# 3870 ticks/s (measured as 129 ticks/frame in 30 fps recordings; 193.5 ticks/frame at 20 fps).
SERVO_MAX_SPEED_TICKS_S: tuple[float, ...] = (3413.0, 3413.0, 3413.0, 3413.0, 3413.0, 3870.0)

# Fastest the servo setpoint speed may change, in raw ticks per second squared, in JOINT_NAMES order (None: no
# cap). Without it the stiff arm follows an instant speed change, and that jerk shakes a bowl out of a friction
# grasp (scripted pick-place fails without a cap). Replays of the real demos fit better the higher the cap is
# (holdout arm RMSE 13.0 ticks at 20k, 11.8 at 40k and with none), and at 20k the fitted time constants shrink
# to make up for it, so the value is the lowest one that no longer distorts the replay. The gripper is left
# uncapped so its stroke keeps the real duration.
SERVO_MAX_ACCEL_TICKS_S2: tuple[float | None, ...] = (40000.0, 40000.0, 40000.0, 40000.0, 40000.0, None)


def resolve_model_path(model_path: Path | str) -> Path:
    """Resolve a model path from either the current directory or checkout root."""

    model_path = Path(model_path).expanduser()
    if model_path.is_absolute():
        resolved = model_path
    elif model_path.exists():
        resolved = model_path.resolve()
    else:
        checkout_root = Path(__file__).resolve().parents[5]
        resolved = checkout_root / model_path
    if not resolved.is_file():
        raise FileNotFoundError(
            f"NexArm MuJoCo model not found at {resolved}. "
            "Export the Fusion model first or pass --robot.model_path."
        )
    return resolved


def load_camera_color(path: Path | str | None) -> dict[str, npt.NDArray[np.float32]]:
    """Per-camera 3x4 affine colour transforms ``rgb_out = matrix @ rgb + offset`` (RGB in [0, 1]).

    ``path`` is relative to the current directory or the checkout; None gives no transforms.
    """
    if path is None:
        return {}
    raw = json.loads(resolve_model_path(path).read_text(encoding="utf-8"))
    transforms: dict[str, npt.NDArray[np.float32]] = {}
    for name, entry in raw["cameras"].items():
        transform = np.concatenate(
            [
                np.asarray(entry["matrix"], dtype=np.float32),
                np.asarray(entry["offset"], dtype=np.float32)[:, None],
            ],
            axis=1,
        )
        if transform.shape != (3, 4) or not np.all(np.isfinite(transform)):
            raise ValueError(f"{path}: camera {name!r} needs a finite 3x3 matrix and 3-vector offset")
        transforms[name] = transform
    return transforms


@dataclass
class DomainRandomizationRanges:
    """Sampling ranges for per-episode domain randomization.

    Joint scales multiply the (possibly calibrated) nominal damping/frictionloss. Object ranges apply to
    every free-floating task object (``object_bodies``; ``None`` selects all bodies with a free joint).
    """

    camera_pos_m: float = 0.012
    camera_fovy_deg: float = 1.5
    camera_rot_rad: float = 0.035
    light_scale: tuple[float, float] = (0.75, 1.35)
    object_bodies: tuple[str, ...] | None = None
    object_friction: tuple[float, float] = (0.8, 2.2)
    # Objects with a jaw-only grip shell (the bowls) get ``object_friction`` on that shell only; their other
    # surfaces touch other objects and take this lower range. Nested bowls wedge-lock above ~0.43 (the tangent of
    # their wall angle), and pulling a locked pair apart flings the lower bowl.
    object_contact_friction: tuple[float, float] = (0.2, 0.4)
    object_mass_scale: tuple[float, float] = (0.8, 1.25)
    object_rgb_jitter: float = 0.12
    joint_damping_scale: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict.fromkeys(JOINT_NAMES, (0.8, 1.25))
    )
    joint_friction_scale: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict.fromkeys(JOINT_NAMES, (0.75, 1.30))
    )
    # Scales the servo's small-step response time, the parameter the real replays identify best.
    joint_time_constant_scale: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict.fromkeys(JOINT_NAMES, (0.8, 1.25))
    )
    # Each arm servo holds a constant offset of up to this many raw ticks from its command for the episode. The
    # real follower rests that far off (median 2-9 ticks per joint, 95th percentile up to 20), so a policy must
    # not expect the state to equal the action at rest.
    servo_offset_ticks: float = 6.0


class NexArmMujocoBackend:
    """MuJoCo state, control conversion, stepping, and camera rendering."""

    def __init__(
        self,
        model_path: Path,
        fps: int,
        camera_width: int,
        camera_height: int,
        camera_names: tuple[str, ...],
        action_delay_steps: int = 0,
        enable_domain_randomization: bool = False,
        init_qpos_noise_rad: float = 0.0,
        joint_mapping: JointMapping = IDENTITY_MAPPING,
        max_speed_ticks_s: Sequence[float] = SERVO_MAX_SPEED_TICKS_S,
        max_accel_ticks_s2: Sequence[float | None] | None = SERVO_MAX_ACCEL_TICKS_S2,
        camera_color_path: Path | str | None = DEFAULT_CAMERA_COLOR_PATH,
    ) -> None:
        self.model_path = resolve_model_path(model_path)
        # Colour transform per camera name, applied to every rendered frame; cameras not listed render as is.
        self.camera_color = load_camera_color(camera_color_path)
        # Real-to-sim sign and zero offset per arm joint (tools/nexarm/probe_joint_mapping.py).
        self.joint_mapping = joint_mapping
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self.fps = fps
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.camera_names = camera_names
        self.action_delay_steps = max(0, int(action_delay_steps))
        self.enable_domain_randomization = bool(enable_domain_randomization)
        # Uniform noise on the five arm joints (not the gripper) around home at every reset.
        self.init_qpos_noise_rad = float(init_qpos_noise_rad)
        self._action_queue: deque[dict[str, float]] = deque()
        self.dr_ranges = DomainRandomizationRanges()
        self.last_domain_params: dict[str, object] = {}
        self._renderer: mujoco.Renderer | None = None
        self._scratch_data: mujoco.MjData | None = None
        self.step_callback: Callable[[], None] | None = None

        self._joint_ids: dict[str, int] = {}
        self._actuator_ids: dict[str, int] = {}
        actuator_by_joint = {
            int(self.model.actuator_trnid[actuator_id, 0]): actuator_id
            for actuator_id in range(self.model.nu)
            if self.model.actuator_trnid[actuator_id, 0] >= 0
        }

        for feature_name, mujoco_joint_name in MUJOCO_JOINTS.items():
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, mujoco_joint_name)
            if joint_id < 0:
                raise ValueError(f"MuJoCo model is missing required joint {mujoco_joint_name!r}")
            if joint_id not in actuator_by_joint:
                raise ValueError(f"MuJoCo joint {mujoco_joint_name!r} has no actuator")
            self._joint_ids[feature_name] = joint_id
            self._actuator_ids[feature_name] = actuator_by_joint[joint_id]

        missing_cameras = [
            name
            for name in camera_names
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name) < 0
        ]
        if missing_cameras:
            raise ValueError(f"MuJoCo model is missing configured cameras: {missing_cameras}")

        self._camera_ids: dict[str, int] = {
            name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name) for name in camera_names
        }

        # Cache nominal parameters for resetting after domain randomization
        self._nominal_cam_pos: dict[str, np.ndarray] = {
            name: self.model.cam_pos[cid].copy() for name, cid in self._camera_ids.items()
        }
        self._nominal_cam_quat: dict[str, np.ndarray] = {
            name: self.model.cam_quat[cid].copy() for name, cid in self._camera_ids.items()
        }
        self._nominal_cam_fovy: dict[str, float] = {
            name: float(self.model.cam_fovy[cid]) for name, cid in self._camera_ids.items()
        }
        self._nominal_light_ambient = self.model.light_ambient.copy()
        self._nominal_light_diffuse = self.model.light_diffuse.copy()
        self._nominal_dof_damping = self.model.dof_damping.copy()
        self._nominal_dof_frictionloss = self.model.dof_frictionloss.copy()
        self._nominal_actuator_gainprm = self.model.actuator_gainprm.copy()
        self._nominal_actuator_biasprm = self.model.actuator_biasprm.copy()
        # Degrees of freedom each servo drives: its own joint plus any joint tied to it by an equality (the
        # second gripper jaw), so their damping counts toward the servo's time constant.
        self._servo_dofs: dict[str, list[int]] = {}
        for feature_name, joint_id in self._joint_ids.items():
            joints = {joint_id}
            for eq_id in np.flatnonzero(self.model.eq_type == mujoco.mjtEq.mjEQ_JOINT):
                pair = {int(self.model.eq_obj1id[eq_id]), int(self.model.eq_obj2id[eq_id])}
                if joint_id in pair:
                    joints |= pair
            self._servo_dofs[feature_name] = [int(self.model.jnt_dofadr[j]) for j in sorted(joints)]
        self._nominal_geom_friction = self.model.geom_friction.copy()
        self._nominal_geom_rgba = self.model.geom_rgba.copy()
        self._nominal_body_mass = self.model.body_mass.copy()
        self._nominal_body_inertia = self.model.body_inertia.copy()

        # Shrink the physics timestep slightly so an integer number of steps spans exactly one frame.
        control_period = 1.0 / fps
        self.steps_per_action = max(1, round(control_period / self.model.opt.timestep))
        self.model.opt.timestep = control_period / self.steps_per_action

        # Servo setpoint: set_action only sets the target; every physics substep moves the setpoint toward it at
        # no more than the joint's speed cap (and acceleration cap, when set) and writes it to the actuator.
        speeds = np.asarray(max_speed_ticks_s, dtype=np.float64)
        if speeds.shape != (len(JOINT_NAMES),) or not np.all(np.isfinite(speeds)) or np.any(speeds <= 0):
            raise ValueError(
                f"max_speed_ticks_s needs {len(JOINT_NAMES)} positive values, got {max_speed_ticks_s}"
            )
        accels = [None] * len(JOINT_NAMES) if max_accel_ticks_s2 is None else list(max_accel_ticks_s2)
        if len(accels) != len(JOINT_NAMES) or any(
            accel is not None and not (np.isfinite(accel) and accel > 0) for accel in accels
        ):
            raise ValueError(
                f"max_accel_ticks_s2 needs {len(JOINT_NAMES)} positive values or None, got {max_accel_ticks_s2}"
            )
        self.max_speed_ticks_s = tuple(float(speed) for speed in speeds)
        self.max_accel_ticks_s2 = tuple(None if accel is None else float(accel) for accel in accels)
        # The raw-to-joint mapping is affine per joint, so the limiter runs in control units.
        control_per_tick = np.array(
            [
                abs(float(np.diff(self.model.jnt_range[self._joint_ids["gripper"]])[0]))
                / (GRIPPER_CLOSED_POS - GRIPPER_OPEN_POS)
                if feature_name == "gripper"
                else 2.0 * np.pi / 4096.0
                for feature_name in JOINT_NAMES
            ]
        )
        self._servo_actuators = np.array([self._actuator_ids[name] for name in JOINT_NAMES])
        self._servo_max_velocity = speeds * control_per_tick
        # Speed cap and acceleration cap (None: uncapped) per joint, in control units.
        self._servo_caps = [
            (float(velocity), None if accel is None else float(accel * per_tick))
            for velocity, accel, per_tick in zip(
                self._servo_max_velocity, self.max_accel_ticks_s2, control_per_tick, strict=True
            )
        ]
        self._servo_target = np.zeros(len(JOINT_NAMES))
        self._servo_setpoint = np.zeros(len(JOINT_NAMES))
        self._servo_velocity = np.zeros(len(JOINT_NAMES))
        self._servo_control_per_tick = control_per_tick
        self._servo_offset = np.zeros(len(JOINT_NAMES))
        self._saep_distribution: SaepDistribution | None = None

    def set_camera_nominal(
        self,
        name: str,
        pos: npt.ArrayLike,
        xyaxes: npt.ArrayLike,
        fovy: float,
    ) -> None:
        """Update a camera's nominal pose and vertical field of view in place."""
        if name not in self._camera_ids:
            raise KeyError(f"Camera {name!r} is not configured")
        cid = self._camera_ids[name]
        pos_arr = np.asarray(pos, dtype=np.float64).reshape(3)
        xy_arr = np.asarray(xyaxes, dtype=np.float64).reshape(6)
        x_axis = xy_arr[:3] / np.linalg.norm(xy_arr[:3])
        y_raw = xy_arr[3:] - np.dot(xy_arr[3:], x_axis) * x_axis
        y_axis = y_raw / np.linalg.norm(y_raw)
        z_axis = np.cross(x_axis, y_axis)
        rot_mat = np.column_stack([x_axis, y_axis, z_axis])
        quat: npt.NDArray[np.float64] = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, rot_mat.ravel())

        self.model.cam_pos[cid] = pos_arr
        self.model.cam_quat[cid] = quat
        self.model.cam_fovy[cid] = float(fovy)
        self._nominal_cam_pos[name] = pos_arr.copy()
        self._nominal_cam_quat[name] = quat.copy()
        self._nominal_cam_fovy[name] = float(fovy)

    def raw_to_control(self, feature_name: str, raw_position: float) -> float:
        joint_range = self.model.jnt_range[self._joint_ids[feature_name]]
        return raw_to_joint_position(feature_name, raw_position, joint_range, self.joint_mapping)

    def control_to_raw(self, feature_name: str, control_position: float) -> float:
        joint_range = self.model.jnt_range[self._joint_ids[feature_name]]
        return joint_position_to_raw(feature_name, control_position, joint_range, self.joint_mapping)

    def clamp_action(self, action: Mapping[str, float]) -> dict[str, float]:
        """Validate a raw action and clip every joint to the command range the follower accepts."""
        missing = [f"{name}.pos" for name in JOINT_NAMES if f"{name}.pos" not in action]
        if missing:
            raise KeyError(f"NexArm simulation action is missing keys: {missing}")
        clamped: dict[str, float] = {}
        for feature_name in JOINT_NAMES:
            key = f"{feature_name}.pos"
            raw_low, raw_high = RAW_RANGES[feature_name]
            clamped[key] = float(np.clip(float(action[key]), raw_low, raw_high))
        return clamped

    def randomize_domain(self, rng: np.random.Generator | None = None) -> dict[str, object]:
        """Apply Visual and Dynamics Domain Randomization and return the sampled parameters."""
        if rng is None:
            rng = np.random.default_rng()
        ranges = self.dr_ranges
        params: dict[str, object] = {}

        # 1. Camera extrinsics & intrinsics perturbation
        saep_draw = self._saep_distribution.sample(rng) if self._saep_distribution is not None else None
        if saep_draw is not None:
            params["saep"] = True
            params["saep_draw"] = saep_draw
        cameras: dict[str, dict[str, object]] = {}
        for name, cid in self._camera_ids.items():
            if saep_draw is not None and any(k.startswith(f"{name}.") for k in saep_draw):
                pos_delta = np.array(
                    [
                        saep_draw.get(f"{name}.pos_x", 0.0),
                        saep_draw.get(f"{name}.pos_y", 0.0),
                        saep_draw.get(f"{name}.pos_z", 0.0),
                    ],
                    dtype=np.float64,
                )
                fovy_delta = float(saep_draw.get(f"{name}.fovy_deg", 0.0))
                euler_noise = np.array(
                    [
                        saep_draw.get(f"{name}.rot_x", 0.0),
                        saep_draw.get(f"{name}.rot_y", 0.0),
                        saep_draw.get(f"{name}.rot_z", 0.0),
                    ],
                    dtype=np.float64,
                )
            else:
                pos_delta = rng.uniform(-ranges.camera_pos_m, ranges.camera_pos_m, size=3)
                fovy_delta = float(rng.uniform(-ranges.camera_fovy_deg, ranges.camera_fovy_deg))
                euler_noise = rng.uniform(-ranges.camera_rot_rad, ranges.camera_rot_rad, size=3)
            self.model.cam_pos[cid] = self._nominal_cam_pos[name] + pos_delta
            self.model.cam_fovy[cid] = self._nominal_cam_fovy[name] + fovy_delta
            delta_q = np.array([1.0, euler_noise[0] / 2, euler_noise[1] / 2, euler_noise[2] / 2])
            delta_q /= np.linalg.norm(delta_q)
            w1, x1, y1, z1 = self._nominal_cam_quat[name]
            w2, x2, y2, z2 = delta_q
            perturbed_q = np.array(
                [
                    w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                    w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                    w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                ]
            )
            self.model.cam_quat[cid] = perturbed_q / np.linalg.norm(perturbed_q)
            cameras[name] = {
                "pos_delta_m": pos_delta.tolist(),
                "fovy_delta_deg": fovy_delta,
                "rot_delta_rad": euler_noise.tolist(),
            }
        params["cameras"] = cameras

        # 2. Lighting intensity & color variation
        light_scale = float(rng.uniform(*ranges.light_scale))
        for i in range(self.model.nlight):
            self.model.light_ambient[i] = np.clip(
                self._nominal_light_ambient[i] * light_scale * rng.uniform(0.9, 1.1, size=3),
                0.05,
                0.95,
            )
            self.model.light_diffuse[i] = np.clip(
                self._nominal_light_diffuse[i] * light_scale * rng.uniform(0.9, 1.1, size=3),
                0.1,
                1.0,
            )
        params["light_scale"] = light_scale

        # 3. Floor & task-object visual / physical properties
        # The committed scenes render `floor_visual`; `floor` is their hidden collision plane.
        floor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor_visual")
        if floor_id < 0:
            floor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        if floor_id >= 0:
            # Brighten or darken the nominal (material) colour with a slight tint, so a wood tabletop stays
            # wood-toned. Writing geom_rgba overrides the material colour but keeps its texture.
            mat_id = self.model.geom_matid[floor_id]
            nominal_rgb = (
                self.model.mat_rgba[mat_id, :3] if mat_id >= 0 else self._nominal_geom_rgba[floor_id, :3]
            )
            scale = rng.uniform(0.8, 1.15) * rng.uniform(0.93, 1.07, size=3)
            floor_rgb = np.clip(nominal_rgb * scale, 0.0, 1.0)
            self.model.geom_rgba[floor_id, :3] = floor_rgb
            params["floor_rgb"] = floor_rgb.tolist()

        objects: dict[str, dict[str, object]] = {}
        for body_name, body_id in self._object_body_ids(ranges.object_bodies).items():
            friction = float(rng.uniform(*ranges.object_friction))
            mass_scale = float(rng.uniform(*ranges.object_mass_scale))
            rgb_delta = rng.uniform(-ranges.object_rgb_jitter, ranges.object_rgb_jitter, size=3)
            geom_ids = np.flatnonzero(self.model.geom_bodyid == body_id)
            jaw_only = (self.model.geom_contype[geom_ids] > 0) & (self.model.geom_conaffinity[geom_ids] == 0)
            contact_friction = float(rng.uniform(*ranges.object_contact_friction)) if jaw_only.any() else None
            colored = False
            for geom_id, grip_shell in zip(geom_ids, jaw_only, strict=True):
                if self.model.geom_contype[geom_id] or self.model.geom_conaffinity[geom_id]:
                    use_grip = contact_friction is None or grip_shell
                    self.model.geom_friction[geom_id, 0] = friction if use_grip else contact_friction
                # Material colors (e.g. the bowl colors named in the task prompt) stay fixed;
                # only visible geoms colored by their own rgba are jittered.
                if self.model.geom_matid[geom_id] < 0 and self.model.geom_group[geom_id] < 3:
                    self.model.geom_rgba[geom_id, :3] = np.clip(
                        self._nominal_geom_rgba[geom_id, :3] + rgb_delta, 0.0, 1.0
                    )
                    colored = True
            self.model.body_mass[body_id] = self._nominal_body_mass[body_id] * mass_scale
            self.model.body_inertia[body_id] = self._nominal_body_inertia[body_id] * mass_scale
            objects[body_name] = {
                "friction": friction,
                "contact_friction": contact_friction,
                "mass_scale": mass_scale,
                "rgb_delta": rgb_delta.tolist() if colored else None,
            }
        params["objects"] = objects
        if objects:
            self._recompute_mass_constants()

        # 4. Servo dynamics (damping, frictionloss and response time constant)
        joints: dict[str, dict[str, float]] = {}
        for feature_name in self._joint_ids:
            damping_scale = float(rng.uniform(*ranges.joint_damping_scale[feature_name]))
            friction_scale = float(rng.uniform(*ranges.joint_friction_scale[feature_name]))
            time_constant_scale = float(rng.uniform(*ranges.joint_time_constant_scale[feature_name]))
            self.scale_joint_dynamics(
                feature_name,
                damping=damping_scale,
                frictionloss=friction_scale,
                time_constant=time_constant_scale,
            )
            joints[feature_name] = {
                "damping_scale": damping_scale,
                "frictionloss_scale": friction_scale,
                "time_constant_scale": time_constant_scale,
            }
        if saep_draw is not None and any(k.startswith("joint_offset.") for k in saep_draw):
            offsets_rad = np.array(
                [saep_draw.get(f"joint_offset.{name}", 0.0) for name in JOINT_NAMES[:-1]],
                dtype=np.float64,
            )
            self._servo_offset[:-1] = offsets_rad
            offsets = offsets_rad / self._servo_control_per_tick[:-1]
        else:
            offsets = rng.uniform(
                -ranges.servo_offset_ticks, ranges.servo_offset_ticks, size=len(JOINT_NAMES) - 1
            )
            self._servo_offset[:-1] = offsets * self._servo_control_per_tick[:-1]
        for feature_name, offset in zip(JOINT_NAMES[:-1], offsets, strict=True):
            joints[feature_name]["offset_ticks"] = float(offset)
        params["joints"] = joints
        return params

    def scale_joint_dynamics(
        self,
        feature_name: str,
        *,
        kp: float = 1.0,
        damping: float = 1.0,
        frictionloss: float = 1.0,
        time_constant: float = 1.0,
    ) -> None:
        """Set one servo's dynamics to multiples of the nominal model.

        ``kv`` is recomputed so the small-step time constant ``(kv + damping) / kp`` is the nominal one times
        ``time_constant``: ``kp`` then only sets the holding stiffness and ``damping`` the saturated top speed.
        """
        dofs = self._servo_dofs[feature_name]
        actuator_id = self._actuator_ids[feature_name]
        nominal_kp = float(self._nominal_actuator_gainprm[actuator_id, 0])
        nominal_kv = -float(self._nominal_actuator_biasprm[actuator_id, 2])
        nominal_damping = float(self._nominal_dof_damping[dofs].sum())
        tau = (nominal_kv + nominal_damping) / nominal_kp * time_constant
        self.model.dof_damping[dofs] = self._nominal_dof_damping[dofs] * damping
        self.model.dof_frictionloss[dofs] = self._nominal_dof_frictionloss[dofs] * frictionloss
        self.model.actuator_gainprm[actuator_id, 0] = nominal_kp * kp
        self.model.actuator_biasprm[actuator_id, 1] = -nominal_kp * kp
        self.model.actuator_biasprm[actuator_id, 2] = -max(
            0.0, tau * nominal_kp * kp - nominal_damping * damping
        )

    def _object_body_ids(self, names: tuple[str, ...] | None) -> dict[str, int]:
        """Task objects to randomize: the named bodies, or every body that owns a free joint."""
        if names is not None:
            ids = {name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) for name in names}
            missing = sorted(name for name, body_id in ids.items() if body_id < 0)
            if missing:
                raise ValueError(f"MuJoCo model is missing domain-randomized object bodies: {missing}")
            return ids
        free_bodies = {
            int(self.model.jnt_bodyid[joint_id])
            for joint_id in range(self.model.njnt)
            if self.model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE
        }
        return {
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id) or f"body_{body_id}": body_id
            for body_id in sorted(free_bodies)
        }

    def snapshot_nominal_dynamics(self) -> None:
        """Adopt the current dynamics as the nominal values that domain randomization perturbs."""
        self._nominal_dof_damping = self.model.dof_damping.copy()
        self._nominal_dof_frictionloss = self.model.dof_frictionloss.copy()
        self._nominal_actuator_gainprm = self.model.actuator_gainprm.copy()
        self._nominal_actuator_biasprm = self.model.actuator_biasprm.copy()
        self._nominal_geom_friction = self.model.geom_friction.copy()
        self._nominal_body_mass = self.model.body_mass.copy()
        self._nominal_body_inertia = self.model.body_inertia.copy()

    def reset_domain(self) -> None:
        """Restore nominal camera, lighting, material, and dynamics parameters."""
        for name, cid in self._camera_ids.items():
            self.model.cam_pos[cid] = self._nominal_cam_pos[name].copy()
            self.model.cam_quat[cid] = self._nominal_cam_quat[name].copy()
            self.model.cam_fovy[cid] = self._nominal_cam_fovy[name]
        self.model.light_ambient[:] = self._nominal_light_ambient
        self.model.light_diffuse[:] = self._nominal_light_diffuse
        self.model.dof_damping[:] = self._nominal_dof_damping
        self.model.dof_frictionloss[:] = self._nominal_dof_frictionloss
        self.model.actuator_gainprm[:] = self._nominal_actuator_gainprm
        self.model.actuator_biasprm[:] = self._nominal_actuator_biasprm
        self.model.geom_friction[:] = self._nominal_geom_friction
        self.model.geom_rgba[:] = self._nominal_geom_rgba
        mass_changed = not (
            np.array_equal(self.model.body_mass, self._nominal_body_mass)
            and np.array_equal(self.model.body_inertia, self._nominal_body_inertia)
        )
        self.model.body_mass[:] = self._nominal_body_mass
        self.model.body_inertia[:] = self._nominal_body_inertia
        if mass_changed:
            self._recompute_mass_constants()
        self._servo_offset[:] = 0.0

    def _recompute_mass_constants(self) -> None:
        """Recompute the model constants derived from body masses and inertias after changing them.

        ``mj_setConst`` updates the subtree masses, the inverse weights the constraint solver scales by, ``dof_M0``
        and the mean mass and inertia statistics; it leaves every randomized field alone. It also recomputes the
        ``<statistic>`` center and extent that the MJCF sets (the extent scales the cameras' clipping planes), so
        those are restored. It runs on scratch data so the simulation state is untouched.
        """
        center = self.model.stat.center.copy()
        extent = float(self.model.stat.extent)
        if self._scratch_data is None:
            self._scratch_data = mujoco.MjData(self.model)
        mujoco.mj_setConst(self.model, self._scratch_data)
        self.model.stat.center[:] = center
        self.model.stat.extent = extent

    def reset(self, settle_steps: int = 0, rng: np.random.Generator | None = None) -> None:
        if self.enable_domain_randomization:
            self.last_domain_params = self.randomize_domain(rng)
        else:
            self.reset_domain()
            self.last_domain_params = {}

        start = {f"{name}.pos": float(HOME_POSITIONS[name]) for name in JOINT_NAMES}
        if self.init_qpos_noise_rad > 0.0:
            # Drawn after the domain randomization, so zero noise leaves every other draw unchanged.
            noise_rng = rng if rng is not None else np.random.default_rng()
            for feature_name in JOINT_NAMES[:-1]:
                key = f"{feature_name}.pos"
                noise = noise_rng.uniform(-self.init_qpos_noise_rad, self.init_qpos_noise_rad)
                start[key] = self.control_to_raw(
                    feature_name, self.raw_to_control(feature_name, start[key]) + noise
                )
        # Teleport to the start pose (clamped to the command range) and hold it.
        self.set_joint_positions(start)
        for _ in range(settle_steps):
            mujoco.mj_step(self.model, self.data)

    def set_joint_positions(self, positions: Mapping[str, float]) -> None:
        """Teleport the arm to raw servo positions (zero velocity) and hold them as the control target."""
        mujoco.mj_resetData(self.model, self.data)
        pose: dict[str, float] = {}
        for feature_name in JOINT_NAMES:
            raw_low, raw_high = RAW_RANGES[feature_name]
            raw = float(np.clip(float(positions[f"{feature_name}.pos"]), raw_low, raw_high))
            control = self.raw_to_control(feature_name, raw)
            self.data.ctrl[self._actuator_ids[feature_name]] = control
            self.data.qpos[self.model.jnt_qposadr[self._joint_ids[feature_name]]] = control
            pose[f"{feature_name}.pos"] = raw
        self._servo_target[:] = self.data.ctrl[self._servo_actuators]
        self._servo_setpoint[:] = self._servo_target
        self.data.ctrl[self._servo_actuators] = self._servo_setpoint + self._servo_offset
        self._servo_velocity[:] = 0.0
        self._action_queue.clear()
        for _ in range(self.action_delay_steps):
            self._action_queue.append(dict(pose))
        mujoco.mj_forward(self.model, self.data)

    def set_action(self, action: Mapping[str, float]) -> dict[str, float]:
        """Set the servo target; ``step`` moves the actuator setpoint toward it at the servo's speed."""
        sent = self.clamp_action(action)
        for index, feature_name in enumerate(JOINT_NAMES):
            self._servo_target[index] = self.raw_to_control(feature_name, sent[f"{feature_name}.pos"])
        return sent

    def commanded_position(self, feature_name: str) -> float:
        """Raw position the servo is currently commanded to (after any action delay), not the ramped setpoint."""
        return self.control_to_raw(feature_name, float(self._servo_target[JOINT_NAMES.index(feature_name)]))

    def _advance_servo_setpoint(self, dt: float) -> None:
        # Runs every physics substep. Plain floats: NumPy calls on six elements cost more than mj_step itself.
        targets, setpoints, velocities = (
            self._servo_target.tolist(),
            self._servo_setpoint.tolist(),
            self._servo_velocity.tolist(),
        )
        for i, (max_velocity, max_accel) in enumerate(self._servo_caps):
            error = targets[i] - setpoints[i]
            if max_accel is None:
                step = min(max(error, -max_velocity * dt), max_velocity * dt)
            else:
                # A trapezoidal profile: the fastest speed that can still stop at the target, ramped by the cap.
                distance = abs(error)
                # min() keeps a NaN only in first place, and an invalid target must not become a speed command.
                desired = min(distance / dt, max_velocity, math.sqrt(2.0 * max_accel * distance))
                if error < 0:
                    desired = -desired
                velocity = velocities[i]
                step = min(max(desired, velocity - max_accel * dt), velocity + max_accel * dt) * dt
                if abs(step) > distance:
                    step = error
            velocities[i] = step / dt
            setpoints[i] += step
        self._servo_velocity[:] = velocities
        self._servo_setpoint[:] = setpoints
        self.data.ctrl[self._servo_actuators] = self._servo_setpoint + self._servo_offset

    def step(self, action: Mapping[str, float] | None = None) -> dict[str, float] | None:
        """Advance one control period; returns the action applied this tick (delayed when latency is set)."""
        if action is not None:
            if self.action_delay_steps > 0:
                self._action_queue.append(self.clamp_action(action))
                sent = self.set_action(self._action_queue.popleft())
            else:
                sent = self.set_action(action)
        else:
            sent = None
        dt = float(self.model.opt.timestep)
        for _ in range(self.steps_per_action):
            self._advance_servo_setpoint(dt)
            if self.step_callback is not None:
                self.step_callback()
            mujoco.mj_step(self.model, self.data)
        return sent

    def joint_positions(self) -> dict[str, float]:
        positions: dict[str, float] = {}
        for feature_name in JOINT_NAMES:
            joint_id = self._joint_ids[feature_name]
            qpos = float(self.data.qpos[self.model.jnt_qposadr[joint_id]])
            positions[f"{feature_name}.pos"] = self.control_to_raw(feature_name, qpos)
        return positions

    def observed_joint_positions(self) -> dict[str, float]:
        """Joint positions as the real follower reports them: whole raw servo ticks."""
        return {key: float(round(value)) for key, value in self.joint_positions().items()}

    def solve_ik(
        self,
        target_xyz: npt.ArrayLike,
        *,
        site_name: str = "gripper_frame",
        max_iterations: int = 120,
        tolerance_m: float = 0.003,
        restarts: int = 8,
        seed: int = 0,
    ) -> dict[str, float] | None:
        """Solve position-only IK for deterministic scripted data generation."""

        target = np.asarray(target_xyz, dtype=np.float64)
        if target.shape != (3,):
            raise ValueError(f"target_xyz must have shape (3,), got {target.shape}")
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if site_id < 0:
            raise ValueError(f"MuJoCo model is missing required IK site {site_name!r}")

        arm_names = JOINT_NAMES[:-1]
        qpos_addresses = [
            int(self.model.jnt_qposadr[self._joint_ids[feature_name]]) for feature_name in arm_names
        ]
        dof_addresses = [
            int(self.model.jnt_dofadr[self._joint_ids[feature_name]]) for feature_name in arm_names
        ]
        rng = np.random.default_rng(seed)
        for restart in range(restarts + 1):
            working = mujoco.MjData(self.model)
            working.qpos[:] = self.data.qpos
            if restart:
                for feature_name, qpos_address in zip(arm_names, qpos_addresses, strict=True):
                    low, high = self.model.jnt_range[self._joint_ids[feature_name]]
                    working.qpos[qpos_address] = rng.uniform(low * 0.8, high * 0.8)

            for _ in range(max_iterations):
                # Poses and Jacobians only: collisions and dynamics would dominate the iteration.
                mujoco.mj_kinematics(self.model, working)
                mujoco.mj_comPos(self.model, working)
                error = target - working.site_xpos[site_id]
                if np.linalg.norm(error) <= tolerance_m:
                    return {
                        feature_name: self.control_to_raw(
                            feature_name,
                            float(working.qpos[qpos_address]),
                        )
                        for feature_name, qpos_address in zip(
                            arm_names,
                            qpos_addresses,
                            strict=True,
                        )
                    }

                jacobian = np.zeros((3, self.model.nv), dtype=np.float64)
                mujoco.mj_jacSite(self.model, working, jacobian, None, site_id)
                selected = jacobian[:, dof_addresses]
                damping = 1e-3
                delta = selected.T @ np.linalg.solve(
                    selected @ selected.T + damping * np.eye(3),
                    error,
                )
                delta = np.clip(delta, -0.15, 0.15)
                for index, (feature_name, qpos_address) in enumerate(
                    zip(arm_names, qpos_addresses, strict=True)
                ):
                    low, high = self.model.jnt_range[self._joint_ids[feature_name]]
                    working.qpos[qpos_address] = np.clip(
                        working.qpos[qpos_address] + delta[index],
                        low,
                        high,
                    )
        return None

    def site_position(self, name: str) -> npt.NDArray[np.float64]:
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
        if site_id < 0:
            raise ValueError(f"MuJoCo model is missing site {name!r}")
        return self.data.site_xpos[site_id].copy()

    def body_position(self, name: str) -> npt.NDArray[np.float64]:
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            raise ValueError(f"MuJoCo model is missing body {name!r}")
        return self.data.xpos[body_id].copy()

    def geom_position(self, name: str) -> npt.NDArray[np.float64]:
        geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if geom_id < 0:
            raise ValueError(f"MuJoCo model is missing geom {name!r}")
        return self.data.geom_xpos[geom_id].copy()

    def render(self, camera_name: str) -> npt.NDArray[np.uint8]:
        if camera_name not in self.camera_names:
            raise KeyError(f"Camera {camera_name!r} is not configured")
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model,
                height=self.camera_height,
                width=self.camera_width,
            )
        self._renderer.update_scene(self.data, camera=camera_name)
        frame = self._renderer.render()
        transform = self.camera_color.get(camera_name)
        if transform is None:
            return frame.copy()
        rgb = frame.astype(np.float32) @ (transform[:, :3].T / 255.0) + transform[:, 3]
        return (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
