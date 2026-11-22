"""cuRobo collision-free joint-space planning for the NexArm MuJoCo sim (sim/curobo/nexarm.yml).

``CuroboPlanner`` mirrors the sim scene into cuRobo once: the table (the floor plane), every static box of the
workcell except the plate and rails the arm stands on, and the three bowls as meshes. Each ``plan`` call moves
the bowls to where MuJoCo has them, attaches a held bowl to the gripper, and plans from the arm's current
joints to a goal given in raw servo ticks; the path comes back as raw-tick waypoints for the sim's position
actuators. cuRobo plans in the URDF base frame,
which sits in the sim world at joint 1's foot, axis-aligned with it (checked to 0.002 mm by FK).

cuRobo needs Linux, an NVIDIA GPU and the ``curobo`` extra (``uv sync --extra curobo``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from lerobot_robot_nexarm.nexarm_sim.mujoco_backend import MUJOCO_JOINTS

DEFAULT_CONFIG = Path("sim/curobo/nexarm.yml")
ARM_FEATURES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
BOWL_COLORS = ("red", "blue", "black")
JOINT_1_HEIGHT_M = 0.049  # joint_1 origin above the URDF base_link frame
TABLE_THICKNESS_M = 0.1
# Distance at which cuRobo starts pushing the arm (and a held bowl) away from obstacles.
COLLISION_ACTIVATION_M = 0.01
ATTACHED_SPHERES = 40  # extra_collision_spheres of attached_object in the robot config
MOUNT_MARGIN_M = 0.01  # Static boxes this close to the base_link collision box count as the arm's mount


def load_robot_config(path: Path, lock_joints: dict[str, float] | None = None) -> dict[str, Any]:
    """Load a cuRobo robot config with its URDF paths made absolute, optionally locking more joints."""
    config = yaml.safe_load(path.read_text())
    kinematics = config["robot_cfg"]["kinematics"]
    for key in ("urdf_path", "asset_root_path"):
        kinematics[key] = str((path.parent / kinematics[key]).resolve())
    if lock_joints:
        kinematics["lock_joints"] = {**kinematics["lock_joints"], **lock_joints}
    return config


def base_origin(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Position of the URDF base_link frame (cuRobo's planning frame) in the sim world."""
    mujoco.mj_kinematics(model, data)
    joint_1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, MUJOCO_JOINTS["shoulder_pan"])
    return data.xanchor[joint_1] - [0.0, 0.0, JOINT_1_HEIGHT_M]


def _world_aabb(data: mujoco.MjData, model: mujoco.MjModel, geom: int) -> tuple[np.ndarray, np.ndarray]:
    """World-axis bounds of a box geom."""
    half = np.abs(data.geom_xmat[geom].reshape(3, 3)) @ model.geom_size[geom]
    return data.geom_xpos[geom] - half, data.geom_xpos[geom] + half


def _pose(position: np.ndarray, rotation: np.ndarray) -> list[float]:
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, np.asarray(rotation, dtype=np.float64).reshape(-1))
    return [*map(float, position), *map(float, quaternion)]


class CuroboPlanner:
    """One warmed cuRobo motion planner for a NexArm sim backend, reused for every plan."""

    def __init__(self, backend: Any, config_path: Path = DEFAULT_CONFIG) -> None:
        import torch
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.scene import Cuboid, Mesh, Scene
        from curobo.types import JointState, Pose

        self._torch, self._JointState, self._Pose, self._Mesh = torch, JointState, Pose, Mesh
        self.backend = backend
        model, data = backend.model, backend.data
        self._origin = base_origin(model, data)
        self._scratch = mujoco.MjData(model)

        robot_root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "nexarm_mount")
        base_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        base_boxes = [
            _world_aabb(data, model, geom)
            for geom in range(model.ngeom)
            if model.geom_bodyid[geom] == base_body and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX
        ]
        cuboids = []
        for geom in range(model.ngeom):
            if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            body = int(model.geom_bodyid[geom])
            root = body
            while model.body_parentid[root] != 0:
                root = int(model.body_parentid[root])
            if root == robot_root or model.body_jntnum[root] > 0:  # the arm and its mount, and the bowls
                continue
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or f"geom_{geom}"
            position = data.geom_xpos[geom] - self._origin
            rotation = data.geom_xmat[geom].reshape(3, 3)
            if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
                # The plate and rails the arm stands on overlap its base spheres, and the base never moves.
                low, high = _world_aabb(data, model, geom)
                if any(
                    np.all(low <= b_high + MOUNT_MARGIN_M) and np.all(b_low - MOUNT_MARGIN_M <= high)
                    for b_low, b_high in base_boxes
                ):
                    continue
                cuboids.append(
                    Cuboid(name=name, pose=_pose(position, rotation), dims=list(2 * model.geom_size[geom]))
                )
            elif model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE:  # the tabletop
                half = model.geom_size[geom][:2]
                top = position - rotation[:, 2] * TABLE_THICKNESS_M / 2
                cuboids.append(
                    Cuboid(name=name, pose=_pose(top, rotation), dims=[*(2 * half), TABLE_THICKNESS_M])
                )

        mesh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, "bowl")
        vertices = model.mesh_vert[
            model.mesh_vertadr[mesh_id] : model.mesh_vertadr[mesh_id] + model.mesh_vertnum[mesh_id]
        ]
        faces = model.mesh_face[
            model.mesh_faceadr[mesh_id] : model.mesh_faceadr[mesh_id] + model.mesh_facenum[mesh_id]
        ]
        self._bowl_vertices = vertices.astype(float).tolist()
        self._bowl_faces = faces.reshape(-1, 3).astype(int).tolist()
        self._bowl_geoms = {
            color: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"bowl_{color}_visual")
            for color in BOWL_COLORS
        }
        bowls = [
            Mesh(
                name=f"bowl_{color}",
                pose=self._bowl_pose(data, color),
                vertices=self._bowl_vertices,
                faces=self._bowl_faces,
            )
            for color in BOWL_COLORS
        ]

        self.scene = Scene(cuboid=cuboids, mesh=bowls)
        self.planner = MotionPlanner(
            MotionPlannerCfg.create(
                robot=load_robot_config(config_path),
                scene_model=self.scene,
                collision_cache={"cuboid": len(cuboids), "mesh": len(bowls)},
                optimizer_collision_activation_distance=COLLISION_ACTIVATION_M,
                # The sim servos follow the path at human speed (the generator retimes it), so cuRobo's torque
                # check on its own time-optimal timing would only reject paths for no reason.
                enable_inverse_dynamics=False,
                use_cuda_graph=True,
            )
        )
        self.planner.warmup(enable_graph=True, num_warmup_iterations=3)
        self.joint_names = list(self.planner.joint_names)
        feature_by_joint = {joint: feature for feature, joint in MUJOCO_JOINTS.items()}
        self._features = [feature_by_joint[name] for name in self.joint_names]
        self._qpos_addresses = [
            int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])
            for name in self.joint_names
        ]

    def _bowl_pose(self, data: mujoco.MjData, color: str) -> list[float]:
        geom = self._bowl_geoms[color]
        return _pose(data.geom_xpos[geom] - self._origin, data.geom_xmat[geom].reshape(3, 3))

    def _joint_state(self, positions: list[float]) -> Any:
        tensor = self._torch.tensor([positions], device="cuda", dtype=self._torch.float32)
        return self._JointState.from_position(tensor, joint_names=self.joint_names)

    def plan(self, goal: dict[str, float], *, held_bowl: str | None = None) -> list[dict[str, float]] | None:
        """Collision-free path from the arm's current joints to ``goal`` (raw ticks of the five arm joints).

        ``held_bowl`` names the bowl in the jaws, which moves with the gripper and is not an obstacle. Returns
        raw-tick waypoints ending at ``goal``, or None when cuRobo finds no path.
        """
        backend, data = self.backend, self.backend.data
        checker = self.planner.scene_collision_checker
        for color in BOWL_COLORS:
            checker.update_obstacle_pose(f"bowl_{color}", self._Pose.from_list(self._bowl_pose(data, color)))
        self.planner.reset_seed()  # graph nodes from the last scene no longer hold

        start = self._joint_state([float(data.qpos[address]) for address in self._qpos_addresses])
        if held_bowl is not None:
            self.planner.attachment_manager.attach(
                start,
                [
                    self._Mesh(
                        name=f"held_{held_bowl}",
                        pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                        vertices=self._bowl_vertices,
                        faces=self._bowl_faces,
                    )
                ],
                link_name="attached_object",
                num_spheres=ATTACHED_SPHERES,
                world_objects_pose_offset=self._Pose.from_list(self._bowl_pose(data, held_bowl)),
                disable_obstacle_names=[f"bowl_{held_bowl}"],
            )
        try:
            target = self._joint_state(
                [backend.raw_to_control(feature, goal[feature]) for feature in self._features]
            )
            result = self.planner.plan_cspace(target, start)
        finally:
            if held_bowl is not None:
                self.planner.attachment_manager.detach()
        if result is None or not bool(result.success.any()):
            return None

        trajectory = result.get_interpolated_plan()
        names = list(trajectory.joint_names)
        columns = [names.index(name) for name in self.joint_names]
        positions = trajectory.position.reshape(-1, len(names))[:, columns].cpu().numpy()
        path = [
            {
                feature: backend.control_to_raw(feature, float(value))
                for feature, value in zip(self._features, row, strict=True)
            }
            for row in positions
        ]
        path.append({feature: float(goal[feature]) for feature in self._features})
        return path

    def point_path_length(self, path: list[dict[str, float]], site: str, offset: np.ndarray) -> float:
        """Length in meters of the path a point fixed in ``site``'s frame sweeps through the waypoints."""
        model, scratch = self.backend.model, self._scratch
        scratch.qpos[:] = self.backend.data.qpos
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)
        points = []
        for waypoint in path:
            for feature, address in zip(self._features, self._qpos_addresses, strict=True):
                scratch.qpos[address] = self.backend.raw_to_control(feature, waypoint[feature])
            mujoco.mj_kinematics(model, scratch)
            points.append(scratch.site_xpos[site_id] + scratch.site_xmat[site_id].reshape(3, 3) @ offset)
        return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
