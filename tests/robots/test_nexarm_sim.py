# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from lerobot_robot_nexarm.motors.mujoco_mapping import reachable_raw_range
from lerobot_robot_nexarm.motors.nexarm import (
    GRIPPER_CLOSED_POS,
    GRIPPER_OPEN_POS,
    JOINT_NAMES,
    POSITION_MAX,
    POSITION_MIN,
    raw_to_radians,
)
from lerobot_robot_nexarm.nexarm_sim import (
    NexArmPickPlaceTask,
    NexArmSim,
    NexArmSimConfig,
)
from lerobot_robot_nexarm.nexarm_sim.mujoco_backend import HOME_POSITIONS, RAW_RANGES, NexArmMujocoBackend
from tests.opengl import require_opengl

MODEL_PATH = Path(__file__).resolve().parents[2] / "sim" / "description" / "mjcf" / "scene.xml"


@pytest.fixture
def backend() -> NexArmMujocoBackend:
    backend = NexArmMujocoBackend(
        model_path=MODEL_PATH,
        fps=30,
        camera_width=160,
        camera_height=120,
        camera_names=("front", "wrist"),
    )
    backend.reset()
    yield backend
    backend.close()


def test_raw_control_round_trip(backend: NexArmMujocoBackend) -> None:
    for name in JOINT_NAMES:
        joint_range = backend.model.jnt_range[backend._joint_ids[name]]
        low, high = reachable_raw_range(name, joint_range)
        for raw in (low, (low + high) / 2, high):
            actual = backend.control_to_raw(name, backend.raw_to_control(name, raw))
            assert actual == pytest.approx(raw)


def test_arm_joints_use_servo_constant_and_clamp_to_joint_range(backend: NexArmMujocoBackend) -> None:
    for name in JOINT_NAMES[:-1]:
        low, high = backend.model.jnt_range[backend._joint_ids[name]]
        assert backend.raw_to_control(name, 2600.0) == pytest.approx(raw_to_radians(2600.0))
        assert backend.raw_to_control(name, POSITION_MIN) == pytest.approx(
            max(low, raw_to_radians(POSITION_MIN))
        )
        assert backend.raw_to_control(name, POSITION_MAX) == pytest.approx(
            min(high, raw_to_radians(POSITION_MAX))
        )


def test_gripper_raw_closed_maps_to_closed_slide(backend: NexArmMujocoBackend) -> None:
    low, high = backend.model.jnt_range[backend._joint_ids["gripper"]]
    assert backend.raw_to_control("gripper", GRIPPER_CLOSED_POS) == pytest.approx(low)
    assert backend.raw_to_control("gripper", GRIPPER_OPEN_POS) == pytest.approx(high)


@pytest.mark.parametrize("fps", [30, 15, 7])
def test_physics_time_per_frame_matches_fps(fps: int) -> None:
    backend = NexArmMujocoBackend(
        model_path=MODEL_PATH, fps=fps, camera_width=64, camera_height=48, camera_names=()
    )
    try:
        backend.reset()
        for _ in range(fps):
            backend.step()
        assert backend.model.opt.timestep * backend.steps_per_action == pytest.approx(1.0 / fps, rel=1e-12)
        assert backend.data.time == pytest.approx(1.0, rel=1e-9)
    finally:
        backend.close()


def test_sim_robot_reports_follower_type_and_returns_commanded_action() -> None:
    robot = NexArmSim(
        NexArmSimConfig(
            id="test", model_path=MODEL_PATH, camera_names=(), settle_steps=0, action_delay_steps=2
        )
    )
    # lerobot-record and lerobot-rollout write robot.name into the dataset's robot_type.
    assert robot.name == robot.robot_type == "nexarm_follower"
    robot.connect()
    try:
        action = {f"{name}.pos": HOME_POSITIONS[name] + 100 for name in JOINT_NAMES}
        action["gripper.pos"] = 1000.0
        sent = robot.send_action(action)
        # The commanded (clamped) target is returned although the delay queue applies home this tick.
        assert sent["shoulder_pan.pos"] == action["shoulder_pan.pos"]
        assert sent["gripper.pos"] == GRIPPER_OPEN_POS
        backend = robot.backend
        pan_ctrl = backend.data.ctrl[backend._actuator_ids["shoulder_pan"]]
        assert pan_ctrl == pytest.approx(
            backend.raw_to_control("shoulder_pan", HOME_POSITIONS["shoulder_pan"])
        )
    finally:
        robot.disconnect()


def test_backend_steps_and_renders(backend: NexArmMujocoBackend) -> None:
    require_opengl()
    action = {f"{name}.pos": HOME_POSITIONS[name] for name in JOINT_NAMES}
    action["shoulder_pan.pos"] = 3072.0
    sent = backend.step(action)

    assert sent == action
    assert backend.data.time > 0
    for camera_name in ("front", "wrist"):
        image = backend.render(camera_name)
        assert image.shape == (120, 160, 3)
        assert image.dtype == np.uint8
        assert image.std() > 0


def test_camera_color_transform_applies_to_its_camera_only() -> None:
    require_opengl()
    color_path = MODEL_PATH.parents[2] / "calibration" / "camera_color.json"
    entry = json.loads(color_path.read_text(encoding="utf-8"))["cameras"]["top"]
    matrix, offset = np.asarray(entry["matrix"]), np.asarray(entry["offset"])
    frames = {}
    for label, path in (("raw", None), ("colored", color_path)):
        sim = NexArmMujocoBackend(
            model_path=MODEL_PATH,
            fps=20,
            camera_width=64,
            camera_height=48,
            camera_names=("front", "top"),
            camera_color_path=path,
        )
        try:
            sim.reset()
            frames[label] = {name: sim.render(name) for name in ("front", "top")}
        finally:
            sim.close()

    # GPU contexts may round a few pixels one level apart, more often while other tests render.
    np.testing.assert_allclose(
        frames["colored"]["front"].astype(int), frames["raw"]["front"].astype(int), atol=1
    )
    expected = np.clip(frames["raw"]["top"] / 255.0 @ matrix.T + offset, 0.0, 1.0) * 255.0
    assert frames["colored"]["top"].dtype == np.uint8
    np.testing.assert_allclose(frames["colored"]["top"], expected, atol=2.0)
    assert np.abs(frames["colored"]["top"].astype(float) - frames["raw"]["top"]).mean() > 5.0


def test_gripper_collision_geometry_contacts_cube(backend: NexArmMujocoBackend) -> None:
    model = backend.model
    data = backend.data
    _close_jaws_on_cube(backend)

    cube_contact_geoms: set[str] = set()
    for contact_index in range(data.ncon):
        contact = data.contact[contact_index]
        geom_names = {
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)),
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)),
        }
        if "cube_collision" in geom_names:
            cube_contact_geoms.update(geom_names)

    assert "link_6_left_jaw_collision_0" in cube_contact_geoms
    assert "link_6_right_jaw_collision_0" in cube_contact_geoms


def test_gripper_opening_increases_jaw_separation(backend: NexArmMujocoBackend) -> None:
    model = backend.model
    left_geom = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        "link_6_left_jaw_collision_0",
    )
    right_geom = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        "link_6_right_jaw_collision_0",
    )
    action = {f"{name}.pos": HOME_POSITIONS[name] for name in JOINT_NAMES}

    for _ in range(60):
        backend.step(action)
    closed_separation = abs(backend.data.geom_xpos[right_geom, 0] - backend.data.geom_xpos[left_geom, 0])

    action["gripper.pos"] = RAW_RANGES["gripper"][0]
    for _ in range(60):
        backend.step(action)
    open_separation = abs(backend.data.geom_xpos[right_geom, 0] - backend.data.geom_xpos[left_geom, 0])

    assert open_separation > closed_separation
    assert open_separation - closed_separation == pytest.approx(0.051, abs=0.002)


def test_gripper_base_collision_matches_visual_envelope(backend: NexArmMujocoBackend) -> None:
    """Keep the gripper base collider aligned with the STL's X/Y/Z envelope."""
    gripper_base = mujoco.mj_name2id(
        backend.model,
        mujoco.mjtObj.mjOBJ_GEOM,
        "link_6_gripper_base_collision_0",
    )

    assert backend.model.geom_size[gripper_base] == pytest.approx([0.052, 0.008, 0.021])


def test_robot_defaults_and_collision_masks_are_active(backend: NexArmMujocoBackend) -> None:
    model = backend.model
    arm_joint_names = (
        "joint_1_base_to_link_1",
        "joint_2_link_1_to_link_2",
        "joint_3_link_2_to_link_3",
        "joint_4_link_3_to_link_4",
        "joint_5_link_4_to_link_5",
    )
    arm_dofs = [
        model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
        for name in arm_joint_names
    ]
    assert np.all(model.dof_damping[arm_dofs] > 0)
    assert np.all(model.dof_frictionloss[arm_dofs] > 0)
    assert np.all(model.dof_armature[arm_dofs] > 0)

    left_jaw = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        "link_6_left_jaw_collision_0",
    )
    right_jaw = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        "link_6_right_jaw_collision_0",
    )
    cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cube_collision")

    def collide(a: int, b: int) -> bool:
        # MuJoCo pairs two geoms when either one's contype matches the other's conaffinity.
        return bool(
            model.geom_contype[a] & model.geom_conaffinity[b]
            or model.geom_contype[b] & model.geom_conaffinity[a]
        )

    assert collide(left_jaw, right_jaw)
    assert collide(left_jaw, cube)


def test_sim_robot_matches_physical_feature_contract() -> None:
    require_opengl()
    robot = NexArmSim(
        NexArmSimConfig(
            id="test",
            model_path=MODEL_PATH,
            camera_width=160,
            camera_height=120,
            settle_steps=0,
        )
    )
    assert robot.robot_type == "nexarm_follower"
    expected_joint_keys = {f"{name}.pos" for name in JOINT_NAMES}
    assert set(robot.action_features) == expected_joint_keys
    assert set(robot.observation_features) == expected_joint_keys | {"front", "wrist", "top"}

    robot.connect()
    try:
        observation = robot.get_observation()
        assert set(observation) == expected_joint_keys | {"front", "wrist", "top"}

        action = {f"{name}.pos": HOME_POSITIONS[name] for name in JOINT_NAMES}
        action["gripper.pos"] = 1000.0
        sent = robot.send_action(action)
        assert sent["gripper.pos"] == RAW_RANGES["gripper"][0]
    finally:
        robot.disconnect()

    assert not robot.is_connected


def _set_cube_position(backend: NexArmMujocoBackend, xyz: tuple[float, float, float]) -> None:
    cube_joint_id = mujoco.mj_name2id(backend.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")
    qpos_address = backend.model.jnt_qposadr[cube_joint_id]
    backend.data.qpos[qpos_address : qpos_address + 7] = [*xyz, 1, 0, 0, 0]
    dof_address = backend.model.jnt_dofadr[cube_joint_id]
    backend.data.qvel[dof_address : dof_address + 6] = 0
    mujoco.mj_forward(backend.model, backend.data)


def _jaw_center(backend: NexArmMujocoBackend) -> tuple[float, float, float]:
    positions = []
    for name in ("link_6_left_jaw_collision_0", "link_6_right_jaw_collision_0"):
        geom_id = mujoco.mj_name2id(backend.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        positions.append(backend.data.geom_xpos[geom_id])
    return tuple(np.mean(positions, axis=0))


def _close_jaws_on_cube(backend: NexArmMujocoBackend) -> None:
    """Open the gripper at home, float the cube between the jaws (no gravity), then close the jaws on it.

    The servo gripper needs about 0.5 s for a full stroke, and a cube teleported into closed stiff jaws is
    pushed out, so the jaws must close on it.
    """
    backend.model.opt.gravity[:] = 0.0
    action = {f"{name}.pos": HOME_POSITIONS[name] for name in JOINT_NAMES}
    action["gripper.pos"] = GRIPPER_OPEN_POS
    for _ in range(30):
        backend.step(action)
    _set_cube_position(backend, _jaw_center(backend))
    action["gripper.pos"] = GRIPPER_CLOSED_POS
    for _ in range(25):
        backend.step(action)


def test_pick_place_task_reset_is_seeded(backend: NexArmMujocoBackend) -> None:
    task = NexArmPickPlaceTask(backend)
    task.reset(seed=17)
    first_cube = task.cube_position
    first_target = task.target_position

    task.reset(seed=17)
    assert task.cube_position == pytest.approx(first_cube)
    assert task.target_position == pytest.approx(first_target)
    assert np.linalg.norm(first_cube[:2] - first_target[:2]) >= task.target_radius_m + 0.04


def test_pick_place_task_accepts_stable_released_placement(
    backend: NexArmMujocoBackend,
) -> None:
    task = NexArmPickPlaceTask(backend)
    task.reset(seed=2)
    target = task.target_position
    _set_cube_position(backend, (float(target[0]), float(target[1]), 0.01))
    action = {f"{name}.pos": HOME_POSITIONS[name] for name in JOINT_NAMES}
    action["gripper.pos"] = RAW_RANGES["gripper"][0]
    for _ in range(60):
        backend.step(action)

    status = task.observe()
    for _ in range(25):
        status = task.step()
        if status.success:
            break

    assert status.success
    assert status.reason == "success"
    assert status.is_inside_target
    assert status.is_released
    assert status.hold_time_s >= 0.5


def test_pick_place_task_rejects_outside_unreleased_drop_and_timeout(
    backend: NexArmMujocoBackend,
) -> None:
    task = NexArmPickPlaceTask(backend, timeout_s=1)

    task.reset(seed=3)
    target = task.target_position
    _set_cube_position(backend, (float(target[0] + 0.08), float(target[1]), 0.018))
    assert not task.observe().is_inside_target

    task.reset(seed=4)
    target = task.target_position
    _set_cube_position(backend, (float(target[0]), float(target[1]), 0.018))
    backend.data.time = 1
    status = task.observe()
    assert status.terminated
    assert status.reason == "unreleased_grasp"

    task.reset(seed=5)
    _set_cube_position(backend, (0.53, -0.17, -0.03))
    status = task.observe()
    assert status.terminated
    assert status.reason == "dropped_cube"

    task.reset(seed=6)
    backend.data.time = 1
    status = task.observe()
    assert status.terminated
    assert status.reason == "timeout"


def test_pick_place_task_reports_two_jaw_grasp(backend: NexArmMujocoBackend) -> None:
    task = NexArmPickPlaceTask(backend)
    task.reset(seed=7)
    _close_jaws_on_cube(backend)

    assert task.status().is_grasped


def test_action_delay_buffer() -> None:
    backend = NexArmMujocoBackend(
        model_path=MODEL_PATH,
        fps=30,
        camera_width=160,
        camera_height=120,
        camera_names=("front", "wrist"),
        action_delay_steps=2,
    )
    backend.reset()

    # Create distinct actions
    action_1 = {f"{name}.pos": HOME_POSITIONS[name] + 100 for name in JOINT_NAMES}
    action_2 = {f"{name}.pos": HOME_POSITIONS[name] + 200 for name in JOINT_NAMES}

    # Step 1: action_1 sent, but delayed queue pops home action
    sent_1 = backend.step(action_1)
    assert sent_1["shoulder_pan.pos"] == HOME_POSITIONS["shoulder_pan"]

    # Step 2: action_2 sent, queue pops home action
    sent_2 = backend.step(action_2)
    assert sent_2["shoulder_pan.pos"] == HOME_POSITIONS["shoulder_pan"]

    # Step 3: queue pops action_1
    sent_3 = backend.step(action_2)
    assert sent_3["shoulder_pan.pos"] == action_1["shoulder_pan.pos"]
    backend.close()


def test_domain_randomization_covers_every_task_object() -> None:
    backend = NexArmMujocoBackend(
        model_path=MODEL_PATH.with_name("bowl_stack_scene.xml"),
        fps=30,
        camera_width=64,
        camera_height=48,
        camera_names=(),
        enable_domain_randomization=True,
    )
    try:
        model = backend.model
        wall = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bowl_red_wall_0")
        rim = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bowl_red_rim_0")
        visual = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bowl_red_visual")
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bowl_red")
        nominal_friction = float(model.geom_friction[wall, 0])
        nominal_mass = float(model.body_mass[body])
        nominal_visual_rgba = model.geom_rgba[visual].copy()

        backend.reset(rng=np.random.default_rng(5))
        objects = backend.last_domain_params["objects"]
        assert set(objects) == {"bowl_red", "bowl_blue", "bowl_black"}
        # The jaws grip the rim shell; bowl-on-bowl surfaces stay below the wedge-lock friction.
        assert model.geom_friction[rim, 0] == pytest.approx(objects["bowl_red"]["friction"])
        assert model.geom_friction[wall, 0] == pytest.approx(objects["bowl_red"]["contact_friction"])
        assert objects["bowl_red"]["contact_friction"] < 0.43
        assert model.body_mass[body] == pytest.approx(nominal_mass * objects["bowl_red"]["mass_scale"])
        # Bowl colors name the task (material colors), so they are not jittered.
        np.testing.assert_array_equal(model.geom_rgba[visual], nominal_visual_rgba)
        # The table colour lands on a geom the cameras render (groups 0-2).
        tinted = [
            g
            for g in range(model.ngeom)
            if np.allclose(model.geom_rgba[g, :3], backend.last_domain_params["floor_rgb"])
        ]
        assert tinted and all(model.geom_group[g] < 3 for g in tinted)

        backend.reset_domain()
        assert model.geom_friction[wall, 0] == pytest.approx(nominal_friction)
        assert model.body_mass[body] == pytest.approx(nominal_mass)
    finally:
        backend.close()


def test_domain_randomized_masses_update_the_derived_constants() -> None:
    """Scaled masses reach the constants MuJoCo derives from them; the MJCF's view statistics stay."""
    backend = NexArmMujocoBackend(
        model_path=MODEL_PATH.with_name("bowl_stack_scene.xml"),
        fps=30,
        camera_width=64,
        camera_height=48,
        camera_names=(),
        enable_domain_randomization=True,
    )
    try:
        model = backend.model
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bowl_red")
        nominal_invweight = model.body_invweight0[body].copy()
        center, extent = model.stat.center.copy(), float(model.stat.extent)

        backend.reset(rng=np.random.default_rng(5))
        assert model.body_subtreemass[body] == pytest.approx(model.body_mass[body])
        assert model.body_subtreemass[0] == pytest.approx(model.body_mass.sum())
        assert not np.allclose(model.body_invweight0[body], nominal_invweight)
        np.testing.assert_array_equal(model.stat.center, center)
        assert model.stat.extent == extent

        backend.reset_domain()
        assert model.body_subtreemass[body] == pytest.approx(model.body_mass[body])
        np.testing.assert_allclose(model.body_invweight0[body], nominal_invweight)
    finally:
        backend.close()


def test_domain_randomization_randomizes_cube() -> None:
    backend = NexArmMujocoBackend(
        model_path=MODEL_PATH,
        fps=30,
        camera_width=64,
        camera_height=48,
        camera_names=(),
        enable_domain_randomization=True,
    )
    try:
        backend.reset(rng=np.random.default_rng(1))
        cube = backend.last_domain_params["objects"]["cube"]
        geom = mujoco.mj_name2id(backend.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_collision")
        assert backend.model.geom_friction[geom, 0] == pytest.approx(cube["friction"])
        assert cube["rgb_delta"] is not None
    finally:
        backend.close()


def test_domain_randomization() -> None:
    backend = NexArmMujocoBackend(
        model_path=MODEL_PATH,
        fps=30,
        camera_width=160,
        camera_height=120,
        camera_names=("front", "wrist"),
        enable_domain_randomization=True,
    )
    backend.reset(rng=np.random.default_rng(123))

    front_cam_id = backend._camera_ids["front"]
    nominal_cam_pos = backend._nominal_cam_pos["front"]
    # Camera position should be perturbed
    assert not np.allclose(backend.model.cam_pos[front_cam_id], nominal_cam_pos)

    # Restoring domain should bring it back
    backend.reset_domain()
    assert np.allclose(backend.model.cam_pos[front_cam_id], nominal_cam_pos)
    backend.close()


def test_sim_config_defaults_to_three_cameras() -> None:
    config = NexArmSimConfig(id="defaults")
    assert config.camera_names == ("front", "wrist", "top")
    assert config.action_delay_steps is None
