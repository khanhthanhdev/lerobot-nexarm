"""NexArm adapter of the ChArUco calibration runner: wrist-camera kinematics and raw <-> joint conversion."""

import mujoco
import numpy as np
import pytest

try:
    from tools.nexarm import charuco_calibration as cc
except FileNotFoundError as error:  # the charuco-calibration skill is installed per machine, not in this repo
    pytest.skip(str(error), allow_module_level=True)


def test_wrist_camera_pose_matches_mujoco_and_ik_aims_it():
    kin = cc.NexArmKinematics()
    model = mujoco.MjModel.from_xml_path(kin.xml_path)
    data = mujoco.MjData(model)
    cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cc.WRIST_CAMERA)
    qadr = [
        model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, cc.MUJOCO_JOINTS[n])]
        for n in cc.ARM_JOINTS
    ]
    park = cc.NexArmArm("unused", cc.load_joint_mapping(cc.DEFAULT_JOINT_MAPPING_PATH), kin).park_pose()
    rng = np.random.default_rng(0)
    for _ in range(10):
        q = park + rng.uniform(-0.4, 0.4, 5)
        t_cam = kin.fk(q) @ kin.t_ee_cam_prior()
        data.qpos[:] = 0
        data.qpos[qadr] = q
        mujoco.mj_forward(model, data)
        # OpenCV camera: +z is the viewing direction, MuJoCo's camera looks along its -z.
        np.testing.assert_allclose(t_cam[:3, 3], data.cam_xpos[cam], atol=1e-9)
        np.testing.assert_allclose(t_cam[:3, 2], -data.cam_xmat[cam].reshape(3, 3)[:, 2], atol=1e-9)

        # Five joints: the IK must reach the camera position and viewing direction from the park pose.
        q_ik = kin.solve_ik(kin.fk(q), park)
        assert q_ik is not None
        t_ik = kin.fk(q_ik) @ kin.t_ee_cam_prior()
        assert np.linalg.norm(t_ik[:3, 3] - t_cam[:3, 3]) < 1e-3
        assert np.degrees(np.arccos(np.clip(t_ik[:3, 2] @ t_cam[:3, 2], -1, 1))) < 0.5


def test_arm_backend_converts_raw_ticks_through_the_joint_mapping():
    mapping = cc.load_joint_mapping(cc.DEFAULT_JOINT_MAPPING_PATH)
    arm = cc.NexArmArm("unused", mapping, cc.NexArmKinematics())
    raw = {
        "shoulder_pan.pos": 1900.0,
        "shoulder_lift.pos": 2400.0,
        "elbow_flex.pos": 1700.0,
        "wrist_flex.pos": 2300.0,
        "wrist_roll.pos": 2100.0,
        "gripper.pos": 2000.0,
    }
    q = arm.to_q(raw)
    # elbow_flex turns opposite to the CAD axis on the standard mapping: more ticks, smaller angle.
    assert mapping.sign("elbow_flex") == -1
    assert arm.to_q({**raw, "elbow_flex.pos": 1800.0})[2] < q[2]
    back = arm.to_raw(q)
    for key, value in raw.items():
        assert abs(back[key] - value) < 1e-6
    np.testing.assert_allclose(
        arm.to_raw(np.r_[arm.park_pose(), 0.0])["shoulder_lift.pos"], cc.DEFAULT_PARK_RAW[1]
    )
