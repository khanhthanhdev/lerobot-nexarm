"""NexArm adapter of the ChArUco calibration runner: wrist-camera kinematics and raw <-> joint conversion."""

from types import SimpleNamespace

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


def test_sweep_planning_refuses_an_arm_away_from_park(monkeypatch):
    arm = cc.NexArmArm("unused", cc.load_joint_mapping(cc.DEFAULT_JOINT_MAPPING_PATH), cc.NexArmKinematics())
    sagging = arm.park_pose() + np.radians([0, 2, 0, 0, 0])
    monkeypatch.setattr(arm, "read_still", lambda: sagging)
    np.testing.assert_array_equal(cc.require_park(arm), sagging)
    monkeypatch.setattr(arm, "read_still", lambda: arm.park_pose() - np.radians([0, 0, 8, 0, 0]))
    with pytest.raises(SystemExit, match="elbow_flex -8.0"):
        cc.require_park(arm)


def test_park_path_may_rise_from_the_table_but_not_dip_toward_it():
    kin = cc.NexArmKinematics()
    high = np.zeros(5)
    low = np.array([0.0, -0.6, 0.8, 0.0, 0.0])  # reaching forward and down over the table
    assert kin.lowest_point(low) < cc.PARK_CLEARANCE_M < kin.lowest_point(high)
    cc.check_park_path(kin, low, high)
    with pytest.raises(SystemExit, match="above the table"):
        cc.check_park_path(kin, high, low)


def test_one_view_finds_a_wrist_camera_tilted_away_from_the_model():
    kin = cc.NexArmKinematics()
    spec = cc.clib.board_spec_from_args(cc.parse_args(["generate-board"]))
    points = spec.corner_obj_points()
    q = np.radians([-14, 15, 5, 92, 6])
    mount = kin.t_ee_cam_prior()
    mount[:3, :3] = mount[:3, :3] @ cc.cv2.Rodrigues(np.radians([25.0, 3.0, -2.0]))[0]
    x, y, yaw = 0.0, -0.21, np.pi
    board = cc.clib.make_se3(cc.cv2.Rodrigues(np.array([0, 0, yaw]))[0] @ cc.GL_TO_CV, np.zeros(3))
    board[:3, 3] = np.array([x, y, 0.002]) - board[:3, :3] @ points.mean(axis=0)
    pixels = cc._project(points, np.linalg.inv(kin.fk(q) @ mount) @ board, (430, 320, 240, -0.35, 0.0))
    seen = SimpleNamespace(n_corners=len(points), corner_ids=np.arange(len(points)), corners_px=pixels)

    # The top camera places the board to about a centimetre.
    start = cc.estimate_wrist_start(kin, q, seen, spec, np.array([x + 0.01, y - 0.01, yaw + 0.02]))
    assert start["lens"][0] == pytest.approx(430, rel=0.1)
    off = np.linalg.inv(mount) @ np.array(start["T_ee_cam"])
    assert np.degrees(cc.clib.rot_angle_rad(off[:3, :3])) < 6

    flipped = SimpleNamespace(**{**vars(seen), "corners_px": pixels[::-1]})
    with pytest.raises(SystemExit, match="does not fit"):
        cc.estimate_wrist_start(kin, q, flipped, spec, np.array([x, y, yaw]))


@pytest.mark.parametrize(
    ("degrees", "is_clear"),
    [
        ((-14, 15, 5, 92, 6), True),  # raised over the board
        (
            (-38.1, 64.4, 56.8, 53.3, 63),
            False,
        ),  # elbow 3 cm from the panel behind the arm, without touching it
        ((-67.7, -22, 55.1, 70.4, 33.8), False),  # jaws against the arm's own turret
    ],
)
def test_sweep_poses_keep_their_distance_from_the_workcell(degrees, is_clear):
    assert cc.workcell_clearance()(np.radians(degrees)) == is_clear


def test_a_solution_that_misses_the_pictures_cannot_reach_the_sim(tmp_path):
    result = tmp_path / "calibration_result.json"
    result.write_text('{"eye_in_hand": {"reproj_rmse_px": 1.2}}')
    cc.reject_bad_result(tmp_path)
    assert result.is_file()
    result.write_text('{"eye_in_hand": {"reproj_rmse_px": 54.2}}')
    with pytest.raises(SystemExit, match="REJECTED"):
        cc.reject_bad_result(tmp_path)
    assert not result.exists()
