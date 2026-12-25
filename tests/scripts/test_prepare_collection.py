# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
"""Shared NexArm camera flags and collection defaults, without hardware."""

import argparse
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file

from examples.nexarm import rollout
from lerobot_robot_nexarm import camera_config
from tools.nexarm import prepare_collection


def parse(*argv):
    parser = argparse.ArgumentParser()
    camera_config.add_camera_args(parser)
    return parser.parse_args(argv)


def test_collection_defaults_follow_port_and_root_conventions():
    args = prepare_collection.parse_args([])
    assert (args.leader_port, args.follower_port) == ("/dev/ttyUSB0", "/dev/ttyUSB1")
    assert args.root_repo_id == "thanhkt/nexarm_stack_bowls_top_20fps"
    assert (args.top_cam, args.no_top_cam) == ("auto", False)
    assert args.fps == 20


def test_camera_sources_accept_index_or_device_path():
    args = parse("--front-cam", "2", "--wrist-cam", "/dev/v4l/by-id/wrist", "--wrist-fourcc", "yuyv")
    cameras = camera_config.build_camera_dicts(args, top_serial="123")
    # Cameras capture at 30 fps whatever the control rate: the D435i colour stream has no 20 fps mode.
    assert cameras["front"] == {"type": "opencv", "index_or_path": 2, "width": 640, "height": 480, "fps": 30}
    assert cameras["wrist"]["index_or_path"].replace("\\", "/").endswith("/dev/v4l/by-id/wrist")
    assert cameras["wrist"]["fourcc"] == "YUYV"
    assert cameras["top"] == {
        "type": "intelrealsense",
        "serial_number_or_name": "123",
        "width": 640,
        "height": 480,
        "fps": 30,
        "use_depth": False,
    }
    assert list(camera_config.build_camera_dicts(parse("--no-top-cam"))) == ["front", "wrist"]
    with pytest.raises(SystemExit):
        parse("--front-fourcc", "MJPEG")


def test_missing_realsense_driver_names_the_fix(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyrealsense2", None)
    with pytest.raises(camera_config.CameraSetupError, match="--no-top-cam") as error:
        camera_config.build_camera_dicts(parse())
    assert "intelrealsense" in str(error.value)


def fake_realsense(monkeypatch, serials):
    devices = [SimpleNamespace(get_info=lambda _, serial=serial: serial) for serial in serials]
    module = SimpleNamespace(
        camera_info=SimpleNamespace(serial_number="serial"),
        context=lambda: SimpleNamespace(query_devices=lambda: devices),
    )
    monkeypatch.setitem(sys.modules, "pyrealsense2", module)


def test_realsense_auto_detect_requires_exactly_one(monkeypatch):
    fake_realsense(monkeypatch, [])
    with pytest.raises(camera_config.CameraSetupError, match="--no-top-cam"):
        camera_config.find_realsense_serial()
    fake_realsense(monkeypatch, ["111", "222"])
    with pytest.raises(camera_config.CameraSetupError, match="--top-cam <serial>"):
        camera_config.find_realsense_serial()
    assert camera_config.find_realsense_serial("222") == "222"
    with pytest.raises(camera_config.CameraSetupError, match="not found"):
        camera_config.find_realsense_serial("333")
    fake_realsense(monkeypatch, ["111"])
    assert camera_config.find_realsense_serial() == "111"


def test_policy_camera_mismatch_names_the_flag():
    camera_config.check_policy_cameras(["front", "wrist", "top"], ["top", "front", "wrist"], "policy")
    with pytest.raises(SystemExit, match="add --no-top-cam"):
        camera_config.check_policy_cameras(["front", "wrist", "top"], ["front", "wrist"], "policy")
    with pytest.raises(SystemExit, match="remove --no-top-cam"):
        camera_config.check_policy_cameras(["front", "wrist"], ["front", "wrist", "top"], "policy")


@pytest.mark.parametrize("policy_type", ["act", "bspline"])
def test_rollout_reads_policy_image_inputs(monkeypatch, tmp_path, policy_type):
    import subprocess
    from pathlib import Path

    # Other test modules may set a headless MuJoCo backend that this host cannot load.
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act import ACTConfig

    config_class = ACTConfig
    if policy_type == "bspline":
        # A plugin type, registered only through register_third_party_plugins().
        config_class = pytest.importorskip(
            "lerobot_policy_bspline", reason="install the `bspline` extra"
        ).BsplineConfig
    config_class(
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
            "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
            "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
        device="cpu",
    ).save_pretrained(tmp_path)
    # A fresh interpreter, as when the script runs, so policy config types are not pre-registered.
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-c",
            "import sys, rollout; print(rollout.policy_camera_names(sys.argv[1]))",
            str(tmp_path),
        ],
        cwd=Path(rollout.__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip().splitlines()[-1] == "['front', 'top']"
    args = rollout.parse_args(["--policy-path", "owner/policy"])
    assert args.follower_port == "/dev/ttyUSB1"
    assert camera_config.camera_names(args) == ["front", "wrist", "top"]


@pytest.mark.parametrize("strategy", ["base", "dagger"])
def test_rollout_command_is_a_valid_lerobot_rollout_config(monkeypatch, tmp_path, strategy):
    from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401  # registers the "opencv" camera type
    from lerobot.configs import parser
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act import ACTConfig
    from lerobot.rollout.configs import RolloutConfig
    from lerobot.utils import register_third_party_plugins

    register_third_party_plugins()
    ACTConfig(
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
            "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
            "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
        device="cpu",
    ).save_pretrained(tmp_path)
    # The action unnormalizer's stats, as lerobot-train saves them next to the policy.
    stats_file = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    (tmp_path / "policy_postprocessor.json").write_text(
        json.dumps({"steps": [{"registry_name": "unnormalizer_processor", "state_file": stats_file}]})
    )
    save_file(
        {
            "action.min": np.array([1600, 30, 500, 2000, 1000, 1100], dtype=np.float32),
            "action.max": np.array([2500, 2100, 2600, 4080, 3000, 2900], dtype=np.float32),
        },
        str(tmp_path / stats_file),
    )
    dataset_args = ["--repo-id", "local/rollout_nexarm_dagger"] if strategy == "dagger" else []
    args = rollout.parse_args(
        ["--policy-path", str(tmp_path), "--no-top-cam", "--leader-port", "COM18", "--follower-port", "COM19"]
        + ["--strategy", strategy, "--task", "Pick up the cube", *dataset_args]
    )

    @parser.wrap()
    def load(cfg: RolloutConfig) -> RolloutConfig:
        return cfg

    # The command runs `python -m <module> <flags>`; LeRobot's parser reads the flags from sys.argv.
    monkeypatch.setattr(sys, "argv", ["lerobot-rollout", *rollout.rollout_command(args)[3:]])
    cfg = load()
    assert (cfg.robot.type, cfg.robot.port) == ("nexarm_follower", "COM19")
    assert cfg.fps == 20
    # The follower's rollout safety guards are on, with joint limits from the training actions plus a
    # 50-tick margin, kept inside 0..4095 and the gripper's open..closed travel.
    assert (cfg.robot.max_relative_target, cfg.robot.max_requested_jump, cfg.robot.max_tracking_error) == (
        100.0,
        300.0,
        200.0,
    )
    assert cfg.robot.joint_limits == {
        "shoulder_pan": (1550.0, 2550.0),
        "shoulder_lift": (0.0, 2150.0),
        "elbow_flex": (450.0, 2650.0),
        "wrist_flex": (1950.0, 4095.0),
        "wrist_roll": (950.0, 3050.0),
        "gripper": (1195.0, 2833.0),
    }
    assert {camera.fps for camera in cfg.robot.cameras.values()} == {30}
    if strategy == "dagger":
        # DAgger hands control to the leader arm for corrections; LeRobot refuses it without one.
        assert (cfg.teleop.type, cfg.teleop.port) == ("nexarm_leader", "COM18")
        assert cfg.dataset.single_task == "Pick up the cube"
        assert cfg.dataset.fps == cfg.fps  # LeRobot's dataset default is 30 whatever the loop rate
    else:
        assert cfg.teleop is None


def test_dem_inference_flags_reach_the_dem_config(monkeypatch, tmp_path):
    pytest.importorskip("lerobot_policy_dem", reason="install the `dem` extra")
    from lerobot_policy_dem import DEMConfig

    from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401  # registers the "opencv" camera type
    from lerobot.configs import parser
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.rollout.configs import RolloutConfig
    from lerobot.utils import register_third_party_plugins

    register_third_party_plugins()
    DEMConfig(
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
            "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
            "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
        device="cpu",
    ).save_pretrained(tmp_path)
    args = rollout.parse_args(
        ["--policy-path", str(tmp_path), "--no-top-cam", "--no-joint-limits", "--hide-cameras", "front"]
        + ["--inference-noise", "fixed", "--temporal-ensemble", "0.01", "--interpolation-multiplier", "3"]
    )

    @parser.wrap()
    def load(cfg: RolloutConfig) -> RolloutConfig:
        return cfg

    monkeypatch.setattr(sys, "argv", ["lerobot-rollout", *rollout.rollout_command(args)[3:]])
    cfg = load()
    assert cfg.policy.hidden_camera_keys == ["observation.images.front"]
    assert (cfg.policy.inference_noise, cfg.policy.temporal_ensemble_coeff) == ("fixed", 0.01)
    assert cfg.policy.n_action_steps == 1  # the ensemble needs a chunk every step
    assert cfg.interpolation_multiplier == 3


def test_move_to_start_steps_to_the_pose_and_keeps_torque_on(monkeypatch, tmp_path, caplog):
    pytest.importorskip("serial", reason="pyserial is required (install lerobot[hardware])")
    from unittest.mock import MagicMock, patch

    from lerobot.robots import robot as lerobot_robot
    from lerobot_robot_nexarm.nexarm_follower import nexarm_follower

    monkeypatch.setattr(lerobot_robot, "HF_LEROBOT_CALIBRATION", tmp_path)  # keep the test out of ~/.cache
    start = [2793, 1644, 1813, 2386, 1950, 2188]  # the half-open start of a failed real trial
    pose = [2890.0, 1601.0, 1677.0, 2216.0, 1812.0, 2833.0]
    servos = list(start)
    goals = []

    def write_positions(goal):
        goals.append(list(goal))
        servos[:] = goal
        servos[5] = min(servos[5], 2760)  # the gripper closes on a bowl, 73 ticks short of its target

    bus = MagicMock(name="NexArmMotorsBus", is_connected=False)
    bus.connect.side_effect = lambda: setattr(bus, "is_connected", True)
    bus.disconnect.side_effect = lambda: setattr(bus, "is_connected", False)
    bus.read_positions.side_effect = lambda: list(servos)
    bus.write_positions.side_effect = write_positions
    with (
        patch.object(nexarm_follower, "NexArmMotorsBus", return_value=bus),
        patch.object(nexarm_follower.time, "sleep"),
        patch.object(rollout.time, "sleep"),
    ):
        caplog.set_level("WARNING")
        rollout.move_to_start("/dev/null", pose, fps=20, max_step=15.0)

    # Arm joints move in capped steps; the gripper goes straight to its target, as in the rollout.
    previous = start
    for goal in goals:
        assert max(abs(g - p) for g, p in zip(goal[:5], previous[:5], strict=True)) <= 15
        assert goal[5] == 2833
        previous = goal
    assert "max_relative_target" not in caplog.text  # capping is the plan here, not a warning
    assert all(abs(s - p) <= rollout.START_TOLERANCE for s, p in zip(servos[:5], pose[:5], strict=True))
    assert len(goals) >= (2386 - 2216 - rollout.START_TOLERANCE) / 15  # wrist_flex is 170 ticks away
    # The rollout connects next; the arm must still hold the pose.
    assert ((False,), {}) not in bus.set_torque.call_args_list
