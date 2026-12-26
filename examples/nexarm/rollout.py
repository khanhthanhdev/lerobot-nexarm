#!/usr/bin/env python

# Run inference with a trained policy on NexArm (no leader arm needed).
#
# Replace YOUR_HF_USERNAME with your actual Hugging Face username.
# The opened cameras must match the policy's image inputs: front, wrist and the RealSense top
# camera by default; pass --no-top-cam for a policy trained on front/wrist only.
#
# Usage — local checkpoint (follower /dev/ttyUSB1 is the default):
#   python examples/nexarm/rollout.py \
#       --policy-path outputs/train/nexarm_act/checkpoints/last/pretrained_model \
#       --rerun-save-path outputs/rerun/nexarm_rollout.rrd
#
# Usage — policy from Hugging Face Hub, front/wrist cameras only:
#   python examples/nexarm/rollout.py \
#       --follower-port COM19 --no-top-cam \
#       --policy-path YOUR_HF_USERNAME/nexarm_act
#
# Usage — DAgger: the policy drives the follower, you correct it with the leader arm
# (space pauses/resumes, tab starts/ends a correction, enter uploads):
#   python examples/nexarm/rollout.py \
#       --leader-port /dev/ttyUSB0 --follower-port /dev/ttyUSB1 \
#       --policy-path outputs/train/nexarm_act/checkpoints/last/pretrained_model \
#       --strategy dagger --repo-id YOUR_HF_USERNAME/rollout_nexarm_dagger --task "Pick up the cube"
#
# Alternatively, use the CLI directly:
#   lerobot-rollout \
#       --strategy.type=base \
#       --policy.path=outputs/train/nexarm_act/checkpoints/last/pretrained_model \
#       --robot.type=nexarm_follower \
#       --robot.port=/dev/ttyUSB1 \
#       --robot.cameras='{"front":{"type":"opencv","index_or_path":0,"width":640,"height":480,"fps":30},"wrist":{"type":"opencv","index_or_path":1,"width":640,"height":480,"fps":30},"top":{"type":"intelrealsense","serial_number_or_name":"YOUR_SERIAL","width":640,"height":480,"fps":30}}' \
#       --fps=20 \
#       --display_data=true

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

from lerobot_robot_nexarm.camera_config import (
    CameraSetupError,
    add_camera_args,
    build_camera_dicts,
    camera_names,
    check_policy_cameras,
)
from lerobot_robot_nexarm.motors.nexarm import (
    DEFAULT_FPS,
    GRIPPER_CLOSED_POS,
    GRIPPER_OPEN_POS,
    JOINT_NAMES,
    POSITION_MAX,
    POSITION_MIN,
)
from lerobot_robot_nexarm.policy_checkpoint import backbone_download_is_redundant

IMAGE_PREFIX = "observation.images."
# --start-pose is reached when every arm joint is this close to it (raw ticks). The gripper may stop short,
# for example closed on nothing (2786 for a 2779 target), so it only has to come within START_GRIPPER_TOLERANCE.
START_TOLERANCE = 30.0
START_GRIPPER_TOLERANCE = 100.0
START_TIMEOUT_S = 20.0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run NexArm inference")
    parser.add_argument("--follower-port", default="/dev/ttyUSB1")
    parser.add_argument(
        "--leader-port",
        default="/dev/ttyUSB0",
        help="Leader arm serial port, used by --strategy dagger for human corrections",
    )
    parser.add_argument("--policy-path", required=True, help="Local checkpoint dir or HF Hub repo id")
    parser.add_argument(
        "--fps",
        type=int,
        default=DEFAULT_FPS,
        help="Control loop rate; use the fps of the policy's training dataset (default: %(default)s)",
    )
    parser.add_argument(
        "--interpolation-multiplier",
        type=int,
        default=1,
        help="Servo commands per policy action: values above 1 send linearly interpolated targets at "
        "fps x N Hz while the policy still runs at --fps, so the servos do not jump to each 20 Hz target "
        "at full speed (default: %(default)s)",
    )
    add_camera_args(parser)
    parser.add_argument(
        "--strategy",
        default="base",
        choices=["base", "sentry", "highlight", "dagger"],
        help="Rollout strategy (default: base)",
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help="Dataset to record into, named <user>/rollout_<name> (required for sentry/highlight/dagger)",
    )
    parser.add_argument(
        "--task",
        default="",
        help="Optional language task instruction for language-conditioned policies (e.g. SmolVLA)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Rollout duration in seconds (0 = run indefinitely until stopped)",
    )
    parser.add_argument(
        "--inference-type",
        default="sync",
        choices=["sync", "rtc"],
        help="Inference backend (default: sync)",
    )
    parser.add_argument(
        "--rerun-save-path",
        help="Optional .rrd path to save camera frames, observations, and policy actions",
    )
    parser.add_argument(
        "--hide-cameras",
        nargs="+",
        default=[],
        choices=["front", "wrist", "top"],
        metavar="CAMERA",
        help="Hide these views from the policy (DEM only), e.g. a camera that moved since recording. The camera "
        "stays connected. Pick views the policy was trained to lose (its camera_dropout_keys)",
    )
    parser.add_argument(
        "--inference-noise",
        choices=["random", "fixed", "zero"],
        help="DEM only: start noise of each chunk. random (the checkpoint's default) draws fresh noise per chunk; "
        "fixed reuses one draw per episode and zero starts from the mean, so consecutive chunks agree",
    )
    parser.add_argument(
        "--temporal-ensemble",
        type=float,
        metavar="COEFF",
        help="DEM only: predict a chunk every step and execute the weighted mean of the overlapping chunks, "
        "weights exp(-COEFF * i) with i = 0 the oldest (ACT uses 0.01). Sets n_action_steps to 1",
    )
    parser.add_argument(
        "--start-pose",
        nargs=6,
        type=float,
        metavar=tuple(name.upper() for name in JOINT_NAMES),
        help="Before the rollout, drive the follower to this raw pose: the start pose of the training "
        "demonstrations, gripper included",
    )
    parser.add_argument(
        "--start-step",
        type=float,
        default=15.0,
        help="Largest move per command, at --fps, while driving to --start-pose (default: %(default)s ticks)",
    )
    safety = parser.add_argument_group("safety guards (raw servo ticks, 4096 per turn; 0 disables one)")
    safety.add_argument(
        "--max-step",
        type=float,
        default=100.0,
        help="Largest move per command; farther targets are reached in capped steps (default: %(default)s)",
    )
    safety.add_argument(
        "--max-jump",
        type=float,
        default=300.0,
        help="Stop the arm after 3 commands in a row whose arm targets change by more than this (default: %(default)s)",
    )
    safety.add_argument(
        "--max-tracking-error",
        type=float,
        default=200.0,
        help="Stop the arm when an arm joint stays this far from its target for 20 observations, "
        "as when it hits something (default: %(default)s)",
    )
    safety.add_argument(
        "--joint-limit-margin",
        type=float,
        default=50.0,
        help="Clamp targets to the training actions' per-joint range widened by this (default: %(default)s)",
    )
    safety.add_argument(
        "--no-joint-limits", action="store_true", help="Do not clamp targets to the training actions' range"
    )
    args = parser.parse_args(argv)
    if args.interpolation_multiplier < 1:
        parser.error("--interpolation-multiplier must be at least 1")
    if args.strategy in ("sentry", "highlight", "dagger") and not args.repo_id:
        parser.error(f"--strategy {args.strategy} requires --repo-id to specify the dataset destination")
    if args.repo_id and not args.repo_id.split("/", 1)[-1].startswith("rollout_"):
        # lerobot-rollout refuses other names, but only after it has connected the arm.
        parser.error("--repo-id must be named <user>/rollout_<name>")
    return args


def policy_config(policy_path: str):
    """The policy's ``PreTrainedConfig``."""
    import lerobot.policies  # noqa: F401  # registers the policy config types (act, smolvla, ...)
    from lerobot.configs import PreTrainedConfig
    from lerobot.utils import register_third_party_plugins

    register_third_party_plugins()  # plugin policy types (bspline, dem)
    return PreTrainedConfig.from_pretrained(policy_path)


def policy_camera_names(policy_path: str) -> list[str]:
    """Camera names (``front``, ``wrist``, ``top``) the policy expects as image inputs."""
    return [key.removeprefix(IMAGE_PREFIX) for key in policy_config(policy_path).image_features]


def move_to_start(
    port: str, pose: list[float], fps: int, max_step: float, timeout_s: float = START_TIMEOUT_S
) -> None:
    """Drive the arm joints to ``pose`` in steps of at most ``max_step`` ticks, then leave the torque on.

    The gripper goes straight to its target, as in the rollout. The rollout connects to the follower again
    right after, so the arm holds the pose meanwhile.
    """
    from lerobot_robot_nexarm.nexarm_follower import NexArmFollower, NexArmFollowerConfig, nexarm_follower

    caps = dict.fromkeys(JOINT_NAMES[:-1], max_step)
    robot = NexArmFollower(
        NexArmFollowerConfig(port=port, max_relative_target=caps, disable_torque_on_disconnect=False)
    )
    # Capped steps are how this moves, so the follower's "Targets exceed max_relative_target" warning is noise.
    follower_log = logging.getLogger(nexarm_follower.__name__)
    level = follower_log.level
    follower_log.setLevel(logging.ERROR)
    target = {f"{name}.pos": value for name, value in zip(JOINT_NAMES, pose, strict=True)}
    tolerances = [START_TOLERANCE] * (len(JOINT_NAMES) - 1) + [START_GRIPPER_TOLERANCE]
    robot.connect()
    try:
        deadline = time.monotonic() + timeout_s
        while True:
            observation = robot.get_observation()
            errors = [abs(observation[key] - target[key]) for key in target]
            if all(error <= tolerance for error, tolerance in zip(errors, tolerances, strict=True)):
                print(f"Follower at the start pose (largest error {max(errors):.0f} ticks).")
                return
            if time.monotonic() > deadline:
                far = {
                    name: round(e) for name, e in zip(JOINT_NAMES, errors, strict=True) if e > START_TOLERANCE
                }
                raise SystemExit(
                    f"The follower did not reach --start-pose in {timeout_s:.0f} s; ticks off: {far}"
                )
            robot.send_action(target)
            time.sleep(1 / fps)
    finally:
        robot.disconnect()
        follower_log.setLevel(level)


def policy_joint_limits(policy_path: str, margin: float) -> dict[str, tuple[float, float]] | None:
    """Per-joint raw range of the actions the policy was trained on, widened by ``margin``.

    Read from the min/max stats in the checkpoint's action unnormalizer; ``None`` when it has none.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    from safetensors.numpy import load_file

    def fetch(filename: str) -> Path | None:
        if Path(policy_path).is_dir():
            path = Path(policy_path) / filename
            return path if path.is_file() else None
        try:
            return Path(hf_hub_download(policy_path, filename))
        except EntryNotFoundError:
            return None

    pipeline = fetch("policy_postprocessor.json")
    steps = json.loads(pipeline.read_text(encoding="utf-8"))["steps"] if pipeline else []
    state_files = [
        s["state_file"] for s in steps if s["registry_name"] == "unnormalizer_processor" and "state_file" in s
    ]
    stats_file = fetch(state_files[0]) if state_files else None
    stats = load_file(str(stats_file)) if stats_file else {}
    low, high = stats.get("action.min"), stats.get("action.max")
    if low is None or high is None or len(low) != len(JOINT_NAMES):
        return None
    limits = {
        name: (max(POSITION_MIN, float(lo) - margin), min(POSITION_MAX, float(hi) + margin))
        for name, lo, hi in zip(JOINT_NAMES, low, high, strict=True)
    }
    # The follower's gripper only travels from open to closed; commanding past closed just squeezes harder.
    limits["gripper"] = (
        max(limits["gripper"][0], GRIPPER_OPEN_POS),
        min(limits["gripper"][1], GRIPPER_CLOSED_POS),
    )
    return {name: (round(lo, 1), round(hi, 1)) for name, (lo, hi) in limits.items()}


def safety_flags(args: argparse.Namespace) -> list[str]:
    """``--robot.*`` flags that turn on the follower's safety guards."""
    flags = []
    if args.max_step > 0:
        flags.append(f"--robot.max_relative_target={args.max_step}")
    if args.max_jump > 0:
        flags.append(f"--robot.max_requested_jump={args.max_jump}")
    if args.max_tracking_error > 0:
        flags.append(f"--robot.max_tracking_error={args.max_tracking_error}")
    limits = None if args.no_joint_limits else policy_joint_limits(args.policy_path, args.joint_limit_margin)
    if limits:
        print(f"Joint limits from the policy's training actions (raw): {limits}")
        flags.append(f"--robot.joint_limits={json.dumps(limits)}")
    elif not args.no_joint_limits:
        print("The checkpoint has no action min/max stats; targets keep the full 0..4095 range.")
    return flags


def rollout_command(args: argparse.Namespace) -> list[str]:
    """The ``lerobot-nexarm-rollout`` command for the parsed arguments."""
    cameras_json = json.dumps(build_camera_dicts(args))
    cmd = [
        sys.executable,
        "-m",
        "lerobot_robot_nexarm.rerun_recording",  # lerobot-rollout plus --rerun_save_path
        f"--strategy.type={args.strategy}",
        f"--policy.path={args.policy_path}",
        "--robot.type=nexarm_follower",
        f"--robot.port={args.follower_port}",
        f"--robot.cameras={cameras_json}",
        f"--fps={args.fps}",
        f"--interpolation_multiplier={args.interpolation_multiplier}",
        f"--inference.type={args.inference_type}",
        "--display_data=true",
        *safety_flags(args),
    ]

    # The is_dir() check keeps a Hub id from being looked up again just for this.
    if Path(args.policy_path).is_dir() and backbone_download_is_redundant(
        policy_config(args.policy_path), args.policy_path
    ):
        cmd.append("--policy.pretrained_backbone_weights=null")  # start without internet
    if args.strategy == "dagger":
        # DAgger hands control to the leader for corrections, so LeRobot needs the teleoperator.
        cmd += ["--teleop.type=nexarm_leader", f"--teleop.port={args.leader_port}"]
    if args.task:
        cmd.append(f"--task={args.task}")
    if args.duration > 0:
        cmd.append(f"--duration={args.duration}")
    if args.repo_id:
        # Without it LeRobot stamps the dataset 30 fps whatever rate the loop runs at.
        cmd += [f"--dataset.repo_id={args.repo_id}", f"--dataset.fps={args.fps}"]
    if args.rerun_save_path:
        cmd.append(f"--rerun_save_path={args.rerun_save_path}")
    if args.hide_cameras:
        hidden = [IMAGE_PREFIX + name for name in args.hide_cameras]
        cmd.append(f"--policy.hidden_camera_keys={json.dumps(hidden)}")
    if args.inference_noise:
        cmd.append(f"--policy.inference_noise={args.inference_noise}")
    if args.temporal_ensemble is not None:
        cmd += [f"--policy.temporal_ensemble_coeff={args.temporal_ensemble}", "--policy.n_action_steps=1"]
    return cmd


def main():
    args = parse_args()
    config = policy_config(args.policy_path)
    expected = [key.removeprefix(IMAGE_PREFIX) for key in config.image_features]
    check_policy_cameras(camera_names(args), expected, args.policy_path)
    dem_flags = {
        "--hide-cameras": args.hide_cameras,
        "--inference-noise": args.inference_noise,
        "--temporal-ensemble": args.temporal_ensemble is not None,
    }
    used = [flag for flag, value in dem_flags.items() if value]
    if used and config.type != "dem":
        raise SystemExit(f"{', '.join(used)} need a DEM policy; {args.policy_path} is {config.type!r}.")
    if args.start_pose:
        move_to_start(args.follower_port, args.start_pose, args.fps, args.start_step)
    subprocess.run(rollout_command(args), check=True)


if __name__ == "__main__":
    try:
        main()
    except CameraSetupError as error:
        raise SystemExit(f"Rollout setup failed: {error}") from error
