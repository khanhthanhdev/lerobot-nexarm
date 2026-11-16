#!/usr/bin/env python

"""Scripted pick-and-place for NexArm with a red-object detector on the front camera.

Detects the red object's pixel centroid in the front camera image (HSV colour segmentation) and prints it,
then runs a Cartesian pick-and-place trajectory through inverse kinematics. There is no 2D-to-3D projection:
the grasp and place points come from the simulated task's known cube and target positions, not from the
detection. On the real arm that would mean a fixed, hard-coded point, so ``--robot real`` only checks the
camera and the detector and plans the trajectory (``--dry-run``); it never moves the arm.

Usage:
    # 1. Run the pick-and-place in simulation
    uv run python examples/nexarm/vision_grasp.py --robot sim

    # 2. Check the real front camera and the detector; the arm does not move
    uv run python examples/nexarm/vision_grasp.py --robot real --dry-run --front-cam /dev/video0

Only --front-cam and --front-fourcc of the shared camera flags are used.
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2
import numpy as np

from lerobot_robot_nexarm.camera_config import (
    CAMERA_FPS,
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    add_camera_args,
    opencv_camera_dict,
)
from lerobot_robot_nexarm.motors import NexArmKinematicsDynamics
from lerobot_robot_nexarm.motors.kinematics_dynamics import HOME_POSITIONS, JOINT_NAMES
from lerobot_robot_nexarm.motors.mujoco_mapping import DEFAULT_JOINT_MAPPING_PATH, load_joint_mapping
from lerobot_robot_nexarm.motors.nexarm import DEFAULT_FPS, GRIPPER_CLOSED_POS, GRIPPER_OPEN_POS
from lerobot_robot_nexarm.nexarm_sim import NexArmPickPlaceTask, NexArmSim, NexArmSimConfig

OPEN_GRIPPER = float(GRIPPER_OPEN_POS)
CLOSED_GRIPPER = float(GRIPPER_CLOSED_POS)


REAL_NEEDS_DRY_RUN = (
    "--robot real needs --dry-run: nothing turns the detected pixel into a 3D grasp point yet, so the real "
    "arm would go to a fixed, hard-coded point instead of the object. --dry-run checks the front camera and "
    "the detector and plans the trajectory without moving the arm."
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NexArm scripted pick-and-place with red-object detection")
    parser.add_argument("--robot", choices=["sim", "real"], default="sim", help="Target robot")
    parser.add_argument(
        "--follower-port",
        "--port",
        dest="follower_port",
        default="/dev/ttyUSB1",
        help="Real follower serial port (unused for now: --robot real never connects the arm)",
    )
    add_camera_args(parser)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="Control rate (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=42, help="Scene seed")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="With --robot real: check the camera and plan, never move the arm (required). In sim the trial runs.",
    )
    args = parser.parse_args(argv)
    if args.robot == "real" and not args.dry_run:
        parser.error(REAL_NEEDS_DRY_RUN)
    return args


def capture_front_bgr(args: argparse.Namespace):
    """One BGR frame from the real front camera, opened as the recording scripts open it."""
    from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

    config = opencv_camera_dict(args.front_cam, CAMERA_FPS, DEFAULT_WIDTH, DEFAULT_HEIGHT, args.front_fourcc)
    camera = OpenCVCamera(OpenCVCameraConfig(**{k: v for k, v in config.items() if k != "type"}))
    camera.connect()
    try:
        return cv2.cvtColor(camera.read(), cv2.COLOR_RGB2BGR)
    finally:
        camera.disconnect()


def detect_red_object_centroid(bgr_image: np.ndarray) -> tuple[int, int] | None:
    """Detect 2D pixel centroid of red object in camera frame."""
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    # Red wraps around 0/180 in HSV
    lower_red1 = np.array([0, 100, 80])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 100, 80])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = mask1 | mask2

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 50:
        return None

    moments = cv2.moments(largest)
    if moments["m00"] == 0:
        return None

    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])
    return cx, cy


def interpolate_cartesian_trajectory(
    start_pos: np.ndarray,
    end_pos: np.ndarray,
    steps: int,
) -> list[np.ndarray]:
    """Generate linear Cartesian waypoints from start to end."""
    alphas = np.linspace(0.0, 1.0, steps, endpoint=True)
    return [(1.0 - a) * start_pos + a * end_pos for a in alphas]


def main() -> int:
    args = parse_args()

    print("\n" + "=" * 65)
    print("      NEXARM SCRIPTED PICK-AND-PLACE WITH RED-OBJECT DETECTION      ")
    print("=" * 65)

    # 1. Initialize Kinematics & Dynamics
    # The standard mapping the sim uses, so raw targets reach the same pose on the sim and the real arm.
    kd = NexArmKinematicsDynamics(joint_mapping=load_joint_mapping(DEFAULT_JOINT_MAPPING_PATH))

    # 2. Connect the simulated robot; on the real arm this is a dry run that never connects it
    robot = None
    task = None
    if args.robot == "sim":
        config = NexArmSimConfig(id="vision_grasp_demo", fps=args.fps)
        robot = NexArmSim(config)
        robot.connect()
        task = NexArmPickPlaceTask(robot.backend)
        task.reset(seed=args.seed, settle_steps=20)

    try:
        # 3. Detect the red object in the front camera image
        print("[1/5] Capturing the front camera image...")
        front_bgr = (
            cv2.cvtColor(robot.backend.render("front"), cv2.COLOR_RGB2BGR)
            if robot is not None
            else capture_front_bgr(args)
        )

        centroid = detect_red_object_centroid(front_bgr)
        if centroid is not None:
            print(f"      Red object detected at pixel u={centroid[0]}, v={centroid[1]}")
        else:
            print("      No red object detected.")
        # The pixel is not projected to 3D: the grasp uses the scene's known positions.
        if task is not None:
            cube_3d = task.cube_position
            target_zone_3d = task.target_position
            source = "simulated task state"
        else:
            cube_3d = np.array([0.0, -0.24, 0.01])
            target_zone_3d = np.array([-0.09, -0.24, 0.002])
            source = "fixed nominal scene, not the detection"

        print(
            f"      Grasp target ({source}): X={cube_3d[0]:.3f} m, Y={cube_3d[1]:.3f} m, Z={cube_3d[2]:.3f} m"
        )

        # 4. Synthesize Cartesian Pick-and-Place Stages
        print("[2/5] Synthesizing multi-stage Cartesian trajectory...")
        grasp_pos = cube_3d + np.array([0.0, 0.0, 0.018])
        pre_grasp_pos = grasp_pos + np.array([0.0, 0.0, 0.12])
        lift_pos = grasp_pos + np.array([0.0, 0.0, 0.12])
        place_pos = target_zone_3d + np.array([0.0, 0.0, 0.015])
        pre_place_pos = place_pos + np.array([0.0, 0.0, 0.12])

        stages = [
            ("Approach Waypoint", pre_grasp_pos, OPEN_GRIPPER, 25),
            ("Descend to Object", grasp_pos, OPEN_GRIPPER, 20),
            ("Close Gripper", grasp_pos, CLOSED_GRIPPER, 30),
            ("Lift Object", lift_pos, CLOSED_GRIPPER, 25),
            ("Transit to Placement", pre_place_pos, CLOSED_GRIPPER, 35),
            ("Descend to Target", place_pos, CLOSED_GRIPPER, 20),
            ("Release Object", place_pos, OPEN_GRIPPER, 25),
            ("Retract to Transit", pre_place_pos, OPEN_GRIPPER, 25),
        ]

        # 5. Trajectory Execution (planning only on the real arm)
        print(
            "[3/5] Executing planned trajectory via inverse kinematics..."
            if robot is not None
            else "[3/5] Planning the trajectory via inverse kinematics (dry run: nothing is sent to the arm)..."
        )
        current_q = {f"{name}.pos": HOME_POSITIONS[name] for name in JOINT_NAMES}
        current_q["gripper.pos"] = OPEN_GRIPPER

        fk_init = kd.forward_kinematics(current_q)
        cur_cart_pos = fk_init["position"]
        unsolved = 0

        for stage_name, target_stage_pos, gripper_cmd, step_count in stages:
            print(f"      -> Stage: {stage_name} ({step_count} steps)")
            waypoints = interpolate_cartesian_trajectory(cur_cart_pos, target_stage_pos, step_count)

            for wp in waypoints:
                ik_sol = kd.inverse_kinematics(wp, current_joint_positions=current_q, tolerance_m=0.003)
                if ik_sol is not None:
                    for name in JOINT_NAMES[:-1]:
                        current_q[f"{name}.pos"] = ik_sol[name]
                else:
                    unsolved += 1
                current_q["gripper.pos"] = gripper_cmd

                if robot is not None:
                    robot.send_action(current_q)
                    time.sleep(1.0 / (args.fps * 2))  # Speed up simulation step

            cur_cart_pos = target_stage_pos

        # 6. Evaluation & Status Reporting
        print("[4/5] Verification and evaluation...")
        if task is not None:
            status = task.status()
            print(f"      Task Completion Status: Success={status.success}, Reason={status.reason}")
            print(f"      Placed inside target:   {status.is_inside_target}")
        else:
            total = sum(stage[3] for stage in stages)
            print(f"      Dry run: {total - unsolved}/{total} waypoints solved; the arm was not moved.")

        print("[5/5] Done.\n")

    finally:
        if robot is not None and robot.is_connected:
            robot.disconnect()

    return 0


if __name__ == "__main__":
    sys.exit(main())
