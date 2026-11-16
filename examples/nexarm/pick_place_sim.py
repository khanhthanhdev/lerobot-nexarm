#!/usr/bin/env python

"""Play the single-arm NexArm pick-and-place task with MuJoCo sliders.

Open the viewer's Control panel and drag the actuator sliders: each slider is the joint's position command.

uv run python examples/nexarm/pick_place_sim.py --seed 0
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer

from lerobot.utils.robot_utils import precise_sleep
from lerobot_robot_nexarm.motors.nexarm import DEFAULT_FPS
from lerobot_robot_nexarm.nexarm_sim import (
    NexArmPickPlaceStatus,
    NexArmPickPlaceTask,
    NexArmSim,
    NexArmSimConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use MuJoCo actuator sliders to place the red cube in the green zone."
    )
    parser.add_argument("--model", type=Path, default=Path("sim/description/mjcf/scene.xml"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--auto-reset", action="store_true")
    return parser.parse_args()


def step_with_sliders(task: NexArmPickPlaceTask) -> NexArmPickPlaceStatus:
    """Advance one control period with ``data.ctrl``, where the viewer's sliders write, as the command.

    ``task.step()`` would run the servo model, which overwrites ``data.ctrl`` with its own setpoint every
    physics step, so the sliders would do nothing.
    """
    backend = task.backend
    for _ in range(backend.steps_per_action):
        mujoco.mj_step(backend.model, backend.data)
    return task.observe()


def main() -> None:
    args = parse_args()
    robot = NexArmSim(
        NexArmSimConfig(
            id="pick_place",
            model_path=args.model,
            fps=args.fps,
            camera_names=(),
            settle_steps=0,
        )
    )
    robot.connect()
    task = NexArmPickPlaceTask(robot.backend, timeout_s=args.timeout)
    task.reset(seed=args.seed, settle_steps=25)
    print("Move the red cube into the green target, open the gripper, and hold it there for 0.5 s.")
    try:
        with mujoco.viewer.launch_passive(robot.backend.model, robot.backend.data) as viewer:
            seed = args.seed
            while viewer.is_running():
                started = time.perf_counter()
                viewer.sync()  # copies slider moves into data.ctrl
                status = step_with_sliders(task)
                if status.terminated:
                    print(f"episode ended: {status.reason}")
                    if not args.auto_reset:
                        break
                    seed += 1
                    task.reset(seed=seed, settle_steps=25)
                precise_sleep(max(0.0, 1 / args.fps - (time.perf_counter() - started)))
    except KeyboardInterrupt:
        pass
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
