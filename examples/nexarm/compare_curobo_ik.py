#!/usr/bin/env python3

"""Compare cuRobo IK (sim/curobo/nexarm.yml) with ``solve_ik_jaw`` on the 3-bowl stacking grasp targets.

Both solvers get the same problem the bowl generator solves: put the jaw pad center on a bowl rim point (and on
a hover point above it) with the jaws pitched down along the radial direction, the wrist roll held at the
generator's 80 degrees, trying pitches from 80 down to 60 degrees and keeping the steepest that solves. Every
solution, from either solver, is then scored with the MuJoCo model the sim uses, so a frame or mapping mistake
in the cuRobo config shows up as error rather than hiding behind cuRobo's own success flag.

cuRobo needs Linux, an NVIDIA GPU and the ``curobo`` extra:
    uv sync --locked --extra curobo
    uv run python examples/nexarm/compare_curobo_ik.py --seeds 20

Without cuRobo, ``--baseline-only`` scores ``solve_ik_jaw`` alone.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

try:  # imported as a package module (tests) or run as a script
    from examples.nexarm import generate_stack_bowls_dataset as gen
    from examples.nexarm.curobo_planning import DEFAULT_CONFIG, base_origin, load_robot_config
except ModuleNotFoundError:
    import generate_stack_bowls_dataset as gen  # type: ignore[no-redef]
    from curobo_planning import DEFAULT_CONFIG, base_origin, load_robot_config  # type: ignore[no-redef]

from lerobot_robot_nexarm.nexarm_sim import NexArmSim, NexArmSimConfig, NexArmStackBowlsTask
from lerobot_robot_nexarm.nexarm_sim.mujoco_backend import MUJOCO_JOINTS

TOOL_FRAME = "pinch_frame"  # the jaw pad center, gripper_frame + JAW_CENTER_OFFSET, as in the generator
WRIST_ROLL_RAD = float(np.deg2rad(80))  # solve_ik_jaw's default roll_val_rad
ARM4 = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]
# solve_ik_jaw's candidate pitches for its default 80-degree grasp: 80, 75, 70, 65, 60.
PITCHES_DEG = [gen.GRASP_PITCH_DEG - step for step in np.arange(0.0, 20.0 + 1e-6, 5.0)]
POSITION_TOLERANCE_M = 0.002  # solve_ik_jaw's tolerance_pos
DIRECTION_TOLERANCE = 0.05  # solve_ik_jaw's tolerance_dir, on |approach - target direction|
HOVER_M = 0.05  # Hover target above each rim point


@dataclass
class Score:
    solved: bool
    position_error_m: float
    pitch_deg: float  # pitch of the approach direction actually reached
    seconds: float


def target_direction(u: np.ndarray, pitch_deg: float) -> np.ndarray:
    theta = np.deg2rad(pitch_deg)
    return np.array([np.cos(theta) * u[0], np.cos(theta) * u[1], -np.sin(theta)])


def goal_pose(
    target: np.ndarray, u: np.ndarray, pitch_deg: float, base_origin: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """pinch_frame goal in the URDF base frame: position and wxyz quaternion with -y along the approach.

    The roll about the approach axis is arbitrary here; the solver leaves it free (the wrist roll is locked).
    """
    y_axis = -target_direction(u, pitch_deg)  # gripper_frame's -y is the approach direction
    x_axis = np.cross(y_axis, [0.0, 0.0, 1.0])
    x_axis /= np.linalg.norm(x_axis)
    rotation = np.column_stack([x_axis, y_axis, np.cross(x_axis, y_axis)])
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, rotation.reshape(-1))
    return target - base_origin, quaternion


def collect_targets(task: NexArmStackBowlsTask, seeds: range) -> list[tuple[np.ndarray, np.ndarray]]:
    """Rim and hover points with their radial directions, for every bowl and grasp angle the generator tries."""
    targets = []
    for seed in seeds:
        task.reset(seed=seed, settle_steps=25)
        for color in task.current_order:
            bowl = task.bowl_position(color)
            for angle in gen.GRASP_RIM_ANGLES_RAD:
                rim, u = gen._get_rim_and_unit_vector(bowl, angle)
                targets.append((rim, u))
                targets.append((rim + [0.0, 0.0, HOVER_M], u))
    return targets


def score_qpos(backend: Any, qpos: np.ndarray, target: np.ndarray, u: np.ndarray, seconds: float) -> Score:
    """Score a full qpos with MuJoCo: jaw pad position error and the steepest candidate pitch it meets."""
    model = backend.model
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper_frame")
    site_mat = data.site_xmat[site].reshape(3, 3)
    jaw = data.site_xpos[site] + site_mat @ gen.JAW_CENTER_OFFSET
    approach = -site_mat[:, 1]
    position_error = float(np.linalg.norm(jaw - target))
    direction_ok = any(
        np.linalg.norm(approach - target_direction(u, pitch)) < DIRECTION_TOLERANCE for pitch in PITCHES_DEG
    )
    pitch = float(np.degrees(np.arcsin(np.clip(-approach[2], -1.0, 1.0))))
    return Score(position_error < POSITION_TOLERANCE_M and direction_ok, position_error, pitch, seconds)


def run_baseline(backend: Any, targets: list[tuple[np.ndarray, np.ndarray]]) -> list[Score]:
    home = backend.data.qpos.copy()
    scores = []
    for target, u in targets:
        start = time.perf_counter()
        solution = gen.solve_ik_jaw(backend, target, u, seed=0, init_qpos=home)
        seconds = time.perf_counter() - start
        if solution is None:
            scores.append(Score(False, float("nan"), float("nan"), seconds))
        else:
            scores.append(
                score_qpos(backend, gen._solution_qpos(backend, solution, home), target, u, seconds)
            )
    return scores


def run_curobo(
    backend: Any,
    targets: list[tuple[np.ndarray, np.ndarray]],
    config_path: Path,
    *,
    num_seeds: int,
    self_collision: bool,
    batch_size: int,
) -> tuple[list[Score], float]:
    """Solve every target at every candidate pitch in batches of ``batch_size`` problems with one warmed solver;
    keep the steepest pitch MuJoCo accepts.

    Returns the scores and the total warm solve time, which ``Score.seconds`` spreads evenly over targets.
    """
    import torch
    from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
    from curobo.types import GoalToolPose, Pose, PoseErrorFrame, ToolPoseCriteria

    model, data = backend.model, backend.data
    origin = base_origin(model, data)
    goals = [goal_pose(target, u, pitch, origin) for target, u in targets for pitch in PITCHES_DEG]
    positions = [position for position, _ in goals]
    quaternions = [quaternion for _, quaternion in goals]
    batch = len(positions)
    batch_size = min(batch_size, batch)

    ik = InverseKinematics(
        InverseKinematicsCfg.create(
            robot=load_robot_config(config_path, {MUJOCO_JOINTS["wrist_roll"]: WRIST_ROLL_RAD}),
            num_seeds=num_seeds,
            position_tolerance=POSITION_TOLERANCE_M,
            orientation_tolerance=DIRECTION_TOLERANCE,
            self_collision_check=self_collision,
            max_batch_size=batch_size,
        )
    )
    # Roll about the approach axis is the locked wrist roll, so leave it out of the orientation error.
    approach_axis = torch.tensor([0.0, 1.0, 0.0])
    ik.update_tool_pose_criteria(
        {
            TOOL_FRAME: ToolPoseCriteria(
                terminal_rotation_projector=torch.eye(3) - torch.outer(approach_axis, approach_axis),
                error_frame=PoseErrorFrame.GOAL,
            )
        }
    )

    def chunk_goal(start: int) -> Any:
        stop = start + batch_size
        return GoalToolPose.from_poses(
            {
                TOOL_FRAME: Pose(
                    position=torch.tensor(
                        np.array(positions[start:stop]), device="cuda", dtype=torch.float32
                    ),
                    quaternion=torch.tensor(
                        np.array(quaternions[start:stop]), device="cuda", dtype=torch.float32
                    ),
                )
            },
            num_goalset=1,
        )

    ik.solve_pose(chunk_goal(0))  # warm-up: compiles kernels and captures CUDA graphs
    seconds = 0.0
    chunks = []
    for start_index in range(0, batch, batch_size):
        goal = chunk_goal(start_index)
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = ik.solve_pose(goal)
        torch.cuda.synchronize()
        seconds += time.perf_counter() - start
        names = list(result.js_solution.joint_names)
        size = min(batch_size, batch - start_index)
        # Problems first; a short last chunk may come back padded. Copy out now: with CUDA graphs the result
        # lives in the solver's output buffer, which the next solve overwrites.
        position = result.js_solution.position
        chunks.append(position.reshape(position.shape[0], -1, len(names))[:size, 0].cpu().numpy())
    solutions = np.concatenate(chunks)
    home = data.qpos.copy()
    roll_address = model.jnt_qposadr[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, MUJOCO_JOINTS["wrist_roll"])
    ]
    scores = []
    per_target = seconds / len(targets)
    for index, (target, u) in enumerate(targets):
        best = Score(False, float("nan"), float("nan"), per_target)
        for offset in range(len(PITCHES_DEG)):  # steepest first, as solve_ik_jaw
            qpos = home.copy()
            qpos[roll_address] = WRIST_ROLL_RAD
            for name, value in zip(names, solutions[index * len(PITCHES_DEG) + offset], strict=True):
                joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
                if joint >= 0:
                    qpos[model.jnt_qposadr[joint]] = value
            score = score_qpos(backend, qpos, target, u, per_target)
            if score.solved:
                best = score
                break
        scores.append(best)
    return scores, seconds


def summarize(name: str, scores: list[Score]) -> dict[str, float]:
    solved = [s for s in scores if s.solved]
    errors = np.array([s.position_error_m for s in solved]) * 1000
    pitches = np.array([s.pitch_deg for s in solved])
    summary = {
        "solved": len(solved),
        "targets": len(scores),
        "position_error_mm_mean": float(errors.mean()) if len(solved) else float("nan"),
        "position_error_mm_p95": float(np.percentile(errors, 95)) if len(solved) else float("nan"),
        "pitch_deg_mean": float(pitches.mean()) if len(solved) else float("nan"),
        "ms_per_target": 1000 * float(np.mean([s.seconds for s in scores])),
    }
    print(
        f"{name:>13}: {summary['solved']}/{summary['targets']} solved, jaw error "
        f"{summary['position_error_mm_mean']:.2f} mm mean / {summary['position_error_mm_p95']:.2f} mm p95, "
        f"pitch {summary['pitch_deg_mean']:.1f} deg mean, {summary['ms_per_target']:.2f} ms per target"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="cuRobo robot config")
    parser.add_argument("--model", type=Path, default=Path("sim/description/mjcf/bowl_stack_scene.xml"))
    parser.add_argument("--seeds", type=int, default=10, help="Bowl layouts (task seeds 0..N-1)")
    parser.add_argument("--position-jitter-m", type=float, default=0.02)
    parser.add_argument("--num-seeds", type=int, default=32, help="cuRobo IK seeds per target")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=540,
        help="IK problems per GPU batch (targets x 5 pitches); lower it if the GPU runs out of memory",
    )
    parser.add_argument(
        "--self-collision", action="store_true", help="Also reject self-colliding cuRobo solutions"
    )
    parser.add_argument("--baseline-only", action="store_true", help="Score solve_ik_jaw alone (no cuRobo)")
    parser.add_argument("--output", type=Path, help="Write the summaries as JSON here")
    args = parser.parse_args()

    if not args.baseline_only:
        if importlib.util.find_spec("curobo") is None:
            parser.error("cuRobo is not installed: uv sync --locked --extra curobo (Linux + NVIDIA GPU only)")
        import torch

        if not torch.cuda.is_available():
            parser.error("cuRobo needs a CUDA GPU; use --baseline-only on this machine")

    robot = NexArmSim(
        NexArmSimConfig(id="curobo_ik_compare", model_path=args.model, camera_names=(), settle_steps=0)
    )
    robot.connect()
    try:
        task = NexArmStackBowlsTask(robot.backend, position_jitter_m=args.position_jitter_m)
        targets = collect_targets(task, range(args.seeds))
        task.reset(seed=0, settle_steps=25)  # both solvers start from the same home state
        print(f"{len(targets)} targets from {args.seeds} bowl layouts")

        summaries = {
            "solve_ik_jaw": summarize("solve_ik_jaw", baseline := run_baseline(robot.backend, targets))
        }
        if not args.baseline_only:
            curobo, batch_s = run_curobo(
                robot.backend,
                targets,
                args.config,
                num_seeds=args.num_seeds,
                self_collision=args.self_collision,
                batch_size=args.batch_size,
            )
            summaries["curobo"] = summarize("cuRobo", curobo)
            summaries["curobo"]["batch_seconds"] = batch_s
            only_baseline = sum(b.solved and not c.solved for b, c in zip(baseline, curobo, strict=True))
            only_curobo = sum(c.solved and not b.solved for b, c in zip(baseline, curobo, strict=True))
            print(f"Solved only by solve_ik_jaw: {only_baseline}, only by cuRobo: {only_curobo}")
            summaries["disagreements"] = {"only_solve_ik_jaw": only_baseline, "only_curobo": only_curobo}
        if args.output:
            args.output.write_text(json.dumps(summaries, indent=2))
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
