#!/usr/bin/env python

"""Fit the NexArm MuJoCo twin's action latency and joint dynamics to real recordings.

Replays the recorded real ``action`` stream of each episode through the simulator, starting from the real
initial pose, and compares the simulated joint trajectory with the real ``observation.state``. It fits
the action delay and a per-joint scale of the servo's response time constant (and its spread, used as the
domain-randomization range) and writes a ``SimCalibration`` JSON that ``generate_sim_dataset.py``,
``generate_stack_bowls_dataset.py`` and ``NexArmSimConfig.calibration_path`` accept. ``--fit-kp`` also fits a
``kp`` scale and ``--fit-friction`` damping and frictionloss scales; task demos do not identify those, so use
them only with free-air sweeps. The file records the fitted ``fps`` (loaders refuse another run fps),
``fitted_joints`` and the sim ``dynamics_model`` it was fitted against (loaders refuse a file fitted against
another servo model). Armature, the setpoint speed cap and the acceleration cap are fixed priors of the servo
model.

For the cleanest fit, record a few object-free episodes that sweep each joint through its range
(e.g. with teleoperate/record). Contact-rich frames (a grasped cube) bias the gripper fit, so the gripper is
not fitted unless requested. Align cameras separately with ``calibrate_camera_alignment.py``.

Example:
    uv run python tools/nexarm/calibrate_sim.py --repo-id <user>/<real_dataset> \
        --out outputs/calibration/nexarm_sim_calibration.json
"""

from __future__ import annotations

import argparse
import copy
import itertools
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from lerobot_robot_nexarm.motors.mujoco_mapping import DEFAULT_JOINT_MAPPING_PATH, load_joint_mapping
from lerobot_robot_nexarm.motors.nexarm import JOINT_NAMES
from lerobot_robot_nexarm.nexarm_sim import SimCalibration
from lerobot_robot_nexarm.nexarm_sim.calibration import MIN_SPREAD
from lerobot_robot_nexarm.nexarm_sim.mujoco_backend import NexArmMujocoBackend, resolve_model_path

# Task demos identify the servo's response time and little else: with the time constant held, kp only sets the
# holding stiffness, damping the saturated top speed, and frictionloss does not change the replay error. Those
# three stay fixed priors of the servo model unless requested (--fit-kp, --fit-friction, for free-air sweeps).
PARAMS = ("time_constant_scale",)
FRICTION_PARAMS = ("damping_scale", "frictionloss_scale")
MAX_SPREAD = 0.5
SCALE_RANGE = (0.25, 4.0)  # fitted multipliers never leave 2 octaves around the model
# (log2 half-range, log2 step) per sweep: coarse global search, then local refinement.
SWEEPS = ((2.0, 0.5), (0.5, 0.25), (0.25, 0.125))


@dataclass
class Episode:
    states: np.ndarray  # (T, 6) real observation.state, raw servo units, JOINT_NAMES order
    actions: np.ndarray  # (T, 6) real action
    episode_index: int = -1


class Simulator:
    """MuJoCo backend that can be re-parameterized and replayed cheaply.

    With ``workers`` > 1, ``squared_errors`` replays in that many processes, each with its own backend. Every
    replay starts from a reset state, so the errors do not depend on ``workers``.
    """

    def __init__(
        self,
        model_path: Path,
        fps: int,
        joint_mapping_path: Path | None = DEFAULT_JOINT_MAPPING_PATH,
        workers: int = 1,
    ) -> None:
        self.pool = (
            ProcessPoolExecutor(
                workers, get_context("spawn"), _init_worker, (model_path, fps, joint_mapping_path)
            )
            if workers > 1
            else None
        )
        # Same default as the sim and the dataset generators; None is the identity mapping.
        self.backend = NexArmMujocoBackend(
            model_path=model_path,
            fps=fps,
            camera_width=64,
            camera_height=48,
            camera_names=(),
            joint_mapping=load_joint_mapping(joint_mapping_path),
        )

    def configure(self, calibration: SimCalibration) -> None:
        self.backend.reset_domain()
        for name, joint in calibration.joints.items():
            self.backend.scale_joint_dynamics(
                name,
                kp=joint.kp_scale,
                damping=joint.damping_scale,
                frictionloss=joint.frictionloss_scale,
                time_constant=joint.time_constant_scale,
            )
        self.backend.action_delay_steps = calibration.action_delay_steps

    def rollout(self, episode: Episode) -> np.ndarray:
        """Predicted state after each real action, aligned with ``episode.states[1:]``."""
        backend = self.backend
        backend.set_joint_positions({f"{n}.pos": episode.states[0, i] for i, n in enumerate(JOINT_NAMES)})
        predicted = np.empty((len(episode.actions) - 1, len(JOINT_NAMES)))
        for t in range(len(episode.actions) - 1):
            backend.step({f"{n}.pos": float(episode.actions[t, i]) for i, n in enumerate(JOINT_NAMES)})
            positions = backend.joint_positions()
            predicted[t] = [positions[f"{n}.pos"] for n in JOINT_NAMES]
        return predicted


_worker_sim: Simulator | None = None


def _init_worker(model_path: Path, fps: int, joint_mapping_path: Path | None) -> None:
    global _worker_sim
    _worker_sim = Simulator(model_path, fps, joint_mapping_path)


def _replay_errors(sim: Simulator, calibration: SimCalibration, episode: Episode) -> np.ndarray:
    sim.configure(calibration)
    return ((sim.rollout(episode) - episode.states[1:]) ** 2).mean(axis=0)


def _worker_replay_errors(job: tuple[SimCalibration, Episode]) -> np.ndarray:
    assert _worker_sim is not None
    return _replay_errors(_worker_sim, *job)


def squared_errors(
    sim: Simulator, episodes: Sequence[Episode], calibrations: Sequence[SimCalibration]
) -> np.ndarray:
    """Mean squared error per calibration, episode and joint, shape (n_calibrations, n_episodes, 6)."""
    jobs = itertools.product(calibrations, episodes)
    if sim.pool is None:
        errors = [_replay_errors(sim, *job) for job in jobs]
    else:
        errors = list(sim.pool.map(_worker_replay_errors, jobs))
    return np.reshape(errors, (len(calibrations), len(episodes), len(JOINT_NAMES)))


def rmse_scan(
    sim: Simulator, episodes: Sequence[Episode], calibrations: Sequence[SimCalibration]
) -> np.ndarray:
    """Per-joint RMSE over all episodes (raw servo units) for each calibration, shape (n_calibrations, 6)."""
    weights = np.array([len(e.actions) - 1 for e in episodes], dtype=np.float64)
    mse = squared_errors(sim, episodes, calibrations)
    return np.sqrt((mse * weights[:, None]).sum(axis=1) / weights.sum())


def rmse(sim: Simulator, episodes: Sequence[Episode], calibration: SimCalibration) -> np.ndarray:
    """Per-joint RMSE over all episodes (raw servo units)."""
    return rmse_scan(sim, episodes, [calibration])[0]


def _candidates(
    calibration: SimCalibration, joint: str, param: str, values: Sequence[float]
) -> list[SimCalibration]:
    """Copies of ``calibration`` with one joint's ``param`` set to each of ``values``."""
    candidates = [copy.deepcopy(calibration) for _ in values]
    for candidate, value in zip(candidates, values, strict=True):
        setattr(candidate.joints[joint], param, value)
    return candidates


def fit_delay(
    sim: Simulator,
    episodes: Sequence[Episode],
    calibration: SimCalibration,
    delays: range,
    joints: Sequence[str],
) -> int:
    columns = [JOINT_NAMES.index(j) for j in joints]
    best_delay, best_cost = calibration.action_delay_steps, float("inf")
    candidates = [copy.deepcopy(calibration) for _ in delays]
    for candidate, delay in zip(candidates, delays, strict=True):
        candidate.action_delay_steps = delay
    for delay, errors in zip(delays, rmse_scan(sim, episodes, candidates), strict=True):
        cost = float(errors[columns].mean())
        if cost < best_cost - 1e-9:
            best_delay, best_cost = delay, cost
    calibration.action_delay_steps = best_delay
    return best_delay


def fit_dynamics(
    sim: Simulator,
    episodes: Sequence[Episode],
    calibration: SimCalibration,
    joints: Sequence[str],
    params: Sequence[str] = PARAMS,
) -> None:
    """Per-joint coordinate descent over the ``params`` scales (``PARAMS``, the time constant, by default)."""
    for half_range, step in SWEEPS:
        exponents = np.arange(-half_range, half_range + 1e-9, step)
        for name in joints:
            column = JOINT_NAMES.index(name)
            joint = calibration.joints[name]
            for param in params:
                center = getattr(joint, param) if half_range < 2.0 else 1.0
                best_value, best_cost = getattr(joint, param), float("inf")
                values = [float(np.clip(center * 2.0**exponent, *SCALE_RANGE)) for exponent in exponents]
                scan = rmse_scan(sim, episodes, _candidates(calibration, name, param, values))
                for value, errors in zip(values, scan, strict=True):
                    cost = float(errors[column])
                    if cost < best_cost - 1e-9:
                        best_value, best_cost = value, cost
                setattr(joint, param, best_value)


def fit_spread(
    sim: Simulator,
    episodes: Sequence[Episode],
    calibration: SimCalibration,
    joints: Sequence[str],
    params: Sequence[str] = PARAMS,
) -> None:
    """Spread of per-episode best-fit scales around the calibrated value, clamped to a sane range."""
    if len(episodes) < 2:
        return
    exponents = np.arange(-1.0, 1.0 + 1e-9, 0.25)
    for name in joints:
        column = JOINT_NAMES.index(name)
        joint = calibration.joints[name]
        for param in params:
            if param == "kp_scale":
                continue  # kp is not domain-randomized
            spread_name = param.replace("_scale", "_spread")
            final = getattr(joint, param)
            values = [float(final * 2.0**exponent) for exponent in exponents]
            costs = squared_errors(sim, episodes, _candidates(calibration, name, param, values))
            best = exponents[np.argmin(costs[:, :, column], axis=0)]
            spread = float(np.std(2.0**best - 1.0))
            setattr(joint, spread_name, float(np.clip(spread, MIN_SPREAD, MAX_SPREAD)))


def fit_calibration(
    sim: Simulator,
    fit_episodes: Sequence[Episode],
    joints: Sequence[str],
    delays: range,
    fit_kp: bool = False,
    fit_friction: bool = False,
) -> SimCalibration:
    calibration = SimCalibration()
    params = (*(("kp_scale",) if fit_kp else ()), *PARAMS, *(FRICTION_PARAMS if fit_friction else ()))
    # Latency is shared by all joints, while response time trades off against it per joint: estimate it from
    # every arm joint so an incorrectly modeled joint cannot masquerade as extra delay.
    arm = JOINT_NAMES[:-1]
    fit_delay(sim, fit_episodes, calibration, delays, arm)
    fit_dynamics(sim, fit_episodes, calibration, joints, params)
    fit_delay(sim, fit_episodes, calibration, delays, arm)
    fit_spread(sim, fit_episodes, calibration, joints, params)
    return calibration


def parse_episode_list(text: str) -> set[int]:
    """Parse ``"3,10-12"`` into ``{3, 10, 11, 12}``."""
    episodes: set[int] = set()
    for part in filter(None, (p.strip() for p in text.split(","))):
        low, _, high = part.partition("-")
        episodes.update(range(int(low), int(high or low) + 1))
    return episodes


def load_episodes(
    repo_id: str,
    root: Path | None,
    max_episodes: int,
    max_frames: int,
    min_frames: int = 20,
    exclude: set[int] | frozenset[int] = frozenset(),
) -> list[Episode]:
    """The first ``max_episodes`` episodes not in ``exclude``, each cut to ``max_frames``."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(repo_id, root=root)
    names = dataset.meta.features["action"].get("names") or [f"{n}.pos" for n in JOINT_NAMES]
    order = [list(names).index(f"{n}.pos") for n in JOINT_NAMES]
    table = dataset.hf_dataset.with_format("numpy")
    actions = np.asarray(table["action"], dtype=np.float64)[:, order]
    states = np.asarray(table["observation.state"], dtype=np.float64)[:, order]
    index = np.asarray(table["episode_index"])
    kept = [int(e) for e in np.unique(index) if int(e) not in exclude]
    episodes = []
    for episode_index in kept[:max_episodes]:
        rows = np.flatnonzero(index == episode_index)[:max_frames]
        if len(rows) >= min_frames:
            episodes.append(Episode(states=states[rows], actions=actions[rows], episode_index=episode_index))
    return episodes


def split_episodes(episodes: list[Episode], holdout_frac: float) -> tuple[list[Episode], list[Episode]]:
    n_holdout = int(round(len(episodes) * holdout_frac)) if len(episodes) >= 3 else 0
    return episodes[: len(episodes) - n_holdout], episodes[len(episodes) - n_holdout :]


def print_table(title: str, columns: dict[str, np.ndarray]) -> None:
    print(f"\n{title}")
    print(f"{'joint':<15}" + "".join(f"{name:>14}" for name in columns))
    for i, joint in enumerate(JOINT_NAMES):
        print(f"{joint:<15}" + "".join(f"{values[i]:>14.2f}" for values in columns.values()))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--repo-id", required=True, help="Real LeRobot dataset recorded on the NexArm")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--model", type=Path, default=Path("sim/description/mjcf/scene.xml"))
    parser.add_argument(
        "--joint-mapping",
        type=Path,
        default=DEFAULT_JOINT_MAPPING_PATH,
        help="Real-to-sim joint mapping JSON from probe_joint_mapping.py (default: the standard mapping, %(default)s)",
    )
    parser.add_argument("--fps", type=int, default=None, help="Defaults to the dataset fps")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument(
        "--exclude-episodes",
        default="",
        help="Episode indices to skip, e.g. '69-92' for a session with a different setup",
    )
    parser.add_argument("--max-frames", type=int, default=600, help="Frames used per episode")
    parser.add_argument(
        "--joints",
        default=",".join(JOINT_NAMES[:-1]),
        help="Comma-separated joints to fit (gripper is contact-dominated; add it only for free-air data)",
    )
    parser.add_argument(
        "--fit-kp",
        action="store_true",
        help="Also fit a kp scale per joint (kp is a fixed servo-model prior by default)",
    )
    parser.add_argument(
        "--fit-friction",
        action="store_true",
        help="Also fit damping and frictionloss scales; only free-air sweeps with fast moves identify them",
    )
    parser.add_argument("--delay-range", type=int, nargs=2, default=(0, 6), metavar=("MIN", "MAX"))
    parser.add_argument("--holdout-frac", type=float, default=0.2)
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Processes that replay episodes in parallel (default: the CPU count, at most 8; each needs about 400 MB)",
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/calibration/nexarm_sim_calibration.json"))
    args = parser.parse_args(argv)
    args.joints = [j.strip() for j in args.joints.split(",") if j.strip()]
    try:
        args.exclude_episodes = parse_episode_list(args.exclude_episodes)
    except ValueError:
        parser.error("--exclude-episodes must look like '3,10-12'")
    unknown = set(args.joints) - set(JOINT_NAMES)
    if unknown or not args.joints:
        parser.error(f"--joints must be a non-empty subset of {list(JOINT_NAMES)}")
    if not 0 <= args.delay_range[0] <= args.delay_range[1]:
        parser.error("--delay-range must satisfy 0 <= MIN <= MAX")
    if not 0 <= args.holdout_frac < 1 or args.episodes <= 0 or args.max_frames < 20:
        parser.error("invalid --holdout-frac, --episodes or --max-frames")
    if args.workers is not None and args.workers <= 0:
        parser.error("--workers must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    episodes = load_episodes(
        args.repo_id, args.root, args.episodes, args.max_frames, exclude=args.exclude_episodes
    )
    if not episodes:
        raise SystemExit("No usable episodes found in the dataset")
    fit_episodes, holdout = split_episodes(episodes, args.holdout_frac)

    fps = args.fps
    if fps is None:
        from lerobot.datasets import LeRobotDatasetMetadata

        fps = int(LeRobotDatasetMetadata(args.repo_id, root=args.root).fps)
    workers = args.workers or min(8, os.cpu_count() or 1)
    sim = Simulator(resolve_model_path(args.model), fps, args.joint_mapping, workers)
    print(
        f"Fitting on {len(fit_episodes)} episode(s), holdout {len(holdout)}, fps {fps}, {workers} worker(s)"
    )

    before = SimCalibration()
    columns = {"fit_before": rmse(sim, fit_episodes, before)}
    if holdout:
        columns["holdout_before"] = rmse(sim, holdout, before)

    calibration = fit_calibration(
        sim,
        fit_episodes,
        args.joints,
        range(args.delay_range[0], args.delay_range[1] + 1),
        fit_kp=args.fit_kp,
        fit_friction=args.fit_friction,
    )
    columns["fit_after"] = rmse(sim, fit_episodes, calibration)
    if holdout:
        columns["holdout_after"] = rmse(sim, holdout, calibration)

    calibration.source = {
        "repo_id": args.repo_id,
        "fit_episodes": len(fit_episodes),
        "holdout_episodes": len(holdout),
        "fps": fps,
        "fitted_joints": args.joints,
        "rmse_raw_units": {name: values.tolist() for name, values in columns.items()},
    }
    # Loaders refuse a calibration fitted at another fps and only re-centre DR on the fitted joints.
    calibration.fps = fps
    calibration.fitted_joints = list(args.joints)
    calibration.joint_mapping = sim.backend.joint_mapping.version
    calibration.save(args.out)

    print(f"\naction_delay_steps = {calibration.action_delay_steps}")
    print_table("RMSE (raw servo units)", columns)
    print("\nscales (time constant, kp, damping, frictionloss) and DR spread")
    for name, joint in calibration.joints.items():
        print(
            f"{name:<15} tau={joint.time_constant_scale:.2f} kp={joint.kp_scale:.2f} "
            f"damping={joint.damping_scale:.2f} friction={joint.frictionloss_scale:.2f} "
            f"spread=({joint.time_constant_spread:.2f}, {joint.damping_spread:.2f}, {joint.frictionloss_spread:.2f})"
        )
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
