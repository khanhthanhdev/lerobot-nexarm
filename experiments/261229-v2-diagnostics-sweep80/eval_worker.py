"""Persistent SWEEP-Bench eval worker processing cells from a shared manifest with atomic locking.

Designed to be run under `$SWEEP/.venv/bin/python` from the SWEEP-Bench root directory so
heavy imports (`torch`, `sapien`, `mani_skill`), `background_pool` resolution, and table material
checks happen once per worker process instead of once per cell.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

import torch
from sweep_bench.assets.table_materials import cache_problems, default_cache_dir, load_manifest
from sweep_bench.evaluation import evaluate
from sweep_bench.policies.episode_speed import episode_belt_speed
from sweep_bench.policies.openpi import OpenPiDroidPolicy
from sweep_bench.policies.prompts import episode_prompt
from sweep_bench.tasks.conveyor_base.on_belt import FIXED_TOL_SPEED_ENV
from sweep_bench.tasks.conveyor_base.placements import resolve_background_pool
from sweep_bench.tasks.registry import build_randomization_config, get_task

torch.set_num_threads(1)


class LiveSpeedPolicy(OpenPiDroidPolicy):
    """Tags requests with an episode number, so the server can tell a new episode from a changed belt speed."""

    episode_id = 0

    def _make_request(self, obs: dict) -> dict:
        return {**super()._make_request(obs), "episode_id": self.episode_id}


def _cell_done(log_path: Path) -> bool:
    if not log_path.is_file():
        return False
    try:
        return "exec=" in log_path.read_text(errors="ignore")
    except OSError:
        return False


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%a %b %d %I:%M:%S %p UTC %Y")


def _format_cell_log(
    metrics: dict,
    *,
    num_episodes: int,
    exec_mode: str,
    true_speeds: list[float],
    background_pool: object,
    live_speeds: list[list[float]] | None = None,
) -> str:
    lines = [
        f"success_rate: {metrics['success_rate']:.3f}  ({num_episodes} eps, policy=openpi)",
        f"record_contact: {'on' if metrics['record_contact'] else 'off'}",
    ]
    tolerance_speed = os.environ.get(FIXED_TOL_SPEED_ENV)
    lines.append(f"fixed_tol_speed: {json.dumps(float(tolerance_speed) if tolerance_speed else None)}")
    true = true_speeds[:num_episodes]
    lines.append(f"speed_token: {json.dumps({'true': true, 'told': true})}")
    if live_speeds is not None:
        lines.append(f"live_speed_first_last: {json.dumps(live_speeds[:num_episodes])}")
    if background_pool is not None:
        lines.append(f"background_pool: {json.dumps([list(b) for b in background_pool])}")
        lines.append(f"episode_backgrounds: {json.dumps([list(b) for b in metrics['episode_backgrounds']])}")
    for episode in metrics["episodes"]:
        lines.append(f"episode: {json.dumps({**episode, 'background': list(episode['background'])})}")
    lat = metrics["mean_inference_latency_s"]
    if lat is not None:
        hold_frac = metrics["hold_fraction"]
        hold_frac_str = f"{hold_frac:.3f}" if hold_frac is not None else "n/a"
        lines.append(
            f"  exec={exec_mode}  inference_latency: {lat * 1000:.0f} ms/call  "
            f"hold_steps/ep: {metrics['mean_hold_steps']:.1f}  hold_fraction: {hold_frac_str}  "
            f"inferences/ep: {metrics['mean_inferences_per_episode']:.1f}"
        )
    return "\n".join(lines) + "\n"


def _append_status(status_file: Path, line: str) -> None:
    with open(status_file, "a") as fh:
        fh.write(line)


def main() -> None:
    """Run one persistent evaluation worker loop claiming cells via lock files."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--exec-mode", default="sync")
    parser.add_argument("--inference-latency", type=float, default=None)
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--background-pool", default="outputs/sweep/bg_rc_rcasa.json")
    parser.add_argument("--status-file", required=True)
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument(
        "--live-belt-speed",
        action="store_true",
        help="Send the current belt speed at every step instead of the speed at the episode start.",
    )
    args = parser.parse_args()

    problems = [p for m in load_manifest().materials for p in cache_problems(m, default_cache_dir())]
    if problems:
        raise SystemExit(
            f"table material cache missing {len(problems)} file(s), e.g. {problems[0]}. "
            "Run `python scripts/fetch_table_materials.py`."
        )

    background_pool = (
        None if args.background_pool == "none" else resolve_background_pool(args.background_pool)
    )
    manifest = json.loads(Path(args.manifest).read_text())
    status_file = Path(args.status_file)

    for item in manifest:
        task_id = str(item["task_id"])
        speed = float(item["speed"])
        accel = item.get("accel")
        log_path = Path(str(item["log_path"]))
        cell = str(item["cell"])

        if _cell_done(log_path):
            continue

        lock_path = Path(f"{log_path}.lock")
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            continue

        try:
            if _cell_done(log_path):
                continue

            t0 = time.perf_counter()
            env_cls = get_task(task_id).env_cls
            rcfg = build_randomization_config(env_cls, True)
            rcfg.speed_range = (speed, speed)
            if accel is not None:
                rcfg.accel = float(accel)

            fruits = env_cls.SUPPORTED_FRUITS if env_cls.SUPPORTED_FRUITS else None
            objects = tuple(spec.id for spec in env_cls.OBJECT_CATALOG) if env_cls.OBJECT_CATALOG else None
            default_prompt = str(getattr(env_cls, "default_prompt", "") or "")

            policy_cls = LiveSpeedPolicy if args.live_belt_speed else OpenPiDroidPolicy
            policy = policy_cls(host="localhost", port=args.port, prompt=default_prompt)
            try:
                if policy.server_speed_conditioned is not True:
                    raise RuntimeError(
                        f"Expected server speed_conditioned=True, got {policy.server_speed_conditioned!r}"
                    )
                true_speeds: list[float] = []
                live_speeds: list[list[float]] = []  # speed sent at the first and last request

                def on_episode_start(
                    pol: OpenPiDroidPolicy,
                    env: object,
                    _speeds: list[float] = true_speeds,
                    _live: list[list[float]] = live_speeds,
                ) -> None:
                    p = episode_prompt("openpi", env)
                    if p is not None:
                        pol.prompt = p
                    elif getattr(env.unwrapped, "prompt", None):
                        pol.prompt = str(env.unwrapped.prompt)
                    true = episode_belt_speed(env)
                    _speeds.append(true)
                    pol.belt_speed = true
                    if isinstance(pol, LiveSpeedPolicy):
                        pol.episode_id += 1
                        _live.append([true, true])

                def on_step(
                    env: object,
                    _info: dict,
                    done: torch.Tensor,
                    pol: OpenPiDroidPolicy = policy,
                    speeds: list[list[float]] = live_speeds,
                ) -> None:
                    if not done.any():
                        pol.belt_speed = speeds[-1][1] = episode_belt_speed(env)

                metrics = evaluate(
                    policy,
                    task_id=task_id,
                    robot="panda_wristcam",
                    num_envs=1,
                    num_episodes=args.num_episodes,
                    exec_mode=args.exec_mode,
                    inference_latency=args.inference_latency,
                    prompt=None,
                    control_mode=None,
                    randomization=rcfg,
                    fruits=fruits,
                    objects=objects,
                    scene_style=None,
                    scene_idx=0,
                    platform_style="table",
                    background_pool=background_pool,
                    on_episode_start=on_episode_start,
                    on_step=on_step if args.live_belt_speed else None,
                    video_dir=None,
                    seed=args.seed,
                    record_contact=False,
                    episode_start=0,
                )
            finally:
                ws = getattr(getattr(policy, "_client", None), "_ws", None)
                if ws is not None:
                    with contextlib.suppress(Exception):
                        ws.close()

            text = _format_cell_log(
                metrics,
                num_episodes=args.num_episodes,
                exec_mode=args.exec_mode,
                true_speeds=true_speeds,
                background_pool=background_pool,
                live_speeds=live_speeds if args.live_belt_speed else None,
            )
            tmp_path = Path(f"{log_path}.tmp.{os.getpid()}")
            tmp_path.write_text(text)
            os.replace(tmp_path, log_path)

            elapsed = time.perf_counter() - t0
            _append_status(
                status_file,
                f"{_utc_now()} {args.arm_name}/{cell} exit 0 (w{args.worker_id}, {elapsed:.0f}s)\n",
            )
        except Exception:
            err_txt = traceback.format_exc()
            try:
                tmp_path = Path(f"{log_path}.tmp.{os.getpid()}")
                tmp_path.write_text(err_txt)
                os.replace(tmp_path, log_path)
            except OSError:
                pass
            _append_status(status_file, f"{_utc_now()} {args.arm_name}/{cell} exit 1 (w{args.worker_id})\n")
        finally:
            with contextlib.suppress(OSError):
                lock_path.unlink(missing_ok=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
