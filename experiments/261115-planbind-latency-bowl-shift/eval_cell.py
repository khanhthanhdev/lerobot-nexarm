"""``lerobot-nexarm-eval`` plus two per-episode logs this experiment needs, without changing the plugins.

- ``bowl_shifted``: each episode's final ``info["bowl_shifted"]`` is added to its ``stages`` record, so
  ``eval_info.json`` gets ``pc_bowl_shifted`` and the per-episode flag next to the stage flags.
- Inference time: every ``SplineRuntime.step`` that runs the policy (encoders + Plan/Bind + projection) is
  timed with CUDA synchronized around it and written to ``<output_dir>/inference_ms.json``. Frames that only
  read the running spline are not counted.

usage: same arguments as lerobot-nexarm-eval, e.g.
  uv run python experiments/261115-planbind-latency-bowl-shift/eval_cell.py --policy.path=... --output_dir=...
"""

import atexit
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from lerobot_policy_bspline.planbind import SplineRuntime

from lerobot_env_nexarm import stage_eval
from lerobot_env_nexarm.nexarm import NexArmStackBowlsEnv

# The base env writes an episode's record inside its own step (at the end) or reset, before the stack-bowls
# subclass adds info["bowl_shifted"], so the flag is read from the env's latch when the record is written.
_flush = NexArmStackBowlsEnv._flush_stage_episode
_reset_task = NexArmStackBowlsEnv._reset_task


def _flush_with_shift(self: NexArmStackBowlsEnv) -> None:
    if self._stage_episode is not None:
        self._stage_episode["stages"]["bowl_shifted"] = bool(self._bowl_shifted)
    _flush(self)


def _reset_task_after_flush(self: NexArmStackBowlsEnv, seed: int) -> Any:
    self._flush_stage_episode()  # before _reset_task clears the latch; reset's own flush is then a no-op
    return _reset_task(self, seed)


NexArmStackBowlsEnv._flush_stage_episode = _flush_with_shift  # type: ignore[method-assign]
NexArmStackBowlsEnv._reset_task = _reset_task_after_flush  # type: ignore[method-assign]

CALL_MS: list[float] = []
_step = SplineRuntime.step


def _timed_step(self: SplineRuntime, global_cond_fn: Any) -> torch.Tensor:
    called = False

    def cond() -> torch.Tensor:
        nonlocal called
        called = True
        return global_cond_fn()

    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    sync()
    start = time.perf_counter()
    action = _step(self, cond)
    if called:
        sync()
        CALL_MS.append((time.perf_counter() - start) * 1000)
    return action


SplineRuntime.step = _timed_step  # type: ignore[method-assign]


def _write_timing() -> None:
    out = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir=")), None)
    if out is None or not CALL_MS:
        return
    calls = sorted(CALL_MS)
    summary = {
        "n_calls": len(calls),
        "mean_ms": sum(calls) / len(calls),
        "p50_ms": calls[len(calls) // 2],
        "p95_ms": calls[min(len(calls) - 1, int(0.95 * len(calls)))],
        # The first call includes CUDA warm-up; the mean without it is the steady-state cost.
        "mean_ms_excl_first": sum(CALL_MS[1:]) / max(1, len(CALL_MS) - 1),
    }
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "inference_ms.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


atexit.register(_write_timing)

if __name__ == "__main__":
    stage_eval.main()
