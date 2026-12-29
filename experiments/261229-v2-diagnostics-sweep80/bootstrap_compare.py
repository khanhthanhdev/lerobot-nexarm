#!/usr/bin/env python3
"""Paired task-level bootstrap (2,000 resamples, 95% CI) and belt-direction audit for SWEEP-80 arms.

Decision rules:
  - Tied:      |diff| < 3.0 pp and 95% CI contains 0.
  - Different: |diff| >= 5.0 pp and 95% CI excludes 0.

Usage:
    .venv/bin/python experiments/261229-v2-diagnostics-sweep80/bootstrap_compare.py ARM_A ARM_B
    .venv/bin/python experiments/261229-v2-diagnostics-sweep80/bootstrap_compare.py --direction ARM_DIR
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

DEFAULT_ROOT = Path("experiments/261229-v2-diagnostics-sweep80/outputs")


def _resolve_dir(arg: str) -> Path:
    p = Path(arg)
    if p.is_dir():
        return p
    return DEFAULT_ROOT / arg


def load_episodes(arm_dir: Path) -> dict[tuple[str, str], list[dict]]:
    """Load per-cell episode dicts keyed by `(task_short, spec_tag)` from `.log` files."""
    out: dict[tuple[str, str], list[dict]] = {}
    for p in sorted(arm_dir.glob("*.log")):
        if p.name.startswith(("server", "worker")):
            continue
        lines = p.read_text(errors="ignore").splitlines()
        eps = [json.loads(line.split("episode:", 1)[1]) for line in lines if line.startswith("episode:")]
        if not eps:
            continue
        parts = p.stem.split("_", 1)
        if len(parts) != 2:
            continue
        out[(parts[0], parts[1])] = eps
    return out


def paired_task_bootstrap(
    dir_a: Path,
    dir_b: Path,
    *,
    n_boot: int = 2000,
    seed: int = 1000,
) -> dict[str, float | int | str]:
    """Compare `dir_a - dir_b` by paired task-level bootstrap over shared `(task, spec)` cells."""
    eps_a = load_episodes(dir_a)
    eps_b = load_episodes(dir_b)
    shared = sorted(set(eps_a) & set(eps_b))
    if not shared:
        raise ValueError(f"No shared cells between {dir_a} and {dir_b}.")

    by_task_a: dict[str, list[float]] = defaultdict(list)
    by_task_b: dict[str, list[float]] = defaultdict(list)
    for task, spec in shared:
        by_task_a[task].extend(1.0 if e["success"] else 0.0 for e in eps_a[(task, spec)])
        by_task_b[task].extend(1.0 if e["success"] else 0.0 for e in eps_b[(task, spec)])

    tasks = sorted(by_task_a)
    mean_a = np.array([100.0 * np.mean(by_task_a[t]) for t in tasks])
    mean_b = np.array([100.0 * np.mean(by_task_b[t]) for t in tasks])
    diffs = mean_a - mean_b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(tasks), size=(n_boot, len(tasks)))
    boot = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    delta = float(diffs.mean())

    contains_zero = lo <= 0.0 <= hi
    if abs(delta) < 3.0 and contains_zero:
        verdict = "TIED"
    elif abs(delta) >= 5.0 and not contains_zero:
        verdict = "DIFFERENT"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "n_tasks": len(tasks),
        "n_cells": len(shared),
        "mean_a": float(mean_a.mean()),
        "mean_b": float(mean_b.mean()),
        "diff_pp": delta,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "verdict": verdict,
    }


def direction_audit(arm_dir: Path, *, n_boot: int = 2000, seed: int = 1000) -> dict[str, float | int]:
    """Compare `+y` vs `-y` belt-direction success rates via paired task-level bootstrap."""
    cells = load_episodes(arm_dir)
    by_task: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"+y": [], "-y": []})
    for (task, _spec), eps in cells.items():
        for e in eps:
            bd = e.get("belt_direction")
            if bd in ("+y", "-y"):
                by_task[task][bd].append(1.0 if e["success"] else 0.0)
    tasks = sorted(t for t, d in by_task.items() if d["+y"] and d["-y"])
    pos = np.array([100.0 * np.mean(by_task[t]["+y"]) for t in tasks])
    neg = np.array([100.0 * np.mean(by_task[t]["-y"]) for t in tasks])
    diffs = pos - neg
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(tasks), size=(n_boot, len(tasks)))
    lo, hi = np.percentile(diffs[idx].mean(axis=1), [2.5, 97.5])
    return {
        "n_tasks": len(tasks),
        "n_cells": len(cells),
        "pos_y": float(pos.mean()),
        "neg_y": float(neg.mean()),
        "diff_pp": float(diffs.mean()),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
    }


def main() -> None:
    """Run paired task bootstrap comparison or belt-direction asymmetry audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", help="Two arm dirs to compare (A - B), or one with --direction.")
    parser.add_argument("--direction", action="store_true", help="Audit +y vs -y belt direction asymmetry.")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()

    if args.direction:
        for arm in args.arms:
            d = _resolve_dir(arm)
            res = direction_audit(d, n_boot=args.n_boot, seed=args.seed)
            print(
                f"{d.name:28s} | +y={res['pos_y']:5.2f}%  -y={res['neg_y']:5.2f}%  "
                f"diff={res['diff_pp']:+5.2f}pp [95% CI {res['ci95_lo']:+5.2f}, {res['ci95_hi']:+5.2f}] "
                f"(tasks={res['n_tasks']}, cells={res['n_cells']})"
            )
    else:
        if len(args.arms) != 2:
            raise SystemExit("Pass exactly two arms (ARM_A ARM_B) or use --direction.")
        da, db = _resolve_dir(args.arms[0]), _resolve_dir(args.arms[1])
        res = paired_task_bootstrap(da, db, n_boot=args.n_boot, seed=args.seed)
        print(
            f"{da.name} ({res['mean_a']:.2f}%) - {db.name} ({res['mean_b']:.2f}%) = "
            f"{res['diff_pp']:+.2f} pp [95% CI {res['ci95_lo']:+.2f}, {res['ci95_hi']:+.2f}] "
            f"| {res['verdict']} (tasks={res['n_tasks']}, cells={res['n_cells']})"
        )


if __name__ == "__main__":
    main()
