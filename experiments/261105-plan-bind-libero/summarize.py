"""Collect the LIBERO eval cells written by run_all.sh into Markdown results tables.

usage: uv run python experiments/261105-plan-bind-libero/summarize.py <eval dir> > results.md

A cell is named ``<policy>_L<latency frames>[_<commit>][_every<frames>]_s<training seed>`` and holds the
``eval_info.json`` of ``lerobot-eval`` on the four LIBERO suites. A cell without a commit mode runs the policy's
own action queue (bsp10). Success is the share of successful episodes, per suite and over all episodes. Every
cell runs the same eval episodes (same eval seed, same tasks), so the unit of comparison is one training seed:
each seed's success over all suites with its 95% Wilson interval, and Plan-Bind minus a control per seed on
the shared episodes (episodes solved by one policy only, exact McNemar p), with the paired statistics of D1
and D1b (``../261027-plan-bind-two-step/episode_stats.py``). No interval is pooled over seeds: the seeds
share their eval episodes.
"""

from __future__ import annotations

import importlib.util
import json
import re
import statistics
import sys
from pathlib import Path

_STATS_PATH = Path(__file__).resolve().parents[1] / "261027-plan-bind-two-step" / "episode_stats.py"
_spec = importlib.util.spec_from_file_location("episode_stats", _STATS_PATH)
assert _spec is not None and _spec.loader is not None
stats = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stats)

FPS = 10
CALL_EVERY = 2  # the default call period: one fine knot span
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
CELL = re.compile(
    r"^(?P<policy>[a-z0-9]+)_L(?P<latency>\d+)(?:_(?P<commit>latency|now|none))?(?:_every(?P<every>\d+))?"
    r"_s(?P<seed>\d+)$"
)
POLICIES = ("bsp10", "onestep", "planbind")


def load_cells(eval_dir: Path) -> list[dict]:
    """Every eval cell under `eval_dir` with its settings, per-suite success and per-task episode outcomes."""
    cells = []
    for info_path in sorted(eval_dir.glob("*/eval_info.json")):
        match = CELL.match(info_path.parent.name)
        if not match:
            continue
        info = json.loads(info_path.read_text(encoding="utf-8"))
        by_task: dict[tuple[str, int], list[bool]] = {}
        for task in info["per_task"]:
            by_task[(task["task_group"], int(task["task_id"]))] = [
                bool(s) for s in task["metrics"]["successes"]
            ]
        by_suite: dict[str, list[bool]] = {}
        for (suite, _), outcomes in sorted(by_task.items()):
            by_suite.setdefault(suite, []).extend(outcomes)
        all_episodes = [s for episodes in by_suite.values() for s in episodes]
        cells.append(
            {
                "name": info_path.parent.name,
                "policy": match["policy"],
                "latency": int(match["latency"]),
                "commit": match["commit"] or "-",
                "every": int(match["every"] or CALL_EVERY),
                "seed": int(match["seed"]),
                "episodes": len(all_episodes),
                "wins": sum(all_episodes),
                "success": 100 * sum(all_episodes) / len(all_episodes),
                "suites": {k: 100 * sum(v) / len(v) for k, v in by_suite.items()},
                "by_task": by_task,
            }
        )
    return cells


def find(cells: list[dict], **settings: object) -> list[dict]:
    """The cells (one per seed) matching `settings`."""
    return sorted((c for c in cells if all(c[k] == v for k, v in settings.items())), key=lambda c: c["seed"])


def mean(found: list[dict], get=lambda c: c["success"]) -> str:
    """Mean over seeds, with the per-seed values when there are several."""
    if not found:
        return "-"
    values = [get(c) for c in found]
    text = f"{statistics.fmean(values):.1f}"
    return text if len(values) == 1 else f"{text} ({', '.join(f'{v:.0f}' for v in values)})"


def per_seed(found: list[dict]) -> str:
    """Success over all suites per seed with its 95% Wilson interval; with several seeds, their mean first."""
    if not found:
        return "-"
    values = []
    for c in found:
        low, high = stats.wilson(c["wins"], c["episodes"])
        values.append(f"{c['success']:.0f} [{low:.0f}-{high:.0f}]")
    if len(found) == 1:
        return values[0]
    return f"{statistics.fmean(c['success'] for c in found):.1f} ({', '.join(values)})"


def paired_outcomes(a: dict, b: dict) -> tuple[list[bool], list[bool]]:
    """The episode outcomes of two cells in the same task and episode order; fails unless they ran the same."""
    if a["by_task"].keys() != b["by_task"].keys():
        raise ValueError(f"{a['name']} and {b['name']} ran different tasks; they cannot be paired.")
    for key in sorted(a["by_task"]):
        if len(a["by_task"][key]) != len(b["by_task"][key]):
            raise ValueError(
                f"{a['name']} and {b['name']} ran {len(a['by_task'][key])} and {len(b['by_task'][key])} "
                f"episodes of {key[0]} task {key[1]}; they cannot be paired."
            )
    keys = sorted(a["by_task"])
    return [s for k in keys for s in a["by_task"][k]], [s for k in keys for s in b["by_task"][k]]


def table(header: list[str], rows: list[list[str]]) -> None:
    """Print a Markdown table."""
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(row) + " |")
    print()


def main_settings(policy: str, latency: int = 0) -> dict:
    """The settings of a policy's main cell: the runtime with latency commit for the one-step modes."""
    commit = "latency" if policy in ("onestep", "planbind") else "-"
    return {"policy": policy, "latency": latency, "commit": commit, "every": CALL_EVERY}


# Plan-Bind against a control: (control label, control policy, control commit, Plan-Bind commit, latency).
# bsp10 at latency 0 is compared twice: with its own action queue (the main cell) and through the runtime.
PAIRS = [
    ("onestep", "onestep", "latency", "latency", 0),
    ("onestep", "onestep", "none", "none", 0),
    ("onestep", "onestep", "latency", "latency", 2),
    ("bsp10 (own queue)", "bsp10", "-", "latency", 0),
    ("bsp10 (runtime)", "bsp10", "latency", "latency", 0),
    ("bsp10 (runtime)", "bsp10", "latency", "latency", 2),
]


def main() -> None:
    """Print the results tables for the eval directory given as the first argument."""
    eval_dir = Path(sys.argv[1])
    cells = load_cells(eval_dir)
    print("# Plan-Bind D4 results: LIBERO\n")
    if not cells:
        print(f"No eval cells found under {eval_dir}.")
        return
    seeds = sorted({c["seed"] for c in cells})
    print(
        f"Source: `{eval_dir}`. Training seeds {', '.join(map(str, seeds))}; success in percent, mean over "
        "seeds with the per-seed values in brackets.\n"
    )

    print("## Main comparison (latency 0, last checkpoint)\n")
    print("`All suites` gives each seed's success with its [95% Wilson interval].\n")
    rows = []
    for p in POLICIES:
        found = find(cells, **main_settings(p))
        row = [
            p,
            per_seed(found),
            *[mean(found, lambda c, s=s: c["suites"].get(s, float("nan"))) for s in SUITES],
        ]
        rows.append([*row, str(found[0]["episodes"]) if found else "-"])
    table(["Policy", "All suites", *SUITES, "Episodes"], rows)

    print("## Plan-Bind minus a control (same training seed, same eval episodes)\n")
    print(
        "Per seed: the difference in percentage points over all suites, the episodes solved only by Plan-Bind / "
        "only by the control, and the exact McNemar p on them. The `mean` row averages the per-seed "
        "differences and counts the seeds where Plan-Bind is ahead.\n"
    )
    rows = []
    for label, control_policy, control_commit, ours_commit, latency in PAIRS:
        setting = f"{round(latency * 1000 / FPS)} ms, {'naive' if ours_commit == 'none' else 'latency'}"
        diffs = []
        for ours in find(cells, policy="planbind", latency=latency, commit=ours_commit, every=CALL_EVERY):
            control = find(
                cells,
                policy=control_policy,
                latency=latency,
                commit=control_commit,
                every=CALL_EVERY,
                seed=ours["seed"],
            )
            if not control:
                continue
            result = stats.paired_difference(*paired_outcomes(ours, control[0]))
            diffs.append(result["difference"])
            rows.append(
                [
                    label,
                    setting,
                    str(ours["seed"]),
                    f"{result['difference']:+.1f}",
                    f"{result['only_a']} / {result['only_b']}",
                    stats.format_p(result["p"]),
                ]
            )
        if len(diffs) > 1:
            rows.append(
                [
                    label,
                    setting,
                    "mean",
                    f"{statistics.fmean(diffs):+.1f}",
                    f"ahead on {sum(d > 0 for d in diffs)} of {len(diffs)} seeds",
                    "-",
                ]
            )
    table(["Control", "Setting", "Seed", "Difference", "Only Plan-Bind / only control", "McNemar p"], rows)

    print("## Commit (latency 0, a call every 2 frames, success)\n")
    rows = []
    for p in ("onestep", "planbind"):
        for commit in ("latency", "none"):
            rows.append(
                [p, commit, per_seed(find(cells, policy=p, latency=0, commit=commit, every=CALL_EVERY))]
            )
    table(["Policy", "Commit", "Success"], rows)

    print("## Latency (commit latency, success)\n")
    print("bsp10 runs through the spline runtime here; its classic action queue is in the main comparison.\n")
    latencies = sorted({c["latency"] for c in cells})
    rows = []
    for p in POLICIES:
        row = [p]
        for latency in latencies:
            row.append(mean(find(cells, policy=p, latency=latency, commit="latency", every=CALL_EVERY)))
        rows.append(row)
    table(["Policy", *[f"{round(lat * 1000 / FPS)} ms" for lat in latencies]], rows)

    print("## All cells\n")
    rows = [
        [
            c["policy"],
            str(c["latency"]),
            c["commit"],
            str(c["every"]),
            str(c["seed"]),
            str(c["episodes"]),
            f"{c['success']:.1f}",
        ]
        for c in sorted(cells, key=lambda c: (c["policy"], c["latency"], c["commit"], c["every"], c["seed"]))
    ]
    table(["Policy", "Latency", "Commit", "Every", "Seed", "Episodes", "Success"], rows)


if __name__ == "__main__":
    main()
