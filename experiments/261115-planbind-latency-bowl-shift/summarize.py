"""Phase 0 results tables from the eval cells of run_grid.sh.

usage: uv run python experiments/261115-planbind-latency-bowl-shift/summarize.py <grid dir> > results.md

A cell is ``L<latency>_<commit>_S<shift m>``. Every cell runs the same seeded episodes (eval seed 1000000),
so "vs L0" pairs episode by episode: "+a/-b" counts the episodes only this cell / only L0 solved, and p is
the exact McNemar test (D1's ``episode_stats.py``). Also writes ``<grid dir>/summary.json`` for the plot.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

_STATS = Path(__file__).resolve().parents[1] / "261027-plan-bind-two-step" / "episode_stats.py"
_spec = importlib.util.spec_from_file_location("episode_stats", _STATS)
assert _spec is not None and _spec.loader is not None
stats = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stats)

CELL = re.compile(r"^L(?P<latency>\d+)_(?P<commit>latency|none)_S(?P<shift>[\d.]+)$")
STAGES = ["picked_middle", "nested_middle", "released_middle", "picked_top", "nested_top", "released_top"]


def load(grid: Path) -> dict[tuple[int, str, float], dict]:
    """Every cell under `grid` by (latency, commit, shift)."""
    cells = {}
    for info_path in sorted(grid.glob("*/eval_info.json")):
        m = CELL.match(info_path.parent.name)
        if not m:
            continue
        info = json.loads(info_path.read_text(encoding="utf-8"))
        episodes = info["per_task"][0]["metrics"]["stages"]
        successes = stats.episode_successes(info)
        timing_path = info_path.parent / "inference_ms.json"
        wall_path = info_path.parent / "wall_s"
        cells[int(m["latency"]), m["commit"], float(m["shift"])] = {
            "name": info_path.parent.name,
            "successes": successes,
            "shifted": [bool(e.get("bowl_shifted", False)) for e in episodes],
            "stages": {s: 100 * sum(e[s] for e in episodes) / len(episodes) for s in STAGES},
            "timing": json.loads(timing_path.read_text()) if timing_path.exists() else None,
            "wall_s": int(wall_path.read_text()) if wall_path.exists() else None,
        }
    return cells


def rate(wins: int, n: int) -> str:
    """A success rate in percent with its 95% Wilson interval."""
    if n == 0:
        return "-"
    lo, hi = stats.wilson(wins, n)
    return f"{100 * wins / n:.0f} ({max(lo, 0):.0f}-{hi:.0f})"


def main() -> None:
    """Print the results tables and write summary.json."""
    grid = Path(sys.argv[1])
    cells = load(grid)
    # L=0 is the same run for both commit rules.
    get = lambda latency, commit, shift: cells.get((latency, "latency" if latency == 0 else commit, shift))  # noqa: E731
    shifts = sorted({k[2] for k in cells})
    latencies = sorted({k[0] for k in cells})
    print("# Phase 0 results\n")
    print(
        f"Source: `{grid}`. Success in percent with 95% Wilson interval; same seeded episodes in every cell.\n"
    )

    print("## Success vs latency\n")
    header = ["Shift (cm)", "Commit"] + [
        f"L={latency} ({round(latency * 1000 / 30)} ms)" for latency in latencies
    ]
    rows = []
    for shift in shifts:
        for commit in ("latency", "none"):
            row = [f"{shift * 100:g}", commit]
            for latency in latencies:
                c = get(latency, commit, shift)
                row.append("-" if c is None else rate(sum(c["successes"]), len(c["successes"])))
            rows.append(row)
    _table(header, rows)

    print("## Every cell\n")
    print(
        "Shifted: episodes where the bottom bowl actually moved (`info['bowl_shifted']`). Inference: one policy "
        "call (encoders, Plan/Bind, projection) with CUDA synchronized, first call (warm-up) left out; four "
        "eval processes shared the GPU, so it is slower than an idle GPU. Wall: the cell's run time.\n"
    )
    header = [
        "Cell",
        "n",
        "Success (95% CI)",
        "vs L0 (paired)",
        "Shifted %",
        "Success if shifted [n]",
        "Success if not shifted [n]",
    ]
    header += [s.replace("_", " ") for s in STAGES] + ["Inference mean / p50 ms", "Wall (min)"]
    rows = []
    summary = []
    for key in sorted(cells, key=lambda k: (k[2], k[1], k[0])):
        latency, commit, shift = key
        c = cells[key]
        succ, shifted = c["successes"], c["shifted"]
        n = len(succ)
        base = get(0, commit, shift)
        if latency == 0 or base is None:
            vs = "-"
        else:
            d = stats.paired_difference(succ, base["successes"])
            vs = f"{d['difference']:+.0f} (+{d['only_a']}/-{d['only_b']}, p {stats.format_p(d['p'])})"
        on = [s for s, sh in zip(succ, shifted, strict=True) if sh]
        off = [s for s, sh in zip(succ, shifted, strict=True) if not sh]
        t = c["timing"]
        rows.append(
            [
                c["name"],
                str(n),
                rate(sum(succ), n),
                vs,
                f"{100 * len(on) / n:.0f}",
                f"{rate(sum(on), len(on))} [{len(on)}]",
                f"{rate(sum(off), len(off))} [{len(off)}]",
                *[f"{c['stages'][s]:.0f}" for s in STAGES],
                "-" if t is None else f"{t['mean_ms_excl_first']:.1f} / {t['p50_ms']:.1f}",
                "-" if c["wall_s"] is None else f"{c['wall_s'] / 60:.1f}",
            ]
        )
        lo, hi = stats.wilson(sum(succ), n)
        summary.append(
            {
                "latency": latency,
                "commit": commit,
                "shift_m": shift,
                "n": n,
                "success": 100 * sum(succ) / n,
                "ci95": [lo, hi],
                "shifted_pct": 100 * len(on) / n,
                "success_shifted": 100 * sum(on) / len(on) if on else None,
                "n_shifted": len(on),
                **{f"pc_{s}": v for s, v in c["stages"].items()},
                "inference_mean_ms": None if t is None else t["mean_ms_excl_first"],
                "wall_s": c["wall_s"],
            }
        )
    _table(header, rows)
    (grid / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _table(header: list[str], rows: list[list[str]]) -> None:
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(row) + " |")
    print()


if __name__ == "__main__":
    main()
