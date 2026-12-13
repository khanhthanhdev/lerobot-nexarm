#!/usr/bin/env bash
# Summarize SWEEP-80 evaluation results from $OUT_ROOT/eval_* directories (supports any speed grid:
# 4 speeds + static, 13-speed official grid, or custom speeds).
# Pass `--save` to also write `results_summary.txt`, `results_summary.csv`, and `results_per_task.csv`
# atomically under $OUT_ROOT.
#
# Usage:
#   experiments/261202-dem-clock-sweep80/summarize.sh
#   experiments/261202-dem-clock-sweep80/summarize.sh --save
set -u
OUT_ROOT=${OUT_ROOT:-/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs}
SAVE=0
[ "${1:-}" = "--save" ] && SAVE=1
[ -d "$OUT_ROOT" ] || { echo "No outputs directory at $OUT_ROOT"; exit 1; }

python3 - "$OUT_ROOT" "$SAVE" <<'PY'
import csv
import glob
import io
import os
import sys

out_root = sys.argv[1]
save = sys.argv[2] == "1"
eval_dirs = sorted(glob.glob(os.path.join(out_root, "eval_*")))
if not eval_dirs:
    print(f"No eval_* directories found under {out_root}")
    sys.exit(0)


def speed_sort_key(v: str) -> tuple[int, float, str]:
    if v == "static":
        return (1, 0.0, v)
    try:
        return (0, float(v), v)
    except ValueError:
        return (2, 0.0, v)


buf = io.StringIO()
summary_rows = []
task_rows = []
all_speeds: set[str] = set()
parsed_evals = []

for d in eval_dirs:
    name = os.path.basename(d)
    logs = sorted(p for p in glob.glob(os.path.join(d, "*.log")) if not p.endswith("server.log"))
    tasks = sorted({os.path.basename(p).rsplit("_", 1)[0] for p in logs})
    speeds = sorted({os.path.basename(p)[:-4].rsplit("_", 1)[1] for p in logs}, key=speed_sort_key)
    all_speeds.update(speeds)
    by_speed = {v: [0, 0] for v in speeds}
    done_cells = 0
    buf.write(f"== {name} ({len(tasks)} tasks, speeds: {', '.join(speeds)})\n")
    buf.write(f"  {'Task':<24s}" + "".join(f" {v:>6s}" for v in speeds) + "\n")
    for t in tasks:
        row = []
        for v in speeds:
            f = os.path.join(d, f"{t}_{v}.log")
            if os.path.isfile(f):
                txt = open(f).read()
                if "exec=" in txt:
                    n = txt.count('"success": true')
                    ep = txt.count("episode: {")
                    by_speed[v][0] += n
                    by_speed[v][1] += ep
                    done_cells += 1
                    row.append(f"{n:6d}")
                    task_rows.append([name, t, v, n, ep, round(100.0 * n / ep, 2) if ep else ""])
                    continue
            row.append(f"{'-':>6s}")
        buf.write(f"  {t:<24s}" + "".join(f" {c}" for c in row) + "\n")

    mov_speeds = [v for v in speeds if v != "static"]
    mov_ok = sum(by_speed[v][0] for v in mov_speeds)
    mov_tot = sum(by_speed[v][1] for v in mov_speeds)
    st_ok, st_tot = by_speed.get("static", [0, 0])
    mov_pct = (100.0 * mov_ok / mov_tot) if mov_tot else 0.0
    st_pct = (100.0 * st_ok / st_tot) if st_tot else 0.0
    spd_map = {
        v: round(100.0 * by_speed[v][0] / by_speed[v][1], 2) if by_speed[v][1] else ""
        for v in speeds
    }
    spd_str = " ".join(f"{v}={spd_map[v]:.1f}%" if spd_map[v] != "" else f"{v}=-" for v in mov_speeds)
    buf.write(
        f"  cells={done_cells}  moving={mov_ok}/{mov_tot} ({mov_pct:.1f}%)  "
        f"static={st_ok}/{st_tot} ({st_pct:.1f}%)  [{spd_str}]\n\n"
    )
    parsed_evals.append((name, done_cells, mov_ok, mov_tot, round(mov_pct, 2), st_ok, st_tot, round(st_pct, 2), spd_map))

ordered_speeds = sorted(all_speeds, key=speed_sort_key)
for name, done_cells, mov_ok, mov_tot, mov_pct, st_ok, st_tot, st_pct, spd_map in parsed_evals:
    summary_rows.append(
        [name, done_cells, mov_ok, mov_tot, mov_pct, st_ok, st_tot, st_pct]
        + [spd_map.get(v, "") for v in ordered_speeds]
    )

text = buf.getvalue()
print(text, end="")

if save:
    pid = os.getpid()
    txt_tmp = os.path.join(out_root, f".results_summary.txt.{pid}")
    with open(txt_tmp, "w") as fh:
        fh.write(text)
    os.replace(txt_tmp, os.path.join(out_root, "results_summary.txt"))

    csv_tmp = os.path.join(out_root, f".results_summary.csv.{pid}")
    with open(csv_tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "eval_name",
                "cells_done",
                "moving_ok",
                "moving_total",
                "moving_pct",
                "static_ok",
                "static_total",
                "static_pct",
                *[f"speed_{v}_pct" for v in ordered_speeds],
            ]
        )
        w.writerows(summary_rows)
    os.replace(csv_tmp, os.path.join(out_root, "results_summary.csv"))

    task_tmp = os.path.join(out_root, f".results_per_task.csv.{pid}")
    with open(task_tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["eval_name", "task", "speed", "ok", "episodes", "success_pct"])
        w.writerows(task_rows)
    os.replace(task_tmp, os.path.join(out_root, "results_per_task.csv"))
PY
