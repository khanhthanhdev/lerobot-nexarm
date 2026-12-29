#!/usr/bin/env bash
# Evaluate a Belt-ODE checkpoint on SWEEP-Bench (speeds / accel / speeds_and_accel / g13).
#
# Examples:
#   # Subset=20 speeds (0.10..0.40) + --accel in one server session (0 extra disk copy):
#   sbatch --export=ALL,CKPT=...,MODE=speeds_and_accel,SUBSET=20,LIVE=1 experiments/261228-belt-ode-sweep80/eval.slurm
#
#   # Full 80-task official 13-speed grid (g13):
#   sbatch --export=ALL,CKPT=...,MODE=g13,SUBSET=80,LIVE=1 experiments/261228-belt-ode-sweep80/eval.slurm
#
#SBATCH --job-name=belt-ode-eval
#SBATCH --partition=rtx5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=36G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/261228-belt-ode-sweep80/outputs/slurm_eval_%j.out

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO_ROOT"

EXP_DIR="$REPO_ROOT/experiments/261228-belt-ode-sweep80"
SWEEP="${SWEEP:-$HOME/liteva-sweep-bench/third_party/SWEEP-Bench}"
EVAL_WORKER="$REPO_ROOT/experiments/261216-dem-mot-sweep80/outputs/wt_clock/experiments/261202-dem-clock-sweep80/eval_worker.py"
CKPT="${CKPT:?Set CKPT to a pretrained_model_ema directory}"
MODE="${MODE:-speeds_and_accel}"  # speeds | accel | speeds_and_accel | g13
SUBSET="${SUBSET:-20}"            # 20 | 40 | 80
LIVE="${LIVE:-1}"                 # 1 = send live belt_speed every step (essential for --accel)
LIVE_ODE="${LIVE_ODE:-1}"         # 1 = 20 Hz step-by-step ODE executor, 0 = open-loop chunk
NUM_EPISODES="${NUM_EPISODES:-20}"
SEED="${SEED:-1000}"
WORKERS="${WORKERS:-3}"
ARM="${ARM:-belt_ode_${MODE}_sub${SUBSET}_live${LIVE}}"

OUT_DIR="$EXP_DIR/outputs/eval/$ARM"
STATUS="$OUT_DIR/status.txt"
mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR"/*.lock "$OUT_DIR/server.log"

export PYTHONPATH="$EXP_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export SWEEP="$SWEEP"
export SWEEP_ALLOW_PARTIAL_OBJECT_CACHE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

echo "Job ${SLURM_JOB_ID:-local} eval $ARM (mode=$MODE subset=$SUBSET live=$LIVE live_ode=$LIVE_ODE) on $(hostname) at $(date -Iseconds)"
echo "CKPT=$CKPT"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

if [ "$MODE" = "accel" ]; then
  SPECS=("0.25:+0.04" "0.25:-0.04" "0.30:+0.07" "0.30:-0.07")
elif [ "$MODE" = "speeds_and_accel" ]; then
  SPECS=("0.10" "0.20" "0.30" "0.40" "0.25:+0.04" "0.25:-0.04" "0.30:+0.07" "0.30:-0.07")
elif [ "$MODE" = "g13" ]; then
  SPECS=("0.10" "0.125" "0.15" "0.175" "0.20" "0.225" "0.25" "0.275" "0.30" "0.325" "0.35" "0.375" "0.40")
else
  SPECS=("0.10" "0.20" "0.30" "0.40")
fi

"$SWEEP/.venv/bin/python" - "$OUT_DIR/manifest.json" "$SUBSET" "$OUT_DIR" "$SWEEP/data/task_subsets.json" "${SPECS[@]}" <<'PY'
import json, sys
out, subset, d, subsets_path = sys.argv[1:5]
specs = sys.argv[5:]
subsets = json.load(open(subsets_path))
if subset in subsets:
    tasks = subsets[subset]
elif subset == "80":
    from sweep_bench.tasks.registry import all_tasks
    tasks = sorted(str(getattr(t, "id", t)) for t in all_tasks() if str(getattr(t, "id", t)).startswith("Conveyor"))
else:
    raise SystemExit(f"Unknown SUBSET={subset}")
items = []
for task in tasks:
    short = task.removeprefix("Conveyor").removesuffix("-v0")
    for spec in specs:
        if ":" in spec:
            v, a = spec.split(":", 1)
            tag = f"{v}a{a}"
        else:
            v, a = spec, None
            tag = v
        cell = f"{short}_{tag}"
        items.append({
            "task_id": task,
            "speed": float(v),
            "accel": float(a) if a is not None else None,
            "spec": spec,
            "cell": cell,
            "log_path": f"{d}/{cell}.log",
        })
json.dump(items, open(out, "w"), indent=2)
print(f"Wrote {len(items)} eval cells ({len(tasks)} tasks x {len(specs)} specs) -> {out}", flush=True)
PY

PORT=$((8400 + (${SLURM_JOB_ID:-0} % 100) * 10))
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; }
trap cleanup EXIT

LIVE_ODE="$LIVE_ODE" "$REPO_ROOT/.venv/bin/python" "$EXP_DIR/serve_belt_ode.py" "$CKPT" "$PORT" 8 \
  >> "$OUT_DIR/server.log" 2>&1 &
SERVER=$!
PIDS+=("$SERVER")
for _ in $(seq 1 100); do
  grep -q "serving " "$OUT_DIR/server.log" 2>/dev/null && break
  kill -0 "$SERVER" 2>/dev/null || { echo "server died; see $OUT_DIR/server.log" >&2; cat "$OUT_DIR/server.log" >&2; exit 1; }
  sleep 3
done
grep -q "serving " "$OUT_DIR/server.log" || { echo "server startup timeout" >&2; exit 1; }
echo "Server ready on :$PORT"

EXTRA=()
[ "$LIVE" = "1" ] && EXTRA+=(--live-belt-speed)

cd "$SWEEP"
WPIDS=()
for w in $(seq 0 $((WORKERS - 1))); do
  .venv/bin/python "$EVAL_WORKER" --manifest "$OUT_DIR/manifest.json" --port "$PORT" \
    --exec-mode sync "${EXTRA[@]}" --num-episodes "$NUM_EPISODES" --seed "$SEED" \
    --background-pool outputs/sweep/bg_rc_rcasa.json --status-file "$STATUS" \
    --arm-name "$ARM" --worker-id "$w" >> "$OUT_DIR/worker_$w.log" 2>&1 &
  WPIDS+=("$!")
done
PIDS+=("${WPIDS[@]}")
for p in "${WPIDS[@]}"; do wait "$p"; done

# Summarize per-spec and overall success rates
"$REPO_ROOT/.venv/bin/python" - "$OUT_DIR/manifest.json" "$OUT_DIR/summary.txt" <<'PY'
import json, re, sys
from collections import defaultdict
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
by_spec = defaultdict(list)
const_rates, accel_rates = [], []
missing = 0
for item in manifest:
    p = Path(item["log_path"])
    if not p.is_file():
        missing += 1
        continue
    m = re.search(r"success_rate:\s*([0-9.]+)", p.read_text(errors="ignore"))
    if not m:
        missing += 1
        continue
    r = float(m.group(1))
    by_spec[item["spec"]].append(r)
    if item["accel"] is None:
        const_rates.append(r)
    else:
        accel_rates.append(r)

lines = [f"=== Eval Summary ({len(manifest) - missing}/{len(manifest)} cells, missing={missing}) ==="]
for spec, vals in by_spec.items():
    lines.append(f"  spec={spec:10s}  n={len(vals):3d}  mean={100 * sum(vals) / len(vals):6.2f}%")
if const_rates:
    lines.append(f"  CONST SPEEDS    n={len(const_rates):3d}  mean={100 * sum(const_rates) / len(const_rates):6.2f}%")
if accel_rates:
    lines.append(f"  ACCEL           n={len(accel_rates):3d}  mean={100 * sum(accel_rates) / len(accel_rates):6.2f}%")
text = "\n".join(lines) + "\n"
Path(sys.argv[2]).write_text(text)
print(text, flush=True)
PY
echo "exit 0"
