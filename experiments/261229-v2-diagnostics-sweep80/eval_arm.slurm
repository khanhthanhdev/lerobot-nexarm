#!/usr/bin/env bash
# Zero-retrain diagnostic eval arm for Clock-DEM v2 / DEM e0 on SWEEP-Bench (subset=20).
# Sized at 1 GPU / 4 CPU / 24 GB RAM (2 workers) so a training job and an eval job run concurrently.
#
#SBATCH --job-name=v2-diag
#SBATCH --partition=rtx5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=experiments/261229-v2-diagnostics-sweep80/outputs/slurm_%x_%j.out

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO_ROOT"

EXP_DIR="$REPO_ROOT/experiments/261229-v2-diagnostics-sweep80"
SWEEP="${SWEEP:-$HOME/liteva-sweep-bench/third_party/SWEEP-Bench}"
EVAL_WORKER="$EXP_DIR/eval_worker.py"

ARM="${ARM:?Set ARM name}"
CKPT="${CKPT:-$REPO_ROOT/experiments/261216-dem-mot-sweep80/outputs/ckpt/v2_unclamped_mse_200000}"
MODE="${MODE:-speeds}"                  # speeds | accel | static
SUBSET="${SUBSET:-20}"                  # 20 | 40
LIVE="${LIVE:-0}"                       # 1 = --live-belt-speed
EXEC_MODE="${EXEC_MODE:-sync}"          # sync | concurrent-laas
INFER_LATENCY="${INFER_LATENCY:-}"      # e.g. 0.10 (L=2) | 0.20 (L=4)
N_ACTIONS="${N_ACTIONS:-8}"             # 8 | 16 | 2
CLOCK_OVERRIDE="${CLOCK_OVERRIDE:-none}"
CLOCK_SCALE="${CLOCK_SCALE:-1.0}"
INFERENCE_NOISE="${INFERENCE_NOISE:-random}"
SPEED_OVERRIDE="${SPEED_OVERRIDE:-}"
SPEED_OFFSET="${SPEED_OFFSET:-0.0}"
SPEEDS_OVERRIDE="${SPEEDS_OVERRIDE:-}"  # e.g. "0.20 0.30" for half-run speed error sweeps
NUM_EPISODES="${NUM_EPISODES:-20}"
SEED="${SEED:-1000}"
WORKERS="${WORKERS:-2}"

OUT_DIR="$EXP_DIR/outputs/$ARM"
STATUS="$OUT_DIR/status.txt"
mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR"/*.lock "$OUT_DIR/server.log"

export SWEEP="$SWEEP"
export SWEEP_ALLOW_PARTIAL_OBJECT_CACHE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

echo "Job ${SLURM_JOB_ID:-local} arm=$ARM mode=$MODE exec=$EXEC_MODE lat=${INFER_LATENCY:-0} live=$LIVE n_act=$N_ACTIONS clk=$CLOCK_OVERRIDE(x$CLOCK_SCALE) noise=$INFERENCE_NOISE spd_off=$SPEED_OFFSET on $(hostname) at $(date -Iseconds)"
echo "CKPT=$CKPT"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

if [ -n "$SPEEDS_OVERRIDE" ]; then
  read -r -a SPEEDS <<< "$SPEEDS_OVERRIDE"
  SPECS=("${SPEEDS[@]}")
elif [ "$MODE" = "accel" ]; then
  SPECS=("0.25:+0.04" "0.25:-0.04" "0.30:+0.07" "0.30:-0.07")
elif [ "$MODE" = "static" ]; then
  SPECS=("static")
else
  SPECS=("0.10" "0.20" "0.30" "0.40")
fi

"$SWEEP/.venv/bin/python" - "$OUT_DIR/manifest.json" "$MODE" "$SUBSET" "$OUT_DIR" "$SWEEP/data/task_subsets.json" "${SPECS[@]}" <<'PY'
import json, sys
out, mode, subset, d, subsets_path = sys.argv[1:6]
specs = sys.argv[6:]
tasks = json.load(open(subsets_path))[subset]
items = []
for task in tasks:
    short = task.removeprefix("Conveyor").removesuffix("-v0")
    for spec in specs:
        if spec == "static":
            t_id = f"Static{short}-v0"
            v, a, tag = 0.0, None, "static"
        elif ":" in spec:
            t_id = task
            v, a = spec.split(":", 1)
            v, a, tag = float(v), float(a), f"{v}a{a}"
        else:
            t_id = task
            v, a, tag = float(spec), None, spec
        cell = f"{short}_{tag}"
        items.append({
            "task_id": t_id,
            "speed": v,
            "accel": a,
            "spec": spec,
            "cell": cell,
            "log_path": f"{d}/{cell}.log",
        })
json.dump(items, open(out, "w"), indent=2)
print(f"Wrote {len(items)} eval cells ({len(tasks)} tasks x {len(specs)} specs) -> {out}", flush=True)
PY

PORT=$((8600 + (${SLURM_JOB_ID:-0} % 100) * 5))
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; }
trap cleanup EXIT

CLOCK_OVERRIDE="$CLOCK_OVERRIDE" CLOCK_SCALE="$CLOCK_SCALE" INFERENCE_NOISE="$INFERENCE_NOISE" \
  SPEED_OVERRIDE="$SPEED_OVERRIDE" SPEED_OFFSET="$SPEED_OFFSET" \
  "$REPO_ROOT/.venv/bin/python" "$EXP_DIR/serve_v2_diag.py" "$CKPT" "$PORT" "$N_ACTIONS" \
  > "$OUT_DIR/server.log" 2>&1 &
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
[ -n "$INFER_LATENCY" ] && EXTRA+=(--inference-latency "$INFER_LATENCY")

cd "$SWEEP"
WPIDS=()
for w in $(seq 0 $((WORKERS - 1))); do
  .venv/bin/python "$EVAL_WORKER" --manifest "$OUT_DIR/manifest.json" --port "$PORT" \
    --exec-mode "$EXEC_MODE" "${EXTRA[@]}" --num-episodes "$NUM_EPISODES" --seed "$SEED" \
    --background-pool outputs/sweep/bg_rc_rcasa.json --status-file "$STATUS" \
    --arm-name "$ARM" --worker-id "$w" > "$OUT_DIR/worker_$w.log" 2>&1 &
  WPIDS+=("$!")
done
PIDS+=("${WPIDS[@]}")
for p in "${WPIDS[@]}"; do wait "$p"; done

"$REPO_ROOT/.venv/bin/python" - "$OUT_DIR/manifest.json" "$OUT_DIR/summary.txt" "$ARM" <<'PY'
import json, re, sys
from collections import defaultdict
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
arm = sys.argv[3]
by_spec = defaultdict(list)
all_r = []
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
    all_r.append(r)

lines = [f"=== {arm} ({len(all_r)}/{len(manifest)} cells, missing={missing}) ==="]
for spec, vals in by_spec.items():
    lines.append(f"  spec={spec:10s}  n={len(vals):2d}  mean={100 * sum(vals) / len(vals):6.2f}%")
if all_r:
    lines.append(f"  OVERALL          n={len(all_r):2d}  mean={100 * sum(all_r) / len(all_r):6.2f}%")
text = "\n".join(lines) + "\n"
Path(sys.argv[2]).write_text(text)
print(text, flush=True)
PY
echo "exit 0"
