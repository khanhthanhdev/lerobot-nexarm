#!/usr/bin/env bash
# Lock-stealing multi-GPU lane for full 80-task x 13-speed (1,040 cells) SWEEP-Bench evaluation.
# Multiple lanes (e.g. Lane 0: 1 GPU, 4 CPU, 25G, 3 workers + Lane 1: 1 GPU, 4 CPU, 23G, 2 workers)
# share one immutable manifest.json and steal cells via atomic *.lock files without waiting for all
# GPUs to become free simultaneously.
#
#SBATCH --job-name=belt-g13
#SBATCH --partition=rtx5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=25G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/261228-belt-ode-sweep80/outputs/slurm_g13_%j.out

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO_ROOT"

EXP_DIR="$REPO_ROOT/experiments/261228-belt-ode-sweep80"
SWEEP="${SWEEP:-$HOME/liteva-sweep-bench/third_party/SWEEP-Bench}"
EVAL_WORKER="$REPO_ROOT/experiments/261216-dem-mot-sweep80/outputs/wt_clock/experiments/261202-dem-clock-sweep80/eval_worker.py"
CKPT="${CKPT:-$EXP_DIR/outputs/train_belt_ode_all_s1000/checkpoints/200000/pretrained_model_ema}"
ARM="${ARM:-belt_ode_200k_g13}"
LANE="${LANE:-0}"
WORKERS="${WORKERS:-3}"
NUM_EPISODES="${NUM_EPISODES:-20}"
SEED="${SEED:-1000}"
LIVE="${LIVE:-1}"
LIVE_ODE="${LIVE_ODE:-1}"
SEED_DIR="${SEED_DIR:-$EXP_DIR/outputs/eval/belt_ode_200k_sub20}"

OUT_DIR="$EXP_DIR/outputs/eval/$ARM"
STATUS="$OUT_DIR/status.txt"
MANIFEST="$OUT_DIR/manifest.json"
mkdir -p "$OUT_DIR"

export PYTHONPATH="$EXP_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export SWEEP="$SWEEP"
export SWEEP_ALLOW_PARTIAL_OBJECT_CACHE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

echo "Job ${SLURM_JOB_ID:-local} $ARM lane=$LANE workers=$WORKERS live=$LIVE live_ode=$LIVE_ODE on $(hostname) at $(date -Iseconds)"
echo "CKPT=$CKPT"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

if [ ! -f "$MANIFEST" ]; then
  echo "Manifest missing: $MANIFEST" >&2
  exit 1
fi

# Lane 0 optionally imports already-completed matching speed cells from sub20 (atomic, no overwrite).
if [ "$LANE" = "0" ] && [ -d "$SEED_DIR" ]; then
  "$REPO_ROOT/.venv/bin/python" - "$MANIFEST" "$SEED_DIR" <<'PY'
import json, os, shutil, sys
from pathlib import Path
manifest = json.loads(Path(sys.argv[1]).read_text())
seed_dir = Path(sys.argv[2])
copied = 0
for item in manifest:
    dst = Path(item["log_path"])
    if dst.is_file():
        continue
    src = seed_dir / dst.name
    if src.is_file() and "exec=" in src.read_text(errors="ignore"):
        tmp = Path(f"{dst}.seed.{os.getpid()}")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        copied += 1
if copied:
    print(f"Reused {copied} completed matching cells from {seed_dir}", flush=True)
PY
fi

PORT=$((8500 + LANE * 50 + (${SLURM_JOB_ID:-0} % 40)))
SERVER_LOG="$OUT_DIR/server_lane${LANE}_j${SLURM_JOB_ID:-0}.log"
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; }
trap cleanup EXIT

LIVE_ODE="$LIVE_ODE" "$REPO_ROOT/.venv/bin/python" "$EXP_DIR/serve_belt_ode.py" "$CKPT" "$PORT" 8 \
  > "$SERVER_LOG" 2>&1 &
SERVER=$!
PIDS+=("$SERVER")
for _ in $(seq 1 100); do
  grep -q "serving " "$SERVER_LOG" 2>/dev/null && break
  kill -0 "$SERVER" 2>/dev/null || { echo "server died; see $SERVER_LOG" >&2; cat "$SERVER_LOG" >&2; exit 1; }
  sleep 3
done
grep -q "serving " "$SERVER_LOG" || { echo "server startup timeout" >&2; exit 1; }
echo "Lane $LANE server ready on :$PORT"

EXTRA=()
[ "$LIVE" = "1" ] && EXTRA+=(--live-belt-speed)

cd "$SWEEP"
WPIDS=()
for w in $(seq 0 $((WORKERS - 1))); do
  .venv/bin/python "$EVAL_WORKER" --manifest "$MANIFEST" --port "$PORT" \
    --exec-mode sync "${EXTRA[@]}" --num-episodes "$NUM_EPISODES" --seed "$SEED" \
    --background-pool outputs/sweep/bg_rc_rcasa.json --status-file "$STATUS" \
    --arm-name "${ARM}_L${LANE}" --worker-id "$w" > "$OUT_DIR/worker_lane${LANE}_w${w}_j${SLURM_JOB_ID:-0}.log" 2>&1 &
  WPIDS+=("$!")
done
PIDS+=("${WPIDS[@]}")
for p in "${WPIDS[@]}"; do wait "$p"; done

# Write up-to-date summary atomically
"$REPO_ROOT/.venv/bin/python" - "$MANIFEST" "$OUT_DIR/summary.txt" <<'PY'
import json, os, re, sys
from collections import defaultdict
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
by_spec = defaultdict(list)
all_rates = []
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
    all_rates.append(r)

lines = [f"=== Belt-ODE 80x13 Eval Summary ({len(all_rates)}/{len(manifest)} cells, missing={missing}) ==="]
for spec in sorted(by_spec, key=float):
    vals = by_spec[spec]
    lines.append(f"  v={float(spec):.3f}  n={len(vals):2d}/80  mean={100 * sum(vals) / len(vals):6.2f}%")
if all_rates:
    lines.append(f"  OVERALL  n={len(all_rates):4d}/{len(manifest)}  mean={100 * sum(all_rates) / len(all_rates):6.2f}%")
text = "\n".join(lines) + "\n"
dst = Path(sys.argv[2])
tmp = Path(f"{dst}.tmp.{os.getpid()}")
tmp.write_text(text)
os.replace(tmp, dst)
print(text, flush=True)
PY
echo "Lane $LANE finished; exit 0"
