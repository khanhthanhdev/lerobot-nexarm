#!/usr/bin/env bash
# Ablate 0-retrain latency-aware pre-dispatch for PhaseLock-DEM (v31_stage2) on subset=20
# under L=4 (0.20s) and --accel + L=4 using 3 parallel eval_worker.py workers + serve_policy_multi.py.
#
# Usage:
#   WORKERS=3 experiments/261202-dem-clock-sweep80/stress_test_predispatch.sh <lat4|accel_lat4> [GPU] [CPUS]
set -u

SUITE="${1:-lat4}"
GPU="${2:-0}"
CPUS="${3:-0-3}"
WORKERS="${WORKERS:-3}"
SAVE_TIMING="${SAVE_TIMING:-0}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SWEEP="${SWEEP:-$HOME/code/SWEEP-Bench}"
OUT_ROOT="${OUT_ROOT:-/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs}"
STRESS_ROOT="${STRESS_ROOT:-$OUT_ROOT/stress_test_v2_vs_v31}"
V31_CKPT="${V31_CKPT:-$OUT_ROOT/train_v31_stage2_new100m_s1000/checkpoints/050000/pretrained_model_ema}"
BG_POOL="${BG_POOL:-outputs/sweep/bg_rc_rcasa.json}"
NUM_EPISODES="${NUM_EPISODES:-20}"
SEED="${SEED:-1000}"
STATUS="$STRESS_ROOT/predispatch_${SUITE}.status"

if [ ! -f "$V31_CKPT/model.safetensors" ]; then
  echo "Missing V31 checkpoint at $V31_CKPT/model.safetensors" >&2
  exit 1
fi

mkdir -p "$STRESS_ROOT"

mapfile -t TASKS < <(python3 -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["20"]))' "$SWEEP/data/task_subsets.json")
if [ "${#TASKS[@]}" -ne 20 ]; then
  echo "Expected 20 tasks from $SWEEP/data/task_subsets.json, got ${#TASKS[@]}" >&2
  exit 1
fi

# 10-port stride per Slurm job guarantees zero port collision when two suites run concurrently.
BASE_PORT=$((8300 + (${SLURM_JOB_ID:-0} % 100) * 10))
ARM_IDX=0

SERVER_PID=""
WORKER_PIDS=()
cleanup() {
  local pid
  for pid in ${WORKER_PIDS[@]+"${WORKER_PIDS[@]}"}; do
    kill "$pid" 2>/dev/null || true
  done
  for pid in ${WORKER_PIDS[@]+"${WORKER_PIDS[@]}"}; do
    wait "$pid" 2>/dev/null || true
  done
  WORKER_PIDS=()
  if [ -n "$SERVER_PID" ]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
}
trap cleanup EXIT

run_arm() {
  local name="$1"
  local min_steps="$2"
  local mode_spec="$3"

  local -a specs
  if [ "$mode_spec" = "accel" ]; then
    specs=("0.25:+0.04" "0.25:-0.04" "0.30:+0.07" "0.30:-0.07")
  elif [ "$mode_spec" = "speeds" ]; then
    specs=("0.10" "0.20" "0.30" "0.40")
  else
    echo "Unknown mode_spec=$mode_spec for $name" >&2
    return 2
  fi

  local eval_dir="$STRESS_ROOT/$name"
  mkdir -p "$eval_dir"

  local expected=$((${#TASKS[@]} * ${#specs[@]}))
  local done_cnt=0
  local task_id spec short v a tag
  for task_id in "${TASKS[@]}"; do
    short="${task_id#Conveyor}"
    short="${short%-v0}"
    for spec in "${specs[@]}"; do
      if [ "$mode_spec" = "accel" ]; then
        v="${spec%%:*}"
        a="${spec#*:}"
        tag="${v}a${a}"
      else
        tag="$spec"
      fi
      if [ -f "$eval_dir/${short}_${tag}.log" ] && grep -q "exec=" "$eval_dir/${short}_${tag}.log"; then
        done_cnt=$((done_cnt + 1))
      fi
    done
  done
  if [ "$done_cnt" -eq "$expected" ]; then
    echo "$(date -u) $name already complete ($done_cnt/$expected); skipping" >> "$STATUS"
    return 0
  fi

  rm -f "$eval_dir"/*.lock

  python3 - "$eval_dir/manifest.json" "$mode_spec" "$eval_dir" "$SWEEP/data/task_subsets.json" "${specs[@]}" <<'PY'
import json
import sys
from pathlib import Path

out_path, mode_spec, eval_dir, subsets_path = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
specs = sys.argv[5:]
tasks = json.load(open(subsets_path))["20"]
items = []
for task_id in tasks:
    short = task_id.removeprefix("Conveyor").removesuffix("-v0")
    for spec in specs:
        if mode_spec == "accel":
            v_str, a_str = spec.split(":", 1)
            tag = f"{v_str}a{a_str}"
            accel_val = float(a_str)
        else:
            v_str = spec
            tag = spec
            accel_val = None
        cell = f"{short}_{tag}"
        items.append(
            {
                "task_id": task_id,
                "speed": float(v_str),
                "accel": accel_val,
                "cell": cell,
                "log_path": f"{eval_dir}/{cell}.log",
            }
        )
Path(out_path).write_text(json.dumps(items, indent=2))
PY

  local port=$((BASE_PORT + ARM_IDX))
  ARM_IDX=$((ARM_IDX + 1))

  local prev_serving=0
  if [ -f "$eval_dir/server.log" ]; then
    prev_serving=$(grep -c "serving " "$eval_dir/server.log" || true)
  fi

  local timing_val=""
  if [ "$SAVE_TIMING" = "1" ]; then
    timing_val="$eval_dir/timing.txt"
  fi

  local free_mb
  free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | head -n 1 | tr -d '[:space:]')
  if [[ "$free_mb" =~ ^[0-9]+$ ]] && [ "$free_mb" -lt 12000 ]; then
    echo "$(date -u) $name ABORT: GPU=$GPU has only ${free_mb} MiB free VRAM (need >=12000 MiB)" | tee -a "$STATUS" >&2
    return 1
  fi

  cd "$REPO_ROOT" || return 1
  echo "$(date -u) starting $name on GPU=$GPU CPUs=$CPUS workers=$WORKERS port=$port min_steps=$min_steps mode=$mode_spec" >> "$STATUS"
  PHASE_LOCK=1 LATENCY_STEPS=4 LATENCY_PREDISPATCH=1 MIN_STEPS="$min_steps" TIMING="$timing_val" \
    CUDA_VISIBLE_DEVICES="$GPU" taskset -c "$CPUS" \
    ~/.local/bin/uv run --no-sync --with msgpack --with websockets \
    python experiments/261202-dem-clock-sweep80/serve_policy_multi.py "$V31_CKPT" "$port" 16 \
    >> "$eval_dir/server.log" 2>&1 &
  SERVER_PID=$!

  local ready=0
  for _ in $(seq 1 60); do
    local cur_serving=0
    if [ -f "$eval_dir/server.log" ]; then
      cur_serving=$(grep -c "serving " "$eval_dir/server.log" || true)
    fi
    if [ "$cur_serving" -gt "$prev_serving" ]; then
      ready=1
      break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "$(date -u) $name server died during startup" >> "$STATUS"
      SERVER_PID=""
      return 1
    fi
    sleep 3
  done

  if [ "$ready" -ne 1 ]; then
    echo "$(date -u) $name server startup timed out" >> "$STATUS"
    cleanup
    return 1
  fi

  cd "$SWEEP" || { cleanup; return 1; }
  WORKER_PIDS=()
  local w
  for w in $(seq 0 $((WORKERS - 1))); do
    CUDA_VISIBLE_DEVICES="$GPU" taskset -c "$CPUS" \
      .venv/bin/python "$REPO_ROOT/experiments/261202-dem-clock-sweep80/eval_worker.py" \
      --manifest "$eval_dir/manifest.json" \
      --port "$port" \
      --exec-mode sync \
      --num-episodes "$NUM_EPISODES" \
      --seed "$SEED" \
      --background-pool "$BG_POOL" \
      --status-file "$STATUS" \
      --arm-name "$name" \
      --worker-id "$w" \
      >> "$eval_dir/worker_${w}.log" 2>&1 &
    WORKER_PIDS+=("$!")
  done

  local pid
  for pid in ${WORKER_PIDS[@]+"${WORKER_PIDS[@]}"}; do
    wait "$pid" || true
  done
  WORKER_PIDS=()

  cleanup
  cd "$REPO_ROOT" || return 1
  OUT_ROOT="$STRESS_ROOT" "$REPO_ROOT/experiments/261202-dem-clock-sweep80/summarize.sh" --save > /dev/null
  echo "$(date -u) finished $name" >> "$STATUS"
}

echo "$(date -u) predispatch ablation start suite=$SUITE job=${SLURM_JOB_ID:-local} gpu=$GPU cpus=$CPUS workers=$WORKERS" >> "$STATUS"

case "$SUITE" in
  lat4)
    run_arm eval_v31s2_lat4_predisp_m2_sub20 2 speeds || exit 1
    run_arm eval_v31s2_lat4_predisp_m0_sub20 0 speeds || exit 1
    ;;
  accel_lat4)
    run_arm eval_v31s2_accel_lat4_predisp_m2_sub20 2 accel || exit 1
    run_arm eval_v31s2_accel_lat4_predisp_m0_sub20 0 accel || exit 1
    ;;
  *)
    echo "Unknown SUITE=$SUITE (expected lat4 or accel_lat4)" >&2
    exit 2
    ;;
esac

echo "$(date -u) predispatch ablation suite=$SUITE complete" >> "$STATUS"
