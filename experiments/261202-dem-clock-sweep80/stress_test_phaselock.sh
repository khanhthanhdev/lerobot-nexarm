#!/usr/bin/env bash
# Stress-test PhaseLock-DEM (v31_stage2) vs nominal Clock-DEM (v2_unclamped_mse) on SWEEP-Bench subset=20
# under slow-planner inference latency (L=2 -> 0.10s, L=4 -> 0.20s) and dynamic belt acceleration (--accel).
#
# Runs W parallel persistent `eval_worker.py` workers against 1 shared `serve_policy_multi.py` server
# (isolated per-connection PhaseLockRuntime state + prompt embedding cache) within the Slurm CPU slice.
#
# Usage:
#   WORKERS=3 experiments/261202-dem-clock-sweep80/stress_test_phaselock.sh [GPU] [CPUS]
set -u

GPU="${1:-0}"
CPUS="${2:-0-3}"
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
V2_CKPT="${V2_CKPT:-$OUT_ROOT/train_v2_unclamped_mse_new100m_s1000/checkpoints/200000/pretrained_model_ema}"
V31_CKPT="${V31_CKPT:-$OUT_ROOT/train_v31_stage2_new100m_s1000/checkpoints/050000/pretrained_model_ema}"
BG_POOL="${BG_POOL:-outputs/sweep/bg_rc_rcasa.json}"
NUM_EPISODES="${NUM_EPISODES:-20}"
SEED="${SEED:-1000}"
STATUS="$STRESS_ROOT/stress_test.status"

if [ ! -f "$V2_CKPT/model.safetensors" ]; then
  echo "Missing V2 checkpoint at $V2_CKPT/model.safetensors" >&2
  exit 1
fi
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

BASE_PORT=$((8300 + (${SLURM_JOB_ID:-0} % 400)))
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
  local ckpt="$2"
  local n_actions="$3"
  local phase_lock_flag="$4"
  local latency_steps_env="$5"
  local exec_mode="$6"
  local infer_latency="$7"
  local mode_spec="$8"

  local -a specs
  if [ "$mode_spec" = "accel" ]; then
    # v_c^2 - |accel| * 1.0 >= 0.020 > 0 keeps instantaneous speed in [0.141, 0.400] m/s.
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

  cd "$REPO_ROOT" || return 1
  echo "$(date -u) starting $name on GPU=$GPU CPUs=$CPUS workers=$WORKERS port=$port n_actions=$n_actions phase_lock=$phase_lock_flag lat_env=$latency_steps_env exec=$exec_mode infer_lat=$infer_latency mode=$mode_spec" >> "$STATUS"
  PHASE_LOCK="$phase_lock_flag" LATENCY_STEPS="$latency_steps_env" TIMING="$timing_val" \
    CUDA_VISIBLE_DEVICES="$GPU" taskset -c "$CPUS" \
    ~/.local/bin/uv run --no-sync --with msgpack --with websockets \
    python experiments/261202-dem-clock-sweep80/serve_policy_multi.py "$ckpt" "$port" "$n_actions" \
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

  local -a lat_args=()
  if [ -n "$infer_latency" ] && [ "$infer_latency" != "none" ]; then
    lat_args=(--inference-latency "$infer_latency")
  fi

  cd "$SWEEP" || { cleanup; return 1; }
  WORKER_PIDS=()
  local w
  for w in $(seq 0 $((WORKERS - 1))); do
    CUDA_VISIBLE_DEVICES="$GPU" taskset -c "$CPUS" \
      .venv/bin/python "$REPO_ROOT/experiments/261202-dem-clock-sweep80/eval_worker.py" \
      --manifest "$eval_dir/manifest.json" \
      --port "$port" \
      --exec-mode "$exec_mode" \
      --num-episodes "$NUM_EPISODES" \
      --seed "$SEED" \
      --background-pool "$BG_POOL" \
      --status-file "$STATUS" \
      --arm-name "$name" \
      --worker-id "$w" \
      ${lat_args[@]+"${lat_args[@]}"} \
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

echo "$(date -u) stress test start job=${SLURM_JOB_ID:-local} gpu=$GPU cpus=$CPUS workers=$WORKERS" >> "$STATUS"

# Suite 1: Latency L = 4 (0.20s at control_freq=20Hz, speeds 0.10 0.20 0.30 0.40)
run_arm eval_v31s2_lat4_sub20 "$V31_CKPT" 16 1 4 sync none speeds
run_arm eval_v2_async_lat4_sub20 "$V2_CKPT" 8 0 0 async 0.20 speeds
run_arm eval_v2_conc_lat4_sub20 "$V2_CKPT" 8 0 0 concurrent 0.20 speeds
run_arm eval_v2_laas_lat4_sub20 "$V2_CKPT" 16 0 0 concurrent-laas 0.20 speeds

# Suite 2: Belt Acceleration --accel (L = 0, 4 (v_c, accel) pairs)
run_arm eval_v31s2_accel_sub20 "$V31_CKPT" 16 1 0 sync none accel
run_arm eval_v2_accel_sub20 "$V2_CKPT" 16 0 0 sync none accel

# Suite 3: Latency L = 2 (0.10s at control_freq=20Hz, speeds 0.10 0.20 0.30 0.40)
run_arm eval_v31s2_lat2_sub20 "$V31_CKPT" 16 1 2 sync none speeds
run_arm eval_v2_async_lat2_sub20 "$V2_CKPT" 8 0 0 async 0.10 speeds
run_arm eval_v2_conc_lat2_sub20 "$V2_CKPT" 8 0 0 concurrent 0.10 speeds
run_arm eval_v2_laas_lat2_sub20 "$V2_CKPT" 16 0 0 concurrent-laas 0.10 speeds

# Suite 4: Combined Acceleration --accel + Latency L = 4 (0.20s)
run_arm eval_v31s2_accel_lat4_sub20 "$V31_CKPT" 16 1 4 sync none accel
run_arm eval_v2_laas_accel_lat4_sub20 "$V2_CKPT" 16 0 0 concurrent-laas 0.20 accel
run_arm eval_v2_async_accel_lat4_sub20 "$V2_CKPT" 8 0 0 async 0.20 accel

echo "$(date -u) stress test all suites complete" >> "$STATUS"
