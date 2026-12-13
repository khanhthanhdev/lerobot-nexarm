#!/usr/bin/env bash
# Train one arm on the full 80-task SWEEP-Bench dataset (/mnt/disk1/backup_user/25thanh.tk/sweep80),
# keep only the final (`last`) checkpoint, evaluate its EMA weights on all 80 SWEEP-Bench tasks
# by default, and save updated summary tables (`results_summary.txt`, `results_summary.csv`,
# `results_per_task.csv`) under $OUT_ROOT.
#
# Sized for strict 2-GPU / 8-CPU / 50 GB RAM servers (2 lanes x 1 GPU, 4 CPUs, 2 dataloader workers).
# Resumes training from checkpoints/last and skips completed eval cells when restarted.
#
# Usage:
#   experiments/261202-dem-clock-sweep80/run.sh ARM GPU CPUS
#
# Env overrides:
#   SEED=1000 STEPS=200000 HEAD_SIZE=new100m
#   EVAL_SUBSET=80 (5|20|40|80)
#   EVAL_GRID=5 (5 = "0.10 0.20 0.30 0.40 static", 13 = official 13-speed 0.10..0.40 step 0.025)
#   EVAL_SPEEDS="..." (optional custom space-separated speed list, overrides EVAL_GRID)
#   BG_POOL=outputs/sweep/bg_rc_rcasa.json (or "passing" if AI2THOR rooms are installed)
#   SAVE_VIDEOS=0 (set to 1 to also record rollout mp4s)
#   CLOCK_OVERRIDE=none (none|uniform|demo_mean)
#   OUT_ROOT=/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs
#   DATASET_ROOT=/mnt/disk1/backup_user/25thanh.tk/sweep80
set -u
cd "$(dirname "$0")/../.."
ARM=$1
GPU=$2
CPUS=$3
SEED=${SEED:-1000}
STEPS=${STEPS:-200000}
HEAD_SIZE=${HEAD_SIZE:-new100m}
NUM_WORKERS=${NUM_WORKERS:-2}
BATCH_SIZE=${BATCH_SIZE:-32}
EVAL_SUBSET=${EVAL_SUBSET:-80}
EVAL_GRID=${EVAL_GRID:-5}
BG_POOL=${BG_POOL:-outputs/sweep/bg_rc_rcasa.json}
SAVE_VIDEOS=${SAVE_VIDEOS:-0}
CLOCK_OVERRIDE=${CLOCK_OVERRIDE:-none}
VIDEO_BACKEND=${VIDEO_BACKEND:-torchcodec}
IMG_TF_BACKEND=${IMG_TF_BACKEND:-gpu}
GPU_CHUNK_SIZE=${GPU_CHUNK_SIZE:-16}
GPU_COMPILE=${GPU_COMPILE:-false}
PORT=$((8200 + GPU))
SWEEP=${SWEEP:-$HOME/code/SWEEP-Bench}
X=experiments/261202-dem-clock-sweep80
DATASET_ROOT=${DATASET_ROOT:-/mnt/disk1/backup_user/25thanh.tk/sweep80}
OUT_ROOT=${OUT_ROOT:-/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs}

# Prevent BLAS/OpenMP/tokenizer thread oversubscription on 4-core CPU slices.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

if [ -n "${EVAL_SPEEDS:-}" ]; then
  read -r -a SPEEDS <<< "$EVAL_SPEEDS"
  GRID_TAG="custom"
elif [ "$EVAL_GRID" = "13" ]; then
  SPEEDS=(0.10 0.125 0.15 0.175 0.20 0.225 0.25 0.275 0.30 0.325 0.35 0.375 0.40)
  GRID_TAG="g13"
elif [ "$EVAL_GRID" = "5" ]; then
  SPEEDS=(0.10 0.20 0.30 0.40 static)
  GRID_TAG="g5"
else
  echo "Unknown EVAL_GRID=$EVAL_GRID (use 5 or 13, or set EVAL_SPEEDS)" >&2
  exit 2
fi

case $ARM in
  e0n) FLAGS=(--policy.env_state_as_proprio=false) ;;
  e0) FLAGS=() ;;
  e4a) FLAGS=(--policy.action_param=curve --policy.clock=conditioned --policy.action_mse_weight=1.0) ;;
  v2_u) FLAGS=(--policy.action_param=curve_vel --policy.clock=uniform --policy.curve_exclude_dims='[7]') ;;
  v2_obs) FLAGS=(--policy.action_param=curve_vel --policy.clock=obs --policy.curve_exclude_dims='[7]') ;;
  v2_obs_mse) FLAGS=(--policy.action_param=curve_vel --policy.clock=obs --policy.curve_exclude_dims='[7]'
    --policy.action_mse_weight=1.0) ;;
  v2_unclamped) FLAGS=(--policy.action_param=curve_vel --policy.clock=obs --policy.curve_exclude_dims='[7]'
    --policy.clock_horizon_min=0.25) ;;
  v2_unclamped_mse) FLAGS=(--policy.action_param=curve_vel --policy.clock=obs --policy.curve_exclude_dims='[7]'
    --policy.clock_horizon_min=0.25 --policy.action_mse_weight=1.0) ;;
  v2_global) FLAGS=(--policy.action_param=curve_vel --policy.clock=global --policy.curve_exclude_dims='[7]'
    --policy.clock_horizon_min=0.25) ;;
  v3_phaselock) FLAGS=(--policy.action_param=curve_vel --policy.clock=obs --policy.curve_exclude_dims='[7]'
    --policy.curve_phase_direct=true --policy.clock_horizon_min=0.25 --policy.action_mse_weight=1.0
    --policy.clock_align_weight=0.5 --policy.clock_dim_weights='[1,1,1,1,1,1,1,0]'
    --policy.phase_servo=true --policy.phase_servo_replan_err_threshold=0.35) ;;
  v31_phaselock) FLAGS=(--policy.action_param=curve_vel --policy.clock=obs --policy.curve_exclude_dims='[7]'
    --policy.curve_phase_direct=true --policy.clock_horizon_min=0.25 --policy.action_mse_weight=1.0
    --policy.clock_align_weight=0.5 --policy.clock_dim_weights='[1,1,1,1,1,1,1,0]'
    --policy.phase_servo=true --policy.phase_servo_obs_deltas='[0,1,2,3,4,5,6,7,8]'
    --policy.phase_servo_max_step_delta=0.04 --policy.phase_servo_delta_l1_weight=0.05
    --policy.phase_servo_replan_err_threshold=0.35) ;;
  v3_stage2)
    STAGE2_INIT=${STAGE2_INIT:-$OUT_ROOT/v3_stage2_init}
    FLAGS=(--policy.pretrained_path="$STAGE2_INIT"
      --policy.action_param=curve_vel --policy.clock=obs --policy.curve_exclude_dims='[7]'
      --policy.curve_phase_direct=false --policy.clock_horizon_min=0.25 --policy.action_mse_weight=1.0
      --policy.phase_servo=true --policy.phase_servo_replan_err_threshold=0.35
      --policy.freeze_slow_planner=true --policy.optimizer_lr=3e-4 --policy.scheduler_warmup_steps=1000
      --policy.normalization_mapping='{"VISUAL":"IDENTITY","STATE":"MEAN_STD","ACTION":"MEAN_STD"}')
    ;;
  v31_stage2)
    STAGE2_INIT=${STAGE2_INIT:-$OUT_ROOT/v3_stage2_init}
    FLAGS=(--policy.pretrained_path="$STAGE2_INIT"
      --policy.action_param=curve_vel --policy.clock=obs --policy.curve_exclude_dims='[7]'
      --policy.curve_phase_direct=false --policy.clock_horizon_min=0.25 --policy.action_mse_weight=1.0
      --policy.phase_servo=true --policy.phase_servo_obs_deltas='[0,1,2,3,4,5,6,7,8]'
      --policy.phase_servo_max_step_delta=0.04 --policy.phase_servo_delta_l1_weight=0.05
      --policy.phase_servo_replan_err_threshold=0.35
      --policy.freeze_slow_planner=true --policy.optimizer_lr=3e-4 --policy.scheduler_warmup_steps=1000
      --policy.normalization_mapping='{"VISUAL":"IDENTITY","STATE":"MEAN_STD","ACTION":"MEAN_STD"}')
    ;;
  *) echo "unknown arm $ARM" && exit 2 ;;
esac

if [ ! -f "$DATASET_ROOT/meta/info.json" ]; then
  echo "Dataset not found at $DATASET_ROOT. Run prepare_sweep80.py first." >&2
  exit 1
fi

RUN=${ARM}_${HEAD_SIZE}_s${SEED}
OUT=$OUT_ROOT/train_$RUN
STEP_DIR=$(printf "%06d" "$STEPS")
CKPT=$OUT/checkpoints/$STEP_DIR/pretrained_model_ema
OV_SUFFIX=""
[ "$CLOCK_OVERRIDE" != "none" ] && OV_SUFFIX="_clk_${CLOCK_OVERRIDE}"
EVAL=$OUT_ROOT/eval_${RUN}_sub${EVAL_SUBSET}_${GRID_TAG}${OV_SUFFIX}
STATUS=$OUT_ROOT/$RUN.status
mkdir -p "$OUT_ROOT" "$EVAL"

if [ ! -f "$CKPT/model.safetensors" ]; then
  if [ -d "$OUT/checkpoints/last" ]; then
    ARGS=(--config_path="$OUT/checkpoints/last/pretrained_model/train_config.json" --resume=true)
  else
    ARGS=(
      --config_path=$X/base.yaml
      --dataset.root="$DATASET_ROOT"
      --output_dir="$OUT"
      --job_name="clockdem80-$RUN"
      --seed="$SEED"
      --steps="$STEPS"
      --batch_size="$BATCH_SIZE"
      --policy.head_size="$HEAD_SIZE"
      --policy.scheduler_decay_steps="$STEPS"
      "${FLAGS[@]}"
    )
    [ -n "${SAVE_FREQ:-}" ] && ARGS+=(--save_freq="$SAVE_FREQ")
  fi
  ARGS+=(
    --num_workers="$NUM_WORKERS"
    --dataset.video_backend="$VIDEO_BACKEND"
    --dataset.image_transforms.backend="$IMG_TF_BACKEND"
    --dataset.image_transforms.gpu_chunk_size="$GPU_CHUNK_SIZE"
    --dataset.image_transforms.gpu_compile="$GPU_COMPILE"
  )
  echo "$(date -u) training $RUN on GPU $GPU, CPUs $CPUS (steps=$STEPS, head=$HEAD_SIZE)" >> "$STATUS"
  CUDA_VISIBLE_DEVICES=$GPU taskset -c "$CPUS" .venv/bin/lerobot-train "${ARGS[@]}" >> "$OUT_ROOT/train_$RUN.log" 2>&1
  rc=$?
  echo "$(date -u) training exit $rc" >> "$STATUS"
fi

if [ ! -f "$CKPT/model.safetensors" ]; then
  echo "$(date -u) no $CKPT; not evaluating" >> "$STATUS"
  exit 1
fi

# Keep only the final (`last`) checkpoint to save disk space (intermediate 50k/100k/150k pruned).
find "$OUT/checkpoints" -mindepth 1 -maxdepth 1 -type d -name '0*' ! -name "$STEP_DIR" -exec rm -rf {} +
ln -sfn "$STEP_DIR" "$OUT/checkpoints/last"

if [ "$EVAL_SUBSET" = "0" ]; then
  echo "$(date -u) train-only done (EVAL_SUBSET=0)" >> "$STATUS"
  exit 0
fi

# Resolve task list for evaluation (5, 20, 40, or all 80 tasks).
mapfile -t TASKS < <(python3 - "$EVAL_SUBSET" "$SWEEP/data/task_subsets.json" "$HOME/data/sweep_meta/meta/ranges.json" <<'PY'
import json, sys
subset, subsets_path, ranges_path = sys.argv[1], sys.argv[2], sys.argv[3]
if subset == "5":
    tasks = ["ConveyorAppleGrasp-v0", "ConveyorDivertPick-v0", "ConveyorFruitDrop-v0", "ConveyorHexSocket-v0", "ConveyorNamedPick-v0"]
elif subset in ("20", "40"):
    tasks = json.load(open(subsets_path))[subset]
elif subset == "80":
    tasks = [r["gym_id"] for r in json.load(open(ranges_path))]
else:
    raise SystemExit(f"Unknown EVAL_SUBSET={subset!r}; use 5, 20, 40, or 80")
for t in tasks:
    print(t)
PY
)

REPO_ROOT=$(pwd)
STATUS=$(realpath "$STATUS")
LATENCY_STEPS=${LATENCY_STEPS:-0} TIMING=$EVAL/timing.txt CLOCK_OVERRIDE=$CLOCK_OVERRIDE CUDA_VISIBLE_DEVICES=$GPU taskset -c "$CPUS" \
  ~/.local/bin/uv run --no-sync --with msgpack --with websockets python experiments/261129-dem-clock-sweep6/serve_policy.py "$CKPT" "$PORT" \
  > "$EVAL/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
for _ in $(seq 1 60); do grep -q serving "$EVAL/server.log" && break; sleep 5; done

EVAL=$(realpath "$EVAL")
cd "$SWEEP"
SPEED_ARGS=(--speed-token)
[ "$ARM" = e0n ] && SPEED_ARGS=()

for TASK_ID in "${TASKS[@]}"; do
  short=${TASK_ID#Conveyor}
  short=${short%-v0}
  for V in "${SPEEDS[@]}"; do
    name=${short}_$V
    [ -f "$EVAL/$name.log" ] && grep -q "exec=" "$EVAL/$name.log" && continue
    if [ "$V" = static ]; then
      args=(--task "Static${short}-v0")
    else
      args=(--task "$TASK_ID" --speed-range "$V" "$V")
    fi
    VIDEO_ARGS=()
    [ "$SAVE_VIDEOS" = "1" ] && VIDEO_ARGS=(--video-dir "$EVAL/$name")
    CUDA_VISIBLE_DEVICES=$GPU taskset -c "$CPUS" timeout 3600 .venv/bin/python scripts/eval.py --policy openpi \
      --port "$PORT" --randomize --seed 1000 --num-episodes 20 --background-pool "$BG_POOL" \
      "${VIDEO_ARGS[@]}" "${args[@]}" "${SPEED_ARGS[@]}" > "$EVAL/$name.log" 2>&1
    rc=$?
    echo "$(date -u) $name exit $rc" >> "$STATUS"
  done
done
echo "$(date -u) eval done (subset=$EVAL_SUBSET grid=$GRID_TAG override=$CLOCK_OVERRIDE)" >> "$STATUS"

# Save updated summary table + CSV under $OUT_ROOT.
cd "$REPO_ROOT"
OUT_ROOT="$OUT_ROOT" "$X/summarize.sh" --save
