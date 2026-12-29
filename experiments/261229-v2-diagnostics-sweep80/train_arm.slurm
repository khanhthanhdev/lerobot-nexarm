#!/usr/bin/env bash
# Phase 3 attribution training on SWEEP-80 (1 GPU / 4 CPU / 24 GB RAM so eval runs concurrently on GPU 1).
#
# Arms:
#   v2_uniform_mse : curve_vel + clock=uniform (alpha fixed at 1.0) + exclude gripper [7] + action_mse=1.0
#   e0_mse         : plain velocity DEM + action_mse=1.0
#   v2_obs_mse     : curve_vel + clock=obs (alpha fixed at 1.0) + exclude gripper [7] + action_mse=1.0
#
# Usage:
#   sbatch --job-name=tr-v2unif --export=ALL,ARM=v2_uniform_mse experiments/261229-v2-diagnostics-sweep80/train_arm.slurm
#   sbatch --job-name=tr-e0mse  --export=ALL,ARM=e0_mse         experiments/261229-v2-diagnostics-sweep80/train_arm.slurm
#
#SBATCH --job-name=sweep80-attr
#SBATCH --partition=rtx5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/261229-v2-diagnostics-sweep80/outputs/slurm_train_%x_%j.out

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO_ROOT"

EXP_DIR="experiments/261229-v2-diagnostics-sweep80"
ARM="${ARM:?Set ARM (v2_uniform_mse | e0_mse | v2_obs_mse)}"
SEED="${SEED:-1000}"
STEPS="${STEPS:-200000}"
SAVE_FREQ="${SAVE_FREQ:-50000}"
DATASET_ROOT="${DATASET_ROOT:-/mnt/users/u25thanhtk/data/sweep80}"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

case "$ARM" in
  v2_uniform_mse)
    FLAGS=(
      --policy.action_param=curve_vel
      --policy.clock=uniform
      --policy.clock_horizon_min=1.0
      --policy.curve_exclude_dims='[7]'
      --policy.action_mse_weight=1.0
    )
    ;;
  e0_mse)
    FLAGS=(
      --policy.action_param=velocity
      --policy.action_mse_weight=1.0
    )
    ;;
  v2_obs_mse)
    FLAGS=(
      --policy.action_param=curve_vel
      --policy.clock=obs
      --policy.clock_horizon_min=1.0
      --policy.curve_exclude_dims='[7]'
      --policy.action_mse_weight=1.0
    )
    ;;
  *)
    echo "Unknown ARM=$ARM (expected v2_uniform_mse | e0_mse | v2_obs_mse)" >&2
    exit 2
    ;;
esac

RUN_NAME="${ARM}_s${SEED}"
OUT_DIR="$EXP_DIR/outputs/train_${RUN_NAME}"
mkdir -p "$EXP_DIR/outputs"

echo "Job ${SLURM_JOB_ID:-local} train $RUN_NAME (steps=$STEPS) on $(hostname) at $(date -Iseconds)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

EXTRA_ARGS=()
if [ -f "$OUT_DIR/checkpoints/last/pretrained_model/train_config.json" ]; then
  echo "Resuming from $OUT_DIR/checkpoints/last"
  EXTRA_ARGS=(--resume=true --config_path="$OUT_DIR/checkpoints/last/pretrained_model/train_config.json")
else
  if [ -d "$OUT_DIR" ] && [ ! -d "$OUT_DIR/checkpoints" ]; then
    rm -rf "$OUT_DIR"
  fi
  EXTRA_ARGS=(
    --config_path="$EXP_DIR/train_base.yaml"
    --dataset.root="$DATASET_ROOT"
    --output_dir="$OUT_DIR"
    --job_name="$RUN_NAME"
    --seed="$SEED"
    --steps="$STEPS"
    --save_freq="$SAVE_FREQ"
    --policy.scheduler_decay_steps="$STEPS"
    "${FLAGS[@]}"
  )
fi

# Prune superseded checkpoints in the background (keep only `last`) to stay within disk quota.
(
  while true; do
    sleep 120
    if [ -L "$OUT_DIR/checkpoints/last" ]; then
      LATEST=$(basename "$(readlink "$OUT_DIR/checkpoints/last")")
      if [ -f "$OUT_DIR/checkpoints/$LATEST/pretrained_model_ema/model.safetensors" ]; then
        for d in "$OUT_DIR/checkpoints"/[0-9]*; do
          [ -d "$d" ] || continue
          [ "$(basename "$d")" = "$LATEST" ] && continue
          rm -rf "$d"
        done
      fi
    fi
  done
) &
PRUNER_PID=$!
trap 'kill "$PRUNER_PID" 2>/dev/null || true' EXIT

set +e
"$REPO_ROOT/.venv/bin/lerobot-train" "${EXTRA_ARGS[@]}" "$@"
status=$?
set -e

# On clean completion, prune intermediate checkpoints and training_state to keep only final EMA (~1.7 GB).
if [ "$status" -eq 0 ] && [ -L "$OUT_DIR/checkpoints/last" ]; then
  LATEST=$(basename "$(readlink "$OUT_DIR/checkpoints/last")")
  if [ -f "$OUT_DIR/checkpoints/$LATEST/pretrained_model_ema/model.safetensors" ]; then
    for d in "$OUT_DIR/checkpoints"/[0-9]*; do
      [ -d "$d" ] || continue
      [ "$(basename "$d")" = "$LATEST" ] && continue
      rm -rf "$d"
    done
    rm -rf "$OUT_DIR/checkpoints/$LATEST/training_state" "$OUT_DIR/checkpoints/$LATEST/pretrained_model"
    echo "Kept final EMA checkpoint only: $OUT_DIR/checkpoints/$LATEST/pretrained_model_ema"
  fi
fi

echo "exit $status"
exit "$status"
