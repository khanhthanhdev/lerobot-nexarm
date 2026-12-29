#!/usr/bin/env bash
# Submit from the repository root:
#   # Full 80-task SWEEP-Bench (0.10-0.40 m/s, 16,000 episodes):
#   sbatch experiments/261228-belt-ode-sweep80/train.slurm
#
#   # OOD speed-band holdout (train 0.15-0.30 m/s, eval 0.10 & 0.40 & --accel):
#   sbatch --export=ALL,SPEED_BAND=ood experiments/261228-belt-ode-sweep80/train.slurm
#
#SBATCH --job-name=belt-ode-sweep80
#SBATCH --partition=rtx5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/261228-belt-ode-sweep80/outputs/slurm_train_%j.out

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO_ROOT"

EXP_DIR="experiments/261228-belt-ode-sweep80"
SPEED_BAND="${SPEED_BAND:-all}"
STEPS="${STEPS:-200000}"
SEED="${SEED:-1000}"
SAVE_FREQ="${SAVE_FREQ:-50000}"
DATASET_ROOT="${DATASET_ROOT:-/mnt/users/u25thanhtk/data/sweep80}"

export PYTHONPATH="$REPO_ROOT/$EXP_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false

RUN_NAME="belt_ode_${SPEED_BAND}_s${SEED}"
OUT_DIR="$EXP_DIR/outputs/train_${RUN_NAME}"
mkdir -p "$EXP_DIR/outputs"

echo "Job ${SLURM_JOB_ID:-local} ($RUN_NAME) on $(hostname) at $(date -Iseconds)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

EP_ARGS=()
if [ "$SPEED_BAND" = "ood" ]; then
  EP_FILE="$EXP_DIR/outputs/episodes_0.15_0.30.json"
  if [ ! -f "$EP_FILE" ]; then
    "$REPO_ROOT/.venv/bin/python" "$EXP_DIR/make_ood_episodes.py" \
      --dataset-root "$DATASET_ROOT" --min-speed 0.15 --max-speed 0.30 --out "$EP_FILE"
  fi
  EP_LIST=$(cat "$EP_FILE")
  EP_ARGS=(--dataset.episodes="$EP_LIST")
elif [ "$SPEED_BAND" != "all" ]; then
  echo "Unknown SPEED_BAND=$SPEED_BAND (use 'all' or 'ood')" >&2
  exit 2
fi

EXTRA_ARGS=()
if [ -f "$OUT_DIR/checkpoints/last/pretrained_model/train_config.json" ]; then
  echo "Resuming from $OUT_DIR/checkpoints/last"
  EXTRA_ARGS=(--resume=true --config_path="$OUT_DIR/checkpoints/last/pretrained_model/train_config.json")
else
  if [ -d "$OUT_DIR" ] && [ ! -d "$OUT_DIR/checkpoints" ]; then
    rm -rf "$OUT_DIR"
  fi
  EXTRA_ARGS=(
    --config_path="$EXP_DIR/train.yaml"
    --dataset.root="$DATASET_ROOT"
    --output_dir="$OUT_DIR"
    --job_name="$RUN_NAME"
    --seed="$SEED"
    --steps="$STEPS"
    --save_freq="$SAVE_FREQ"
    --policy.scheduler_decay_steps="$STEPS"
    "${EP_ARGS[@]}"
  )
fi

# Prune superseded checkpoints in the background (keep only `last`) to stay well under the 100 GB quota.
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
echo "exit $status"
exit "$status"
