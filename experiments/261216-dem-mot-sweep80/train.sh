#!/usr/bin/env bash
# Trains DEM with MoT on SWEEP-80 on one GPU (README.md). From a clone of this repo, on a fresh GPU server:
#   experiments/261216-dem-mot-sweep80/train.sh
# Installs the environment, downloads the dataset if it is missing, then trains 200k steps; rerun it to resume
# from checkpoints/last. Extra arguments go to lerobot-train, such as --wandb.enable=false.
#
# Env overrides: GPU=0  DATASET_ROOT=$HOME/data/sweep80  OUT_DIR=experiments/261216-dem-mot-sweep80/outputs/train
#                NUM_WORKERS=4  SKIP_SYNC=1 (keep the current .venv)
set -euo pipefail
cd "$(dirname "$0")/../.."
X=experiments/261216-dem-mot-sweep80
GPU=${GPU:-0}
DATASET_ROOT=${DATASET_ROOT:-$HOME/data/sweep80}
OUT_DIR=${OUT_DIR:-$X/outputs/train}
NUM_WORKERS=${NUM_WORKERS:-4}
DATASET_REVISION=0e6d4a5a7021703af24b685093b2ba8d4ac95c5c

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

if [ "${SKIP_SYNC:-0}" != 1 ]; then
  uv sync --locked --extra dem --extra training
fi

if [ ! -f "$DATASET_ROOT/meta/info.json" ]; then
  uv run --no-sync hf download thanhkt/sweep80_av1 --repo-type dataset --revision "$DATASET_REVISION" \
    --local-dir "$DATASET_ROOT"
fi

mkdir -p "$(dirname "$OUT_DIR")"
if [ -d "$OUT_DIR/checkpoints/last" ]; then
  ARGS=(--config_path="$OUT_DIR/checkpoints/last/pretrained_model/train_config.json" --resume=true)
else
  ARGS=(--config_path="$X/train.yaml" --dataset.root="$DATASET_ROOT" --output_dir="$OUT_DIR")
fi

CUDA_VISIBLE_DEVICES=$GPU uv run --no-sync lerobot-train "${ARGS[@]}" --num_workers="$NUM_WORKERS" "$@" \
  2>&1 | tee -a "$(dirname "$OUT_DIR")/train.log"
