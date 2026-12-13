#!/usr/bin/env bash
#SBATCH --job-name=v31-stage2
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs/slurm_v31_stage2_%j.out
#SBATCH --error=/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs/slurm_v31_stage2_%j.err

set -euo pipefail

cd /home/25thanh.tk/code/lerobot-nexarm-clock
echo "Job ${SLURM_JOB_ID:-local} on $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

# Train v3.1 Stage-2 (frozen v2_unclamped_mse slow planner + fixed FastPhaseServo v3.1) for 50k steps.
# Uses torchcodec + GPU image transforms (~3-4h on 1x RTX A5000).
# Uses EVAL_SUBSET=0 here; run targeted BeltSwap_0.40 / g13 eval cleanly after verifying convergence.
GPU_ID="${CUDA_VISIBLE_DEVICES%%,*}"
CPUS="0-3"
STEPS=50000 \
SAVE_FREQ=25000 \
EVAL_SUBSET=0 \
VIDEO_BACKEND=torchcodec \
IMG_TF_BACKEND=gpu \
GPU_CHUNK_SIZE=16 \
GPU_COMPILE=false \
NUM_WORKERS=2 \
BATCH_SIZE=32 \
  experiments/261202-dem-clock-sweep80/run.sh v31_stage2 "${GPU_ID:-0}" "$CPUS"
