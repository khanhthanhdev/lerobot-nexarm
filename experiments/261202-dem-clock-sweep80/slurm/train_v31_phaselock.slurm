#!/usr/bin/env bash
#SBATCH --job-name=v31-phaselock
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --output=/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs/slurm_v31_phaselock_%j.out
#SBATCH --error=/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs/slurm_v31_phaselock_%j.err

set -euo pipefail

cd /home/25thanh.tk/code/lerobot-nexarm-clock
echo "Job ${SLURM_JOB_ID:-local} on $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

GPU_ID="${CUDA_VISIBLE_DEVICES%%,*}"
CPUS="0-3"
STEPS=200000 \
SAVE_FREQ=50000 \
EVAL_SUBSET=0 \
VIDEO_BACKEND=torchcodec \
IMG_TF_BACKEND=gpu \
GPU_CHUNK_SIZE=16 \
GPU_COMPILE=false \
NUM_WORKERS=2 \
BATCH_SIZE=32 \
  experiments/261202-dem-clock-sweep80/run.sh v31_phaselock "${GPU_ID:-0}" "$CPUS"
