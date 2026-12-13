#!/usr/bin/env bash
#SBATCH --job-name=eval-v31pl
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=72:00:00
#SBATCH --output=/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs/slurm_eval_v31_phaselock_%j.out
#SBATCH --error=/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs/slurm_eval_v31_phaselock_%j.err

set -euo pipefail

cd /home/25thanh.tk/code/lerobot-nexarm-clock
GPU_ID="${CUDA_VISIBLE_DEVICES%%,*}"
CPUS="$(taskset -cp $$ | awk -F': ' '{print $2}')"
echo "Job ${SLURM_JOB_ID:-local} on $(hostname), GPU=${GPU_ID:-0}, CPUs=${CPUS}"

STEPS=200000 \
EVAL_SUBSET=80 \
EVAL_GRID=13 \
BG_POOL=outputs/sweep/bg_rc_rcasa.json \
  experiments/261202-dem-clock-sweep80/run.sh v31_phaselock "${GPU_ID:-0}" "$CPUS"
