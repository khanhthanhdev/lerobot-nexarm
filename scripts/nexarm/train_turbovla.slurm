#!/usr/bin/env bash
#SBATCH --job-name=nexarm-turbovla
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/turbovla_%j.out
#SBATCH --error=logs/turbovla_%j.err

# Submit from the repo root, after creating the log folder: Slurm opens --output and --error before the
# script runs, so the job fails at once without it.
#   mkdir -p logs && sbatch scripts/nexarm/train_turbovla.slurm

set -euo pipefail

# Load system CUDA if required by cluster modules:
# module load cuda/12.4

echo "Job ${SLURM_JOB_ID} started on $(hostname) with ${SLURM_GPUS_ON_NODE:-?} GPUs"

export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1

JOB_NUM="${SLURM_JOB_ID%%_*}"
PORT="$((10000 + 10#${JOB_NUM: -4}))"

uv run accelerate launch \
    --multi_gpu \
    --num_processes=4 \
    --main_process_port="$PORT" \
    -m lerobot.scripts.lerobot_train \
    --policy.type=turbovla \
    --dataset.repo_id=thanhkt/nexarm_stack_bowls_sim_mapped \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --policy.chunk_size=16 \
    --policy.optimizer_lr=5e-5 \
    --policy.optimizer_vision_lr=5e-5 \
    --policy.vision_compute_precision=bf16_autocast \
    --policy.interaction_compute_precision=bf16_autocast \
    --accelerator.mixed_precision=bf16 \
    --ema.enable=true \
    --ema.decay=0.999 \
    --batch_size=16 \
    --steps=50000 \
    --save_freq=5000 \
    --output_dir=outputs/train/nexarm_turbovla
