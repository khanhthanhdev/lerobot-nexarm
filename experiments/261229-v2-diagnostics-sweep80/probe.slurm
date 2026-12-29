#!/usr/bin/env bash
# Offline real-data probe on SWEEP-80 for Clock-DEM v2 and DEM e0 (no training, ~3 min on 1 GPU).
#SBATCH --job-name=v2-probe
#SBATCH --partition=rtx5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=experiments/261229-v2-diagnostics-sweep80/outputs/slurm_probe_%j.out

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO_ROOT"

EXP_DIR="experiments/261229-v2-diagnostics-sweep80"
mkdir -p "$EXP_DIR/outputs"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false

echo "Job ${SLURM_JOB_ID:-local} v2 real-data probe on $(hostname) at $(date -Iseconds)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

"$REPO_ROOT/.venv/bin/python" "$EXP_DIR/probe_v2_real_data.py" \
  --v2-ckpt experiments/261216-dem-mot-sweep80/outputs/ckpt/v2_unclamped_mse_200000 \
  --e0-ckpt experiments/261216-dem-mot-sweep80/outputs/e0_261202_200k \
  --dataset-root /mnt/users/u25thanhtk/data/sweep80 \
  --num-samples "${NUM_SAMPLES:-512}" \
  --batch-size 16 \
  --noise-draws "${NOISE_DRAWS:-16}" \
  --counterfactual-samples "${CF_SAMPLES:-128}" \
  --device cuda \
  --out "$EXP_DIR/outputs/real_data_probe.json"

echo "exit 0"
