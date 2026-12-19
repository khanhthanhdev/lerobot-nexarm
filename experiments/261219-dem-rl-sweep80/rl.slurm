#!/usr/bin/env bash
# One arm of the RL ladder (README.md): train on one task, then evaluate the best actor and the base policy
# with the official protocol (13 speeds x 20 episodes, seed 1000, background pool). Submit from the repo root:
#   mkdir -p experiments/261219-dem-rl-sweep80/outputs
#   sbatch experiments/261219-dem-rl-sweep80/rl.slurm KitFill residual [extra rl_sweep.py train flags]
#SBATCH --job-name=dem-rl-sweep
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/261219-dem-rl-sweep80/outputs/slurm_%j.out

set -euo pipefail
TASK=$1
MODE=$2
shift 2
X=$(realpath experiments/261219-dem-rl-sweep80)
CKPT=${CKPT:-/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs/train_e0_new100m_s1000/checkpoints/200000/pretrained_model_ema}
OUT=$X/outputs/${TASK}_${MODE}${TAG:+_$TAG}
echo "Job ${SLURM_JOB_ID:-local} on $(hostname), GPU ${CUDA_VISIBLE_DEVICES:-unset}: $TASK $MODE -> $OUT"
export PYTHONUNBUFFERED=1
"$X/env.sh" "$X/rl_sweep.py" train --ckpt "$CKPT" --task "$TASK" --mode "$MODE" --out "$OUT" "$@"
"$X/env.sh" "$X/rl_sweep.py" eval --ckpt "$CKPT" --task "$TASK" --actor "$OUT/actor_best.pt" --out "$OUT/eval_actor.json"
# The base policy through the same in-process adapter, with DEM's own random noise as in e0's eval, unless done.
[ -f "$X/outputs/${TASK}_base.json" ] || "$X/env.sh" "$X/rl_sweep.py" eval --ckpt "$CKPT" --task "$TASK" \
  --mode residual --base-noise random --out "$X/outputs/${TASK}_base.json"
