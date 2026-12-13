#!/usr/bin/env bash
#SBATCH --job-name=verify-v31
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs/slurm_verify_v31_%j.out
#SBATCH --error=/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs/slurm_verify_v31_%j.err

set -euo pipefail
cd /home/25thanh.tk/code/lerobot-nexarm-clock
CKPT=/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs/train_v31_stage2_new100m_s1000/checkpoints/050000/pretrained_model_ema
PORT=$((8220 + (${SLURM_JOB_ID:-0} % 50)))
LOG_DIR=/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs/verify_v31_stage2
mkdir -p "$LOG_DIR"

echo "Verifying v31_stage2 (050000) on $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}, port=$PORT"
~/.local/bin/uv run --no-sync --with msgpack --with websockets python experiments/261129-dem-clock-sweep6/serve_policy.py "$CKPT" "$PORT" \
  > "$LOG_DIR/server.log" 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null || true' EXIT
for _ in $(seq 1 30); do grep -q "serving " "$LOG_DIR/server.log" && break; sleep 2; done
cat "$LOG_DIR/server.log"

cd /home/25thanh.tk/code/SWEEP-Bench
for speed in 0.40 0.30; do
  .venv/bin/python scripts/eval.py --policy openpi \
    --port "$PORT" --randomize --seed 1000 --num-episodes 20 --background-pool outputs/sweep/bg_rc_rcasa.json \
    --task ConveyorBeltSwap-v0 --speed-range "$speed" "$speed" --speed-token \
    > "$LOG_DIR/BeltSwap_${speed}.log" 2>&1
  ok=$(grep -c '"success": true' "$LOG_DIR/BeltSwap_${speed}.log")
  tot=$(grep -c '^episode:' "$LOG_DIR/BeltSwap_${speed}.log")
  echo "=== RESULT v31_stage2 (050000) BeltSwap_${speed}: $ok / $tot ($((100 * ok / tot))%) ==="
done
tail -n 10 "$LOG_DIR/server.log"
