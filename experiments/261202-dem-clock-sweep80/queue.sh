#!/usr/bin/env bash
# Runs prioritized SWEEP-80 arms sequentially on one GPU lane (1 GPU + 4 CPUs), retrying each arm
# up to 3 times if interrupted before all `EVAL_SUBSET * NUM_SPEEDS` eval cells complete.
# Training resumes automatically from `checkpoints/last`, intermediate checkpoints are pruned to keep
# only the final checkpoint, and results summaries are saved under `$OUT_ROOT` after every arm.
#
# Usage:
#   experiments/261202-dem-clock-sweep80/queue.sh GPU CPUS ARM...
set -u
cd "$(dirname "$0")/../.."
X=experiments/261202-dem-clock-sweep80
GPU=$1
CPUS=$2
shift 2

SEED=${SEED:-1000}
STEPS=${STEPS:-200000}
HEAD_SIZE=${HEAD_SIZE:-new100m}
NUM_WORKERS=${NUM_WORKERS:-2}
BATCH_SIZE=${BATCH_SIZE:-32}
EVAL_SUBSET=${EVAL_SUBSET:-80}
EVAL_GRID=${EVAL_GRID:-5}
BG_POOL=${BG_POOL:-outputs/sweep/bg_rc_rcasa.json}
SAVE_VIDEOS=${SAVE_VIDEOS:-0}
DATASET_ROOT=${DATASET_ROOT:-/mnt/disk1/backup_user/25thanh.tk/sweep80}
OUT_ROOT=${OUT_ROOT:-/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs}

if [ -n "${EVAL_SPEEDS:-}" ]; then
  read -r -a _SPEEDS <<< "$EVAL_SPEEDS"
  NUM_SPEEDS=${#_SPEEDS[@]}
  GRID_TAG="custom"
elif [ "$EVAL_GRID" = "13" ]; then
  NUM_SPEEDS=13
  GRID_TAG="g13"
else
  NUM_SPEEDS=5
  GRID_TAG="g5"
fi
EXPECTED=$((EVAL_SUBSET * NUM_SPEEDS))
mkdir -p "$OUT_ROOT"
LOG=$OUT_ROOT/lane_gpu${GPU}.log

if [ -n "${WAIT_SESSION:-}" ]; then
  while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do sleep 60; done
fi

done_cells() {
  local arm=$1
  local eval_dir="$OUT_ROOT/eval_${arm}_${HEAD_SIZE}_s${SEED}_sub${EVAL_SUBSET}_${GRID_TAG}"
  grep -l "exec=" "$eval_dir"/*.log 2>/dev/null | grep -vc server.log || true
}

echo "$(date -u) lane start GPU=$GPU CPUS=$CPUS HEAD=$HEAD_SIZE STEPS=$STEPS SUBSET=$EVAL_SUBSET GRID=$GRID_TAG ARMS=($*)" >> "$LOG"
for ARM in "$@"; do
  for TRY in 1 2 3; do
    cur=$(done_cells "$ARM")
    [ "$cur" -ge "$EXPECTED" ] && break
    echo "$(date -u) $ARM try $TRY on GPU $GPU ($cur/$EXPECTED cells done)" >> "$LOG"
    SEED=$SEED STEPS=$STEPS HEAD_SIZE=$HEAD_SIZE NUM_WORKERS=$NUM_WORKERS BATCH_SIZE=$BATCH_SIZE \
      EVAL_SUBSET=$EVAL_SUBSET EVAL_GRID=$EVAL_GRID \
      EVAL_SPEEDS="${EVAL_SPEEDS:-}" BG_POOL="$BG_POOL" SAVE_VIDEOS=$SAVE_VIDEOS \
      DATASET_ROOT="$DATASET_ROOT" OUT_ROOT="$OUT_ROOT" \
      "$X/run.sh" "$ARM" "$GPU" "$CPUS"
  done
  cur=$(done_cells "$ARM")
  echo "$(date -u) $ARM finished with $cur/$EXPECTED cells" >> "$LOG"
  OUT_ROOT="$OUT_ROOT" "$X/summarize.sh" --save >/dev/null 2>&1 || true
done
echo "$(date -u) lane done GPU=$GPU" >> "$LOG"
