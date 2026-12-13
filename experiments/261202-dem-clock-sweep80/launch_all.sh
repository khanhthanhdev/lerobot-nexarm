#!/usr/bin/env bash
# Launch the full prioritized 80-task SWEEP-Bench experiment ladder across 2 GPU lanes,
# strictly bounded to 2 GPUs, 8 CPU cores (4 per lane), and <50 GB RAM.
# Evaluates on ALL 80 tasks by default (`EVAL_SUBSET=80`).
#
# Priority order across the 2 parallel lanes:
#   P1 (run first):   e0 (DEM baseline)              ||  v2_unclamped_mse (full Clock-DEM v2)
#   P2 (core abl.):   v2_u (uniform clock, Q2)       ||  v2_obs_mse (clamped obs clock)
#   P3 (controls):    v2_global (global clock, Q3)   ||  v2_unclamped (pure MeanFlow, mse=0)
#   P4 (references):  e4a (best SECD Round A)        ||  e0n (no belt speed)
#
# Usage:
#   experiments/261202-dem-clock-sweep80/launch_all.sh
#   experiments/261202-dem-clock-sweep80/launch_all.sh --dry-run
#   EVAL_GRID=13 experiments/261202-dem-clock-sweep80/launch_all.sh   # official 13-speed grid
#
# Env overrides:
#   GPU_A=6 GPU_B=7 CPUS_A=0-3 CPUS_B=4-7
#   HEAD_SIZE=new100m STEPS=200000 EVAL_SUBSET=80 EVAL_GRID=5 (5 or 13) SEED=1000
#   BG_POOL=outputs/sweep/bg_rc_rcasa.json SAVE_VIDEOS=0
#   DATASET_ROOT=/mnt/disk1/backup_user/25thanh.tk/sweep80
#   OUT_ROOT=/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs
set -euo pipefail
cd "$(dirname "$0")/../.."
X=experiments/261202-dem-clock-sweep80

DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1

GPU_A=${GPU_A:-6}
GPU_B=${GPU_B:-7}
CPUS_A=${CPUS_A:-0-3}
CPUS_B=${CPUS_B:-4-7}
SEED=${SEED:-1000}
STEPS=${STEPS:-200000}
HEAD_SIZE=${HEAD_SIZE:-new100m}
EVAL_SUBSET=${EVAL_SUBSET:-80}
EVAL_GRID=${EVAL_GRID:-5}
BG_POOL=${BG_POOL:-outputs/sweep/bg_rc_rcasa.json}
SAVE_VIDEOS=${SAVE_VIDEOS:-0}
DATASET_ROOT=${DATASET_ROOT:-/mnt/disk1/backup_user/25thanh.tk/sweep80}
OUT_ROOT=${OUT_ROOT:-/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs}

LANE_A_ARMS=(e0 v2_u v2_global e4a)
LANE_B_ARMS=(v2_unclamped_mse v2_obs_mse v2_unclamped e0n)

if [ ! -f "$DATASET_ROOT/meta/info.json" ]; then
  echo "ERROR: Dataset not found at $DATASET_ROOT/meta/info.json" >&2
  exit 1
fi

ENV_PREFIX="SEED=$SEED STEPS=$STEPS HEAD_SIZE=$HEAD_SIZE EVAL_SUBSET=$EVAL_SUBSET EVAL_GRID=$EVAL_GRID BG_POOL=$BG_POOL SAVE_VIDEOS=$SAVE_VIDEOS DATASET_ROOT=$DATASET_ROOT OUT_ROOT=$OUT_ROOT"
CMD_A="$ENV_PREFIX $X/queue.sh $GPU_A $CPUS_A ${LANE_A_ARMS[*]}"
CMD_B="$ENV_PREFIX $X/queue.sh $GPU_B $CPUS_B ${LANE_B_ARMS[*]}"

echo "=== SWEEP-80 Prioritized 2-GPU Launcher (8 CPUs, <50 GB RAM) ==="
echo "  Dataset:  $DATASET_ROOT"
echo "  Outputs:  $OUT_ROOT (only final/last checkpoint kept per arm)"
echo "  Config:   HEAD_SIZE=$HEAD_SIZE STEPS=$STEPS EVAL_SUBSET=$EVAL_SUBSET EVAL_GRID=$EVAL_GRID SEED=$SEED SAVE_VIDEOS=$SAVE_VIDEOS"
echo "  Lane A (s80-laneA, GPU $GPU_A, CPUs $CPUS_A): ${LANE_A_ARMS[*]}"
echo "  Lane B (s80-laneB, GPU $GPU_B, CPUs $CPUS_B): ${LANE_B_ARMS[*]}"

if [ "$DRY_RUN" = "1" ]; then
  echo
  echo "[dry-run] tmux new-session -d -s s80-laneA \"$CMD_A\""
  echo "[dry-run] tmux new-session -d -s s80-laneB \"$CMD_B\""
  exit 0
fi

for sess in s80-laneA s80-laneB; do
  if tmux has-session -t "$sess" 2>/dev/null; then
    echo "ERROR: tmux session '$sess' already exists. Attach with 'tmux attach -t $sess' or kill it first." >&2
    exit 1
  fi
done

mkdir -p "$OUT_ROOT"
tmux new-session -d -s s80-laneA "$CMD_A"
tmux new-session -d -s s80-laneB "$CMD_B"

echo
echo "Launched tmux sessions: s80-laneA, s80-laneB"
echo "Monitor:"
echo "  tail -f $OUT_ROOT/lane_gpu${GPU_A}.log $OUT_ROOT/lane_gpu${GPU_B}.log"
echo "  cat $OUT_ROOT/results_summary.txt"
echo "  $X/summarize.sh"
