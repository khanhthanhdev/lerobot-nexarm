#!/usr/bin/env bash
# Runs arms one after another on one GPU (a "lane"), each through run.sh, retrying an arm up to 3 times
# when it stops before its 25 evaluation cells are done (run.sh resumes from checkpoints/last).
#   tmux new-session -d -s clk-laneA "experiments/261129-dem-clock-sweep6/queue.sh 5 0-3 e3 e4a e0n"
# Arguments: GPU CPUS ARM... . WAIT_SESSION=<tmux session> waits for that session to end first.
set -u
cd "$(dirname "$0")/../.."
X=experiments/261129-dem-clock-sweep6
GPU=$1
CPUS=$2
shift 2
SEED=${SEED:-1000}
LOG=$X/outputs/lane_gpu$GPU.log
if [ -n "${WAIT_SESSION:-}" ]; then
  while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do sleep 60; done
fi

done_cells() { grep -l "exec=" "$X/outputs/eval_$1_s$SEED"/*.log 2>/dev/null | grep -vc server.log; }

for ARM in "$@"; do
  for TRY in 1 2 3; do
    [ "$(done_cells "$ARM")" -ge 25 ] && break
    echo "$(date -u) $ARM try $TRY on GPU $GPU" >> "$LOG"
    SEED=$SEED "$X/run.sh" "$ARM" "$GPU" "$CPUS"
  done
  echo "$(date -u) $ARM finished with $(done_cells "$ARM")/25 cells" >> "$LOG"
done
echo "$(date -u) lane done" >> "$LOG"
