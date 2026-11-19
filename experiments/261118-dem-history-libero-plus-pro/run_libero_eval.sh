#!/usr/bin/env bash
# Waits for the training run to finish, then evaluates the final EMA checkpoint
# on the four LIBERO suites (50 episodes per task), one GPU worker per suite pair.
# Each lerobot-eval runs a single task: a whole suite builds 10 tasks x BATCH env
# processes up front, which hit this user's 8-CPU / 60 GB cgroup limit and hung.
set -u
cd "$(dirname "$0")/../.."
EXP=experiments/261118-dem-history-libero-plus-pro/outputs
CKPT=$EXP/train/checkpoints/100000/pretrained_model_ema
read -r -a GPUS <<< "${GPUS:-5 6}"
BATCH=${BATCH:-10}
while tmux has-session -t dem-libero-261118 2>/dev/null; do sleep 120; done
if [ ! -f "$CKPT/model.safetensors" ]; then
  echo "$(date -u) training ended without $CKPT; not evaluating" | tee $EXP/eval-libero.status
  exit 1
fi
echo "$(date -u) training done, starting LIBERO eval on GPUs ${GPUS[*]}" | tee $EXP/eval-libero.status
export LIBERO_CONFIG_PATH=$HOME/.libero-hf MUJOCO_GL=egl
run() {
  local gpu=$1 suite=$2 task out
  for task in 0 1 2 3 4 5 6 7 8 9; do
    out=$EXP/eval/libero/$suite/task_$task
    if [ -f "$out/eval_info.json" ]; then continue; fi
    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/lerobot-eval --policy.path=$CKPT \
      --env.type=libero --env.task=$suite "--env.task_ids=[$task]" --eval.batch_size=$BATCH \
      --eval.n_episodes=50 --env.max_parallel_tasks=1 --seed=1000 --output_dir=$out \
      > $EXP/eval/libero/${suite}_task_$task.log 2>&1
    echo "$(date -u) $suite task $task exit $?" >> $EXP/eval-libero.status
  done
}
mkdir -p $EXP/eval/libero
(run "${GPUS[0]}" libero_spatial; run "${GPUS[0]}" libero_goal) &
(run "${GPUS[1]}" libero_object; run "${GPUS[1]}" libero_10) &
wait
echo "$(date -u) all suites done" >> $EXP/eval-libero.status
