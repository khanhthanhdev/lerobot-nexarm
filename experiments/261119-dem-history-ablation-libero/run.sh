#!/usr/bin/env bash
# Trains one run (nohist or longhist) on one GPU, then evaluates its 100k EMA checkpoint on the four
# LIBERO suites, 50 episodes per task, one lerobot-eval per task (a whole suite per call stalls at the
# server's 60 GB per-user memory limit, see 261118). Skips tasks that already have results.
#   tmux new-session -d -s dem-nohist "experiments/261119-dem-history-ablation-libero/run.sh nohist 5"
set -u
cd "$(dirname "$0")/../.."
RUN=$1
GPU=$2
BATCH=${BATCH:-5}
EXP=experiments/261119-dem-history-ablation-libero/outputs
CKPT=$EXP/train_$RUN/checkpoints/100000/pretrained_model_ema
STATUS=$EXP/$RUN.status
mkdir -p "$EXP/eval_$RUN"
if [ ! -f "$CKPT/model.safetensors" ]; then
  RESUME=()
  CFG=experiments/261119-dem-history-ablation-libero/train_$RUN.yaml
  if [ -d "$EXP/train_$RUN/checkpoints/last" ]; then
    RESUME=(--resume=true)
    CFG=$EXP/train_$RUN/checkpoints/last/pretrained_model/train_config.json
  fi
  echo "$(date -u) training $RUN on GPU $GPU ${RESUME[*]}" >> "$STATUS"
  CUDA_VISIBLE_DEVICES=$GPU .venv/bin/lerobot-train --config_path="$CFG" "${RESUME[@]}" \
    >> "$EXP/train_$RUN.log" 2>&1
  echo "$(date -u) training exit $?" >> "$STATUS"
fi
if [ ! -f "$CKPT/model.safetensors" ]; then
  echo "$(date -u) no $CKPT; not evaluating" >> "$STATUS"
  exit 1
fi
export LIBERO_CONFIG_PATH=$HOME/.libero-hf MUJOCO_GL=egl
for suite in libero_spatial libero_object libero_goal libero_10; do
  for task in 0 1 2 3 4 5 6 7 8 9; do
    out=$EXP/eval_$RUN/$suite/task_$task
    if [ -f "$out/eval_info.json" ]; then continue; fi
    CUDA_VISIBLE_DEVICES=$GPU .venv/bin/lerobot-eval --policy.path="$CKPT" \
      --env.type=libero --env.task=$suite "--env.task_ids=[$task]" --eval.batch_size="$BATCH" \
      --eval.n_episodes=50 --env.max_parallel_tasks=1 --seed=1000 --output_dir="$out" \
      > "$EXP/eval_$RUN/${suite}_task_$task.log" 2>&1
    if [ -f "$out/eval_info.json" ]; then result=ok; else result=FAILED; fi
    echo "$(date -u) $suite task $task $result" >> "$STATUS"
  done
done
done_tasks=$(ls "$EXP"/eval_"$RUN"/*/task_*/eval_info.json 2>/dev/null | wc -l)
if [ "$done_tasks" -eq 40 ]; then
  echo "$(date -u) all suites done" >> "$STATUS"
else
  echo "$(date -u) eval incomplete: $done_tasks of 40 tasks have results" >> "$STATUS"
  exit 1
fi
