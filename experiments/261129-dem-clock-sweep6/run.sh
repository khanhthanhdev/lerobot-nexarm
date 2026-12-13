#!/usr/bin/env bash
# Trains one arm of the Clock-DEM ladder on one GPU, then evaluates its EMA checkpoint on SWEEP-Bench:
# 5 tasks x (0.10, 0.20, 0.30, 0.40 m/s, static) x 20 episodes, seed 1000, the background pool of the
# planbind runs. Resumes training from checkpoints/last and skips evaluated cells when restarted.
#   tmux new-session -d -s clk-e0 "experiments/261129-dem-clock-sweep6/run.sh e0 3 0-3"
# Arguments: ARM GPU CPUS (taskset list; the server allows 8 CPUs for two runs). SEED=1001 for round B.
set -u
cd "$(dirname "$0")/../.."
ARM=$1
GPU=$2
CPUS=$3
SEED=${SEED:-1000}
PORT=$((8100 + GPU))
SWEEP=${SWEEP:-$HOME/code/SWEEP-Bench}
X=experiments/261129-dem-clock-sweep6
case $ARM in
  e0n) FLAGS=(--policy.env_state_as_proprio=false) ;;
  e0) FLAGS=() ;;
  e1) FLAGS=(--policy.action_param=action) ;;
  e2) FLAGS=(--policy.action_param=action --policy.action_mse_weight=1.0) ;;
  e3) FLAGS=(--policy.action_param=curve --policy.action_mse_weight=1.0) ;;
  e4a) FLAGS=(--policy.action_param=curve --policy.clock=conditioned --policy.action_mse_weight=1.0) ;;
  e4ga) FLAGS=(--policy.action_param=curve --policy.clock=global --policy.action_mse_weight=1.0) ;;
  e4b) FLAGS=(--policy.action_param=curve --policy.clock=conditioned --policy.action_mse_weight=1.0
    --policy.clock_align_weight=1.0 --policy.curve_align_weight=1.0) ;;
  e4g) FLAGS=(--policy.action_param=curve --policy.clock=global --policy.action_mse_weight=1.0
    --policy.clock_align_weight=1.0 --policy.curve_align_weight=1.0) ;;
  v2_u) FLAGS=(--policy.action_param=curve_vel --policy.clock=uniform --policy.curve_exclude_dims='[7]') ;;
  v2_obs) FLAGS=(--policy.action_param=curve_vel --policy.clock=obs --policy.curve_exclude_dims='[7]') ;;
  v2_obs_mse) FLAGS=(--policy.action_param=curve_vel --policy.clock=obs --policy.curve_exclude_dims='[7]'
    --policy.action_mse_weight=1.0) ;;
  v2_unclamped) FLAGS=(--policy.action_param=curve_vel --policy.clock=obs --policy.curve_exclude_dims='[7]'
    --policy.clock_horizon_min=0.25) ;;
  v2_unclamped_mse) FLAGS=(--policy.action_param=curve_vel --policy.clock=obs --policy.curve_exclude_dims='[7]'
    --policy.clock_horizon_min=0.25 --policy.action_mse_weight=1.0) ;;
  v2_global) FLAGS=(--policy.action_param=curve_vel --policy.clock=global --policy.curve_exclude_dims='[7]'
    --policy.clock_horizon_min=0.25) ;;
  *) echo "unknown arm $ARM" && exit 2 ;;
esac
RUN=${ARM}_s$SEED
OUT=$X/outputs/train_$RUN
CKPT=$OUT/checkpoints/060000/pretrained_model_ema
EVAL=$X/outputs/eval_$RUN
STATUS=$X/outputs/$RUN.status
mkdir -p "$EVAL"
if [ ! -f "$CKPT/model.safetensors" ]; then
  if [ -d "$OUT/checkpoints/last" ]; then
    ARGS=(--config_path="$OUT/checkpoints/last/pretrained_model/train_config.json" --resume=true)
  else
    ARGS=(--config_path=$X/base.yaml --output_dir="$OUT" --job_name="clockdem-$RUN" --seed="$SEED" "${FLAGS[@]}")
  fi
  echo "$(date -u) training $RUN on GPU $GPU, CPUs $CPUS" >> "$STATUS"
  CUDA_VISIBLE_DEVICES=$GPU taskset -c "$CPUS" .venv/bin/lerobot-train "${ARGS[@]}" >> "$X/outputs/train_$RUN.log" 2>&1
  rc=$?
  echo "$(date -u) training exit $rc" >> "$STATUS"
fi
if [ ! -f "$CKPT/model.safetensors" ]; then
  echo "$(date -u) no $CKPT; not evaluating" >> "$STATUS"
  exit 1
fi
# Keep only the final checkpoint (1.6 GB per model with the frozen NeoBERT).
find "$OUT/checkpoints" -mindepth 1 -maxdepth 1 -type d -name '0*' ! -name 060000 -exec rm -rf {} +

STATUS=$(realpath "$STATUS")
TIMING=$EVAL/timing.txt CUDA_VISIBLE_DEVICES=$GPU taskset -c "$CPUS" \
  ~/.local/bin/uv run --no-sync --with msgpack --with websockets python $X/serve_policy.py "$CKPT" "$PORT" \
  > "$EVAL/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
for _ in $(seq 1 60); do grep -q serving "$EVAL/server.log" && break; sleep 5; done
EVAL=$(realpath "$EVAL")
cd "$SWEEP"
# The server rejects clients without the speed token when the checkpoint is speed-conditioned (all arms but e0n).
SPEED_ARGS=(--speed-token)
[ "$ARM" = e0n ] && SPEED_ARGS=()
for T in AppleGrasp DivertPick FruitDrop HexSocket NamedPick; do
  for V in 0.10 0.20 0.30 0.40 static; do
    name=${T}_$V
    [ -f "$EVAL/$name.log" ] && grep -q "exec=" "$EVAL/$name.log" && continue
    if [ "$V" = static ]; then args=(--task "Static${T}-v0"); else args=(--task "Conveyor${T}-v0" --speed-range "$V" "$V"); fi
    CUDA_VISIBLE_DEVICES=$GPU taskset -c "$CPUS" timeout 3600 .venv/bin/python scripts/eval.py --policy openpi \
      --port "$PORT" --randomize --seed 1000 --num-episodes 20 --background-pool outputs/sweep/bg_rc_rcasa.json \
      --video-dir "$EVAL/$name" "${args[@]}" "${SPEED_ARGS[@]}" > "$EVAL/$name.log" 2>&1
    rc=$?
    echo "$(date -u) $name exit $rc" >> "$STATUS"
  done
done
echo "$(date -u) eval done" >> "$STATUS"
