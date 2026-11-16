#!/usr/bin/env bash
# Phase 0 grid: Plan-Bind D1 (planbind preset) × latency × commit rule × bottom-bowl shift, on one GPU.
#
# usage: experiments/261115-planbind-latency-bowl-shift/run_grid.sh [outputs subdir]
# env: N_EVAL (50), JOBS (parallel eval processes, 4), GPU (0), SIM_ROOT (checkout whose sim and policy code
#      run; default the worktree at e8a9b951, the D2-era sim the checkpoint was trained for), SEED (1000000), LATENCIES ("0 3 6 9"),
#      SHIFTS ("0 0.03 0.06"). Finished cells (eval_info.json present) are skipped, so rerun to resume.
set -euo pipefail

EXP_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$EXP_DIR/../.." && pwd)"
SIM_ROOT=${SIM_ROOT:-$REPO-d2sim}
cd "$REPO"
OUT="$EXP_DIR/outputs/${1:-grid}"
N_EVAL=${N_EVAL:-50} JOBS=${JOBS:-4} SEED=${SEED:-1000000}
LATENCIES=${LATENCIES:-"0 3 6 9"} SHIFTS=${SHIFTS:-"0 0.03 0.06"}
# Without the thread caps each process takes about 10 cores and four run 6x slower.
export CUDA_VISIBLE_DEVICES=${GPU:-0} MUJOCO_GL=egl OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
POLICY="$REPO/outputs/models/stack_bowls/planbind"  # infer_hub_policy.py planbind --download-only
[ -f "$POLICY/model.safetensors" ] || uv run python examples/nexarm/infer_hub_policy.py planbind --download-only

# The same arguments infer_hub_policy.py planbind passes to lerobot-nexarm-eval, plus the cell's.
cell() {
  local name=$1 dir="$OUT/$1"
  shift
  [ -f "$dir/eval_info.json" ] && { echo "skip $name"; return; }
  rm -rf "$dir" && mkdir -p "$dir"
  local start=$SECONDS
  (cd "$SIM_ROOT" && uv run python "$EXP_DIR/eval_cell.py" --policy.path="$POLICY" --policy.device=cuda --env.type=nexarm \
    --env.task=NexArmStackBowls-v0 --env.fps=30 --env.stack_order=red,blue,black \
    --eval.n_episodes="$N_EVAL" --eval.batch_size=1 --seed="$SEED" --output_dir="$dir" "$@") \
    > "$dir/eval.log" 2>&1 || { echo "FAILED $name (see $dir/eval.log)"; return; }
  echo "$((SECONDS - start))" > "$dir/wall_s"
  echo "done $name in $((SECONDS - start)) s"
}

cells=()
for s in $SHIFTS; do
  for l in $LATENCIES; do
    for c in latency none; do
      [ "$l" = 0 ] && [ "$c" = none ] && continue  # identical to commit=latency at L=0
      cells+=("L${l}_${c}_S${s} --policy.planbind_latency=$l --policy.planbind_commit=$c --env.bowl_shift_m=$s")
    done
  done
done
echo "$(date) sim $(git -C "$SIM_ROOT" rev-parse --short HEAD), ${#cells[@]} cells, $N_EVAL episodes, $JOBS at a time, GPU $CUDA_VISIBLE_DEVICES -> $OUT"
for spec in "${cells[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n || true; done
  # shellcheck disable=SC2086
  cell $spec &
done
wait
echo "$(date) all cells finished"
