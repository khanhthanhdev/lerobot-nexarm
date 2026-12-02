#!/usr/bin/env bash
# Phase 0 tuning grid: the onestep init, then every setting below, spread over $GPUS (all in parallel; the
# toy UNet takes a few hundred MB). Usage: GPUS="4 5" OUT=outputs/grid STEPS=20000 run_grid.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-uv run python}"
GPUS=(${GPUS:-0})
OUT="${OUT:-$HERE/outputs/grid}"
STEPS="${STEPS:-20000}"
EVAL="${EVAL:-1000}"
mkdir -p "$OUT"
export OMP_NUM_THREADS=2

if [ ! -f "$OUT/onestep.pt" ]; then
  CUDA_VISIBLE_DEVICES=${GPUS[0]} $PY "$HERE/toy.py" --mode onestep --steps "$STEPS" --eval-every "$EVAL" \
    --out "$OUT/onestep.json" --save "$OUT/onestep.pt" > "$OUT/onestep.log" 2>&1
fi

# name | flags
SETTINGS=(
  "joint|--update joint"
  "joint_clr4|--update joint --critic-lr-scale 4"
  "alt_k1|--update alternate --critic-steps 1"
  "alt_k5|--update alternate --critic-steps 5"
  "alt_k5_clr2_ema|--update alternate --critic-steps 5 --critic-lr-scale 2 --ema 0.999"
  "alt_k5_n0.1|--update alternate --critic-steps 5 --noise 0.1"
)
i=0
for init in onestep scratch; do
  for entry in "${SETTINGS[@]}"; do
    name="${entry%%|*}_${init}"
    flags="${entry#*|}"
    [ -f "$OUT/$name.json" ] && continue
    init_flag=""
    [ "$init" = onestep ] && init_flag="--init $OUT/onestep.pt"
    gpu=${GPUS[$((i % ${#GPUS[@]}))]}
    i=$((i + 1))
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$gpu $PY "$HERE/toy.py" $flags $init_flag --steps "$STEPS" --eval-every "$EVAL" \
      --out "$OUT/$name.json" > "$OUT/$name.log" 2>&1 &
  done
done
wait
echo "grid done"
