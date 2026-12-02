#!/usr/bin/env bash
# Prints successes per cell (of 20) for every evaluated arm, and the moving-belt rates:
# all 5 tasks (400 episodes) and without FruitDrop (320).
cd "$(dirname "$0")/outputs" || exit 1
SEED=${SEED:-1000}
for d in eval_*_s$SEED; do
  arm=${d#eval_}
  arm=${arm%_s$SEED}
  echo "== $arm"
  tot=0
  nofd=0
  cells=0
  for T in AppleGrasp DivertPick FruitDrop HexSocket NamedPick; do
    printf "  %-11s" "$T"
    for V in 0.10 0.20 0.30 0.40 static; do
      f=$d/${T}_$V.log
      if grep -q "exec=" "$f" 2>/dev/null; then
        n=$(grep -c '"success": true' "$f")
        cells=$((cells + 1))
        if [ "$V" != static ]; then
          tot=$((tot + n))
          [ "$T" != FruitDrop ] && nofd=$((nofd + n))
        fi
      else
        n=-
      fi
      printf " %3s" "$n"
    done
    echo
  done
  echo "  cells $cells/25  moving $tot/400  moving-noFruitDrop $nofd/320"
done
