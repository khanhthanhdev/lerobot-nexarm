#!/usr/bin/env bash
# Pack the lean codebase + Clock-DEM v2 + SWEEP-80 training/eval scripts into a portable tarball
# ready to copy to any rented GPU server.
#
# Usage:
#   experiments/261202-dem-clock-sweep80/pack.sh
#   experiments/261202-dem-clock-sweep80/pack.sh --out /tmp/sweep80_bundle.tar.gz
#   experiments/261202-dem-clock-sweep80/pack.sh --with-sweep-bench
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
OUT="${HOME}/sweep80_bundle.tar.gz"
WITH_SWEEP_BENCH=0

while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="${2:?--out needs a path}"; shift 2 ;;
    --with-sweep-bench) WITH_SWEEP_BENCH=1; shift ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$(dirname "$OUT")"
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/lerobot-nexarm-clock"
tar -C "$REPO_ROOT" \
  --exclude='.git' \
  --exclude='.venv' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='outputs' \
  --exclude='outputs/*' \
  --exclude='wandb' \
  --exclude='.pytest_cache' \
  --exclude='.mypy_cache' \
  --exclude='.ruff_cache' \
  --exclude='.amp' \
  --exclude='data' \
  --exclude='logs' \
  --exclude='.cache' \
  --exclude='sim/assets' \
  --exclude='firmware' \
  --exclude='media' \
  --exclude='hardware' \
  --exclude='experiments/*/outputs' \
  -cf - . | tar -C "$STAGE/lerobot-nexarm-clock" -xf -

if [ "$WITH_SWEEP_BENCH" = "1" ] && [ -d "$HOME/code/SWEEP-Bench" ]; then
  echo "Including SWEEP-Bench codebase (excluding .venv and outputs)..."
  mkdir -p "$STAGE/SWEEP-Bench"
  tar -C "$HOME/code/SWEEP-Bench" \
    --exclude='.git' \
    --exclude='.venv' \
    --exclude='__pycache__' \
    --exclude='outputs' \
    -cf - . | tar -C "$STAGE/SWEEP-Bench" -xf -
fi

tar -C "$STAGE" -czf "$OUT" .
SIZE=$(du -h "$OUT" | cut -f1)
echo "Packed bundle: $OUT ($SIZE)"
echo
echo "Deploy & run on a fresh rented GPU server in one command:"
echo "  1) Copy bundle:"
echo "       scp $OUT user@BIG_SERVER:~/"
echo "  2) On BIG_SERVER, unpack and run everything (env + data + train + 80-task eval):"
echo "       mkdir -p ~/sweep80_run && tar -xzf ~/$(basename "$OUT") -C ~/sweep80_run && \\"
echo "       HF_TOKEN=<your_hf_token> ~/sweep80_run/lerobot-nexarm-clock/experiments/261202-dem-clock-sweep80/remote/bootstrap_and_run.sh"
