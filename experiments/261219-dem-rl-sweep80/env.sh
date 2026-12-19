#!/usr/bin/env bash
# Runs `python ARGS...` from the SWEEP-Bench checkout in the lerobot-nexarm-clock venv (the DEM plugin that
# trained e0, torch 2.11) with SWEEP-Bench and ManiSkill on the path. The first call installs ManiSkill's
# missing dependencies (requirements-maniskill.txt, --no-deps) into outputs/site.
#   experiments/261219-dem-rl-sweep80/env.sh experiments/261219-dem-rl-sweep80/rl_sweep.py train ...
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SWEEP=${SWEEP:-$HOME/code/SWEEP-Bench}
PYTHON=${PYTHON:-$HOME/code/lerobot-nexarm-clock/.venv/bin/python}
SITE=$HERE/outputs/site
if [ ! -f "$SITE/.done" ]; then
  mkdir -p "$SITE"
  "${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}" pip install --python "$PYTHON" --target "$SITE" --no-deps -r "$HERE/requirements-maniskill.txt"
  # openpi-client is not on PyPI; SWEEP-Bench's eval imports it, so take SWEEP-Bench's copy.
  cp -r "$SWEEP/.venv/lib/python3.12/site-packages/openpi_client" "$SITE/"
  touch "$SITE/.done"
fi
SCRIPT=$(realpath "$1")
shift
cd "$SWEEP"  # SWEEP-Bench reads its data/ and outputs/sweep/ relative to the checkout
export PYTHONPATH=$SWEEP:$SITE${PYTHONPATH:+:$PYTHONPATH}
exec "$PYTHON" "$SCRIPT" "$@"
