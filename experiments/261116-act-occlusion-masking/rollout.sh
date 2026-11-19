#!/usr/bin/env bash
# Roll out one occlusion variant on the rig, at 20 fps for 90 s, recording the Rerun stream (see README.md):
#   bash experiments/261116-act-occlusion-masking/rollout.sh <baseline|patch25|viewdrop> <trial> [extra rollout.py flags]
# Variant names ending in _nofront run the same weights with the front camera blanked.
# N_ACTION_STEPS=20 picks the _n20 model folders (default 50).
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH=$HOME/.local/bin:$PATH
# Record Rerun to the .rrd file only: a live viewer that is missing or falls behind stalls the control loop.
# Watch it afterwards with `uv run rerun outputs/rerun/<file>.rrd`; NEXARM_RERUN_FILE_ONLY=0 shows it live.
export NEXARM_RERUN_FILE_ONLY=${NEXARM_RERUN_FILE_ONLY:-1}
variant=${1:?variant}
trial=${2:?trial number}
shift 2
# Every training episode opens with ~1.8 s (30-60 frames) of idle, so each chunk starts with that much hold.
# Executing only 20 actions per chunk keeps re-planning inside the idle and the arm never starts; 50 gets past it.
model=outputs/models/stack_bowls/act_occl_${variant}_020000_n${N_ACTION_STEPS:-50}
[ -d "$model" ] || { echo "no checkpoint at $model" >&2; exit 1; }
mkdir -p outputs/rerun
# The console output also goes to outputs/rerun/act_occl_<variant>_trial<n>.log.
uv run --no-sync python examples/nexarm/rollout.py \
  --follower-port "${FOLLOWER_PORT:-/dev/ttyUSB1}" \
  --front-cam /dev/v4l/by-id/usb-046d_C270_HD_WEBCAM_E49C2640-video-index0 --front-fourcc MJPG \
  --wrist-cam /dev/v4l/by-id/usb-icSpring_icspring_camera-video-index0 --wrist-fourcc YUYV \
  --policy-path "$model" \
  --fps 20 --duration 90 \
  --rerun-save-path "outputs/rerun/act_occl_${variant}_trial${trial}.rrd" \
  "$@" 2>&1 | tee "outputs/rerun/act_occl_${variant}_trial${trial}.log"
