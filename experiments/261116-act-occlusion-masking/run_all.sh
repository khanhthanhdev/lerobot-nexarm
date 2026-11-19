#!/usr/bin/env bash
# Train the variants of README.md one after another on one GPU (about 3.2 h each):
#   GPU=3 bash experiments/261116-act-occlusion-masking/run_all.sh [variant ...]
# A variant whose final checkpoint exists is skipped, so the script can be rerun after a crash. A failed
# variant is logged and the queue moves on to the next one.
set -uo pipefail
cd "$(dirname "$0")/../.."
dir=experiments/261116-act-occlusion-masking
# lerobot-train reads a list flag only as JSON with quoted strings.
masked='--policy.mask_camera_keys=["observation.images.front","observation.images.top"]'

variants=("$@")
[ ${#variants[@]} -gt 0 ] || variants=(baseline patch10 viewdrop patch25 w320)
for variant in "${variants[@]}"; do
  case "$variant" in
    baseline) flags=() ;;
    patch10) flags=("$masked" --policy.mask_patch_ratio=0.1) ;;
    patch25) flags=("$masked" --policy.mask_patch_ratio=0.25) ;;
    viewdrop) flags=("$masked" --policy.mask_view_prob=0.3) ;;
    w320) flags=(--policy.image_width=320) ;;
    *) echo "unknown variant $variant" >&2; continue ;;
  esac
  out=$dir/outputs/$variant
  if [ -d "$out/checkpoints/020000" ]; then echo "skip $variant: done"; continue; fi
  rm -rf "$out"  # lerobot-train refuses an existing output_dir; a partial run restarts from scratch
  echo "$(date '+%F %T') start $variant"
  if CUDA_VISIBLE_DEVICES=${GPU:-0} uv run --no-sync lerobot-train --config_path "$dir/train.yaml" \
    --output_dir "$out" --job_name "261116-act-occlusion-$variant" "${flags[@]}" \
    > "$dir/outputs/$variant.log" 2>&1; then
    echo "$(date '+%F %T') done $variant"
  else
    echo "$(date '+%F %T') FAILED $variant (see outputs/$variant.log)"
  fi
done
