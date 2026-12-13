#!/usr/bin/env bash
# Pack everything needed to run SWEEP-80 inference evaluation on another GPU machine
# into a single portable archive with a 1-file executable `./run_eval.sh` at its root.
#
# By default, bundles:
#   - lerobot-nexarm-clock (lean code + pyproject.toml + uv.lock)
#   - SWEEP-Bench (code + outputs/sweep/bg_rc_rcasa.json)
#   - meta/ranges.json (80-task list; avoids downloading the 100GB training dataset)
#   - checkpoints/v3_phaselock and checkpoints/v3_stage2 (EMA weights)
#   - run_eval.sh (1-file executable entrypoint)
#
# Usage:
#   experiments/261202-dem-clock-sweep80/pack_eval.sh
#   experiments/261202-dem-clock-sweep80/pack_eval.sh --out /mnt/disk1/backup_user/25thanh.tk/sweep80_eval_bundle.tar
#   experiments/261202-dem-clock-sweep80/pack_eval.sh --ckpt v3_phaselock=/path/to/pretrained_model_ema
#   experiments/261202-dem-clock-sweep80/pack_eval.sh --no-ckpts --out ~/sweep80_eval_code.tar.gz
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
SWEEP_DIR="${SWEEP_DIR:-$HOME/code/SWEEP-Bench}"
OUT_ROOT="${OUT_ROOT:-/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs}"
RANGES_JSON="${RANGES_JSON:-$HOME/data/sweep_meta/meta/ranges.json}"

# Default to uncompressed .tar when packing 1.7GB safetensors (much faster than gzip)
OUT="${OUT_ROOT}/sweep80_eval_bundle.tar"
NO_CKPTS=0
declare -a CKPT_SPECS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="${2:?--out needs a path}"; shift 2 ;;
    --ckpt) CKPT_SPECS+=("${2:?--ckpt needs NAME=PATH}"); shift 2 ;;
    --no-ckpts) NO_CKPTS=1; shift ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

# Default checkpoints: v3_phaselock (200k EMA) and v3_stage2 (50k EMA) if present
if [ "$NO_CKPTS" = "0" ] && [ ${#CKPT_SPECS[@]} -eq 0 ]; then
  for pair in \
    "v3_phaselock=$OUT_ROOT/train_v3_phaselock_new100m_s1000/checkpoints/200000/pretrained_model_ema" \
    "v3_stage2=$OUT_ROOT/train_v3_stage2_new100m_s1000/checkpoints/050000/pretrained_model_ema"; do
    cpath="${pair#*=}"
    if [ -f "$cpath/model.safetensors" ]; then
      CKPT_SPECS+=("$pair")
    fi
  done
fi

mkdir -p "$(dirname "$OUT")"
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT

echo "1/4 Staging lean lerobot-nexarm-clock..."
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

echo "2/4 Staging SWEEP-Bench & eval metadata..."
mkdir -p "$STAGE/meta"
if [ -d "$SWEEP_DIR" ]; then
  mkdir -p "$STAGE/SWEEP-Bench"
  tar -C "$SWEEP_DIR" \
    --exclude='.git' \
    --exclude='.venv' \
    --exclude='__pycache__' \
    --exclude='outputs' \
    -cf - . | tar -C "$STAGE/SWEEP-Bench" -xf -
  if [ -f "$SWEEP_DIR/outputs/sweep/bg_rc_rcasa.json" ]; then
    mkdir -p "$STAGE/SWEEP-Bench/outputs/sweep"
    cp "$SWEEP_DIR/outputs/sweep/bg_rc_rcasa.json" "$STAGE/SWEEP-Bench/outputs/sweep/bg_rc_rcasa.json"
    cp "$SWEEP_DIR/outputs/sweep/bg_rc_rcasa.json" "$STAGE/meta/bg_rc_rcasa.json"
  fi
fi
if [ -f "$RANGES_JSON" ]; then
  cp "$RANGES_JSON" "$STAGE/meta/ranges.json"
fi

echo "3/4 Staging checkpoints (${#CKPT_SPECS[@]})..."
if [ "$NO_CKPTS" = "0" ] && [ ${#CKPT_SPECS[@]} -gt 0 ]; then
  mkdir -p "$STAGE/checkpoints"
  for spec in "${CKPT_SPECS[@]}"; do
    cname="${spec%%=*}"
    cpath="${spec#*=}"
    if [ ! -f "$cpath/model.safetensors" ]; then
      echo "ERROR: Checkpoint not found at $cpath/model.safetensors" >&2
      exit 1
    fi
    echo "  + $cname ($cpath)"
    mkdir -p "$STAGE/checkpoints/$cname"
    cp -L "$cpath"/* "$STAGE/checkpoints/$cname/"
  done
fi

echo "4/4 Creating 1-file executable entrypoint ./run_eval.sh..."
cat > "$STAGE/run_eval.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
exec "$DIR/lerobot-nexarm-clock/experiments/261202-dem-clock-sweep80/remote/eval_remote.sh" "$@"
EOF
chmod +x "$STAGE/run_eval.sh" "$STAGE/lerobot-nexarm-clock/experiments/261202-dem-clock-sweep80/remote/eval_remote.sh"

echo "Archiving -> $OUT ..."
if [[ "$OUT" == *.tar.gz || "$OUT" == *.tgz ]]; then
  tar -C "$STAGE" -czf "$OUT" .
else
  tar -C "$STAGE" -cf "$OUT" .
fi

SIZE=$(du -h "$OUT" | cut -f1)
echo
echo "Done! Packed eval bundle: $OUT ($SIZE)"
echo
echo "On the remote GPU server:"
echo "  1) Copy archive:"
echo "       scp $OUT user@REMOTE_HOST:~/"
echo "  2) Extract and run everything with 1 executable file:"
if [[ "$OUT" == *.tar.gz || "$OUT" == *.tgz ]]; then
  echo "       mkdir -p ~/sweep80_eval && tar -xzf ~/$(basename "$OUT") -C ~/sweep80_eval && cd ~/sweep80_eval && ./run_eval.sh"
else
  echo "       mkdir -p ~/sweep80_eval && tar -xf ~/$(basename "$OUT") -C ~/sweep80_eval && cd ~/sweep80_eval && ./run_eval.sh"
fi
echo
echo "Tip: preview GPU/task sharding first with: ./run_eval.sh --dry-run"
echo "Tip: if DINOv3 requires HF auth on the new host: HF_TOKEN=hf_xxx ./run_eval.sh"
