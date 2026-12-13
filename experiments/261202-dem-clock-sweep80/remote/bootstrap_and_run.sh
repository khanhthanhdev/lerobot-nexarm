#!/usr/bin/env bash
# One-command setup + dataset prep + multi-GPU training + full 80-task eval on a rented GPU server.
#
# Automatically detects available GPUs and CPU cores, sets up `lerobot-nexarm-clock` and `SWEEP-Bench`
# (with all ManiSkill/GSO/PolyHaven/RoboCasa assets), downloads & converts the 80-task dataset, and
# distributes the prioritized experiment ladder across all GPUs in parallel tmux lanes.
#
# Usage:
#   ./experiments/261202-dem-clock-sweep80/bootstrap_and_run.sh
#   HF_TOKEN=hf_xxx ./experiments/261202-dem-clock-sweep80/bootstrap_and_run.sh
#   ./experiments/261202-dem-clock-sweep80/bootstrap_and_run.sh --dry-run
#   ./experiments/261202-dem-clock-sweep80/bootstrap_and_run.sh --gpus 0,1,2,3 --arms "e0 v2_unclamped_mse"
#
# Flags:
#   --dry-run           Print detected hardware, paths, and launch plan without running
#   --skip-env          Skip Python/uv/SWEEP-Bench asset installation
#   --skip-eval-setup   Skip SWEEP-Bench asset/object setup (use with --train-only)
#   --skip-data         Skip prepare_sweep80.py (expects $DATA_DIR/sweep80/meta/info.json)
#   --train-only        Only train & save final checkpoints (skip SWEEP-Bench eval)
#   --gpus "0,1,..."    Comma-separated GPU IDs (default: all GPUs from nvidia-smi)
#   --arms "a1 a2 ..."  Space-separated arms in priority order (default: full 8-arm ladder)
#
# Env overrides:
#   DATA_DIR=$HOME/data                   OUT_ROOT=$HOME/sweep80_outputs
#   SWEEP_DIR=<parent>/SWEEP-Bench        STEPS=200000  HEAD_SIZE=new100m
#   EVAL_SUBSET=80  EVAL_GRID=13          SEED=1000     BATCH_SIZE=32
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PARENT_DIR="$(dirname "$REPO_ROOT")"
X="experiments/261202-dem-clock-sweep80"

DRY_RUN=0
SKIP_ENV=0
SKIP_EVAL_SETUP=0
SKIP_DATA=0
TRAIN_ONLY=0
GPUS_ARG=""
ARMS_STR="${ARMS_STR:-e0 v2_unclamped_mse v2_u v2_obs_mse v2_global v2_unclamped e4a e0n}"

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --skip-env) SKIP_ENV=1; shift ;;
    --skip-eval-setup) SKIP_EVAL_SETUP=1; shift ;;
    --skip-data) SKIP_DATA=1; shift ;;
    --train-only) TRAIN_ONLY=1; shift ;;
    --gpus) GPUS_ARG="${2:?--gpus needs a comma-separated list}"; shift 2 ;;
    --arms) ARMS_STR="${2:?--arms needs a quoted list}"; shift 2 ;;
    -h|--help) sed -n '2,28p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

DATA_DIR="${DATA_DIR:-$HOME/data}"
DATASET_ROOT="${DATASET_ROOT:-$DATA_DIR/sweep80}"
DL_DIR="${DL_DIR:-$DATA_DIR/sweep80_dl}"
OUT_ROOT="${OUT_ROOT:-$HOME/sweep80_outputs}"
SWEEP_DIR="${SWEEP_DIR:-$PARENT_DIR/SWEEP-Bench}"
STEPS="${STEPS:-200000}"
HEAD_SIZE="${HEAD_SIZE:-new100m}"
BATCH_SIZE="${BATCH_SIZE:-32}"
SEED="${SEED:-1000}"
EVAL_SUBSET="${EVAL_SUBSET:-80}"
EVAL_GRID="${EVAL_GRID:-13}"
BG_POOL="${BG_POOL:-passing}"
SAVE_VIDEOS="${SAVE_VIDEOS:-0}"

say() { printf '\n=== %s ===\n' "$*"; }

# 1. Detect GPUs & CPUs
if [ -n "$GPUS_ARG" ]; then
  IFS=',' read -r -a GPU_LIST <<< "$GPUS_ARG"
elif command -v nvidia-smi >/dev/null 2>&1; then
  NUM_GPUS=$(nvidia-smi -L | grep -c '^GPU ' || true)
  if [ "$NUM_GPUS" -lt 1 ]; then
    echo "ERROR: No NVIDIA GPUs detected." >&2
    exit 1
  fi
  mapfile -t GPU_LIST < <(seq 0 $((NUM_GPUS - 1)))
else
  echo "ERROR: nvidia-smi not found (or pass --gpus in --dry-run)." >&2
  exit 1
fi

TOTAL_CPUS=$(nproc)
N_GPUS=${#GPU_LIST[@]}
CPUS_PER_GPU=$(( TOTAL_CPUS / N_GPUS ))
[ "$CPUS_PER_GPU" -lt 1 ] && CPUS_PER_GPU=1
NUM_WORKERS=${NUM_WORKERS:-$(( CPUS_PER_GPU > 4 ? 4 : (CPUS_PER_GPU > 1 ? CPUS_PER_GPU - 1 : 1) ))}

# Distribute arms round-robin across available GPUs.
read -r -a ALL_ARMS <<< "$ARMS_STR"
declare -a LANE_ARMS
for ((i=0; i<N_GPUS; i++)); do LANE_ARMS[$i]=""; done
for idx in "${!ALL_ARMS[@]}"; do
  g=$((idx % N_GPUS))
  LANE_ARMS[$g]="${LANE_ARMS[$g]} ${ALL_ARMS[$idx]}"
done

say "Hardware & Execution Plan"
echo "  Repo:          $REPO_ROOT"
echo "  SWEEP-Bench:   $SWEEP_DIR"
echo "  Dataset:       $DATASET_ROOT"
echo "  Outputs:       $OUT_ROOT"
echo "  GPUs ($N_GPUS):      ${GPU_LIST[*]}"
echo "  CPUs:          $TOTAL_CPUS total -> $CPUS_PER_GPU cores/GPU, num_workers=$NUM_WORKERS"
echo "  Config:        HEAD_SIZE=$HEAD_SIZE STEPS=$STEPS BATCH_SIZE=$BATCH_SIZE SEED=$SEED"
echo "  Eval:          $([ "$TRAIN_ONLY" = "1" ] && echo "DISABLED (--train-only)" || echo "SUBSET=$EVAL_SUBSET GRID=$EVAL_GRID BG_POOL=$BG_POOL")"
for ((i=0; i<N_GPUS; i++)); do
  c_lo=$(( i * CPUS_PER_GPU ))
  c_hi=$(( (i + 1) * CPUS_PER_GPU - 1 ))
  [ "$c_hi" -ge "$TOTAL_CPUS" ] && c_hi=$((TOTAL_CPUS - 1))
  echo "  Lane $i (GPU ${GPU_LIST[$i]}, CPUs ${c_lo}-${c_hi}):${LANE_ARMS[$i]:- (idle)}"
done

if [ "$DRY_RUN" = "1" ]; then
  echo
  echo "[dry-run] Exiting before making changes."
  exit 0
fi

# 2. Environment setup
if [ "$SKIP_ENV" = "0" ]; then
  say "Step 1/4: Installing uv & syncing lerobot-nexarm-clock"
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  if ! command -v tmux >/dev/null 2>&1; then
    echo "WARNING: tmux not found; attempting apt-get install tmux..."
    sudo apt-get update -qq && sudo apt-get install -y -qq tmux ffmpeg || true
  fi
  cd "$REPO_ROOT"
  uv sync --locked --extra dem --extra training

  if [ -n "${HF_TOKEN:-}" ]; then
    uv run --no-sync hf auth login --token "$HF_TOKEN" --add-to-git-credential || true
  fi

  if [ "$TRAIN_ONLY" = "0" ] && [ "$SKIP_EVAL_SETUP" = "0" ]; then
    say "Step 2/4: Setting up SWEEP-Bench & ManiSkill objects"
    if [ ! -d "$SWEEP_DIR" ]; then
      git clone https://github.com/Damin3927/SWEEP-Bench.git "$SWEEP_DIR"
    fi
    cd "$SWEEP_DIR"
    if [ ! -d ".venv" ]; then
      ./scripts/fetch_upstreams.sh
      uv sync
    fi
    # Download backgrounds & objects if manifest does not already pass cleanly.
    if ! .venv/bin/python scripts/merge_mesh_manifests.py --check-only >/dev/null 2>&1; then
      for asset in ReplicaCAD AI2THOR RoboCasa ycb; do
        .venv/bin/python -m mani_skill.utils.download_asset -y "$asset"
      done
      .venv/bin/python scripts/fetch_table_materials.py
      .venv/bin/python scripts/import_objects.py --source gso --limit 1100 --merge
      .venv/bin/python scripts/import_objects.py --source ycb --limit 100 --merge
      .venv/bin/python scripts/import_polyhaven.py --merge
      .venv/bin/python scripts/import_robocasa.py --merge
      .venv/bin/python scripts/split_merged_sets.py --apply
      .venv/bin/python scripts/reclassify_roles.py --apply
      .venv/bin/python scripts/rehull_collisions.py --ids-file data/rehull_convex_hull_ids.txt --apply
      .venv/bin/python scripts/merge_mesh_manifests.py --check-only
    else
      echo "SWEEP-Bench mesh catalog already 100% present."
    fi
  fi
fi

# 3. Dataset download & conversion
if [ "$SKIP_DATA" = "0" ]; then
  say "Step 3/4: Preparing 80-task SWEEP-Bench dataset -> $DATASET_ROOT"
  if [ -f "$DATASET_ROOT/meta/info.json" ]; then
    echo "Dataset already present at $DATASET_ROOT; skipping conversion."
  else
    cd "$REPO_ROOT"
    mkdir -p "$DATA_DIR"
    uv run --no-sync python "$X/prepare_sweep80.py" \
      --out "$DATASET_ROOT" \
      --dl-dir "$DL_DIR" \
      --meta-dir "$DATA_DIR/sweep_meta" \
      --download-workers 16 \
      --encoder-threads 8
  fi
fi

# 4. Launch prioritized parallel GPU lanes
say "Step 4/4: Launching parallel GPU lanes in tmux"
cd "$REPO_ROOT"
mkdir -p "$OUT_ROOT"

for ((i=0; i<N_GPUS; i++)); do
  arms_i="${LANE_ARMS[$i]# }"
  [ -z "$arms_i" ] && continue
  gpu="${GPU_LIST[$i]}"
  c_lo=$(( i * CPUS_PER_GPU ))
  c_hi=$(( (i + 1) * CPUS_PER_GPU - 1 ))
  [ "$c_hi" -ge "$TOTAL_CPUS" ] && c_hi=$((TOTAL_CPUS - 1))
  cpus="${c_lo}-${c_hi}"
  sess="s80-gpu${gpu}"

  if tmux has-session -t "$sess" 2>/dev/null; then
    echo "WARNING: tmux session $sess already exists; skipping."
    continue
  fi

  if [ "$TRAIN_ONLY" = "1" ]; then
    # Train-only wrapper over the lane's arms
    cmd="cd '$REPO_ROOT' && export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false; "
    for arm in $arms_i; do
      cmd+="SEED=$SEED STEPS=$STEPS HEAD_SIZE=$HEAD_SIZE NUM_WORKERS=$NUM_WORKERS BATCH_SIZE=$BATCH_SIZE EVAL_SUBSET=0 DATASET_ROOT='$DATASET_ROOT' OUT_ROOT='$OUT_ROOT' '$X/run.sh' '$arm' '$gpu' '$cpus' || true; "
    done
  else
    cmd="SWEEP='$SWEEP_DIR' SEED=$SEED STEPS=$STEPS HEAD_SIZE=$HEAD_SIZE NUM_WORKERS=$NUM_WORKERS BATCH_SIZE=$BATCH_SIZE EVAL_SUBSET=$EVAL_SUBSET EVAL_GRID=$EVAL_GRID BG_POOL='$BG_POOL' SAVE_VIDEOS=$SAVE_VIDEOS DATASET_ROOT='$DATASET_ROOT' OUT_ROOT='$OUT_ROOT' '$X/queue.sh' '$gpu' '$cpus' $arms_i"
  fi
  tmux new-session -d -s "$sess" "$cmd"
  echo "Started tmux session $sess (GPU $gpu, CPUs $cpus): $arms_i"
done

echo
echo "All lanes launched! Monitor with:"
echo "  tmux ls"
echo "  tail -f $OUT_ROOT/lane_gpu*.log"
echo "  cat $OUT_ROOT/results_summary.txt"
