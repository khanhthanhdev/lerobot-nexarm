#!/usr/bin/env bash
# One-file executable for setting up and running multi-GPU SWEEP-80 inference evaluation
# on any fresh Linux GPU machine (zero training dataset download required).
#
# Automatically detects all GPUs & CPU cores, installs uv/SWEEP-Bench/ManiSkill assets
# (with resumable aria2c/curl for RoboCasa), and shards the 80 tasks across all GPUs in
# parallel tmux lanes for fast, resumable evaluation.
#
# Usage:
#   ./run_eval.sh                                              # auto-discover bundle checkpoints, all GPUs, g13
#   ./run_eval.sh --dry-run                                    # print detected GPUs, checkpoints & shard plan
#   ./run_eval.sh --gpus 0,1,2,3 --grid 13 --subset 80
#   ./run_eval.sh --ckpt v3_phaselock=/path/to/pretrained_model_ema --ckpt v3_stage2=/path/to/pretrained_model_ema
#   PHASE_LOCK=0 ./run_eval.sh --gpus 0,1 --subset 20 --grid 5 # open-loop diagnostic
#
# Flags:
#   --gpus "0,1,..."       Comma-separated GPU IDs (default: all GPUs from nvidia-smi)
#   --ckpt NAME=PATH       Checkpoint to evaluate (repeatable; default: all dirs in <bundle>/checkpoints/*)
#   --grid 13|5            Speed grid: 13 (official 0.10..0.40) or 5 (0.10..0.40 + static) [default: 13]
#   --subset 80|40|20|5    Task subset [default: 80]
#   --out-dir DIR          Output directory for eval logs & summary [default: $BUNDLE_ROOT/eval_outputs]
#   --bg-pool PATH         Background pool JSON or "passing" [default: outputs/sweep/bg_rc_rcasa.json]
#   --skip-setup           Skip uv / SWEEP-Bench / ManiSkill asset setup
#   --no-tmux              Run in foreground (only recommended for 1 GPU)
#   --dry-run              Print plan and exit without making changes
#
# Env overrides:
#   HF_TOKEN=...           Hugging Face token (if needed for gated backbones like DINOv3)
#   PHASE_LOCK=1           1=closed-loop PhaseLock (default), 0=open-loop chunk eval
#   LATENCY_STEPS=0        Simulated inference latency steps
#   REPLAN_ERR_THRESH=...  Override phase_servo_replan_err_threshold
#   CLOCK_OVERRIDE=none    none|uniform|demo_mean
#   SAVE_VIDEOS=0          Set to 1 to save rollout mp4 videos
#   EVAL_SPEEDS="..."      Custom space-separated speed list (overrides --grid)
set -euo pipefail

SCRIPT_PATH="$(realpath "$0")"
SCRIPT_DIR="$(dirname "$SCRIPT_PATH")"

# Resolve REPO_ROOT and BUNDLE_ROOT whether invoked as ./run_eval.sh or experiments/.../eval_remote.sh
if [ -d "$SCRIPT_DIR/lerobot-nexarm-clock" ]; then
  BUNDLE_ROOT="$SCRIPT_DIR"
  REPO_ROOT="$BUNDLE_ROOT/lerobot-nexarm-clock"
elif [ -f "$SCRIPT_DIR/../../../pyproject.toml" ]; then
  REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
  BUNDLE_ROOT="$(dirname "$REPO_ROOT")"
elif [ -f "$SCRIPT_DIR/../../pyproject.toml" ]; then
  REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
  BUNDLE_ROOT="$(dirname "$REPO_ROOT")"
else
  echo "ERROR: Cannot locate lerobot-nexarm-clock repo from $SCRIPT_PATH" >&2
  exit 1
fi

SWEEP_DIR="${SWEEP_DIR:-$BUNDLE_ROOT/SWEEP-Bench}"
OUT_ROOT="${OUT_ROOT:-$BUNDLE_ROOT/eval_outputs}"
EVAL_GRID="${EVAL_GRID:-13}"
EVAL_SUBSET="${EVAL_SUBSET:-80}"
BG_POOL="${BG_POOL:-outputs/sweep/bg_rc_rcasa.json}"
SAVE_VIDEOS="${SAVE_VIDEOS:-0}"
PHASE_LOCK="${PHASE_LOCK:-1}"
LATENCY_STEPS="${LATENCY_STEPS:-0}"
CLOCK_OVERRIDE="${CLOCK_OVERRIDE:-none}"
REPLAN_ERR_THRESH="${REPLAN_ERR_THRESH:-}"
EVAL_SPEEDS="${EVAL_SPEEDS:-}"

GPUS_ARG=""
SKIP_SETUP=0
DRY_RUN=0
USE_TMUX=1
declare -a CKPT_SPECS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --gpus) GPUS_ARG="${2:?--gpus needs a comma-separated list}"; shift 2 ;;
    --ckpt) CKPT_SPECS+=("${2:?--ckpt needs NAME=PATH}"); shift 2 ;;
    --grid) EVAL_GRID="${2:?--grid needs 5 or 13}"; shift 2 ;;
    --subset) EVAL_SUBSET="${2:?--subset needs 5|20|40|80}"; shift 2 ;;
    --out-dir) OUT_ROOT="${2:?--out-dir needs a path}"; shift 2 ;;
    --bg-pool) BG_POOL="${2:?--bg-pool needs a path}"; shift 2 ;;
    --skip-setup) SKIP_SETUP=1; shift ;;
    --no-tmux) USE_TMUX=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,37p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

say() { printf '\n=== %s ===\n' "$*"; }

# 1. Resolve speeds
if [ -n "$EVAL_SPEEDS" ]; then
  read -r -a SPEEDS <<< "$EVAL_SPEEDS"
  GRID_TAG="custom"
elif [ "$EVAL_GRID" = "13" ]; then
  SPEEDS=(0.10 0.125 0.15 0.175 0.20 0.225 0.25 0.275 0.30 0.325 0.35 0.375 0.40)
  GRID_TAG="g13"
elif [ "$EVAL_GRID" = "5" ]; then
  SPEEDS=(0.10 0.20 0.30 0.40 static)
  GRID_TAG="g5"
else
  echo "ERROR: Unknown EVAL_GRID=$EVAL_GRID (use 5 or 13, or set EVAL_SPEEDS)" >&2
  exit 2
fi

# 2. Discover checkpoints
if [ ${#CKPT_SPECS[@]} -eq 0 ]; then
  if [ -d "$BUNDLE_ROOT/checkpoints" ]; then
    for d in "$BUNDLE_ROOT/checkpoints"/*; do
      [ -d "$d" ] || continue
      if [ -f "$d/model.safetensors" ]; then
        CKPT_SPECS+=("$(basename "$d")=$d")
      elif [ -f "$d/pretrained_model_ema/model.safetensors" ]; then
        CKPT_SPECS+=("$(basename "$d")=$d/pretrained_model_ema")
      fi
    done
  fi
fi

if [ ${#CKPT_SPECS[@]} -eq 0 ]; then
  echo "ERROR: No checkpoints found. Pass --ckpt NAME=/path/to/pretrained_model_ema or place them in $BUNDLE_ROOT/checkpoints/<name>/" >&2
  exit 1
fi

declare -a CKPT_NAMES=()
declare -a CKPT_PATHS=()
for spec in "${CKPT_SPECS[@]}"; do
  if [[ "$spec" == *=* ]]; then
    cname="${spec%%=*}"
    cpath="${spec#*=}"
  else
    cpath="$spec"
    cname="$(basename "$cpath")"
  fi
  cpath="$(realpath "$cpath")"
  if [ ! -f "$cpath/model.safetensors" ]; then
    echo "ERROR: model.safetensors not found in $cpath" >&2
    exit 1
  fi
  CKPT_NAMES+=("$cname")
  CKPT_PATHS+=("$cpath")
done

# 3. Detect GPUs & CPUs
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

say "SWEEP-80 Remote Inference Eval Plan"
echo "  Bundle root:   $BUNDLE_ROOT"
echo "  Repo root:     $REPO_ROOT"
echo "  SWEEP-Bench:   $SWEEP_DIR"
echo "  Outputs:       $OUT_ROOT"
echo "  GPUs ($N_GPUS):      ${GPU_LIST[*]} ($TOTAL_CPUS CPUs -> $CPUS_PER_GPU cores/GPU)"
echo "  Grid / Subset: $GRID_TAG (${#SPEEDS[@]} speeds) x $EVAL_SUBSET tasks (sharded across $N_GPUS GPUs)"
echo "  BG pool:       $BG_POOL"
echo "  Policy flags:  PHASE_LOCK=$PHASE_LOCK LATENCY_STEPS=$LATENCY_STEPS CLOCK_OVERRIDE=$CLOCK_OVERRIDE REPLAN_ERR_THRESH=${REPLAN_ERR_THRESH:-default}"
echo "  Checkpoints (${#CKPT_NAMES[@]}):"
for i in "${!CKPT_NAMES[@]}"; do
  echo "    - ${CKPT_NAMES[$i]}: ${CKPT_PATHS[$i]}"
done

if [ "$DRY_RUN" = "1" ]; then
  echo
  echo "[dry-run] Plan verified. Exiting without making changes."
  exit 0
fi

# 4. Environment & asset setup
download_robocasa() {
  local rc_dir="$HOME/.maniskill/data/scene_datasets/robocasa_dataset"
  local check_file="$rc_dir/assets/scenes/kitchen_styles/scandanavian.yaml"
  if [ -f "$check_file" ]; then
    echo "RoboCasa already present at $rc_dir"
    return 0
  fi
  mkdir -p "$rc_dir"
  local url="https://huggingface.co/datasets/haosulab/RoboCasa/resolve/main/robocasa_dataset.zip"
  local zip_path="/tmp/robocasa_dataset.zip"
  echo "Downloading RoboCasa (3.48 GB) with resumable transfer..."
  if command -v aria2c >/dev/null 2>&1; then
    for i in $(seq 1 30); do
      aria2c -x 8 -s 8 -c --max-tries=5 --retry-wait=2 --lowest-speed-limit=50K --timeout=15 \
        -d /tmp -o robocasa_dataset.zip "$url" && break
      echo "aria2c resume attempt $i..."
      sleep 2
    done
  else
    for i in $(seq 1 50); do
      curl -fL -C - --connect-timeout 15 --speed-time 20 --speed-limit 50000 \
        -o "$zip_path" "$url" && break
      echo "curl resume attempt $i..."
      sleep 2
    done
  fi
  unzip -q -o "$zip_path" -d "$rc_dir"
  rm -f "$zip_path" /tmp/robocasa_dataset.zip.aria2
  if [ -d "$rc_dir/robocasa_dataset" ]; then
    mv "$rc_dir/robocasa_dataset"/* "$rc_dir"/
    rmdir "$rc_dir/robocasa_dataset"
  fi
  if [ ! -f "$check_file" ]; then
    echo "ERROR: RoboCasa extraction incomplete ($check_file missing)" >&2
    exit 1
  fi
  echo "RoboCasa ready."
}

if [ "$SKIP_SETUP" = "0" ]; then
  say "Step 1/3: Installing uv & syncing lerobot-nexarm-clock"
  export PATH="$HOME/.local/bin:$PATH"
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  for pkg in tmux unzip ffmpeg aria2c; do
    if ! command -v "$pkg" >/dev/null 2>&1; then
      apt_pkg="$pkg"
      [ "$pkg" = "aria2c" ] && apt_pkg="aria2"
      echo "Installing missing system package: $apt_pkg"
      sudo apt-get update -qq && sudo apt-get install -y -qq "$apt_pkg" || true
    fi
  done

  cd "$REPO_ROOT"
  uv sync --locked --extra dem
  uv pip install --python "$REPO_ROOT/.venv/bin/python" msgpack websockets

  if [ -n "${HF_TOKEN:-}" ]; then
    "$REPO_ROOT/.venv/bin/hf" auth login --token "$HF_TOKEN" --add-to-git-credential || true
  fi

  say "Step 2/3: Setting up SWEEP-Bench & ManiSkill eval assets"
  if [ ! -d "$SWEEP_DIR" ]; then
    git clone https://github.com/Damin3927/SWEEP-Bench.git "$SWEEP_DIR"
  fi
  if [ -f "$BUNDLE_ROOT/meta/bg_rc_rcasa.json" ] && [ ! -f "$SWEEP_DIR/outputs/sweep/bg_rc_rcasa.json" ]; then
    mkdir -p "$SWEEP_DIR/outputs/sweep"
    cp "$BUNDLE_ROOT/meta/bg_rc_rcasa.json" "$SWEEP_DIR/outputs/sweep/bg_rc_rcasa.json"
  fi
  cd "$SWEEP_DIR"
  if [ ! -d ".venv" ]; then
    ./scripts/fetch_upstreams.sh
    uv sync
  fi

  # Ensure ReplicaCAD & RoboCasa scene datasets are present
  if [ ! -f "$HOME/.maniskill/data/scene_datasets/replica_cad_dataset/configs/scenes/v3_sc0_staging_00.scene_instance.json" ]; then
    yes | .venv/bin/python -m mani_skill.utils.download_asset -y ReplicaCAD
  fi
  download_robocasa
  if [ "$BG_POOL" = "passing" ] && [ ! -d "$HOME/.maniskill/data/scene_datasets/ai2thor" ]; then
    yes | .venv/bin/python -m mani_skill.utils.download_asset -y AI2THOR
  fi

  # Ensure object meshes & table materials are present
  if ! .venv/bin/python scripts/merge_mesh_manifests.py --check-only >/dev/null 2>&1; then
    yes | .venv/bin/python -m mani_skill.utils.download_asset -y ycb || true
    .venv/bin/python scripts/fetch_table_materials.py
    .venv/bin/python scripts/import_objects.py --source gso --limit 1100 --merge
    .venv/bin/python scripts/import_objects.py --source ycb --limit 100 --merge
    .venv/bin/python scripts/import_polyhaven.py --merge
    .venv/bin/python scripts/import_robocasa.py --merge
    .venv/bin/python scripts/split_merged_sets.py --apply
    .venv/bin/python scripts/reclassify_roles.py --apply
    .venv/bin/python scripts/rehull_collisions.py --ids-file data/rehull_convex_hull_ids.txt --apply
    .venv/bin/python scripts/merge_mesh_manifests.py --check-only || true
  else
    echo "SWEEP-Bench mesh catalog already complete."
  fi
fi

# 5. Resolve 80-task list
RANGES_JSON=""
for cand in \
  "$BUNDLE_ROOT/meta/ranges.json" \
  "$HOME/data/sweep_meta/meta/ranges.json" \
  "$REPO_ROOT/experiments/261202-dem-clock-sweep80/ranges.json"; do
  if [ -f "$cand" ]; then
    RANGES_JSON="$cand"
    break
  fi
done

mkdir -p "$OUT_ROOT"
TASK_FILE="$OUT_ROOT/.tasks_sub${EVAL_SUBSET}.txt"
"$SWEEP_DIR/.venv/bin/python" - "$EVAL_SUBSET" "$SWEEP_DIR/data/task_subsets.json" "$RANGES_JSON" > "$TASK_FILE" <<'PY'
import json, sys
subset, subsets_path, ranges_path = sys.argv[1], sys.argv[2], sys.argv[3]
if subset == "5":
    tasks = ["ConveyorAppleGrasp-v0", "ConveyorDivertPick-v0", "ConveyorFruitDrop-v0", "ConveyorHexSocket-v0", "ConveyorNamedPick-v0"]
elif subset in ("20", "40"):
    tasks = json.load(open(subsets_path))[subset]
elif subset == "80":
    if ranges_path:
        tasks = [r["gym_id"] for r in json.load(open(ranges_path))]
    else:
        import gymnasium as gym
        import sweep_bench  # noqa: F401
        tasks = sorted(k for k in gym.registry if k.startswith("Conveyor") and k.endswith("-v0"))
else:
    raise SystemExit(f"Unknown EVAL_SUBSET={subset!r}; use 5, 20, 40, or 80")
for t in tasks:
    print(t)
PY

N_TASKS=$(wc -l < "$TASK_FILE")
echo "Resolved $N_TASKS tasks -> $TASK_FILE"

# 6. Generate per-GPU worker script & launch sharded eval across all GPUs
say "Step 3/3: Launching sharded evaluation across $N_GPUS GPU(s)"

WORKER_SCRIPT="$OUT_ROOT/.eval_worker.sh"
cat > "$WORKER_SCRIPT" <<'WORKER_EOF'
#!/usr/bin/env bash
set -u
SHARD_IDX=$1
NUM_SHARDS=$2
GPU=$3
CPUS=$4
shift 4

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

PORT=$((8200 + GPU))
mapfile -t ALL_TASKS < "$TASK_FILE"
read -r -a SPEEDS <<< "$SPEEDS_STR"

# Select this GPU's task shard (round-robin for balanced difficulty)
SHARD_TASKS=()
for idx in "${!ALL_TASKS[@]}"; do
  if [ $((idx % NUM_SHARDS)) -eq "$SHARD_IDX" ]; then
    SHARD_TASKS+=("${ALL_TASKS[$idx]}")
  fi
done

echo "[GPU $GPU shard $SHARD_IDX/$NUM_SHARDS] Assigned ${#SHARD_TASKS[@]} tasks, ${#SPEEDS[@]} speeds"

for spec in "$@"; do
  NAME="${spec%%=*}"
  CKPT="${spec#*=}"

  SUFFIX=""
  [ "$PHASE_LOCK" = "0" ] && SUFFIX="${SUFFIX}_openloop"
  [ "$LATENCY_STEPS" != "0" ] && SUFFIX="${SUFFIX}_lat${LATENCY_STEPS}"
  [ "$CLOCK_OVERRIDE" != "none" ] && SUFFIX="${SUFFIX}_clk_${CLOCK_OVERRIDE}"

  EVAL_DIR="$OUT_ROOT/eval_${NAME}_sub${EVAL_SUBSET}_${GRID_TAG}${SUFFIX}"
  STATUS="$OUT_ROOT/${NAME}${SUFFIX}_gpu${GPU}.status"
  mkdir -p "$EVAL_DIR"

  echo "$(date -u) [GPU $GPU] Starting policy server for $NAME on :$PORT" | tee -a "$STATUS"
  SERVER_LOG="$EVAL_DIR/server_gpu${GPU}.log"
  TIMING_FILE="$EVAL_DIR/timing_gpu${GPU}.txt"

  ENV_VARS=(
    "PHASE_LOCK=$PHASE_LOCK"
    "LATENCY_STEPS=$LATENCY_STEPS"
    "CLOCK_OVERRIDE=$CLOCK_OVERRIDE"
    "TIMING=$TIMING_FILE"
    "CUDA_VISIBLE_DEVICES=$GPU"
  )
  [ -n "$REPLAN_ERR_THRESH" ] && ENV_VARS+=("REPLAN_ERR_THRESH=$REPLAN_ERR_THRESH")

  env "${ENV_VARS[@]}" taskset -c "$CPUS" \
    "$REPO_ROOT/.venv/bin/python" "$REPO_ROOT/experiments/261129-dem-clock-sweep6/serve_policy.py" "$CKPT" "$PORT" \
    > "$SERVER_LOG" 2>&1 &
  SERVER_PID=$!

  READY=0
  for _ in $(seq 1 60); do
    if grep -q "serving " "$SERVER_LOG" 2>/dev/null; then
      READY=1
      break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "$(date -u) [GPU $GPU] ERROR: policy server exited early! See $SERVER_LOG" | tee -a "$STATUS"
      break
    fi
    sleep 5
  done

  if [ "$READY" != "1" ]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    continue
  fi

  cd "$SWEEP_DIR"
  for TASK_ID in "${SHARD_TASKS[@]}"; do
    short=${TASK_ID#Conveyor}
    short=${short%-v0}
    for V in "${SPEEDS[@]}"; do
      cell="${short}_${V}"
      if [ -f "$EVAL_DIR/$cell.log" ] && grep -q "exec=" "$EVAL_DIR/$cell.log"; then
        continue
      fi
      if [ "$V" = "static" ]; then
        args=(--task "Static${short}-v0")
      else
        args=(--task "$TASK_ID" --speed-range "$V" "$V")
      fi
      VIDEO_ARGS=()
      [ "$SAVE_VIDEOS" = "1" ] && VIDEO_ARGS=(--video-dir "$EVAL_DIR/$cell")

      CUDA_VISIBLE_DEVICES=$GPU taskset -c "$CPUS" timeout 3600 \
        "$SWEEP_DIR/.venv/bin/python" scripts/eval.py --policy openpi \
        --port "$PORT" --randomize --seed 1000 --num-episodes 20 \
        --background-pool "$BG_POOL" --speed-token \
        "${VIDEO_ARGS[@]}" "${args[@]}" > "$EVAL_DIR/$cell.log" 2>&1
      rc=$?
      echo "$(date -u) [GPU $GPU] $cell exit $rc" >> "$STATUS"
    done
  done

  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  echo "$(date -u) [GPU $GPU] shard $SHARD_IDX/$NUM_SHARDS done for $NAME" | tee -a "$STATUS"

  OUT_ROOT="$OUT_ROOT" "$REPO_ROOT/experiments/261202-dem-clock-sweep80/summarize.sh" --save >/dev/null 2>&1 || true
done
WORKER_EOF
chmod +x "$WORKER_SCRIPT"

# Build normalized NAME=PATH args
NORM_SPECS=()
for i in "${!CKPT_NAMES[@]}"; do
  NORM_SPECS+=("${CKPT_NAMES[$i]}=${CKPT_PATHS[$i]}")
done

export REPO_ROOT SWEEP_DIR OUT_ROOT TASK_FILE EVAL_SUBSET GRID_TAG BG_POOL SAVE_VIDEOS
export PHASE_LOCK LATENCY_STEPS CLOCK_OVERRIDE REPLAN_ERR_THRESH
export SPEEDS_STR="${SPEEDS[*]}"

for ((i=0; i<N_GPUS; i++)); do
  gpu="${GPU_LIST[$i]}"
  c_lo=$(( i * CPUS_PER_GPU ))
  c_hi=$(( (i + 1) * CPUS_PER_GPU - 1 ))
  [ "$c_hi" -ge "$TOTAL_CPUS" ] && c_hi=$((TOTAL_CPUS - 1))
  cpus="${c_lo}-${c_hi}"

  if [ "$USE_TMUX" = "0" ]; then
    "$WORKER_SCRIPT" "$i" "$N_GPUS" "$gpu" "$cpus" "${NORM_SPECS[@]}"
  else
    sess="eval-gpu${gpu}"
    if tmux has-session -t "$sess" 2>/dev/null; then
      echo "WARNING: tmux session $sess already exists; skipping."
      continue
    fi
    # Pass exported env vars explicitly into tmux session
    printf -v spec_args ' %q' "${NORM_SPECS[@]}"
    tmux new-session -d -s "$sess" \
      "REPO_ROOT=$(printf %q "$REPO_ROOT") SWEEP_DIR=$(printf %q "$SWEEP_DIR") OUT_ROOT=$(printf %q "$OUT_ROOT") TASK_FILE=$(printf %q "$TASK_FILE") EVAL_SUBSET=$(printf %q "$EVAL_SUBSET") GRID_TAG=$(printf %q "$GRID_TAG") BG_POOL=$(printf %q "$BG_POOL") SAVE_VIDEOS=$(printf %q "$SAVE_VIDEOS") PHASE_LOCK=$(printf %q "$PHASE_LOCK") LATENCY_STEPS=$(printf %q "$LATENCY_STEPS") CLOCK_OVERRIDE=$(printf %q "$CLOCK_OVERRIDE") REPLAN_ERR_THRESH=$(printf %q "$REPLAN_ERR_THRESH") SPEEDS_STR=$(printf %q "${SPEEDS[*]}") $(printf %q "$WORKER_SCRIPT") $i $N_GPUS $gpu $cpus$spec_args"
    echo "Started tmux session $sess (GPU $gpu, CPUs $cpus, shard $i/$N_GPUS)"
  fi
done

echo
echo "Eval launched! Monitor with:"
echo "  tmux ls"
echo "  tail -f $OUT_ROOT/*_gpu*.status"
echo "  OUT_ROOT=$OUT_ROOT $REPO_ROOT/experiments/261202-dem-clock-sweep80/summarize.sh"
