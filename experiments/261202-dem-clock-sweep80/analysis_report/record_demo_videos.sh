#!/usr/bin/env bash
# Record 12 paired side-by-side live rollout comparison videos (24 targeted episodes, --record-contact)
# using exact contrast episodes from seed=1000, stitch freeze-synced H.264 demos + posters + strips,
# persist per-episode contact/offset telemetry, and rebuild analysis_report/index.html.
#
# Usage (via Slurm on a clean GPU):
#   sbatch experiments/261202-dem-clock-sweep80/analysis_report/record_demo_videos.slurm
set -euo pipefail

GPU="${1:-0}"
CPUS="${2:-0-3}"
PATCH_3="${PATCH_3:-0}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

HERE="$(cd "$(dirname "$0")" && pwd)"
EXP_DIR="$(cd "$HERE/.." && pwd)"
REPO_ROOT="$(cd "$EXP_DIR/../.." && pwd)"
SWEEP="${SWEEP:-$HOME/code/SWEEP-Bench}"
OUT_ROOT="${OUT_ROOT:-/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs}"
BG_POOL="${BG_POOL:-outputs/sweep/bg_rc_rcasa.json}"
VIDEOS_DIR="$HERE/videos"
POSTERS_DIR="$VIDEOS_DIR/posters"
FRAMES_DIR="$VIDEOS_DIR/frames"
METRICS_OUT="$HERE/data/live_rollout_metrics.json"
TMP_REC="$HERE/.tmp_rec_${SLURM_JOB_ID:-local}"
FONT="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

E0_CKPT="$OUT_ROOT/train_e0_new100m_s1000/checkpoints/200000/pretrained_model_ema"
V2_CKPT="$OUT_ROOT/train_v2_unclamped_mse_new100m_s1000/checkpoints/200000/pretrained_model_ema"
V31_CKPT="$OUT_ROOT/train_v31_stage2_new100m_s1000/checkpoints/050000/pretrained_model_ema"
PL_CKPT="$OUT_ROOT/train_v31_phaselock_new100m_s1000/checkpoints/200000/pretrained_model_ema"

free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)
if [[ "$free_mb" =~ ^[0-9]+$ ]] && [ "$free_mb" -lt 12000 ]; then
  echo "ABORT: GPU=$GPU has only ${free_mb} MiB free VRAM (need >=12000 MiB)" >&2
  exit 1
fi

mkdir -p "$VIDEOS_DIR" "$POSTERS_DIR" "$FRAMES_DIR" "$TMP_REC" "$HERE/data"

SERVER_PID=""
cleanup() {
  if [ -n "$SERVER_PID" ]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
  rm -rf "$TMP_REC"
}
trap cleanup EXIT

BASE_PORT=$((8700 + (${SLURM_JOB_ID:-0} % 100) * 10))
SRV_IDX=0

start_server() {
  local ckpt="$1" n_actions="$2" phase_lock="$3" lat_steps="$4"
  if [ -n "$SERVER_PID" ]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
  PORT=$((BASE_PORT + SRV_IDX))
  SRV_IDX=$((SRV_IDX + 1))
  local slog="$TMP_REC/srv_${SRV_IDX}.log"
  cd "$REPO_ROOT"
  PHASE_LOCK="$phase_lock" LATENCY_STEPS="$lat_steps" \
    CUDA_VISIBLE_DEVICES="$GPU" taskset -c "$CPUS" \
    ~/.local/bin/uv run --no-sync --with msgpack --with websockets \
    python "$EXP_DIR/serve_policy_multi.py" "$ckpt" "$PORT" "$n_actions" \
    > "$slog" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 90); do
    grep -q "serving " "$slog" 2>/dev/null && return 0
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      cat "$slog" >&2
      return 1
    fi
    sleep 2
  done
  echo "Server startup timed out on port $PORT" >&2
  return 1
}

record_one() {
  local key="$1" task_id="$2" speed="$3" ep_idx="$4" exec_mode="$5" infer_lat="$6" accel="$7"
  local vdir="$TMP_REC/$key"
  mkdir -p "$vdir"
  local -a extra=()
  [ "$infer_lat" != "none" ] && extra+=(--inference-latency "$infer_lat")
  [ "$accel" != "none" ] && extra+=("--accel=$accel")
  cd "$SWEEP"
  CUDA_VISIBLE_DEVICES="$GPU" taskset -c "$CPUS" .venv/bin/python scripts/eval.py \
    --policy openpi --port "$PORT" --exec-mode "$exec_mode" \
    --randomize --seed 1000 --episode-start "$ep_idx" --num-episodes 1 \
    --background-pool "$BG_POOL" --task "$task_id" --speed-range "$speed" "$speed" \
    --speed-token --record-contact "${extra[@]}" --video-dir "$vdir" > "$TMP_REC/$key.log" 2>&1
  echo "[rec] $key -> $(basename "$(ls "$vdir"/*.mp4 | head -n 1)")"
}

PAIR_RECORDS=()

stitch_pair() {
  local out_stem="$1" left_key="$2" left_lbl="$3" right_key="$4" right_lbl="$5"
  local l_mp4 r_mp4 l_res r_res l_tag r_tag l_steps r_steps l_col r_col
  local out_mp4 poster_jpg strip_png l_dur r_dur max_dur pad_l pad_r
  l_mp4=$(ls "$TMP_REC/$left_key"/*.mp4 | head -n 1)
  r_mp4=$(ls "$TMP_REC/$right_key"/*.mp4 | head -n 1)
  l_res=$(basename "$l_mp4")
  r_res=$(basename "$r_mp4")
  [[ "$l_res" == success_* ]] && l_tag="PASS" || l_tag="FAIL"
  [[ "$r_res" == success_* ]] && r_tag="PASS" || r_tag="FAIL"
  [[ "$l_tag" == "PASS" ]] && l_col="0x86efac" || l_col="0xfca5a5"
  [[ "$r_tag" == "PASS" ]] && r_col="0x86efac" || r_col="0xfca5a5"

  l_steps=$(python3 -c "import json; ls=[l for l in open('$TMP_REC/$left_key.log') if l.startswith('episode: ')]; print(json.loads(ls[0][9:])['steps'] if ls else '?')")
  r_steps=$(python3 -c "import json; ls=[l for l in open('$TMP_REC/$right_key.log') if l.startswith('episode: ')]; print(json.loads(ls[0][9:])['steps'] if ls else '?')")

  out_mp4="$VIDEOS_DIR/${out_stem}.mp4"
  poster_jpg="$POSTERS_DIR/${out_stem}.jpg"
  strip_png="$FRAMES_DIR/${out_stem}_strip.png"

  l_dur=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$l_mp4")
  r_dur=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$r_mp4")
  read -r max_dur pad_l pad_r min_dur < <(python3 -c "ld=float('${l_dur:-2.0}'); rd=float('${r_dur:-2.0}'); m=max(ld,rd,0.5); print(f'{m:.3f} {max(0.0,rd-ld):.3f} {max(0.0,ld-rd):.3f} {min(ld,rd):.3f}')")

  local l_clean r_clean l_txt r_txt l_chain r_chain
  l_clean=$(python3 -c "import re; print(re.sub(r\"[':\\\\%\\\\[\\\\]]\", '', '''${left_lbl}'''))")
  r_clean=$(python3 -c "import re; print(re.sub(r\"[':\\\\%\\\\[\\\\]]\", '', '''${right_lbl}'''))")
  l_txt="${l_clean} | ${l_tag} ${l_steps}st"
  r_txt="${r_clean} | ${r_tag} ${r_steps}st"

  l_chain="[0:v]scale=480:-2"
  if python3 -c "import sys; sys.exit(0 if float('${pad_l}') > 0.02 else 1)"; then
    l_chain+=",tpad=stop_mode=clone:stop_duration=${pad_l}"
  fi
  l_chain+="[v0]"

  r_chain="[1:v]scale=480:-2"
  if python3 -c "import sys; sys.exit(0 if float('${pad_r}') > 0.02 else 1)"; then
    r_chain+=",tpad=stop_mode=clone:stop_duration=${pad_r}"
  fi
  r_chain+="[v1]"

  ffmpeg -y -loglevel error -threads 1 -i "$l_mp4" -i "$r_mp4" \
    -filter_complex "${l_chain};${r_chain};[v0][v1]hstack=inputs=2:shortest=0,pad=iw:ih+36:0:36:color=0x0f172a,drawtext=fontfile=${FONT}:text='${l_txt}':fontcolor=${l_col}:fontsize=15:x=10:y=10,drawtext=fontfile=${FONT}:text='${r_txt}':fontcolor=${r_col}:fontsize=15:x=490:y=10,scale=trunc(iw/2)*2:trunc(ih/2)*2[out]" \
    -map "[out]" -t "$max_dur" -threads 1 -c:v libx264 -crf 24 -preset fast -pix_fmt yuv420p -movflags +faststart "$out_mp4"

  local poster_ts
  poster_ts=$(python3 -c "print(f'{max(0.0, float(\"${min_dur}\")*0.45):.3f}')")
  ffmpeg -y -loglevel error -threads 1 -ss "$poster_ts" -i "$out_mp4" -frames:v 1 -q:v 4 "$poster_jpg"

  local -a fr=()
  for i in 0 1 2 3; do
    local ts fp="$TMP_REC/${out_stem}_f${i}.png"
    ts=$(python3 -c "d=float('${max_dur:-2.0}'); print(f'{d*[0.15,0.40,0.65,0.90][$i]:.3f}')")
    ffmpeg -y -loglevel error -threads 1 -ss "$ts" -i "$out_mp4" -frames:v 1 -vf "scale=480:-2" "$fp"
    fr+=("$fp")
  done
  ffmpeg -y -loglevel error -threads 1 -i "${fr[0]}" -i "${fr[1]}" -i "${fr[2]}" -i "${fr[3]}" \
    -filter_complex "hstack=inputs=4" "$strip_png"
  PAIR_RECORDS+=("${out_stem}|${left_key}|${left_lbl}|${right_key}|${right_lbl}")
  echo "[pair] wrote $out_mp4 (${l_tag} ${l_steps}st vs ${r_tag} ${r_steps}st)"
}

if [ "$PATCH_3" = "1" ]; then
  # Fast re-shoot mode for the 3 diverged/occluded contrast pairs only
  start_server "$V2_CKPT" 16 0 0
  record_one p03_r ConveyorFlipLid-v0 0.30 6 sync none none
  record_one p07_r ConveyorDoorClose-v0 0.25 5 concurrent-laas 0.20 -0.04
  record_one p11_l ConveyorScanAim-v0 0.25 0 sync none none

  start_server "$V31_CKPT" 16 1 0
  record_one p03_l ConveyorFlipLid-v0 0.30 6 sync none none
  record_one p11_r ConveyorScanAim-v0 0.25 0 sync none none

  start_server "$V31_CKPT" 16 1 4
  record_one p07_l ConveyorDoorClose-v0 0.25 5 sync none -0.04
else
  # 1. e0 server (N=16, L=0)
  start_server "$E0_CKPT" 16 0 0
  record_one p01_r ConveyorSideInsert-v0 0.30 0 sync none none

  # 2. v2 server (N=16, L=0: sync & concurrent-laas)
  start_server "$V2_CKPT" 16 0 0
  record_one p01_l ConveyorSideInsert-v0 0.30 0 sync none none
  record_one p02_l ConveyorPinRelease-v0 0.30 1 sync none none
  record_one p03_r ConveyorFlipLid-v0 0.30 6 sync none none
  record_one p05_l ConveyorHookRail-v0 0.30 0 concurrent-laas 0.20 none
  record_one p06_r ConveyorScoopBall-v0 0.30 0 concurrent-laas 0.20 -0.07
  record_one p07_r ConveyorDoorClose-v0 0.25 5 concurrent-laas 0.20 -0.04
  record_one p08_l ConveyorFruitDrop-v0 0.30 1 concurrent-laas 0.20 +0.07
  record_one p09_l ConveyorSelectorSet-v0 0.30 1 sync none none
  record_one p10_l ConveyorWipeBoard-v0 0.25 0 sync none none
  record_one p11_l ConveyorScanAim-v0 0.25 0 sync none none
  record_one p12_l ConveyorTrayToBin-v0 0.30 1 sync none none

  # 3. v2 server (N=8, L=0: async)
  start_server "$V2_CKPT" 8 0 0
  record_one p04_r ConveyorGapThread-v0 0.30 0 async 0.10 none

  # 4. v31_stage2 server (L=0)
  start_server "$V31_CKPT" 16 1 0
  record_one p02_r ConveyorPinRelease-v0 0.30 1 sync none none
  record_one p03_l ConveyorFlipLid-v0 0.30 6 sync none none
  record_one p10_r ConveyorWipeBoard-v0 0.25 0 sync none none
  record_one p11_r ConveyorScanAim-v0 0.25 0 sync none none
  record_one p12_r ConveyorTrayToBin-v0 0.30 1 sync none none

  # 5. v31_phaselock E2E server (L=0)
  start_server "$PL_CKPT" 16 1 0
  record_one p09_r ConveyorSelectorSet-v0 0.30 1 sync none none

  # 6. v31_stage2 server (L=2)
  start_server "$V31_CKPT" 16 1 2
  record_one p04_l ConveyorGapThread-v0 0.30 0 sync none none

  # 7. v31_stage2 server (L=4)
  start_server "$V31_CKPT" 16 1 4
  record_one p05_r ConveyorHookRail-v0 0.30 0 sync none none
  record_one p06_l ConveyorScoopBall-v0 0.30 0 sync none -0.07
  record_one p07_l ConveyorDoorClose-v0 0.25 5 sync none -0.04
  record_one p08_r ConveyorFruitDrop-v0 0.30 1 sync none +0.07
fi

# Stop server before ffmpeg stitching
if [ -n "$SERVER_PID" ]; then
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
fi

if [ "$PATCH_3" = "1" ]; then
  stitch_pair pair_03_FlipLid_v31s2_vs_v2           p03_l "PhaseLock v31_s2 (L=0)"      p03_r "Clock-DEM v2 (L=0)"
  stitch_pair pair_07_DoorClose_A4neg_v31s2_vs_laas p07_l "PhaseLock v31_s2 (Decel+L4)" p07_r "v2 LAAS (Decel+L4)"
  stitch_pair pair_11_ScanAim_v2_vs_v31s2           p11_l "Clock-DEM v2 (L=0)"          p11_r "PhaseLock v31_s2 (L=0)"
else
  stitch_pair pair_01_SideInsert_v2_vs_e0           p01_l "Clock-DEM v2 (L=0)"          p01_r "e0 Baseline (L=0)"
  stitch_pair pair_02_PinRelease_v2_vs_v31s2        p02_l "Clock-DEM v2 (L=0)"          p02_r "PhaseLock v31_s2 (L=0)"
  stitch_pair pair_03_FlipLid_v31s2_vs_v2           p03_l "PhaseLock v31_s2 (L=0)"      p03_r "Clock-DEM v2 (L=0)"
  stitch_pair pair_04_GapThread_L2_v31s2_vs_async   p04_l "PhaseLock v31_s2 (L=2)"      p04_r "v2 async (L=2)"
  stitch_pair pair_05_HookRail_L4_laas_vs_v31s2     p05_l "v2 LAAS (L=4)"               p05_r "PhaseLock v31_s2 (L=4)"
  stitch_pair pair_06_ScoopBall_A4neg_v31s2_vs_laas p06_l "PhaseLock v31_s2 (Decel+L4)" p06_r "v2 LAAS (Decel+L4)"
  stitch_pair pair_07_DoorClose_A4neg_v31s2_vs_laas p07_l "PhaseLock v31_s2 (Decel+L4)" p07_r "v2 LAAS (Decel+L4)"
  stitch_pair pair_08_FruitDrop_A4pos_laas_vs_v31s2 p08_l "v2 LAAS (Accel+L4)"          p08_r "PhaseLock v31_s2 (Accel+L4)"
  stitch_pair pair_09_SelectorSet_v2_vs_v31pl       p09_l "Clock-DEM v2 (L=0)"          p09_r "PhaseLock E2E v31_pl (L=0)"
  stitch_pair pair_10_WipeBoard_v2_vs_v31s2         p10_l "Clock-DEM v2 (L=0)"          p10_r "PhaseLock v31_s2 (L=0)"
  stitch_pair pair_11_ScanAim_v2_vs_v31s2           p11_l "Clock-DEM v2 (L=0)"          p11_r "PhaseLock v31_s2 (L=0)"
  stitch_pair pair_12_TrayToBin_v2_vs_v31s2         p12_l "Clock-DEM v2 (L=0)"          p12_r "PhaseLock v31_s2 (L=0)"
fi

# Save full forensic contact/offset telemetry before EXIT cleanup removes TMP_REC
PATCH_3="$PATCH_3" python3 - "$TMP_REC" "$METRICS_OUT" "${PAIR_RECORDS[@]}" <<'PY'
import json
import re
import sys
from pathlib import Path

tmp = Path(sys.argv[1])
out_path = Path(sys.argv[2])
specs = sys.argv[3:]

def parse_side(key: str, model_lbl: str) -> dict:
    log_p = tmp / f"{key}.log"
    txt = log_p.read_text(errors="ignore")
    ep = {}
    for line in txt.splitlines():
        if line.startswith("episode: "):
            ep = json.loads(line[9:])
            break
    inf_m = re.search(r"inferences/ep:\s*([0-9.]+)", txt)
    return {
        "key": key,
        "model": model_lbl,
        "success": ep.get("success"),
        "steps": ep.get("steps"),
        "early_fail_step": ep.get("early_fail_step"),
        "belt_speed": ep.get("belt_speed"),
        "background": ep.get("background"),
        "contact_step": ep.get("contact_step"),
        "contact_belt_speed": ep.get("contact_belt_speed"),
        "contact_u": ep.get("contact_u"),
        "contact_offset": ep.get("contact_offset"),
        "closest_step": ep.get("closest_step"),
        "closest_belt_speed": ep.get("closest_belt_speed"),
        "closest_u": ep.get("closest_u"),
        "closest_dist": ep.get("closest_dist"),
        "closest_offset": ep.get("closest_offset"),
        "inferences_per_ep": float(inf_m.group(1)) if inf_m else None,
    }

pairs = {}
for raw in specs:
    stem, lk, ll, rk, rl = raw.split("|", 4)
    pairs[stem] = {
        "pair_mp4": f"videos/{stem}.mp4",
        "pair_poster": f"videos/posters/{stem}.jpg",
        "pair_strip": f"videos/frames/{stem}_strip.png",
        "left": parse_side(lk, ll),
        "right": parse_side(rk, rl),
    }

srv_tel = []
for sp in sorted(tmp.glob("srv_*.log")):
    txt = sp.read_text(errors="ignore")
    for m in re.finditer(
        r"fast=(\d+) slow=(\d+) ratio=([0-9.]+) adapt=(\d+) phase=(\d+) cap=(\d+) avg_ms=([0-9.]+)",
        txt,
    ):
        srv_tel.append({
            "server": sp.name,
            "fast": int(m.group(1)),
            "slow": int(m.group(2)),
            "ratio": float(m.group(3)),
            "adapt": int(m.group(4)),
            "phase": int(m.group(5)),
            "cap": int(m.group(6)),
            "avg_ms": float(m.group(7)),
        })

import os

if os.environ.get("PATCH_3") == "1" and out_path.is_file():
    existing = json.loads(out_path.read_text())
    existing.setdefault("pairs", {}).update(pairs)
    existing.setdefault("server_telemetry", []).extend(srv_tel)
    payload = existing
else:
    payload = {"pairs": pairs, "server_telemetry": srv_tel}

out_path.write_text(json.dumps(payload, indent=2))
print(f"Saved {len(payload['pairs'])} paired forensic records to {out_path}")
PY

cd "$REPO_ROOT"
"$SWEEP/.venv/bin/python" "$HERE/build_report.py"
echo "Done recording all 12 paired comparison demos and rebuilding HTML report."
