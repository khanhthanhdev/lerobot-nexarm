#!/usr/bin/env bash
# Calibrate the rig and fit the sim to it, one step per call, in this order (docs/guides/calibration.md):
#   check       ports, cameras and board corners; no motion
#   home        leader against follower, both placed by hand at Home; no motion
#   lens-front  lens of the front camera: slide the board flat on the table, hands off; no motion
#   discover    raise the arm by hand until the wrist camera sees the whole board, then plan the sweep; no motion
#   sweep       MOVES the follower over the board, after a typed YES, and solves the wrist lens and all cameras
#   preview     prints the camera changes for the sim scene without writing them
#   apply       writes them to the scene and the wrist camera in the sim files
#   record      20 free-motion episodes of 20 s with the leader (needs the desktop session)
#   audit ID    checks the dataset that `record` printed
#   fit ID      fits latency and servo dynamics on it
# Extra flags go to the step's tool. LEADER_PORT, FOLLOWER_PORT, FRONT_CAM, WRIST_CAM, TOP_CAM and SESSION
# override the rig's defaults.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."

leader="${LEADER_PORT:-/dev/ttyUSB0}"
follower="${FOLLOWER_PORT:-/dev/ttyUSB1}"
front="${FRONT_CAM:-/dev/v4l/by-id/usb-046d_C270_HD_WEBCAM_E49C2640-video-index0}"
wrist="${WRIST_CAM:-/dev/v4l/by-id/usb-icSpring_icspring_camera-video-index0}"
top="${TOP_CAM:-rs://}"
session="${SESSION:-outputs/charuco/session}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

usage() {
    sed -n '2,/^set -/{/^set -/d;s/^# \{0,1\}//p}' "${BASH_SOURCE[0]}"
}
tool() {
    local script="$1"
    shift
    uv run --no-sync python "$script" "$@"
}
charuco() {
    tool tools/nexarm/charuco_calibration.py "$@"
}
lens() { # the camera's lens file, once it has been measured
    if [[ -f "$session/intrinsics_$1.json" ]]; then echo ":$session/intrinsics_$1.json"; fi
}
need_front_lens() {
    if [[ -z "$(lens front)" ]]; then
        echo "Measure the front lens first: $0 lens-front" >&2
        exit 1
    fi
}
need_dataset() {
    if [[ -z "${1:-}" || "$1" == -* ]]; then
        echo "Give the dataset id that 'record' printed." >&2
        exit 2
    fi
}

step="${1:-help}"
shift || true
cameras=(
    --session-dir "$session" --port "$follower"
    --wrist-cam "wrist=$wrist" --world-cam "front=$front$(lens front)" --world-cam "top=$top"
)

case "$step" in
    check) charuco check --leader-port "$leader" "${cameras[@]}" "$@" ;;
    home) tool tools/nexarm/calibrate_arms.py --leader-port "$leader" --follower-port "$follower" "$@" ;;
    lens-front)
        charuco wave-calibrate --camera "front=$front" --output-dir "$session" \
            --flat --target-views 8 --min-coverage 0.5 "$@"
        ;;
    discover)
        need_front_lens
        charuco discover "${cameras[@]}" "$@"
        ;;
    sweep)
        need_front_lens
        charuco sweep-capture "${cameras[@]}" "$@"
        ;;
    preview) charuco apply-mjcf --result "$session/calibration_result.json" --apply-wrist --dry-run "$@" ;;
    apply) charuco apply-mjcf --result "$session/calibration_result.json" --apply-wrist "$@" ;;
    record)
        top_serial="${top#rs://}"
        tool examples/nexarm/record.py --leader-port "$leader" --follower-port "$follower" \
            --front-cam "$front" --front-fourcc MJPG --wrist-cam "$wrist" --wrist-fourcc YUYV \
            --top-cam "${top_serial:-auto}" --repo-id local/nexarm_sysid --task "Free motion" \
            --num-episodes 20 --episode-time 20 "$@"
        ;;
    audit)
        need_dataset "$@"
        dataset="$1"
        shift
        tool tools/nexarm/audit_real_dataset.py --repo-id "$dataset" --episode-time-s 20 "$@"
        ;;
    fit)
        need_dataset "$@"
        dataset="$1"
        shift
        tool tools/nexarm/calibrate_sim.py --repo-id "$dataset" \
            --out outputs/calibration/nexarm_sim_calibration.json "$@"
        ;;
    help | -h | --help) usage ;;
    *)
        usage >&2
        exit 2
        ;;
esac
