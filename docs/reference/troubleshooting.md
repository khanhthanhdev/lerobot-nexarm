# Troubleshooting

General problems with the arms, cameras and recording loop. Guide-specific problems are listed in each guide: [data collection](../guides/data-collection.md#5-troubleshooting), [sim training](../guides/sim-training.md#troubleshooting), [calibration](../guides/calibration.md#troubleshooting) and [`sim/README.md`](../../sim/README.md#13-troubleshooting). Weak policies are covered in [Training tips](../guides/training-tips.md#18-troubleshooting-signal).

## `Permission denied: '/dev/ttyUSB*'`

Grant your user access to the serial ports, as in [Install, Linux serial permissions](../getting-started/install.md#linux-serial-permissions). Log out and back in the first time you add yourself to `dialout`.

## Which port is Leader and which is Follower?

Run `uv run lerobot-find-port`. Plug in only one arm at a time if you are unsure.

## Follower arm does not move during teleoperation

1. Confirm follower port and leader port are not swapped.
2. Confirm the follower ESP32 firmware supports CMD 68 (LeRobot bridge mode).
3. Try power-cycling the follower arm (ensure 12V power supply is plugged in).

## Follower follows the leader by itself and ignores the PC

The leader ESP32 broadcasts its joints over ESP-NOW every 4 ms, also in LeRobot mode. A follower switched to ESP-NOW sync with its BOOT button applies those packets in the background, so they overwrite every CMD 97 write from LeRobot and the arm only tracks the leader. Firmware built from `firmware/esp32/follower/Nex_Arm` turns ESP-NOW off when it enters LeRobot bridge mode (CMD 68). With the vendor image, power-cycle the follower and do not press its BOOT button before you run LeRobot. To build and flash the sketches, see [`firmware/README.md`](../../firmware/README.md#build-and-flash).

## `Permission denied: '/nexarm_stack_bowls_YYYYMMDD_HHMMSS'`

**Cause**: `${HF_USER}` was empty, so the dataset repo ID expanded to `/nexarm_stack_bowls` and the recorder tried to create it at the filesystem root.

**Fix**: Log in and set the username before recording:

```bash
export HF_USER="$(NO_COLOR=1 hf auth whoami | awk -F': *' 'NR==1 {print $2}')"
: "${HF_USER:?Run 'uv run hf auth login' first, then set HF_USER to your Hugging Face username}"
```

Then keep `--dataset.repo_id="${HF_USER}/nexarm_stack_bowls"` in your normal command and leave `--dataset.root` unset: the session is written to `~/.cache/huggingface/lerobot/${HF_USER}/nexarm_stack_bowls_<YYYYMMDD_HHMMSS>`, a new directory every run. `--dataset.root` is the dataset directory itself and is not timestamped, so a fixed value fails with `FileExistsError` on the second run; if you need a custom location, give each session its own path (e.g. `--dataset.root=outputs/recordings/nexarm_stack_bowls_$(date +%Y%m%d_%H%M%S)`). Do not use `outputs/datasets/nexarm_stack_bowls`, which is the stack-bowls sim generator's default output.

## `TimeoutError: No position reply from NexArm`

The arm on that port did not answer the position request (CMD 96) within three tries. Check these causes in order:

1. **The ports are swapped.** `/dev/ttyUSB0` and `/dev/ttyUSB1` follow the order in which the arms were plugged in or enumerated, not which arm is which, and both CH340 adapters report the same `/dev/serial/by-id` name. The leader is the port that prints text lines such as `[POS] 2448 2856 2574 2919 232 2180` on its own; the follower prints no text:

   ```bash
   for p in /dev/ttyUSB0 /dev/ttyUSB1; do stty -F $p 1000000 raw -echo; echo "== $p"; timeout 1 cat -v $p | head -c 200; echo; done
   ```

   For names that survive replugging, use `/dev/serial/by-path/*` (one per USB socket) instead of `ttyUSB*`.

2. **The follower ESP32 is stuck** and keeps streaming telemetry but ignores every command, including CMD 68. Press the reset button on the follower controller or power-cycle it, wait about five seconds, then rerun the command.
3. **The leader firmware printed debug lines** into a reply frame. The driver retries for that; the leader sketch in `firmware/esp32/leader/Nex_Arm` stops these prints in LeRobot mode, so reflash it for a permanent fix.

## Checksum errors

The vendor leader firmware checksums its replies over the request's length, so the position bytes of a CMD 96 reply are not covered. The driver accepts both that checksum and the correct one; the leader sketch in `firmware/esp32/leader/Nex_Arm` sends the correct one.

## Leader ignores some commands from the PC

The vendor leader firmware restarts its frame parser on every USB read, so a command whose bytes arrive in two reads is dropped without a reply. The leader sketch in `firmware/esp32/leader/Nex_Arm` keeps the parser state between reads; flash it as described in [`firmware/README.md`](../../firmware/README.md#build-and-flash).

## Camera not found or busy

- Run `uv run lerobot-find-cameras opencv` to scan available indices.
- Close other applications using the camera (OBS, browser, Zoom).
- Re-scan after unplugging and replugging USB devices.

## `ModuleNotFoundError: No module named 'cv2'`

`lerobot` installs OpenCV as `opencv-python-headless`. The `libero`, `pusht` and other benchmark extras add `opencv-python`, which writes the same `cv2/` folder, so when `uv sync` later removes one of them it deletes `cv2/` and leaves the other one's metadata behind. Reinstall it with your usual sync line plus:

```bash
uv sync --locked <your --extra flags> --reinstall-package opencv-python-headless
```

Do not add `cv2` to `pyproject.toml` (no package has that name) or `pip install opencv-python` into the environment: two OpenCV wheels in one environment break the next sync the same way.

## Camera display errors (`cv2.error` or headless SSH)

The `opencv-python-headless` build has no GUI, so `cv2.imshow` fails with `The function is not implemented` even on a desktop. Only `calibrate_camera_alignment.py` opens OpenCV windows; the recording, teleoperation and rollout scripts display through Rerun.

Use `--dry-run` or `--save-snapshot`:

- In `teleoperate_cartesian.py`: add `--dry-run`
- In `calibrate_camera_alignment.py`: add `--save-snapshot outputs/alignment.png`

## Record loop running slower (5.0 Hz) than target FPS (20 Hz)

1. **Follower serial firmware desync (5.0 Hz telemetry)**:
   - When the physical follower arm is in default/standalone mode (not in LeRobot bridge mode), its AT32 coprocessor broadcasts telemetry packets (`CMD_GET_CUR_COORDS = 11`) at exactly **5.0 Hz (every 200 ms)**.
   - If `read_positions()` accepted these unrequested telemetry frames without verifying the reply command ID (`CMD_READ_POS = 96`), every read would block for ~200 ms, throttling the record loop to 5.0 Hz and confusing Cartesian coordinates with servo positions.
   - The driver in [`packages/lerobot_robot_nexarm/src/lerobot_robot_nexarm/motors/nexarm.py`](../../packages/lerobot_robot_nexarm/src/lerobot_robot_nexarm/motors/nexarm.py) filters incoming packets strictly for the expected command reply (`CMD_READ_POS`), and `rtscts=False` prevents Linux serial driver write blocking on CH340 USB converters. If the loop still runs at 5 Hz, check that the 12V supply is on and restart the command.

2. **USB 2.0 camera bandwidth contention (YUYV vs MJPG)**:
   - By default on Linux, OpenCV requests raw uncompressed `YUYV` (4:2:2). Two 640x480 @ 30 FPS cameras streaming uncompressed video consume ~37 MB/s, which exceeds single USB 2.0 controller bandwidth and causes the UVC driver to throttle or drop frames down to 5–15 FPS.
   - **Fix**: Specify `"fourcc":"MJPG"` for OpenCV cameras that support Motion-JPEG (like the Logitech C270 / `front` camera); the example scripts take `--front-fourcc MJPG`:

```bash
uv run lerobot-record \
    --robot.type=nexarm_follower \
    --robot.port=/dev/ttyUSB1 \
    --teleop.type=nexarm_leader \
    --teleop.port=/dev/ttyUSB0 \
    --robot.cameras='{"front":{"type":"opencv","index_or_path":0,"width":640,"height":480,"fps":30,"fourcc":"MJPG"},"wrist":{"type":"opencv","index_or_path":2,"width":640,"height":480,"fps":30},"top":{"type":"intelrealsense","serial_number_or_name":"<REALSENSE_SERIAL>","width":640,"height":480,"fps":30}}' \
    --dataset.repo_id="${HF_USER}/nexarm_stack_bowls" \
    --dataset.single_task="Stack the bowls with red on bottom, blue in middle, and black on top." \
    --dataset.num_episodes=50 \
    --dataset.fps=20 \
    --dataset.episode_time_s=15 \
    --dataset.reset_time_s=20 \
    --display_data=false \
    --dataset.streaming_encoding=true \
    --dataset.encoder_threads=2
```

3. **Rerun display overhead**:
   - Setting `--display_data=true` logs every uncompressed camera feed synchronously to Rerun every step. For high-FPS recording without frame drops, set `--display_data=false` or stream to a remote Rerun viewer with `--display_ip`.

## Policy training loss doesn't decrease / arm moves hesitantly

- Ensure you have at least 50 high-quality demonstration episodes with consistent initial states.
- If an ACT policy collapses to the mean position, reduce the KL loss weight: `--policy.kl_weight=5.0` or `1.0`.
- Increase batch size: `--batch_size=32` or `--batch_size=64`.
- Train for more steps: `--steps=200000`.

## Low inference FPS on CPU

ACT uses action chunking (`chunk_size=100`), so CPU inference normally reaches the 20 Hz control rate. If slower:

- Verify no background processes saturate CPU cores.
- Camera capture and decoding also take CPU time per step; use `--front-fourcc MJPG` and `--display_data=false` to lower it.
