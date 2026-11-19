# Rolling out the stack-bowls models on the rig

Step by step: download the published stack-bowls models once, check them in simulation, set up the rig, and run them on the real arm. It is written for the collection rig (`marinelab`: Logitech C270 front camera, icSpring wrist camera, RealSense D435i top camera). Every rollout option is explained in [Rolling out a trained policy](rollout.md); this page is the short path. Run every command from the repository root.

| Name       | Model                                                                          | Prompt                                   |
| ---------- | ------------------------------------------------------------------------------ | ---------------------------------------- |
| `planbind` | B-spline Plan-Bind, `thanhkt/plan-bind-d1`, `train_planbind` step 60000        | None; always red bottom, blue, black top |
| `bspline`  | B-spline Policy, `thanhkt/bspline-nexarm-stack-bowls-single-order`, 100k steps | None; always red bottom, blue, black top |
| `turbovla` | TurboVLA, `thanhkt/nexarm_stack_bowls_turbovla`, final EMA weights             | Follows the prompt (`--task`)            |

All three use the front, wrist and top cameras. Plan-Bind and B-spline were trained only on simulated data, so **expect a lower success rate on the real arm than in simulation**; [Calibration](calibration.md) is how to close that gap. All three were trained before the standard joint mapping and the 20 fps sim dataset `thanhkt/nexarm_stack_bowls_sim_mapped`, which is why they run at `--fps 30`; see [Rollout, Models already on the Hub](rollout.md#models-already-on-the-hub-turbovla-b-spline-policy-plan-bind).

## 1. Update and install

```bash
git pull
uv sync --locked --extra test --extra dev --extra core_scripts --extra training --extra nexarm --extra intelrealsense --extra turbovla --extra rtpolicy --extra rtpolicy_tensorrt
```

`uv sync` uninstalls every extra it is not given, so always sync with this full line; a shorter one removes the TurboVLA or RTPolicy packages and the rollout then fails with a missing module.

## 2. Download the weights (once)

```bash
for p in planbind bspline turbovla; do
    HF_HUB_DISABLE_XET=1 uv run python examples/nexarm/infer_hub_policy.py "$p" --download-only
done
```

Each model becomes a plain policy folder (about 1.2 GB each; the download resumes if interrupted):

```text
outputs/models/stack_bowls/
├── planbind/    config.json, model.safetensors, policy_*processor*
├── bspline/
├── turbovla/    converted from the former train_turbovla.py checkpoint
└── .hub/        raw downloads; delete once the three folders exist
```

After that the rollouts need no network. `HF_HUB_DISABLE_XET=1` switches to plain HTTP downloads; on `marinelab` the default Xet transfer stalled. TurboVLA's DINOv3 and BERT backbones load from the Hugging Face cache, where they already are on `marinelab`. To keep another checkpoint of a repo, add `--subfolder` or `--checkpoint-file` ([`--list` shows them](rollout.md#models-already-on-the-hub-turbovla-b-spline-policy-plan-bind)); it gets its own folder.

## 3. Check them in simulation (optional, GPU)

```bash
MUJOCO_GL=egl uv run python examples/nexarm/infer_hub_policy.py planbind --n-episodes 20 --env.fps=30
```

It prints the success rate (`pc_success`) and how far failed episodes got, and saves videos in `outputs/eval/hub_planbind`. A model that fails here will not work on the arm.

## 4. Set up the rig

1. **Power and USB.** Follower on its 12V supply, follower USB-C plugged in. The leader is not needed. Check the port with `ls /dev/ttyUSB*` (or `uv run lerobot-find-port`); the launcher uses `/dev/ttyUSB1`, so pass `--follower-port /dev/ttyUSB0` if the follower is the only arm plugged in.
2. **Cameras.** `./scripts/nexarm/collect.sh --test-cameras` checks all three cameras together and saves snapshots under `outputs/collection/<timestamp>/`. Compare them with the ones from your collection sessions: a moved camera is the most common cause of a policy that reaches to the wrong place.
3. **Bowls.** Put the three bowls on the three slots the simulation uses, measured from the base's pan axis: 11 cm to the robot's right and 27 cm forward, centred 18 cm forward, and 11 cm to the robot's left and 27 cm forward. The simulation shuffles which colour sits on which slot every episode, so any assignment matches training; the scene file starts red on the right, blue in the centre and black on the left. Keep the lighting as during collection. For models trained on the real demonstrations (ACT, DEM, the RTPolicy real fine-tune), place the bowls with `uv run python tools/nexarm/bowl_placement_view.py` instead: it draws the spots of the most common real layout (black on the top spot, blue on the left spot nearest the arm, red on the bottom spot; 94 of the 164 episodes) on the live top camera and says `READY` once every bowl is within 25 px of its spot. `--layout red-left` and `--layout black-bottom` show the next two layouts; Ctrl-C quits. The spots hold only while the top camera has not moved.
4. **Space.** Nothing else in reach of the arm, and a hand near the power switch.

## 5. Run

```bash
./scripts/nexarm/rollout_stack_bowls.sh planbind --fps 30
./scripts/nexarm/rollout_stack_bowls.sh bspline --fps 30
./scripts/nexarm/rollout_stack_bowls.sh turbovla --fps 30
```

The three models were trained on 30 fps data and rollout runs at 20 fps by default, so keep `--fps 30` ([Control rate](rollout.md#control-rate)).

[`rollout_stack_bowls.sh`](../../scripts/nexarm/rollout_stack_bowls.sh) passes the rig's camera paths and pixel formats, the follower port and the red-blue-black prompt, and downloads the model first if step 2 was skipped. A Rerun window shows the cameras and actions.

- `Ctrl+C` stops. The arm then moves back to its start pose and its torque turns off, so support it or start from a resting pose.
- Any [`rollout.py` flag](rollout.md#run-it-on-the-real-arm) overrides the defaults, for example `--follower-port /dev/ttyUSB0`, `--duration 90` (stop after 90 s) or `--rerun-save-path outputs/rerun/planbind_trial1.rrd` (replay later with `uv run rerun <file>`).
- TurboVLA follows the prompt. Another order: `TASK="Stack the bowls with blue on bottom, red in middle, and black on top." ./scripts/nexarm/rollout_stack_bowls.sh turbovla --fps 30`. Plan-Bind and B-spline ignore it.
- To keep every trial as a dataset, add `--strategy sentry --repo-id <hf_user>/rollout_stack_bowls_planbind`; it uploads to the Hub every few episodes, so log in first (`uv run hf auth login`).

### RTPolicy (sim + real mix, TensorRT)

RTPolicy trained on `thanhkt/nexarm_stack_bowls_sim_real` (164 real and 300 simulated episodes at 20 fps; 16/20 in simulation, see [261115](../../experiments/261115-rtpolicy-stack-bowls-sim-real/README.md)) is not on the Hub. On `marinelab` it lives in the worktree `~/code/lerobot-nexarm-rtpolicy`, which also holds the RTPolicy plugin. It runs at 20 fps, the rate of its data, and always stacks red, blue, black (no prompt). Its `config.json` sets `vision_runtime: tensorrt`, so the vision backbone runs as a TensorRT engine: about 61 ms per 29-action chunk on the RTX 5050, against 80 ms in PyTorch, with the engine cached under `~/.cache/lerobot_policy_rtpolicy/`.

```bash
cd ~/code/lerobot-nexarm-rtpolicy
uv run --no-sync python examples/nexarm/rollout.py \
    --follower-port /dev/ttyUSB1 \
    --front-cam /dev/v4l/by-id/usb-046d_C270_HD_WEBCAM_E49C2640-video-index0 --front-fourcc MJPG \
    --wrist-cam /dev/v4l/by-id/usb-icSpring_icspring_camera-video-index0 --wrist-fourcc YUYV \
    --policy-path outputs/train/rtpolicy_stack_bowls_sim_real/pretrained_model_ema \
    --fps 20 --duration 90 \
    --rerun-save-path outputs/rerun/rtpolicy_trial1.rrd
```

- Pass `--follower-port /dev/ttyUSB0` when the follower is the only arm plugged in. The top RealSense is found on its own.
- The arm follows the pace of the demos; `--fps 25` plays the same motion 1.25 times faster. Raise it only after a run at 20 fps works.
- The step 1 `uv sync` installs RTPolicy and TensorRT. Without the `rtpolicy_tensorrt` extra, set `"vision_runtime": "eager"` in the checkpoint's `config.json`.

### DEM (real demonstrations, smooth motion)

DEM trained on the 147 real demonstrations ([261117](../../experiments/261117-dem-stack-bowls-real/README.md)) is not on the Hub. On `marinelab` its EMA weights are in `outputs/models/stack_bowls/`: `dem_real_trimmed_261117_040000_ema` and `dem_real_history_mask_aug_261117_040000_ema`. It needs the `dem` extra (`uv sync` with `--extra dem` added to the step 1 line) and runs at 20 fps with all three cameras.

By default DEM samples each 16-action chunk from fresh noise and runs 8 actions of it open-loop, so the arm can jump every 0.4 s where one chunk hands over to the next. Run it with the three smoothing flags:

```bash
uv run python examples/nexarm/rollout.py --follower-port /dev/ttyUSB1 \
    --policy-path outputs/models/stack_bowls/dem_real_trimmed_261117_040000_ema \
    --task "Stack the bowls with red on bottom, blue in middle, and black on top." \
    --inference-noise fixed --temporal-ensemble 0.01 --interpolation-multiplier 2 \
    --duration 45 --rerun-save-path outputs/rerun/dem_smooth.rrd
```

- `--inference-noise fixed` reuses one noise draw per episode, so consecutive chunks agree instead of landing in different modes.
- `--temporal-ensemble 0.01` predicts a chunk every step and executes the weighted mean of the overlapping chunks. DEM then runs every 50 ms tick (22 ms per chunk with three cameras on the RTX 5050); check the cycle summary at the end of the run for overruns.
- `--interpolation-multiplier 2` sends interpolated servo targets at 40 Hz, so the servos do not jump to each 20 Hz target at full speed.
- `--duration` ends the run cleanly, which writes the joint states and actions to the `.rrd`; a run killed with a second `Ctrl+C` keeps only the camera frames.
- To compare with the default behaviour, run the same command without the three smoothing flags and `--rerun-save-path outputs/rerun/dem_baseline.rrd`. All three options are explained in [Rolling out a trained policy](rollout.md#run-it-on-the-real-arm).

## 6. Compare the models

Run the same protocol for each model so the results compare:

1. Write down 10 start layouts (bowl positions within a few centimetres of step 4) before you start.
2. For each model and layout, reset the bowls, run with `--duration 90`, and note success (all three stacked in the right order) or how it failed: missed grasp, dropped bowl, wrong order, timeout, collision.
3. Report successes out of 10 per model. With 10 trials a gap of less than about 30 points between two models is within the noise ([how many trials](rollout.md#measure-the-success-rate-on-the-real-arm)).

How to read the failures and which calibration step fixes each: [Calibration, Step 10](calibration.md#step-10-run-on-the-real-arm-and-iterate).

## Troubleshooting

| Symptom                                                   | Fix                                                                                                                                                                     |
| --------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Rollout setup failed` naming the top camera or RealSense | The D435i is unplugged or busy; all three models need it. Close other programs using it and replug                                                                      |
| Camera not found at `/dev/v4l/by-id/...`                  | `ls /dev/v4l/by-id/`, then pass `--front-cam` / `--wrist-cam` with the path you see                                                                                     |
| `Permission denied: '/dev/ttyUSB1'`                       | Wrong port, or not in `dialout`: see [Install](../getting-started/install.md#linux-serial-permissions)                                                                  |
| The arm does not move, or the loop runs at 5 Hz           | Follower not powered or not in bridge mode: check the 12V supply and restart                                                                                            |
| Jerky or slow motion                                      | Check the logged control rate stays near `--fps`; stop other jobs on the GPU (`nvidia-smi`). For DEM, use the [smoothing flags](#dem-real-demonstrations-smooth-motion) |
| Reaches to the wrong place                                | Cameras moved or bowls outside the trained area (step 4); then [Calibration](calibration.md)                                                                            |

Everything else: [Rolling out a trained policy, Troubleshooting](rollout.md#troubleshooting).
