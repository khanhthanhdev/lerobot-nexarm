# Train NexArm policies on simulation data with several GPUs

This guide goes from an empty machine to trained TurboVLA, ACT and B-spline Policy checkpoints, using datasets
from the MuJoCo simulation: the published stack-bowls dataset
[`thanhkt/nexarm_stack_bowls_sim_mapped`](#the-published-simulation-dataset), or data you generate yourself. Run
every command from the repository root on a Linux machine with NVIDIA GPUs.

Set up the machine first ([Before you start](#before-you-start)). Then the steps:

1. Get the simulation data: the published dataset, or generate your own (rendering spread across GPUs).
2. Train TurboVLA with Accelerate.
3. Train ACT with Accelerate.
4. Train B-spline Policy with Accelerate.
5. Evaluate the checkpoints in simulation.
6. Check the points to settle before running on the real arm.

For single-GPU training, real-robot collection and rollout, see [the pipeline guide](pipeline.md).

## Before you start

### What the simulation gives you

| Task           | Generator                                         | Prompt                                                                                                 | Typical length |
| -------------- | ------------------------------------------------- | ------------------------------------------------------------------------------------------------------ | -------------- |
| Stack bowls    | `examples/nexarm/generate_stack_bowls_dataset.py` | One of six bowl orders, e.g. _"Stack the bowls with red on bottom, blue in middle, and black on top."_ | ~440 frames    |
| Pick and place | `examples/nexarm/generate_sim_dataset.py`         | _"Pick up the red cube, place it in the green target zone, and release it."_                           | ~375 frames    |

Every episode records the `front`, `wrist` and `top` cameras (640 x 480, one frame per 20 fps step), the six joint positions as
state, and the six joint targets as action, in raw servo units. Sim datasets use `robot_type="nexarm_follower"`,
the same as real datasets, so the same trainers read both.

The simulation turns raw servo values into joint angles with the standard joint mapping,
[`sim/calibration/joint_mapping.json`](../../sim/calibration/joint_mapping.json): the per-joint sign and zero offset
measured on the owner's follower with `tools/nexarm/probe_joint_mapping.py`. The sim robot, the gym env, both
generators and `calibrate_sim.py` use it by default, so the same raw numbers put the sim arm in the same pose as the
real one. Each dataset's `generation_report.json` records the mapping it was made with (`joint_mapping`, for the
standard file `servo_4096_v2+probe-607a0f442b09`). Data made under another mapping, such as the earlier sim datasets
generated without it (the identity mapping, `servo_4096_v2`, many of them at 30 fps) or before the servo-constant formula
(`servo_4096_v1` or no `joint_mapping` at all), describes a different pose for the same numbers: do not train on it
or mix it in. Re-measure the mapping only for another arm or after re-assembly ([Calibration, Step
0](calibration.md#step-0-before-you-start)).

### The published simulation dataset

[`thanhkt/nexarm_stack_bowls_sim_mapped`](https://huggingface.co/datasets/thanhkt/nexarm_stack_bowls_sim_mapped)
(public) is the simulation dataset to train on. Use it unless you need another task, bowl order or calibration.

| Property      | Value                                                                                                    |
| ------------- | -------------------------------------------------------------------------------------------------------- |
| Size          | 300 episodes, 132,902 frames, 20 fps                                                                     |
| Robot         | `robot_type="nexarm_follower"`, six joint positions as state, six joint targets as action (raw units)    |
| Cameras       | `front`, `wrist`, `top`, 640 x 480                                                                       |
| Task          | Stack bowls in one fixed order: red (bottom), blue, black (top). One prompt for every episode            |
| Generation    | `generate_stack_bowls_dataset.py`, physical grasp mode, domain randomization on, no sim calibration file |
| Joint mapping | `servo_4096_v2+probe-607a0f442b09`, the standard mapping                                                 |
| Provenance    | `generation_report.json` in the Hub dataset repo                                                         |

Pass it as `--dataset.repo_id=thanhkt/nexarm_stack_bowls_sim_mapped` with no `--dataset.root`: LeRobot downloads it
once into `~/.cache/huggingface/lerobot/thanhkt/nexarm_stack_bowls_sim_mapped`. `train_stack_bowls_act.py` takes
`--repo-id thanhkt/nexarm_stack_bowls_sim_mapped` with no `--dataset-root` and pins the Hub revision it downloads.

Because every episode stacks red, blue, black, a policy trained on it learns that order only. Evaluate it with
`--env.stack_order=red,blue,black`; without it the env cycles all six orders, and the policy can succeed at most one
time in six.

Data you add to it, such as more generated episodes or a merge with real data, must use the same joint mapping
(the default), 20 fps and the same cameras.

### How the stack-bowls generator grasps bowls

The scripted demonstrations grasp thin-walled objects such as bowls and cups by the rim:

- **Never plunge straight into the cavity**: Grippers should straddle the outer rim radially.
- **Radial rim straddle angle**: Calculate the vector from bowl center to gripper jaw pad $\mathbf{u}_{rad}$, orienting wrist pitch around $75^\circ$ and roll around $\pm 80^\circ$ relative to the radial approach vector.
- **Centering jaw pads**: Account for the physical distance between the gripper base site frame and the active rubber jaw contact pads (`JAW_CENTER_OFFSET = [0.0, 0.033, 0.0]`).
- **Dynamic transit steps**: When moving across large joint angular differences (e.g. $>500$ encoder ticks), scale interpolation steps (`max(steps, ceil(max_delta / 25.0))`) to prevent simulated PD motors from lagging and missing grasp latches.

### Machine

- Linux with NVIDIA GPUs and drivers that support EGL (headless OpenGL). Check with `nvidia-smi`.
- Disk: about 6 MB per 3-camera episode with video, so about 2 GB for 300 episodes.
- GPU memory: the ACT settings below start from a preset made for 8 GB GPUs. TurboVLA trains a DINOv3 ViT-B and
  needs considerably more; if batch 16 per GPU does not fit, see "CUDA out of memory" under Troubleshooting.

### Install

```bash
uv sync --locked --extra test --extra dev --extra core_scripts --extra training --extra nexarm \
    --extra intelrealsense --extra turbovla
export MUJOCO_GL=egl
```

This is the full NexArm profile from [Install](../getting-started/install.md#dependency-profiles) plus the TurboVLA extras.
`uv sync` removes extras you do not list, so keep the whole line.

TurboVLA needs its DINOv3 and BERT backbones. DINOv3 is gated on Hugging Face: accept its licence on the
model page, log in, then download both:

```bash
hf auth login
uv run python examples/nexarm/setup_turbovla.py --download-backbones
uv run python examples/nexarm/setup_turbovla.py --download-pretrained   # optional: official TurboVLA weights
```

Check the setup before spending GPU hours:

```bash
uv run pytest tests/test_sim_exports.py
uv run python sim/isaac_lab/build_isaac_assets.py --check
```

## 1. Get the data

For stack bowls, train on the [published dataset](#the-published-simulation-dataset) and skip to section 2; the
commands below use it. Generate your own data for pick and place, for another bowl order or all six, or with your
own sim calibration. The generators use the standard joint mapping and 20 fps by default, so their data matches the
published dataset; keep those defaults (pass `--joint-mapping` only with a mapping re-measured for another arm, and
then use it for all data and evaluation of that arm).

### Stack bowls

```bash
MUJOCO_GL=egl uv run python examples/nexarm/generate_stack_bowls_dataset.py \
    --repo-id local/nexarm_stack_bowls_mapped \
    --root outputs/datasets/nexarm_stack_bowls_mapped \
    --episodes 300 \
    --gpus 0,1,2,3
```

This cycles the six bowl orders, one prompt each. Add `--order red,blue,black` for the single order of the published
dataset.

### Pick and place

```bash
MUJOCO_GL=egl uv run python examples/nexarm/generate_sim_dataset.py \
    --repo-id local/nexarm_sim_pick_place \
    --root outputs/datasets/nexarm_sim_pick_place \
    --episodes 300 \
    --gpus 0,1,2,3
```

How generation uses the GPUs: `--gpus` starts one worker process per listed GPU, and each worker renders its
cameras with EGL on its own GPU. Workers run separate seed blocks and their episodes are merged into one dataset
at `--root`. Use `--workers N` to run more processes than GPUs (they are assigned to the GPUs in turn). The
physics runs on the CPU, so more workers help only while CPU cores are free.

Useful flags (both generators):

| Flag                    | Effect                                                                                                                                |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `--episodes N`          | Number of **accepted** episodes. Failed or low-quality attempts are dropped and logged with their reason.                             |
| `--max-attempts N`      | Attempt budget, default 3 x `--episodes`. Acceptance is normally 90–100 %.                                                            |
| `--cameras front,wrist` | Two cameras instead of three (stack bowls). The policy must then run with the same two cameras.                                       |
| `--no-dr`               | Turn off domain randomization (lighting, materials, camera jitter, dynamics, object friction and mass). Keep it on for training data. |
| `--split eval`          | Write a held-out set. Eval seeds start at 1,000,000 and never overlap the training seeds.                                             |
| `--resume`              | Add episodes to an existing `--root`. Refused if the existing data used another joint mapping.                                        |
| `--calibration PATH`    | Apply a fitted sim calibration ([Calibration](calibration.md)), including its action delay.                                           |
| `--joint-mapping PATH`  | Another joint mapping than the standard `sim/calibration/joint_mapping.json`, re-measured with `probe_joint_mapping.py`.              |
| `--no-video`            | Store PNG frames instead of video (larger on disk, faster to decode).                                                                 |

A fresh run on an existing `--root` stops with an error; delete the folder or pass `--resume`.

How many episodes: start with 200–300 per task for ACT and TurboVLA. More episodes with domain randomization on
help sim-to-real more than more training steps do.

### Check what you generated

```bash
cat outputs/datasets/nexarm_stack_bowls_mapped/generation_report.json   # counts, rejects, joint_mapping
uv run python examples/nexarm/train_stack_bowls_act.py \
    --repo-id local/nexarm_stack_bowls_mapped --dataset-root outputs/datasets/nexarm_stack_bowls_mapped --check-data
uv run python tools/nexarm/export_episode_video.py --help           # side-by-side video of one episode
```

`--check-data` decodes episode 0 and checks the cameras, state, action chunks and episode-end padding. It works
for any NexArm dataset, not only stack bowls; `--repo-id thanhkt/nexarm_stack_bowls_sim_mapped` without
`--dataset-root` checks the published dataset. `joint_mapping` in the report must read
`servo_4096_v2+probe-607a0f442b09` (the standard mapping) for data that goes with the published dataset.

Optionally generate a held-out eval set the same way with `--split eval --episodes 30 --root
outputs/datasets/nexarm_stack_bowls_mapped_eval`.

## 2. Train TurboVLA on several GPUs

TurboVLA trains with `lerobot-train --policy.type=turbovla`, started through Accelerate (DDP) for several
GPUs: every GPU holds a full copy of the model, reads a different part of each batch, and gradients are
averaged. The main process prints logs and writes checkpoints.

### Stack bowls, 4 GPUs

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run accelerate launch --multi_gpu --num_processes=4 --main_process_port=29500 \
    -m lerobot.scripts.lerobot_train --policy.type=turbovla \
    --dataset.repo_id=thanhkt/nexarm_stack_bowls_sim_mapped \
    --policy.device=cuda --policy.push_to_hub=false \
    --policy.chunk_size=16 --policy.optimizer_lr=5e-5 --policy.optimizer_vision_lr=5e-5 \
    --policy.vision_compute_precision=bf16_autocast --policy.interaction_compute_precision=bf16_autocast \
    --accelerator.mixed_precision=bf16 --ema.enable=true --ema.decay=0.999 \
    --batch_size=16 --steps=50000 --save_freq=5000 --num_workers=8 \
    --output_dir=outputs/train/turbovla_stack_bowls_4gpu
```

For a dataset you generated, pass `--dataset.repo_id=local/nexarm_stack_bowls_mapped
--dataset.root=outputs/datasets/nexarm_stack_bowls_mapped` instead.

`scripts/nexarm/train_turbovla_multi_gpu.sh DATASET_ROOT OUTPUT_DIR BATCH MAX_STEPS SAVE_STEPS` runs the same
command on every visible GPU (`NUM_GPUS=4` to choose); extra `lerobot-train` flags go after the five arguments. It
always passes a root: for the published dataset, set `REPO_ID=thanhkt/nexarm_stack_bowls_sim_mapped` and give
`~/.cache/huggingface/lerobot/thanhkt/nexarm_stack_bowls_sim_mapped` as `DATASET_ROOT` (LeRobot downloads into it).

### Pick and place

Same command with `--dataset.repo_id=local/nexarm_sim_pick_place`,
`--dataset.root=outputs/datasets/nexarm_sim_pick_place` and its own `--output_dir`. Train one checkpoint per
task.

Add `--policy.freeze_vision=true` to train only the interaction layers and action head (less memory, faster
per step). Fine-tuning from the official TurboVLA weights and sim/real co-training with a mixing ratio went
away with the former `train_turbovla.py`; see [the TurboVLA guide](turbovla.md#3-training-turbovla).

### Batch size, learning rate and precision

- `--batch_size` is **per GPU**. Effective batch = `batch_size x GPUs`; the 4-GPU example trains at 64. Keep
  `--accelerator.gradient_accumulation.steps` at 1: lerobot-train steps the learning-rate schedule once per
  batch.
- To match a single-GPU recipe exactly, divide its batch by the GPU count, or keep the per-GPU batch and expect
  fewer steps to be needed. Start with the default `--policy.optimizer_lr=5e-5`; if loss is unstable at a large
  effective batch, lower it or raise `--policy.scheduler_warmup_steps`.
- `--steps` and `--save_freq` count steps, not samples (with accumulation at 1, each step is one optimizer update), so 4 GPUs see 4x the data per step.
- `--num_workers` is per GPU: 4 GPUs x 8 workers starts 32 video-decoding processes. Lower it if CPU or RAM runs
  out.
- `--accelerator.mixed_precision=bf16` needs Ampere or newer; use `fp16` on older GPUs.
- `--trackio.enable=true --trackio.project=nexarm-turbovla` logs from the main process only.

### Outputs

In `--output_dir`, every `--save_freq` steps, `checkpoints/<step>/` (with `last` pointing to the newest) holds:

- `pretrained_model_ema/`: averaged (EMA) weights, best for rollout.
- `pretrained_model/`: live weights and `train_config.json`.
- `training_state/`: optimizer, scheduler and EMA state.

Each model folder carries the ordered camera keys, image size and normalization statistics, which rollout
reads. Resume an interrupted run like ACT (section 3, Resume): it restores weights, optimizer state, EMA and
step count.

## 3. Train ACT on several GPUs

`examples/nexarm/train_stack_bowls_act.py` checks the dataset, then starts the LeRobot trainer through
Accelerate (DDP). It accepts any NexArm dataset with the front and wrist cameras (and uses `top` when present),
so it trains on both sim tasks despite its name. Do not wrap it in `accelerate launch` yourself.

### Stack bowls, 4 GPUs

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run python examples/nexarm/train_stack_bowls_act.py \
    --repo-id thanhkt/nexarm_stack_bowls_sim_mapped \
    --num-gpus 4 --mixed-precision bf16 \
    --output-dir outputs/train/act_stack_bowls_4gpu \
    --batch_size=8 --accelerator.gradient_accumulation.steps=1 --num_workers=4
```

Add `--dry-run` first to print the dataset summary and the exact `accelerate` command without starting
training.

### Pick and place

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run python examples/nexarm/train_stack_bowls_act.py \
    --repo-id local/nexarm_sim_pick_place \
    --dataset-root outputs/datasets/nexarm_sim_pick_place \
    --num-gpus 4 --mixed-precision bf16 \
    --output-dir outputs/train/act_pick_place_4gpu \
    --batch_size=8 --accelerator.gradient_accumulation.steps=1 --num_workers=4
```

### Settings

- The base settings are in `examples/nexarm/stack_bowls_act.yaml`: 100-action chunks (5 s at 20 fps),
  100,000 steps, a checkpoint every 5,000 steps, and the last 10 % of episodes held out for loss evaluation.
  Any `--key=value` flag after the launcher's own flags overrides the YAML (for example `--steps=50000`).
- Effective batch = `batch_size x accelerator.gradient_accumulation.steps x GPUs`. The YAML's single-GPU value is 2 x 8 = 16;
  the 4-GPU example uses 8 x 1 x 4 = 32. Raise `batch_size` and lower accumulation on large GPUs.
- `--mixed-precision bf16` needs Ampere or newer; use `fp16` on older GPUs.
- `--num_workers` is per GPU.
- ACT does not read the prompt. The published dataset has one bowl order, so that is no problem there; on data
  with all six orders an ACT policy is not told which one, so it learns them only from the image. Use TurboVLA
  when the instruction matters.
- `--pretrained PATH_OR_HUB_ID` starts from an existing NexArm ACT checkpoint with the same cameras.

### Resume

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run accelerate launch --num_processes=4 --multi_gpu --mixed_precision=bf16 \
    -m lerobot.scripts.lerobot_train \
    --config_path=outputs/train/act_stack_bowls_4gpu/checkpoints/last/pretrained_model/train_config.json \
    --resume=true
```

This restores weights, optimizer state and step count.

Checkpoints are under `--output-dir/checkpoints/<step>/pretrained_model`, with `last` pointing to the newest.

## 4. Train B-spline Policy on several GPUs

B-spline Policy (`--policy.type=bspline`, [plugin README](../../policies/lerobot_policy_bspline/README.md)) is a
diffusion policy and trains through Accelerate (DDP) like TurboVLA. Before each step, every GPU process fits a
B-spline to each action window of its part of the batch. That fit runs on the CPU, about 2 ms per window, and the
GPU waits for it. `--policy.bspline_fit_workers=N` spreads it over N processes per GPU; 4 workers cut it about 3x.

### Stack bowls, 4 GPUs

The experiment config [`train_bspline.yaml`](../../experiments/261024-bspline-vs-diffusion-stack-bowls/train_bspline.yaml)
trains at batch 64, which does not fit an 8 GB GPU. Four GPUs at 16 each reproduce it. That config points at the
earlier local sim data, so the command replaces the dataset with the published one (the root is where LeRobot
downloads it) and writes to its own folder:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run accelerate launch --multi_gpu --num_processes=4 --main_process_port=29500 \
    -m lerobot.scripts.lerobot_train \
    --config_path=experiments/261024-bspline-vs-diffusion-stack-bowls/train_bspline.yaml \
    --dataset.repo_id=thanhkt/nexarm_stack_bowls_sim_mapped \
    --dataset.root=$HOME/.cache/huggingface/lerobot/thanhkt/nexarm_stack_bowls_sim_mapped \
    --output_dir=outputs/train/bspline_stack_bowls_4gpu --job_name=bspline_stack_bowls \
    --batch_size=16 --policy.bspline_fit_workers=4 --num_workers=4
```

`scripts/nexarm/train_bspline_multi_gpu.sh DATASET_ROOT OUTPUT_DIR BATCH MAX_STEPS SAVE_STEPS` runs B-spline Policy
with its default options on every visible GPU (`NUM_GPUS=4` to choose, `FIT_WORKERS` for the fit pool, default 4);
extra `lerobot-train` flags, such as `--policy.resize_shape='[120,160]'`, go after the five arguments. It adds no
EMA or mixed precision, so its runs stay comparable with a plain `diffusion` run.

### Settings

- `--batch_size`, `--steps`, `--save_freq` and `--num_workers` behave as for TurboVLA (section 2): batch and
  workers are per GPU, steps count optimizer updates.
- `--policy.bspline_fit_workers` is per GPU too. Each fit worker loads PyTorch and LeRobot once (a few seconds and
  a few hundred MB of RAM). The example above starts 4 x (4 + 4) = 32 worker processes; keep
  `GPUs x (num_workers + bspline_fit_workers)` at or below the CPU core count.
- The option only affects training speed; the fit, and so the trained policy, is the same for any value.
- Resume with `--config_path=<output_dir>/checkpoints/last/pretrained_model/train_config.json --resume=true` under
  the same `accelerate launch` line, as for ACT.

## 5. Evaluate in simulation

### TurboVLA

```bash
MUJOCO_GL=egl uv run lerobot-eval \
    --policy.path=outputs/train/turbovla_stack_bowls_4gpu/checkpoints/last/pretrained_model_ema \
    --env.type=nexarm --env.task=NexArmStackBowls-v0 --env.stack_order=red,blue,black --eval.n_episodes=50 \
    --output_dir=outputs/eval/turbovla_stack_bowls_4gpu
```

The cameras, image size and normalization come from the checkpoint. In the stack-bowls scene the environment
gives each episode the prompt of its bowl order. `--env.stack_order=red,blue,black` keeps the one order of the
published dataset; drop it for a checkpoint trained on all six orders. The env uses the standard joint mapping by
default, like the dataset. Up to 10 episode videos are saved under `--output_dir`.
`lerobot-eval` reports `pc_success`. For how far the failed episodes got, run `lerobot-nexarm-eval` with the
same flags: it adds `pc_<stage>` (`pc_picked_middle`, `pc_nested_middle`, ...) to the log and to
`eval_info.json`, and each episode's stage flags to its task's metrics. It logs seeded episodes only, so keep `--seed` set (1000 by default).

### B-spline Policy

Same `lerobot-eval` command with `--policy.path=<output_dir>/checkpoints/last/pretrained_model`. The experiment
README lists the [stack-bowls eval commands](../../experiments/261024-bspline-vs-diffusion-stack-bowls/README.md#command),
including a run with `--policy.bspline_speed_up=2.0`.

### ACT (pick and place)

```bash
MUJOCO_GL=egl uv run lerobot-nexarm-sim-benchmark \
    --policy act=outputs/train/act_pick_place_4gpu/checkpoints/last/pretrained_model \
    --episodes 50 --device cuda \
    --output-dir outputs/nexarm_sim_benchmark
```

It reports success rate, failure reasons and inference latency on fixed seeds. It covers pick and place only;
check stack-bowls ACT policies with `lerobot-eval --env.type=nexarm --env.task=NexArmStackBowls-v0
--env.stack_order=red,blue,black`
([Rollout, Run it in simulation](rollout.md#run-it-in-simulation)).

Held-out loss tells you training is working, not that the arm succeeds. Judge checkpoints by simulated success
rate, then on the real arm.

## 6. Before running on the real arm

Follow [Calibration, Part 3](calibration.md#part-3-sim-to-real): it checks the joint mapping, cameras, scene and
follower settings before the first run, gives the rollout command, and maps each kind of real failure back to
the calibration step that fixes it. The standard joint mapping was measured on the owner's follower; on another
arm, or after re-assembly, measure yours first, or sim-trained policies can move some joints the wrong way.

## Troubleshooting

| Symptom                                                           | Fix                                                                                                                                                             |
| ----------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Generation fails to create an OpenGL context, or images are black | `MUJOCO_GL=egl` is not set, or the driver has no EGL. Check `nvidia-smi` and that `libegl1` is installed.                                                       |
| Generator: `Dataset already exists: <root>`                       | Delete the folder or pass `--resume`.                                                                                                                           |
| Generator: `--resume` refused because of `joint_mapping`          | The folder was made with another mapping (e.g. the identity mapping, before the standard one became the default). Generate a new dataset in a new folder.       |
| Many `quality_*` or `ik_failed_*` rejects                         | The reasons are listed in `generation_report.json`. A fresh checkout of the models usually accepts 90–100 %; a big drop means the sim assets changed.           |
| `accelerate launch`: `Address already in use`                     | Another run uses port 29500. Pass a different `--main_process_port`.                                                                                            |
| NCCL hangs at start                                               | Try `NCCL_P2P_DISABLE=1`; on cloud machines also check `NCCL_SOCKET_IFNAME`.                                                                                    |
| CUDA out of memory                                                | Lower the per-GPU batch and raise gradient accumulation to keep the effective batch; for TurboVLA keep accumulation at 1 and add `--policy.freeze_vision=true`. |
| GPUs mostly idle, CPU at 100 %                                    | Video decoding is the bottleneck. Lower `--num_workers` per GPU if RAM is short, or generate with `--no-video`.                                                 |
| TurboVLA: dataset metadata not found at the local root            | `--dataset.root` must be the folder that contains `meta/info.json`.                                                                                             |
| TurboVLA: `No module named 'turbovla'`                            | Add `--extra turbovla` to the `uv sync` line.                                                                                                                   |
| ACT launcher: `Requested N GPUs, but only M are visible`          | `CUDA_VISIBLE_DEVICES` lists fewer GPUs than `--num-gpus`.                                                                                                      |
