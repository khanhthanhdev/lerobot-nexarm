# 261216-dem-mot-sweep80

## Hypothesis

DEM's action tokens read the observation through a gated cross-attention into context tokens that are one linear projection of the encoder outputs. With Mixture-of-Transformers (MoT, as in pi0) the context gets its own transformer, and every action block attends jointly over that layer's context keys and values and its own tokens ([plugin README](../../policies/lerobot_policy_dem/README.md#context-fusion-mixture-of-transformers-research)). On the 80 SWEEP-Bench conveyor tasks this should beat DEM `e0`, which succeeds in 61.82% of the official 13-speed grid.

The reference is arm `e0` of `261202-dem-clock-sweep80`, trained in the `lerobot-nexarm-clock` checkout: same data, cameras, head size, seed, schedule and 200k steps of batch 32. `context_fusion: mot` is the only change to the model. The plugin's single head pass per step and fused AdamW leave the loss unchanged (gradients agree to 1e-7 in fp32), so they do not confound the comparison.

## Data

| Field             | Value                                                                                                                                                                                          |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Dataset `repo_id` | [`thanhkt/sweep80_av1`](https://huggingface.co/datasets/thanhkt/sweep80_av1) at revision `0e6d4a5a7021703af24b685093b2ba8d4ac95c5c`, 8.6 GB: `Damin3927/SWEEP-Bench` converted to LeRobot v3.0 |
| Content           | 80 tasks, 16,000 episodes, 1,259,153 frames at 20 fps; exterior and wrist cameras as 224 px AV1; belt speed 0.10 to 0.40 m/s, read as `observation.environment_state`                          |
| Episodes used     | All 16,000 for training, as `e0`; no held-out split                                                                                                                                            |

On `VU-PROD-GPU-02` the dataset is already at `/mnt/disk1/backup_user/25thanh.tk/sweep80`.

## Command

On a single-GPU server such as an RTX 5090 (32 GB), from a clone of this repo with [uv](https://docs.astral.sh/uv/) and FFmpeg installed (torchcodec decodes the AV1 videos with the system FFmpeg):

```bash
tmux new-session -d -s dem-mot-sweep80 experiments/261216-dem-mot-sweep80/train.sh
```

[`train.sh`](train.sh) runs `uv sync --locked --extra dem --extra training`, downloads the dataset to `~/data/sweep80` if it is missing, and trains [`train.yaml`](train.yaml) into `outputs/train`, logging to `outputs/train.log` and W&B. Run it again to resume from `checkpoints/last`. `GPU`, `DATASET_ROOT`, `OUT_DIR` and `NUM_WORKERS` override the defaults, and extra arguments go to `lerobot-train`, such as `--wandb.enable=false` without a W&B login.

- 200k steps of batch 32, 2k warmup and 200k decay steps, EMA 0.999, checkpoints every 50k steps: all as `e0`.
- Image augmentation runs on the GPU in chunks of 16, so 4 data workers are enough.
- The lock's torch 2.10 is built with CUDA 12.8, which supports the RTX 5090; the server needs an NVIDIA driver of 570 or newer.
- `--policy.compile_vision=true` sends the ConvNeXt through `torch.compile` for about 6% more speed on the real-data run; it needs a C compiler and changes nothing in the checkpoint.

A 300-step run of this config on a shared RTX A5000 of `VU-PROD-GPU-02` (the lerobot-nexarm-clock venv, torch 2.11, with this checkout's DEM plugin): 18.45 GB (`mem_gb`), 0.45 to 0.49 s per step after the first 100 with data loading under 0.02 s, so 200k steps take about 26 hours on an A5000. `meanflow_mse` fell from 1.92 at step 50 to 0.87 at step 300.

## Checkpoint

Not trained yet. Evaluate `checkpoints/200000/pretrained_model_ema` on all 80 tasks at the 13 official speeds, 20 episodes per cell, as `e0`; copy it to `VU-PROD-GPU-02`, where SWEEP-Bench and its assets are installed.

## Results

| Arm (13-speed grid, 80 tasks, 20 episodes per cell) | Success rate             | Notes           |
| --------------------------------------------------- | ------------------------ | --------------- |
| `e0`, DEM (261202)                                  | 61.82% (12,858 / 20,800) | Cross-attention |
| `e0` + MoT                                          |                          |                 |
