# lerobot_policy_rtpolicy

[RTPolicy](https://github.com/D-Robotics-AI-Lab/RTPolicy), the real-time multi-view visuomotor policy of D-Robotics (32.9 Hz on an S600 in INT16), as a LeRobot policy plugin. It registers the policy type `rtpolicy`.

RTPolicy encodes every camera with a frozen DINOv3 ConvNeXt, fuses the views with alternating per-view and cross-view attention, and compresses each view to 2 × 2 tokens (at 480 × 640, three views go from 900 tokens to 12). A flow-matching DiT then turns noise into a trajectory in four Euler steps: the first 3 steps are the observed states, the remaining 29 the actions to execute.

With the defaults, 417M parameters train (DiT 345M, adapter 41M, fuser 17M) next to the frozen 88M ConvNeXt-Base.

Status: the model matches RTPolicy's code (below), and `lerobot-train` (including a resume) and `lerobot-nexarm-eval` ran end to end on CPU with a small DiT. `lerobot-rollout` uses the same `select_action` and processors but has not been run. It has not been trained on NexArm data yet; [261114-rtpolicy-stack-bowls-single-order](../../experiments/261114-rtpolicy-stack-bowls-single-order/README.md) is the first run.

## Why the model code is copied

DEM and TurboVLA come in as their own packages pinned by commit. RTPolicy cannot: its `rtpolicy` package pins `lerobot==0.3.3`, `transformers==4.56.0`, `diffusers==0.33.1` and older `safetensors`, `accelerate` and `timm`, and its model module does not import on transformers 5 (its `@dataclass` subclass of `PretrainedConfig` fails with `non-default argument 'shape_meta' follows default argument`). Every submodule loads through that module.

So [`vision_rtpolicy.py`](src/lerobot_policy_rtpolicy/vision_rtpolicy.py) and [`dit_rtpolicy.py`](src/lerobot_policy_rtpolicy/dit_rtpolicy.py) copy the vision tower and the DiT from commit [`2a090e5`](https://github.com/D-Robotics-AI-Lab/RTPolicy/tree/2a090e509555f227ea07bac69da2339b11fc1ccc) (Apache-2.0, see [LICENSE](LICENSE); the repository's `pyproject.toml` says AGPL-3.0, its LICENSE file and README say Apache-2.0). The modules keep RTPolicy's names, so a state dict maps over by renaming `vision.` to `obs_encoder.scene_encoder.`. [`modeling_rtpolicy.py`](src/lerobot_policy_rtpolicy/modeling_rtpolicy.py) re-implements `compute_loss` and `conditional_sample` on LeRobot's normalized batches.

Checked against RTPolicy's own code (upstream checkout, transformers 5.5.4, its `dit_fm_policy.py` loaded without the failing decorator, the same weights): the scene tokens and the four-step chunks are identical (max difference 0.0) and the training loss agrees to 1e-7, with three 240 × 320 views (resized to 256 × 320 on both sides).

## Install

```bash
uv sync --locked --extra rtpolicy   # plus the extras of your profile, see docs/getting-started/install.md
```

`facebook/dinov3-convnext-base-pretrain-lvd1689m` is gated: accept its terms on the Hub and run `hf auth login` once. A new policy downloads it; a checkpoint does not (the backbone's architecture is saved in `vision_backbone_config`).

## Training

```bash
uv run lerobot-train --config_path experiments/261114-rtpolicy-stack-bowls-single-order/train.yaml
```

The defaults are RTPolicy's RoboTwin2 recipe ([`ft_dinov3cnnb_3v_30k.yaml`](https://github.com/D-Robotics-AI-Lab/RTPolicy/blob/2a090e509555f227ea07bac69da2339b11fc1ccc/configs/rtpolicy_train/ft_dinov3cnnb_3v_30k.yaml) with `dit_fm.yaml` and `dinov3cnnl_3v_cnn_b.yaml`):

| RTPolicy                                                      | `lerobot-train`                                                                                                             |
| ------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| DINOv3 ConvNeXt-Base, frozen                                  | `--policy.vision_backbone`, `--policy.freeze_vision=true`                                                                   |
| fuser depth 1, 16 heads, MLP ratio 2; adapter to 2 × 2 × 1024 | `--policy.fuser_depth`, `--policy.fuser_num_heads`, `--policy.adapter_shape_out`, `--policy.adapter_dim_out`                |
| DiT 2048 wide, 8 blocks, 32 heads                             | `--policy.hidden_size`, `--policy.depth`, `--policy.num_heads`                                                              |
| horizon 32, 3 state steps, 1 image step                       | `--policy.horizon`, `--policy.n_obs_steps` (images: latest frame only)                                                      |
| execute all 29 generated steps                                | `--policy.n_action_steps`                                                                                                   |
| NFE4; flow times `(0.999 - u) / 0.999`, `u ~ Beta(1.5, 1)`    | `--policy.num_inference_steps`, `--policy.noise_beta_alpha`, `--policy.noise_beta_beta`, `--policy.noise_s`                 |
| AdamW lr 1e-4, betas (0.95, 0.999), wd 1e-6, clip 1.0         | `--policy.optimizer_lr`, `--policy.optimizer_betas`, `--policy.optimizer_weight_decay`, `--policy.optimizer_grad_clip_norm` |
| cosine schedule, 5 % warmup                                   | `--policy.scheduler_warmup_steps`, `--policy.scheduler_decay_steps` (cut to `--steps` when larger)                          |
| bf16 mixed precision                                          | `--policy.bf16_autocast=true` (vision tower and DiT on CUDA; fp32 weights and loss)                                         |
| state and action min/max-scaled to [-1, 1]                    | `MIN_MAX` normalization                                                                                                     |
| EMA                                                           | `--ema.enable=true`                                                                                                         |

The learning rate is the from-scratch one (`dit_fm.yaml`); RTPolicy fine-tunes at 2e-5 from its 300K-step RoboTwin2 pretraining, which uses 14-D Agilex actions and cannot be loaded for 6-D NexArm actions as is.

Differences from RTPolicy's code:

- **What is generated.** RTPolicy's RoboTwin2 recipe generates future states (`action_key: state`) from step `t + 1`. Here the generated steps are the recorded actions from step `t`, the LeRobot convention; NexArm actions are joint targets in the state's units, which the shared trajectory needs (state and action must have the same size).
- **DiT precision.** RTPolicy stores the DiT weights in bf16; here they stay fp32 and run under bf16 autocast.
- **Left out:** the static-joint mask (all-false in RTPolicy's configs), delta and end-effector action keys, RTPolicy's whole-model ONNX/TensorRT export (only the backbone runs in TensorRT here, see [Faster inference](#faster-inference)) and the streaming trajectory stitcher.
- **History loading.** LeRobot loads every observation key for the 3 state steps, so each sample decodes 3 frames per camera and the policy keeps the latest.

## Faster inference

`--policy.vision_runtime=tensorrt` runs the frozen DINOv3 backbone, most of a chunk's time, as an fp16 TensorRT engine at inference; the fuser, adapter and DiT stay in PyTorch, and training is unchanged. Install the extra on the machine that runs the policy:

```bash
uv sync --locked --extra rtpolicy --extra rtpolicy_tensorrt   # plus your profile's extras; NVIDIA GPUs only
```

The first chunk exports the backbone to ONNX and builds the engine (about 30 s), then caches it under `~/.cache/lerobot_policy_rtpolicy/`, keyed by the backbone weights, the input shape, the GPU and the TensorRT version; later runs load it in under a second. `rollout.py` passes no `--policy.*` flags, so for the real arm set `"vision_runtime": "tensorrt"` in the checkpoint's `config.json`.

On an RTX 5050 with three 480 × 640 views (checkpoint of [261115](../../experiments/261115-rtpolicy-stack-bowls-sim-real/README.md)):

| `vision_runtime` | Chunk of 29 actions | First chunk                  | Actions against `eager`, same noise |
| ---------------- | ------------------- | ---------------------------- | ----------------------------------- |
| `eager`          | 80 ms               | 1 s                          | —                                   |
| `tensorrt`       | 61 ms               | 0.3 s with the engine cached | mean 0.9, max 4 ticks               |

The backbone alone takes 43 ms in PyTorch with fp16 weights and 21 ms as the engine. The rest of the chunk is the DiT (4 steps of 4.4 ms) and the fuser and adapter (about 3 ms). `torch.compile(mode="max-autotune")` on an fp16 copy of the vision tower reached 72 ms after a 48 s compile on every start, so it is not offered.

## Processing

| Step   | What it does                                                                                                                                                                |
| ------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| State  | min/max-scaled to [-1, 1]; `select_action` keeps the last `n_obs_steps` (the first one repeated after a reset)                                                              |
| Images | float frames in [0, 1], in `--policy.camera_keys` order (default: the dataset's order); resized inside the policy to multiples of 32 (480 × 640 stays), ImageNet-normalized |
| Action | the [-1, 1] scaling undone                                                                                                                                                  |

## Tests

```bash
uv run pytest policies/lerobot_policy_rtpolicy -q
```

The tests build RTPolicy with a random tiny backbone and a small DiT on CPU (about 15 s, no download). They check plugin discovery, the defaults, the processors, the image resize, that the loss trains everything but the frozen backbone, that `select_action` conditions on the last states in order, the action queue, and a save/load round trip without the Hub weights.
