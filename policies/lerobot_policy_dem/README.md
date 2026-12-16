# lerobot_policy_dem

[DEM, the Decoupled Embodiment Model](https://github.com/Apollo-Lab-Yale/decoupled-embodiment-model), as a LeRobot policy plugin. It registers the policy type `dem`; the model code is the paper's `dem` package, pinned by commit in the root `pyproject.toml`.

DEM is made of three networks that never see each other: a DINOv3 ConvNeXt-B vision encoder (stage-3 tokens, 16 × 16 × 512 per 256 px camera), a frozen NeoBERT language encoder (32 instruction tokens) and a 107M MeanFlow action head that reads both through cross-attention and maps noise to a 16-step action chunk in one forward pass.

Status: training and inference run through `lerobot-train`, `lerobot-eval` and `lerobot-rollout`. The paper's trained weights are not public, so everything trains from the public DINOv3 and NeoBERT checkpoints. Results on the stack-bowls sim:

| Run (local, not kept unless linked)                                                        | Data                      | Steps | Sim success | Finding                                                                                                                                                                                                                   |
| ------------------------------------------------------------------------------------------ | ------------------------- | ----- | ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| v1: paper recipe, three cameras, batch 16                                                  | 1000 episodes, six orders | 100k  | 0/10        | The head ignored the instruction and the state (chunk change 0.3 across the six prompts and 1.2 for a swapped state, against 25 between noise draws); `meanflow_mse` spiked up to 12,554 until the learning rate decayed. |
| v2: the defaults below, two cameras, batch 32, EMA                                         | the same                  | 5k    | not run     | Stable (largest `meanflow_mse` 1.9) and the state is used (chunk change 282), but the instruction is still ignored (0.7). Stopped.                                                                                        |
| [single order](../../experiments/261026-dem-stack-bowls-single-order/README.md): v2 recipe | 500 episodes, one order   | 50k   | 5/20 (EMA)  | Grasp, carry and nest work; every failure picks the black (top) bowl first.                                                                                                                                               |

## Install

The package is a workspace member pulled by the `dem` extra; plain `uv sync` does not install it.

```bash
uv sync --locked --extra dem   # plus the extras of your profile, see docs/getting-started/install.md
```

`facebook/dinov3-convnext-base-pretrain-lvd1689m` is gated: accept its terms on the Hub and run `hf auth login` once. `chandar-lab/NeoBERT` is public. `dem` asks for `transformers>=5.13`; the root `pyproject.toml` overrides that with lerobot's own range (`<5.6`), on which the `dem` test suite passes.

## Training

```bash
uv run lerobot-train --config_path experiments/261026-dem-stack-bowls-single-order/train.yaml
```

The model and loss defaults are the paper's; the conditioning and the learning rates are not:

| Change from the paper                               | Why                                                                                                                                                                                                                                                  | Paper behaviour                                                                                  |
| --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `--policy.global_conditioning=true` (`head_dem.py`) | The instruction (4 learned queries pool the NeoBERT tokens) and the state also enter every head block through AdaLN, so they cannot be drowned out by hundreds of vision tokens. The new output layer starts at zero, so step 0 is the paper's head. | `--policy.global_conditioning=false`                                                             |
| lr 5e-5 head / 2.5e-5 vision, 2000 warmup steps     | At 1e-4 / 5e-5 without warmup the MeanFlow error spiked up to 12,554 until the learning rate had decayed.                                                                                                                                            | `--policy.optimizer_lr=1e-4 --policy.optimizer_vision_lr=5e-5 --policy.scheduler_warmup_steps=0` |

The single-order config also trains on the paper's two views (front + wrist, `--policy.camera_keys`), at batch 32 with EMA weights (`--ema.enable=true --ema.decay=0.999`; evaluate `pretrained_model_ema`).

The rest follows the paper:

| Paper (`dem` README)                                        | `lerobot-train`                                                                                                                    |
| ----------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| weight decay 1e-4, betas (0.9, 0.95), clipping 1.0          | `--policy.optimizer_weight_decay`, `--policy.optimizer_betas`, `--policy.optimizer_grad_clip_norm`                                 |
| cosine schedule                                             | `cosine_decay_with_warmup`, `--policy.scheduler_decay_steps` (cut to `--steps` when larger)                                        |
| dispersive weight 0.25, `ratio_r_eq_t = 0.5`                | `--policy.dispersive_weight`, `--policy.ratio_r_eq_t`                                                                              |
| vision under bf16 autocast, head and loss in fp32           | `--policy.vision_bf16_autocast` (the head stays fp32 even under `--accelerator.mixed_precision`)                                   |
| vision fine-tuned with the head (final configuration)       | `--policy.freeze_vision=false`                                                                                                     |
| chunk 16, 256 px, 32 language tokens, `new100m` head, 1 NFE | `--policy.chunk_size`, `--policy.image_size`, `--policy.max_language_tokens`, `--policy.head_size`, `--policy.num_inference_steps` |

On one RTX A5000, before the changes under Training speed, three cameras at batch 16 used 12.7 GB and ran at 2.9 steps/s; two cameras at batch 32 used 18.1 GB and ran at 1.7 steps/s.

### Training speed

The GPU step is the bottleneck, not the data loader: in the sweep6 runs (`small` head, 224 px, two cameras, batch 32, 3 workers) loading a batch takes 0.008 s of a 0.3 s step. A step of the paper's model spends half its time in the backward pass, a fifth in the vision encoder's forward pass and a fifth in the head's Jacobian-vector product. Two always-on changes and one option cut it:

| Configuration                                                               | `new100m`, 256 px, synthetic batch 32 | Peak memory | sweep6 with `lerobot-train` |
| --------------------------------------------------------------------------- | ------------------------------------- | ----------- | --------------------------- |
| `dem`'s objective and unfused AdamW (for reference)                         | 420 ms                                | 17.1 GB     | 400 ms                      |
| The plugin: one head pass per step (`objective.py`) and fused AdamW on CUDA | 345 ms                                | 15.9 GB     | 330 ms                      |
| With `--policy.compile_vision=true`                                         | 298 ms                                | 15.8 GB     | 310 ms                      |

Both columns are from one idle RTX A5000 with torch 2.11; the sweep6 column is the wall time per step between steps 100 and 300, data loading and EMA included.

- **One head pass.** `dem`'s objective runs the head inside the Jacobian-vector product and again for the dispersive regularizer's hidden state. `SinglePassMeanFlowObjective` takes that hidden state from the first pass (367 ms on its own). With the same seed the loss is the same and the gradients agree to 1e-7 in fp32 (1e-4 with TF32 and bf16); the sweep6 runs log the same loss to three decimals for 300 steps.
- **Fused AdamW** is one kernel call per parameter group.
- **`compile_vision`** sends the vision encoder through `torch.compile`: Inductor writes Triton kernels for the ConvNeXt. It is off by default because it adds about a minute to the first step (10 s once Inductor's cache is warm) and needs a C compiler. Only training is compiled, so rollouts start as before, and checkpoints are the same with or without it.
- **Tried, not kept.** `channels_last` on the ConvNeXt (342 ms against 345 ms). `torch.compile` on the head: it fails on the forward-mode Jacobian-vector product. A tangent pass on detached weights followed by one autograd pass: 0.9 GB less, but 385 ms.
- `lerobot-train` already turns on `cudnn.benchmark` and TF32 matrix products, and keeps the head in fp32 because of the Jacobian-vector product.
- Step times vary with what else runs on the machine: a CPU-heavy job next to the training run cost up to 100 ms per step here.

Differences from the paper code:

- **Normalization.** LeRobot z-scores state and action (`MEAN_STD`) and the model's own normalizers stay the identity. The paper's two stages (q01/q99 scaling to [-1, 1], then z-scoring) form one affine map per dimension, which equals z-scoring the raw values.
- **Padding.** As in `dem`, the loss covers every step of the chunk; past the episode end LeRobot repeats the last action.
- **Multi-GPU.** The MeanFlow target is a `torch.func.jvp` through the head; it is checked on a single GPU only.
- **Gripper.** No gripper snapping (TurboVLA snaps to open or closed): DEM's output is used as predicted.

The total loss can go below zero: the dispersive term is a log-mean-exp, which is at most 0. It also hides trouble, because the adaptive weight divides out large errors: watch `meanflow_mse`, and on a checkpoint check that the chunk changes with the instruction (the v1 run's changed by 0.3 raw units across the six stacking orders, against 25 between noise draws).

## Action history and view masking

Both are off by default and need `global_conditioning` (the default).

**Action history** (TEMPO-ACT, [TEMPO](https://github.com/tempo-robot/TEMPO)): one frame does not tell DEM which step of a long task it is on, which is how the single-order run picked the top bowl first. `--policy.history_buckets=10 --policy.history_bucket_frames=20` gives the head the mean normalized action of each of the last 10 s at 20 fps:

- Training loads the `history_buckets * history_bucket_frames` past actions with the chunk (`action_delta_indices` starts that far back); frames before the episode start are left out of the means, and a bucket with none is masked.
- The buckets enter the head twice: as cross-attention tokens with a learned position each, and through a zero-initialised MLP into the AdaLN conditioning.
- `history_dropout` (0.2) hides the whole history in that fraction of training samples, so the policy still acts at the start of an episode and cannot lean on the history alone (copying its own past motion).
- In a rollout the policy remembers the actions `select_action` returned since `reset()`. The synchronous engine (`lerobot-rollout`'s default, and `lerobot-eval`) calls `select_action`; the RTC engine calls `predict_action_chunk` and would roll out with an empty history.

**View masking** (M3 whole-view dropout): `--policy.camera_dropout_keys='["observation.images.front","observation.images.top"]' --policy.camera_dropout_prob=0.3` hides each listed camera's tokens from the head's cross-attention in that fraction of training samples, so the policy does not depend on a view that the arm can occlude. Inference sees every view unless `hidden_camera_keys` lists some: those views are hidden on every inference call, for a camera that has moved since recording. Set it at rollout (`rollout.py --hide-cameras front`, or `--policy.hidden_camera_keys='["observation.images.front"]'`) on a checkpoint trained with that view in `camera_dropout_keys`; the camera stays connected.

## Context fusion: Mixture-of-Transformers (research)

Off by default (`--policy.context_fusion=cross_attention` is the paper). `--policy.context_fusion=mot` replaces the gated cross-attention of every head block by joint attention with a context expert, as in pi0. The code is `mot.py`; it needs `global_conditioning`.

- The context tokens (vision, instruction, state, history buckets) get their own transformer of the head's width and depth. The paper's context is one linear projection of the encoder outputs.
- Layer `i` of the action expert attends over the context expert's keys and values of layer `i` and its own action tokens. The two experts share attention and no weights.
- The context attends to the context only, so its expert runs once per observation and serves every head call (the Jacobian-vector product, the dispersive pass, every sampling step).
- View masking, the history buckets and the AdaLN conditioning work as with cross-attention. The weights differ, so a checkpoint loads only with the `context_fusion` it was trained with.
- The context expert runs under bf16 autocast on CUDA (`--policy.context_bf16_autocast`, on by default), like the vision encoder: it carries no tangent of the MeanFlow Jacobian-vector product, which is what keeps the action expert in fp32. Against an fp32 context the head's output differs by 8e-4 (relative).

MoT costs more than cross-attention, mostly in training, where the context expert's 545 × 545 attention is backpropagated. Measured on an idle RTX A5000 with the `new100m` head, two cameras and randomly initialised towers:

| Fusion            | Head parameters               | Head pass at inference | Training step, batch 24 | batch 32        |
| ----------------- | ----------------------------- | ---------------------- | ----------------------- | --------------- |
| `cross_attention` | 113.8M                        | 9 ms                   | not measured            | 0.35 s, 15.9 GB |
| `mot`             | 145.7M (context expert 50.8M) | 15 ms                  | 0.38 s, 17.1 GB         | 0.46 s, 21.4 GB |

The memory is PyTorch's peak allocation, which is below what `nvidia-smi` shows, so batch 32 with `mot` leaves little room on a 24 GB GPU; with the context expert in fp32 it ran out of memory. The only `mot` training so far is a 300-step run on sweep6 (`small` head, loss 1.34 to 0.50, against 1.32 to 0.34 for `cross_attention`), which is too short to compare them: its success rate is unknown.

## Action parameterization (research)

Off by default (`--policy.action_param=velocity` is the paper). These options test whether SECD's curve + monotone clock (arXiv 2609.23305) helps a small one-step policy; they need `global_conditioning`. The code is `curve_clock.py` and `head_dem.CurveClockHead`.

| Option                                                          | What it does                                                                                                                                                                                                                                                                    |
| --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `action_param=action`                                           | The head outputs the clean chunk `x` and returns the velocity `u = (z - x) / max(t, clock_t_floor)` (pixel MeanFlow's x-prediction, as SOAR does for actions). `dem`'s objective trains it unchanged, and the one-step sample is exactly `x`                                    |
| `action_param=curve`, `curve_ctrl_points`                       | The `H` outputs are a cubic curve over progress sampled at uniform progress; a fixed least-squares map turns them into `curve_ctrl_points` control points, read at the clock                                                                                                    |
| `clock=uniform\|global\|conditioned`, `clock_knots`             | No clock; one learned clock for every observation; or a clock predicted from the action tokens. `clock_knots` logits are interpolated to `H - 1` positive increments (`chunk_size - 1` is SECD's free clock, which made chunks jerkier than the demonstrations in a CPU test)   |
| `action_mse_weight`, `clock_align_weight`, `curve_align_weight` | Losses on a one-step sample from fresh noise (`r = 0, t = 1`): MSE to the demonstrated chunk, and SECD's clock and curve alignment to the normalized arc-length targets. Logged as `action_mse`, `clock_align`, `curve_align`; a curve also logs `clock_kl` (0 = uniform clock) |
| `clock_override=uniform\|demo_mean`                             | Inference only: replace the learned clock by the uniform one, or by the running mean of the demonstration clocks (saved in the checkpoint), to test whether the prediction depends on the observation                                                                           |
| `env_state_as_proprio`                                          | Appends `observation.environment_state` (for SWEEP-Bench, the encoded conveyor speed) to the state the head reads                                                                                                                                                               |

## Processing

| Step   | What it does                                                                                                                                                                                                  |
| ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| State  | z-scored with the dataset statistics                                                                                                                                                                          |
| Images | float frames in [0, 1], in `--policy.camera_keys` order (default: the dataset's order), resized to `image_size` inside the policy with `dem.preprocess_images`; ImageNet normalization happens in the encoder |
| Task   | passed as text and encoded by NeoBERT once per distinct string (an empty task falls back to `--policy.default_task`)                                                                                          |
| Action | z-scoring undone                                                                                                                                                                                              |

`select_action` predicts a `chunk_size` chunk and executes the first `n_action_steps` (default 8).

A checkpoint holds every weight, frozen NeoBERT included (1.6 GB), so `from_pretrained` builds the towers without downloading the Hub weights and only fetches the NeoBERT tokenizer.

## Smoother rollouts

Each chunk is a one-step sample from fresh noise, and nothing ties it to the chunk still executing, so the arm can jump every `n_action_steps` where the next chunk lands in another mode. Two inference options, set at rollout without retraining (`rollout.py` flags in brackets), make consecutive chunks agree:

- `--policy.inference_noise=fixed` (`--inference-noise fixed`) draws one noise per episode at `reset()` and reuses it; `zero` starts every chunk from the noise mean. Either way the chunk depends on the observation alone. `random` (default) is the paper.
- `--policy.temporal_ensemble_coeff=0.01 --policy.n_action_steps=1` (`--temporal-ensemble 0.01`) predicts a chunk every step and executes the exponentially weighted mean of every chunk's prediction for that step (LeRobot's `ACTTemporalEnsembler`). The policy then runs every control step, so its inference time must fit one step (22 ms for three cameras on an RTX 5050). The RTC engine calls `predict_action_chunk` and skips the ensemble.

`rollout.py --interpolation-multiplier N` also sends interpolated servo targets between actions.

## Tests

```bash
uv run pytest policies/lerobot_policy_dem -q
```

The tests build DEM with randomly initialised towers and a small head on CPU (about 3 minutes). They check plugin discovery, the defaults, the processors, that the loss reaches the head, the vision encoder and the global conditioning branch (and not the frozen NeoBERT), the action queue, a save/load round trip, and that the globally conditioned head starts as the paper's head, reads the instruction and the state through AdaLN alone, ignores padded instruction tokens and supports the forward-mode JVP, and that the MoT head reads the context, hides masked tokens and trains through the policy. They need the NeoBERT tokenizer in the local Hugging Face cache, or network access.
