# ACT on real NexArm stack-bowl data

Run from the repository root. By default the launcher uses the legacy 2-camera Hub dataset [thanhkt/nexarm_stack_bowls](https://huggingface.co/datasets/thanhkt/nexarm_stack_bowls), pins its Hub revision, and checks `robot_type`, the six joint/gripper channels and the front/wrist cameras (plus `top` when the dataset has it). fps and camera resolution are read from the dataset metadata. ACT is conditioned on images and joint state; it does not consume the task text.

Install the full NexArm profile from [Install, Dependency profiles](../../docs/getting-started/install.md#dependency-profiles).

To train on the 3-camera root built by the collection launcher (local only, see [Data collection](../../docs/guides/data-collection.md)), pass both the id and its directory:

```bash
uv run python examples/nexarm/train_stack_bowls_act.py \
  --repo-id thanhkt/nexarm_stack_bowls_top_20fps \
  --dataset-root ~/.cache/huggingface/lerobot/thanhkt/nexarm_stack_bowls_top_20fps
```

A policy trained on the legacy 2-camera dataset needs `--no-top-cam` at rollout (`rollout.py` exits on a camera mismatch); a policy trained on the 3-camera root needs the top camera.

```bash
# Verify actual AV1 video decoding and action padding using episode 0.
uv run python examples/nexarm/train_stack_bowls_act.py --check-data

# Inspect the setup without starting training.
uv run python examples/nexarm/train_stack_bowls_act.py --dry-run

# Initial ACT training: ImageNet-pretrained ResNet18, new ACT transformer.
uv run python examples/nexarm/train_stack_bowls_act.py

# Fine-tune an existing compatible NexArm ACT checkpoint in a new run.
uv run python examples/nexarm/train_stack_bowls_act.py \
  --pretrained /path/to/checkpoints/last/pretrained_model \
  --output-dir outputs/train/nexarm_stack_bowls_act_finetune
```

`--pretrained` also accepts a Hugging Face ACT model ID. The checkpoint must have matching camera names/shapes and six-dimensional state/actions; ensure its joint order and physical units match this dataset. Checkpoint architecture, including action chunk size, is preserved. LeRobot replaces the normalization statistics with those from the stack-bowl dataset and starts a new optimizer. A complete LeRobot checkpoint includes the saved pre/post processors.

The YAML starts with batch size 2 and eight gradient accumulation steps (effective batch 16) for an 8 GB GPU. Memory use depends on checkpoint architecture; lower batch size if necessary. Fresh ACT uses 100-action chunks (5 s at 20 fps; 3.3 s on the 30 fps legacy dataset). The trainer holds out the last 10% of episodes per task for loss evaluation, evaluates up to 256 samples every 5,000 steps, and saves resumable checkpoints every 5,000 steps. Dataset normalization statistics are provided by the dataset, rather than recomputed on the training split. Held-out loss does not measure physical stacking success.

```bash
# Short training smoke test; writes a separate checkpoint.
uv run python examples/nexarm/train_stack_bowls_act.py \
  --output-dir outputs/train/nexarm_stack_bowls_act_smoke \
  --steps=1 --batch_size=1 --accelerator.gradient_accumulation.steps=1 --num_workers=0

# Adjust the duration and batch settings.
uv run python examples/nexarm/train_stack_bowls_act.py \
  --steps=50000 --batch_size=1 --accelerator.gradient_accumulation.steps=16

# Resume weights AND optimizer state from an interrupted run.
uv run lerobot-train \
  --config_path=outputs/train/nexarm_stack_bowls_act/checkpoints/last/pretrained_model/train_config.json \
  --resume=true
```

Use `--repo-id owner/dataset` to select another real NexArm dataset with the same joint and camera contract. The simulation dataset to use is `--repo-id thanhkt/nexarm_stack_bowls_sim_mapped` (3 cameras, 20 fps, standard joint mapping; see [Sim training](../../docs/guides/sim-training.md#the-published-simulation-dataset)); do not train on older sim data made without the standard mapping or at 30 fps. `--check-data` with a local root requires the episode data and videos to already exist locally.

Use `--dataset-root /absolute/path/to/dataset` for an existing local copy, or `--revision COMMIT_SHA` to reproduce a particular Hub version. Relative output paths are resolved from your current directory. Hub data is cached under `HF_LEROBOT_HOME/prepared/<repo_id>/COMMIT_SHA` to avoid reusing stale recordings. Video files contain multiple episodes, so even `--check-data` can download hundreds of megabytes. Model publishing and W&B are disabled by default.

## Three GPUs on one machine

The launcher prepares metadata once and uses Accelerate to launch the LeRobot trainer directly. Each GPU receives a model replica and a different batch; gradients are synchronized and the main process saves checkpoints. Do not wrap this launcher itself in `accelerate launch`.

```bash
CUDA_VISIBLE_DEVICES=0,1,2 uv run python examples/nexarm/train_stack_bowls_act.py \
  --num-gpus 3 --mixed-precision fp16 \
  --pretrained /absolute/path/to/pretrained_model \
  --output-dir outputs/train/stack_bowls_act_3gpu \
  --batch_size=2 --accelerator.gradient_accumulation.steps=3 --num_workers=2
```

Replace the checkpoint path with the downloaded NexArm ACT `pretrained_model` directory; omit `--pretrained` for initial training. Add `--dry-run` to inspect the distributed command without starting workers, including on a machine with fewer GPUs. Installation is the same full profile linked above.

Effective batch size is `batch_size × accelerator.gradient_accumulation.steps × GPUs`: the example uses `2 × 3 × 3 = 18`, close to the single-GPU preset's 16. Keeping the preset's accumulation of 8 would instead give batch 48 on three GPUs. For larger GPUs, increase batch size and reduce accumulation to keep roughly the same effective batch. `--num_workers` is per GPU, so the example starts six loader workers in total. Use `bf16` instead of `fp16` if every selected GPU supports it.

Keep the existing learning rate and step count initially, compare held-out loss and measured throughput, and tune from there. DDP keeps a complete ACT model on each GPU; GPU memory is not pooled. Speedup depends on GPU interconnect and AV1 video decoding, and is not guaranteed to reach 3×. See [LeRobot multi-GPU training](https://huggingface.co/docs/lerobot/multi_gpu_training).
