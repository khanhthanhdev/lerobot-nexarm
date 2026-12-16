# 261216-dem-mot-stack-bowls-real

## Hypothesis

In DEM's head the action tokens read the observation through a gated cross-attention into context tokens that are one linear projection of the encoder outputs. With Mixture-of-Transformers (MoT, as in pi0) the context gets its own transformer, and every action block attends jointly over that layer's context keys and values and its own tokens ([plugin README](../../policies/lerobot_policy_dem/README.md#context-fusion-mixture-of-transformers-research)). Processing the 801 context tokens (768 vision, 32 instruction, 1 state) before the action tokens read them should give a better fit to the held-out real demonstrations than the reference, and more stacks on the real arm.

The reference is the trimmed run of [261117](../261117-dem-stack-bowls-real/README.md#trimmed-run-without-the-still-start) (`train_trimmed.yaml`): same data, cameras, seed, schedule and update count. `context_fusion: mot` is the only change to the model.

## Data

| Field             | Value                                                                                                                                                                                                |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Dataset `repo_id` | `thanhkt/nexarm_stack_bowls_sim_real_realonly_trimmed`, local only: the 164 real episodes of 261117, each starting 3 frames before the leader first moves (35,816 frames; front, wrist, top; 20 fps) |
| Episodes used     | 147 train, 17 held out for eval loss (`eval_split: 0.1`), the same as 261117                                                                                                                         |

On `VU-PROD-GPU-02` the dataset is `/mnt/users/25thanh.tk/lerobot-nexarm-rtpolicy/outputs/datasets/nexarm_stack_bowls_sim_real_realonly_trimmed`, linked into `outputs/datasets/`:

```bash
mkdir -p outputs/datasets
ln -sfn /mnt/users/25thanh.tk/lerobot-nexarm-rtpolicy/outputs/datasets/nexarm_stack_bowls_sim_real_realonly_trimmed outputs/datasets/
```

## Command

```bash
uv sync --locked --extra dem --extra training
tmux new-session -d -s dem-mot-261216 \
  "CUDA_VISIBLE_DEVICES=3 uv run --no-sync lerobot-train --config_path experiments/261216-dem-mot-stack-bowls-real/train.yaml 2>&1 | tee experiments/261216-dem-mot-stack-bowls-real/outputs/train_dem_mot.log"
```

Create `experiments/261216-dem-mot-stack-bowls-real/outputs/` first, or point it at a larger disk with a link as 261117 does.

- Batch 16 with two accumulated micro-batches, 40k micro-batches (20k updates of 32), 4k warmup and 40k decay micro-batches, EMA 0.999, held-out loss every 4k micro-batches on 512 samples: all as the reference.
- `compile_vision: true` sends the ConvNeXt through `torch.compile` (speed only; the checkpoint is the same without it). Drop it if the first step fails to compile.
- Head: 145.7M parameters against 113.8M, the context expert (50.8M) under bf16 autocast.
- The plugin also changed since the reference run: one head pass per step and fused AdamW. Both leave the loss the same (gradients agree to 1e-7 in fp32), so they do not confound the comparison.

A 400-step smoke run on GPU 5, sharing the machine with other jobs: 18.3 GB (`mem_gb`), 0.47 s per micro-batch with data loading at 0.015 s, so the full run takes about 5.3 hours. `meanflow_mse` fell from 1.79 at step 150 to 1.22 at step 400 and the held-out loss from 1.68 at step 200 to 1.31 at step 400. Its step-400 EMA checkpoint loaded with `from_pretrained` and predicted a 16-step chunk in 32 ms on the shared A5000.

## Checkpoint

Not trained yet. Checkpoints come every 10k micro-batches; evaluate `pretrained_model_ema`. Roll it out like the reference (`rollout.py` with all three cameras at 20 fps); a chunk takes longer than the reference's 22 ms on the rig's RTX 5050, since the context expert runs once per chunk, so check the cycle summary.

## Results

Compare the held-out loss per 4k micro-batches with the reference row of the [261117 table](../261117-dem-stack-bowls-real/README.md#checkpoint) (lowest -0.216 at 16k), and `meanflow_mse` at the end (0.057 for the reference).

| Policy                | Setting                        | Episodes | Success rate | Notes |
| --------------------- | ------------------------------ | -------- | ------------ | ----- |
| dem, trimmed (261117) | real arm, order red,blue,black | 10       |              |       |
| dem, trimmed, MoT     | real arm, order red,blue,black | 10       |              |       |
