# 261116-rtpolicy-stack-bowls-real-finetune

## Hypothesis

[261115](../261115-rtpolicy-stack-bowls-sim-real/README.md) stacks the bowls in 80% of sim episodes, but only 164 of its 464 training episodes are real, and its normalization stats are the mix's: the mix's state mean differs from the real data's by up to 450 ticks. Fine-tuning its weights on the real episodes alone, with the real data's stats, should keep what it learned about the task and fit it to the real arm and cameras. It is the RTPolicy counterpart of the ACT real-only baseline [261116-act](../261116-act-stack-bowls-real/README.md), and uses the same data and hold-out.

## Data

| Field             | Value                                                                                                                                                                                      |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Dataset `repo_id` | `thanhkt/nexarm_stack_bowls_sim_real_realonly`, local only: episodes 0-163 of `thanhkt/nexarm_stack_bowls_sim_real` at `1cc8ac82` (164 episodes, 40,658 frames; front, wrist, top; 20 fps) |
| Episodes used     | 147 train, 17 held out for eval loss (`eval_split: 0.1`, the last 10 %), as in 261116-act                                                                                                  |

How the subset was cut and checked is in [261116-act](../261116-act-stack-bowls-real/README.md#data). No joint mapping or sim calibration: the real demos and the arm both use raw servo ticks.

## Command

```bash
CUDA_VISIBLE_DEVICES=6 uv run --no-sync lerobot-train \
    --config_path experiments/261116-rtpolicy-stack-bowls-real-finetune/train.yaml \
    --policy.path experiments/261115-rtpolicy-stack-bowls-sim-real/outputs/train_rtpolicy/checkpoints/060000/pretrained_model_ema \
    --policy.push_to_hub false --policy.optimizer_lr 3e-5 \
    --policy.scheduler_warmup_steps 500 --policy.scheduler_decay_steps 15000
```

- Starts from 261115's EMA weights at 60k steps. Everything else in the policy config (DINOv3 backbone frozen, 4 x 4 tokens per view, chunk and DiT settings) is the checkpoint's.
- `--policy.path` makes `lerobot-train` normalize with the real-only dataset's stats instead of the checkpoint's (it keeps the checkpoint's only on `--resume`).
- Learning rate 3e-5 (a third of 261115's 1e-4), 500 warmup steps, cosine decay to 0 over the 15k steps. Batch 32, EMA 0.999.
- 15k x 32 = 480k samples, about 13 passes over the 36.4k training frames; about 3.7 hours at 1.1 steps/s on one RTX A5000.
- `save_freq` equals `steps`, so the run writes one checkpoint, at the end.
- Loss at step 100 is 0.050, against 1.214 for 261115 from scratch: the weights loaded. It is above 261115's final 0.006 because the normalization changed.

## Checkpoint

Training on `vishc-server-2`, GPU 6, started 2026-11-16 08:53 (server time), tmux session `rtpolicy-real-261116`; W&B run [`cwnglzwb`](https://wandb.ai/thanhkt27507-vsu/lerobot-nexarm/runs/cwnglzwb). Not on the Hub.

- Code: worktree `~/code/lerobot-nexarm-rtpolicy`.
- Outputs: `/mnt/users/25thanh.tk/lerobot-nexarm-rtpolicy/experiment-outputs-261116-rtpolicy-real`, linked as this folder's `outputs/`.

## Results

| Policy   | Setting                        | Episodes | Success rate | Notes |
| -------- | ------------------------------ | -------- | ------------ | ----- |
| rtpolicy | real arm, order red,blue,black | 10       |              |       |

## Notes

- Roll out with all three cameras at 20 fps, as in the [stack-bowls rollout guide](../../docs/guides/stack-bowls-rollout.md). Set `"vision_runtime": "tensorrt"` in the checkpoint's `config.json` for TensorRT inference.
- Not evaluated in sim: the normalization is the real data's, so the sim eval of 261115 does not carry over.
