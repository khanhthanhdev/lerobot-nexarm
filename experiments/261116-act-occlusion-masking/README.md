# 261116-act-occlusion-masking

## Hypothesis

When the gripper reaches into a bowl, the arm hides it from the front and top cameras, and only the wrist camera still sees the jaws. ACT trained on the real demos ([261116-act](../261116-act-stack-bowls-real/README.md)) cannot do the first pick on the real arm. One possible cause is that it leans on the front view, which loses the gripper exactly when the grasp needs it.

MaskVLA ([arXiv 2609.23565](https://arxiv.org/abs/2609.23565)) masks about 10 % of the main camera during fine-tuning so that a multi-view policy uses the wrist camera more; it also targets overfitting to the demo trajectories on small datasets. M3 ([arXiv 2608.22419](https://arxiv.org/abs/2608.22419)) drops whole views during training instead. FlashVLA ([arXiv 2505.21200](https://arxiv.org/abs/2505.21200)) shows that a VLA keeps its success rate with 62.5 % of its visual tokens.

Hypotheses:

1. Masking the front and top cameras in training makes ACT pick the middle bowl more often on the real arm.
2. ACT does not need its 900 visual tokens (three 480 × 640 frames, one ResNet-18 token per 32 × 32 pixels). At 320 × 240 it gets 240, and should do as well.

## Data

| Field             | Value                                                                                                                             |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| Dataset `repo_id` | `thanhkt/nexarm_stack_bowls_sim_real_realonly`, local only: episodes 0-163 of `thanhkt/nexarm_stack_bowls_sim_real` at `1cc8ac82` |
| Episodes used     | 147 train, 17 held out for eval loss (`eval_split: 0.1`), as in 261116-act                                                        |

How the subset was cut and checked is in [261116-act](../261116-act-stack-bowls-real/README.md#data).

## Command

Every variant trains ACT from scratch with the settings of 261116-act (ResNet-18, chunk 100, learning rate 1e-5, batch 32, 20k steps, bf16, seed 1000). Use the command at the top of [`train.yaml`](train.yaml) plus these flags. The policy type is `act_mask` ([plugin](../../policies/lerobot_policy_act_mask/README.md)): upstream ACT with the masks applied to the normalized frames. With no flags it gives exactly upstream ACT's actions.

| Variant    | Flags                                                                                                             | Idea                                                                   |
| ---------- | ----------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| `baseline` | none                                                                                                              | ACT, retrained to 20k (261116-act stopped at 18k, last checkpoint 15k) |
| `patch10`  | `--policy.mask_camera_keys '["observation.images.front","observation.images.top"]' --policy.mask_patch_ratio 0.1` | MaskVLA: 5 of the 48 cells of 80 × 80 px in each view                  |
| `patch25`  | same, `--policy.mask_patch_ratio 0.25`                                                                            | 12 cells, closer to how much the arm covers                            |
| `viewdrop` | `--policy.mask_camera_keys '["observation.images.front","observation.images.top"]' --policy.mask_view_prob 0.3`   | M3: drop each third-person view whole                                  |
| `w320`     | `--policy.image_width 320`                                                                                        | 80 tokens per camera instead of 300                                    |

The wrist camera is never masked. Masks apply only in training, so every variant runs on whole frames. Start with `baseline` and `patch10`, then `viewdrop`; the server allows two GPUs per user.

## Evaluation

### Offline, on the held-out episodes

[`eval_heldout.py`](eval_heldout.py) predicts a chunk at every 5th frame of the 17 held-out episodes (147-163) and compares the first 20 actions with the recorded ones in servo ticks. It runs each checkpoint with whole views and with each camera blanked, and adds the error of holding the current position as a reference. It ranks the variants and shows which camera each one leans on, but only the rollouts measure success.

```bash
CUDA_VISIBLE_DEVICES=6 uv run --no-sync python experiments/261116-act-occlusion-masking/eval_heldout.py \
    experiments/261116-act-occlusion-masking/outputs/{baseline,patch10,patch25,viewdrop,w320}/checkpoints/020000/pretrained_model
```

It writes `outputs/eval_heldout/results.md` and `results.json`.

### Real arm

The policies never saw sim frames, so success is measured on the real arm only. Roll each out as in the [stack-bowls rollout guide](../../docs/guides/stack-bowls-rollout.md#5-run), with `examples/nexarm/rollout.py`, all three cameras, `--fps 20` and `--duration 90`. Set `n_action_steps` to 20 in the checkpoint's `config.json`, as for 261116-act. Use the same 10 start layouts for every variant, following [Compare the models](../../docs/guides/stack-bowls-rollout.md#6-compare-the-models).

On `marinelab` the 20k checkpoints of baseline, patch25 and viewdrop are in `~/code/lerobot-nexarm/outputs/models/stack_bowls/act_occl_<variant>_020000_n20`, with `n_action_steps` 20. The `act_mask` plugin is installed there with `uv pip install --no-deps -e`, and one chunk takes 21 ms on the RTX 5050. `baseline_nofront` and `viewdrop_nofront` link to the same weights with the front camera blanked. [`rollout.sh`](rollout.sh) runs one trial with the rig's cameras at 20 fps for 90 s and saves `outputs/rerun/act_occl_<variant>_trial<n>.rrd`:

```bash
cd ~/code/lerobot-nexarm
bash experiments/261116-act-occlusion-masking/rollout.sh viewdrop 1   # FOLLOWER_PORT=/dev/ttyUSB0 when it is the only arm
```

`rollout.sh` writes Rerun to the `.rrd` file only (`NEXARM_RERUN_FILE_ONLY=1`), about 40 MB/s with three raw cameras. With a live viewer that was missing or not reading, Rerun's send buffer filled after a few seconds and blocked the control loop, and the arm froze. The output also goes to `outputs/rerun/act_occl_<variant>_trial<n>.log`. If the follower answers no position read (`TimeoutError: No position reply from NexArm`) while streaming its own frames, its ESP32 is stuck: power-cycle it, or reset it through the USB adapter's RTS line, as `esptool` does.

For each run, note the first stage that failed: no pick of the middle bowl, missed grasp (jaws close beside the rim), dropped bowl, wrong placement.

To see which cameras a policy depends on, set `"blank_camera_keys": ["observation.images.front"]` (or the top camera) in its `config.json` and roll out again. A masked variant should lose less than the baseline.

## Checkpoint

Trained on `vishc-server-2` (server times, UTC, 2026-11-16), at most two GPUs at a time, the per-user limit. All runs are 20k steps at batch 32.

| Variant    | GPU | Trained             | W&B                                                                          | Final train loss (L1) |
| ---------- | --- | ------------------- | ---------------------------------------------------------------------------- | --------------------- |
| `baseline` | 3   | 14:00-17:16         | [`9wg2b8de`](https://wandb.ai/thanhkt27507-vsu/lerobot-nexarm/runs/9wg2b8de) | 0.190 (0.150)         |
| `w320`     | 6   | 15:09-16:13         | [`gkj8cdmx`](https://wandb.ai/thanhkt27507-vsu/lerobot-nexarm/runs/gkj8cdmx) | 0.182 (0.142)         |
| `patch10`  | 6   | 18:46-22:02         | [`42k0p8oj`](https://wandb.ai/thanhkt27507-vsu/lerobot-nexarm/runs/42k0p8oj) | 0.217 (0.177)         |
| `viewdrop` | 6   | 22:02-01:18 (11-17) | [`ahsue1yu`](https://wandb.ai/thanhkt27507-vsu/lerobot-nexarm/runs/ahsue1yu) | 0.229 (0.191)         |
| `patch25`  | 5   | 18:47-22:04         | [`lw2gyxes`](https://wandb.ai/thanhkt27507-vsu/lerobot-nexarm/runs/lw2gyxes) | 0.237 (0.197)         |

w320 runs at 5.3 steps/s with 5.8 GB of GPU memory; full frames run at 1.75 steps/s with 20 GB. The first launch of patch10 and patch25 (16:13 and 17:16) failed at once: `lerobot-train` reads a list flag only as JSON with quoted strings, and `run_all.sh` passed `[observation.images.front,observation.images.top]`. The script now passes the JSON form and moves on when a variant fails. They were restarted at 18:46 on GPUs 6 and 5 (GPU 3 had another user's job by then): tmux `act-occlusion-261116` runs `run_all.sh patch10 viewdrop` on GPU 6, and `act-occlusion-261116-gpu5` ran the held-out evaluation, then `run_all.sh patch25` on GPU 5. patch25 and patch10 should end around 22:00 and viewdrop around 01:15.

- Code: worktree `~/code/lerobot-nexarm-rtpolicy`, with the `act_mask` plugin copied in and installed by `uv pip install --no-deps -e policies/lerobot_policy_act_mask`; runs use `uv run --no-sync`.
- Outputs: `/mnt/users/25thanh.tk/lerobot-nexarm-rtpolicy/experiment-outputs-261116-act-occlusion`, linked as this folder's `outputs/`: one folder and one `<variant>.log` per variant, and `run_all.log`. Checkpoints every 5k steps.

## Results

### Offline, held-out episodes

Mean absolute error of the first 20 actions in servo ticks (4096 per turn), held-out episodes 147-163, every 5th frame, 20k checkpoints. Gripper error in parentheses. Lower is better.

| Variant               | Whole views   | Front blanked | Top blanked  | Wrist blanked |
| --------------------- | ------------- | ------------- | ------------ | ------------- |
| hold current position | 113.4 (268.0) |               |              |               |
| `baseline`            | 71.0 (157.2)  | 94.3 (177.5)  | 87.9 (186.6) | 101.5 (229.4) |
| `patch10`             | 65.9 (146.6)  | 85.5 (156.9)  | 68.3 (155.3) | 124.4 (275.4) |
| `viewdrop`            | 64.7 (144.8)  | 66.5 (147.5)  | 64.8 (142.8) | 103.3 (237.0) |
| `patch25`             | 63.6 (145.2)  | 75.0 (139.8)  | 67.3 (147.5) | 127.0 (278.0) |
| `w320`                | 67.5 (145.4)  | 92.8 (174.3)  | 75.9 (163.3) | 99.6 (266.6)  |

### Real arm

Real arm, order red, blue, black, 10 layouts each.

| Variant    | Picked middle | Stacked | Front blanked: stacked | Main failure | Notes |
| ---------- | ------------- | ------- | ---------------------- | ------------ | ----- |
| `baseline` |               |         |                        |              |       |
| `patch10`  |               |         |                        |              |       |
| `patch25`  |               |         |                        |              |       |
| `viewdrop` |               |         |                        |              |       |
| `w320`     |               |         |                        |              |       |

## Notes

- If the baseline misses even when the gripper is in plain view of the front camera, occlusion is not its main problem: check the rollout fps, camera order and stats first, then the amount of data.
- The held-out loss of 261116-act was flat from step 2k, so it will not rank the variants; only the rollouts do.
