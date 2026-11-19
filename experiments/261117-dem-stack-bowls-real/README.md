# 261117-dem-stack-bowls-real

## Hypothesis

DEM stacked the bowls in 25% of sim episodes with a single order ([261026](../261026-dem-stack-bowls-single-order/README.md)), and every failure picked the top bowl first. Trained on the real demonstrations alone, it should grasp, carry and nest on the real arm. This gives the DEM entry next to the real-only ACT baseline ([261116-act](../261116-act-stack-bowls-real/README.md)) and the RTPolicy fine-tune ([261116-rtpolicy-real](../261116-rtpolicy-stack-bowls-real-finetune/README.md)), on the same data, cameras and hold-out.

## Data

| Field             | Value                                                                                                                                                                                      |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Dataset `repo_id` | `thanhkt/nexarm_stack_bowls_sim_real_realonly`, local only: episodes 0-163 of `thanhkt/nexarm_stack_bowls_sim_real` at `1cc8ac82` (164 episodes, 40,658 frames; front, wrist, top; 20 fps) |
| Episodes used     | 147 train (36,374 frames), 17 held out for eval loss (`eval_split: 0.1`, the last 10 %), as in 261116-act                                                                                  |

How the subset was cut and checked is in [261116-act](../261116-act-stack-bowls-real/README.md#data). No joint mapping or sim calibration: the real demos and the arm both use raw servo ticks. The state and action standard deviations are 113-407 ticks per joint, so no joint's z-score is ill-conditioned.

## Command

```bash
uv sync --locked --extra dem --extra training
CUDA_VISIBLE_DEVICES=0 uv run --no-sync lerobot-train --config_path experiments/261117-dem-stack-bowls-real/train.yaml
```

- The 261026 recipe (plugin defaults: global conditioning, lr 5e-5 head / 2.5e-5 vision, 2000 warmup updates, cosine decay to 0; EMA 0.999; vision tower under bf16 autocast, head in fp32), with all three cameras (768 vision tokens).
- Three cameras at batch 32 run out of memory on a 24 GB A5000, so the run uses batch 16 with two accumulated micro-batches. `steps`, the warmup and the decay count micro-batches (40k, 4k, 40k); EMA and the optimizer count updates (20k of 32 samples, as 261116-act: about 17.6 passes over the training frames). The dispersive term is computed per micro-batch of 16.
- 14.7 GB at 0.37 s per micro-batch (GPU-bound: data loading 0.006 s), so the run takes about 4.1 hours. At the same update count the losses match the stopped two-camera run (`meanflow_mse` 1.947 against 1.948 after 200 updates).
- Held-out loss every 4k micro-batches on 512 samples. DEM's loss is the adaptive-weighted MeanFlow loss plus the dispersive term, with random noise and times per call, so watch `meanflow_mse` and the trend, not the absolute value.

### Why three cameras

A first run used the paper's two views (front, wrist) at batch 32 and was stopped at about 600 steps (`outputs/train_dem_2cam_stopped`, W&B `83xuhssu`):

- A checkpoint's image inputs are the dataset's image features (front, wrist, top), not `camera_keys`, and `rollout.py` stops unless the opened cameras match them. A two-view DEM would still need the top camera open on the rig and would ignore it.
- The top view carries information on this data: blanking it raised ACT's held-out error from 71.0 to 87.9 ticks ([261116-act-occlusion-masking](../261116-act-occlusion-masking/README.md#results)).
- ACT and RTPolicy on this data use all three, so the comparison is like for like.

### Trimmed run: without the still start

Every real episode opens with the leader held still while the recording runs: 21-59 frames (median 32, about 1.6 s) in which the action stays within 10 ticks of its first value, 13.1% of all frames. Over those frames the images and the state barely change, yet the 16-step targets go from "hold for 0.8 s" to "hold, then start", because only the operator knew when to start. A policy can learn to hesitate at the rest pose. The ends are still too (median 24 frames), but there the bowls are stacked and holding still is the right behaviour, so they are kept.

[`train_trimmed.yaml`](train_trimmed.yaml) is `train.yaml` on a copy that starts each episode 3 frames before the leader first moves more than 10 ticks ([`tools/nexarm/trim_idle_start.py`](../../tools/nexarm/trim_idle_start.py), defaults):

```bash
uv run python tools/nexarm/trim_idle_start.py \
    --root outputs/datasets/nexarm_stack_bowls_sim_real_realonly \
    --new-root outputs/datasets/nexarm_stack_bowls_sim_real_realonly_trimmed \
    --new-repo-id thanhkt/nexarm_stack_bowls_sim_real_realonly_trimmed
CUDA_VISIBLE_DEVICES=4 uv run --no-sync lerobot-train --config_path experiments/261117-dem-stack-bowls-real/train_trimmed.yaml
```

- 4,842 frames cut (11.9%; median 29, max 56 per episode): 35,816 frames, 32,016 for training. The videos are hard links to the source's.
- Checked on the server against the source: 40 frames in 10 episodes spread over all four front video files (first kept, second, middle and last frame of each), with identical front, wrist and top frames, state and action, and frame indices and timestamps starting at 0. In each, the first kept action is within 6 ticks of the episode's first action and 3 frames later the leader has moved 11-28 ticks.
- The same 20k updates of 32 as `train.yaml` (about 19.9 passes over the smaller training set). Its held-out episodes are the same 17, trimmed too, so its held-out loss leaves out the easy still frames. On the arm, record the time to the first motion as well as the success rate.

### History, view masking and augmentation run

[`train_history_mask_aug.yaml`](train_history_mask_aug.yaml) is `train_trimmed.yaml` with three changes at once, from scratch (the [plugin README](../../policies/lerobot_policy_dem/README.md#action-history-and-view-masking) describes the first two):

- **Action history** (TEMPO-ACT): the mean action of each of the last 10 s (10 buckets of 20 frames), as 10 cross-attention tokens and through AdaLN; the whole history is hidden in 20% of training samples. The single-order sim run failed by not knowing which bowl came next, which one frame cannot tell and the gripper's past closings can.
- **View masking**: the front and top views are each hidden from the head in 30% of training samples, the setting that gave ACT's lowest held-out error on this data (64.7 against 71.0 ticks; 66.5 against 94.3 with the front blanked).
- **Image augmentation**: LeRobot's default transforms (up to 3 of brightness, contrast, saturation, hue, sharpness and a 5 degree / 5 % affine per frame).

A 200-step smoke run: 14.9 GB, held-out loss computed with the history (1.64 at step 100), 658k more parameters; data loading keeps up (0.008 s per step) and 200 past actions per sample cost nothing to load. On the shared server at load 97 it ran 0.66 s per micro-batch against 0.61 for the trimmed run at the same time. All three change together, so a gain cannot be credited to one of them; the trimmed run is the reference.

## Checkpoint

The untrimmed `train.yaml` run (`vishc-server-2`, GPU 0, from 14:53 server time, W&B run [`m105an9k`](https://wandb.ai/thanhkt27507-vsu/lerobot-nexarm/runs/m105an9k)) was stopped at about step 3,800 of 40k on request, before its first checkpoint, so only the trimmed run is trained. Checkpoints come every 10k micro-batches (5k updates); evaluate `pretrained_model_ema`. Not on the Hub.

The trimmed run trained on GPU 4 from 15:10 to 20:41, tmux session `dem-real-trimmed-261117`, W&B run [`sgjcl8o8`](https://wandb.ai/thanhkt27507-vsu/lerobot-nexarm/runs/sgjcl8o8), into `outputs/train_dem_trimmed` (log `outputs/train_dem_trimmed.log`). `meanflow_mse` fell from 1.95 to 0.06; the held-out loss was lowest at step 16k (-0.216) and ended at -0.131 at 40k, so the model fits the 147 training episodes more closely after 16k than it generalises. Its 40k EMA weights are on `marinelab` as `outputs/models/stack_bowls/dem_real_trimmed_261117_040000_ema` (sha256 of `model.safetensors` checked against the server's): DEM is installed there with `uv pip install --no-deps` (the `dem` package copied from the server, since marinelab cannot reach GitHub), and one 16-action chunk takes 22 ms with three cameras on the RTX 5050 (1.8 GB). The 20k checkpoint, nearer the held-out minimum, stays on the server. The history, masking and augmentation run trained on GPU 0 from 16:55 to 01:31 (8 h 36 min), tmux session `dem-real-history-261117`, W&B run [`quw252tv`](https://wandb.ai/thanhkt27507-vsu/lerobot-nexarm/runs/quw252tv), into `outputs/train_dem_history_mask_aug`. Its final `meanflow_mse` is 0.105 (0.057 for the trimmed run) and its held-out loss is lower than the trimmed run's from 8k on, lowest at 20k:

| Step              | 4k    | 8k     | 12k    | 16k    | 20k    | 24k    | 28k    | 32k    | 36k    | 40k    |
| ----------------- | ----- | ------ | ------ | ------ | ------ | ------ | ------ | ------ | ------ | ------ |
| trimmed           | 0.271 | -0.124 | -0.207 | -0.216 | -0.207 | -0.189 | -0.177 | -0.124 | -0.109 | -0.131 |
| history mask aug. | 0.288 | -0.143 | -0.211 | -0.232 | -0.259 | -0.229 | -0.223 | -0.199 | -0.174 | -0.170 |

The history run's held-out loss uses its history and no masking or augmentation, so the two rows score different inputs; the comparison is a trend, not a ranking. Its 40k EMA weights are on `marinelab` as `outputs/models/stack_bowls/dem_real_history_mask_aug_261117_040000_ema` (all 7 files' sha256 checked against the server's); its 20k checkpoint, at the held-out minimum, stays on the server. Its plugin code is the working tree's (`policies/lerobot_policy_dem` copied onto the worktree), not a commit. Roll it out with the synchronous engine (the `rollout.py` default): the RTC engine never fills its history. The trimmed dataset is `/mnt/users/25thanh.tk/lerobot-nexarm-rtpolicy/outputs/datasets/nexarm_stack_bowls_sim_real_realonly_trimmed`, linked into the worktree's `outputs/datasets/`.

- Code: worktree `~/code/lerobot-nexarm-dem` at `origin/main` `6414af321`, synced with `--extra dem --extra training` (`wandb` is in `training`). The dataset is linked from `~/code/lerobot-nexarm-rtpolicy/outputs/datasets/`.
- Outputs: `/mnt/users/25thanh.tk/lerobot-nexarm-dem/experiment-outputs-261117-dem-real`, linked as this folder's `outputs/`; the log is `outputs/train_dem.log`.

## Results

| Policy                                          | Setting                        | Episodes | Success rate | Notes |
| ----------------------------------------------- | ------------------------------ | -------- | ------------ | ----- |
| dem, trimmed                                    | real arm, order red,blue,black | 10       |              |       |
| dem, trimmed + history + masking + augmentation | real arm, order red,blue,black | 10       |              |       |

## Notes

- Roll out with all three cameras at 20 fps, as in the [stack-bowls rollout guide](../../docs/guides/stack-bowls-rollout.md). DEM predicts 16 actions (0.8 s at 20 fps) and executes the first 8; check the inference time on the rig's GPU, since three ConvNeXt-B passes run every 8 steps.
- Not evaluated in sim: the policy never saw sim frames.
