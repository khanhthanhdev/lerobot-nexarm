# 261114-rtpolicy-stack-bowls-single-order

## Hypothesis

RTPolicy ([plugin](../../policies/lerobot_policy_rtpolicy/README.md)) reached 52.3 % mean success on RoboTwin2's 50 tasks with a frozen DINOv3 ConvNeXt, three fused camera views compressed to 12 tokens, and a four-step flow-matching DiT. Single-order stack-bowls (red bottom, blue middle, black top) needs no language, so it compares RTPolicy's vision and action head directly with the B-spline Policy ([261027](../261027-bspline-stack-bowls-single-order/README.md)) and DEM ([261026](../261026-dem-stack-bowls-single-order/README.md)) runs on the same data. Trained from scratch (RTPolicy's RoboTwin2 pretraining has 14-D actions), it should at least grasp and nest the middle bowl; the cross-view fusion should help most where the front view hides the bowl under the gripper.

## Data

| Field             | Value                                                                                                                                                              |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Dataset `repo_id` | `local/nexarm_stack_bowls_red_blue_black_1k` (1000 episodes, 427,929 frames, one order; front, wrist and top cameras at 640x480, 30 fps)                           |
| Revision          | local; merge of the two 500-episode sets, generation commands and seeds in [261026-dem-stack-bowls-single-order](../261026-dem-stack-bowls-single-order/README.md) |
| Episodes used     | all                                                                                                                                                                |

## Command

```bash
uv sync --locked --extra rtpolicy   # plus your profile's extras; DINOv3 weights are gated: hf auth login

setsid nohup env CUDA_VISIBLE_DEVICES=0 uv run lerobot-train \
    --config_path experiments/261114-rtpolicy-stack-bowls-single-order/train.yaml \
    > experiments/261114-rtpolicy-stack-bowls-single-order/train.log 2>&1 < /dev/null &

# Held-out layouts (eval seeds start at 1000000), the trained order, EMA weights.
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl uv run lerobot-nexarm-eval \
    --policy.path=experiments/261114-rtpolicy-stack-bowls-single-order/outputs/train_rtpolicy/checkpoints/last/pretrained_model_ema \
    --env.type=nexarm --env.task=NexArmStackBowls-v0 --env.stack_order=red,blue,black \
    --eval.n_episodes=20 --eval.batch_size=1 --seed=1000000 \
    --output_dir=experiments/261114-rtpolicy-stack-bowls-single-order/outputs/eval_rtpolicy
```

- On one RTX A5000 at batch 32: 13 GB allocated (20.7 GB in `nvidia-smi`), 0.88 s/step in a 200-step smoke run and 1.13 steps/s in the full run, so 100k steps take about 25 hours. 417M parameters train (DiT 345M, adapter 41M, fuser 17M) next to the frozen 88M backbone; data loading is not the bottleneck (0.05 s/step), although every sample decodes 3 frames per camera because LeRobot loads images for the 3 state steps.
- A checkpoint is 8.8 GB (weights 1.9 GB, EMA weights 1.9 GB, training state 5.0 GB), so the four of this run take 35 GB.
- Each chunk executes all 29 generated actions (about 1 s at 30 fps), as RTPolicy does on RoboTwin2. If the arm overshoots, evaluate with `--policy.n_action_steps=8`.
- Smoke-tested on CPU only (2026-11-14): 4 `lerobot-train` steps on `outputs/datasets/check_stack_bowls_kp` with the real ConvNeXt-Base and a small DiT, a resume without Hub access, and one 40-step `lerobot-nexarm-eval` episode.

## Checkpoint

Trained on `vishc-server-2`, GPU 4, 2026-11-14 05:23 to 2026-11-15 07:43 UTC (26.3 h, 1.06 steps/s); final loss about 0.002. W&B run [`npfeb3fj`](https://wandb.ai/thanhkt27507-vsu/lerobot-nexarm/runs/npfeb3fj). The step-100k checkpoint was evaluated, then deleted on 2026-11-16 with the dataset (see Notes); it was never on the Hub.

- Code: worktree `~/code/lerobot-nexarm-rtpolicy` on the local branch `feat/rtpolicy` (`origin/main` 96d91a4 plus the uncommitted RTPolicy plugin, applied as a patch), `uv sync --locked --extra core_scripts --extra training --extra nexarm --extra rtpolicy`.
- Data and outputs: `/mnt/users/25thanh.tk/lerobot-nexarm-rtpolicy`, linked as the worktree's `outputs/` and this folder's `outputs/`. The home directory is at its quota (249 of 252 GB); a checkpoint written there fails with `Disk quota exceeded`.
- Dataset: was `hf download thanhkt/nexarm_stack_bowls_red_blue_black_1k --repo-type dataset`; that Hub repo has been deleted.
- Follow it with `tmux attach -t rtpolicy-train` or `tail -f experiments/261114-rtpolicy-stack-bowls-single-order/outputs/train.log`.

## Results

| Policy   | Setting                   | Episodes | Success rate | Notes                                                                                                                                                                                                                                                                                                                                                   |
| -------- | ------------------------- | -------- | ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| rtpolicy | sim, order red,blue,black | 20       | 0/20 (0 %)   | 100k EMA, `n_action_steps=29`. No stage reached (not even picking the middle bowl); every episode ran to the 900-step limit. In the videos of episodes 0 and 3, the arm reaches toward the bowls but the gripper never closes on one. It hovers between bowls with the gripper open (near the red bowl in episode 0, over the black bowl in episode 3). |

## Notes

- **Superseded by [261115](../261115-rtpolicy-stack-bowls-sim-real/README.md).** The 0/20 above is confounded: the 1k set was rendered before `96d91a4` moved the front and top cameras, and the eval ran at `96d91a4`, so the policy saw front and top views it never trained on (mean pixel difference 77 and 62 of 255 against the dataset's first frame at the same layout; the wrist camera did not move).
- With the old cameras restored in the eval env, it still scored 0 on the first 14 held-out and 4 training layouts. On seed 0 the arm follows the expert to within about 10 ticks and closes the gripper on time, but the jaws close fully (2829) instead of stopping on the rim (about 2706), so the bowl is not held; the arm then drifts about 500 ticks off the carry path. With `n_action_steps=8` it did not pick at all.
- Ruled out: inference (predictions on training frames within 2-9 ticks of the recorded actions), arm dynamics (replaying recorded actions in the current env stacks all three bowls) and ignoring the cameras (another episode's images raise the error about 6 times).
- The dataset is gone: the server copy was deleted on 2026-11-15, and the Hub repo `thanhkt/nexarm_stack_bowls_red_blue_black_1k` (last revision `a440aa0c`) and this run's checkpoint on 2026-11-16. The DEM (261026) and B-spline (261027) runs trained on the same 1k set, so they cannot be retrained from the Hub.
