# 261116-act-stack-bowls-real

## Hypothesis

A quick ACT baseline trained only on the real demonstrations of the stack-bowls sim + real mix should stack the bowls on the real arm, and gives a real-arm reference for the RTPolicy run on the full mix ([261115](../261115-rtpolicy-stack-bowls-sim-real/README.md)).

## Data

| Field             | Value                                                                                                                                                                                     |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Source dataset    | `thanhkt/nexarm_stack_bowls_sim_real`, revision `1cc8ac82ae483c225e6b565f2e17d426f608a250` (464 episodes; 0-163 real, 164-463 sim)                                                        |
| Dataset `repo_id` | `thanhkt/nexarm_stack_bowls_sim_real_realonly`, local only: episodes 0-163 of the source (164 episodes, 40,658 frames, one order red,blue,black; front, wrist and top at 640x480, 20 fps) |
| Episodes used     | 147 train, 17 held out for eval loss (`eval_split: 0.1`, the last 10 %)                                                                                                                   |

The real half needs no joint mapping: the real demos store raw servo ticks, and the policy reads and writes raw ticks on the arm. The probe mapping and the sim calibration describe the sim only, so this run does not use them.

The subset was cut with `lerobot-edit-dataset` rather than `--dataset.episodes`, because a subset selected with `--dataset.episodes` keeps the whole mix's normalization stats. The mix's state mean differs from the real data's by up to 450 ticks (`shoulder_pan` 2155 against 2584, `elbow_flex` 2238 against 1788). The cut was checked on the server:

- 164 episodes and 40,658 frames, as in the source's episodes 0-163;
- state, action and decoded frames of all three cameras are identical to the source's at frames 0, 20,000 and 40,657;
- one frame per episode of each camera shows that camera's view in every episode, so no camera streams are swapped.

## Command

```bash
uv run lerobot-edit-dataset \
    --repo_id thanhkt/nexarm_stack_bowls_sim_real --root outputs/datasets/nexarm_stack_bowls_sim_real \
    --new_repo_id thanhkt/nexarm_stack_bowls_sim_real_realonly \
    --new_root outputs/datasets/nexarm_stack_bowls_sim_real_realonly \
    --operation.type delete_episodes \
    --operation.episode_indices "$(python3 -c 'print(list(range(164, 464)))')"

CUDA_VISIBLE_DEVICES=0 uv run lerobot-train --config_path experiments/261116-act-stack-bowls-real/train.yaml
```

- `train.yaml`: ACT defaults: ResNet-18 backbone, chunk 100 (5 s at 20 fps), learning rate 1e-5, no temporal ensembling.
- `train_chunk20.yaml`: the same with 20-action chunks (1 s at 20 fps) and temporal ensembling (`temporal_ensemble_coeff: 0.01`, `n_action_steps: 1`): the policy runs every step and averages the up to 20 chunks that cover it, weighting older predictions more, as in the ACT paper. Each step needs one forward pass inside the 50 ms budget at 20 fps.
- Batch 32, 20k steps, bf16 autocast. On one RTX A5000, bf16 runs 1.75 steps/s against 1.44 for fp32, with the same loss at step 100 (3.90 against 3.91), so the run takes about 3.2 hours. The GPU is the bottleneck: data loading takes 0.01 s of each step.

## Checkpoint

`train.yaml` trained on `vishc-server-2`, GPU 2, from 2026-11-16 06:17 (server time); W&B run [`d58gsuju`](https://wandb.ai/thanhkt27507-vsu/lerobot-nexarm/runs/d58gsuju). It stopped at step 18,260: from 09:30 the user's memory cgroup was over its 48 GB soft limit (`memory.high`) and every job stalled, and the run was then killed. The last checkpoint is step 15,000 (`checkpoints/015000`). Held-out loss was flat from step 2k (0.664) to 18k (0.626). Not on the Hub.

- Copied to `marinelab` as `outputs/models/stack_bowls/act_real_261116_015000_n20`, with `n_action_steps` set to 20 in its `config.json`: the policy predicts 100 actions and executes the first 20 (1 s) before it predicts again. One prediction takes 21 ms on the RTX 5050.
- `train_chunk20.yaml` (W&B [`f6olx7br`](https://wandb.ai/thanhkt27507-vsu/lerobot-nexarm/runs/f6olx7br)) was stopped at step 611 by the server's 2-GPU-per-user limit and saved no checkpoint.
- Code: worktree `~/code/lerobot-nexarm-rtpolicy` (the 261115 worktree; ACT is upstream LeRobot).
- Outputs: `/mnt/users/25thanh.tk/lerobot-nexarm-rtpolicy/experiment-outputs-261116-act`, linked as this folder's `outputs/`. Checkpoints every 5k steps.

## Results

| Policy                       | Setting                        | Episodes | Success rate | Notes |
| ---------------------------- | ------------------------------ | -------- | ------------ | ----- |
| act 15k, `n_action_steps` 20 | real arm, order red,blue,black | 10       |              |       |

## Notes

- Roll out with all three cameras (front, wrist, top) and at 20 fps, the rate of the data.
- Not evaluated in sim: the policy never saw sim frames.
