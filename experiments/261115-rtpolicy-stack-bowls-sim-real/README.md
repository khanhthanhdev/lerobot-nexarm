# 261115-rtpolicy-stack-bowls-sim-real

## Hypothesis

The first RTPolicy run ([261114](../261114-rtpolicy-stack-bowls-single-order/README.md)) scored 0/20, for two reasons. Its eval env did not match its data: the 1k sim set was rendered before `96d91a4` moved the front and top cameras, so the policy saw views it never trained on. And with the old cameras restored it still failed: it reached the middle bowl's rim and closed the jaws a few millimetres off it.

This run trains on the sim + real mix that the current scene, the probe joint mapping and the 20 fps calibration were fitted for, and evaluates in an env built with the same files. It also raises each view's token grid from 2 x 2 to 4 x 4. With train and eval matched, RTPolicy should at least pick and nest the middle bowl in sim.

## Data

| Field             | Value                                                                                                                                            |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| Dataset `repo_id` | `thanhkt/nexarm_stack_bowls_sim_real` (464 episodes, 166,375 frames, one order red,blue,black; front, wrist and top cameras at 640x480, 20 fps)  |
| Revision          | `1cc8ac82ae483c225e6b565f2e17d426f608a250`                                                                                                       |
| Episodes used     | all: 0-163 real (`thanhkt/nexarm_stack_bowls_20fps`), 164-463 sim (`thanhkt/nexarm_stack_bowls_sim_20fps`, train seeds, domain randomization on) |

The sim half was generated with `generate_stack_bowls_dataset.py --fps 20 --order red,blue,black --cameras front,wrist,top`, the scene of `96d91a4` (`bowl_stack_scene.xml` sha256 `19f85e83...`), the joint mapping `servo_4096_v2+probe-9c015ac8f63c` and the calibration fitted on top of it. Both files are in [`sim/calibration/`](../../sim/calibration/):

- `joint_mapping_probe_9c015ac8f63c.json` (sha256 `7fd377f7496d...`)
- `nexarm_sim_calibration_20fps_probe_9c015ac8f63c.json` (sha256 `3a671f91ad12...`, fps 20, delay 0, `hx_servo_v2`)

`outputs/nexarm/joint_mapping_probe_run1.json` on the Windows machine is a different probe (`be3fe4eb7d04`); do not use it with this data.

### Train and eval match

Checked on 4 sim episodes of the mix (seeds 0, 1, 100046, 400011): reset the env at the episode's seed, compare its first frame with the dataset's, then replay the recorded actions open loop.

| Env                                                  | Mean pixel difference (0-255), front / wrist / top | Replay stacks the bowls |
| ---------------------------------------------------- | -------------------------------------------------- | ----------------------- |
| Matched flags below, domain randomization on         | 0.9-1.1 / 1.8-2.5 / 1.2-1.3                        | 4/4                     |
| Matched flags below, domain randomization off (eval) | 42-64 / 28-42 / 36-57 (DR colours differ)          | 4/4                     |
| Env defaults (30 fps, no mapping, no calibration)    | 43-64 / 38-49 / 39-57                              | 0/4                     |

With randomization on, the env renders the dataset's frames almost exactly, and the start state is within 2 ticks. Every eval must pass the four `--env` flags in the command below; the env defaults fail even the recorded actions.

## Command

```bash
uv sync --locked --extra rtpolicy   # plus your profile's extras; DINOv3 weights are gated: hf auth login
hf download thanhkt/nexarm_stack_bowls_sim_real --repo-type dataset \
    --revision 1cc8ac82ae483c225e6b565f2e17d426f608a250 --local-dir outputs/datasets/nexarm_stack_bowls_sim_real

setsid nohup env CUDA_VISIBLE_DEVICES=0 uv run lerobot-train \
    --config_path experiments/261115-rtpolicy-stack-bowls-sim-real/train.yaml \
    > experiments/261115-rtpolicy-stack-bowls-sim-real/train.log 2>&1 < /dev/null &

# Held-out layouts (eval seeds start at 1000000), the trained order, EMA weights, the env the sim data came from.
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl uv run lerobot-nexarm-eval \
    --policy.path=experiments/261115-rtpolicy-stack-bowls-sim-real/outputs/train_rtpolicy/checkpoints/last/pretrained_model_ema \
    --env.type=nexarm --env.task=NexArmStackBowls-v0 --env.stack_order=red,blue,black \
    --env.fps=20 \
    --env.joint_mapping_path=sim/calibration/joint_mapping_probe_9c015ac8f63c.json \
    --env.calibration_path=sim/calibration/nexarm_sim_calibration_20fps_probe_9c015ac8f63c.json \
    --env.assist_release_pos=1600 \
    --eval.n_episodes=20 --eval.batch_size=1 --seed=1000000 \
    --output_dir=experiments/261115-rtpolicy-stack-bowls-sim-real/outputs/eval_rtpolicy
```

- Changes from 261114: the sim + real mix at 20 fps instead of the 30 fps sim-only set; `adapter_shape_out` 4 x 4 (48 scene tokens instead of 12); 60k steps (about 11.5 passes over the data, against 7.5 in 261114) with warmup 3000 and cosine decay over the run.
- On one RTX A5000 at batch 32: 1.1 steps/s, so 60k steps take about 15 hours.
- Each chunk executes 29 actions, 1.45 s at 20 fps. If the arm overshoots, evaluate with `--policy.n_action_steps=8` as well.

## Checkpoint

Trained on `vishc-server-2`, GPU 4, 2026-11-15 12:29 to 2026-11-16 03:45 (server time, 15.3 h), final loss about 0.006; W&B run [`dk0ox9fh`](https://wandb.ai/thanhkt27507-vsu/lerobot-nexarm/runs/dk0ox9fh). Not on the Hub.

- Code: worktree `~/code/lerobot-nexarm-rtpolicy` (`origin/main` 96d91a4 plus the uncommitted RTPolicy plugin).
- Outputs: `/mnt/users/25thanh.tk/lerobot-nexarm-rtpolicy/experiment-outputs-261115`, linked as this folder's `outputs/`. Checkpoints at 20k, 40k and 60k, 8.8 GB each.

## Results

| Policy   | Setting                                | Episodes | Success rate | Notes                                                                                                                                                                                                                                                                             |
| -------- | -------------------------------------- | -------- | ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| rtpolicy | sim, order red,blue,black, matched env | 20       | 16/20 (80 %) | 60k EMA, `n_action_steps=29`, seeds 1000000-1000019. Stages: picked, nested and released middle 100 %; picked top 100 %; nested and released top 95 %. Failures: episodes 11, 12, 15, 18; three of them released the top bowl but did not end as a stack. About 35 s per episode. |
| rtpolicy | real arm, order red,blue,black         | 10       |              |                                                                                                                                                                                                                                                                                   |

## Notes

- The real episodes (35 % of the episodes, 24 % of the frames) do not help in sim; they are there for the real arm. Compare the sim score with a sim-only run on the same 300 episodes if the mix seems to hurt.
- The mapping and calibration describe the sim only. On the real arm the policy reads and writes raw servo ticks, as in the real demos, so no mapping applies there; run its control loop at 20 fps, the rate of both halves of the data.
