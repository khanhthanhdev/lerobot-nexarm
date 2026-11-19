# 261118-dem-history-libero-plus-pro

## Hypothesis

DEM with 10 s of action history (TEMPO-ACT), whole-view masking and image augmentation, trained on plain LIBERO, gives numbers on the LIBERO-Plus and LIBERO-Pro robustness benchmarks that can be set next to the published VLA results. History should help the long-horizon `libero_10` tasks; view masking and augmentation should help LIBERO-Plus's camera, light, background and noise perturbations.

## Data

| Field             | Value                                                                                                                                                                                                        |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Dataset `repo_id` | `lerobot/libero`, revision `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4` (as [261024-turbovla-libero](../261024-turbovla-libero/README.md))                                                                     |
| Content           | 1693 episodes, 273,465 frames at 10 fps; the four suites (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`), 40 tasks; agentview `image` and wrist `image2` at 256 x 256; state 8-D, action 7-D |
| Episodes used     | all; both benchmarks train on plain LIBERO and evaluate on perturbed copies of its tasks, so there is no held-out split                                                                                      |

LIBERO-Plus also publishes a training set with its perturbations (`Sylvest/libero_plus_lerobot`, used for its OpenVLA-OFT+ row); this run does not use it, so it compares with the models trained on plain LIBERO.

## Command

```bash
uv sync --locked --extra dem --extra training
CUDA_VISIBLE_DEVICES=4 uv run --no-sync lerobot-train --config_path experiments/261118-dem-history-libero-plus-pro/train.yaml
```

- The DEM plugin defaults (global conditioning, lr 5e-5 head / 2.5e-5 vision, 2000 warmup steps, cosine decay to 0 at 100k), batch 32, EMA 0.999, 100k steps (about 11.7 passes over the frames).
- History: 10 buckets of 10 frames (10 s at 10 fps), hidden in 20% of samples. View masking: the agentview `image` hidden in 30% of samples, so the wrist view can carry the policy under camera perturbations. LeRobot's default image augmentation.
- A 150-step smoke run: 17.9 GB, `meanflow_mse` 1.82 at step 50 and 1.36 at step 100, data loading 0.003 s per step, 0.83 s per step while the 261117 history run shared the server.

## Evaluation (not set up yet)

Both benchmarks replace the `libero` package (`hf-libero` in the `libero` extra), so each needs its own environment:

- **LIBERO-Plus** ([sylvestf/LIBERO-plus](https://github.com/sylvestf/LIBERO-plus) at `4976dc3`): `pip install -e` the repo, unzip its 6 GB `assets.zip` from `Sylvest/LIBERO-plus` into `libero/libero/`. LeRobot has `--env.type=libero_plus`. 10,030 tasks, one trial each; the per-dimension scores (camera, robot, language, light, background, noise, layout) come from `libero/libero/benchmark/task_classification.json`. Published totals: OpenVLA-OFT 69.6, pi0 53.6, pi0-FAST 61.6, OpenVLA 15.6.
- **LIBERO-Pro** ([Zxy-MLlab/LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) at `eafdb80`): `pip install -e` the repo, add the `bddl_files` and `init_files` from `zhouxueyang/LIBERO-Pro`. Its perturbed suites register under new names in the same `benchmark` registry, so `--env.type=libero --env.task=<suite>` should run them; not checked yet.

## Checkpoint

Training on `vishc-server-2`, GPU 4, from 2026-11-18 00:39 (server time), tmux session `dem-libero-261118`; W&B run [`q4w4b0iy`](https://wandb.ai/thanhkt27507-vsu/lerobot-nexarm/runs/q4w4b0iy). Checkpoints every 20k steps; evaluate `pretrained_model_ema`. Not on the Hub, and all checkpoints were deleted on 2026-11-19 to free disk space: a new evaluation needs a retrain. The eval outputs (`outputs/eval/libero`) and `outputs/train.log` are kept.

- Code: worktree `~/code/lerobot-nexarm-dem-libero` at `origin/main` `6414af321`, with the uncommitted DEM plugin (action history and view masking) copied in, synced with `--extra dem --extra training`.
- Outputs: `~/dem-libero-outputs` on the home disk (`/mnt/users` is 99% full), linked as this folder's `outputs/`; the log is `outputs/train.log`.

## Results

| Benchmark   | Dimension or suite | Episodes | Success rate | Notes                                                                                                            |
| ----------- | ------------------ | -------- | ------------ | ---------------------------------------------------------------------------------------------------------------- |
| LIBERO      | 4 suites           | 2000     | 67.4%        | 100k EMA checkpoint, 50 episodes per task, seed 1000, `run_libero_eval.sh` (one `lerobot-eval` per task, 5 envs) |
| LIBERO      | `libero_spatial`   | 500      | 62.0%        | per task 50, 74, 84, 80, 50, 18, 82, 82, 56, 44                                                                  |
| LIBERO      | `libero_object`    | 500      | 91.0%        | per task 90, 88, 90, 80, 96, 94, 90, 94, 98, 90                                                                  |
| LIBERO      | `libero_goal`      | 500      | 78.0%        | per task 80, 92, 80, 56, 92, 80, 60, 98, 88, 54                                                                  |
| LIBERO      | `libero_10`        | 500      | 38.4%        | per task 36, 62, 62, 52, 10, 68, 22, 24, 20, 28                                                                  |
| LIBERO-Plus | total              | 10,030   |              |                                                                                                                  |
| LIBERO-Pro  | 4 suites, P1, P2   |          |              |                                                                                                                  |

## Notes

- `libero_goal` and LIBERO-Pro's task perturbation need the instruction: the same scene holds several tasks. DEM's head ignored the instruction in the six-order stack-bowls run ([plugin README](../../policies/lerobot_policy_dem/README.md)); check the chunk changes with the instruction on a checkpoint before the full evaluation.
- LIBERO eval runs in a separate worktree synced with `--extra dem --extra libero` and `LIBERO_CONFIG_PATH=~/.libero-hf`. A whole suite per `lerobot-eval` call with 10 envs starts 100 env processes and stalled at the server's 60 GB per-user memory limit, so `run_libero_eval.sh` runs one task per call. Outputs: `outputs/eval/libero/<suite>/task_<n>/eval_info.json`.
- Evaluate with the synchronous engine (`lerobot-eval`), which fills the action history; the RTC engine does not.
