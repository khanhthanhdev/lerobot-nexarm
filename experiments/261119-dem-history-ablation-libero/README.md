# 261119-dem-history-ablation-libero

## Hypothesis

[261118](../261118-dem-history-libero-plus-pro/README.md) reached 67.4% on LIBERO with 10 s of action history, but `libero_10` (the long tasks) only 38.4%, and there is no run without history to compare with. Removing the history (A) tells whether the 10 s history helps at all; a history that spans a whole `libero_10` episode (B) tells whether a longer memory helps the long tasks.

## Data

`lerobot/libero` at `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`, as 261118: 1693 episodes, 273,465 frames, all four suites, nothing held out.

The history has no rate mismatch between training and evaluation: the dataset stores one frame per LIBERO env step (the longest `libero_10` demo has 505 frames, against the env's 520-step limit), and `select_action` records one action per env step, so a bucket of N frames covers N env steps in both.

## Command

Each run trains, then evaluates its 100k EMA checkpoint on the four suites, 50 episodes per task, one `lerobot-eval` per task with 5 envs (see 261118's notes on the per-user memory limit):

```bash
uv sync --locked --extra dem --extra training --extra libero
X=experiments/261119-dem-history-ablation-libero
tmux new-session -d -s dem-nohist "$X/run.sh nohist 5"
tmux new-session -d -s dem-longhist "$X/run.sh longhist 6"
```

| Run           | Config                | History                                         |
| ------------- | --------------------- | ----------------------------------------------- |
| A: `nohist`   | `train_nohist.yaml`   | none (`history_buckets: 0`)                     |
| B: `longhist` | `train_longhist.yaml` | 26 buckets of 20 steps (520 steps), dropout 0.2 |

Everything else is 261118's recipe: view masking (agentview hidden in 30% of samples), image augmentation, batch 32, 100k steps, EMA 0.999, seed 1000. W&B is off; checkpoints every 50k steps. `run.sh` resumes training from `checkpoints/last` and skips evaluated tasks when restarted.

30-step smoke runs: both 18.0 GB at batch 32, 0.42 s per step.

## Checkpoint

Trained on `vishc-server-2`, GPUs 5 and 6, 2026-11-20 00:05 to 12:43 (server time); evaluated 15:02 to 21:05, tmux sessions `dem-nohist` and `dem-longhist`, worktree `~/code/lerobot-nexarm-dem-hist`. Logs `outputs/train_<run>.log`, progress `outputs/<run>.status`, eval results `outputs/eval_<run>/<suite>/task_<n>/eval_info.json`. Not on the Hub.

## Results

| Run                      | Spatial | Object | Goal | Long (`libero_10`) | Average |
| ------------------------ | ------- | ------ | ---- | ------------------ | ------- |
| 261118: 100-step history | 62.0    | 91.0   | 78.0 | 38.4               | 67.4    |
| A: no history            | 81.2    | 95.8   | 86.6 | 77.4               | 85.3    |
| B: 520-step history      | 74.2    | 94.8   | 79.0 | 70.2               | 79.6    |

100k EMA checkpoints, 50 episodes per task (500 per suite, 2000 per run), seed 1000, batch 5. Per task (success %, tasks 0-9):

| Run | Spatial                                | Object                                  | Goal                                      | Long                                   |
| --- | -------------------------------------- | --------------------------------------- | ----------------------------------------- | -------------------------------------- |
| A   | 86, 88, 96, 92, 70, 34, 94, 98, 68, 86 | 98, 98, 96, 92, 96, 90, 92, 100, 98, 98 | 84, 100, 88, 70, 94, 84, 76, 100, 100, 70 | 84, 92, 78, 94, 70, 90, 80, 92, 30, 64 |
| B   | 82, 82, 96, 86, 74, 22, 84, 76, 68, 72 | 96, 94, 98, 94, 88, 88, 96, 100, 98, 96 | 76, 92, 78, 68, 94, 80, 74, 100, 92, 36   | 64, 84, 82, 78, 54, 88, 64, 84, 46, 58 |

- **History does not help here; it hurts.** A beats B in every suite, most on the suites history was meant to help: `libero_10` 77.4 against 70.2 (about 2.5 standard errors at 500 episodes each) and `libero_goal` 86.6 against 79.0. One training seed per run.
- **261118's 67.4 is low for another reason.** B also uses history and scores 12 points above it. 261118 differs in its history length (100 steps) and in crashing and resuming twice (at 20k and 80k); the resumes are a likely cause, not checked.
- `libero_spatial` task 5 is the weakest spatial task in all three runs (34, 22, 18) and `libero_10` task 8 is among the weakest long tasks (30, 46, 20), so they are hard for DEM in general, not because of history.
- The first eval of both runs failed in seconds per task: `~/.libero-hf/config.yaml` still pointed at the deleted 261118 eval worktree, and `lerobot-eval` exits 0 on that error. `run.sh` now counts a task only when it wrote `eval_info.json`.
