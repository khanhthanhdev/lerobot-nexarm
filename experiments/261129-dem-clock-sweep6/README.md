# 261129-dem-clock-sweep6

## Hypothesis

SECD (arXiv 2609.23305) reports 56 → 91% on a 16 m/min conveyor, but its fixed-clock control already reaches 79%, and at its settings that control is drifting plus action MSE. This ladder asks, on DEM (a small, fast MeanFlow policy) and SWEEP-Bench conveyor tasks, which part of SECD helps:

- **Q1:** does outputting the clean chunk (pixel MeanFlow's x-prediction), and adding action MSE, help DEM?
- **Q2:** does a learned monotone clock add anything over the same curve with a uniform clock, at the same loss?
- **Q3:** if it does, does the clock depend on the observation (replace it at inference by the mean demonstration clock, and train one global clock)?

An effect counts when the pooled difference over 3 training seeds is at least 5 points of success and has the same sign on every seed. Round A (one seed) only screens.

## Data

`~/data/sweep6` on vishc-server-2: AppleGrasp, DivertPick, FruitDrop, HexSocket, NamedPick, PickPlace, 200 expert demos each (`Damin3927/SWEEP-Bench`), 1200 episodes, 103,005 frames at 20 fps, belt speeds 0.10–0.40 m/s in both directions. `observation.environment_state` is the belt speed encoded as `(|v| - 0.25) / 0.15`; every arm but `e0n` reads it (`env_state_as_proprio`).

CPU checks on the actions (`.amp/in/clockdem/` in the thread that set this up, not kept):

- A cubic curve needs 12 control points to reconstruct the 16-step Franka chunks within a p99 maximum error of 0.1 standard deviations under the demonstration clock (8 suffice on NexArm), so `curve_ctrl_points` stays at its default of 12.
- Belt speed lives in the timing, but not in the shape of the clock inside a chunk: per task family, episode duration falls with speed (r = −0.71 to −0.94), episode arc length barely changes (|r| ≤ 0.3 except FruitDrop, +0.67), arc length per chunk grows (r ≈ +0.5), and the demonstration clock's KL to uniform and its progress at the replanning point barely correlate with speed (r ≤ 0.17, except HexSocket 0.39 and 0.46). What changes with speed is how much of the path a chunk covers, which a clock that ends at 1 cannot express.

## Command

```bash
uv sync --locked --extra dem --extra training
X=experiments/261129-dem-clock-sweep6
tmux new-session -d -s clk-e0 "$X/run.sh e0 3 0-3"
tmux new-session -d -s clk-e3 "$X/run.sh e3 5 4-7"
```

At most 2 GPUs, 8 CPUs and 48 GB of RAM: two runs at a time, each pinned to 4 CPUs with 3 data workers. `run.sh ARM GPU CPUS` trains 60k steps, keeps only the final checkpoint, serves its EMA weights with `serve_policy.py` and evaluates with SWEEP-Bench's `scripts/eval.py --policy openpi`: 5 tasks (PickPlace is left out, as in the planbind runs) × 0.10 / 0.20 / 0.30 / 0.40 m/s and static × 20 episodes, seed 1000.

| Arm   | Policy flags on top of `base.yaml` (DEM, `small` head, 224 px, front + wrist, speed input) |
| ----- | ------------------------------------------------------------------------------------------ |
| `e0n` | no speed input                                                                             |
| `e0`  | none (the paper's velocity output)                                                         |
| `e1`  | `action_param=action`                                                                      |
| `e2`  | `e1` + `action_mse_weight=1`                                                               |
| `e3`  | `action_param=curve` (12 control points, uniform clock) + `action_mse_weight=1`            |
| `e4a` | `e3` + `clock=conditioned` (5 knots)                                                       |
| `e4b` | `e4a` + `clock_align_weight=1 curve_align_weight=1`                                        |
| `e4g` | `e4b` with `clock=global` (round B, only if `e4` beats `e3`)                               |
| `v2_u` | Clock-DEM v2: `action_param=curve_vel`, `clock=uniform`, `curve_exclude_dims=[7]`          |
| `v2_obs` | Clock-DEM v2: `v2_u` + `clock=obs` (observation-only cross-attn clock)                     |
| `v2_obs_mse` | `v2_obs` + `action_mse_weight=1`                                                           |
| `v2_unclamped` | `v2_obs` + `clock_horizon_min=0.25` (unclamped endpoint progress $\alpha \in (0.25, 1)$)   |
| `v2_unclamped_mse` | `v2_unclamped` + `action_mse_weight=1`                                                     |
| `v2_global` | `v2_unclamped` with `clock=global` (Q3 control)                                            |

References: planbind on the same 5 tasks and protocol, 18.5% without and 33.0% with the belt speed (mean over the four running speeds).

## Results

### Round A (seed 1000, 25/25 cells, 20 episodes/cell)

| Arm   | Moving (/400) | Moving no-FruitDrop (/320) | 0.10 | 0.20 | 0.30 | 0.40 | Static (/100) | AG (/80) | DP (/80) | FD (/80) | HS (/80) | NP (/80) |
| ----- | :-----------: | :------------------------: | :--: | :--: | :--: | :--: | :-----------: | :------: | :------: | :------: | :------: | :------: |
| `e0`  | **63.0%** (252) | **54.1%** (173)          | 63%  | 64%  | 64%  | 61%  | 0%            | **39**   | 70       | 79       | **22**   | **42**   |
| `e4a` | 60.8% (243)   | 50.9% (163)                | 60%  | 62%  | 60%  | 61%  | 4%            | 38       | 76       | **80**   | 8        | 41       |
| `e2`  | 59.2% (237)   | 49.1% (157)                | 62%  | 60%  | 62%  | 53%  | 1%            | 37       | 73       | **80**   | 10       | 37       |
| `e1`  | 55.8% (223)   | 45.0% (144)                | 61%  | 56%  | 53%  | 53%  | 0%            | 28       | **77**   | 79       | 8        | 31       |
| `e3`  | 54.0% (216)   | 42.8% (137)                | 61%  | 51%  | 52%  | 52%  | 1%            | 27       | 69       | 79       | 7        | 34       |
| `e4b` | 53.0% (212)   | 41.2% (132)                | 63%  | 57%  | 49%  | 43%  | 1%            | 31       | 53       | **80**   | 16       | 32       |
| `e4g` | 47.0% (188)   | 33.8% (108)                | 56%  | 52%  | 36%  | 44%  | 0%            | 34       | 35       | **80**   | 5        | 34       |
| `e0n` | 24.2% (97)    | 14.1% (45)                 | 13%  | 37%  | 30%  | 17%  | 4%            | 6        | 21       | 52       | 0        | 18       |

Summary of Round A findings (full analysis, formal proofs, and diagnostic benchmark in [`plans/reports/clock-dem-v2-analysis-and-proof.md`](../../plans/reports/clock-dem-v2-analysis-and-proof.md)):

- **Q1:** x-prediction (`e1`, 55.8%) loses 7.2 pts vs velocity DEM (`e0`, 63.0%) due to the `1 / t` and `1 / t²` JVP singularity at small `t`; `action_mse=1` (`e2`, 59.2%) recovers +3.4 pts but remains 3.8 pts below `e0`.
- **Q2:** Uniform-clock splining (`e3`, 54.0%) drops another 5.2 pts (including spline ringing on the binary gripper and `HexSocket`). Adding a learned clock (`e4a`, 60.8%) recovers +6.8 pts over `e3`, still 2.2 pts below `e0`. Adding SECD's unweighted alignment losses (`e4b`, 53.0%) loses 7.8 pts because binary gripper transitions hijack `demo_clock`.
- **Q3:** `e4g` (`clock=global` + align) drops to 47.0%. `v2_*` (Clock-DEM v2) addresses the `1 / t` singularity, noise-dependent clock, gripper hijacking, and clamped `[0, 1]` endpoint; full 60k-step SWEEP-Bench runs for `v2_*` are queued next.
