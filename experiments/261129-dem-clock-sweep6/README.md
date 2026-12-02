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

References: planbind on the same 5 tasks and protocol, 18.5% without and 33.0% with the belt speed (mean over the four running speeds).

## Results

Not run yet.
