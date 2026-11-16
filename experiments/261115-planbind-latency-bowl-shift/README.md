# 261115-planbind-latency-bowl-shift

**Status: run (marinelab, one RTX 5050, 2026-11-15). Kill criterion met: latency is not the bottleneck.** Phase 0 of the [latency-compensation plan](https://ampcode.com/artifacts/experiment-plan-servo-aware-latency-compensation-on-nexarm-6093f46e-2639-4c08-a4b6-c774035440b8) (section 5): is inference latency a bottleneck for a NexArm policy when the scene changes mid-task?

## Hypothesis

If latency matters on NexArm, a stale plan should hurt most when the scene changes after the plan was made. The bottom bowl is slid once, when the middle bowl is first lifted, so the policy has to re-aim the middle bowl. Expected: success falls with latency L, more steeply with a larger shift, and more steeply under the naive commit rule (`none`) than under Plan-Bind's latency-aware commit (`latency`).

**Kill criterion (from the plan):** if success at L=6 (200 ms at 30 fps) is within about 10 points of L=0, with overlapping 95% Wilson intervals, latency is not the bottleneck and the larger study stops.

## Data and checkpoint

No training. The checkpoint is the `planbind` preset of `examples/nexarm/infer_hub_policy.py`: Hub `thanhkt/plan-bind-d1`, `train_planbind/checkpoints/060000/pretrained_model` (Plan-Bind D1, trained on `thanhkt/nexarm-stack-bowls-sim-red-blue-black-500`, single order red,blue,black, 30 fps, three cameras; see [D1](../261027-plan-bind-two-step/README.md)).

| Field             | Value                                                                    |
| ----------------- | ------------------------------------------------------------------------ |
| Dataset `repo_id` | `thanhkt/nexarm-stack-bowls-sim-red-blue-black-500` (training data only) |
| Revision          | `c00251086c5a7483a1455fa9055f7db3dc1910fb`                               |
| Episodes used     | 50 eval episodes per cell, seeds 1000000 to 1000049, same in every cell  |

## The checkpoint does not run in today's sim

At `main` (96d91a4a) the checkpoint fails: 0/3 at L=6, S=6 cm with the default (standard) joint mapping, and 0/5 + 0/5 at L=0, S=0 with `--env.joint_mapping_path=null` (seed bases 1000 and 1000000; `outputs/diag/cur_id_*`). The docs already say the presets "predate the current sim data" (`docs/guides/rollout.md`). Since D2 (run at e8a9b951), the sim has changed in ways the identity mapping does not undo: the HX servo model with setpoint speed and acceleration caps (5a2d898a, 2b1210c9), 60 g bowls, and the top camera's field of view.

The grid therefore runs in a worktree at **e8a9b951** (the commit that recorded D2's results), with that commit's env and policy code and its own `uv sync`. There the checkpoint gets 4/5 at L=0, S=0 on both seed bases (`outputs/diag/d2sim_*`), in line with D2's 92%. The consequence for the plan: the sim here has D2's servo dynamics, not the calibrated HX servo model, so "NexArm's realistic speeds" are the older sim's.

## Grid

L ∈ {0, 3, 6, 9} frames × shift S ∈ {0, 0.03, 0.06} m with `--policy.planbind_commit=latency`, plus L ∈ {3, 6, 9} × S with `none` (L=0 is the same for both rules): 21 cells. A cell is named `L<latency>_<commit>_S<shift>`.

`eval_cell.py` is `lerobot-nexarm-eval` with two logs added by patching at import time (no plugin change):

- each episode's `bowl_shifted` latch is written into its `stages` record, so `eval_info.json` has `pc_bowl_shifted` and the per-episode flag;
- each policy call (a `SplineRuntime.step` that encodes the observation and runs Plan/Bind) is timed with CUDA synchronized, into `inference_ms.json`.

The arguments are the ones `infer_hub_policy.py planbind` passes to `lerobot-nexarm-eval` (`--env.fps=30 --env.stack_order=red,blue,black --eval.batch_size=1`), plus `--seed=1000000` and the cell's flags.

## Command

```bash
git worktree add ../lerobot-nexarm-d2sim e8a9b951
(cd ../lerobot-nexarm-d2sim && git lfs pull && uv sync --locked --extra test --extra training --extra nexarm --extra diffusion)
uv run python examples/nexarm/infer_hub_policy.py planbind --download-only    # outputs/models/stack_bowls/planbind
# 21 cells, 4 eval processes at a time on GPU 0 (about 1.7 GB each), MUJOCO_GL=egl, 4 CPU threads each
setsid nohup experiments/261115-planbind-latency-bowl-shift/run_grid.sh grid \
  > experiments/261115-planbind-latency-bowl-shift/outputs/grid.log 2>&1 &
uv run python experiments/261115-planbind-latency-bowl-shift/summarize.py \
  experiments/261115-planbind-latency-bowl-shift/outputs/grid > experiments/261115-planbind-latency-bowl-shift/outputs/grid/results.md
```

Pilot: 6 cells × 3 episodes, 4 at a time, took 1.4 to 2.0 min per cell, about 33 s per episode per process, so the full grid was estimated at about 2.5 h. All four latencies and 50 episodes per cell were kept. Without `OMP_NUM_THREADS=4` each process took about 10 cores and ran 6× slower. (`outputs/pilot` predates the `bowl_shifted` logging fix, so its shifted column reads 0; `outputs/pilot_fix` checks the fix: 3/3 shifted at S=6 cm, 0/3 at S=0.)

## Results

Full run 2026-11-15, 09:34 to 10:59 (1 h 25 min, 4 cells at a time). 50 episodes per cell, seeds 1000000 to 1000049. All tables: `outputs/grid/results.md`; plot: `outputs/grid/success_vs_latency.html`.

**Verdict: no-go. On this checkpoint and sim, latency is not the bottleneck.** At every shift size, success at L=6 (200 ms) is within 6 points of L=0 and the 95% Wilson intervals overlap. That also holds for the naive `none` commit. The shift itself is what hurts: 92 → 76 → 42 % at L=0 for 0, 3 and 6 cm.

Success % (95% Wilson interval):

| Shift | Commit  | L=0 (0 ms) | L=3 (100 ms) | L=6 (200 ms) | L=9 (300 ms) |
| ----- | ------- | ---------- | ------------ | ------------ | ------------ |
| 0     | latency | 92 (81-97) | 90 (79-96)   | 92 (81-97)   | 96 (87-99)   |
| 0     | none    | 92 (81-97) | 88 (76-94)   | 96 (87-99)   | 98 (90-100)  |
| 3 cm  | latency | 76 (63-86) | 72 (58-83)   | 76 (63-86)   | 72 (58-83)   |
| 3 cm  | none    | 76 (63-86) | 66 (52-78)   | 80 (67-89)   | 82 (69-90)   |
| 6 cm  | latency | 42 (29-56) | 42 (29-56)   | 46 (33-60)   | 42 (29-56)   |
| 6 cm  | none    | 42 (29-56) | 40 (28-54)   | 48 (35-61)   | 46 (33-60)   |

No paired difference from L=0 is significant: the smallest McNemar p is 0.23, for `none` at L=3, S=3 cm (−10). The L=0 cells are shared by both commit rules.

- **The shift reached the env.** In all 1,050 episodes, `bowl_shifted` is true exactly when the middle bowl was lifted at S > 0, and never at S=0. The shift fired in 86 to 100 % of the episodes per shifted cell; the others never lifted the middle bowl. Restricted to shifted episodes, success is 73 to 82 % at 3 cm and 43 to 48 % at 6 cm, again flat in L.
- **Baseline as expected.** L=0, S=0 is 92 %, the same as D2's `planbind` latency-0 cell.
- **Where shifted episodes fail.** Most failures at 6 cm reach `released_top` (17 of 29 at L=0) but never hold a finished stack. In episode 0 the blue bowl ends up off-centre on the moved red bowl. The stage flags latch, so "nested" can be reached briefly and then lost. That is a re-aiming error, and it is the same at every latency.
- **Inference time per call** (encoders + Plan/Bind, four processes sharing the GPU): 28 to 41 ms mean, 23 to 38 ms p50. Wall time per cell: 11 to 21 min.
- **Commit rules.** `none` is never worse than `latency` beyond noise. At L ≥ 6 it is a few points higher, perhaps because a later swap re-aims after the shift sooner. With this policy, compensation buys nothing here.

Full per-cell table, with stage rates, shifted fraction, success restricted to shifted episodes, inference time and wall time:

| Cell             | n   | Success (95% CI) | vs L0 (paired)      | Shifted % | Success if shifted [n] | picked mid | nested mid | released mid | picked top | nested top | released top | Inference mean / p50 ms | Wall (min) |
| ---------------- | --- | ---------------- | ------------------- | --------- | ---------------------- | ---------- | ---------- | ------------ | ---------- | ---------- | ------------ | ----------------------- | ---------- |
| L0_latency_S0    | 50  | 92 (81-97)       | -                   | 0         | -                      | 96         | 94         | 94           | 94         | 92         | 92           | 36.5 / 33.6             | 14.5       |
| L3_latency_S0    | 50  | 90 (79-96)       | -2 (+3/-4, p 1.00)  | 0         | -                      | 94         | 92         | 92           | 92         | 90         | 90           | 36.5 / 33.5             | 14.5       |
| L6_latency_S0    | 50  | 92 (81-97)       | +0 (+3/-3, p 1.00)  | 0         | -                      | 96         | 94         | 94           | 94         | 92         | 92           | 40.4 / 37.1             | 13.3       |
| L9_latency_S0    | 50  | 96 (87-99)       | +4 (+3/-1, p 0.62)  | 0         | -                      | 96         | 96         | 96           | 96         | 96         | 96           | 39.3 / 36.7             | 11.3       |
| L3_none_S0       | 50  | 88 (76-94)       | -4 (+3/-5, p 0.73)  | 0         | -                      | 90         | 90         | 90           | 90         | 90         | 90           | 36.0 / 32.9             | 14.8       |
| L6_none_S0       | 50  | 96 (87-99)       | +4 (+3/-1, p 0.62)  | 0         | -                      | 100        | 98         | 98           | 98         | 98         | 98           | 36.0 / 32.3             | 11.6       |
| L9_none_S0       | 50  | 98 (90-100)      | +6 (+3/-0, p 0.25)  | 0         | -                      | 100        | 98         | 98           | 98         | 98         | 98           | 39.3 / 36.7             | 11.1       |
| L0_latency_S0.03 | 50  | 76 (63-86)       | -                   | 94        | 81 (67-90) [47]        | 94         | 94         | 94           | 94         | 94         | 92           | 33.5 / 28.0             | 15.7       |
| L3_latency_S0.03 | 50  | 72 (58-83)       | -4 (+3/-5, p 0.73)  | 94        | 77 (63-86) [47]        | 94         | 92         | 92           | 92         | 90         | 90           | 35.4 / 32.0             | 16.6       |
| L6_latency_S0.03 | 50  | 76 (63-86)       | +0 (+3/-3, p 1.00)  | 94        | 81 (67-90) [47]        | 94         | 94         | 94           | 92         | 92         | 92           | 39.2 / 35.5             | 15.1       |
| L9_latency_S0.03 | 50  | 72 (58-83)       | -4 (+3/-5, p 0.73)  | 98        | 73 (60-84) [49]        | 98         | 98         | 98           | 96         | 96         | 96           | 40.1 / 37.9             | 14.5       |
| L3_none_S0.03    | 50  | 66 (52-78)       | -10 (+3/-8, p 0.23) | 86        | 77 (62-87) [43]        | 86         | 84         | 84           | 84         | 84         | 84           | 35.0 / 31.3             | 17.5       |
| L6_none_S0.03    | 50  | 80 (67-89)       | +4 (+4/-2, p 0.69)  | 100       | 80 (67-89) [50]        | 100        | 98         | 98           | 98         | 98         | 98           | 38.0 / 34.3             | 14.0       |
| L9_none_S0.03    | 50  | 82 (69-90)       | +6 (+3/-0, p 0.25)  | 100       | 82 (69-90) [50]        | 100        | 98         | 98           | 98         | 96         | 96           | 41.0 / 38.5             | 13.2       |
| L0_latency_S0.06 | 50  | 42 (29-56)       | -                   | 90        | 47 (33-61) [45]        | 90         | 80         | 80           | 84         | 76         | 76           | 35.4 / 31.8             | 20.5       |
| L3_latency_S0.06 | 50  | 42 (29-56)       | +0 (+5/-5, p 1.00)  | 94        | 45 (31-59) [47]        | 94         | 84         | 84           | 90         | 72         | 72           | 35.0 / 31.4             | 20.8       |
| L6_latency_S0.06 | 50  | 46 (33-60)       | +4 (+7/-5, p 0.77)  | 96        | 48 (34-62) [48]        | 96         | 86         | 86           | 88         | 70         | 70           | 39.1 / 35.4             | 18.1       |
| L9_latency_S0.06 | 50  | 42 (29-56)       | +0 (+5/-5, p 1.00)  | 98        | 43 (30-57) [49]        | 98         | 86         | 86           | 80         | 76         | 74           | 36.5 / 33.7             | 15.7       |
| L3_none_S0.06    | 50  | 40 (28-54)       | -2 (+5/-6, p 1.00)  | 88        | 45 (32-60) [44]        | 88         | 74         | 74           | 76         | 68         | 64           | 34.1 / 29.6             | 20.7       |
| L6_none_S0.06    | 50  | 48 (35-61)       | +6 (+7/-4, p 0.55)  | 100       | 48 (35-61) [50]        | 100        | 82         | 82           | 84         | 76         | 74           | 34.6 / 29.7             | 16.3       |
| L9_none_S0.06    | 50  | 46 (33-60)       | +4 (+6/-4, p 0.75)  | 100       | 46 (33-60) [50]        | 100        | 90         | 90           | 94         | 76         | 74           | 28.1 / 22.9             | 11.6       |

### Limits of this reading

- **Old sim.** The grid ran the D2-era sim (e8a9b951), because the checkpoint fails in today's sim (see above). It has no calibrated HX servo model, so it says nothing about the servo lag H1 and H2 are about.
- **One-off shift, not continuous motion.** The bowl moves once, while the middle bowl is in the gripper, and the plan has at least 9 frames to catch up before the place. A target that keeps moving (Phase 2's moving cube) could still be sensitive to latency.
- **One policy, one training seed.** Plan-Bind was trained on stale plans. The `none` rule removes only its commit, not that training.

## Notes

- Inference time is measured with four eval processes sharing the GPU, so it is higher than on an idle GPU (D2 measured a 39 ms p50 for plan + bind alone). The latency the policy sees is the simulated `planbind_latency`, not the measured time.
