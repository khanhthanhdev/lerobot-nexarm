# 261229-v2-diagnostics-sweep80

Zero-retrain scientific diagnostics on existing **Clock-DEM v2** (`v2_unclamped_mse_200000`) and **DEM baseline** (`e0_261202_200k`) checkpoints to isolate the single real source of v2's `+8.8 pp` gain and test v2 cleanly under `--accel` with `--live-belt-speed`.

## Experiments (0 Training, Existing Checkpoints Only)

### 1. Offline Real-Data Probe (`probe.slurm` -> `outputs/real_data_probe.json`)
- Real SWEEP-80 `r(α, v)`, Spearman `ρ(α, v)`, and `KL(clock || uniform)` across 512 real chunks.
- Counterfactual speed-token sweep (`v ∈ {0.10, 0.20, 0.30, 0.40}` on identical observations): separates path change (`ctrl` / uniform-clock `x`) from clock/horizon change (`α`, `clock`).
- Stochasticity / noise-sensitivity comparison (`K = 16` draws vs `z = 0`) on **both `v2` and `e0`** to separate dataset unimodality (`R`) from `action_mse` mode collapse.

### 2. Live SWEEP-Bench Simulator Arms (`eval_arm.slurm`, `subset=20`, 20 eps/cell)
Each arm uses `1 GPU / 4 CPU / 24 GB RAM` (2 workers) so **2 arms run concurrently** within the `2 GPU / 8 CPU / 48 GB` account limit.

| Arm                     | Checkpoint | Mode      | Key Override               | Purpose                                                                       |
| ----------------------- | ---------- | --------- | -------------------------- | ----------------------------------------------------------------------------- |
| `v2_accel_live_n8`      | `v2`       | `--accel` | `--live-belt-speed`, `N=8` | Tests whether v2's old `27.75%` accel drop was caused by stale speed token    |
| `v2_accel_live_n2`      | `v2`       | `--accel` | `--live-belt-speed`, `N=2` | Tests zero-architecture-change 10 Hz replanning ceiling on `--accel`          |
| `v2_speeds_base`        | `v2`       | `speeds`  | default (`N=8`, `random`)  | Exact `sub20` reference under identical harness                               |
| `v2_speeds_clk_uniform` | `v2`       | `speeds`  | `CLOCK_OVERRIDE=uniform`   | Kills clock & `α` at inference (tests hypothesis **F**)                       |
| `v2_speeds_noise_zero`  | `v2`       | `speeds`  | `INFERENCE_NOISE=zero`     | Tests generative stochasticity vs deterministic regression (hypothesis **R**) |
| `e0_speeds_noise_zero`  | `e0`       | `speeds`  | `INFERENCE_NOISE=zero`     | Control for `action_mse` mode collapse vs unimodal dataset                    |

## Results (All 7 Jobs Completed, 100% Cells)

### Offline Real-Data Probe (`job 6942`, 512 real SWEEP-80 frames, 16 noise draws, 128 counterfactual sweeps)

| Metric                               | `v2_unclamped_mse`                 | `e0` (baseline DEM)      | Interpretation                                             |     |                                 |
| ------------------------------------ | ---------------------------------: | -----------------------: | ---------------------------------------------------------- | --- | ------------------------------- |
| `alpha` (`mean ± std`)               | `0.9183 ± 0.0058`                  | —                        | Nearly constant gauge offset                               |     |                                 |
| `r(alpha, v)` / Spearman `ρ` (real)  | `-0.027` / `-0.030`                | —                        | **Zero speed correlation**                                 |     |                                 |
| Counterfactual `α` (`0.10 → 0.40`)   | `0.9184 → 0.9181` (`Δ = -0.0003`)  | —                        | **`α` ignores speed token completely**                     |     |                                 |
| `KL(clock \                          | \                                  | uniform)`                | `0.0045` (`p95 = 0.0062`)                                  | —   | Clock is virtually flat uniform |
| Counterfactual `x_L1(0.40 vs 0.10)`  | `0.0978` (uniform clock: `0.1017`) | —                        | **100% of speed adaptation is in `ctrl`, not `clock`/`α`** |     |                                 |
| Open-loop MSE (`z=0` / `random`)     | `0.00049` / `0.00048`              | `0.00205` / `0.00247`    | **`v2` is 5× lower MSE than `e0`**                         |     |                                 |
| Across-noise std (arm rad / maxdiff) | `0.00142 rad` / `0.0298`           | `0.01521 rad` / `0.2667` | **`v2` is 10.7× more deterministic than `e0`**             |     |                                 |

### Simulator Diagnostic Arms (`subset=20`, 80 cells/arm, 20 eps/cell)

| Job    | Arm                     | Mode      | Override                   | Success Rate | Breakdown                                                        |
| ------ | ----------------------- | --------- | -------------------------- | -----------: | ---------------------------------------------------------------- |
| `6947` | `v2_speeds_base`        | `speeds`  | default (`N=8, random`)    | **`66.06%`** | `0.10: 63.2%  0.20: 70.0%  0.30: 68.5%  0.40: 62.5%`             |
| `6946` | `v2_speeds_noise_zero`  | `speeds`  | `INFERENCE_NOISE=zero`     | **`66.00%`** | `0.10: 61.8%  0.20: 72.8%  0.30: 66.5%  0.40: 63.0%`             |
| `6945` | `v2_speeds_clk_uniform` | `speeds`  | `CLOCK_OVERRIDE=uniform`   | **`51.50%`** | `0.10: 59.2%  0.20: 66.0%  0.30: 43.0%  0.40: 37.8%`             |
| `6948` | `e0_speeds_noise_zero`  | `speeds`  | `INFERENCE_NOISE=zero`     | **`61.31%`** | `0.10: 59.5%  0.20: 65.0%  0.30: 61.2%  0.40: 59.5%`             |
| `6943` | `v2_accel_live_n8`      | `--accel` | `--live-belt-speed`, `N=8` | **`60.25%`** | `0.25+0.04: 63.5%  -0.04: 65.5%  0.30+0.07: 53.0%  -0.07: 59.0%` |
| `6944` | `v2_accel_live_n2`      | `--accel` | `--live-belt-speed`, `N=2` | **`59.00%`** | `0.25+0.04: 59.5%  -0.04: 66.0%  0.30+0.07: 53.0%  -0.07: 57.5%` |

## Commands

```bash
# Summarize all probe + simulator results:
.venv/bin/python experiments/261229-v2-diagnostics-sweep80/summarize.py
```
