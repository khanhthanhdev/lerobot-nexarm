# 261228-belt-ode-sweep80

## Hypothesis

A **speed-blind** single-frame deterministic policy (`BeltODEPolicy`, pure 1-step MSE, no MeanFlow / no JVP) predicts four phase-indexed functions on $\varphi \in [0, 1]$ from `(images, observation.state, task)` alone:

- `C_arm(φ)`: clamped cubic B-spline control points (12 ctrl pts) for the 7 Panda arm joints.
- `C_grip(φ)`: piecewise-linear knots (16 knots) for the binary gripper, phase-coupled with zero overshoot.
- `ρ_r(φ) ≥ 0`, `ρ_b(φ) ≥ 0`: time phase rate (`1/s`) and belt-displacement phase rate (`1/m`), matching the empirical SWEEP-80 law $T(v) = A + B/v = \int_0^1 \frac{d\varphi}{\rho_r(\varphi) + \rho_b(\varphi)\,v}$.
- `σ(φ) ∈ (-2.5, +2.5)`: signed scalar belt-tracking coupling multiplying the **analytical Franka Panda RK2 midpoint damped-pseudoinverse Jacobian** $J_y^{\#}(q_k)$ along the world Y belt axis.

A parameter-free 20 Hz ODE executor integrates belt speed $v_k$ at control rate without calling the network:

```text
φ_{k+1}      = φ_k + (ρ_r(φ_k) + ρ_b(φ_k) · |v_k|) · Δt
offset_{k+1} = offset_k + σ(φ_k) · J_y^#(q_mid,k) · |v_k| · Δt
a_k          = [C_arm(φ_k) + offset_k / std_arm, C_grip(φ_k)]
```

### Improvements incorporated from analysis

1. **Analytical Panda RK2 midpoint Jacobian instead of fixed joint-space `D(φ)`:** Cuts 16 cm / 32 cm off-axis TCP drift from `3.27 cm / 12.54 cm` (fixed `D`) and `0.44 cm / 0.90 cm` (Euler Jacobian) down to **`0.014 cm / 0.058 cm`** (`max_pos_err = 2.98e-7 m` vs ManiSkill SAPIEN `panda_v2.urdf`).
2. **Pure 1-step deterministic MSE (no MeanFlow / no JVP):** Clean ablation separating the two-variable physical ODE from generative MeanFlow machinery.
3. **Phase overflow guard & phase-triggered replanning:** `phi_overflow_weight=1.0` keeps training $\varphi_{H-1} \le 0.90$ so high-speed extrapolation (`0.40 m/s`) has headroom, and `BeltODERuntime` automatically replans whenever $\varphi \ge 0.85$ or `step >= n_action_steps`.
4. **Strict speed-blindness:** `observation.environment_state` is kept `IDENTITY` in preprocessing for exact physical m/s decoding inside the 20 Hz executor ONLY; the vision + language + transformer network never reads `observation.environment_state` (`0.0` bitwise difference across belt speeds).

## Data

- Dataset: `/mnt/users/u25thanhtk/data/sweep80` (`local/sweep80`, LeRobot v3.0 AV1, 16,000 episodes, 1,259,153 frames at 20 fps, 80 tasks, speeds `0.10–0.40 m/s`).
- Supports both:
  - Full 80-task SWEEP-Bench (`SPEED_BAND=all`, 16,000 episodes)
  - OOD speed-band holdout (`SPEED_BAND=ood`, `0.15–0.30 m/s` filtered via `make_ood_episodes.py`)

## Verification

```bash
PYTHONPATH=experiments/261228-belt-ode-sweep80/src .venv/bin/python experiments/261228-belt-ode-sweep80/tests/test_belt_ode.py
```

All 6 unit/kinematics/physics/gradient/plugin tests + SAPIEN URDF FK cross-check pass (`2.98e-7 m` position error, `7.45e-7` rotation error).

## Commands

```bash
# Train full SWEEP-80 (200k steps, 1x RTX 5090):
sbatch experiments/261228-belt-ode-sweep80/train.slurm

# Train OOD speed-band holdout (0.15-0.30 m/s):
sbatch --export=ALL,SPEED_BAND=ood experiments/261228-belt-ode-sweep80/train.slurm

# Evaluate subset=20 speeds / --accel / full g13:
sbatch --export=ALL,CKPT=experiments/261228-belt-ode-sweep80/outputs/train_belt_ode_all_s1000/checkpoints/last/pretrained_model_ema,MODE=speeds,SUBSET=20 experiments/261228-belt-ode-sweep80/eval.slurm
sbatch --export=ALL,CKPT=experiments/261228-belt-ode-sweep80/outputs/train_belt_ode_all_s1000/checkpoints/last/pretrained_model_ema,MODE=accel,SUBSET=20,LIVE=1 experiments/261228-belt-ode-sweep80/eval.slurm
```

## Results

| Arm                           | Eval Mode                            | Cells           | Success Rate | Notes                                                         |
| ----------------------------- | ------------------------------------ | --------------: | -----------: | ------------------------------------------------------------- |
| `e0` (DEM baseline, ref)      | `g13` (80 tasks)                     | `1,040 / 1,040` | `61.82%`     | Open-loop velocity DEM                                        |
| `v2_unclamped_mse` (ref)      | `g13` (80 tasks)                     | `1,040 / 1,040` | `70.64%`     | Clock-DEM v2 (speed-token)                                    |
| `v2_unclamped_mse` (ref)      | `--accel` (`sub20`, no live $v$)     | `80 / 80`       | `27.75%`     | Drops from `~65.9%`                                           |
| `v31_stage2 + predisp` (ref)  | `--accel` (`sub20`, live $v$, `L=4`) | `80 / 80`       | `50.81%`     | On top of frozen `v2` (`36.62%` w/o predisp)                  |
| `belt_ode_all_s1000` (`200k`) | `g13` (80 tasks, live 20 Hz ODE)     | `1,040 / 1,040` | **`51.58%`** | Peak `64.94%` @ `0.175 m/s`, `33.62%` @ `0.40 m/s` (complete) |
| `belt_ode_all_s1000` (`200k`) | `sub20` const speeds (`0.10..0.40`)  | `80 / 80`       | **`44.94%`** | `0.10: 49.0%`, `0.20: 55.5%`, `0.30: 43.3%`, `0.40: 32.0%`    |
| `belt_ode_all_s1000` (`200k`) | `sub20` `--accel` (live 20 Hz ODE)   | `80 / 80`       | **`48.88%`** | Zero acceleration drop vs const speeds (`+3.94 pp`)           |
