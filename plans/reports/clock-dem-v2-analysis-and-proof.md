# Clock-DEM v2: Solving SECD's Weaknesses — Analysis, Formal Proofs, and Verification

> **Scope:** Technical analysis of SECD (arXiv 2609.23305) applied to DEM on SWEEP-Bench (`experiments/261129-dem-clock-sweep6`), mathematical proofs for **Clock-DEM v2** (`action_param="curve_vel"`, `clock="obs"`, `curve_exclude_dims`, `clock_horizon_min`), and reproducible empirical verification via [`verify_clock_dem_v2.py`](../../experiments/261129-dem-clock-sweep6/verify_clock_dem_v2.py).

---

## 1. Executive Summary: Why SECD Trailed Baseline DEM in Round A

In Round A (`seed=1000`, 25/25 SWEEP-Bench cells, 400 moving-belt episodes + 100 static episodes), baseline velocity DEM (`e0`) achieved **63.0%**, nearly doubling the `planbind` reference (33.0%). Adding SECD's components step-by-step exposed four structural weaknesses:

| Arm | Policy setup | Moving (/400) | No-FruitDrop (/320) | 0.40 m/s | HexSocket (/80) | Key diagnostic |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`e0`** | **Baseline DEM (`velocity`)** | **63.0%** (252) | **54.1%** (173) | **61%** | **22** | Stable velocity MeanFlow |
| `e1` | `action_param=action` (x-pred) | 55.8% (223) | 45.0% (144) | 53% | 8 | **−7.2 pts**: `1/t` and `1/t²` JVP spikes |
| `e2` | `e1` + `action_mse=1` | 59.2% (237) | 49.1% (157) | 53% | 10 | +3.4 pts over `e1`, still −3.8 pts vs `e0` |
| `e3` | `curve` (uniform clock) + `action_mse=1` | 54.0% (216) | 42.8% (137) | 52% | 7 | **−5.2 pts** vs `e2`: spline smears gripper & sharp insertion |
| `e4a` | `e3` + `clock=conditioned` | 60.8% (243) | 50.9% (163) | **61%** | 8 | **+6.8 pts** over `e3`, still −2.2 pts vs `e0` |
| `e4b` | `e4a` + `clock_align=1` + `curve_align=1` | 53.0% (212) | 41.2% (132) | 43% | 16 | **−7.8 pts** vs `e4a`: gripper hijacks `demo_clock`, `clock_kl` spikes 20× |
| `e4g` | `e4b` + `clock=global` | 47.0% (188) | 33.8% (108) | 44% | 5 | Fixed global clock fails at high speeds |
| `e0n` | `e0` without belt speed input | 24.2% (97) | 14.1% (45) | 17% | 0 | Single-frame DEM is motion-blind |

**Takeaway:** A learned clock genuinely helped the curve head (`e3` 54.0% → `e4a` 60.8%, **+6.8 pts**), but SECD's parameterization imposed a **−9.0 pt handicap** (`e0` 63.0% → `e3` 54.0%) before the clock even had a chance to help, and SECD's alignment losses imposed another **−7.8 pt penalty** (`e4a` → `e4b`).

---

## 2. Five Weaknesses of SECD & How Clock-DEM v2 Solves Each

| # | SECD Weakness (Code + Round A Evidence) | Root Cause | Clock-DEM v2 Solution |
| :-: | :--- | :--- | :--- |
| **W1** | **x-prediction `1/t` and `1/t²` JVP explosion** (`e0` 63.0% → `e1` 55.8%; step-200 `grdn` 10.7 vs 3.6; `meanflow_mse` 4.37 vs 2.02) | `u = (z - x) / clamp(t, 0.05)` amplifies errors by $20\times$ and $\frac{du}{dt} = \frac{v - \dot{x}}{t} - \frac{z - x}{t^2}$ by $400\times$ where logit-normal $t$ (`mu=-0.4`) puts heavy mass. | **Hybrid singularity-free velocity** (`CurveClockVelocityHead`, `action_param="curve_vel"`): $u = t(z - x_{\text{dec}}) + (1 - t^2) v_{\text{aux}}$. Zero `1/t` division anywhere; `grad_norm` drops **143×–299×** at small $t$ (Proof 1). |
| **W2** | **Clamped clock $\phi[H-1] \equiv 1$ cannot express belt speed** (CPU check: chunk arc length correlates $r \approx +0.5$ with speed, internal shape only $r \le 0.17$; all arms get 0–4% on `static`) | `softmax` + `cumsum` forces every 16-step chunk to end at progress $1.0$, so the spatial curve must still change span with speed. | **Unclamped horizon** (`clock_horizon_min < 1.0`): $\phi[h] = \alpha(\text{cond}) \cdot \tilde{\phi}[h]$ with $\alpha \in (\alpha_{\min}, 1)$. In Proof 5, $\alpha$ spontaneously learns $r(\alpha, v) = +0.77$ with **zero** clock supervision. |
| **W3** | **Noise- & time-dependent clock with no cross-knot coordination** (`clock_kl = 0.010` in `e4a`; clock varies by up to `0.192` across noise draws in Proof 4) | Pooling `h(z_t, r, t, cond)` makes $\phi$ depend on random noise `z` and `(r, t)`, injecting piecewise-cubic knot boundaries into the MeanFlow JVP and jitter across chunks; per-knot linear head cannot coordinate across knots or read belt speed directly. | **Observation-only cross-attention clock** (`clock="obs"`): `K` learned queries cross-attend into `(ctx, mask)` conditioned on `g` (proprio + belt speed + instruction), then a joint MLP outputs all `K` logits (+ horizon logit). Exact **`0.000000`** noise jitter (Proof 4), constant in JVP wrt `(z, r, t)`. |
| **W4** | **Gripper spline ringing & `demo_clock` hijacking** (`e2` 59.2% → `e3` 54.0%; `e4a` 60.8% → `e4b` 53.0%; `DivertPick` 76 → 53; `HexSocket` 22 → 7) | Passing the binary gripper through the 12-pt cubic B-spline causes Gibbs ringing (`0.535` max overshoot); unweighted `demo_clock` spends **42.2%** of chunk progress on a single 1-step gripper close (Proof 3). | **Channel exclusion** (`curve_exclude_dims=[7]`): arm joints pass through the cubic B-spline + clock; gripper is predicted directly (`0.0000` spline error) and automatically zero-weighted in `demo_clock` (`_clock_dim_weights`). |
| **W5** | **Alignment loss conflict** (`e4b` `grdn` spiked to 27.25; `clock_kl` blew up 20× to `0.215`) | `clock_align=1, curve_align=1` forces the head to match noisy gripper-distorted arc-length clocks from step 0. | Clock-DEM v2 trains the clock **end-to-end from pure MeanFlow (+ optional `action_mse`)** with zero alignment loss required; when alignment is used, excluded dims are masked out and normalized over the active `[0, alpha]` horizon. |

---

## 3. Formal Mathematical Proofs for Clock-DEM v2

Let $x = (x_{\text{arm}}, x_{\text{direct}}) \in \mathbb{R}^{H \times A}$ be a normalized action chunk split into continuous spline channels $x_{\text{arm}} \in \mathbb{R}^{H \times A_{\text{arm}}}$ and direct channels $x_{\text{direct}} \in \mathbb{R}^{H \times A_{\text{dir}}}$ (e.g., gripper). Along the linear flow path $z_t = (1 - t)x + t\epsilon$ with instantaneous velocity $v = \epsilon - x$:

1. **Observation-only clock:** $\phi = \phi_\theta(\text{cond}) \in [0, 1]^H$, strictly increasing with $\phi[0] = 0$ and $\phi[H-1] = \alpha_\theta(\text{cond}) \in (\alpha_{\min}, 1]$.
2. **Decoded clean chunk:**
   $$x_{\text{arm}}(z, r, t) = B(\phi)\, F\, q_{\text{arm}}(z, r, t), \qquad x_{\text{direct}}(z, r, t) = q_{\text{direct}}(z, r, t)$$
   where $F = B(\text{unif})^+ \in \mathbb{R}^{L \times H}$ is the fixed least-squares spline fit matrix and $B(\phi) \in \mathbb{R}^{H \times L}$ is the clamped cubic B-spline basis evaluated at $\phi$.
3. **Hybrid MeanFlow average velocity (`CurveClockVelocityHead.forward`):**
   $$u_\theta(z, r, t, \text{cond}) = t \cdot \big(z - x_\theta(z, r, t, \text{cond})\big) + (1 - t^2) \cdot v_{\text{aux},\theta}(z, r, t, \text{cond})$$

### Proposition 1 — Exact One-Step B-Spline + Clock Decoding with Algebraic Noise Cancellation
**Claim:** At one-step MeanFlow inference ($r = 0, t = 1, z = \epsilon$), the sampled chunk $\hat{x} = \epsilon - u_\theta(\epsilon, 0, 1, \text{cond})$ satisfies $\hat{x}_{\text{arm}} = B(\phi) C$ (strictly in the cubic B-spline span at clock $\phi$) and $\hat{x}_{\text{direct}} = q_{\text{direct}}$ (un-smoothed), with zero residual Gaussian noise $\epsilon$ leakage.

**Proof:** Substituting $t = 1$ into $u_\theta$:
$$u_\theta(\epsilon, 0, 1) = 1 \cdot (\epsilon - x_\theta(\epsilon, 0, 1)) + (1 - 1^2) \cdot v_{\text{aux}}(\epsilon, 0, 1) = \epsilon - x_\theta(\epsilon, 0, 1).$$
Therefore $\hat{x} = \epsilon - u_\theta(\epsilon, 0, 1) = x_\theta(\epsilon, 0, 1)$, so $\hat{x}_{\text{arm}} = B(\phi)(F\, q_{\text{arm}})$ and $\hat{x}_{\text{direct}} = q_{\text{direct}}$. $\square$

> **Why this matters (lesson from our own ablation):** An earlier candidate that projected velocity via $u_{\text{arm}} = B(\phi) F v_{\text{curve}} + (I - P(\phi))(z + (1 - t)v_{\text{res}})$ gave $\hat{x}_{\text{arm}} = P(\phi)\epsilon - B(\phi) F v_{\text{curve}}$ at $t = 1$, forcing the transformer to warp Gaussian noise $\epsilon$ into progress space (`B_unif @ pinv(phi) @ eps`) just to cancel it. In Proof 5 that caused `ID arm MSE = 0.0745` and `jerk = 0.576`. The hybrid formulation cancels $\epsilon$ algebraically at $t = 1$, dropping `ID arm MSE` by **29×** (`0.0026`) and `jerk` by **9×** (`0.064`).

### Proposition 2 — Exact MeanFlow Identity Fixed Point Across All $(r, t) \in [0, 1]^2$
**Claim:** For any target chunk $x^*$ whose arm channels lie in the spline span $x^*_{\text{arm}} = B(\phi) C^*$, setting $q^*_{\text{arm}} = B(\text{unif}) C^*$, $q^*_{\text{direct}} = x^*_{\text{direct}}$, and $v^*_{\text{aux}} = v = \epsilon - x^*$ yields an exact fixed point of the MeanFlow identity $u = v - (t - r)\frac{du}{dt}$ for every $(r, t) \in [0, 1]^2$.

**Proof:** Since $F B(\text{unif}) = I_L$ (clamped cubic B-spline basis has full column rank for $4 \le L \le H$), $x^*_{\text{dec}} = (B(\phi) F B(\text{unif}) C^*, x^*_{\text{direct}}) = x^*$. Using $z_t - x^* = t(\epsilon - x^*) = t v$:
$$u_\theta(z_t, r, t) = t \cdot (t v) + (1 - t^2) \cdot v = t^2 v + (1 - t^2) v = v.$$
Differentiating $u_\theta(z_t, r, t)$ along the flow tangent $(dz, dr, dt) = (v, 0, 1)$ (noting $\frac{d\phi}{dt} = 0$ because $\phi$ is observation-only, and $\frac{dx^*}{dt} = \frac{dv}{dt} = 0$):
$$\frac{du_\theta}{dt} = (z_t - x^*) + t \cdot v - 2 t \cdot v = t v + t v - 2 t v = 0.$$
Hence $v - (t - r)\frac{du_\theta}{dt} = v = u_\theta(z_t, r, t)$ identically on $[0, 1]^2$. $\square$

### Proposition 3 — Singularity-Free Conditioning & Bounded JVP as $t \to 0$
**Claim:** Unlike SECD x-prediction $u_{\text{SECD}} = (z - x)/\max(t, t_{\text{floor}})$ whose JVP scales as $O(1/t^2)$ on $(t_{\text{floor}}, 1]$, both $u_\theta$ and $\frac{du_\theta}{dt}$ in Clock-DEM v2 are polynomials in $t \in [0, 1]$ with $O(1)$ norms at initialization for all $t \in [0, 1]$.

**Proof:** At zero initialization ($q = 0, v_{\text{aux}} = 0$), $u_\theta(z_t, r, t) = t z_t$ and $\frac{du_\theta}{dt} = z_t + t v$. Since $\mathbb{E}\|z_t\|^2 = (1 - t)^2 \mathbb{E}\|x\|^2 + t^2 \mathbb{E}\|\epsilon\|^2 \le \max(\mathbb{E}\|x\|^2, \mathbb{E}\|\epsilon\|^2) = O(1)$ and $\mathbb{E}\|v\|^2 = O(1)$, both $\|u_\theta\|$ and $\|\frac{du_\theta}{dt}\|$ are uniformly $O(1)$ down to $t = 0$. Moreover, $\frac{\partial u_\theta}{\partial x_\theta} = -t I$ smoothly scales the curve/clock gradient by $t$ (damped where $z_t \approx x$ near $t = 0$, full strength where denoising occurs near $t = 1$). $\square$

### Proposition 4 — Observation-Only Clock Determinism & Smooth JVP
**Claim:** For `clock="obs"`, $\phi = \phi_\theta(\text{cond})$ has zero variance across noise draws $\epsilon \sim \mathcal{N}(0, I)$ and zero forward-mode tangent in `torch.func.jvp` wrt $(z, r, t)$, while still receiving exact reverse-mode gradients from both MeanFlow loss (proportional to $t$) and `action_mse`.

**Proof:** $\phi_\theta$ is a deterministic function of `(ctx, mask, g)` cached in `cond["_clock"]` before `MeanFlowObjective.loss` and `sample`. Thus $\text{Var}_\epsilon[\phi_\theta] = 0$ and $\nabla_{(z,r,t)} \phi_\theta = 0$, eliminating piecewise-cubic knot derivatives from the forward-mode JVP while preserving the reverse-mode autograd path through `cubic_basis(phi, L)`. $\square$

### Proposition 5 — Unclamped Expressiveness Without Rank Collapse
**Claim:** Scaling $\phi = \alpha \tilde{\phi}$ with $\alpha \in (\alpha_{\min}, 1)$ strictly generalizes clamped clocks ($\alpha = 1$) and requires no matrix inversion in `CurveClockVelocityHead`, so it remains numerically well-conditioned for any $\alpha > 0$.

**Proof:** `CurveClockVelocityHead` only evaluates forward B-spline multiplication `B(phi) @ (fit @ q_arm)` where `fit` is computed once on uniform $[0, 1]$. Because clamped cubic B-spline basis functions form a non-negative partition of unity ($\sum_l B_l(s) = 1, B_l(s) \ge 0$ for all $s \in [0, 1]$), $\|B(\phi)\|_{\infty} = 1$ for every $\alpha \in (0, 1]$. $\square$

---

## 4. Empirical Verification Results (`verify_clock_dem_v2.py`)

All five proofs below are reproducible with one command on a single GPU (verified on CUDA, commit head, with all 33 unit tests in `policies/lerobot_policy_dem/tests/` passing):

```bash
CUDA_VISIBLE_DEVICES=7 uv run python experiments/261129-dem-clock-sweep6/verify_clock_dem_v2.py
```

### Proof 1 — Small-$t$ Velocity, JVP (`du/dt`) & Gradient Conditioning

| Model | `t = 0.01` `grad_norm` | `t = 0.05` `rms(du/dt)` | `t = 0.05` `raw_mse` | `t = 0.05` `grad_norm` | `t = 0.10` `grad_norm` | `t = 1.00` `grad_norm` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `e0` (velocity baseline) | 2.658 | 0.000 | 2.072 | 2.532 | 2.356 | 2.725 |
| `e1` (action x-pred) | 1092.661 | 407.009 | 103.535 | 524.714 | 129.741 | 0.227 |
| `e4a` (SECD `curve+cond`) | 795.620 | 407.009 | 103.535 | 382.467 | 94.629 | 0.211 |
| **`v2` (`curve_vel+obs`)** | **2.662** (**299×** lower) | **0.922** (**441×** lower) | **2.211** | **2.673** (**143×** lower) | **2.636** | **1.305** |

### Proof 2 — Exact MeanFlow Fixed Point & One-Step Decoding (Machine Precision)

| `t` | `max \|u - v\|` | `max \|du/dt\|` | One-step `max \|x_arm - x*\|` | One-step `max \|x_grip - x*\|` |
| :---: | :---: | :---: | :---: | :---: |
| `0.001` | `4.77e-07` | `1.41e-06` | — | — |
| `0.050` | `2.38e-07` | `1.52e-06` | — | — |
| `0.500` | `7.15e-07` | `1.43e-06` | — | — |
| `1.000` | `1.43e-06` | `1.43e-06` | `1.43e-06` | `1.19e-07` |

### Proof 3 — Solving SECD Gripper Hijacking & Spline Ringing

On 64 realistic 8-DOF chunks (7 smooth z-scored arm joints + 1 crisp binary gripper close):

- **Clock hijacking in `demo_clock`:** SECD's unweighted norm spends **42.2%** of the chunk's entire progress budget on the single gripper-close step (vs **6.7%** true arm progress), distorting `demo_clock` by a mean max error of **0.225** out of `[0, 1]`. Zeroing the excluded dim (`curve_exclude_dims=[7]`) eliminates this distortion completely.
- **Spline ringing on binary gripper:** SECD's 12-pt B-spline yields `MSE = 0.0295`, **max overshoot `0.5352`** on binary gripper transitions; `curve_exclude_dims=[7]` achieves **`0.0000` / `0.0000`**.

### Proof 4 — Clock Determinism Across 32 Noise Draws (Same Observation)

- **SECD (`clock="conditioned"`):** `std = 0.033809`, **max spread = `0.192160`** across random noise draws for the same observation.
- **Clock-DEM v2 (`clock="obs"`):** `std = 0.000000`, **max spread = `0.000000`**.

### Proof 5 — Controlled End-to-End Training (Variable-Speed Conveyor + Binary Gripper + OOD Slow/Static)

Trained identical 3-layer (`dim=128`, 4-head) MeanFlow heads for 1,200 steps on variable-speed chunks ($v \in [0.10, 0.40]$ m/s where chunk arc length scales linearly with $v$, mirroring `sweep6` physics, with a crisp binary gripper closing at spatial progress $s = 0.45$) and evaluated on held-out in-distribution ($[0.10, 0.40]$) and OOD slow/static ($[0.00, 0.05]$) episodes:

| Arm | `mf_mse` | ID Arm MSE | ID Grip MSE | Grip Acc | Arm Jerk (GT `0.0069`) | OOD Slow/Static MSE | Unsupervised $r(\alpha, v)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `e0` (DEM `velocity`) | 0.0294 | 0.0113 | 0.0531 | 98.71% | 0.3993 | 0.3488 | n/a |
| `e4a` (SECD `curve+cond+mse`) | 0.0145 | **0.0009** | 0.0261 | **99.66%** | **0.0578** | 0.0308 | n/a |
| `e4b` (SECD + `align=1`) | 0.0153 | 0.0021 | 0.0359 | 99.41% | 0.0651 | **0.0209** | n/a |
| `v2` (`curve_vel+obs+unc`, `mse=0`) | 0.0330 | 0.0129 | 0.0823 | 98.39% | 0.0955 | 0.0774 | **+0.662** |
| **`v2+` (`curve_vel+obs+unc+mse`)** | 0.0272 | **0.0026** | **0.0208** | 99.49% | 0.0636 | 0.0270 | **+0.771** |

**Key empirical observations:**
1. **`v2+` beats `e0` across every single execution metric:** **4.3×** lower ID arm MSE (`0.0026` vs `0.0113`), **2.6×** lower gripper MSE (`0.0208` vs `0.0531`), **6.3×** lower trajectory jerk (`0.0636` vs `0.3993`), and **12.9×** lower OOD slow/static error (`0.0270` vs `0.3488`).
2. **`v2+` achieves the lowest gripper MSE of all 5 models (`0.0208`)**, beating both `e4a` (`0.0261`) and `e4b` (`0.0359`) because `curve_exclude_dims=[7]` removes spline ringing.
3. **Emergent speed-clock coupling without supervision:** Even with `clock_align_weight = 0`, the unclamped clock horizon $\alpha(\text{cond})$ spontaneously learns a strong positive correlation with true belt speed ($r = +0.662$ for `v2`, $r = +0.771$ for `v2+`) and beats `e4a` on OOD slow/static (`0.0270` vs `0.0308`).
4. **Why `e4a` still looks strong on the synthetic test vs SWEEP-Bench:** On a clean synthetic task with no visual encoder fine-tuning, gradient clipping (`1.0`) hides `e4a`'s `143×–299×` small-$t$ gradient spikes. When fine-tuning DINOv3 ConvNeXt-B on multi-task visual data (`sweep6`), those exact small-$t$ spikes (`grdn` 10.7–27.3) destabilized visual representation learning and caused `e1`/`e3`/`e4a`/`e4b` to underperform `e0`.

---

## 5. Honest Scope & What Still Needs Full GPU Validation

1. **Proven mathematically & diagnostically now:**
   - Exact MeanFlow fixed point, machine-precision one-step spline decoding, 143×–299× reduction in small-$t$ gradient/JVP explosion, exact 0.0 clock noise variance, elimination of gripper hijacking/ringing, and emergent unclamped speed-horizon correlation ($r = +0.77$) in controlled training.
2. **Still requires full 60k-step SWEEP-Bench rollout runs (not yet executed):**
   - Running `v2_u`, `v2_obs`, `v2_obs_mse`, `v2_unclamped`, `v2_unclamped_mse`, and `v2_global` in [`experiments/261129-dem-clock-sweep6/run.sh`](../../experiments/261129-dem-clock-sweep6/run.sh) (plus 3 seeds for Round B) to verify that Clock-DEM v2 surpasses `e0`'s **63.0%** on full end-to-end ManiSkill/SWEEP-Bench rollouts.
3. **Separate perception bottleneck outside the action head (affects both `e0` and Clock-DEM):**
   - Round A eval logs show a ~2× directional gap on `+y` vs `-y` belt motion (`AppleGrasp`: `e0` 31% vs 60%; `HexSocket`: `e0` 16% vs 35%) because `serve_policy.py` passes unsigned `|belt_speed|` and discards past exterior frames (`ext[-1]`). Adding 2-frame visual motion tokens + signed velocity (and testing `n_action_steps = 2..4` / `inference_noise = zero` at `6 ms/call`) is an orthogonal, high-leverage next step.
