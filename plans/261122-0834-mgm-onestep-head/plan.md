# Plan: MGM as a one-step generative action head for B-spline Policy

Status: in progress. Written 2026-11-22. Phase 1's `bspline_mode=mgm` is implemented and tested (without `mgm_init_path` and the critic learning-rate scale). Phase 0 passes after tuning ([261122-mgm-toy-bimodal](../../experiments/261122-mgm-toy-bimodal/README.md)): the joint update of decision 6 cycles between modes, while alternating updates with 5 critic steps per generator step and `mgm_noise=0.1` cover both modes from scratch and from `onestep`. Decision 6 has to switch to its alternating fallback before the Push-T pilot.

Sources: Midpoint Generative Models (MGM), arXiv 2605.29920 (NeurIPS 2026), code <https://github.com/daniil-shlenskii/mgm> (`training/midpoint_loss.py`, `training/unified_training_loop.py`).

## Outcome

A new `bspline_mode="mgm"` that samples the fine control points of the next window with **one network call** from noise, `ctrl = G(z, obs)`, trained with the MGM objective against the demonstrations. It should keep `onestep`'s inference cost (one UNet call: 18.6 ms GPU and 213 ms CPU p50 in D1b) and stop averaging between demonstration modes the way `onestep` does.

The plan succeeds if, on Push-T (human and multimodal data), `mgm` beats `onestep` beyond noise on both training seeds and closes most of the gap to `diffusion`. It fails if `mgm` is no better than `onestep` after the tuning budget in phase 3.

## Why this, and why now

Two results recorded in this repository motivate it. Both come from the Plan-Bind experiments, which are now in the separate `plan-bind` repository; the numbers here are copied from their READMEs at `87961faa8^`.

- **D3, Push-T (206 human demos, 2 seeds, 200 episodes):** `diffusion` 83.5, `onestep` 72.6, `bsp10` 66.4, `planbind` 53.2. The D3 README already concluded that the regression modes may average the demonstration modes and that they "need a generative head".
- **D1b, stack bowls (scripted, one order, 3 seeds):** `bsp10` reached 100 % with its own queue but takes 80.6 ms per call on GPU and 1305 ms on CPU (10 DDIM steps). `onestep` takes 18.6 ms and 213 ms but scores only 71 %, with a spread of 59 to 84 between seeds.

MGM fits this gap because:

- It trains a one-step generator **without a teacher in the loss**. A pretrained model is used only to initialise the weights, which matches the repo's existing pipeline: an `onestep` checkpoint can serve as the initialisation.
- Its critic update is plain Flow Matching regression of `x1 - x0` on a flipped interpolant. That is the most stable kind of loss this codebase already trains.
- The whole objective is about 70 lines (`MidpointStochasticLoss`) and needs no new dependency.

What the paper does **not** show: no results on actions, policies or conditional generation from observations other than ImageNet class labels. It also needs a good initialisation: CIFAR-10 FID is 34.0 without a denoising warmup and 2.34 with one. Training is minimax, so it can be unstable. Treat all of this as unproven for robot policies.

## Design decisions

1. **Representation: fine control points on the fixed uniform grid, the same as `onestep`.** `x1 = fine_fit @ actions` (the existing least-squares fit, `(B, n_fine, D)`), and `x0 = G(z, obs)` lives in the same space. This avoids the adaptive knot column of `diffusion` mode, whose interpolation between a generated and a real knot vector has no clear meaning. The decoded trajectory is `fine_basis @ ctrl`, the same as `onestep`, so `SplineRuntime` (latency, commit, projection) is reused unchanged through its `chunk_fn` hook. Padded window frames are edge copies, so the fit stays defined. Alternative kept for phase 3: interpolate in trajectory space (`fine_basis @ ctrl` against the raw window) if the fit error turns out to matter (D3: knots every 2 frames miss Push-T actions by a median of 3 px).
2. **Generator `G` is `PlanBindModel.onestep` with a noise input.** The UNet input changes from zeros (or the learned ramp) to `z ~ N(0, I)` of shape `(n_fine, D)`. The timestep/role embedding stays 0. Inference is one call, with `z` sampled per call.
3. **Critic `f_ψ(x̃, t, obs)` is a second `ConditionalUnet1D` with the same architecture.** It takes the flipped interpolant, the time `t` through the UNet's sinusoidal timestep embedding (scaled to `t * num_train_timesteps`, because the embedding handles float inputs), and the same global condition. As the MGM repository does, the critic starts as a copy of `G`'s weights. The critic is used only during training and is not run at inference. It is saved in the checkpoint so training can resume.
4. **Observation encoder: shared, trained only by the critic loss.** `G` receives `global_cond.detach()`. Two ResNet-18 stacks for three cameras would double memory, and D1b already ran at batch 32 on A5000s. Ablation in phase 3: separate encoders, or an encoder trained by `G` too.
5. **Objective: the MGM repository's defaults that won its CIFAR-10 ablation.**
   - Linear interpolant, `t ~ U[0, 1/2]`, a hidden flip `b ~ Bernoulli(1/2)`.
   - Noise `σ_t = sqrt(σ t (1 − t))` with `σ = 0.01`, applied to the critic loss only (`noise_on_generator=False`, their best FID of 2.27).
   - Critic loss `‖f − (x1 − x0.detach())‖²`. Generator loss `2⟨f, x1 − x0⟩ − ‖f‖²` with the critic's weights frozen and gradients flowing into `x0` through both the interpolant and the target.
   - Actions are min-max normalised to `[-1, 1]`, which is the same range as images in the paper, so `σ` carries over in scale. It is swept in phase 3.
6. **Training integration: one `forward`, one optimizer, inside `lerobot-train`.** `forward` returns `critic_loss + gen_loss`, where `gen_loss` evaluates the critic through `torch.func.functional_call` with detached parameters, so one backward sends each loss only to its own network. This is simultaneous gradient descent–ascent on one batch with a 1:1 update ratio. The paper alternates steps on separate batches (`critic_steps_per_G = 1`).
   - Keeps the "LeRobot unmodified, behaviour in plugins" rule, and lets EMA (`--ema.enable`, decay 0.999 as in MGM), checkpoints and multi-GPU work as they do for every other policy.
   - `get_optim_params` returns two parameter groups so the two learning rates can differ.
   - Fallback if phase 2 shows the simultaneous update is unstable: alternate inside `forward`, critic-only on odd steps and generator-only on even steps, using a step counter that `update()` advances. A custom training script is the last resort.
   - Risk: `grad_clip_norm` clips the joint gradient norm of both networks. Log both norms separately.
7. **Initialisation: from a trained `onestep` checkpoint.** `onestep` is MSE regression from a zero input, which is the posterior mean, the denoiser at infinite noise. That is the closest analogue to the paper's denoising warmup. Load it into `G`, copy it into the critic, and widen nothing: the noise input enters through the same first convolution that saw zeros before. Fallback if the noise is ignored (collapse to the `onestep` mean): a short denoising warmup of the same UNet on the control points, which needs a temporary DDPM mode in this plugin.
8. **Temporal consistency at run time.** Independent samples per call can switch modes between calls and make the arm jitter. Two cells check it in phase 4: the latency-aware commit (`planbind_commit=latency`, which already keeps the running chunk up to the swap), and one `z` held fixed per episode.

## Phases

### Phase 0: the toy check (CPU, about one day)

Synthetic, observation-independent bimodal action windows: half of the windows ramp to +1, half to −1, plus small noise. Train `onestep` and `mgm` with a tiny UNet.

- Pass: `mgm` samples cover both modes (each mode gets 50 ± 10 % of the samples, and fewer than 5 % of samples lie near 0), while `onestep` predicts about 0.
- Also check that the critic loss does not diverge and that `gen_loss` stays bounded.
- **Kill:** if `mgm` collapses to one mode or to the mean after tuning `σ` and the learning rates, stop here.

### Phase 1: implementation in `policies/lerobot_policy_bspline/`

- `configuration_bspline.py`: `bspline_mode` accepts `mgm`. New options `mgm_noise` (σ, 0.01), `mgm_noise_on_generator` (false), `mgm_t_max` (0.5), `mgm_critic_lr_scale` (1.0), `mgm_init_path` (the `onestep` checkpoint, or none). The planbind validation applies, with cubic splines.
- `planbind.py` or a new `mgm.py`: an `MgmModel` built on `PlanBindModel`, with the critic UNet, `sample(global_cond, z=None)` and `compute_loss` (decisions 1 to 6).
- `modeling_bspline.py`: dispatch `mgm` in `__init__`, `forward`, `predict_action_chunk` and `select_action` (`SplineRuntime` with `chunk_fn` returning `G`'s control points), and `get_optim_params` with two groups.
- Tests, extending `tests/test_planbind.py`:
  - the mode trains a few steps on CPU;
  - one call gives `(B, n_fine, D)`;
  - two `z` give different samples;
  - the critic gets no gradient from `gen_loss` and `G` gets none from `critic_loss`;
  - save/load round trip;
  - the default mode is unchanged.
- Docs: a row in the B-spline README's mode table.
- Pre-commit and `uv run pytest policies/lerobot_policy_bspline -svv` pass.

### Phase 2: Push-T pilot (one GPU)

D3's recipe: one 96×96 camera with an 84×84 crop, two observation frames, a 32-frame window, fine knots every 2 frames, batch 64. Initialise from D3's `onestep` checkpoint (Hub `thanhkt/plan-bind-d3`).

- Run 20k MGM steps with one seed and evaluate 100 episodes every 5k steps.
- Log the critic loss, `gen_loss`, both gradient norms and sample diversity (below).
- Stop rule: if the score stays below D3's `onestep` (72.6) at every checkpoint, or diversity stays at 0, go to the decision 7 fallback before phase 3.
- Cost: about 2.5 to 3 times the step cost of `onestep` (one `G` forward, two critic forwards, one backward). Measure `step_s` in a 200-step smoke run first.

### Phase 3: tuning (small budget, fixed before the run)

One seed, 100 episodes per cell, at most 8 cells:

- `σ` ∈ {0.01, 0.05};
- noise on generator off or on;
- critic learning rate scale ∈ {1, 2};
- shared or separate encoder;
- control-point or trajectory-space interpolation, only if the phase 2 log shows a fit-error floor.

Choose the best cell by score, and break ties by diversity.

### Phase 4: Push-T main comparison

D3's protocol: 2 training seeds (1000, 1001), 200 episodes per cell, eval seed 1000, the same episodes in every cell, last checkpoint. Compare with D3's `diffusion`, `onestep` and `bsp10` cells. Rerun them only if the eval code changed since D3; `bsp10` through the runtime must be rerun because of the 2026-11-11 runtime fix.

| Cell                          | What it answers                                                                           |
| ----------------------------- | ----------------------------------------------------------------------------------------- |
| `mgm`, latency 0              | headline vs `onestep` 72.6 and `diffusion` 83.5                                           |
| `mgm`, fixed `z` per episode  | is per-call resampling costing anything                                                   |
| `mgm`, commit `none`          | how much the commit rule matters for a sampler                                            |
| `mgm`, latency 100 / 200 ms   | latency robustness (D3: flat for all policies)                                            |
| Inference timing, GPU and CPU | must match `onestep` within 10 % (D2's `bench_inference.py`, now in the `plan-bind` repo) |

Diversity metric (all cells): on 500 held-out dataset frames, draw 16 samples per frame and report the mean pairwise L2 distance of the decoded windows and the minimum distance to the demonstrated window. `diffusion` sets the reference, and `onestep` is 0 by construction.

**Success:** `mgm` ahead of `onestep` on both seeds, with a paired McNemar test on the "reward ≥ 0.9" episodes at p < 0.05 for at least one seed, and within 5 points of `diffusion`'s score.

### Phase 5: NexArm (only if phase 4 succeeds)

- Stack bowls in **today's** sim. The D1b checkpoints predate the HX servo model (see `experiments/261115-planbind-latency-bowl-shift`), so retrain `onestep` and `bsp10` alongside `mgm` on the current single-order dataset, 3 seeds × 100 episodes. The question here is regression safety on unimodal scripted data: `mgm` should be no worse than `onestep`.
- The six-order dataset with `task_condition=hash` is the multimodal NexArm case, where the stacking order is ambiguous before the instruction is read.
- Real arm: 10 `lerobot-rollout` episodes against `onestep`, with CPU inference timing (the case where the 10-step diffusion cost hurts: 1.3 s per call on CPU).

## Acceptance criteria

- [ ] Phase 0 toy passes (or the plan stops with the toy result recorded).
- [ ] `mgm` mode merged with the tests listed in phase 1; the other modes give the same outputs as before.
- [ ] `experiments/<date>-mgm-pusht/README.md` records hypothesis, data revision, commands, the phase 3 cells and the phase 4 table with Wilson intervals and paired tests.
- [ ] Measured one-call inference time on GPU and CPU next to `onestep` and `bsp10`.
- [ ] A clear go or no-go for phase 5.

## Open questions

- Is the simultaneous single-batch update close enough to the paper's alternating update? Phase 2 measures it; decision 6 has the fallback.
- Does a generator conditioned on observations (instead of a class label) need classifier-free guidance? The paper leaves guidance open. Push-T has no text condition, so this matters only for the six-order NexArm task.
- License: the MGM objective is reimplemented from the paper (Apache 2.0 code). No EDM/EDM2 file (CC BY-NC-SA) is copied.
