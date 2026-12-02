# 261122-mgm-toy-bimodal

**Status: run (2026-11-22). Pass: with alternating updates, 5 critic steps per generator step and `mgm_noise=0.1`, `mgm` covers both modes, both from the `onestep` weights and from scratch. The default settings (one joint update, `mgm_noise=0.01`) fail.** Phase 0 of [plans/261122-0834-mgm-onestep-head](../../plans/261122-0834-mgm-onestep-head/plan.md).

## Hypothesis

`bspline_mode=onestep` regresses the mean of the demonstrations, so on two equally likely action modes it predicts their average. `bspline_mode=mgm` trains the same UNet as a generator from noise with the Midpoint Generative Models objective (arXiv 2605.29920), so it should cover both modes.

**Pass (fixed in the plan before the run):** each mode gets 50 ± 10 % of the samples, and fewer than 5 % of the samples lie near 0. The grid adds a stability condition, because the first run oscillated: the rule must hold at every evaluation in the last fifth of training (4 evaluations, steps 8500 to 10000), not only at the last one. **Kill:** `mgm` still collapses to one mode or to the mean after tuning `mgm_noise` and the learning rates.

## Data

No dataset. `toy.py` makes the batches on the fly:

- Observation: constant zeros (state and env state, 2 dims each, 2 frames). The policy cannot tell the modes apart from it.
- Actions: a 32-frame window. Each window ramps linearly from 0 to +0.8 or to −0.8, with probability 1/2, plus Gaussian noise of std 0.02. Both action dims carry the same ramp.

The tensors are fed to the policy already normalized, without processors.

## Model and metric

UNet `down_dims=(32, 64)`, step embedding 16, fine knots every 4 frames, Adam at lr 3e-4, batch 128, seed 0. Metric: the value of action dim 0 at the window's last frame for 2000 samples. "Near a mode" means beyond ±0.4, and "near 0" means within ±0.2.

`toy.py --update joint` is `BsplinePolicy.forward` with one optimizer, which is what `lerobot-train` does with the current `mgm` mode (decision 6 of the plan). `--update alternate` uses `MgmModel.losses` with one optimizer per network and `--critic-steps` critic updates per generator update, each on its own batch, as in the MGM paper's loop. `--ema` evaluates an EMA of the generator.

## Command

Run 1 (CPU, the first version of `toy.py`, which trained the three models of the table below in one call; superseded by the grid):

```bash
uv run python experiments/261122-mgm-toy-bimodal/toy.py --steps 3000 --out .../s3000_noise0.01.json
```

Run 2, the grid (vishc-server-2, GPUs 4 and 5, RTX A5000; six jobs per GPU at once). The plugin was this thread's uncommitted `mgm` mode, copied to `~/mgm-toy/src` and imported through `PYTHONPATH` with the server's existing `.venv`:

```bash
PY=~/lerobot-nexarm/.venv/bin/python PYTHONPATH=~/mgm-toy/src GPUS="4 5" OUT=~/mgm-toy/grid \
  STEPS=10000 EVAL=500 bash experiments/261122-mgm-toy-bimodal/run_grid.sh
```

`run_grid.sh` trains `onestep` for 10k steps, then 6 `mgm` settings × 2 initialisations for 10k generator updates each: `onestep` (the trained `onestep` weights in the generator and the critic, decision 7) and `scratch`. Per-run JSONs, with the coverage every 500 steps: `outputs/grid/` (copied from the server; `outputs/` is not tracked).

## Results

### Run 1 (CPU, 3000 steps, joint update, `mgm_noise=0.01`)

| Model              | Near +0.8 | Near −0.8 | Near 0 | Std   |
| ------------------ | --------- | --------- | ------ | ----- |
| `onestep`          | 0 %       | 0 %       | 100 %  | 0.000 |
| `mgm` from scratch | 0 %       | 0 %       | 100 %  | 0.014 |
| `mgm` from onestep | 0 %       | 99.7 %    | 0 %    | 0.095 |

The critic loss swung by 30× between log points (0.05 to 2.0), and the generator loss changed sign.

### Run 2, the grid (10k generator updates)

Fractions at the last four evaluations (steps 8500, 9000, 9500, 10000), in percent:

| Setting                                  | Init    | Near +0.8      | Near −0.8      | Near 0         | Pass    | Wall   |
| ---------------------------------------- | ------- | -------------- | -------------- | -------------- | ------- | ------ |
| `onestep` (reference)                    | -       | 0, 0, 0, 0     | 0, 0, 0, 0     | 100 ×4         | no      | 6 min  |
| joint, `mgm_noise` 0.01 (default)        | onestep | 100, 0, 100, 0 | 0, 100, 0, 100 | 0 ×4           | no      | 14 min |
| joint                                    | scratch | 0, 0, 100, 0   | 0, 0, 0, 100   | 0, 100, 0, 0   | no      | 15 min |
| joint, critic lr ×4                      | onestep | 94, 0, 0, 33   | 0, 0, 85, 15   | 0, 69, 3, 29   | no      | 14 min |
| joint, critic lr ×4                      | scratch | 43, 49, 53, 17 | 56, 45, 43, 0  | 1, 2, 2, 57    | no      | 15 min |
| alternate, 1 critic step                 | onestep | 44, 44, 0, 0   | 53, 53, 0, 100 | 1, 1, 25, 0    | no      | 20 min |
| alternate, 1 critic step                 | scratch | 100 ×4         | 0 ×4           | 0 ×4           | no      | 19 min |
| alternate, 5 critic steps                | onestep | 48, 38, 20, 36 | 36, 42, 48, 39 | 9, 11, 18, 12  | no      | 45 min |
| alternate, 5 critic steps                | scratch | 33, 48, 38, 39 | 29, 31, 40, 38 | 20, 10, 11, 12 | no      | 45 min |
| alternate, 5, critic lr ×2, EMA 0.999    | onestep | 36, 34, 37, 36 | 34, 38, 37, 35 | 16, 15, 13, 16 | no      | 44 min |
| alternate, 5, critic lr ×2, EMA 0.999    | scratch | 36, 36, 38, 40 | 36, 39, 40, 37 | 17, 14, 11, 12 | no      | 37 min |
| **alternate, 5 critic steps, noise 0.1** | onestep | 46, 47, 52, 47 | 51, 50, 46, 48 | 1, 2, 1, 2     | **yes** | 44 min |
| **alternate, 5 critic steps, noise 0.1** | scratch | 49, 47, 49, 46 | 48, 52, 48, 51 | 1, 0, 1, 1     | **yes** | 46 min |

The passing setting passes at every evaluation from step 5500 (from onestep; one miss at 3000 to 3500 before that) and from step 2500 (from scratch). Its final sample std is 0.82 and 0.80, against about 0.80 for the data's end values (±0.8 with noise 0.02).

Reading it:

- **The joint update cannot work as it is.** With one optimizer and equal learning rates, the generator jumps the whole distribution from one mode to the other between evaluations (100 % at +0.8, then 100 % at −0.8). That is the cycling of simultaneous gradient descent–ascent: the critic cannot catch up. A 4× critic learning rate makes it less regular but does not fix it.
- **More critic steps are what spreads the samples.** 5 critic steps per generator step turns a point mass into a distribution over both modes. With `mgm_noise=0.01` about 10 to 20 % of the samples still sit between the modes.
- **More critic noise removes the bridge between the modes.** At `mgm_noise=0.1`, 0 to 2 % of the samples lie near 0. The paper's best image setting (0.01) is too small here; the noise may smooth the critic in the gap between the modes. Not tested: noise 0.1 with the joint update or with 1 critic step, so it is not known whether noise alone would suffice.
- **The generator EMA and a 2× critic learning rate do not help** on top of 5 critic steps.
- **Initialisation does not matter on this toy.** Scratch and onestep pass alike. The plan's reason for decision 7 (the paper needs a warmup) is not tested by a toy this easy.

Limits: one seed per setting, one toy with two symmetric modes and a constant observation, a tiny UNet. The pass shows the objective and the code can cover two modes; it does not show that it helps on Push-T.

## Notes and consequences for the plan

- **Decision 6 must change.** `lerobot-train` runs one `forward` and one optimizer step per batch, which is the failing joint update. The plan's fallback is to alternate inside `forward` with a step counter: critic-only on 5 of every 6 steps and generator-only on the 6th. That also gives the generator 1/6 of the training steps, so the Push-T step budget needs to be about 6× `onestep`'s for the same number of generator updates, or a custom training loop.
- **`mgm_noise`'s default (0.01) should become 0.1** for actions, and phase 3 should sweep 0.05 to 0.2 around it.
- Before Push-T: rerun the passing setting with 2 more seeds and the joint update at noise 0.1 (one missing cell of the grid), on the same server; about 45 min in parallel.
- The alternating setting costs about 3 to 4× the wall time of the joint one per generator update (6 forward-backward passes instead of 1, on a toy UNet where overheads dominate).
