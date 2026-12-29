# Experiments

One folder per experiment, so every result can be traced to its config, data and checkpoint.

## Index

Each folder's README holds the status, the commands and the results; update this table when an experiment's status changes. Open work across experiments and plans is tracked in [`plans/README.md`](../plans/README.md).

| Experiment                                                                                   | Question                                                                                             | Status                                                                                                                                                                                                                            |
| -------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [261024-bspline-vs-diffusion-stack-bowls](261024-bspline-vs-diffusion-stack-bowls/README.md) | B-spline Policy against diffusion on stack bowls, sim and real arm                                   | Pending (Linux GPU with EGL, real arm)                                                                                                                                                                                            |
| [261026-dem-stack-bowls-single-order](261026-dem-stack-bowls-single-order/README.md)         | Does DEM stack bowls when the order is fixed?                                                        | Run: 25% success (EMA, 20 episodes)                                                                                                                                                                                               |
| [261027-bspline-stack-bowls-single-order](261027-bspline-stack-bowls-single-order/README.md) | B-spline Policy as the non-language baseline for the DEM run                                         | Results table empty                                                                                                                                                                                                               |
| [261117-dem-stack-bowls-real](261117-dem-stack-bowls-real/README.md)                         | DEM on the real half of the sim + real mix, three cameras, with and without the still episode starts | Both trained (W&B `sgjcl8o8`, `quw252tv`); 40k EMA weights on marinelab in `outputs/models/stack_bowls/` (`dem_real_trimmed_261117_040000_ema`, `dem_real_history_mask_aug_261117_040000_ema`); real-arm success not yet measured |
| [261216-dem-mot-stack-bowls-real](261216-dem-mot-stack-bowls-real/README.md)                 | Does replacing DEM's cross-attention with Mixture-of-Transformers improve the 261117 trimmed run?    | Prepared and smoke-tested (400 steps); not trained                                                                                                                                                                                |
| [261228-belt-ode-sweep80](261228-belt-ode-sweep80/README.md)                                 | Can a speed-blind 2-variable (time + belt) RK2-Jacobian MSE policy replace speed-conditioned DEM?    | Complete (`200k` steps): `51.58%` on `g13` (`1,040/1,040`), `44.94%` `sub20` const, `48.88%` `--accel` (live $v_k$); speed-blind hypothesis falsified (`-19 pp` vs `v2`)                                                          |
| [261229-v2-diagnostics-sweep80](261229-v2-diagnostics-sweep80/README.md)                     | What actually drives Clock-DEM v2's `+8.8 pp` over `e0`, and how does `v2` behave on live `--accel`? | Complete (`7/7` jobs): `r(α,v)=-0.027`, `KL=0.0045` (clock/α unused for speed); `z=0` matches random (`66.00%` vs `66.06%`, 5× lower MSE than `e0`); `v2` + live speed reaches `60.25%` on `--accel` (`+32.5 pp`)                 |

## Convention

- Name each folder `YYMMDD-<slug>`, for example `261117-dem-stack-bowls-real`. Start by copying `_template/`.
- Each folder holds a `README.md` (hypothesis, data, command, checkpoint, results) and the draccus YAML configs it ran. Pass a config to the LeRobot CLIs with `--config_path`, and override single fields on the command line:

  ```bash
  uv run lerobot-train --config_path experiments/261024-my-run/train.yaml --steps=2000
  ```

- Record results with the number of episodes (at least 50 in sim and at least 10 on the real arm), the success rate, and the checkpoint's Hub id.
- Pin the dataset: write down the `repo_id` and the revision (commit hash or tag) you trained on.
- Training outputs stay out of git: set `output_dir` to `experiments/<folder>/outputs/...` or `outputs/...`, which are both ignored. Log runs to W&B with `--wandb.enable=true` and link the run in the README.
