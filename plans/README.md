# Plans

One folder per plan, named `YYMMDD-HHMM-<slug>`, with a `plan.md` (outcome, decisions, phases, acceptance criteria) and phase files when the work needs them. Reviews and research reports are in [`reports/`](reports/). Plans are dated records: they keep the paths and facts of their time. When a plan closes it is deleted, along with reports nothing links to; git history keeps them. The current user documentation is in [`docs/`](../docs/README.md).

## Open work

| Plan                                                                                     | Status      | What is left                                                                                                                                                                               | Needs         |
| ---------------------------------------------------------------------------------------- | ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------- |
| [NexArm CAD zero pose = real Home pose](261019-1440-nexarm-cad-home-pose/plan.md)        | backlog     | Measure the joint signs on the real follower (open problem 6), a follower-only recorder for sim fitting (7), regenerate sim datasets and calibrations (8), the Isaac USD and mobile assets | Robot session |
| [Clock-DEM: curve + monotone clock on DEM](261129-1138-clock-dem/plan.md)                | in-progress | Clock-DEM v2 (`70.64%` vs `e0` `61.82%` on SWEEP-80, see [report](reports/clock-dem-v2-analysis-and-proof.md)); PhaseLock-DEM v3.1 (`v31_stage2` & `v31_phaselock`) evaluating on SWEEP-80 ([experiment](../experiments/261202-dem-clock-sweep80/README.md)) | GPU           |
| [MGM one-step generative head for B-spline Policy](261122-0834-mgm-onestep-head/plan.md) | in-progress | Phase 0 passes with alternating updates (5 critic steps, `mgm_noise=0.1`): move `mgm` training to that, then the Push-T pilot and comparison against D3                                    | CPU, then GPU |
| [NexArm single-arm sim fidelity](261014-1423-nexarm-sim-fidelity/plan.md)                | in-progress | Phase 0 on the robot (shoulder-pan sign, mount height), the D435i fy read and `top` pose check, a viewer review of the collisions. Phases 1–4 and the kp choice are done                   | Robot session |

Research runs that the reorganization made possible, tracked in their experiment folders rather than in a plan:

| Experiment                                                                                             | What is left                                                               | Needs              |
| ------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------- | ------------------ |
| [TurboVLA NexArm parity](../experiments/261024-turbovla-nexarm-parity/README.md)                       | Full 50k-step runs, 50-episode `NexArmStackBowls-v0` eval, the 2-GPU check | GPU                |
| [TurboVLA on LIBERO](../experiments/261024-turbovla-libero/README.md)                                  | Training and the four-suite eval                                           | Linux GPU with EGL |
| [B-spline vs diffusion, stack bowls](../experiments/261024-bspline-vs-diffusion-stack-bowls/README.md) | 50-episode sim comparison and 10 real-arm episodes                         | GPU, real arm      |
| TurboVLA and B-spline on the real arm                                                                  | 10 `lerobot-rollout` episodes and a desktop-app eval session per policy    | Real arm           |

Plans whose code lives in a separate local repository (the plan records the design decisions; the repository's README covers usage):

| Plan                                                                       | Status                                  | Code                                   |
| -------------------------------------------------------------------------- | --------------------------------------- | -------------------------------------- |
| [State-feedback ensembling](261025-2045-state-feedback-ensembling/plan.md) | v0 done in sim; arm rollout not started | `../state-feedback-ensembling` (`sfe`) |
| [Gated activation steering study](261026-0556-steering-gate-study/plan.md) | Code ready, not run yet                 | `../policy-steering` (`psteer`)        |
