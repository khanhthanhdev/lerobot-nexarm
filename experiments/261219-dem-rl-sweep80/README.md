# 261219-dem-rl-sweep80

## Hypothesis

DEM `e0` succeeds in 61.82% of SWEEP-Bench's official grid, and 38 of the 80 tasks sit between 20% and 80% (per-task rates in `/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs/results_per_task.csv`). Online RL on a frozen `e0`, with sparse success reward in ManiSkill's parallel simulation, should raise a mid-range task by at least 15 points on the official protocol, as noise steering and residual RL do for frozen flow policies (DSRL, SRS: LIBERO 33.6 → 80.6%; see [the literature report](../../plans/reports/research-261219-1848-rl-for-dem-mot.md)).

The two arms differ in what the actor controls:

| Arm        | Actor output                                                                                      | Dimension | `e0` itself                  |
| ---------- | ------------------------------------------------------------------------------------------------- | --------- | ---------------------------- |
| `noise`    | DEM's start noise, z = 2 · tanh(·) (DSRL)                                                         | 16 × 8    | unchanged, z = 0 at the start |
| `residual` | An offset on the 8 executed actions, at most 0.05 rad per joint and 0.5 on the gripper in [0, 1] | 8 × 8     | unchanged, z = 0              |

**`noise` has little authority on `e0`.** On 12 sweep80 frames, 6 noise draws move the last step of a chunk by a standard deviation of 0.01–0.04 rad per joint, 10–17% of the chunk's own motion (0.08–0.24 rad), and change the gripper's open or closed decision at 0.5% of steps. Steering the noise can shift where the arm goes, but hardly when it grasps; `residual` can do both.

## Method

[`rl_sweep.py`](rl_sweep.py) runs both subcommands in one process; DEM is never updated.

- **Decision.** One decision per replan: DEM predicts a 16-step chunk and the first 8 actions run, as in SWEEP-Bench's openpi adapter, so an episode (300 steps) holds at most 38 decisions. All envs replan together; an env whose episode ends mid-chunk keeps stepping and is reset when the chunk ends.
- **Features.** The actor and critic read frozen DEM features: the head's instruction-and-state vector `g` (768), the vision tokens mean-pooled per camera (2 × 512) and the z-scored state with the belt speed (9), 1801 values in all. They are the same observations the eval server sends (`dem_batch` renders the camera composite exactly as the openpi adapter).
- **SAC.** Tanh-Gaussian actor whose mean starts at 0 (the base policy) with a standard deviation of 0.3. The critic is an ensemble of 10 LayerNorm MLPs, and the target takes the minimum of 2 random members (RLPD). The discount is 0.97 per decision, the entropy temperature is learned from 0.01, and the run makes 8 critic updates per vector step with an actor update every second one. Reward 1 when the episode succeeds during the decision. Every episode end, including the 300-step limit, is terminal.
- **Training envs.** 16 envs of the task with the protocol's per-episode randomization (speed 0.10–0.40 m/s in both directions, objects and poses) on the table platform. The background pool and the scene knobs (texture, lighting, camera jitter, clutter) rebuild the scene and need one env per process, so training runs without them; the official eval keeps them, and the gap between the two is part of what this measures.
- **Checkpoint choice.** Every 1000 decisions, 32 episodes with the actor's mean from a fixed seed; the best is `actor_best.pt`. Decision 0 is the base policy with z = 0.

### Offline arm: best-of-N with an IQL critic

No actor and no online updates: a critic learned from one batch of rollouts ranks DEM's candidates at test time (V-GPS, Nakamoto et al., 2024). It needs no tuning of SAC and fails safe, because candidate 0 is always DEM's own sample.

- **Candidates.** `e0`'s chunks barely change with its noise, so a candidate decodes noise scaled by 2.5 and, half the time, adds a constant offset of up to 0.05 rad per joint and 0.5 on the gripper over the 8 executed steps.
- **`collect`.** 16 training envs run DEM, executing its own sample at 30% of decisions and a widened candidate otherwise, until 400 episodes finish. It saves features, executed actions, reward, next features, episode end and the episode's success, and drops episodes still running at the end.
- **`fit-critic`.** IQL (Kostrikov et al., 2021) on those decisions, on the same features: two Q networks on (features, 8 × 8 actions) and a V network, expectile 0.7, discount 0.97, 30,000 steps. The log compares mean V on decisions of successful and failed episodes; a critic that does not separate them is not worth evaluating.
- **`eval --critic`.** At each replan, 16 candidates (DEM's own first) and the one with the highest min-Q runs; the result also reports how often a candidate other than DEM's won.

## Environment

The DEM plugin that trained `e0` lives in `lerobot-nexarm-clock` (its config has fields this checkout's plugin lacks), so [`env.sh`](env.sh) runs its venv (torch 2.11, CUDA 12.8) with SWEEP-Bench on the path. ManiSkill's 51 missing dependencies, at the versions of SWEEP-Bench's venv, go into `outputs/site` on the first call ([`requirements-maniskill.txt`](requirements-maniskill.txt), `--no-deps`). A `uv run --with mani-skill` overlay pulls its own torch, which breaks `torchvision::nms`, and it leaves the venv's `gymnasium` (1.3.0) in place, with which ManiSkill imports.

## Command

From the repo root on `VU-PROD-GPU-02`, one arm per job:

```bash
mkdir -p experiments/261219-dem-rl-sweep80/outputs
sbatch experiments/261219-dem-rl-sweep80/rl.slurm KitFill residual
sbatch experiments/261219-dem-rl-sweep80/rl.slurm KitFill noise
```

[`rl.slurm`](rl.slurm) trains for 20,000 decisions (2.56M env steps), then evaluates `actor_best.pt` and, once per task, the base policy with DEM's random noise through the same in-process adapter: 13 speeds × 20 episodes, seed 1000, background pool `outputs/sweep/bg_rc_rcasa.json`, as `e0`'s eval. Extra arguments go to `rl_sweep.py train`; `TAG=x` keeps two runs of one arm apart.

Best-of-N, on any server with a GPU (`PYTHON` and `SWEEP` point `env.sh` at the venv and the SWEEP-Bench checkout; paths absolute, since `env.sh` changes directory):

```bash
X=$PWD/experiments/261219-dem-rl-sweep80; O=$X/outputs/bon_KitFill
CKPT=/path/to/train_e0_new100m_s1000/checkpoints/200000/pretrained_model_ema
$X/env.sh $X/rl_sweep.py collect    --ckpt $CKPT --task KitFill --episodes 400 --out $O/data.pt
$X/env.sh $X/rl_sweep.py fit-critic --data $O/data.pt --out $O/critic.pt
$X/env.sh $X/rl_sweep.py eval       --ckpt $CKPT --task KitFill --critic $O/critic.pt --n 16 --out $O/eval_n16.json
$X/env.sh $X/rl_sweep.py eval       --ckpt $CKPT --task KitFill --base-noise random --out $O/eval_base.json
```

Pilot tasks: KitFill (`e0` 37.3%, Clock-DEM `v2` 70.0%), ShoeMat (42.3%, 99.2%), AppleGrasp (51.9%, 58.5%) and NamedPick (31.2%, 25.4%, where Clock-DEM did not help).

## Results

The base row must reproduce `e0`'s official rate before an RL row counts.

| Task    | Arm                  | Official success (13 speeds × 20) | In-distribution (32 eps) | Env steps | Notes |
| ------- | -------------------- | --------------------------------- | ------------------------ | --------- | ----- |
| KitFill | `e0` official eval   | 37.3%                             |                          |           |       |
| KitFill | base, this adapter   |                                   |                          |           |       |
| KitFill | `residual`           |                                   |                          |           |       |
| KitFill | `noise`              |                                   |                          |           |       |
| KitFill | best-of-16, IQL      |                                   |                          |           |       |

## Notes

- Verified on CPU, without the simulator: `decode(z = 0)` equals DEM's own `predict_action_chunk` with zero noise (difference 0.0), y = 0 gives the base actions in both arms, a residual of y = 1 moves the joints by exactly 0.05 rad, and the SAC update solves a bandit with a known optimum (hit rate 1.00 after 1000 iterations).
- Best-of-N, verified on CPU with a fake env and synthetic data: widened candidates move the joints 0.093 rad from a DEM sample against 0.009 rad between DEM samples; `collect` keeps only finished episodes, each ending once at its last row; IQL on a 3-step synthetic task ranks a good candidate's min-Q at 0.34 against 0.02 on average and picks it among 8 in 71% of states (chance 12.5%).
- Not yet run in the simulator.
