# 261202-dem-clock-sweep80

Full 80-task SWEEP-Bench (`Damin3927/SWEEP-Bench`: 16,000 episodes, 1,259,153 frames at 20 fps, 387 instructions, belt speeds 0.10–0.40 m/s in both directions) training and evaluation setup for DEM and Clock-DEM v2, sized for **2 GPUs, 8 CPU cores, and 50 GB RAM**.

## Storage Layout (`/mnt/disk1/backup_user/25thanh.tk`)

- **Converted dataset (LeRobot v3.0, AV1 video, 8.0 GB):** `/mnt/disk1/backup_user/25thanh.tk/sweep80`
- **Training outputs (final `last` checkpoint only per arm) & eval logs:** `/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs`
- **Auto-saved results after every arm:**
  - `/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs/results_summary.txt`
  - `/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs/results_summary.csv`
  - `/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs/results_per_task.csv`

## 1. Run All Experiments in Priority Order (One Command)

`launch_all.sh` starts two `tmux` lanes (`s80-laneA` on `GPU_A`, CPUs `0-3`; `s80-laneB` on `GPU_B`, CPUs `4-7`), with `num_workers=2` and single-threaded BLAS/OpenMP so both lanes stay strictly inside 8 CPUs and <50 GB RAM. Each arm trains to `STEPS` (default `200000`, `HEAD_SIZE=new100m`), prunes intermediate checkpoints keeping only the final (`last`) checkpoint, evaluates on **all 80 tasks** (`EVAL_SUBSET=80` default; `EVAL_GRID=5` = `0.10 0.20 0.30 0.40 static`, or `EVAL_GRID=13` = official 13-speed `0.10..0.40` step `0.025`), and saves updated summary tables. If interrupted, restarting resumes from `checkpoints/last` and skips completed eval cells.

| Priority | Lane A (`s80-laneA`, GPU 6, CPUs 0–3) | Lane B (`s80-laneB`, GPU 7, CPUs 4–7) | Question answered |
| :---: | :--- | :--- | :--- |
| **P1** | `e0` (DEM velocity baseline) | `v2_unclamped_mse` (full Clock-DEM v2) | Headline: does Clock-DEM v2 beat DEM on 80 tasks? |
| **P2** | `v2_u` (`curve_vel` + uniform clock) | `v2_obs_mse` (`curve_vel` + clamped `obs` clock) | Q2: learned clock vs uniform, unclamped vs clamped |
| **P3** | `v2_global` (`curve_vel` + global clock) | `v2_unclamped` (pure MeanFlow, `action_mse=0`) | Q3: obs-conditioned vs global; MSE ablation |
| **P4** | `e4a` (best SECD Round A arm) | `e0n` (DEM without speed input) | Reference comparisons on 80 tasks |

```bash
# Preview exact commands
experiments/261202-dem-clock-sweep80/launch_all.sh --dry-run

# Launch both lanes (defaults: GPU_A=6 GPU_B=7 HEAD_SIZE=new100m STEPS=200000 EVAL_SUBSET=80 EVAL_GRID=5)
experiments/261202-dem-clock-sweep80/launch_all.sh

# Or with the official 13-speed SWEEP-Bench paper grid (0.10..0.40 step 0.025, 1,040 cells/arm)
EVAL_GRID=13 experiments/261202-dem-clock-sweep80/launch_all.sh
```

Override defaults via environment variables if desired (e.g., faster screening or different GPUs):
```bash
GPU_A=5 GPU_B=6 HEAD_SIZE=small STEPS=100000 EVAL_SUBSET=5 experiments/261202-dem-clock-sweep80/launch_all.sh
```

## 2. Monitor & Read Results

```bash
# Lane progress
tail -f /mnt/disk1/backup_user/25thanh.tk/sweep80_outputs/lane_gpu6.log \
        /mnt/disk1/backup_user/25thanh.tk/sweep80_outputs/lane_gpu7.log

# Latest saved summary table (updated automatically after every arm)
cat /mnt/disk1/backup_user/25thanh.tk/sweep80_outputs/results_summary.txt

# Or recompute on demand (including partial eval progress)
experiments/261202-dem-clock-sweep80/summarize.sh --save
```

## 3. Deploy to a Rented Big GPU Server (One Command)

Pack the codebase into a lean portable tarball (`~/sweep80_bundle.tar.gz`) and deploy to any fresh Linux GPU server:

```bash
# On this machine: pack codebase (~a few MB)
experiments/261202-dem-clock-sweep80/pack.sh
scp ~/sweep80_bundle.tar.gz user@BIG_SERVER:~/
```

On the rented server, unpack and run **one command** — `bootstrap_and_run.sh` installs `uv` & Python deps, sets up `SWEEP-Bench` + ManiSkill objects, downloads & converts the 80-task dataset, auto-detects all GPUs & CPUs, and launches all 8 arms across every GPU in parallel `tmux` lanes:

```bash
mkdir -p ~/sweep80_run && tar -xzf ~/sweep80_bundle.tar.gz -C ~/sweep80_run && \
HF_TOKEN=<your_hf_token> ~/sweep80_run/lerobot-nexarm-clock/experiments/261202-dem-clock-sweep80/bootstrap_and_run.sh
```

*(Preview the hardware plan first with `--dry-run`, or pass `--gpus 0,1,2,3`, `--train-only`, `BATCH_SIZE=64`, etc.)*

## 4. Rebuilding Dataset (Reference)

```bash
tmux new-session -d -s prep-sweep80 \
  "uv run python experiments/261202-dem-clock-sweep80/prepare_sweep80.py --overwrite 2>&1 | tee /mnt/disk1/backup_user/25thanh.tk/sweep80_convert.log"
```
