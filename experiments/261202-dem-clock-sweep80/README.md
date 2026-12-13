# 261202-dem-clock-sweep80

Full 80-task SWEEP-Bench (`16,000` episodes, `1,259,153` frames at `20 fps`, `387` instructions, belt speeds `0.10–0.40 m/s` in both directions) training, evaluation, and analysis suite for **DEM (`e0`)**, **Clock-DEM (`v2`)**, and **PhaseLock-DEM (`v3` / `v3.1`)**.

- **Architecture & Math Reference (paper-style Method):** [`ARCHITECTURE.md`](./ARCHITECTURE.md)
- **Compact Public Dataset (LeRobot v3.0 AV1, `8.6 GB`):** <https://huggingface.co/datasets/thanhkt/sweep80_av1>

---

## Directory Layout

```text
experiments/261202-dem-clock-sweep80/
├── README.md                  # This file (usage, results, storage)
├── ARCHITECTURE.md            # Paper-ready Method section (e0 -> v2 -> v3 -> v3.1)
├── base.yaml                  # Shared LeRobot training config (torchcodec + GPU transforms)
├── run.sh                     # Train + eval runner for one arm on 1 GPU
├── queue.sh / launch_all.sh   # 2-GPU sequential/parallel tmux lane launchers
├── summarize.sh               # Aggregate eval logs -> results_summary.{txt,csv} & results_per_task.csv
├── plot_results.py            # Per-speed & per-task comparison plots + 80x13 heatmaps
├── prepare_sweep80.py         # Stream-convert Damin3927/SWEEP-Bench (180 GB) -> LeRobot v3.0 AV1 (8.6 GB)
├── verify_phaselock_v3.py     # CPU mathematical + closed-loop conveyor verification for PhaseLock-DEM
├── slurm/                     # Slurm sbatch launchers (cluster-compliant)
│   ├── train_v31_stage2.slurm
│   ├── train_v31_phaselock.slurm
│   ├── verify_v31_stage2.slurm
│   ├── eval_v31_stage2.slurm
│   └── eval_v31_phaselock.slurm
└── remote/                    # Portable multi-GPU deploy & remote eval bundle scripts
    ├── pack.sh                # Pack lean codebase for remote training
    ├── bootstrap_and_run.sh   # One-command remote multi-GPU setup + train + eval
    ├── pack_eval.sh           # Pack code + SWEEP-Bench + EMA checkpoints + ./run_eval.sh
    └── eval_remote.sh         # One-file multi-GPU sharded remote inference eval
```

---

## Results Summary (SWEEP-80 Official 13-Speed Grid `g13`, 20 eps/cell)

| Arm | Description | Cells | Success Rate | Notes |
|---|---|---:|---:|---|
| **`e0`** | DEM baseline (`new100m`, open-loop) | `1,040 / 1,040` | **`61.82%`** (`12,858 / 20,800`) | Complete |
| **`v2_unclamped_mse`** | Clock-DEM v2 (`curve_vel`, unclamped `obs` clock, `action_mse=1.0`) | `1,040 / 1,040` | **`70.64%`** (`14,693 / 20,800`) | **`+8.82 pp`** vs `e0` |
| **`v31_stage2`** | PhaseLock-DEM v3.1 (frozen `v2` slow + dense `obs_deltas` + On-Track servo) | *evaluating* | `70.19%` on first `414` cells (`32` tasks) | Fixes `v3` high-speed drop (`BeltSwap_0.40`: `15% -> 90%`) |
| **`v31_phaselock`** | PhaseLock-DEM v3.1 end-to-end (`200k`, `curve_phase_direct=true`, `clock_align=0.5`) | *evaluating* | Training done (`servo_loss=0.032`) | Full `g13` eval running |

---

## 1. Training & Evaluation via Slurm (Recommended on HPC)

```bash
# Train PhaseLock-DEM v3.1 Stage-2 (50k steps, ~4.5h on 1x RTX A5000)
sbatch experiments/261202-dem-clock-sweep80/slurm/train_v31_stage2.slurm

# Train PhaseLock-DEM v3.1 End-to-End (200k steps, ~35h on 1x RTX A5000)
sbatch experiments/261202-dem-clock-sweep80/slurm/train_v31_phaselock.slurm

# Full 80-task x 13-speed (g13) evaluation
sbatch experiments/261202-dem-clock-sweep80/slurm/eval_v31_stage2.slurm
sbatch experiments/261202-dem-clock-sweep80/slurm/eval_v31_phaselock.slurm
```

## 2. Summarize & Plot Results

```bash
# Recompute summary tables (including in-progress evals)
experiments/261202-dem-clock-sweep80/summarize.sh --save

# Render belt-speed comparison, 80x13 heatmaps, and 10x8 per-task speed curves
~/code/SWEEP-Bench/.venv/bin/python experiments/261202-dem-clock-sweep80/plot_results.py
```

## 3. Deploy to Another GPU Server

```bash
# Remote inference eval bundle (code + SWEEP-Bench + EMA checkpoints + 1-file ./run_eval.sh)
experiments/261202-dem-clock-sweep80/remote/pack_eval.sh

# Or lean training bundle
experiments/261202-dem-clock-sweep80/remote/pack.sh
```

## 4. Dataset Preparation

Download the pre-converted `8.6 GB` dataset directly from Hugging Face:
```bash
hf download thanhkt/sweep80_av1 --repo-type dataset --local-dir /mnt/disk1/backup_user/25thanh.tk/sweep80
```
Or rebuild from raw `Damin3927/SWEEP-Bench` (`180 GB` streamed chunk-by-chunk, `~20 GB` peak disk):
```bash
uv run python experiments/261202-dem-clock-sweep80/prepare_sweep80.py --overwrite
```
