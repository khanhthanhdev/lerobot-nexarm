"""Plot per-task and per-belt-speed success rates from SWEEP-80 evaluations.

Reads `results_per_task.csv` produced by `summarize.sh` and renders:
1. `sweep80_belt_speed_comparison.png`: overall success vs belt speed, per-speed gain, and task tiers.
2. `sweep80_per_task_heatmaps.png`: 80-task x 13-speed heatmaps for baseline, Clock-DEM, and delta.
3. `sweep80_per_task_speed_curves.png`: 10x8 small-multiples grid comparing each task across belt speeds.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_CSV = Path("/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs/results_per_task.csv")
DEFAULT_OUT = Path("/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs/plots")

ARM_STYLES: dict[str, tuple[str, str, str, str]] = {
    "e0": ("DEM baseline (e0)", "#4c566a", "--", "o"),
    "v2_unclamped_mse": ("Clock-DEM v2 (unclamped + MSE)", "#1d4ed8", "-", "s"),
    "v2_obs_mse": ("Clock-DEM v2 (clamped obs + MSE)", "#0284c7", "-.", "^"),
    "v2_u": ("Clock-DEM v2 (uniform clock)", "#7c3aed", ":", "D"),
    "v3_stage2": ("PhaseLock-DEM v3 (Stage-2)", "#059669", "-", "P"),
    "v3_phaselock": ("PhaseLock-DEM v3 (End-to-End)", "#dc2626", "-", "*"),
}


def short_arm_name(eval_name: str) -> str:
    """Extract canonical arm identifier from an `eval_<arm>_<head>_s<seed>_...` folder name."""
    name = eval_name.removeprefix("eval_")
    for marker in ("_new100m_", "_small_", "_base_", "_s1000_"):
        if marker in name:
            return name.split(marker, 1)[0]
    return name


def sort_speeds(speeds: set[str]) -> list[str]:
    """Order numeric speeds ascending (`0.10`..`0.40`) followed by `static` if present."""
    numeric = sorted((s for s in speeds if s != "static"), key=float)
    return numeric + (["static"] if "static" in speeds else [])


def load_results(
    csv_path: Path,
) -> tuple[list[str], list[str], list[str], dict[str, dict[tuple[str, str], float]]]:
    """Load non-empty evaluation arms into `(arms, tasks, speeds, arm -> {(task, speed): pct})`."""
    raw: dict[str, dict[tuple[str, str], float]] = defaultdict(dict)
    tasks_set: set[str] = set()
    speeds_set: set[str] = set()
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            episodes = int(row["episodes"])
            if episodes <= 0:
                continue
            arm = short_arm_name(row["eval_name"])
            task = row["task"]
            speed = row["speed"]
            raw[arm][(task, speed)] = float(row["success_pct"])
            tasks_set.add(task)
            speeds_set.add(speed)

    preferred = [
        k for k in ("e0", "v2_u", "v2_obs_mse", "v2_unclamped_mse", "v3_stage2", "v3_phaselock") if k in raw
    ]
    extras = sorted(k for k in raw if k not in preferred)
    arms = preferred + extras
    return arms, sorted(tasks_set), sort_speeds(speeds_set), raw


def build_matrix(
    data: dict[tuple[str, str], float],
    tasks: list[str],
    speeds: list[str],
) -> np.ndarray:
    """Build `[n_tasks, n_speeds]` float array (NaN where cell was not evaluated)."""
    mat = np.full((len(tasks), len(speeds)), np.nan, dtype=np.float64)
    for ti, task in enumerate(tasks):
        for si, speed in enumerate(speeds):
            val = data.get((task, speed))
            if val is not None:
                mat[ti, si] = val
    return mat


def plot_speed_comparison(
    arms: list[str],
    tasks: list[str],
    speeds: list[str],
    mats: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Plot overall mean success vs belt speed, per-speed delta, and easy/hard task rates."""
    moving_idx = [i for i, s in enumerate(speeds) if s != "static"]
    moving_labels = [speeds[i] for i in moving_idx]
    x = np.arange(len(moving_idx))

    fig = plt.figure(figsize=(15.5, 7.2), dpi=200)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], wspace=0.24, hspace=0.38)
    ax_main = fig.add_subplot(gs[:, 0])
    ax_delta = fig.add_subplot(gs[0, 1])
    ax_tiers = fig.add_subplot(gs[1, 1])

    all_vals = []
    for arm in arms:
        label, color, ls, marker = ARM_STYLES.get(arm, (arm, "#334155", "-", "o"))
        m = mats[arm][:, moving_idx]
        mean_curve = np.nanmean(m, axis=0)
        all_vals.append(mean_curve)
        overall = float(np.nanmean(m))
        n_done_tasks = int(np.sum(np.any(np.isfinite(m), axis=1)))
        task_note = f", {n_done_tasks}/{len(tasks)} tasks" if n_done_tasks < len(tasks) else ""
        ax_main.plot(
            x,
            mean_curve,
            color=color,
            linestyle=ls,
            marker=marker,
            linewidth=2.3,
            markersize=6.0,
            label=f"{label}: {overall:.1f}%{task_note}",
        )
        offset = 1.1 if arm != "e0" else -2.1
        for xi, yi in zip(x, mean_curve, strict=True):
            if np.isfinite(yi):
                ax_main.text(
                    xi,
                    yi + offset,
                    f"{yi:.1f}",
                    ha="center",
                    va="bottom" if offset > 0 else "top",
                    fontsize=7.5,
                    color=color,
                    fontweight="bold" if arm != "e0" else "normal",
                )

    base_arm = "e0" if "e0" in arms else arms[0]
    comp_arm = "v2_unclamped_mse" if "v2_unclamped_mse" in arms else arms[-1]
    if comp_arm != base_arm:
        base_curve = np.nanmean(mats[base_arm][:, moving_idx], axis=0)
        comp_curve = np.nanmean(mats[comp_arm][:, moving_idx], axis=0)
        ax_main.fill_between(x, base_curve, comp_curve, color="#3b82f6", alpha=0.12)

        delta = comp_curve - base_curve
        bar_colors = ["#16a34a" if d >= 0 else "#dc2626" for d in delta]
        ax_delta.bar(x, delta, color=bar_colors, alpha=0.88, width=0.68)
        ax_delta.axhline(0.0, color="#334155", linewidth=0.9)
        ax_delta.axhline(float(np.nanmean(delta)), color="#1d4ed8", linestyle="--", linewidth=1.2)
        for xi, di in zip(x, delta, strict=True):
            ax_delta.text(
                xi,
                di + (0.35 if di >= 0 else -0.45),
                f"{di:+.1f}",
                ha="center",
                va="bottom" if di >= 0 else "top",
                fontsize=7.3,
                color="#14532d" if di >= 0 else "#7f1d1d",
                fontweight="bold",
            )
        ax_delta.set_title(
            f"Gain vs {base_arm} ({comp_arm}, mean {np.nanmean(delta):+.1f} pp)",
            fontsize=11,
            fontweight="bold",
        )
        ax_delta.set_ylabel("Delta (pp)", fontsize=9.5)
        ax_delta.set_xticks(x)
        ax_delta.set_xticklabels(moving_labels, rotation=35, fontsize=8)
        ax_delta.set_ylim(min(-1.0, float(np.nanmin(delta)) - 2.0), float(np.nanmax(delta)) + 2.5)
        ax_delta.grid(axis="y", alpha=0.25)

    for arm in (base_arm, comp_arm) if comp_arm != base_arm else (base_arm,):
        label, color, ls, marker = ARM_STYLES.get(arm, (arm, "#334155", "-", "o"))
        m = mats[arm][:, moving_idx]
        pct_ge80 = np.nanmean(m >= 80.0, axis=0) * 100.0
        pct_le20 = np.nanmean(m <= 20.0, axis=0) * 100.0
        short = "v2" if "v2" in arm else arm
        ax_tiers.plot(
            x, pct_ge80, color=color, linestyle=ls, marker=marker, linewidth=2.0, label=f"{short} >= 80%"
        )
        ax_tiers.plot(
            x,
            pct_le20,
            color=color,
            linestyle=":",
            marker="x",
            linewidth=1.5,
            alpha=0.8,
            label=f"{short} <= 20%",
        )

    ax_tiers.set_title(
        f"Share of {len(tasks)} Tasks >= 80% vs <= 20% Success", fontsize=11, fontweight="bold"
    )
    ax_tiers.set_xlabel("Belt Speed (m/s)", fontsize=9.5)
    ax_tiers.set_ylabel("% of 80 Tasks", fontsize=9.5)
    ax_tiers.set_xticks(x)
    ax_tiers.set_xticklabels(moving_labels, rotation=35, fontsize=8)
    ax_tiers.set_ylim(0, 75)
    ax_tiers.grid(alpha=0.25)
    ax_tiers.legend(loc="upper right", ncol=2, fontsize=7.8, frameon=True)

    ax_main.set_title(
        f"SWEEP-80 Overall Success Rate vs Belt Speed ({len(tasks)} Tasks)", fontsize=12.5, fontweight="bold"
    )
    ax_main.set_xlabel("Belt Speed (m/s)", fontsize=10.5)
    ax_main.set_ylabel("Mean Success Rate (%)", fontsize=10.5)
    ax_main.set_xticks(x)
    ax_main.set_xticklabels(moving_labels, rotation=30, fontsize=8.5)
    stacked = np.concatenate([v[np.isfinite(v)] for v in all_vals])
    y_min = min(50.0, float(np.min(stacked)) - 4.0) if stacked.size else 50.0
    y_max = max(78.0, float(np.max(stacked)) + 5.0) if stacked.size else 78.0
    ax_main.set_ylim(y_min, y_max)
    ax_main.grid(alpha=0.28)
    ax_main.legend(loc="lower left", fontsize=9.2, frameon=True)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_task_heatmaps(
    base_arm: str,
    comp_arm: str,
    tasks: list[str],
    speeds: list[str],
    mats: dict[str, np.ndarray],
    out_path: Path,
) -> list[int]:
    """Plot 3 side-by-side 80x13 heatmaps (baseline, comparison, and delta); return sorted row order."""
    moving_idx = [i for i, s in enumerate(speeds) if s != "static"]
    moving_labels = [speeds[i] for i in moving_idx]

    m_base = mats[base_arm][:, moving_idx]
    m_comp = mats[comp_arm][:, moving_idx]
    order = np.argsort(-np.nanmean(m_comp, axis=1)).tolist()

    sorted_tasks = [tasks[i] for i in order]
    b_ord = m_base[order]
    c_ord = m_comp[order]
    d_ord = c_ord - b_ord

    fig, axes = plt.subplots(1, 3, figsize=(21, 22), dpi=180, sharey=True)
    plt.subplots_adjust(wspace=0.06)

    panels = [
        (axes[0], b_ord, f"{base_arm} ({np.nanmean(b_ord):.1f}%)", "viridis", 0.0, 100.0, False),
        (axes[1], c_ord, f"{comp_arm} ({np.nanmean(c_ord):.1f}%)", "viridis", 0.0, 100.0, False),
        (
            axes[2],
            d_ord,
            f"Delta: {comp_arm} - {base_arm} ({np.nanmean(d_ord):+.1f} pp)",
            "RdYlGn",
            -50.0,
            50.0,
            True,
        ),
    ]

    for idx, (ax, mat, title, cmap, vmin, vmax, is_delta) in enumerate(panels):
        im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xticks(np.arange(len(moving_labels)))
        ax.set_xticklabels(moving_labels, rotation=45, ha="right", fontsize=8)
        ax.set_xlabel("Belt Speed (m/s)", fontsize=10)
        if idx == 0:
            ax.set_yticks(np.arange(len(sorted_tasks)))
            ax.set_yticklabels(sorted_tasks, fontsize=8.2)
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = mat[r, c]
                if np.isnan(val):
                    continue
                if is_delta:
                    txt = f"{val:+.0f}"
                    color = "black" if abs(val) < 35 else "white"
                else:
                    txt = f"{val:.0f}"
                    color = "black" if val >= 55 else "white"
                ax.text(c, r, txt, ha="center", va="center", fontsize=6.1, color=color)
        cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
        cbar.ax.tick_params(labelsize=8)

    fig.suptitle(
        f"SWEEP-80 Per-Task x Per-Speed Success Rate (%) — Sorted by {comp_arm}",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return order


def plot_small_multiples(
    arms: list[str],
    tasks: list[str],
    speeds: list[str],
    mats: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Plot a 10x8 grid of speed curves for all 80 tasks, sorted by `v2 - e0` improvement."""
    moving_idx = [i for i, s in enumerate(speeds) if s != "static"]
    xs = np.array([float(speeds[i]) for i in moving_idx])

    base_arm = "e0" if "e0" in arms else arms[0]
    comp_arm = "v2_unclamped_mse" if "v2_unclamped_mse" in arms else arms[-1]
    gains = np.nanmean(mats[comp_arm][:, moving_idx] - mats[base_arm][:, moving_idx], axis=1)
    order = np.argsort(-gains).tolist()

    fig, axes = plt.subplots(10, 8, figsize=(24, 24), dpi=170, sharex=True, sharey=True)
    axes_flat = axes.ravel()

    for plot_idx, task_idx in enumerate(order):
        ax = axes_flat[plot_idx]
        task_name = tasks[task_idx]
        gain = gains[task_idx]
        for arm in arms:
            label, color, ls, _ = ARM_STYLES.get(arm, (arm, "#334155", "-", "o"))
            ys = mats[arm][task_idx, moving_idx]
            ax.plot(xs, ys, color=color, linestyle=ls, linewidth=1.6, marker="o", markersize=2.8, label=label)
        b_ys = mats[base_arm][task_idx, moving_idx]
        c_ys = mats[comp_arm][task_idx, moving_idx]
        if comp_arm != base_arm:
            ax.fill_between(xs, b_ys, c_ys, where=c_ys >= b_ys, color="#16a34a", alpha=0.14, interpolate=True)
            ax.fill_between(xs, b_ys, c_ys, where=c_ys < b_ys, color="#dc2626", alpha=0.14, interpolate=True)
        title_color = "#166534" if gain >= 5.0 else ("#991b1b" if gain <= -5.0 else "#1e293b")
        ax.set_title(f"{task_name} ({gain:+.0f}%)", fontsize=8.3, fontweight="bold", color=title_color, pad=3)
        ax.set_ylim(-4, 105)
        ax.set_yticks([0, 50, 100])
        ax.set_xticks([0.10, 0.25, 0.40])
        ax.tick_params(labelsize=6.8)
        ax.grid(alpha=0.25)

    for extra_ax in axes_flat[len(order) :]:
        extra_ax.set_visible(False)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(arms),
        fontsize=11,
        frameon=True,
        bbox_to_anchor=(0.5, 0.995),
    )
    fig.suptitle(
        "SWEEP-80 Per-Task Success Rate Across Belt Speeds (0.10 to 0.40 m/s) — Sorted by Gain",
        fontsize=15,
        fontweight="bold",
        y=1.012,
    )
    fig.text(0.5, 0.004, "Belt Speed (m/s)", ha="center", fontsize=12)
    fig.text(0.004, 0.5, "Success Rate (%)", va="center", rotation="vertical", fontsize=12)
    fig.tight_layout(rect=(0.015, 0.015, 1.0, 0.982))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def print_summary_stats(
    base_arm: str,
    comp_arm: str,
    tasks: list[str],
    speeds: list[str],
    mats: dict[str, np.ndarray],
) -> None:
    """Print key per-speed and per-task highlights to stdout."""
    moving_idx = [i for i, s in enumerate(speeds) if s != "static"]
    m_base = mats[base_arm][:, moving_idx]
    m_comp = mats[comp_arm][:, moving_idx]
    base_means = np.nanmean(m_base, axis=1)
    comp_means = np.nanmean(m_comp, axis=1)
    gains = comp_means - base_means

    print(f"Arms loaded: {base_arm} ({np.nanmean(m_base):.2f}%) vs {comp_arm} ({np.nanmean(m_comp):.2f}%)")
    print("Top 10 tasks by gain:")
    for i in np.argsort(-gains)[:10]:
        print(
            f"  {tasks[i]:<16s} base={base_means[i]:5.1f}%  comp={comp_means[i]:5.1f}%  delta={gains[i]:+5.1f}pp"
        )
    print("Bottom 10 tasks (comp):")
    for i in np.argsort(comp_means)[:10]:
        print(
            f"  {tasks[i]:<16s} base={base_means[i]:5.1f}%  comp={comp_means[i]:5.1f}%  delta={gains[i]:+5.1f}pp"
        )

    mid_cols = [moving_idx[i] for i, s in enumerate(moving_idx) if 0.175 <= float(speeds[s]) <= 0.275]
    fast_cols = [moving_idx[i] for i, s in enumerate(moving_idx) if float(speeds[s]) >= 0.375]
    mid_vals = np.nanmean(mats[comp_arm][:, mid_cols], axis=1)
    fast_vals = np.nanmean(mats[comp_arm][:, fast_cols], axis=1)
    drops = mid_vals - fast_vals
    print("Top 10 high-speed drop tasks (mid 0.175..0.275 -> fast 0.375..0.40):")
    for i in np.argsort(-drops)[:10]:
        print(
            f"  {tasks[i]:<16s} mid={mid_vals[i]:5.1f}%  fast={fast_vals[i]:5.1f}%  drop={drops[i]:+5.1f}pp"
        )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--copy-to", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Load results, render all comparison charts, and print key highlights."""
    args = parse_args()
    arms, tasks, speeds, raw = load_results(args.csv)
    if not arms:
        raise SystemExit(f"No completed evaluation arms found in {args.csv}")
    mats = {arm: build_matrix(raw[arm], tasks, speeds) for arm in arms}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    p1 = args.out_dir / "sweep80_belt_speed_comparison.png"
    p2 = args.out_dir / "sweep80_per_task_heatmaps.png"
    p3 = args.out_dir / "sweep80_per_task_speed_curves.png"

    base_arm = "e0" if "e0" in arms else arms[0]
    comp_arm = "v2_unclamped_mse" if "v2_unclamped_mse" in arms else arms[-1]

    plot_speed_comparison(arms, tasks, speeds, mats, p1)
    plot_task_heatmaps(base_arm, comp_arm, tasks, speeds, mats, p2)
    plot_small_multiples(arms, tasks, speeds, mats, p3)
    print_summary_stats(base_arm, comp_arm, tasks, speeds, mats)

    if args.copy_to is not None:
        args.copy_to.mkdir(parents=True, exist_ok=True)
        for src in (p1, p2, p3):
            shutil.copy2(src, args.copy_to / src.name)
    print(f"Saved plots to {args.out_dir}" + (f" and copied to {args.copy_to}" if args.copy_to else ""))


if __name__ == "__main__":
    main()
