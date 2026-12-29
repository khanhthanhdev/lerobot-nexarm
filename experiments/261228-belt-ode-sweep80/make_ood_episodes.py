#!/usr/bin/env python3
r"""Filter SWEEP-80 episodes by belt speed range (e.g. 0.15-0.30 m/s for OOD speed extrapolation).

Usage:
    .venv/bin/python experiments/261228-belt-ode-sweep80/make_ood_episodes.py \\
        --dataset-root /mnt/users/u25thanhtk/data/sweep80 \\
        --min-speed 0.15 --max-speed 0.30 \\
        --out experiments/261228-belt-ode-sweep80/episodes_0.15_0.30.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def main() -> None:
    """Filter SWEEP-80 episodes by belt speed range and write the episode index JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("/mnt/users/u25thanhtk/data/sweep80"))
    parser.add_argument("--min-speed", type=float, default=0.15)
    parser.add_argument("--max-speed", type=float, default=0.30)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    data_files = sorted((args.dataset_root / "data").glob("chunk-*/file-*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No parquet files found under {args.dataset_root / 'data'}")

    ep_speeds: dict[int, float] = {}
    for path in data_files:
        table = pq.read_table(path, columns=["episode_index", "belt_speed"])
        eps = table["episode_index"].to_numpy()
        speeds = np.asarray(table["belt_speed"].to_pylist(), dtype=np.float64).reshape(-1)
        # Take first occurrence of each episode in this parquet file.
        uniq_eps, first_idx = np.unique(eps, return_index=True)
        for ep, idx in zip(uniq_eps, first_idx, strict=True):
            ep_speeds[int(ep)] = float(abs(speeds[int(idx)]))

    selected = sorted(
        ep for ep, v in ep_speeds.items() if args.min_speed - 1e-6 <= v <= args.max_speed + 1e-6
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(selected))
    print(
        f"Selected {len(selected)} / {len(ep_speeds)} episodes with "
        f"|belt_speed| in [{args.min_speed:.3f}, {args.max_speed:.3f}] -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
