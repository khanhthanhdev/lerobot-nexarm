#!/usr/bin/env python3
"""Summarize all completed / in-progress v2 diagnostic arms and the offline real-data probe."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path("experiments/261229-v2-diagnostics-sweep80/outputs")


def main() -> None:
    """Print the offline real-data probe summary and per-arm simulator success table."""
    probe_path = ROOT / "real_data_probe.json"
    if probe_path.is_file():
        p = json.loads(probe_path.read_text())
        v2 = p["v2"]
        cf = v2["counterfactual"]
        print("=== OFFLINE REAL-DATA PROBE ===")
        print(
            f"  v2 alpha: mean={v2['real_alpha_mean']:.4f} ± {v2['real_alpha_std']:.4f} "
            f"| r(alpha,v)={v2['real_r_alpha_v']:+.3f} (spearman={v2['real_spearman_alpha_v']:+.3f}) "
            f"| KL={v2['real_clock_kl_mean']:.4f} (p95={v2['real_clock_kl_p95']:.4f})"
        )
        print(
            f"  v2 counterfactual (0.10->0.40, n={cf['n_obs']}): "
            f"alpha={cf['alpha_mean_by_v']['0.10']:.4f}->{cf['alpha_mean_by_v']['0.40']:.4f} "
            f"(delta={cf['delta_alpha_040_minus_010']:+.4f}, r={cf['counterfactual_r_alpha_v']:+.3f}) | "
            f"x_L1={cf['x_l1_040_vs_010_raw']:.4f} (fixed_clock={cf['x_l1_040_vs_010_uniform_clock_raw']:.4f})"
        )
        print(
            f"  v2 open-loop MSE: learned_clk={v2['openloop_mse_learned_clock_z0']:.5f} "
            f"uniform_clk={v2['openloop_mse_uniform_clock_z0']:.5f} "
            f"rand_noise={v2['openloop_mse_random_noise']:.5f}"
        )
        print(
            f"  v2 noise std: arm={v2['noise_std_arm_rad']:.5f} rad, grip={v2['noise_std_grip']:.5f}, "
            f"maxdiff_z0={v2['noise_maxdiff_from_z0']:.5f}"
        )
        if "e0" in p:
            e0 = p["e0"]
            print(
                f"  e0 open-loop MSE: z0={e0['openloop_mse_z0']:.5f} rand={e0['openloop_mse_random_noise']:.5f} | "
                f"noise std: arm={e0['noise_std_arm_rad']:.5f} rad, grip={e0['noise_std_grip']:.5f}, "
                f"maxdiff_z0={e0['noise_maxdiff_from_z0']:.5f}"
            )
        print()

    print("=== SIMULATOR DIAGNOSTIC ARMS (subset=20) ===")
    for d in sorted(ROOT.iterdir()):
        if not d.is_dir():
            continue
        mf = d / "manifest.json"
        if not mf.is_file():
            continue
        manifest = json.loads(mf.read_text())
        by_spec: dict[str, list[float]] = defaultdict(list)
        all_r: list[float] = []
        for item in manifest:
            lp = Path(item["log_path"])
            if not lp.is_file():
                continue
            m = re.search(r"success_rate:\s*([0-9.]+)", lp.read_text(errors="ignore"))
            if m:
                r = float(m.group(1))
                by_spec[item["spec"]].append(r)
                all_r.append(r)
        if not all_r:
            print(f"  {d.name:28s}:   0/{len(manifest)} cells")
            continue
        spec_str = "  ".join(f"{k}:{100 * sum(v) / len(v):5.1f}%" for k, v in by_spec.items())
        print(
            f"  {d.name:28s}: {len(all_r):3d}/{len(manifest):<3d} "
            f"mean={100 * sum(all_r) / len(all_r):6.2f}%  |  {spec_str}"
        )


if __name__ == "__main__":
    main()
