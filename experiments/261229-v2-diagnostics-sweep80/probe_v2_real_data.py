#!/usr/bin/env python3
r"""Zero-train offline real-data diagnostics on Clock-DEM v2 and baseline DEM e0.

Directly tests the open scientific questions on real SWEEP-80 demonstrations:
  1. Real-data clock & horizon alpha audit (v2):
     - Correlation r(alpha, v) and Spearman rho(alpha, v) on real SWEEP-80 chunks.
     - Real KL(clock || uniform) overall and binned by belt speed.
     - Open-loop chunk MSE with learned clock vs CLOCK_OVERRIDE=uniform.
  2. Counterfactual speed-token sweep on identical (image, state, task) observations (v2):
     - Vary ONLY the speed token v in {0.10, 0.20, 0.30, 0.40} on the same real frame.
     - Measure how much `alpha`, `clock` shape, B-spline spatial curve `ctrl`, and decoded `x` change.
     - Directly tests whether v2 truly decouples path from time or mostly uses `v` to bend `ctrl`.
  3. Noise-sensitivity / stochasticity audit on BOTH v2 AND e0:
     - Draw K independent Gaussian noise samples vs z = 0 on identical real observations.
     - Compare across-noise std, max diff from z = 0, and open-loop MSE(z=0) vs MSE(z~N(0,I)).
     - Directly separates dataset unimodality (R) from action_mse mode collapse.

Usage:
    .venv/bin/python experiments/261229-v2-diagnostics-sweep80/probe_v2_real_data.py \\
        --v2-ckpt experiments/261216-dem-mot-sweep80/outputs/ckpt/v2_unclamped_mse_200000 \\
        --e0-ckpt experiments/261216-dem-mot-sweep80/outputs/e0_261202_200k \\
        --dataset-root /mnt/users/u25thanhtk/data/sweep80 \\
        --num-samples 512 --noise-draws 16 \\
        --out experiments/261229-v2-diagnostics-sweep80/outputs/real_data_probe.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE
from lerobot.utils.import_utils import register_third_party_plugins


def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(np.asarray(x, dtype=np.float64))).astype(np.float64)
    ry = np.argsort(np.argsort(np.asarray(y, dtype=np.float64))).astype(np.float64)
    return _pearson_r(rx, ry)


def _clock_kl_uniform(clock: torch.Tensor) -> torch.Tensor:
    """KL(p || uniform) for normalized clock `[B, H]`."""
    alpha = clock[:, -1:].clamp_min(1e-6)
    norm_clock = clock / alpha
    steps = norm_clock.diff(dim=-1).clamp_min(1e-12)
    return (steps * (steps * steps.shape[-1]).log()).sum(dim=-1)


def _load_policy(ckpt: str, device: str) -> tuple[Any, Any, Any]:
    cfg = PreTrainedConfig.from_pretrained(ckpt)
    pol = get_policy_class(cfg.type).from_pretrained(ckpt).to(device).eval()
    pre, post = make_pre_post_processors(
        policy_cfg=pol.config,
        pretrained_path=ckpt,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    # Remove single-sample AddBatchDimensionProcessorStep since we pass collated batches [B, ...].
    pre.steps = [s for s in pre.steps if type(s).__name__ != "AddBatchDimensionProcessorStep"]
    return pol, pre, post


def _collate_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    keys = samples[0].keys()
    for k in keys:
        vals = [s[k] for s in samples]
        if isinstance(vals[0], torch.Tensor):
            out[k] = torch.stack(vals, dim=0)
        else:
            out[k] = vals
    return out


def _build_cond_and_decode_v2(
    pol: Any,
    proc_batch: dict[str, Any],
    z: torch.Tensor,
    clock_override: str = "none",
) -> dict[str, torch.Tensor]:
    head = pol.model.head
    prev_ov = getattr(head, "clock_override", "none")
    head.clock_override = clock_override
    try:
        states = pol._states(proc_batch)
        vis_tokens = pol._vision_tokens(proc_batch)
        with torch.autocast(pol.model.device.type, enabled=False):
            cond = pol._prepare_cond(proc_batch, states, vis_tokens, use_recorded_history=False)
            b = states.shape[0]
            zero = torch.zeros(b, device=states.device, dtype=pol.model.compute_dtype)
            one = torch.ones(b, device=states.device, dtype=pol.model.compute_dtype)
            out = head.decode(z.to(pol.model.compute_dtype), zero, one, cond)
            out["x_unnorm"] = pol.model.action_norm.unnormalize(out["x"].float())
            return out
    finally:
        head.clock_override = prev_ov


def _sample_policy(pol: Any, proc_batch: dict[str, Any], z: torch.Tensor) -> torch.Tensor:
    states = pol._states(proc_batch)
    vis_tokens = pol._vision_tokens(proc_batch)
    with torch.autocast(pol.model.device.type, enabled=False):
        cond = pol._prepare_cond(proc_batch, states, vis_tokens, use_recorded_history=False)
        out = pol.model.objective.sample(
            pol.model.head,
            cond,
            pol.model.config.chunk,
            pol.model.config.action_dim,
            nfe=pol.config.num_inference_steps,
            z0=z,
        )
        return pol.model.action_norm.unnormalize(out.float())


def _unnorm_actions(post: Any, x_norm: torch.Tensor) -> torch.Tensor:
    return post(x_norm).cpu()


@torch.no_grad()
def main() -> None:
    """Run real-data clock, counterfactual speed, and noise-sensitivity probes on v2 and e0."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--v2-ckpt",
        default="experiments/261216-dem-mot-sweep80/outputs/ckpt/v2_unclamped_mse_200000",
    )
    parser.add_argument(
        "--e0-ckpt",
        default="experiments/261216-dem-mot-sweep80/outputs/e0_261202_200k",
    )
    parser.add_argument("--dataset-root", default="/mnt/users/u25thanhtk/data/sweep80")
    parser.add_argument("--num-samples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--noise-draws", type=int, default=16)
    parser.add_argument("--counterfactual-samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/261229-v2-diagnostics-sweep80/outputs/real_data_probe.json"),
    )
    args = parser.parse_args()

    register_third_party_plugins()
    print(f"Loading SWEEP-80 dataset from {args.dataset_root} (device={args.device})...", flush=True)
    ds = LeRobotDataset(
        repo_id="local/sweep80",
        root=args.dataset_root,
        delta_timestamps={"action": [i / 20.0 for i in range(16)]},
        video_backend="pyav",
    )
    rng = np.random.default_rng(args.seed)
    indices = sorted(rng.choice(len(ds), size=min(args.num_samples, len(ds)), replace=False).tolist())
    print(f"Decoding {len(indices)} stratified real frames...", flush=True)
    samples = [ds[i] for i in indices]

    # Collect raw ground-truth belt speeds and chunks.
    raw_speeds = np.array([float(s["belt_speed"].reshape(-1)[0].item()) for s in samples], dtype=np.float64)
    gt_actions = torch.stack([s[ACTION] for s in samples], dim=0).float()  # [N, 16, 8]

    results: dict[str, Any] = {
        "num_samples": len(samples),
        "noise_draws": args.noise_draws,
        "speed_min": float(raw_speeds.min()),
        "speed_max": float(raw_speeds.max()),
    }

    # --- Probe 1 & 2 & 3 on v2 ---
    print(f"Loading v2 checkpoint: {args.v2_ckpt}", flush=True)
    v2_pol, v2_pre, v2_post = _load_policy(args.v2_ckpt, args.device)

    alphas_list: list[np.ndarray] = []
    kls_list: list[np.ndarray] = []
    v2_zero_preds: list[torch.Tensor] = []
    v2_unif_preds: list[torch.Tensor] = []
    v2_rand_mse_list: list[float] = []
    v2_noise_std_arm: list[np.ndarray] = []
    v2_noise_std_grip: list[np.ndarray] = []
    v2_noise_maxdiff: list[np.ndarray] = []

    # Counterfactual accumulators (same obs, varying ONLY speed token v in {0.10, 0.20, 0.30, 0.40})
    cf_speeds = [0.10, 0.20, 0.30, 0.40]
    cf_alphas: dict[float, list[np.ndarray]] = {v: [] for v in cf_speeds}
    cf_kls: dict[float, list[np.ndarray]] = {v: [] for v in cf_speeds}
    cf_ctrl_010_vs_040: list[np.ndarray] = []
    cf_x_010_vs_040: list[np.ndarray] = []
    cf_x_010_vs_040_fixed_clock: list[np.ndarray] = []

    gen = torch.Generator(device=args.device).manual_seed(args.seed)
    n_cf_done = 0

    for start in range(0, len(samples), args.batch_size):
        batch_raw = _collate_samples(samples[start : start + args.batch_size])
        proc = v2_pre(batch_raw)
        b = proc[OBS_STATE].shape[0]
        gt_b = gt_actions[start : start + b]

        z_zero = torch.zeros(b, 16, 8, device=args.device)
        out_zero = _build_cond_and_decode_v2(v2_pol, proc, z_zero, clock_override="none")
        out_unif = _build_cond_and_decode_v2(v2_pol, proc, z_zero, clock_override="uniform")

        alphas_list.append(out_zero["clock"][:, -1].float().cpu().numpy())
        kls_list.append(_clock_kl_uniform(out_zero["clock"].float()).cpu().numpy())
        v2_zero_preds.append(_unnorm_actions(v2_post, out_zero["x_unnorm"]))
        v2_unif_preds.append(_unnorm_actions(v2_post, out_unif["x_unnorm"]))

        # Noise sensitivity (K draws on identical observations)
        draws = []
        for _ in range(args.noise_draws):
            z_rand = torch.randn(b, 16, 8, device=args.device, generator=gen)
            out_r = _build_cond_and_decode_v2(v2_pol, proc, z_rand, clock_override="none")
            draws.append(_unnorm_actions(v2_post, out_r["x_unnorm"]))
        draws_t = torch.stack(draws, dim=0)  # [K, B, 16, 8]
        v2_rand_mse_list.append(float((draws_t - gt_b[None]).pow(2).mean().item()))
        std_k = draws_t.std(dim=0)  # [B, 16, 8]
        v2_noise_std_arm.append(std_k[..., :7].mean(dim=(1, 2)).numpy())
        v2_noise_std_grip.append(std_k[..., 7].mean(dim=1).numpy())
        v2_noise_maxdiff.append((draws_t - v2_zero_preds[-1][None]).abs().amax(dim=(0, 2, 3)).numpy())

        # Counterfactual speed-token sweep on identical observations
        if n_cf_done < args.counterfactual_samples:
            cf_outs: dict[float, dict[str, torch.Tensor]] = {}
            for v_cf in cf_speeds:
                batch_cf = dict(batch_raw)
                v_enc = (v_cf - 0.25) / 0.15
                batch_cf[OBS_ENV_STATE] = torch.full((b, 1), v_enc, dtype=torch.float32)
                proc_cf = v2_pre(batch_cf)
                out_cf = _build_cond_and_decode_v2(v2_pol, proc_cf, z_zero, clock_override="none")
                cf_outs[v_cf] = out_cf
                cf_alphas[v_cf].append(out_cf["clock"][:, -1].float().cpu().numpy())
                cf_kls[v_cf].append(_clock_kl_uniform(out_cf["clock"].float()).cpu().numpy())

            ctrl_diff = (cf_outs[0.40]["ctrl"] - cf_outs[0.10]["ctrl"]).abs().mean(dim=(1, 2)).cpu().numpy()
            x_diff = (
                (
                    _unnorm_actions(v2_post, cf_outs[0.40]["x_unnorm"])
                    - _unnorm_actions(v2_post, cf_outs[0.10]["x_unnorm"])
                )
                .abs()
                .mean(dim=(1, 2))
                .numpy()
            )
            # Also decode ctrl(0.40) and ctrl(0.10) through UNIFORM clock to isolate pure spatial-curve change!
            batch_cf_010 = {
                **batch_raw,
                OBS_ENV_STATE: torch.full((b, 1), (0.10 - 0.25) / 0.15, dtype=torch.float32),
            }
            batch_cf_040 = {
                **batch_raw,
                OBS_ENV_STATE: torch.full((b, 1), (0.40 - 0.25) / 0.15, dtype=torch.float32),
            }
            u010 = _build_cond_and_decode_v2(v2_pol, v2_pre(batch_cf_010), z_zero, clock_override="uniform")
            u040 = _build_cond_and_decode_v2(v2_pol, v2_pre(batch_cf_040), z_zero, clock_override="uniform")
            x_diff_unif = (
                (_unnorm_actions(v2_post, u040["x_unnorm"]) - _unnorm_actions(v2_post, u010["x_unnorm"]))
                .abs()
                .mean(dim=(1, 2))
                .numpy()
            )
            cf_ctrl_010_vs_040.append(ctrl_diff)
            cf_x_010_vs_040.append(x_diff)
            cf_x_010_vs_040_fixed_clock.append(x_diff_unif)
            n_cf_done += b

    alphas = np.concatenate(alphas_list)
    kls = np.concatenate(kls_list)
    v2_zero_all = torch.cat(v2_zero_preds, dim=0)
    v2_unif_all = torch.cat(v2_unif_preds, dim=0)

    # Bin alpha & KL by speed quartiles
    bins = [(0.10, 0.175), (0.175, 0.25), (0.25, 0.325), (0.325, 0.401)]
    by_speed_bin = {}
    for lo, hi in bins:
        m = (raw_speeds >= lo) & (raw_speeds < hi)
        if m.any():
            by_speed_bin[f"{lo:.3f}-{hi:.3f}"] = {
                "n": int(m.sum()),
                "alpha_mean": float(alphas[m].mean()),
                "alpha_std": float(alphas[m].std()),
                "kl_mean": float(kls[m].mean()),
            }

    cf_alpha_means = {f"{v:.2f}": float(np.concatenate(cf_alphas[v]).mean()) for v in cf_speeds}
    cf_kl_means = {f"{v:.2f}": float(np.concatenate(cf_kls[v]).mean()) for v in cf_speeds}
    cf_v_vec = np.concatenate([np.full(len(np.concatenate(cf_alphas[v])), v) for v in cf_speeds])
    cf_a_vec = np.concatenate([np.concatenate(cf_alphas[v]) for v in cf_speeds])

    results["v2"] = {
        "real_alpha_mean": float(alphas.mean()),
        "real_alpha_std": float(alphas.std()),
        "real_alpha_min": float(alphas.min()),
        "real_alpha_max": float(alphas.max()),
        "real_r_alpha_v": _pearson_r(alphas, raw_speeds),
        "real_spearman_alpha_v": _spearman_rho(alphas, raw_speeds),
        "real_clock_kl_mean": float(kls.mean()),
        "real_clock_kl_p95": float(np.percentile(kls, 95)),
        "by_speed_bin": by_speed_bin,
        "openloop_mse_learned_clock_z0": float((v2_zero_all - gt_actions).pow(2).mean().item()),
        "openloop_mse_uniform_clock_z0": float((v2_unif_all - gt_actions).pow(2).mean().item()),
        "openloop_mse_random_noise": float(np.mean(v2_rand_mse_list)),
        "clock_override_l1_diff": float((v2_zero_all - v2_unif_all).abs().mean().item()),
        "noise_std_arm_rad": float(np.concatenate(v2_noise_std_arm).mean()),
        "noise_std_grip": float(np.concatenate(v2_noise_std_grip).mean()),
        "noise_maxdiff_from_z0": float(np.concatenate(v2_noise_maxdiff).mean()),
        "counterfactual": {
            "n_obs": int(n_cf_done),
            "alpha_mean_by_v": cf_alpha_means,
            "kl_mean_by_v": cf_kl_means,
            "counterfactual_r_alpha_v": _pearson_r(cf_a_vec, cf_v_vec),
            "delta_alpha_040_minus_010": cf_alpha_means["0.40"] - cf_alpha_means["0.10"],
            "ctrl_l1_040_vs_010_norm": float(np.concatenate(cf_ctrl_010_vs_040).mean()),
            "x_l1_040_vs_010_raw": float(np.concatenate(cf_x_010_vs_040).mean()),
            "x_l1_040_vs_010_uniform_clock_raw": float(np.concatenate(cf_x_010_vs_040_fixed_clock).mean()),
        },
    }

    del v2_pol
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    # --- Noise-sensitivity comparison on e0 (plain velocity MeanFlow, no action_mse) ---
    if args.e0_ckpt and Path(args.e0_ckpt).is_dir():
        print(f"Loading e0 checkpoint: {args.e0_ckpt}", flush=True)
        e0_pol, e0_pre, e0_post = _load_policy(args.e0_ckpt, args.device)
        e0_zero_preds: list[torch.Tensor] = []
        e0_rand_mse_list: list[float] = []
        e0_noise_std_arm: list[np.ndarray] = []
        e0_noise_std_grip: list[np.ndarray] = []
        e0_noise_maxdiff: list[np.ndarray] = []

        gen_e0 = torch.Generator(device=args.device).manual_seed(args.seed)
        for start in range(0, len(samples), args.batch_size):
            batch_raw = _collate_samples(samples[start : start + args.batch_size])
            proc = e0_pre(batch_raw)
            b = proc[OBS_STATE].shape[0]
            gt_b = gt_actions[start : start + b]

            z_zero = torch.zeros(b, 16, 8, device=args.device)
            x_zero = _unnorm_actions(e0_post, _sample_policy(e0_pol, proc, z_zero))
            e0_zero_preds.append(x_zero)

            draws = []
            for _ in range(args.noise_draws):
                z_rand = torch.randn(b, 16, 8, device=args.device, generator=gen_e0)
                draws.append(_unnorm_actions(e0_post, _sample_policy(e0_pol, proc, z_rand)))
            draws_t = torch.stack(draws, dim=0)
            e0_rand_mse_list.append(float((draws_t - gt_b[None]).pow(2).mean().item()))
            std_k = draws_t.std(dim=0)
            e0_noise_std_arm.append(std_k[..., :7].mean(dim=(1, 2)).numpy())
            e0_noise_std_grip.append(std_k[..., 7].mean(dim=1).numpy())
            e0_noise_maxdiff.append((draws_t - x_zero[None]).abs().amax(dim=(0, 2, 3)).numpy())

        e0_zero_all = torch.cat(e0_zero_preds, dim=0)
        results["e0"] = {
            "openloop_mse_z0": float((e0_zero_all - gt_actions).pow(2).mean().item()),
            "openloop_mse_random_noise": float(np.mean(e0_rand_mse_list)),
            "noise_std_arm_rad": float(np.concatenate(e0_noise_std_arm).mean()),
            "noise_std_grip": float(np.concatenate(e0_noise_std_grip).mean()),
            "noise_maxdiff_from_z0": float(np.concatenate(e0_noise_maxdiff).mean()),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print("\n=== REAL-DATA PROBE SUMMARY ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)
    print(f"\nSaved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
