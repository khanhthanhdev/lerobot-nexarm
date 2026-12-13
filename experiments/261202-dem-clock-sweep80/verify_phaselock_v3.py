"""Reproducible verification & closed-loop benchmark for PhaseLock-DEM v3 (Direction 1).

Runs three quantitative checks directly on `lerobot_policy_dem` primitives, heads, `FastPhaseServo`,
and `PhaseLockRuntime`:
1. Analytical B-spline derivatives (`cubic_basis_and_deriv`), zero-ringing phase-coupled direct channels
   (`linear_basis`), and Gauss-Newton phase projection (`project_to_curve_phase`).
2. Wall-clock latency profiling of full-size Slow MeanFlow (`DinoV3ConvNeXt` + `new100m` head) vs
   `FastPhaseServo` (control-rate servo).
3. Controlled dynamic visual+proprio conveyor closed-loop rollout benchmark (`e0` vs `v2` vs `v3 PhaseLock`)
   across:
   - In-distribution constant speed (`v in [0.10, 0.40]` m/s, latency = 0),
   - Async slow-planner inference latency (`L = 2` and `L = 4` control steps),
   - Mid-episode belt speed changes (abruptly 2x faster or 0.45x slower mid-episode),
   - Mid-episode belt pauses (belt stops for 6 steps then resumes).

Usage:
    CUDA_VISIBLE_DEVICES="" .venv/bin/python experiments/261202-dem-clock-sweep80/verify_phaselock_v3.py
"""

from __future__ import annotations

import argparse
import math
import os
import time

import torch
import torch.nn as nn
from dem import DEM, DEMConfig as DEMModelConfig
from dem.head.meanflow import MeanFlowObjective
from lerobot_policy_dem.curve_clock import (
    cubic_basis,
    cubic_basis_and_deriv,
    demo_clock,
    eval_curve_at_phase,
    fit_matrix,
    linear_basis,
    project_to_curve_phase,
)
from lerobot_policy_dem.head_dem import CurveClockVelocityHead, GlobalCondMeanFlowHead
from lerobot_policy_dem.phase_servo import FastPhaseServo, PhaseLockRuntime

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(min(2, os.cpu_count() or 2))
CHUNK = 16
ACTION_DIM = 8
ARM_DIMS = list(range(7))
GRIPPER_DIM = 7
N_CTRL = 12
IMG_SIZE = 64
CHECK3_IMG_SIZE = 32
OBS_DELTAS = [0, 1, 3, 4, 7, 8]


def check_1_math_and_zero_ringing() -> None:
    """Verify analytical derivatives, zero-ringing linear gripper decoding, and phase projection."""
    print("\n=== CHECK 1: Analytical Derivative, Zero-Ringing Phase-Coupled Gripper & Phase Projection ===")
    torch.manual_seed(0)
    phi = torch.linspace(0.02, 0.98, 33, device=DEVICE, dtype=torch.float64)
    _, db = cubic_basis_and_deriv(phi, N_CTRL)
    h = 1e-5
    fd = (cubic_basis(phi + h, N_CTRL) - cubic_basis(phi - h, N_CTRL)) / (2 * h)
    deriv_err = (db - fd).abs().max().item()

    knots = torch.where(torch.arange(CHUNK, device=DEVICE) >= 7, 1.0, -1.0)[None, :, None].float()
    phases = torch.linspace(0.0, 1.0, 200, device=DEVICE)[None, :]
    lin_out = linear_basis(phases, CHUNK) @ knots
    lin_overshoot = max(0.0, float((lin_out.max() - 1.0).item()), float((-1.0 - lin_out.min()).item()))

    fit = fit_matrix(CHUNK, N_CTRL).to(DEVICE)
    cub_ctrl = fit @ knots
    cub_out = cubic_basis(phases, N_CTRL) @ cub_ctrl
    cub_overshoot = max(0.0, float((cub_out.max() - 1.0).item()), float((-1.0 - cub_out.min()).item()))

    s_grid = torch.linspace(0.0, 1.0, CHUNK, device=DEVICE)[None, :]
    freqs = torch.rand(32, 1, 7, device=DEVICE) * 1.5 + 0.5
    arm_samples = torch.sin(s_grid[..., None] * freqs * math.pi)
    ctrl = fit @ arm_samples
    alpha = torch.empty(32, device=DEVICE).uniform_(0.4, 1.0)
    s_true = alpha * torch.empty(32, device=DEVICE).uniform_(0.1, 0.9)
    act, _ = eval_curve_at_phase(ctrl, None, s_true, ARM_DIMS, [], ARM_DIMS, phase_direct=True)
    s_rec, dist = project_to_curve_phase(ctrl, act, alpha=alpha, tie_phase=s_true + 0.03, tie_weight=0.05)
    proj_err = (s_rec - s_true).abs().max().item()
    dist_err = dist.max().item()

    print(f"  cubic_basis_and_deriv max error vs FD: {deriv_err:.2e}")
    print(
        f"  Binary gripper max overshoot:          cubic={cub_overshoot:.4f} vs linear_basis={lin_overshoot:.4f}"
    )
    print(f"  project_to_curve_phase max |s-s*|:     {proj_err:.2e} (residual dist={dist_err:.2e})")


def check_2_latency_profiling(latency_iters: int) -> None:
    """Measure wall-clock latency of full Slow MeanFlow vs FastPhaseServo."""
    print(f"\n=== CHECK 2: Wall-Clock Latency ({DEVICE.type.upper()}, Slow Planner vs FastPhaseServo) ===")
    try:
        dem = (
            DEM(
                DEMModelConfig(
                    vision_pretrained=False,
                    language_pretrained=False,
                    image_size=224,
                    head_size="new100m",
                    num_cameras=2,
                    proprio_dim=9,
                    action_dim=ACTION_DIM,
                    chunk=CHUNK,
                )
            )
            .to(DEVICE)
            .eval()
        )
    except Exception as exc:
        print(f"  Skipping full DinoV3/NeoBERT profiling (offline/missing tokenizer): {exc}")
        return

    head = (
        CurveClockVelocityHead(
            dem.vision.embed_dim,
            dem.language.embed_dim,
            9,
            ACTION_DIM,
            CHUNK,
            dim=768,
            depth=8,
            heads=12,
            curve_ctrl_points=N_CTRL,
            curve_exclude_dims=[GRIPPER_DIM],
            curve_phase_direct=True,
            clock="obs",
            clock_knots=5,
            clock_horizon_min=0.25,
        )
        .to(DEVICE)
        .eval()
    )
    dem.head = head
    servo = (
        FastPhaseServo(
            head_dim=768,
            num_cameras=2,
            proprio_dim=9,
            action_dim=ACTION_DIM,
            curve_dims=head.curve_dims,
            exclude_dims=head.exclude_dims,
            inv_perm=head._inv_perm,
            chunk_size=CHUNK,
            curve_phase_direct=True,
            image_size=64,
            hidden_dim=256,
        )
        .to(DEVICE)
        .eval()
    )

    imgs = torch.rand(1, 2, 3, 224, 224, device=DEVICE)
    anc_ds = servo.visual_encoder.downsample(imgs)
    prev_ds = anc_ds.clone()
    prop = torch.randn(1, 9, device=DEVICE)
    lang_tok = torch.randn(1, 32, dem.language.embed_dim, device=DEVICE)
    lang_mask = torch.ones(1, 32, dtype=torch.bool, device=DEVICE)
    z0 = torch.randn(1, CHUNK, ACTION_DIM, device=DEVICE)
    zero, one = torch.zeros(1, device=DEVICE), torch.ones(1, device=DEVICE)

    def run_slow() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.inference_mode():
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                vis = dem.encode_vision(imgs)
            cond = dem.build_cond(vis, lang_tok, lang_mask, prop)
            cond["_ctx"] = head.build_ctx(cond)
            cond["_g"] = head.global_cond(cond)
            cond["_clock"] = head.predict_clock(cond)
            out = head.decode(z0, zero, one, cond)
            anc_lat = servo.encode_anchor(cond["_ctx"][0], cond["_g"])
            return out["ctrl"], out["direct_knots"], out["clock"], out["clock"][:, -1], anc_lat

    ctrl, direct, _, alpha, anc_lat = run_slow()
    prior = torch.tensor([0.25], device=DEVICE)
    nom_step = torch.tensor([0.05], device=DEVICE)

    def run_fast() -> torch.Tensor:
        with torch.inference_mode():
            cur_ds = servo.visual_encoder.downsample(imgs)
            s_k, _ = servo(
                prior,
                nom_step,
                cur_ds,
                anc_ds,
                prev_ds,
                prop,
                prop,
                prop,
                ctrl,
                alpha,
                anc_lat,
                direct_knots=direct,
            )
            act, _ = eval_curve_at_phase(
                ctrl, direct, s_k, head.curve_dims, head.exclude_dims, head._inv_perm, phase_direct=True
            )
            return act

    def time_fn(fn, warmup: int, iters: int) -> tuple[float, float, float]:
        for _ in range(warmup):
            fn()
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        times: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            times.append(1000.0 * (time.perf_counter() - t0))
        times.sort()
        return sum(times) / len(times), times[len(times) // 2], times[int(0.95 * len(times))]

    warmup_slow = min(15, max(2, latency_iters // 4))
    warmup_fast = min(30, max(3, latency_iters // 2))
    slow_mean, slow_p50, slow_p95 = time_fn(run_slow, warmup=warmup_slow, iters=latency_iters)
    fast_mean, fast_p50, fast_p95 = time_fn(run_fast, warmup=warmup_fast, iters=max(latency_iters, 15))
    amortized = (slow_p50 + 7.0 * fast_p50) / 8.0
    print(
        f"  Slow MeanFlow (DinoV3-B + new100m): mean={slow_mean:.2f} ms | p50={slow_p50:.2f} ms | p95={slow_p95:.2f} ms"
    )
    print(
        f"  FastPhaseServo (control step):      mean={fast_mean:.2f} ms | p50={fast_p50:.2f} ms | p95={fast_p95:.2f} ms"
    )
    print(
        f"  Speedup: {slow_p50 / max(fast_p50, 1e-6):.1f}x | Amortized step latency (8-step replan): {amortized:.2f} ms"
    )


def expert_pose(x_obj: torch.Tensor, y_lane: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth 7-DOF kinematic interception curve + binary grasp event at `x_obj >= 0.0`."""
    s = x_obj.clamp(-0.8, 0.4)
    arm = torch.stack(
        [
            s * 1.1 + 0.15 * torch.sin(math.pi * s),
            y_lane * 1.2 + 0.1 * torch.cos(math.pi * s),
            0.6 * (1.0 - torch.exp(-4.0 * (s.clamp_min(-0.4) + 0.4))) - 0.3,
            0.5 * s + 0.3 * y_lane,
            0.4 * torch.sin(2.0 * s + y_lane),
            0.35 * torch.cos(1.5 * s) - 0.2 * y_lane,
            0.4 * y_lane - 0.2 * s,
        ],
        dim=-1,
    )
    grip = torch.where(x_obj >= 0.0, 1.0, -1.0)[:, None]
    return arm, grip


def render_conveyor_frames(
    x_obj: torch.Tensor,
    y_lane: torch.Tensor,
    robot_arm: torch.Tensor,
    robot_grip: torch.Tensor,
    size: int = IMG_SIZE,
) -> torch.Tensor:
    """Render `[B, 1, 3, size, size]` RGB conveyor scenes showing object motion and robot end-effector."""
    batch = x_obj.shape[0]
    coords = torch.linspace(-1.0, 1.0, size, device=x_obj.device)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    gx = gx[None]
    gy = gy[None]

    img = torch.zeros(batch, 3, size, size, device=x_obj.device)
    img[:, 0] = 0.12
    img[:, 1] = 0.15
    img[:, 2] = 0.20
    grasp_line = torch.exp(-(gx.pow(2)) / (2.0 * 0.025**2))
    img[:, 1] = img[:, 1] + 0.35 * grasp_line

    d2_obj = (gx - x_obj[:, None, None]).pow(2) + (gy - y_lane[:, None, None]).pow(2)
    obj_blob = torch.exp(-d2_obj / (2.0 * 0.09**2))
    img[:, 0] = (img[:, 0] + 0.85 * obj_blob).clamp(0.0, 1.0)
    img[:, 1] = (img[:, 1] + 0.25 * obj_blob).clamp(0.0, 1.0)

    ee_x = (robot_arm[:, 0] / 1.1).clamp(-0.95, 0.95)
    ee_y = (robot_arm[:, 1] / 1.2).clamp(-0.95, 0.95)
    d2_ee = (gx - ee_x[:, None, None]).pow(2) + (gy - ee_y[:, None, None]).pow(2)
    ee_blob = torch.exp(-d2_ee / (2.0 * 0.06**2))
    closed = (robot_grip[:, 0] > 0.0)[:, None, None].float()
    img[:, 0] = (img[:, 0] + closed * 0.8 * ee_blob).clamp(0.0, 1.0)
    img[:, 1] = (img[:, 1] + 0.75 * ee_blob).clamp(0.0, 1.0)
    img[:, 2] = (img[:, 2] + (1.0 - closed) * 0.85 * ee_blob).clamp(0.0, 1.0)
    return img[:, None]


class TinyVisionBackbone(nn.Module):
    """Lightweight ConvNet producing 16 spatial vision tokens `[B, 16, 64]` from 64x64 frames."""

    def __init__(self, out_dim: int = 64) -> None:
        """Build the 3-layer ConvNet + 4x4 adaptive pool."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, out_dim, 3, stride=2, padding=1),
            nn.GroupNorm(8, out_dim),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        """Encode `[B, 1, 3, H, W]` frames into `[B, 16, out_dim]` tokens."""
        b = imgs.shape[0]
        feat = self.net(imgs[:, 0])
        return feat.flatten(2).transpose(1, 2).reshape(b, 16, -1)


def sample_conveyor_training_batch(
    batch: int,
    generator: torch.Generator,
    size: int = CHECK3_IMG_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate offline multi-frame observations at `OBS_DELTAS` and 16-step action chunks."""
    dt = 0.08
    speed = 0.10 + 0.30 * torch.rand(batch, device=DEVICE, generator=generator)
    y_lane = -0.45 + 0.90 * torch.rand(batch, device=DEVICE, generator=generator)
    x0 = -0.60 + 0.65 * torch.rand(batch, device=DEVICE, generator=generator)
    speed_enc = ((speed - 0.25) / 0.15)[:, None]

    t_steps = torch.arange(CHUNK + 1, device=DEVICE, dtype=torch.float32)[None, :]
    x_seq = x0[:, None] + speed[:, None] * dt * t_steps
    arm_seq, grip_seq = expert_pose(x_seq.reshape(-1), y_lane[:, None].expand(-1, CHUNK + 1).reshape(-1))
    arm_seq = arm_seq.reshape(batch, CHUNK + 1, 7)
    grip_seq = grip_seq.reshape(batch, CHUNK + 1, 1)
    full_seq = torch.cat([arm_seq, grip_seq], dim=-1)

    actions = full_seq[:, 1:]
    obs_imgs: list[torch.Tensor] = []
    obs_props: list[torch.Tensor] = []
    for d in OBS_DELTAS:
        img_d = render_conveyor_frames(x_seq[:, d], y_lane, arm_seq[:, d], grip_seq[:, d], size=size)
        prop_d = torch.cat([arm_seq[:, d], grip_seq[:, d], speed_enc], dim=-1)
        obs_imgs.append(img_d)
        obs_props.append(prop_d)
    images_seq = torch.stack(obs_imgs, dim=1)
    proprio_seq = torch.stack(obs_props, dim=1)
    lang = torch.zeros(batch, 4, 32, device=DEVICE)
    lang[:, :, 0] = 1.0
    return images_seq, proprio_seq, actions, lang


def check_3_closed_loop_conveyor_benchmark(
    steps_slow: int,
    steps_servo: int,
    batch_size: int,
    n_eps: int,
) -> None:
    """Train `e0`, `v2`, and `v3 PhaseLock` and evaluate closed-loop rollouts across 5 regimes."""
    print(
        f"\n=== CHECK 3: Closed-Loop Dynamic Conveyor Benchmark ({DEVICE.type.upper()}, "
        f"slow={steps_slow}, servo={steps_servo}, eps={n_eps}) ===",
        flush=True,
    )
    obj = MeanFlowObjective(ratio_r_eq_t=0.5, dispersive_weight=0.0)
    common = {"dim": 128, "depth": 3, "heads": 4}

    torch.manual_seed(11)
    vis_e0 = TinyVisionBackbone(64).to(DEVICE)
    head_e0 = GlobalCondMeanFlowHead(64, 32, 9, ACTION_DIM, CHUNK, **common).to(DEVICE)
    opt_e0 = torch.optim.AdamW(
        list(vis_e0.parameters()) + list(head_e0.parameters()), lr=1e-3, weight_decay=1e-4
    )
    sched_e0 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e0, T_max=steps_slow, eta_min=1e-4)
    gen = torch.Generator(device=DEVICE).manual_seed(101)
    vis_e0.train()
    head_e0.train()
    e0_mf = 0.0
    for _ in range(steps_slow):
        imgs_seq, prop_seq, act, lang = sample_conveyor_training_batch(batch_size, gen, size=CHECK3_IMG_SIZE)
        cond = {
            "vis_tokens": vis_e0(imgs_seq[:, 0]),
            "lang_tokens": lang,
            "lang_mask": torch.ones(batch_size, 4, dtype=torch.bool, device=DEVICE),
            "proprio": prop_seq[:, 0],
        }
        cond["_ctx"] = head_e0.build_ctx(cond)
        cond["_g"] = head_e0.global_cond(cond)
        loss, _ = obj.loss(head_e0, act, cond)
        opt_e0.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(vis_e0.parameters()) + list(head_e0.parameters()), 2.0)
        opt_e0.step()
        sched_e0.step()
        e0_mf = float(loss.item())

    torch.manual_seed(11)
    vis_v2 = TinyVisionBackbone(64).to(DEVICE)
    head_v2 = CurveClockVelocityHead(
        64,
        32,
        9,
        ACTION_DIM,
        CHUNK,
        curve_ctrl_points=N_CTRL,
        curve_exclude_dims=[GRIPPER_DIM],
        curve_phase_direct=True,
        clock="obs",
        clock_knots=5,
        clock_horizon_min=0.25,
        **common,
    ).to(DEVICE)
    opt_v2 = torch.optim.AdamW(
        list(vis_v2.parameters()) + list(head_v2.parameters()), lr=1e-3, weight_decay=1e-4
    )
    sched_v2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_v2, T_max=steps_slow, eta_min=1e-4)
    gen = torch.Generator(device=DEVICE).manual_seed(101)
    vis_v2.train()
    head_v2.train()
    v2_arm_mse = 0.0
    v2_grip_mse = 0.0
    arm_w = torch.tensor([1.0] * 7 + [0.0], device=DEVICE)
    for _ in range(steps_slow):
        imgs_seq, prop_seq, act, lang = sample_conveyor_training_batch(batch_size, gen, size=CHECK3_IMG_SIZE)
        cond = {
            "vis_tokens": vis_v2(imgs_seq[:, 0]),
            "lang_tokens": lang,
            "lang_mask": torch.ones(batch_size, 4, dtype=torch.bool, device=DEVICE),
            "proprio": prop_seq[:, 0],
        }
        cond["_ctx"] = head_v2.build_ctx(cond)
        cond["_g"] = head_v2.global_cond(cond)
        cond["_clock"] = head_v2.predict_clock(cond)
        loss, _ = obj.loss(head_v2, act, cond)
        noise = torch.randn_like(act)
        zero, one = torch.zeros(batch_size, device=DEVICE), torch.ones(batch_size, device=DEVICE)
        out = head_v2.decode(noise, zero, one, cond)
        t_clk = demo_clock(act, dim_weights=arm_w)
        n_clk = out["clock"] / out["clock"][:, -1:].clamp_min(1e-6)
        loss = (
            loss
            + 1.0 * (out["x"] - act).pow(2).mean()
            + 1.0 * (n_clk[:, 1:-1] - t_clk[:, 1:-1]).pow(2).mean()
        )
        opt_v2.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(vis_v2.parameters()) + list(head_v2.parameters()), 2.0)
        opt_v2.step()
        sched_v2.step()
        v2_arm_mse = float((out["x"][..., ARM_DIMS] - act[..., ARM_DIMS]).pow(2).mean().item())
        v2_grip_mse = float((out["x"][..., GRIPPER_DIM] - act[..., GRIPPER_DIM]).pow(2).mean().item())

    vis_v2.eval()
    head_v2.eval()
    for p in list(vis_v2.parameters()) + list(head_v2.parameters()):
        p.requires_grad_(False)
    servo = FastPhaseServo(
        head_dim=128,
        num_cameras=1,
        proprio_dim=9,
        action_dim=ACTION_DIM,
        curve_dims=head_v2.curve_dims,
        exclude_dims=head_v2.exclude_dims,
        inv_perm=head_v2._inv_perm,
        chunk_size=CHUNK,
        curve_phase_direct=True,
        image_size=CHECK3_IMG_SIZE,
        hidden_dim=256,
        max_correction=0.35,
    ).to(DEVICE)
    opt_sv = torch.optim.AdamW(servo.parameters(), lr=1e-3, weight_decay=1e-4)
    sched_sv = torch.optim.lr_scheduler.CosineAnnealingLR(opt_sv, T_max=steps_servo, eta_min=1e-4)
    gen_sv = torch.Generator(device=DEVICE).manual_seed(202)
    servo.train()
    sv_logs: dict[str, float] = {}
    for _ in range(steps_servo):
        imgs_seq, prop_seq, act, lang = sample_conveyor_training_batch(
            batch_size, gen_sv, size=CHECK3_IMG_SIZE
        )
        with torch.no_grad():
            cond = {
                "vis_tokens": vis_v2(imgs_seq[:, 0]),
                "lang_tokens": lang,
                "lang_mask": torch.ones(batch_size, 4, dtype=torch.bool, device=DEVICE),
                "proprio": prop_seq[:, 0],
            }
            cond["_ctx"] = head_v2.build_ctx(cond)
            cond["_g"] = head_v2.global_cond(cond)
            cond["_clock"] = head_v2.predict_clock(cond)
            noise = torch.randn_like(act)
            zero, one = torch.zeros(batch_size, device=DEVICE), torch.ones(batch_size, device=DEVICE)
            out = head_v2.decode(noise, zero, one, cond)
        anchor_latent = servo.encode_anchor(cond["_ctx"][0].detach(), cond["_g"].detach())
        s_loss, sv_logs = servo.compute_training_loss(
            obs_deltas=OBS_DELTAS,
            images_seq=imgs_seq,
            proprio_seq=prop_seq,
            obs_is_pad=None,
            target_actions=act,
            action_is_pad=None,
            ctrl_pred=out["ctrl"],
            direct_pred=out["direct_knots"],
            phi_nom_pred=out["clock"],
            anchor_latent=anchor_latent,
            fit_matrix=head_v2.fit,
            use_gt_mix=True,
        )
        opt_sv.zero_grad(set_to_none=True)
        s_loss.backward()
        torch.nn.utils.clip_grad_norm_(servo.parameters(), 2.0)
        opt_sv.step()
        sched_sv.step()

    print(
        f"  Convergence: e0_mf={e0_mf:.4f} | v2_arm_mse={v2_arm_mse:.4f} | v2_grip_mse={v2_grip_mse:.4f} | "
        f"servo_phase_l1={sv_logs.get('servo_phase_l1', 0.0):.4f} | "
        f"servo_replan_l1={sv_logs.get('servo_replan_l1', 0.0):.4f}",
        flush=True,
    )

    vis_e0.eval()
    head_e0.eval()
    servo.eval()

    def eval_regime(mode: str, latency: int = 0) -> dict[str, tuple[float, float]]:
        ep_gen = torch.Generator(device=DEVICE).manual_seed(777)
        dt = 0.08
        t_ep = 64
        lang = torch.zeros(1, 4, 32, device=DEVICE)
        lang[:, :, 0] = 1.0
        lang_mask = torch.ones(1, 4, dtype=torch.bool, device=DEVICE)

        v0_all = 0.12 + 0.26 * torch.rand(n_eps, device=DEVICE, generator=ep_gen)
        y_all = -0.42 + 0.84 * torch.rand(n_eps, device=DEVICE, generator=ep_gen)
        x0_all = -0.42 + 0.18 * torch.rand(n_eps, device=DEVICE, generator=ep_gen)

        results: dict[str, tuple[float, float]] = {}
        for policy_name in ("e0 (open-loop)", "v2 (open-loop)", "v3 (PhaseLock)"):
            successes = 0
            rmses: list[float] = []
            noise_gen = torch.Generator(device=DEVICE).manual_seed(555)
            for ep in range(n_eps):
                v0 = v0_all[ep]
                y_lane = y_all[ep : ep + 1]
                x_obj = x0_all[ep : ep + 1].clone()
                est_close = int(abs(float(x_obj.item())) / (float(v0.item()) * dt))
                t_perturb = max(4, est_close // 2 - 2)
                q_arm, q_grip = expert_pose(x_obj, y_lane)
                runtime = (
                    PhaseLockRuntime(
                        servo, replan_phase_ratio=0.50, replan_err_threshold=0.35, min_steps=2, max_steps=10
                    )
                    if policy_name == "v3 (PhaseLock)"
                    else None
                )

                chunk_queue: list[torch.Tensor] = []
                pending_chunk: tuple[int, torch.Tensor] | None = None
                ep_errs: list[float] = []
                closed_step: int | None = None
                closed_err = 999.0
                gt_close_step: int | None = None

                for t in range(t_ep):
                    if mode in ("id", "latency"):
                        v_cur = v0
                        v_told = v0
                    elif mode == "speed_shift":
                        shifted = t_perturb <= t < t_perturb + 14
                        v_cur = (v0 * 2.0 if v0 < 0.25 else v0 * 0.45) if shifted else v0
                        v_told = v0
                    elif mode == "pause":
                        v_cur = torch.zeros_like(v0) if t_perturb <= t < t_perturb + 6 else v0
                        v_told = v0
                    else:
                        raise ValueError(mode)

                    speed_enc = (v_told.reshape(1, 1) - 0.25) / 0.15
                    img = render_conveyor_frames(x_obj, y_lane, q_arm, q_grip, size=CHECK3_IMG_SIZE)
                    prop = torch.cat([q_arm, q_grip, speed_enc], dim=-1)

                    with torch.no_grad():
                        if policy_name == "v3 (PhaseLock)":
                            assert runtime is not None

                            def slow_plan(
                                img_cur: torch.Tensor = img,
                                prop_cur: torch.Tensor = prop,
                                ngen: torch.Generator = noise_gen,
                            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                                c = {
                                    "vis_tokens": vis_v2(img_cur),
                                    "lang_tokens": lang,
                                    "lang_mask": lang_mask,
                                    "proprio": prop_cur,
                                }
                                c["_ctx"] = head_v2.build_ctx(c)
                                c["_g"] = head_v2.global_cond(c)
                                c["_clock"] = head_v2.predict_clock(c)
                                out = head_v2.decode(
                                    torch.randn(1, CHUNK, ACTION_DIM, device=DEVICE, generator=ngen),
                                    torch.zeros(1, device=DEVICE),
                                    torch.ones(1, device=DEVICE),
                                    c,
                                )
                                anc_lat = servo.encode_anchor(c["_ctx"][0], c["_g"])
                                return (
                                    out["ctrl"],
                                    out["direct_knots"],
                                    out["clock"],
                                    out["clock"][:, -1],
                                    anc_lat,
                                )

                            act = runtime.step(img, prop, slow_plan, latency_steps=latency)[0]
                        else:
                            if pending_chunk is not None and t >= pending_chunk[0]:
                                chunk_queue = [
                                    pending_chunk[1][i] for i in range(latency, min(latency + 8, CHUNK))
                                ]
                                pending_chunk = None
                            if not chunk_queue and pending_chunk is None:
                                vis_net = vis_e0 if policy_name.startswith("e0") else vis_v2
                                head_net = head_e0 if policy_name.startswith("e0") else head_v2
                                c = {
                                    "vis_tokens": vis_net(img),
                                    "lang_tokens": lang,
                                    "lang_mask": lang_mask,
                                    "proprio": prop,
                                }
                                c["_ctx"] = head_net.build_ctx(c)
                                c["_g"] = head_net.global_cond(c)
                                if isinstance(head_net, CurveClockVelocityHead):
                                    c["_clock"] = head_net.predict_clock(c)
                                pred_c = obj.sample(
                                    head_net,
                                    c,
                                    CHUNK,
                                    ACTION_DIM,
                                    nfe=1,
                                    z0=torch.randn(1, CHUNK, ACTION_DIM, device=DEVICE, generator=noise_gen),
                                )[0]
                                if latency <= 0 or t == 0:
                                    chunk_queue = [pred_c[i] for i in range(8)]
                                else:
                                    pending_chunk = (t + latency, pred_c)
                            if chunk_queue:
                                act = chunk_queue.pop(0)
                            else:
                                act = torch.cat([q_arm[0], q_grip[0]], dim=-1)

                    x_obj = x_obj + v_cur * dt
                    gt_arm, gt_grip = expert_pose(x_obj, y_lane)
                    q_arm = act[:7][None]
                    q_grip = act[7:8][None]
                    arm_err = (q_arm[0] - gt_arm[0]).norm().item()
                    ep_errs.append(arm_err)
                    if gt_close_step is None and gt_grip[0, 0].item() > 0.0:
                        gt_close_step = t
                    if closed_step is None and q_grip[0, 0].item() > 0.0:
                        closed_step = t
                        closed_err = arm_err
                    if gt_close_step is not None and t >= gt_close_step + 8:
                        break

                timing_ok = (
                    gt_close_step is not None
                    and closed_step is not None
                    and abs(closed_step - gt_close_step) <= 2
                )
                if timing_ok and closed_err < 0.28:
                    successes += 1
                rmses.append(sum(ep_errs) / len(ep_errs))
            results[policy_name] = (100.0 * successes / n_eps, sum(rmses) / len(rmses))
        return results

    scenarios = [
        ("ID constant speed (L=0)", "id", 0),
        ("Async latency (L=2 = 100ms)", "latency", 2),
        ("Async latency (L=4 = 200ms)", "latency", 4),
        ("Mid-episode speed shift", "speed_shift", 0),
        ("Mid-episode belt pause (6 steps)", "pause", 0),
    ]
    header = (
        f"  {'Scenario':<34s} | {'e0 (open-loop)':>17s} | {'v2 (open-loop)':>17s} | {'v3 (PhaseLock)':>17s}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for label, mode, lat in scenarios:
        res = eval_regime(mode, latency=lat)
        s_e0, r_e0 = res["e0 (open-loop)"]
        s_v2, r_v2 = res["v2 (open-loop)"]
        s_v3, r_v3 = res["v3 (PhaseLock)"]
        print(
            f"  {label:<34s} | {s_e0:5.1f}% ({r_e0:.3f}) | {s_v2:5.1f}% ({r_v2:.3f}) | {s_v3:5.1f}% ({r_v3:.3f})",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    """Parse optional CLI overrides with fast CPU defaults and full CUDA defaults."""
    on_cuda = DEVICE.type == "cuda"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps-slow", type=int, default=900 if on_cuda else 320)
    parser.add_argument("--steps-servo", type=int, default=900 if on_cuda else 320)
    parser.add_argument("--batch-size", type=int, default=64 if on_cuda else 32)
    parser.add_argument("--latency-iters", type=int, default=80 if on_cuda else 6)
    parser.add_argument("--n-eps", type=int, default=40 if on_cuda else 30)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    check_1_math_and_zero_ringing()
    check_2_latency_profiling(args.latency_iters)
    check_3_closed_loop_conveyor_benchmark(args.steps_slow, args.steps_servo, args.batch_size, args.n_eps)
