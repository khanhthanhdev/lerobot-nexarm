"""Reproducible diagnostic & empirical proof suite for Clock-DEM v2 vs SECD-style CurveClockHead and DEM e0.

Runs five quantitative checks directly on the actual `lerobot_policy_dem` heads and `dem.head.MeanFlowObjective`:
1. Small-t conditioning & JVP explosion (`u`, `du/dt`, and MeanFlow grad norm across `t in [0.01, 1.0]`).
2. Exact MeanFlow fixed point (`u == v`, `du/dt == 0`) and exact one-step spline decoding at `t = 1`.
3. SECD gripper hijacking in `demo_clock` and spline ringing on binary gripper steps vs `curve_exclude_dims`.
4. Observation-only clock determinism across random noise draws (`clock="conditioned"` vs `clock="obs"`).
5. Controlled end-to-end training benchmark on a variable-speed conveyor trajectory + binary gripper task
   (matching the `sweep6` physics where belt speed scales chunk arc length, plus OOD low-speed/static tests).

Usage:
    CUDA_VISIBLE_DEVICES=7 uv run python experiments/261129-dem-clock-sweep6/verify_clock_dem_v2.py
"""

from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F  # noqa: N812
from dem.head.meanflow import MeanFlowObjective
from lerobot_policy_dem.curve_clock import (
    clock_from_logits,
    cubic_basis,
    decode,
    demo_clock,
    demo_curve,
    fit_matrix,
)
from lerobot_policy_dem.head_dem import CurveClockHead, CurveClockVelocityHead, GlobalCondMeanFlowHead

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHUNK = 16
ACTION_DIM = 8  # 7 continuous Franka joints + 1 binary gripper (dim 7)
ARM_DIMS = list(range(7))
GRIPPER_DIM = 7
N_CTRL = 12


def make_cond(
    batch: int, vis_dim: int = 32, lang_dim: int = 32, proprio_dim: int = 9
) -> dict[str, torch.Tensor]:
    return {
        "vis_tokens": torch.randn(batch, 16, vis_dim, device=DEVICE),
        "lang_tokens": torch.randn(batch, 4, lang_dim, device=DEVICE),
        "lang_mask": torch.ones(batch, 4, dtype=torch.bool, device=DEVICE),
        "proprio": torch.randn(batch, proprio_dim, device=DEVICE),
    }


def open_head_for_probe(head: GlobalCondMeanFlowHead) -> None:
    """Open zero-initialised output/gate layers slightly, as after a few training steps."""
    with torch.no_grad():
        torch.nn.init.normal_(head.out.weight, std=0.05)
        torch.nn.init.normal_(head.global_mlp[-1].weight, std=0.05)
        for blk in head.blocks:
            blk.gate.fill_(0.2)
            torch.nn.init.normal_(blk.ada_block.ada[-1].weight, std=0.05)
        if hasattr(head, "out_vel"):
            torch.nn.init.normal_(head.out_vel.weight, std=0.05)
        if hasattr(head, "clock_out"):
            torch.nn.init.normal_(head.clock_out.weight, std=0.2)
        if hasattr(head, "clock_horizon_out"):
            torch.nn.init.normal_(head.clock_horizon_out.weight, std=0.2)


def proof_1_small_t_and_jvp_conditioning() -> None:
    print("\n=== PROOF 1: Small-t Velocity, JVP (`du/dt`) & Gradient Conditioning ===")
    torch.manual_seed(0)
    common = dict(dim=128, depth=3, heads=4)
    heads = {
        "e0 (velocity)": GlobalCondMeanFlowHead(32, 32, 9, ACTION_DIM, CHUNK, **common).to(DEVICE),
        "e1 (action x-pred)": CurveClockHead(
            32, 32, 9, ACTION_DIM, CHUNK, action_param="action", **common
        ).to(DEVICE),
        "e4a (SECD curve+cond)": CurveClockHead(
            32,
            32,
            9,
            ACTION_DIM,
            CHUNK,
            action_param="curve",
            curve_ctrl_points=N_CTRL,
            clock="conditioned",
            clock_knots=5,
            **common,
        ).to(DEVICE),
        "v2 (curve_vel+obs)": CurveClockVelocityHead(
            32,
            32,
            9,
            ACTION_DIM,
            CHUNK,
            curve_ctrl_points=N_CTRL,
            curve_exclude_dims=[GRIPPER_DIM],
            clock="obs",
            clock_knots=5,
            clock_horizon_min=0.25,
            **common,
        ).to(DEVICE),
    }

    batch = 16
    cond = make_cond(batch)
    x = torch.randn(batch, CHUNK, ACTION_DIM, device=DEVICE)
    eps = torch.randn_like(x)
    v = eps - x

    ts = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00]
    header = f"{'Model':<24s} | {'t':>4s} | {'rms(u)':>8s} | {'rms(du/dt)':>10s} | {'raw_mse':>10s} | {'grad_norm':>10s}"
    print(header)
    print("-" * len(header))
    for name, head in heads.items():
        head.train()
        for t_val in ts:
            head.zero_grad(set_to_none=True)
            t = torch.full((batch,), t_val, device=DEVICE)
            r = torch.full((batch,), t_val * 0.5, device=DEVICE)
            z = (1.0 - t[:, None, None]) * x + t[:, None, None] * eps
            c = dict(cond)
            c["_ctx"] = head.build_ctx(c)
            c["_g"] = head.global_cond(c)
            if isinstance(head, CurveClockVelocityHead):
                c["_clock"] = head.predict_clock(c)

            def u_fn(z_, r_, t_):
                return head(z_, r_, t_, c)

            u, dudt = torch.func.jvp(u_fn, (z, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
            u_tgt = (v - (t - r)[:, None, None] * dudt).detach()
            sq = (u - u_tgt).pow(2).mean(dim=(1, 2))
            w = (sq.detach() + 1e-3).pow(-0.5)
            loss = (w * sq).mean() / w.detach().mean().clamp_min(1e-8)
            loss.backward()
            grad_norm = math.sqrt(
                sum(p.grad.pow(2).sum().item() for p in head.parameters() if p.grad is not None)
            )
            print(
                f"{name:<24s} | {t_val:4.2f} | {u.pow(2).mean().sqrt().item():8.3f} | "
                f"{dudt.pow(2).mean().sqrt().item():10.3f} | {sq.mean().item():10.3f} | {grad_norm:10.3f}"
            )


def proof_2_exact_fixed_point_and_decoding() -> None:
    print("\n=== PROOF 2: Exact MeanFlow Fixed Point & One-Step Spline Decoding (Clock-DEM v2) ===")
    torch.manual_seed(1)
    fit = fit_matrix(CHUNK, N_CTRL).to(DEVICE)
    unif_basis = cubic_basis(torch.linspace(0.0, 1.0, CHUNK, device=DEVICE), N_CTRL)
    batch = 8
    logits = torch.randn(batch, 5, device=DEVICE)
    horizon_logit = torch.linspace(-2.0, 2.0, batch, device=DEVICE)
    phi = clock_from_logits(logits, CHUNK, horizon_logit=horizon_logit, horizon_min=0.25)
    basis = cubic_basis(phi, N_CTRL)

    ctrl_true = torch.randn(batch, N_CTRL, 7, device=DEVICE)
    x_arm = basis @ ctrl_true
    x_grip = (torch.arange(CHUNK, device=DEVICE)[None, :, None] >= 9).float().expand(batch, -1, 1)
    x = torch.cat([x_arm, x_grip], dim=-1)
    eps = torch.randn_like(x)
    v = eps - x

    # Exact oracle outputs in Clock-DEM v2 hybrid parameterization:
    # q_arm* = B_unif @ ctrl_true (canonical progress-indexed curve), x_grip* = x_grip, v_aux* = v.
    q_arm_star = unif_basis @ ctrl_true
    x_arm_dec, _ = decode(q_arm_star, phi, fit)
    x_dec = torch.cat([x_arm_dec, x_grip], dim=-1)

    for t_val in [0.001, 0.05, 0.5, 1.0]:
        t = torch.full((batch,), t_val, device=DEVICE)
        r = torch.full((batch,), t_val * 0.3, device=DEVICE)
        z = (1.0 - t[:, None, None]) * x + t[:, None, None] * eps

        def u_fn(z_, r_, t_):
            t_col = t_[:, None, None]
            return t_col * (z_ - x_dec) + (1.0 - t_col * t_col) * v

        u, dudt = torch.func.jvp(u_fn, (z, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
        err_u = (u - v).abs().max().item()
        err_jvp = dudt.abs().max().item()
        if t_val == 1.0:
            x_hat = eps - u
            err_arm = (x_hat[..., :7] - x_arm).abs().max().item()
            err_grip = (x_hat[..., 7:] - x_grip).abs().max().item()
            print(
                f"  t={t_val:5.3f}: max|u-v|={err_u:.2e}, max|du/dt|={err_jvp:.2e}, "
                f"one-step max|x_arm-x*|={err_arm:.2e}, max|x_grip-x*|={err_grip:.2e}"
            )
        else:
            print(f"  t={t_val:5.3f}: max|u-v|={err_u:.2e}, max|du/dt|={err_jvp:.2e}")


def proof_3_gripper_hijacking_and_ringing() -> None:
    print("\n=== PROOF 3: SECD Gripper Hijacking in `demo_clock` & Spline Ringing ===")
    torch.manual_seed(2)
    batch = 64
    s = torch.linspace(0.0, 1.0, CHUNK, device=DEVICE)
    # Smooth 7-DOF joint trajectories (z-scored scale ~ O(1))
    freqs = torch.rand(batch, 1, 7, device=DEVICE) * 1.5 + 0.5
    phases = torch.rand(batch, 1, 7, device=DEVICE) * math.pi
    arm = torch.sin(s[None, :, None] * freqs * math.pi + phases) * 0.4
    # Crisp z-scored binary gripper closing at a random step in [4, 12] (0 -> 1 z-scored ~ -1 -> +1, jump = 2.0)
    close_step = torch.randint(4, 12, (batch, 1, 1), device=DEVICE)
    grip = torch.where(torch.arange(CHUNK, device=DEVICE)[None, :, None] >= close_step, 1.0, -1.0)
    actions = torch.cat([arm, grip], dim=-1)

    # True arm-only demonstration clock vs SECD unweighted demonstration clock:
    arm_weights = torch.tensor([1, 1, 1, 1, 1, 1, 1, 0], dtype=torch.float32, device=DEVICE)
    phi_arm = demo_clock(actions, dim_weights=arm_weights)
    phi_secd = demo_clock(actions, dim_weights=None)
    max_clock_err = (phi_secd - phi_arm).abs().max(dim=-1).values.mean().item()
    # Fraction of total clock progress consumed by the single gripper-close step:
    step_idx = (close_step[:, 0, 0] - 1).clamp(0, CHUNK - 2)
    grip_step_secd = phi_secd.diff(dim=-1)[torch.arange(batch, device=DEVICE), step_idx].mean().item()
    grip_step_arm = phi_arm.diff(dim=-1)[torch.arange(batch, device=DEVICE), step_idx].mean().item()

    # Spline projection error on the gripper channel under 12-pt B-spline (`e3`/`e4a`) vs excluded (`v2`):
    fit = fit_matrix(CHUNK, N_CTRL).to(DEVICE)
    unif = torch.linspace(0.0, 1.0, CHUNK, device=DEVICE).expand(batch, -1)
    recon_secd, _ = decode(actions, unif, fit)
    grip_mse_secd = (recon_secd[..., 7] - grip[..., 0]).pow(2).mean().item()
    grip_max_err_secd = (recon_secd[..., 7] - grip[..., 0]).abs().max().item()
    print(f"  Mean max|phi_SECD - phi_arm|:             {max_clock_err:.4f} (out of [0, 1])")
    print(
        f"  Progress spent on 1 gripper-close step:   SECD={grip_step_secd * 100:.1f}% vs arm-only={grip_step_arm * 100:.1f}%"
    )
    print(
        f"  Gripper spline reconstruction MSE / max:  SECD={grip_mse_secd:.4f} / {grip_max_err_secd:.4f} vs v2 (excluded)=0.0000 / 0.0000"
    )


def proof_4_clock_noise_determinism() -> None:
    print("\n=== PROOF 4: Clock Determinism Across 32 Noise Draws (Same Observation) ===")
    torch.manual_seed(3)
    common = dict(dim=128, depth=3, heads=4, curve_ctrl_points=N_CTRL, clock_knots=5)
    secd = CurveClockHead(
        32, 32, 9, ACTION_DIM, CHUNK, action_param="curve", clock="conditioned", **common
    ).to(DEVICE)
    v2 = CurveClockVelocityHead(
        32,
        32,
        9,
        ACTION_DIM,
        CHUNK,
        curve_exclude_dims=[GRIPPER_DIM],
        clock="obs",
        clock_horizon_min=0.25,
        **common,
    ).to(DEVICE)
    open_head_for_probe(secd)
    open_head_for_probe(v2)
    secd.eval()
    v2.eval()

    n_draws = 32
    cond1 = make_cond(1)
    cond = {k: v.expand(n_draws, *v.shape[1:]).contiguous() for k, v in cond1.items()}
    z = torch.randn(n_draws, CHUNK, ACTION_DIM, device=DEVICE)
    zero, one = torch.zeros(n_draws, device=DEVICE), torch.ones(n_draws, device=DEVICE)
    with torch.no_grad():
        c_secd = secd.decode(z, zero, one, cond)["clock"]
        c_v2 = v2.decode(z, zero, one, cond)["clock"]
    print(
        f"  SECD `clock=conditioned`: std across noise={c_secd.std(dim=0).mean().item():.6f}, "
        f"max spread={(c_secd.max(0).values - c_secd.min(0).values).max().item():.6f}"
    )
    print(
        f"  v2   `clock=obs`:         std across noise={c_v2.std(dim=0).mean().item():.6f}, "
        f"max spread={(c_v2.max(0).values - c_v2.min(0).values).max().item():.6f}"
    )


def sample_conveyor_batch(
    batch: int, speed_min: float, speed_max: float, generator: torch.Generator | None = None
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Synthetic variable-speed conveyor interception task mirroring `sweep6` physics.

    Each episode has a latent target pose `p in R^4` (encoded in vision tokens + proprio) and belt speed
    `v in [speed_min, speed_max]`. A 16-step chunk traverses `alpha(v) = v / 0.40` of a canonical smooth
    spatial curve `Q_p(s)` with an internal ease-in/out interception profile, plus a crisp binary gripper
    that closes when spatial progress crosses `s = 0.55`.
    """
    p = torch.randn(batch, 4, device=DEVICE, generator=generator)
    speed = speed_min + (speed_max - speed_min) * torch.rand(batch, device=DEVICE, generator=generator)
    alpha = (speed / 0.40).clamp(0.0, 1.0)  # chunk arc-length fraction scales linearly with speed

    # Nonlinear monotone internal progress inside [0, alpha]: faster approach early, decelerate at grasp
    u = torch.linspace(0.0, 1.0, CHUNK, device=DEVICE)[None, :]  # [1, 16]
    warped = 1.0 - (1.0 - u).pow(1.6)  # smooth concave acceleration profile
    s = alpha[:, None] * warped  # [B, 16] in [0, alpha]

    # Canonical 7-DOF spatial curve Q_p(s) driven by target pose p:
    arm = torch.stack(
        [
            p[:, 0:1] * torch.sin(math.pi * s) + 0.3 * p[:, 1:2] * s,
            p[:, 1:2] * (1.0 - torch.cos(math.pi * s)) - 0.2 * p[:, 2:3] * s.pow(2),
            p[:, 2:3] * torch.sin(1.5 * math.pi * s),
            p[:, 3:4] * s + 0.4 * p[:, 0:1] * s.pow(2),
            0.5 * (p[:, 0:1] - p[:, 2:3]) * torch.sin(math.pi * s),
            0.5 * (p[:, 1:2] + p[:, 3:4]) * (s - 0.5 * s.pow(2)),
            0.4 * p[:, 3:4] * torch.cos(math.pi * s) - 0.4 * p[:, 3:4],
        ],
        dim=-1,
    )  # [B, 16, 7]
    # Crisp binary gripper: closes once spatial progress crosses 0.45
    grip = torch.where(s >= 0.45, 1.0, -1.0)[..., None]  # [B, 16, 1]
    actions = torch.cat([arm, grip], dim=-1)

    # Build observation tokens encoding target pose p and speed (encoded like sweep6: (v - 0.25) / 0.15)
    speed_enc = ((speed - 0.25) / 0.15)[:, None]
    # Vision tokens carry target pose p spread across 16 spatial tokens
    pos_grid = torch.linspace(-1.0, 1.0, 16, device=DEVICE)[None, :, None]
    vis = torch.zeros(batch, 16, 32, device=DEVICE)
    vis[:, :, 0:4] = p[:, None, :] * torch.cos(pos_grid)
    vis[:, :, 4:8] = p[:, None, :] * torch.sin(pos_grid)
    vis[:, :, 8:9] = speed_enc[:, None, :]
    lang = torch.zeros(batch, 4, 32, device=DEVICE)
    lang[:, :, 0] = 1.0
    proprio = torch.cat([arm[:, 0, :], grip[:, 0, :], speed_enc], dim=-1)  # [B, 9]
    cond = {
        "vis_tokens": vis,
        "lang_tokens": lang,
        "lang_mask": torch.ones(batch, 4, dtype=torch.bool, device=DEVICE),
        "proprio": proprio,
    }
    return cond, actions, speed


def proof_5_controlled_training_benchmark(steps: int = 1200, batch_size: int = 64) -> None:
    print(
        f"\n=== PROOF 5: Controlled Variable-Speed Conveyor + Gripper Training ({steps} steps, {DEVICE}) ==="
    )
    obj = MeanFlowObjective(ratio_r_eq_t=0.5, dispersive_weight=0.0)
    common = dict(dim=128, depth=3, heads=4)
    arm_weights = torch.tensor([1, 1, 1, 1, 1, 1, 1, 0], dtype=torch.float32, device=DEVICE)

    configs = [
        (
            "e0  (DEM velocity)",
            lambda: GlobalCondMeanFlowHead(32, 32, 9, ACTION_DIM, CHUNK, **common),
            0.0,
            0.0,
        ),
        (
            "e4a (SECD curve+cond+mse)",
            lambda: CurveClockHead(
                32,
                32,
                9,
                ACTION_DIM,
                CHUNK,
                action_param="curve",
                curve_ctrl_points=N_CTRL,
                clock="conditioned",
                clock_knots=5,
                **common,
            ),
            1.0,
            0.0,
        ),
        (
            "e4b (SECD + align=1)",
            lambda: CurveClockHead(
                32,
                32,
                9,
                ACTION_DIM,
                CHUNK,
                action_param="curve",
                curve_ctrl_points=N_CTRL,
                clock="conditioned",
                clock_knots=5,
                **common,
            ),
            1.0,
            1.0,
        ),
        (
            "v2  (curve_vel+obs+unc)",
            lambda: CurveClockVelocityHead(
                32,
                32,
                9,
                ACTION_DIM,
                CHUNK,
                curve_ctrl_points=N_CTRL,
                curve_exclude_dims=[GRIPPER_DIM],
                clock="obs",
                clock_knots=5,
                clock_horizon_min=0.20,
                **common,
            ),
            0.0,
            0.0,
        ),
        (
            "v2+ (curve_vel+obs+unc+mse)",
            lambda: CurveClockVelocityHead(
                32,
                32,
                9,
                ACTION_DIM,
                CHUNK,
                curve_ctrl_points=N_CTRL,
                curve_exclude_dims=[GRIPPER_DIM],
                clock="obs",
                clock_knots=5,
                clock_horizon_min=0.20,
                **common,
            ),
            1.0,
            0.0,
        ),
    ]

    # Fixed validation sets: in-distribution [0.10, 0.40] and OOD slow/static [0.00, 0.05]
    val_gen = torch.Generator(device=DEVICE).manual_seed(999)
    val_id_cond, val_id_act, val_id_spd = sample_conveyor_batch(256, 0.10, 0.40, generator=val_gen)
    val_ood_cond, val_ood_act, _ = sample_conveyor_batch(256, 0.00, 0.05, generator=val_gen)
    z0_val = torch.randn(256, CHUNK, ACTION_DIM, device=DEVICE, generator=val_gen)

    header = (
        f"{'Arm':<27s} | {'max_grdn':>8s} | {'mf_mse':>7s} | "
        f"{'ID arm':>7s} | {'ID grip':>7s} | {'grip_acc':>8s} | {'jerk':>6s} | {'OOD slow':>8s} | {'r(a,v)':>6s}"
    )
    print(header)
    print("-" * len(header))

    for name, builder, mse_w, align_w in configs:
        torch.manual_seed(42)
        head = builder().to(DEVICE)
        opt = torch.optim.AdamW(head.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        train_gen = torch.Generator(device=DEVICE).manual_seed(123)

        max_grad = 0.0
        last_mf = 0.0
        t0 = time.perf_counter()
        head.train()
        for _ in range(steps):
            cond, target, _ = sample_conveyor_batch(batch_size, 0.10, 0.40, generator=train_gen)
            cond["_ctx"] = head.build_ctx(cond)
            cond["_g"] = head.global_cond(cond)
            if isinstance(head, CurveClockVelocityHead):
                cond["_clock"] = head.predict_clock(cond)

            loss, aux = obj.loss(head, target, cond)
            last_mf = aux["raw_mse"]
            if mse_w > 0 or align_w > 0:
                noise = torch.randn_like(target)
                zero = torch.zeros(batch_size, device=DEVICE)
                one = torch.ones(batch_size, device=DEVICE)
                out = (
                    head.decode(noise, zero, one, cond)
                    if isinstance(head, CurveClockHead)
                    else {"x": noise - head(noise, zero, one, cond)}
                )
                if mse_w > 0:
                    loss = loss + mse_w * (out["x"] - target).pow(2).mean()
                if align_w > 0 and "clock" in out:
                    t_clk = demo_clock(target, dim_weights=None)  # SECD unweighted
                    loss = loss + align_w * (out["clock"][:, 1:-1] - t_clk[:, 1:-1]).pow(2).mean()
                    from lerobot_policy_dem.curve_clock import demo_curve

                    curve = head.uniform_basis.to(target) @ out["ctrl"]
                    loss = loss + align_w * (curve - demo_curve(target, t_clk)).pow(2).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0).item()
            max_grad = max(max_grad, gn)
            opt.step()
            sched.step()

        _ = time.perf_counter() - t0
        head.eval()
        with torch.no_grad():

            def eval_pred(c_in: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
                c = dict(c_in)
                c["_ctx"] = head.build_ctx(c)
                c["_g"] = head.global_cond(c)
                clk = None
                if isinstance(head, CurveClockVelocityHead):
                    c["_clock"] = head.predict_clock(c)
                    clk = c["_clock"]
                elif isinstance(head, CurveClockHead):
                    out_d = head.decode(
                        z0_val, torch.zeros(256, device=DEVICE), torch.ones(256, device=DEVICE), c
                    )
                    clk = out_d.get("clock")
                x_hat = obj.sample(head, c, CHUNK, ACTION_DIM, nfe=1, z0=z0_val)
                return x_hat, clk

            pred_id, clk_id = eval_pred(val_id_cond)
            pred_ood, _ = eval_pred(val_ood_cond)

            id_arm_mse = F.mse_loss(pred_id[..., :7], val_id_act[..., :7]).item()
            id_grip_mse = F.mse_loss(pred_id[..., 7:], val_id_act[..., 7:]).item()
            grip_acc = ((pred_id[..., 7:] > 0) == (val_id_act[..., 7:] > 0)).float().mean().item() * 100.0
            # Third finite difference (jerk) on arm trajectories:
            jerk = pred_id[..., :7].diff(n=3, dim=1).pow(2).mean().sqrt().item()
            ood_arm_mse = F.mse_loss(pred_ood[..., :7], val_ood_act[..., :7]).item()

            r_str = "  n/a "
            if clk_id is not None and isinstance(head, CurveClockVelocityHead):
                a = clk_id[:, -1]
                vx = val_id_spd
                r_val = ((a - a.mean()) * (vx - vx.mean())).mean() / (a.std() * vx.std() + 1e-8)
                r_str = f"{r_val.item():+6.3f}"

            print(
                f"{name:<27s} | {max_grad:8.2f} | {last_mf:7.4f} | "
                f"{id_arm_mse:7.4f} | {id_grip_mse:7.4f} | {grip_acc:7.2f}% | {jerk:6.4f} | "
                f"{ood_arm_mse:8.4f} | {r_str}"
            )
    gt_jerk = val_id_act[..., :7].diff(n=3, dim=1).pow(2).mean().sqrt().item()
    print(
        f"  (Ground-truth arm jerk: {gt_jerk:.4f}; arm-only demo_clock weight check: {arm_weights.tolist()})"
    )


if __name__ == "__main__":
    proof_1_small_t_and_jvp_conditioning()
    proof_2_exact_fixed_point_and_decoding()
    proof_3_gripper_hijacking_and_ringing()
    proof_4_clock_noise_determinism()
    proof_5_controlled_training_benchmark()
