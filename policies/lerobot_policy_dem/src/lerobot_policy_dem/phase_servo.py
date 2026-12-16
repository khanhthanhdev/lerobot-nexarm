"""Dual-rate phase-locked execution: fast closed-loop visual/proprio phase servo and runtime.

The slow MeanFlow head plans a continuous B-spline trajectory `Q_arm(s)` (plus phase-coupled direct knots
`direct_knots(s)` and a nominal open-loop clock `phi_nom` with horizon `alpha`). Between slow calls — and
during slow inference latency — `FastPhaseServo` tracks the live scene at control rate (~1 ms per call) on
downsampled frames `[I_k, I_k - I_{t0}, I_k - I_{k-1}]`, proprioceptive state, and Frenet-Serret curve
geometry `(q_plan, q_dot, e_parallel, e_perp)` to produce:

1. A bounded, zero-initialised phase correction `delta_s` -> monotone safe execution phase `s_k`.
2. An estimated geometric off-curve residual `pred_err` used to trigger adaptive slow replanning.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from .curve_clock import eval_curve_at_phase, project_to_curve_phase


class SpatialSoftmax2d(nn.Module):
    """Differentiable 2D spatial softmax returning expected `(x, y)` coordinates in `[-1, 1]`."""

    def forward(self, x: Tensor) -> Tensor:
        """Map `[B, C, H, W]` feature maps to `[B, 2 * C]` normalized coordinates."""
        batch, channels, height, width = x.shape
        attn = F.softmax(x.reshape(batch, channels, height * width), dim=-1)
        xs = torch.linspace(-1.0, 1.0, width, device=x.device, dtype=x.dtype)
        ys = torch.linspace(-1.0, 1.0, height, device=x.device, dtype=x.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        exp_x = (attn * grid_x.reshape(1, 1, -1)).sum(dim=-1)
        exp_y = (attn * grid_y.reshape(1, 1, -1)).sum(dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)


class FastVisualMotionEncoder(nn.Module):
    """Lightweight ConvNet encoding `[I_cur, I_cur - I_anchor, I_cur - I_prev]` at low resolution."""

    def __init__(self, num_cameras: int, image_size: int = 64, out_dim: int = 128) -> None:
        """Build the 9-channel per-camera encoder, SpatialSoftmax readout, and projection."""
        super().__init__()
        self.num_cameras = num_cameras
        self.image_size = image_size
        self.out_dim = out_dim
        self.conv = nn.Sequential(
            nn.Conv2d(9, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv2d(96, 64, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        self.spatial_softmax = SpatialSoftmax2d()
        self.proj = nn.Sequential(
            nn.Linear(192 * num_cameras, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def downsample(self, images: Tensor) -> Tensor:
        """Downsample `[..., 3, H, W]` frames to `(image_size, image_size)`."""
        if images.shape[-2:] == (self.image_size, self.image_size):
            return images
        lead = images.shape[:-3]
        flat = images.reshape(-1, *images.shape[-3:])
        resized = F.interpolate(
            flat,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )
        return resized.reshape(*lead, 3, self.image_size, self.image_size)

    def forward(self, cur_images: Tensor, anchor_images: Tensor, prev_images: Tensor) -> Tensor:
        """Encode `[B, K_cam, 3, H, W]` live/anchor/prev observations into `[B, out_dim]`."""
        cur = self.downsample(cur_images)
        anc = self.downsample(anchor_images)
        prev = self.downsample(prev_images)
        stacked = torch.cat([cur, cur - anc, cur - prev], dim=2)
        batch, cams = stacked.shape[:2]
        feat = self.conv(stacked.reshape(batch * cams, 9, self.image_size, self.image_size))
        ss = self.spatial_softmax(feat)
        ap = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        cam_feat = torch.cat([ss, ap], dim=-1).reshape(batch, cams * 192)
        return self.proj(cam_feat)


class FastPhaseServo(nn.Module):
    """Fast (~1 ms) closed-loop phase servo conditioned on live frames, proprio, and curve geometry."""

    def __init__(
        self,
        head_dim: int,
        num_cameras: int,
        proprio_dim: int,
        action_dim: int,
        curve_dims: list[int],
        exclude_dims: list[int],
        inv_perm: list[int],
        chunk_size: int,
        curve_phase_direct: bool = True,
        image_size: int = 64,
        hidden_dim: int = 256,
        max_correction: float = 0.35,
    ) -> None:
        """Construct visual-motion encoder, anchor projector, and residual phase-correction MLP."""
        super().__init__()
        self.head_dim = head_dim
        self.num_cameras = num_cameras
        self.proprio_dim = proprio_dim
        self.action_dim = action_dim
        self.curve_dims = list(curve_dims)
        self.exclude_dims = list(exclude_dims)
        self.inv_perm = list(inv_perm)
        self.chunk_size = chunk_size
        self.curve_phase_direct = curve_phase_direct
        self.image_size = image_size
        self.hidden_dim = hidden_dim
        self.max_correction = max_correction
        self._arm_proprio_ok = bool(self.curve_dims) and max(self.curve_dims) < proprio_dim

        vis_dim = 128
        anchor_dim = hidden_dim // 2
        self.visual_encoder = FastVisualMotionEncoder(num_cameras, image_size=image_size, out_dim=vis_dim)
        self.anchor_proj = nn.Sequential(
            nn.Linear(2 * head_dim, anchor_dim),
            nn.LayerNorm(anchor_dim),
            nn.SiLU(),
        )

        n_arm = len(self.curve_dims)
        in_dim = vis_dim + anchor_dim + 3 * proprio_dim + 3 * n_arm + 6
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
        )
        self.res_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(2)
            ]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.delta_phase_head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.delta_phase_head.weight)
        nn.init.zeros_(self.delta_phase_head.bias)
        self.replan_err_head = nn.Linear(hidden_dim, 1)

    def encode_anchor(self, ctx: Tensor, g: Tensor) -> Tensor:
        """Compress slow planner context `ctx [B, N, D]` and global cond `g [B, D]` once per plan."""
        pooled = torch.cat([ctx.mean(dim=1), g], dim=-1)
        return self.anchor_proj(pooled)

    def forward(
        self,
        prior_phase: Tensor,
        nominal_step: Tensor,
        cur_images: Tensor,
        anchor_images: Tensor,
        prev_images: Tensor,
        cur_proprio: Tensor,
        anchor_proprio: Tensor,
        prev_proprio: Tensor,
        ctrl: Tensor,
        alpha: Tensor,
        anchor_latent: Tensor,
        direct_knots: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Predict updated execution phase `[B]` in `[0, 1]` and off-curve error estimate `[B]`."""
        vis_feat = self.visual_encoder(cur_images, anchor_images, prev_images)
        q_plan, q_dot_arm = eval_curve_at_phase(
            ctrl,
            direct_knots,
            prior_phase,
            self.curve_dims,
            self.exclude_dims,
            self.inv_perm,
            phase_direct=self.curve_phase_direct,
            direct_phase=(
                None if self.curve_phase_direct else (prior_phase / alpha.clamp_min(1e-4)).clamp(0.0, 1.0)
            ),
        )
        q_plan_arm = q_plan[..., self.curve_dims] if direct_knots is not None else q_plan
        if self._arm_proprio_ok:
            err = cur_proprio[..., self.curve_dims] - q_plan_arm
            denom = q_dot_arm.pow(2).sum(dim=-1) + 1e-3
            e_par = ((err * q_dot_arm).sum(dim=-1) / denom).clamp(-1.0, 1.0)
            e_perp = (err - e_par[:, None] * q_dot_arm).norm(dim=-1)
        else:
            err = torch.zeros_like(q_plan_arm)
            e_par = torch.zeros_like(prior_phase)
            e_perp = torch.zeros_like(prior_phase)

        feats = torch.cat(
            [
                vis_feat,
                anchor_latent,
                cur_proprio,
                cur_proprio - anchor_proprio,
                cur_proprio - prev_proprio,
                q_plan_arm,
                q_dot_arm,
                err,
                prior_phase[:, None],
                nominal_step[:, None],
                alpha[:, None],
                (alpha - prior_phase)[:, None],
                e_par[:, None],
                e_perp[:, None],
            ],
            dim=-1,
        )
        h = self.in_proj(feats)
        for blk in self.res_blocks:
            h = h + blk(h)
        h = self.out_norm(h)
        delta_s = self.max_correction * torch.tanh(self.delta_phase_head(h).squeeze(-1))
        pred_phase = (prior_phase + delta_s).clamp(0.0, 1.0)
        pred_err = F.softplus(self.replan_err_head(h).squeeze(-1))
        return pred_phase, pred_err

    def _build_training_pairs(
        self, obs_deltas: list[int]
    ) -> tuple[list[tuple[int, int]], list[int], list[tuple[int, int]]]:
        """Build normal consecutive pairs, pause indices, and skip/latency pairs from `obs_deltas`."""
        anchor_idx = obs_deltas.index(0)
        delta_to_idx = {d: i for i, d in enumerate(obs_deltas)}

        normal_pairs = [
            (delta_to_idx[d - 1], i) for i, d in enumerate(obs_deltas) if d > 0 and (d - 1) in delta_to_idx
        ]
        if not normal_pairs:
            normal_pairs = [(i - 1, i) for i in range(1, len(obs_deltas))]

        mid_idx = len(obs_deltas) // 2
        pause_idxs = list(dict.fromkeys([anchor_idx, mid_idx, len(obs_deltas) - 1]))

        skip_pairs = [
            (delta_to_idx[d - 2], i)
            for i, d in enumerate(obs_deltas)
            if d >= 2 and (d - 2) in delta_to_idx and d % 2 == 0
        ]
        if not skip_pairs:
            skip_pairs = [(i - 1, i) for i, d in enumerate(obs_deltas) if d >= 3 and i > 1]
        if not skip_pairs and len(obs_deltas) >= 2:
            skip_pairs = [(anchor_idx, len(obs_deltas) - 1)]
        return normal_pairs, pause_idxs, skip_pairs

    def compute_training_loss(
        self,
        obs_deltas: list[int],
        images_seq: Tensor,
        proprio_seq: Tensor,
        obs_is_pad: Tensor | None,
        target_actions: Tensor,
        action_is_pad: Tensor | None,
        ctrl_pred: Tensor,
        direct_pred: Tensor | None,
        phi_nom_pred: Tensor,
        anchor_latent: Tensor,
        fit_matrix: Tensor,
        use_gt_mix: bool = True,
        delta_l1_weight: float = 0.05,
    ) -> tuple[Tensor, dict[str, float]]:
        """Phase-desynchronized closed-loop offline training across on-track + 4 disturbance regimes."""
        batch = target_actions.shape[0]
        device = target_actions.device
        dtype = target_actions.dtype
        imgs_ds = self.visual_encoder.downsample(images_seq)

        target_arm = target_actions[..., self.curve_dims]
        ctrl_gt = fit_matrix.to(target_arm) @ target_arm
        ctrl_sg = ctrl_pred.detach()
        phi_nom_sg = phi_nom_pred.detach()
        alpha_sg = phi_nom_sg[:, -1]
        unif_phi = torch.linspace(0.0, 1.0, self.chunk_size, device=device, dtype=dtype).expand(batch, -1)
        alpha_gt = torch.ones(batch, device=device, dtype=dtype)
        direct_gt = target_actions[..., self.exclude_dims] if self.exclude_dims else None
        direct_sg = direct_pred.detach() if direct_pred is not None else None

        if use_gt_mix:
            use_gt = torch.rand(batch, device=device) < 0.5
            ctrl = torch.where(use_gt[:, None, None], ctrl_gt, ctrl_sg)
            phi_nom = torch.where(use_gt[:, None], unif_phi, phi_nom_sg)
            alpha = torch.where(use_gt, alpha_gt, alpha_sg)
            direct_knots = (
                torch.where(use_gt[:, None, None], direct_gt, direct_sg)
                if (direct_gt is not None and direct_sg is not None)
                else direct_gt
            )
        else:
            ctrl, phi_nom, alpha, direct_knots = ctrl_sg, phi_nom_sg, alpha_sg, direct_sg

        anchor_idx = obs_deltas.index(0)
        s_stars: list[Tensor] = []
        r_stars: list[Tensor] = []
        valids: list[Tensor] = []
        with torch.no_grad():
            for idx, d in enumerate(obs_deltas):
                s_d, r_d = project_to_curve_phase(
                    ctrl,
                    target_arm[:, d],
                    alpha=alpha,
                    tie_phase=phi_nom[:, d],
                    tie_weight=0.05,
                )
                s_stars.append(s_d)
                r_stars.append(r_d)
                v = torch.ones(batch, dtype=torch.bool, device=device)
                if obs_is_pad is not None:
                    v = v & ~obs_is_pad[:, idx]
                if action_is_pad is not None:
                    v = v & ~action_is_pad[:, d]
                valids.append(v)

        normal_pairs, pause_idxs, skip_pairs = self._build_training_pairs(obs_deltas)
        nom_step = alpha / max(self.chunk_size - 1, 1)
        anc_img = imgs_ds[:, anchor_idx]
        anc_prop = proprio_seq[:, anchor_idx]
        v_anc = valids[anchor_idx]

        prior_l: list[Tensor] = []
        nom_l: list[Tensor] = []
        cur_img_l: list[Tensor] = []
        anc_img_l: list[Tensor] = []
        prev_img_l: list[Tensor] = []
        cur_prop_l: list[Tensor] = []
        anc_prop_l: list[Tensor] = []
        prev_prop_l: list[Tensor] = []
        ctrl_l: list[Tensor] = []
        direct_l: list[Tensor] = []
        alpha_l: list[Tensor] = []
        anc_lat_l: list[Tensor] = []
        tgt_s_l: list[Tensor] = []
        tgt_act_l: list[Tensor] = []
        tgt_err_l: list[Tensor] = []
        valid_l: list[Tensor] = []
        phase_mask_l: list[Tensor] = []
        ontrack_mask_l: list[Tensor] = []

        def _append(
            prev_i: int,
            cur_i: int,
            prior_s: Tensor,
            cur_img: Tensor,
            cur_prop: Tensor,
            tgt_s: Tensor,
            tgt_act: Tensor,
            tgt_err: Tensor,
            v_mask: Tensor,
            supervise_phase: bool,
            is_ontrack: bool = False,
        ) -> None:
            prior_l.append(prior_s)
            nom_l.append(nom_step)
            cur_img_l.append(cur_img)
            anc_img_l.append(anc_img)
            prev_img_l.append(imgs_ds[:, prev_i])
            cur_prop_l.append(cur_prop)
            anc_prop_l.append(anc_prop)
            prev_prop_l.append(proprio_seq[:, prev_i])
            ctrl_l.append(ctrl)
            if direct_knots is not None:
                direct_l.append(direct_knots)
            alpha_l.append(alpha)
            anc_lat_l.append(anchor_latent)
            tgt_s_l.append(tgt_s)
            tgt_act_l.append(tgt_act)
            tgt_err_l.append(tgt_err)
            valid_l.append(v_mask)
            phase_mask_l.append(torch.full((batch,), supervise_phase, dtype=torch.bool, device=device))
            ontrack_mask_l.append(torch.full((batch,), is_ontrack, dtype=torch.bool, device=device))

        def _desync_proprio(prev_i: int, cur_i: int, *, is_pause: bool = False) -> Tensor:
            live_p = proprio_seq[:, cur_i]
            if is_pause:
                return live_p + torch.randn_like(live_p) * 0.02
            lag_p = proprio_seq[:, prev_i]
            u = torch.rand(batch, 1, device=device)
            live_noisy = live_p + torch.randn_like(live_p) * 0.02
            out = torch.where(u < 0.4, lag_p, live_noisy)
            return torch.where((u >= 0.4) & (u < 0.7), anc_prop, out)

        # Regime 0: clean on-track nominal tracking (keeps delta_s ~ 0 when nominal clock is accurate).
        for prev_i, cur_i in normal_pairs:
            d_cur = obs_deltas[cur_i]
            live_p = proprio_seq[:, cur_i] + torch.randn_like(proprio_seq[:, cur_i]) * 0.005
            _append(
                prev_i,
                cur_i,
                phi_nom[:, d_cur],
                imgs_ds[:, cur_i],
                live_p,
                s_stars[cur_i],
                target_actions[:, d_cur],
                r_stars[cur_i],
                v_anc & valids[prev_i] & valids[cur_i],
                True,
                is_ontrack=True,
            )

        # Regime 1: normal desynchronized tracking.
        for prev_i, cur_i in normal_pairs:
            d_cur = obs_deltas[cur_i]
            jitter = torch.empty(batch, device=device, dtype=dtype).uniform_(-0.20, 0.20)
            prior_s = torch.minimum((s_stars[cur_i] + jitter).clamp_min(0.0), alpha)
            _append(
                prev_i,
                cur_i,
                prior_s,
                imgs_ds[:, cur_i],
                _desync_proprio(prev_i, cur_i),
                s_stars[cur_i],
                target_actions[:, d_cur],
                r_stars[cur_i],
                v_anc & valids[prev_i] & valids[cur_i],
                True,
            )

        # Regime 2: pause / static hold.
        for idx in pause_idxs:
            d_idx = obs_deltas[idx]
            fwd = torch.empty(batch, device=device, dtype=dtype).uniform_(0.0, 0.18)
            prior_s = torch.minimum(s_stars[idx] + fwd, alpha)
            _append(
                idx,
                idx,
                prior_s,
                imgs_ds[:, idx],
                _desync_proprio(idx, idx, is_pause=True),
                s_stars[idx],
                target_actions[:, d_idx],
                r_stars[idx],
                v_anc & valids[idx],
                True,
            )

        # Regime 3: latency / fast-belt skip catch-up.
        max_lag = min(0.30, 0.85 * self.max_correction)
        for prev_i, cur_i in skip_pairs:
            d_cur = obs_deltas[cur_i]
            lag = torch.empty(batch, device=device, dtype=dtype).uniform_(0.05, max_lag)
            prior_s = torch.minimum((s_stars[cur_i] - lag).clamp_min(0.0), alpha)
            _append(
                prev_i,
                cur_i,
                prior_s,
                imgs_ds[:, cur_i],
                _desync_proprio(prev_i, cur_i),
                s_stars[cur_i],
                target_actions[:, d_cur],
                r_stars[cur_i],
                v_anc & valids[prev_i] & valids[cur_i],
                True,
            )

        # Regime 4: off-curve geometric negatives (supervises pred_err only).
        if batch >= 2:
            neg_prev_i, neg_cur_i = normal_pairs[0]
            d_neg = obs_deltas[neg_cur_i]
            rolled_img = torch.roll(imgs_ds[:, neg_cur_i], shifts=1, dims=0)
            rolled_prop = torch.roll(proprio_seq[:, neg_cur_i], shifts=1, dims=0)
            rolled_arm = torch.roll(target_arm[:, d_neg], shifts=1, dims=0)
            rolled_valid = torch.roll(valids[neg_cur_i], shifts=1, dims=0)
            with torch.no_grad():
                _, r_neg = project_to_curve_phase(
                    ctrl,
                    rolled_arm,
                    alpha=alpha,
                    tie_phase=None,
                    tie_weight=0.0,
                )
            _append(
                neg_prev_i,
                neg_cur_i,
                phi_nom[:, d_neg],
                rolled_img,
                rolled_prop,
                s_stars[neg_cur_i],
                target_actions[:, d_neg],
                r_neg,
                v_anc & valids[neg_prev_i] & rolled_valid,
                False,
            )

        prior_all = torch.cat(prior_l, dim=0)
        nom_all = torch.cat(nom_l, dim=0)
        cur_img_all = torch.cat(cur_img_l, dim=0)
        anc_img_all = torch.cat(anc_img_l, dim=0)
        prev_img_all = torch.cat(prev_img_l, dim=0)
        cur_prop_all = torch.cat(cur_prop_l, dim=0)
        anc_prop_all = torch.cat(anc_prop_l, dim=0)
        prev_prop_all = torch.cat(prev_prop_l, dim=0)
        ctrl_all = torch.cat(ctrl_l, dim=0)
        direct_all = torch.cat(direct_l, dim=0) if direct_l else None
        alpha_all = torch.cat(alpha_l, dim=0)
        anc_lat_all = torch.cat(anc_lat_l, dim=0)
        tgt_s_all = torch.cat(tgt_s_l, dim=0)
        tgt_act_all = torch.cat(tgt_act_l, dim=0)
        tgt_err_all = torch.cat(tgt_err_l, dim=0)
        valid_all = torch.cat(valid_l, dim=0)
        phase_mask = torch.cat(phase_mask_l, dim=0) & valid_all
        ontrack_mask = torch.cat(ontrack_mask_l, dim=0) & valid_all

        pred_phase, pred_err = self.forward(
            prior_all,
            nom_all,
            cur_img_all,
            anc_img_all,
            prev_img_all,
            cur_prop_all,
            anc_prop_all,
            prev_prop_all,
            ctrl_all,
            alpha_all,
            anc_lat_all,
            direct_knots=direct_all,
        )

        zero = target_actions.new_zeros(())
        if bool(phase_mask.any().item()):
            phase_l1 = (pred_phase[phase_mask] - tgt_s_all[phase_mask]).abs().mean()
            pred_act, _ = eval_curve_at_phase(
                ctrl_all[phase_mask],
                direct_all[phase_mask] if direct_all is not None else None,
                pred_phase[phase_mask],
                self.curve_dims,
                self.exclude_dims,
                self.inv_perm,
                phase_direct=self.curve_phase_direct,
                direct_phase=(
                    None
                    if self.curve_phase_direct
                    else (pred_phase[phase_mask] / alpha_all[phase_mask].clamp_min(1e-4)).clamp(0.0, 1.0)
                ),
            )
            curve_mse = (
                (pred_act[..., self.curve_dims] - tgt_act_all[phase_mask][..., self.curve_dims]).pow(2).mean()
            )
            grip_mse = (
                (pred_act[..., self.exclude_dims] - tgt_act_all[phase_mask][..., self.exclude_dims])
                .pow(2)
                .mean()
                if self.exclude_dims
                else zero
            )
        else:
            phase_l1 = zero
            curve_mse = zero
            grip_mse = zero

        if bool(valid_all.any().item()):
            replan_l1 = (pred_err[valid_all] - tgt_err_all[valid_all]).abs().mean()
        else:
            replan_l1 = zero

        if delta_l1_weight > 0.0 and bool(ontrack_mask.any().item()):
            delta_l1 = (pred_phase[ontrack_mask] - prior_all[ontrack_mask]).abs().mean()
        else:
            delta_l1 = zero

        loss = phase_l1 + curve_mse + 0.5 * grip_mse + 0.5 * replan_l1 + delta_l1_weight * delta_l1
        logs = {
            "servo_phase_l1": phase_l1.item(),
            "servo_curve_mse": curve_mse.item(),
            "servo_replan_l1": replan_l1.item(),
            "servo_delta_l1": delta_l1.item(),
            "servo_loss": loss.item(),
        }
        return loss, logs


SlowPlanTuple = tuple[Tensor, Tensor | None, Tensor, Tensor, Tensor]


class PhaseLockRuntime:
    """Stateful dual-rate controller coordinating slow MeanFlow curve plans with fast phase updates."""

    def __init__(
        self,
        servo: FastPhaseServo,
        replan_phase_ratio: float = 0.50,
        replan_err_threshold: float = 0.0,
        min_steps: int = 2,
        max_steps: int = 12,
        max_step_delta: float = 0.04,
        latency_predispatch: bool = False,
    ) -> None:
        """Configure replan triggers and initialize episode state."""
        self.servo = servo
        self.replan_phase_ratio = replan_phase_ratio
        self.replan_err_threshold = replan_err_threshold
        self.min_steps = min_steps
        self.max_steps = max_steps
        self.max_step_delta = max_step_delta
        self.latency_predispatch = latency_predispatch
        self.reset()

    def reset(self) -> None:
        """Clear running curve, cached anchor observations, pending async plan, and telemetry."""
        self.step_count = 0
        self.ctrl: Tensor | None = None
        self.direct_knots: Tensor | None = None
        self.phi_nom: Tensor | None = None
        self.alpha: Tensor | None = None
        self.anchor_latent: Tensor | None = None
        self.anchor_images: Tensor | None = None
        self.anchor_proprio: Tensor | None = None
        self.prev_images: Tensor | None = None
        self.prev_proprio: Tensor | None = None
        self.current_phase: Tensor | None = None
        self.steps_on_curve = 0
        self.steps_since_swap = 0
        self.pending: tuple[int, SlowPlanTuple, Tensor, Tensor, int] | None = None
        self.stats: dict[str, float | int] = {
            "slow_calls": 0,
            "fast_calls": 0,
            "adaptive_replans": 0,
            "phase_replans": 0,
            "cap_replans": 0,
            "last_phase": 0.0,
            "last_replan_err": 0.0,
        }

    def _adopt_plan(
        self,
        plan: SlowPlanTuple,
        anchor_images: Tensor,
        anchor_proprio: Tensor,
        steps_on_curve: int,
    ) -> None:
        ctrl, direct_knots, phi_nom, alpha, anchor_latent = plan
        self.ctrl = ctrl
        self.direct_knots = direct_knots
        self.phi_nom = phi_nom
        self.alpha = alpha
        self.anchor_latent = anchor_latent
        self.anchor_images = anchor_images
        self.anchor_proprio = anchor_proprio
        self.steps_on_curve = steps_on_curve
        self.steps_since_swap = 0

    def _run_servo(self, prior_phase: Tensor, cur_ds: Tensor, cur_proprio: Tensor) -> tuple[Tensor, Tensor]:
        assert self.ctrl is not None and self.alpha is not None and self.anchor_latent is not None
        assert self.anchor_images is not None and self.anchor_proprio is not None
        assert self.prev_images is not None and self.prev_proprio is not None
        nom_step = self.alpha / max(self.servo.chunk_size - 1, 1)
        self.stats["fast_calls"] = int(self.stats["fast_calls"]) + 1
        return self.servo(
            prior_phase,
            nom_step,
            cur_ds,
            self.anchor_images,
            self.prev_images,
            cur_proprio,
            self.anchor_proprio,
            self.prev_proprio,
            self.ctrl,
            self.alpha,
            self.anchor_latent,
            direct_knots=self.direct_knots,
        )

    def _maybe_dispatch_plan(
        self,
        s_k: Tensor,
        pred_err: Tensor,
        cur_ds: Tensor,
        cur_proprio: Tensor,
        slow_plan_fn: Callable[[], SlowPlanTuple],
        latency_steps: int,
    ) -> tuple[Tensor, Tensor]:
        """Trigger a slow replan if geometric error, (lead-adjusted) phase, or step cap fires."""
        assert self.phi_nom is not None and self.alpha is not None
        if self.pending is not None:
            return s_k, pred_err

        h_len = self.phi_nom.shape[1]
        if self.latency_predispatch and latency_steps > 0:
            k_now = min(self.steps_on_curve, h_len - 1)
            k_arr = min(self.steps_on_curve + latency_steps, h_len - 1)
            s_trigger = (s_k + (self.phi_nom[:, k_arr] - self.phi_nom[:, k_now])).clamp(0.0, 1.0)
            cap_steps = max(self.min_steps, self.max_steps - latency_steps)
        else:
            s_trigger = s_k
            cap_steps = self.max_steps

        err_trigger = (
            self.replan_err_threshold > 0.0
            and self.steps_since_swap >= self.min_steps
            and bool((pred_err > self.replan_err_threshold).any().item())
        )
        phase_trigger = self.steps_since_swap >= self.min_steps and bool(
            (s_trigger >= self.replan_phase_ratio * self.alpha).any().item()
        )
        cap_trigger = self.steps_on_curve >= cap_steps

        if err_trigger or phase_trigger or cap_trigger:
            if err_trigger:
                self.stats["adaptive_replans"] = int(self.stats["adaptive_replans"]) + 1
            elif phase_trigger:
                self.stats["phase_replans"] = int(self.stats["phase_replans"]) + 1
            else:
                self.stats["cap_replans"] = int(self.stats["cap_replans"]) + 1

            new_plan = slow_plan_fn()
            self.stats["slow_calls"] = int(self.stats["slow_calls"]) + 1
            if latency_steps <= 0:
                self._adopt_plan(new_plan, cur_ds, cur_proprio, steps_on_curve=0)
                zero_vec = torch.zeros_like(s_k)
                return zero_vec, zero_vec
            self.pending = (
                self.step_count + latency_steps,
                new_plan,
                cur_ds,
                cur_proprio,
                self.step_count,
            )
        return s_k, pred_err

    @torch.no_grad()
    def step(
        self,
        cur_images: Tensor,
        cur_proprio: Tensor,
        slow_plan_fn: Callable[[], SlowPlanTuple],
        latency_steps: int = 0,
    ) -> Tensor:
        """Advance one control step, returning the normalized action `[B, A]`."""
        cur_ds = self.servo.visual_encoder.downsample(cur_images)
        batch = cur_ds.shape[0]
        device = cur_ds.device
        dtype = cur_proprio.dtype

        if self.ctrl is None:
            plan = slow_plan_fn()
            self.stats["slow_calls"] = int(self.stats["slow_calls"]) + 1
            self._adopt_plan(plan, cur_ds, cur_proprio, steps_on_curve=0)
            zero_vec = torch.zeros(batch, device=device, dtype=dtype)
            s_k = zero_vec
            pred_err = zero_vec
        elif self.pending is not None and self.step_count >= self.pending[0]:
            _, new_plan, issue_img, issue_prop, issue_step = self.pending
            self.pending = None
            age = self.step_count - issue_step
            self._adopt_plan(new_plan, issue_img, issue_prop, steps_on_curve=age)
            assert self.phi_nom is not None
            k_idx = min(age, self.phi_nom.shape[1] - 1)
            prior = self.phi_nom[:, k_idx]
            pred_phase, pred_err = self._run_servo(prior, cur_ds, cur_proprio)
            s_k = pred_phase.clamp(0.0, 1.0)
            if self.latency_predispatch and latency_steps > 0:
                s_k, pred_err = self._maybe_dispatch_plan(
                    s_k, pred_err, cur_ds, cur_proprio, slow_plan_fn, latency_steps
                )
        else:
            assert self.phi_nom is not None and self.alpha is not None and self.current_phase is not None
            self.steps_on_curve += 1
            self.steps_since_swap += 1
            h_len = self.phi_nom.shape[1]
            k_lo = min(max(self.steps_on_curve - 1, 0), h_len - 1)
            k_hi = min(self.steps_on_curve, h_len - 1)
            ds_nom = self.phi_nom[:, k_hi] - self.phi_nom[:, k_lo]
            s_tilde = (self.current_phase + ds_nom).clamp(0.0, 1.0)
            pred_phase, pred_err = self._run_servo(s_tilde, cur_ds, cur_proprio)
            if self.max_step_delta > 0.0:
                step_delta = (pred_phase - s_tilde).clamp(-self.max_step_delta, self.max_step_delta)
                pred_phase = (s_tilde + step_delta).clamp(0.0, 1.0)
            s_k = torch.maximum(self.current_phase, pred_phase).clamp(0.0, 1.0)
            s_k, pred_err = self._maybe_dispatch_plan(
                s_k, pred_err, cur_ds, cur_proprio, slow_plan_fn, latency_steps
            )

        assert self.ctrl is not None and self.alpha is not None
        action, _ = eval_curve_at_phase(
            self.ctrl,
            self.direct_knots,
            s_k,
            self.servo.curve_dims,
            self.servo.exclude_dims,
            self.servo.inv_perm,
            phase_direct=self.servo.curve_phase_direct,
            direct_phase=(
                None if self.servo.curve_phase_direct else (s_k / self.alpha.clamp_min(1e-4)).clamp(0.0, 1.0)
            ),
        )
        self.current_phase = s_k
        self.prev_images = cur_ds
        self.prev_proprio = cur_proprio
        self.step_count += 1
        self.stats["last_phase"] = float(s_k.mean().item())
        self.stats["last_replan_err"] = float(pred_err.mean().item())
        return action
