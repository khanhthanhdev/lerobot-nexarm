"""Belt-ODE Policy: speed-blind DINOv3+NeoBERT+Transformer planner with a 20 Hz Jacobian-coupled ODE executor."""

from __future__ import annotations

import builtins
import contextlib
import contextvars
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, TypeVar

import torch
import torch.nn.functional as F  # noqa: N812
from dem import DEM, DEMConfig as DEMModelConfig, preprocess_images
from dem.head import MeanFlowTokenHead
from dem.language.neobert import load_tokenizer
from torch import Tensor

from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE

from .configuration_belt_ode import BeltODEConfig
from .head_belt_ode import BeltODEHead, BeltODEPlan, BeltODERuntime

T = TypeVar("T", bound="BeltODEPolicy")

_LOAD_BACKBONE_WEIGHTS = contextvars.ContextVar("belt_ode_load_backbone_weights", default=True)


def make_model_config(config: BeltODEConfig, load_backbone_weights: bool = True) -> DEMModelConfig:
    """Build the underlying `dem` backbone config (vision + language towers + sizing)."""
    state, action = config.robot_state_feature, config.action_feature
    if state is None or action is None:
        raise ValueError("BeltODE needs `observation.state` and `action` features.")
    return DEMModelConfig(
        vision_encoder=config.vision_encoder,
        vision_model_name=config.vision_model_name,
        vision_feature_stage=config.vision_feature_stage,
        vision_pretrained=load_backbone_weights,
        freeze_vision=config.freeze_vision,
        image_size=config.image_size,
        num_cameras=len(config.ordered_camera_keys),
        language_model=config.language_model,
        language_backend=config.language_backend,
        language_pretrained=load_backbone_weights,
        max_language_tokens=config.max_language_tokens,
        head_size=config.head_size,
        proprio_dim=config.proprio_dim,  # Strictly state ONLY, NEVER belt speed.
        action_dim=action.shape[0],
        chunk=config.chunk_size,
    )


class BeltODEPolicy(PreTrainedPolicy):
    """Speed-blind two-variable (time + belt displacement) policy with analytical Panda Jacobian tracking."""

    config_class = BeltODEConfig
    name = "belt_ode"

    def __init__(
        self,
        config: BeltODEConfig,
        dataset_stats: dict[str, dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> None:
        """Build the Belt-ODE model and register persistent arm action normalization buffers."""
        super().__init__(config)
        config.validate_features()
        self.config: BeltODEConfig = config
        load_weights = _LOAD_BACKBONE_WEIGHTS.get() and config.pretrained_path is None
        self.model = DEM(make_model_config(config, load_backbone_weights=load_weights))
        if not load_weights and config.language_backend == "neobert":
            self.model.language.tokenizer = load_tokenizer(config.language_model)

        head = self.model.head
        dim, depth, heads = MeanFlowTokenHead.SIZES[config.head_size]
        self.model.head = BeltODEHead(
            head.vis_dim,
            head.lang_dim,
            head.proprio_dim,
            head.action_dim,
            head.chunk,
            dim=dim,
            depth=depth,
            heads=heads,
            num_language_queries=config.num_language_queries,
            num_history_buckets=0,
            context_fusion=config.context_fusion,
            context_bf16_autocast=config.context_bf16_autocast,
            arm_dims=config.arm_dims,
            direct_dims=config.direct_dims,
            curve_ctrl_points=config.curve_ctrl_points,
            rate_knots=config.rate_knots,
            init_rho_r=config.init_rho_r,
            init_rho_b=config.init_rho_b,
            sigma_max=config.sigma_max,
        )

        # Persistent buffers storing raw action mean/std for arm joints (needed for raw-radian Panda Jacobian).
        n_arm = len(config.arm_dims)
        mean_arm = torch.zeros(n_arm, dtype=torch.float32)
        std_arm = torch.ones(n_arm, dtype=torch.float32)
        if dataset_stats is not None and ACTION in dataset_stats:
            act_stats = dataset_stats[ACTION]
            if "mean" in act_stats and "std" in act_stats:
                full_mean = torch.as_tensor(act_stats["mean"], dtype=torch.float32).reshape(-1)
                full_std = torch.as_tensor(act_stats["std"], dtype=torch.float32).reshape(-1)
                idx = torch.tensor(config.arm_dims, dtype=torch.long)
                mean_arm = full_mean[idx].clone()
                std_arm = full_std[idx].clamp_min(1e-6).clone()
        self.register_buffer("action_mean_arm", mean_arm, persistent=True)
        self.register_buffer("action_std_arm", std_arm, persistent=True)

        self._compiled_encode_vision: Callable[[Tensor], Tensor] | None = None
        self._runtime: BeltODERuntime | None = None
        self.reset()

    @classmethod
    def from_pretrained(
        cls: builtins.type[T],
        pretrained_name_or_path: str | Path,
        *,
        strict: bool = True,
        **kwargs: Any,
    ) -> T:
        """Load checkpoint without downloading pretrained towers that the weights immediately overwrite."""
        token = _LOAD_BACKBONE_WEIGHTS.set(False)
        try:
            return super().from_pretrained(pretrained_name_or_path, strict=strict, **kwargs)
        finally:
            _LOAD_BACKBONE_WEIGHTS.reset(token)

    def get_optim_params(self) -> list[dict[str, Any]]:
        """Head at `optimizer_lr`, vision encoder (unless frozen) at `optimizer_vision_lr`."""
        return self.model.parameter_groups(
            lr_head=self.config.optimizer_lr,
            lr_vision=self.config.optimizer_vision_lr,
        )

    def make_runtime(self) -> BeltODERuntime:
        """Create a fresh stateful 20 Hz ODE executor (for per-connection serving or `select_action`)."""
        head = self.model.head
        assert isinstance(head, BeltODEHead)
        cfg = self.config
        return BeltODERuntime(
            head,
            action_mean_arm=self.action_mean_arm,
            action_std_arm=self.action_std_arm,
            n_action_steps=cfg.n_action_steps,
            replan_phase=cfg.replan_phase,
            dt=cfg.dt,
            use_jacobian=cfg.use_jacobian,
            belt_axis=cfg.belt_axis,
            jacobian_damping=cfg.jacobian_damping,
            jacobian_max_norm=cfg.jacobian_max_norm,
            jacobian_update_stride=cfg.jacobian_update_stride,
            signed_belt_speed=cfg.signed_belt_speed,
        )

    def reset(self) -> None:
        """Reset stateful online ODE executor at episode boundaries."""
        self._runtime = self.make_runtime()

    @contextlib.contextmanager
    def _vision_autocast(self) -> Iterator[None]:
        device_type = self.model.device.type
        with torch.autocast(
            device_type,
            dtype=torch.bfloat16,
            enabled=self.config.vision_bf16_autocast and device_type == "cuda",
        ):
            yield

    def _raw_camera_frames(self, batch: dict[str, Any]) -> Tensor:
        """Camera frames `[B, K_cam, 3, H, W]` in `[0, 1]` on `self.model.device`."""
        keys = self.config.ordered_camera_keys
        missing = [key for key in keys if key not in batch]
        if missing:
            raise ValueError(f"Batch is missing camera(s) {missing}; BeltODE expects {keys}.")
        first = batch[keys[0]]
        if first.ndim == 5:
            frames = torch.stack([batch[key][:, -1] for key in keys], dim=1)
        else:
            frames = torch.stack([batch[key] for key in keys], dim=1)
        return frames.clamp(0.0, 1.0).to(device=self.model.device, dtype=torch.float32)

    def _vision_tokens(self, batch: dict[str, Any]) -> Tensor:
        frames = self._raw_camera_frames(batch)
        images = preprocess_images(frames, size=self.config.image_size, device=self.model.device)
        encode = self.model.encode_vision
        if self.training and self.config.compile_vision:
            if self._compiled_encode_vision is None:
                self._compiled_encode_vision = torch.compile(encode)
            encode = self._compiled_encode_vision
        with self._vision_autocast():
            return encode(images)

    def _states(self, batch: dict[str, Any]) -> Tensor:
        """Strictly speed-blind proprioception `[B, proprio_dim]` (`observation.state` ONLY)."""
        states = batch[OBS_STATE]
        if states.ndim == 3:
            states = states[:, -1]
        return states.to(device=self.model.device, dtype=torch.float32)

    def _instructions(self, batch: dict[str, Any], batch_size: int) -> list[str]:
        tasks = batch.get("task")
        if tasks is None:
            tasks = [None] * batch_size
        elif isinstance(tasks, str):
            tasks = [tasks] * batch_size
        return [task or self.config.default_task or "" for task in tasks]

    def _belt_speed_mps(self, batch: dict[str, Any], batch_size: int) -> Tensor:
        """Decode physical belt speed `v` in m/s `[B]` for the 20 Hz executor ONLY (never fed to the network)."""
        device = self.model.device
        if "belt_speed" in batch and batch["belt_speed"] is not None:
            v = torch.as_tensor(batch["belt_speed"], device=device, dtype=torch.float32)
            return v.reshape(batch_size, -1)[:, -1]
        if OBS_ENV_STATE in batch and batch[OBS_ENV_STATE] is not None:
            env = torch.as_tensor(batch[OBS_ENV_STATE], device=device, dtype=torch.float32)
            env_scalar = env.reshape(batch_size, -1)[:, -1]
            return self.config.speed_offset + self.config.speed_scale * env_scalar
        return torch.zeros(batch_size, device=device, dtype=torch.float32)

    def _vis_mask(self, hidden: dict[str, Tensor], batch_size: int, num_vis_tokens: int) -> Tensor:
        keys = self.config.ordered_camera_keys
        per_camera = num_vis_tokens // len(keys)
        vis_mask = torch.ones(batch_size, len(keys), per_camera, dtype=torch.bool, device=self.model.device)
        for key, drop in hidden.items():
            vis_mask[:, keys.index(key)] &= ~drop[:, None]
        return vis_mask.flatten(1)

    def _prepare_cond(
        self,
        batch: dict[str, Any],
        states: Tensor,
        vis_tokens: Tensor,
        *,
        apply_training_masks: bool = False,
    ) -> dict[str, Any]:
        """Build strictly speed-blind conditioning dict (`images`, `task`, `observation.state` ONLY)."""
        tokens, mask = self.model.encode_language(self._instructions(batch, states.shape[0]))
        cond: dict[str, Any] = self.model.build_cond(vis_tokens, tokens, mask, states)
        if apply_training_masks and self.config.camera_dropout_keys:
            prob = self.config.camera_dropout_prob
            hidden = {
                key: torch.rand(states.shape[0], device=self.model.device) < prob
                for key in self.config.camera_dropout_keys
            }
            cond["vis_mask"] = self._vis_mask(hidden, states.shape[0], vis_tokens.shape[1])
        elif not apply_training_masks and self.config.hidden_camera_keys:
            every = torch.ones(states.shape[0], dtype=torch.bool, device=self.model.device)
            hidden = dict.fromkeys(self.config.hidden_camera_keys, every)
            cond["vis_mask"] = self._vis_mask(hidden, states.shape[0], vis_tokens.shape[1])

        head = self.model.head
        assert isinstance(head, BeltODEHead)
        cond["_ctx"] = head.build_ctx(cond)
        cond["_g"] = head.global_cond(cond)
        return cond

    def predict_plan(self, batch: dict[str, Any], *, apply_training_masks: bool = False) -> BeltODEPlan:
        """Predict the speed-blind `(C_arm, C_grip, rho_r, rho_b, sigma)` plan from observations only."""
        states = self._states(batch)
        vis_tokens = self._vision_tokens(batch)
        head = self.model.head
        assert isinstance(head, BeltODEHead)
        with torch.autocast(self.model.device.type, enabled=False):
            cond = self._prepare_cond(batch, states, vis_tokens, apply_training_masks=apply_training_masks)
            return head.predict_plan(cond)

    @torch.no_grad()
    def predict_action_chunk(
        self,
        batch: dict[str, Any],
        *,
        belt_speed_mps: Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Normalized action chunk `[B, chunk_size, action_dim]` rolled out under `belt_speed_mps`."""
        self.eval()
        states = self._states(batch)
        batch_size = states.shape[0]
        v = self._belt_speed_mps(batch, batch_size) if belt_speed_mps is None else belt_speed_mps
        head = self.model.head
        assert isinstance(head, BeltODEHead)
        plan = self.predict_plan(batch, apply_training_masks=False)
        with torch.autocast(self.model.device.type, enabled=False):
            out = head.rollout_plan(
                plan,
                v,
                action_mean_arm=self.action_mean_arm,
                action_std_arm=self.action_std_arm,
                dt=self.config.dt,
                use_jacobian=self.config.use_jacobian,
                belt_axis=self.config.belt_axis,
                jacobian_damping=self.config.jacobian_damping,
                jacobian_max_norm=self.config.jacobian_max_norm,
                jacobian_update_stride=self.config.jacobian_update_stride,
                signed_belt_speed=self.config.signed_belt_speed,
            )
            return self.model.action_norm.unnormalize(out["actions"].float())

    @torch.no_grad()
    def select_action(
        self,
        batch: dict[str, Any],
        *,
        belt_speed_mps: Tensor | None = None,
        runtime: BeltODERuntime | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Next normalized action `[B, action_dim]` via live 20 Hz ODE stepping & phase-triggered replanning."""
        self.eval()
        rt = self._runtime if runtime is None else runtime
        assert rt is not None
        states = self._states(batch)
        batch_size = states.shape[0]
        v = self._belt_speed_mps(batch, batch_size) if belt_speed_mps is None else belt_speed_mps

        def _plan_fn() -> BeltODEPlan:
            return self.predict_plan(batch, apply_training_masks=False)

        with torch.autocast(self.model.device.type, enabled=False):
            norm_action = rt.step(v, _plan_fn)
            return self.model.action_norm.unnormalize(norm_action.float())

    def forward(self, batch: dict[str, Any]) -> tuple[Tensor, dict[str, Any]]:
        """Pure 1-step deterministic MSE loss through the 20 Hz Jacobian-coupled ODE rollout."""
        actions = batch[ACTION]
        expected = (self.config.chunk_size, self.model.config.action_dim)
        if actions.ndim != 3 or tuple(actions.shape[1:]) != expected:
            raise ValueError(
                f"Expected `{ACTION}` chunks of shape (batch, {expected[0]}, {expected[1]}), got "
                f"{tuple(actions.shape)}."
            )
        model = self.model
        target = model.action_norm.normalize(actions.to(model.device).float()).to(model.compute_dtype)
        batch_size = target.shape[0]
        v = self._belt_speed_mps(batch, batch_size)
        if self.training and self.config.speed_dropout_prob > 0.0:
            drop = torch.rand(batch_size, device=v.device) < self.config.speed_dropout_prob
            v = torch.where(drop, torch.zeros_like(v), v)

        head = model.head
        assert isinstance(head, BeltODEHead)
        plan = self.predict_plan(batch, apply_training_masks=self.training)
        with torch.autocast(model.device.type, enabled=False):
            out = head.rollout_plan(
                plan,
                v,
                action_mean_arm=self.action_mean_arm,
                action_std_arm=self.action_std_arm,
                dt=self.config.dt,
                use_jacobian=self.config.use_jacobian,
                belt_axis=self.config.belt_axis,
                jacobian_damping=self.config.jacobian_damping,
                jacobian_max_norm=self.config.jacobian_max_norm,
                jacobian_update_stride=self.config.jacobian_update_stride,
                signed_belt_speed=self.config.signed_belt_speed,
            )
            pred = out["actions"]
            diff_sq = (pred - target).pow(2)
            action_mse = diff_sq.mean()
            arm_mse = diff_sq[..., head.arm_dims].mean()
            grip_mse = diff_sq[..., head.direct_dims].mean() if head.direct_dims else target.new_zeros(())

            phi = out["phi"]
            phi_end = phi[:, -1]
            phi_overflow = F.relu(phi_end - self.config.phi_max_target).pow(2).mean()

            loss = action_mse + self.config.phi_overflow_weight * phi_overflow
            if self.config.sigma_reg_weight > 0.0:
                sigma_reg = out["sigma"].pow(2).mean()
                loss = loss + self.config.sigma_reg_weight * sigma_reg

            with torch.no_grad():
                logs: dict[str, Any] = {
                    "action_mse": action_mse.item(),
                    "arm_mse": arm_mse.item(),
                    "grip_mse": grip_mse.item(),
                    "phi_overflow": phi_overflow.item(),
                    "phi_end": phi_end.mean().item(),
                    "phi_max": phi_end.max().item(),
                    "rho_r": out["rho_r"].mean().item(),
                    "rho_b": out["rho_b"].mean().item(),
                    "sigma_abs": out["sigma"].abs().mean().item(),
                    "offset_rad": out["offset_raw"][:, -1].norm(dim=-1).mean().item(),
                }
            return loss, logs
