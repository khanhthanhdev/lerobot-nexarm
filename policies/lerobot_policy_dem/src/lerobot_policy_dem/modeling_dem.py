"""DEM policy: wraps the `dem` model for LeRobot's training, evaluation and rollout loops."""

import builtins
import contextlib
import contextvars
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TypeVar

import torch
from dem import DEM, DEMConfig as DEMModelConfig, preprocess_images
from dem.head import MeanFlowTokenHead
from dem.language.neobert import load_tokenizer
from huggingface_hub import hf_hub_download
from huggingface_hub.constants import SAFETENSORS_SINGLE_FILE
from safetensors.torch import load_file as load_safetensors_file
from torch import Tensor

from lerobot.policies.act.modeling_act import ACTTemporalEnsembler
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE

from .configuration_dem import DEMConfig
from .curve_clock import cubic_basis, demo_clock, demo_curve
from .head_dem import CurveClockHead, CurveClockVelocityHead, GlobalCondMeanFlowHead
from .phase_servo import FastPhaseServo, PhaseLockRuntime, SlowPlanTuple

T = TypeVar("T", bound="DEMPolicy")

# False while `from_pretrained` builds the policy: the checkpoint replaces every weight, so the towers are
# built randomly instead of downloading the (gated) Hub weights first.
_LOAD_BACKBONE_WEIGHTS = contextvars.ContextVar("dem_load_backbone_weights", default=True)


def make_model_config(config: DEMConfig, load_backbone_weights: bool = True) -> DEMModelConfig:
    """`dem` model config for a policy config."""
    state, action = config.robot_state_feature, config.action_feature
    if state is None or action is None:
        raise ValueError("DEM needs `observation.state` and `action` features.")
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
        proprio_dim=config.proprio_dim,
        action_dim=action.shape[0],
        chunk=config.chunk_size,
        ratio_r_eq_t=config.ratio_r_eq_t,
        dispersive_weight=config.dispersive_weight,
        dispersive_tau=config.dispersive_tau,
    )


class DEMPolicy(PreTrainedPolicy):
    """DEM through LeRobot.

    Inference: one MeanFlow head pass per action chunk; chunks are queued and executed `n_action_steps`
    at a time. Training: `forward` returns the MeanFlow loss (with the dispersive regularizer) and
    `get_optim_params` the head and vision parameter groups. State and action arrive z-scored from the
    pre-processor, so the model's own normalizers stay the identity.
    """

    config_class = DEMConfig
    name = "dem"

    def __init__(self, config: DEMConfig, **kwargs: Any) -> None:
        """Build the DEM model for `config`, loading the pretrained towers unless a checkpoint follows."""
        super().__init__(config)
        config.validate_features()
        self.config: DEMConfig = config
        # make_policy builds a policy it is about to load (resuming) with `pretrained_path` set.
        load_weights = _LOAD_BACKBONE_WEIGHTS.get() and config.pretrained_path is None
        self.model = DEM(make_model_config(config, load_backbone_weights=load_weights))
        if not load_weights and config.language_backend == "neobert":
            self.model.language.tokenizer = load_tokenizer(config.language_model)
        if config.global_conditioning:
            head = self.model.head
            dim, depth, heads = MeanFlowTokenHead.SIZES[config.head_size]
            head_args = (head.vis_dim, head.lang_dim, head.proprio_dim, head.action_dim, head.chunk)
            head_kwargs: dict[str, Any] = {
                "dim": dim,
                "depth": depth,
                "heads": heads,
                "num_language_queries": config.num_language_queries,
                "num_history_buckets": config.history_buckets,
            }
            if config.action_param == "velocity":
                self.model.head = GlobalCondMeanFlowHead(*head_args, **head_kwargs)
            elif config.action_param == "curve_vel":
                self.model.head = CurveClockVelocityHead(
                    *head_args,
                    curve_ctrl_points=config.curve_ctrl_points,
                    curve_exclude_dims=config.curve_exclude_dims,
                    curve_phase_direct=config.curve_phase_direct,
                    clock=config.clock,
                    clock_knots=config.clock_knots,
                    clock_horizon_min=config.clock_horizon_min,
                    clock_override=config.clock_override,
                    t_floor=config.clock_t_floor,
                    **head_kwargs,
                )
            else:
                self.model.head = CurveClockHead(
                    *head_args,
                    action_param=config.action_param,
                    curve_ctrl_points=config.curve_ctrl_points,
                    curve_exclude_dims=config.curve_exclude_dims,
                    curve_phase_direct=config.curve_phase_direct,
                    clock=config.clock,
                    clock_knots=config.clock_knots,
                    clock_horizon_min=config.clock_horizon_min,
                    clock_override=config.clock_override,
                    t_floor=config.clock_t_floor,
                    **head_kwargs,
                )
        self.phase_servo: FastPhaseServo | None = None
        self._phase_runtime: PhaseLockRuntime | None = None
        if config.phase_servo:
            head = self.model.head
            if not isinstance(head, CurveClockVelocityHead):
                raise TypeError(
                    "`phase_servo` requires `CurveClockVelocityHead` (`action_param='curve_vel'`)."
                )
            self.phase_servo = FastPhaseServo(
                head_dim=head.dim,
                num_cameras=len(config.ordered_camera_keys),
                proprio_dim=config.proprio_dim,
                action_dim=self.model.config.action_dim,
                curve_dims=head.curve_dims,
                exclude_dims=head.exclude_dims,
                inv_perm=head._inv_perm,
                chunk_size=config.chunk_size,
                curve_phase_direct=config.curve_phase_direct,
                image_size=config.phase_servo_image_size,
                hidden_dim=config.phase_servo_hidden_dim,
                max_correction=config.phase_servo_max_correction,
            )
            self._phase_runtime = PhaseLockRuntime(
                self.phase_servo,
                replan_phase_ratio=config.phase_servo_replan_phase_ratio,
                replan_err_threshold=config.phase_servo_replan_err_threshold,
                min_steps=config.phase_servo_min_steps,
                max_steps=config.phase_servo_max_steps,
                max_step_delta=config.phase_servo_max_step_delta,
                latency_predispatch=config.phase_servo_latency_predispatch,
            )
            if config.freeze_slow_planner:
                for param in self.model.parameters():
                    param.requires_grad_(False)
                self.model.eval()
        self._ensembler = (
            None
            if config.temporal_ensemble_coeff is None
            else ACTTemporalEnsembler(config.temporal_ensemble_coeff, config.chunk_size)
        )
        self._clock_dim_weights: Tensor | None
        if config.clock_dim_weights:
            self.register_buffer(
                "_clock_dim_weights",
                torch.tensor(config.clock_dim_weights, dtype=torch.float32),
                persistent=False,
            )
        elif config.curve_exclude_dims and isinstance(self.model.head, CurveClockHead):
            action_dim = self.model.config.action_dim
            excluded = set(self.model.head.exclude_dims)
            auto_weights = [0.0 if i in excluded else 1.0 for i in range(action_dim)]
            self.register_buffer(
                "_clock_dim_weights",
                torch.tensor(auto_weights, dtype=torch.float32),
                persistent=False,
            )
        else:
            self._clock_dim_weights = None
        self.reset()

    @classmethod
    def from_pretrained(
        cls: builtins.type[T], pretrained_name_or_path: str | Path, *, strict: bool = True, **kwargs: Any
    ) -> T:
        """Load a checkpoint strictly, without downloading the pretrained towers it overwrites."""
        token = _LOAD_BACKBONE_WEIGHTS.set(False)
        try:
            return super().from_pretrained(pretrained_name_or_path, strict=strict, **kwargs)
        finally:
            _LOAD_BACKBONE_WEIGHTS.reset(token)

    def train(self, mode: bool = True) -> "DEMPolicy":
        """Keep the slow planner in eval mode when `freeze_slow_planner` is enabled."""
        super().train(mode)
        if self.config.freeze_slow_planner:
            self.model.eval()
        return self

    def load_slow_planner_from_pretrained(self, pretrained_name_or_path: str | Path) -> None:
        """Load slow-planner (`model.*`) weights from a saved checkpoint into a `phase_servo` policy."""
        path = Path(pretrained_name_or_path)
        if path.is_file():
            model_file = str(path)
        elif path.is_dir():
            model_file = str(path / SAFETENSORS_SINGLE_FILE)
        else:
            model_file = hf_hub_download(
                repo_id=str(pretrained_name_or_path),
                filename=SAFETENSORS_SINGLE_FILE,
            )
        state_dict = load_safetensors_file(model_file, device="cpu")
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        bad_missing = [k for k in missing if not k.startswith("phase_servo.")]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"Slow-planner checkpoint mismatch: missing={bad_missing[:5]}, unexpected={unexpected[:5]}"
            )

    def get_optim_params(self) -> list[dict[str, Any]]:
        """Head + phase servo at `optimizer_lr`, vision encoder (unless frozen) at `optimizer_vision_lr`."""
        if self.phase_servo is not None:
            servo_params = list(self.phase_servo.parameters())
            if self.config.freeze_slow_planner:
                return [{"params": servo_params, "lr": self.config.optimizer_lr}]
            groups = self.model.parameter_groups(
                lr_head=self.config.optimizer_lr, lr_vision=self.config.optimizer_vision_lr
            )
            groups[0]["params"] = list(groups[0]["params"]) + servo_params
            return groups
        return self.model.parameter_groups(
            lr_head=self.config.optimizer_lr, lr_vision=self.config.optimizer_vision_lr
        )

    def reset(self) -> None:
        """Clear the action queue, the ensemble, the episode's noise, phase runtime and action history.

        Call when the environment resets.
        """
        self._action_queue: deque[Tensor] = deque([], maxlen=self.config.n_action_steps)
        self._past_actions: deque[Tensor] = deque([], maxlen=self.config.history_frames)
        self._episode_noise: Tensor | None = None
        if self._ensembler is not None:
            self._ensembler.reset()
        if getattr(self, "_phase_runtime", None) is not None:
            assert self._phase_runtime is not None
            self._phase_runtime.reset()

    def _initial_noise(self, batch_size: int) -> Tensor | None:
        """MeanFlow start noise `[B, chunk, A]` for `inference_noise`; None draws fresh noise."""
        mode = self.config.inference_noise
        if mode == "random":
            return None
        shape = (batch_size, self.model.config.chunk, self.model.config.action_dim)
        if mode == "zero":
            return torch.zeros(shape, device=self.model.device)
        if self._episode_noise is None or self._episode_noise.shape != shape:
            self._episode_noise = torch.randn(shape, device=self.model.device)
        return self._episode_noise

    def _history_buckets(self, past: Tensor, is_pad: Tensor) -> dict[str, Tensor]:
        """Bucket means `[B, K, A]` of normalized past actions `[B, H, A]`, and which buckets hold any."""
        batch, frames, dim = past.shape
        buckets = self.config.history_buckets
        valid = (~is_pad).to(past.dtype).view(batch, buckets, frames // buckets, 1)
        count = valid.sum(dim=2)
        means = (past.view(batch, buckets, -1, dim) * valid).sum(dim=2) / count.clamp_min(1.0)
        dtype = self.model.compute_dtype
        return {"history": means.to(dtype), "history_mask": count.squeeze(-1) > 0}

    def _recorded_history(self, batch_size: int) -> dict[str, Tensor]:
        """History of the actions `select_action` returned since `reset()`, padded before the first one."""
        frames, dim, device = self.config.history_frames, self.model.config.action_dim, self.model.device
        past = torch.zeros(batch_size, frames, dim, device=device)
        is_pad = torch.ones(batch_size, frames, dtype=torch.bool, device=device)
        if self._past_actions:
            recorded = torch.stack(list(self._past_actions), dim=1).to(device)
            past[:, frames - recorded.shape[1] :] = recorded
            is_pad[:, frames - recorded.shape[1] :] = False
        return self._history_buckets(past, is_pad)

    def _training_masks(self, cond: dict[str, Tensor], batch_size: int, num_vis_tokens: int) -> None:
        """Hide the whole history and the `camera_dropout_keys` views in random training samples."""
        device = self.model.device
        if self.config.history_buckets and self.config.history_dropout > 0:
            drop = torch.rand(batch_size, device=device) < self.config.history_dropout
            cond["history_mask"] = cond["history_mask"] & ~drop[:, None]
        if self.config.camera_dropout_keys:
            prob = self.config.camera_dropout_prob
            hidden = {
                key: torch.rand(batch_size, device=device) < prob for key in self.config.camera_dropout_keys
            }
            cond["vis_mask"] = self._vis_mask(hidden, batch_size, num_vis_tokens)

    def _vis_mask(self, hidden: dict[str, Tensor], batch_size: int, num_vis_tokens: int) -> Tensor:
        """Vision-token mask `[B, Nv]` (False = hidden) that hides camera `key` in the samples `hidden[key]`."""
        keys = self.config.ordered_camera_keys
        per_camera = num_vis_tokens // len(keys)
        vis_mask = torch.ones(batch_size, len(keys), per_camera, dtype=torch.bool, device=self.model.device)
        for key, drop in hidden.items():
            vis_mask[:, keys.index(key)] &= ~drop[:, None]
        return vis_mask.flatten(1)

    def _cond(self, batch: dict[str, Any], states: Tensor, vis_tokens: Tensor) -> dict[str, Tensor]:
        """The head's conditioning dict for an observation batch (instruction from `task`)."""
        tokens, mask = self.model.encode_language(self._instructions(batch, states.shape[0]))
        return self.model.build_cond(vis_tokens, tokens, mask, states)

    def _instructions(self, batch: dict[str, Any], batch_size: int) -> list[str]:
        tasks = batch.get("task")
        if tasks is None:
            tasks = [None] * batch_size
        elif isinstance(tasks, str):
            tasks = [tasks] * batch_size
        return [task or self.config.default_task or "" for task in tasks]

    def _anchor_obs_index(self) -> int:
        """Frame index corresponding to `delta == 0` in `phase_servo_obs_deltas`, or `-1`."""
        return self.config.phase_servo_obs_deltas.index(0) if self.config.phase_servo else -1

    def _state_sequence(self, batch: dict[str, Any]) -> Tensor:
        """`[B, T_obs, proprio_dim]`: state sequence with `observation.environment_state` appended."""
        states = batch[OBS_STATE]
        if states.ndim == 2:
            states = states[:, None, :]
        if not self.config.env_state_as_proprio:
            return states
        env = batch[OBS_ENV_STATE]
        t_obs = states.shape[1]
        env_feat = self.config.env_state_feature
        env_dim = env_feat.shape[0] if env_feat is not None else 1
        if env.ndim == 1:
            env = env[:, None, None].expand(-1, t_obs, -1)
        elif env.ndim == 2:
            if t_obs > 1 and env_dim == 1 and env.shape[1] == t_obs:
                env = env[:, :, None]
            else:
                env = env[:, None, :].expand(-1, t_obs, -1)
        elif env.ndim == 3 and env.shape[1] == 1 and t_obs > 1:
            env = env.expand(-1, t_obs, -1)
        return torch.cat([states, env.to(states)], dim=-1)

    def _states(self, batch: dict[str, Any], frame_idx: int | None = None) -> Tensor:
        """`[B, proprio_dim]`: anchor state, with `observation.environment_state` appended if configured."""
        seq = self._state_sequence(batch)
        if frame_idx is not None:
            return seq[:, frame_idx]
        idx = self._anchor_obs_index() if seq.shape[1] > 1 else -1
        return seq[:, idx]

    def _obs_is_pad(self, batch: dict[str, Any]) -> Tensor | None:
        """Boolean padding mask `[B, T_obs]` for multi-frame observation sequences, if present."""
        pad = batch.get(f"{OBS_STATE}_is_pad")
        if pad is None:
            return None
        pad = pad.to(device=self.model.device, dtype=torch.bool)
        return pad[:, None] if pad.ndim == 1 else pad

    def _prepare_cond(
        self,
        batch: dict[str, Any],
        states: Tensor,
        vis_tokens: Tensor,
        *,
        actions: Tensor | None = None,
        is_pad: Tensor | None = None,
        apply_training_masks: bool = False,
        use_recorded_history: bool = False,
    ) -> dict[str, Any]:
        """Build conditioning dict and precompute `_ctx`, `_g`, and observation-only `_clock`."""
        cond: dict[str, Any] = self._cond(batch, states, vis_tokens)
        past_frames = self.config.history_frames
        if self.config.history_buckets:
            if use_recorded_history:
                cond.update(self._recorded_history(states.shape[0]))
            elif actions is not None and past_frames:
                pad_for_hist = (
                    is_pad
                    if is_pad is not None
                    else torch.zeros(actions.shape[:2], dtype=torch.bool, device=actions.device)
                )
                cond.update(
                    self._history_buckets(actions[:, :past_frames].float(), pad_for_hist[:, :past_frames])
                )
        if apply_training_masks:
            self._training_masks(cond, states.shape[0], vis_tokens.shape[1])
        elif self.config.hidden_camera_keys:
            batch_size = states.shape[0]
            every = torch.ones(batch_size, dtype=torch.bool, device=self.model.device)
            hidden = dict.fromkeys(self.config.hidden_camera_keys, every)
            cond["vis_mask"] = self._vis_mask(hidden, batch_size, vis_tokens.shape[1])
        head = self.model.head
        cond["_ctx"] = head.build_ctx(cond)
        if isinstance(head, GlobalCondMeanFlowHead):
            cond["_g"] = head.global_cond(cond)
        if isinstance(head, CurveClockVelocityHead) or (
            isinstance(head, CurveClockHead)
            and self.config.action_param == "curve"
            and self.config.clock == "obs"
        ):
            cond["_clock"] = head.predict_clock(cond)
        return cond

    def _decode_endpoint(
        self,
        cond: dict[str, Any],
        target: Tensor,
        requires_grad: bool,
    ) -> dict[str, Tensor]:
        """One-step sample from fresh noise (`r = 0`, `t = 1`), matching inference."""
        head = self.model.head
        batch = target.shape[0]
        noise = torch.randn_like(target)
        zero, one = torch.zeros(batch, device=target.device), torch.ones(batch, device=target.device)
        with contextlib.nullcontext() if requires_grad else torch.no_grad():
            if isinstance(head, CurveClockHead):
                return head.decode(noise, zero, one, cond)
            return {"x": noise - head(noise, zero, one, cond)}

    def _endpoint_losses_from_out(
        self,
        target: Tensor,
        out: dict[str, Tensor],
        chunk_is_pad: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Compute auxiliary endpoint losses and logs from a decoded one-step output dict."""
        config, head = self.config, self.model.head
        batch = target.shape[0]
        loss = target.new_zeros(())
        logs: dict[str, float] = {}
        if config.action_mse_weight > 0:
            mse = (out["x"] - target).pow(2).mean()
            loss = loss + config.action_mse_weight * mse
            logs["action_mse"] = mse.item()
        if "clock" in out:
            assert isinstance(head, CurveClockHead)
            valid_chunks = (
                ~chunk_is_pad.to(target.device).any(dim=1)
                if chunk_is_pad is not None
                else torch.ones(batch, dtype=torch.bool, device=target.device)
            )
            has_valid = bool(valid_chunks.any().item())
            target_clock = demo_clock(target.float(), dim_weights=self._clock_dim_weights).to(target)
            alpha = out["clock"][:, -1:]
            norm_clock = out["clock"] / alpha.clamp_min(1e-6)
            with torch.no_grad():
                if self.training and has_valid:
                    head.demo_clock_mean.lerp_(target_clock[valid_chunks].mean(dim=0), 0.01)
                steps = norm_clock.diff(dim=-1)
                logs["clock_kl"] = (
                    (steps * (steps * steps.shape[-1]).clamp_min(1e-12).log()).sum(-1).mean().item()
                )
                if config.clock_horizon_min < 1.0:
                    logs["clock_alpha"] = alpha.mean().item()
            if config.clock_align_weight > 0:
                if has_valid:
                    align = (norm_clock[valid_chunks, 1:-1] - target_clock[valid_chunks, 1:-1]).pow(2).mean()
                else:
                    align = target.new_zeros(())
                loss = loss + config.clock_align_weight * align
                logs["clock_align"] = align.item()
            if config.curve_align_weight > 0:
                if has_valid:
                    if config.clock_horizon_min < 1.0:
                        s_active = (
                            torch.linspace(
                                0.0, 1.0, target.shape[1], device=target.device, dtype=target.dtype
                            )
                            * alpha[valid_chunks]
                        )
                        curve = (
                            cubic_basis(s_active, head.fit.shape[0]).to(target) @ out["ctrl"][valid_chunks]
                        )
                    else:
                        curve = head.uniform_basis.to(target) @ out["ctrl"][valid_chunks]
                    target_curved = (
                        target[valid_chunks][..., head.curve_dims]
                        if head.exclude_dims
                        else target[valid_chunks]
                    )
                    curve_clock = (
                        target_clock[valid_chunks]
                        if config.clock in ("conditioned", "obs")
                        else norm_clock[valid_chunks].detach()
                    )
                    align = (curve - demo_curve(target_curved, curve_clock)).pow(2).mean()
                else:
                    align = target.new_zeros(())
                loss = loss + config.curve_align_weight * align
                logs["curve_align"] = align.item()
        return loss, logs

    def _endpoint_losses(
        self,
        cond: dict[str, Any],
        target: Tensor,
        chunk_is_pad: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Auxiliary losses on the one-step sample from fresh noise (`r = 0`, `t = 1`), as at inference.

        `action_mse_weight` pulls the sample to the demonstrated chunk; the alignment weights pull the clock
        and the curve to SECD's demonstration targets (`curve_clock.demo_clock`, `demo_curve`). Padded chunks
        (repeating the final action past episode end) are excluded from `demo_clock_mean`, `clock_align` and
        `curve_align` so padding does not skew the progress targets. For observation-independent clocks
        (`global` / `uniform`), `curve_align` resamples the demonstration at the model's clock so it does not
        contradict decoding.
        """
        config = self.config
        has_loss = (
            config.action_mse_weight > 0 or config.clock_align_weight > 0 or config.curve_align_weight > 0
        )
        out = self._decode_endpoint(cond, target, requires_grad=has_loss)
        return self._endpoint_losses_from_out(target, out, chunk_is_pad)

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
        """Camera frames `[B, T_obs, K_cam, 3, H, W]` in `[0, 1]` on `self.model.device`."""
        keys = self.config.ordered_camera_keys
        missing = [key for key in keys if key not in batch]
        if missing:
            raise ValueError(f"Batch is missing camera(s) {missing}; DEM expects {keys}.")
        first = batch[keys[0]]
        if first.ndim == 5:
            frames = torch.stack([batch[key] for key in keys], dim=2)
        else:
            frames = torch.stack([batch[key] for key in keys], dim=1)[:, None]
        return frames.clamp(0.0, 1.0).to(device=self.model.device, dtype=torch.float32)

    def _vision_tokens(self, batch: dict[str, Any], frame_idx: int | None = None) -> Tensor:
        """Camera frames (batch, 3, H, W) in [0, 1], in `ordered_camera_keys` order, to vision tokens."""
        frames_seq = self._raw_camera_frames(batch)
        if frame_idx is not None:
            frames = frames_seq[:, frame_idx]
        else:
            idx = self._anchor_obs_index() if frames_seq.shape[1] > 1 else -1
            frames = frames_seq[:, idx]
        images = preprocess_images(frames, size=self.config.image_size, device=self.model.device)
        with self._vision_autocast():
            return self.model.encode_vision(images)

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Any], **kwargs: Any) -> Tensor:
        """Normalized action chunk of shape (batch, chunk_size, action_dim)."""
        self.eval()
        states = self._states(batch)
        vis_tokens = self._vision_tokens(batch)
        with torch.autocast(self.model.device.type, enabled=False):
            cond = self._prepare_cond(batch, states, vis_tokens, use_recorded_history=True)
            model = self.model
            z = model.objective.sample(
                model.head,
                cond,
                model.config.chunk,
                model.config.action_dim,
                nfe=self.config.num_inference_steps,
                z0=self._initial_noise(states.shape[0]),
            )
            return model.action_norm.unnormalize(z.float())

    @torch.no_grad()
    def select_action(self, batch: dict[str, Any], **kwargs: Any) -> Tensor:
        """Next normalized action of shape (batch, action_dim), predicting a new chunk when needed.

        With `phase_servo`, `PhaseLockRuntime` coordinates slow MeanFlow curve generation with control-rate
        visual/proprio phase tracking. Otherwise, chunks are queued `n_action_steps` at a time (or fused
        with `temporal_ensemble_coeff`). With `history_buckets`, returned actions are remembered as history.
        """
        self.eval()
        if self._phase_runtime is not None:
            frames_seq = self._raw_camera_frames(batch)
            cur_images = frames_seq[:, -1]
            cur_proprio = self._states(batch).to(device=self.model.device, dtype=self.model.compute_dtype)

            def slow_plan_fn() -> SlowPlanTuple:
                vis_tokens = self._vision_tokens(batch)
                with torch.autocast(self.model.device.type, enabled=False):
                    cond = self._prepare_cond(batch, cur_proprio, vis_tokens, use_recorded_history=True)
                    model = self.model
                    head = model.head
                    assert isinstance(head, CurveClockVelocityHead)
                    batch_size = cur_proprio.shape[0]
                    z0 = self._initial_noise(batch_size)
                    if z0 is None:
                        z0 = torch.randn(
                            batch_size,
                            model.config.chunk,
                            model.config.action_dim,
                            device=model.device,
                            dtype=model.compute_dtype,
                        )
                    zero = torch.zeros(batch_size, device=model.device, dtype=model.compute_dtype)
                    one = torch.ones(batch_size, device=model.device, dtype=model.compute_dtype)
                    out = head.decode(z0.to(model.compute_dtype), zero, one, cond)
                    assert self.phase_servo is not None
                    anchor_latent = self.phase_servo.encode_anchor(cond["_ctx"][0], cond["_g"])
                    return (
                        out["ctrl"],
                        out.get("direct_knots"),
                        out["clock"],
                        out["clock"][:, -1],
                        anchor_latent,
                    )

            norm_action = self._phase_runtime.step(
                cur_images,
                cur_proprio,
                slow_plan_fn,
                latency_steps=self.config.phase_servo_latency_steps,
            )
            action = self.model.action_norm.unnormalize(norm_action.float())
            if self.config.history_buckets:
                self._past_actions.append(action)
            return action

        if self._ensembler is not None:
            action = self._ensembler.update(self.predict_action_chunk(batch))
        else:
            if len(self._action_queue) == 0:
                actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
                self._action_queue.extend(actions.transpose(0, 1))
            action = self._action_queue.popleft()
        if self.config.history_buckets:
            self._past_actions.append(action)
        return action

    def forward(self, batch: dict[str, Any]) -> tuple[Tensor, dict[str, Any]]:
        """MeanFlow loss on a preprocessed batch with normalized `action` chunks of `chunk_size` steps.

        The vision encoder runs under bf16 autocast; the head, its Jacobian-vector product and the loss
        run in fp32 even when lerobot-train autocasts the whole step. Like the `dem` objective, the loss
        covers every step of the chunk: steps past the episode end repeat its last action.
        """
        actions = batch[ACTION]
        past_frames = self.config.history_frames
        expected = (past_frames + self.config.chunk_size, self.model.config.action_dim)
        if actions.ndim != 3 or tuple(actions.shape[1:]) != expected:
            raise ValueError(
                f"Expected `{ACTION}` chunks of shape (batch, {expected[0]}, {expected[1]}), got "
                f"{tuple(actions.shape)}; the dataset must be loaded with the policy's `action_delta_indices`."
            )
        anchor_idx = self._anchor_obs_index()
        is_pad = batch.get(f"{ACTION}_is_pad")
        model = self.model
        target = model.action_norm.normalize(actions[:, past_frames:].to(model.device).float())
        target_chunk = target.to(model.compute_dtype)

        if self.phase_servo is not None:
            frames_seq = self._raw_camera_frames(batch).to(dtype=model.compute_dtype)
            state_seq = self._state_sequence(batch).to(device=model.device, dtype=model.compute_dtype)
            expected_t = len(self.config.phase_servo_obs_deltas)
            if frames_seq.shape[1] != expected_t or state_seq.shape[1] != expected_t:
                raise ValueError(
                    f"Expected {expected_t} observation frames matching phase_servo_obs_deltas="
                    f"{self.config.phase_servo_obs_deltas}, got images={frames_seq.shape[1]}, "
                    f"state={state_seq.shape[1]}; load the dataset with `observation_delta_indices`."
                )

        if self.config.freeze_slow_planner:
            with torch.no_grad():
                states = self._states(batch, frame_idx=anchor_idx)
                vis_tokens = self._vision_tokens(batch, frame_idx=anchor_idx)
                with torch.autocast(model.device.type, enabled=False):
                    cond = self._prepare_cond(
                        batch,
                        states,
                        vis_tokens,
                        actions=actions,
                        is_pad=is_pad,
                        apply_training_masks=False,
                    )
                    out = self._decode_endpoint(cond, target_chunk, requires_grad=False)
            loss = target.new_zeros(())
            logs: dict[str, float] = {"meanflow_mse": 0.0}
        else:
            states = self._states(batch, frame_idx=anchor_idx if self.phase_servo is not None else None)
            vis_tokens = self._vision_tokens(
                batch, frame_idx=anchor_idx if self.phase_servo is not None else None
            )
            with torch.autocast(model.device.type, enabled=False):
                cond = self._prepare_cond(
                    batch,
                    states,
                    vis_tokens,
                    actions=actions,
                    is_pad=is_pad,
                    apply_training_masks=self.training,
                )
                loss, aux = model.objective.loss(model.head, target_chunk, cond)
                logs = {"meanflow_mse": aux["raw_mse"]}
                if "disp" in aux:
                    logs["dispersive"] = aux["disp"]
                need_endpoint = (
                    self.config.action_param in ("curve", "curve_vel")
                    or self.config.action_mse_weight > 0
                    or self.phase_servo is not None
                )
                if need_endpoint:
                    has_aux_loss = (
                        self.config.action_mse_weight > 0
                        or self.config.clock_align_weight > 0
                        or self.config.curve_align_weight > 0
                    )
                    out = self._decode_endpoint(cond, target_chunk, requires_grad=has_aux_loss)
                    if (
                        self.config.action_param in ("curve", "curve_vel")
                        or self.config.action_mse_weight > 0
                    ):
                        chunk_is_pad = is_pad[:, past_frames:] if is_pad is not None else None
                        extra, extra_logs = self._endpoint_losses_from_out(target_chunk, out, chunk_is_pad)
                        loss = loss + extra
                        logs.update(extra_logs)

        if self.phase_servo is not None:
            head = model.head
            assert isinstance(head, CurveClockVelocityHead)
            with torch.autocast(model.device.type, enabled=False):
                anchor_latent = self.phase_servo.encode_anchor(cond["_ctx"][0].detach(), cond["_g"].detach())
                chunk_is_pad = is_pad[:, past_frames:] if is_pad is not None else None
                servo_loss, servo_logs = self.phase_servo.compute_training_loss(
                    obs_deltas=self.config.phase_servo_obs_deltas,
                    images_seq=frames_seq,
                    proprio_seq=state_seq,
                    obs_is_pad=self._obs_is_pad(batch),
                    target_actions=target_chunk,
                    action_is_pad=chunk_is_pad,
                    ctrl_pred=out["ctrl"],
                    direct_pred=out.get("direct_knots"),
                    phi_nom_pred=out["clock"],
                    anchor_latent=anchor_latent,
                    fit_matrix=head.fit,
                    use_gt_mix=not self.config.freeze_slow_planner,
                    delta_l1_weight=self.config.phase_servo_delta_l1_weight,
                )
                loss = loss + self.config.phase_servo_loss_weight * servo_loss
                logs.update(servo_logs)

        return loss, logs
