"""DEM policy: wraps the `dem` model for LeRobot's training, evaluation and rollout loops."""

import builtins
import contextlib
import contextvars
from collections import deque
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, TypeVar

import torch
from dem import DEM, DEMConfig as DEMModelConfig, preprocess_images
from dem.head import MeanFlowTokenHead
from dem.language.neobert import load_tokenizer
from torch import Tensor

from lerobot.policies.act.modeling_act import ACTTemporalEnsembler
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE

from .configuration_dem import DEMConfig
from .curve_clock import cubic_basis, demo_clock, demo_curve
from .head_dem import CurveClockHead, GlobalCondMeanFlowHead
from .objective import SinglePassMeanFlowObjective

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
        self.model.objective = SinglePassMeanFlowObjective(
            ratio_r_eq_t=config.ratio_r_eq_t,
            dispersive_weight=config.dispersive_weight,
            dispersive_tau=config.dispersive_tau,
        )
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
                "context_fusion": config.context_fusion,
                "context_bf16_autocast": config.context_bf16_autocast,
            }
            if config.action_param == "velocity":
                self.model.head = GlobalCondMeanFlowHead(*head_args, **head_kwargs)
            else:
                self.model.head = CurveClockHead(
                    *head_args,
                    action_param=config.action_param,
                    curve_ctrl_points=config.curve_ctrl_points,
                    clock=config.clock,
                    clock_knots=config.clock_knots,
                    clock_override=config.clock_override,
                    t_floor=config.clock_t_floor,
                    **head_kwargs,
                )
        self._compiled_encode_vision: Callable[[Tensor], Tensor] | None = None
        self._ensembler = (
            None
            if config.temporal_ensemble_coeff is None
            else ACTTemporalEnsembler(config.temporal_ensemble_coeff, config.chunk_size)
        )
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

    def get_optim_params(self) -> list[dict[str, Any]]:
        """The head at `optimizer_lr`, the vision encoder (unless frozen) at `optimizer_vision_lr`."""
        return self.model.parameter_groups(
            lr_head=self.config.optimizer_lr, lr_vision=self.config.optimizer_vision_lr
        )

    def reset(self) -> None:
        """Clear the action queue, the ensemble, the episode's noise and the action history.

        Call when the environment resets.
        """
        self._action_queue: deque[Tensor] = deque([], maxlen=self.config.n_action_steps)
        self._past_actions: deque[Tensor] = deque([], maxlen=self.config.history_frames)
        self._episode_noise: Tensor | None = None
        if self._ensembler is not None:
            self._ensembler.reset()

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

    def _states(self, batch: dict[str, Any]) -> Tensor:
        """`[B, proprio_dim]`: the state, with `observation.environment_state` appended if configured."""
        states = batch[OBS_STATE]
        states = states[:, -1] if states.ndim == 3 else states  # (batch, n_obs_steps=1, state_dim)
        if not self.config.env_state_as_proprio:
            return states
        env = batch[OBS_ENV_STATE]
        env = env[:, -1] if env.ndim == 3 else env.reshape(states.shape[0], -1)
        return torch.cat([states, env.to(states)], dim=-1)

    def _endpoint_losses(self, cond: dict[str, Tensor], target: Tensor) -> tuple[Tensor, dict[str, float]]:
        """Auxiliary losses on the one-step sample from fresh noise (`r = 0`, `t = 1`), as at inference.

        `action_mse_weight` pulls the sample to the demonstrated chunk; the alignment weights pull the clock
        and the curve to SECD's demonstration targets (`curve_clock.demo_clock`, `demo_curve`).
        """
        config, head = self.config, self.model.head
        batch = target.shape[0]
        noise = torch.randn_like(target)
        zero, one = torch.zeros(batch, device=target.device), torch.ones(batch, device=target.device)
        if isinstance(head, CurveClockHead):
            out = head.decode(noise, zero, one, cond)
        else:
            out = {"x": noise - head(noise, zero, one, cond)}
        loss = target.new_zeros(())
        logs: dict[str, float] = {}
        if config.action_mse_weight > 0:
            mse = (out["x"] - target).pow(2).mean()
            loss = loss + config.action_mse_weight * mse
            logs["action_mse"] = mse.item()
        if "clock" in out:
            target_clock = demo_clock(target.float()).to(target)
            with torch.no_grad():
                head.demo_clock_mean.lerp_(target_clock.mean(dim=0), 0.01)
                steps = out["clock"].diff(dim=-1)
                logs["clock_kl"] = (steps * (steps * (steps.shape[-1])).log()).sum(-1).mean().item()
            if config.clock_align_weight > 0:
                align = (out["clock"][:, 1:-1] - target_clock[:, 1:-1]).pow(2).mean()
                loss = loss + config.clock_align_weight * align
                logs["clock_align"] = align.item()
            if config.curve_align_weight > 0:
                uniform = torch.linspace(0.0, 1.0, target.shape[1], device=target.device)
                curve = cubic_basis(uniform, head.fit.shape[0]).to(target) @ out["ctrl"]
                align = (curve - demo_curve(target, target_clock)).pow(2).mean()
                loss = loss + config.curve_align_weight * align
                logs["curve_align"] = align.item()
        return loss, logs

    @contextlib.contextmanager
    def _vision_autocast(self) -> Iterator[None]:
        device_type = self.model.device.type
        with torch.autocast(
            device_type,
            dtype=torch.bfloat16,
            enabled=self.config.vision_bf16_autocast and device_type == "cuda",
        ):
            yield

    def _vision_tokens(self, batch: dict[str, Any]) -> Tensor:
        """Camera frames (batch, 3, H, W) in [0, 1], in `ordered_camera_keys` order, to vision tokens."""
        keys = self.config.ordered_camera_keys
        missing = [key for key in keys if key not in batch]
        if missing:
            raise ValueError(f"Batch is missing camera(s) {missing}; DEM expects {keys}.")
        frames = torch.stack([batch[key] for key in keys], dim=1)
        images = preprocess_images(
            frames.clamp(0.0, 1.0), size=self.config.image_size, device=self.model.device
        )
        encode = self.model.encode_vision
        if self.training and self.config.compile_vision:
            # The function is compiled, not the module, so the state dict keeps its keys.
            if self._compiled_encode_vision is None:
                self._compiled_encode_vision = torch.compile(encode)
            encode = self._compiled_encode_vision
        with self._vision_autocast():
            return encode(images)

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Any], **kwargs: Any) -> Tensor:
        """Normalized action chunk of shape (batch, chunk_size, action_dim)."""
        self.eval()
        states = self._states(batch)
        vis_tokens = self._vision_tokens(batch)
        with torch.autocast(self.model.device.type, enabled=False):
            cond = self._cond(batch, states, vis_tokens)
            if self.config.history_buckets:
                cond.update(self._recorded_history(states.shape[0]))
            if self.config.hidden_camera_keys:
                batch_size = states.shape[0]
                every = torch.ones(batch_size, dtype=torch.bool, device=self.model.device)
                hidden = dict.fromkeys(self.config.hidden_camera_keys, every)
                cond["vis_mask"] = self._vis_mask(hidden, batch_size, vis_tokens.shape[1])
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
        """Next normalized action of shape (batch, action_dim), predicting a new chunk when the queue is empty.

        With `temporal_ensemble_coeff`, a chunk is predicted on every call and the action is the ensemble
        of every chunk's prediction for this step. With `history_buckets`, the returned action is also
        remembered as history for later chunks.
        """
        self.eval()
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
        states = self._states(batch)
        vis_tokens = self._vision_tokens(batch)
        with torch.autocast(self.model.device.type, enabled=False):
            model = self.model
            cond = self._cond(batch, states, vis_tokens)
            if past_frames:
                is_pad = batch.get(f"{ACTION}_is_pad")
                if is_pad is None:
                    is_pad = torch.zeros(actions.shape[:2], dtype=torch.bool, device=actions.device)
                cond.update(self._history_buckets(actions[:, :past_frames].float(), is_pad[:, :past_frames]))
            if self.training:
                self._training_masks(cond, states.shape[0], vis_tokens.shape[1])
            # Built once for every head call of the step (Jacobian-vector product, dispersive, endpoint).
            cond["_ctx"] = model.head.build_ctx(cond)
            target = model.action_norm.normalize(actions[:, past_frames:].to(model.device).float())
            loss, aux = model.objective.loss(model.head, target.to(model.compute_dtype), cond)
            logs: dict[str, float] = {}
            if self.config.action_param == "curve" or self.config.action_mse_weight > 0:
                extra, logs = self._endpoint_losses(cond, target.to(model.compute_dtype))
                loss = loss + extra
        return loss, {
            "meanflow_mse": aux["raw_mse"],
            **({"dispersive": aux["disp"]} if "disp" in aux else {}),
            **logs,
        }
