"""RTPolicy for LeRobot's training, evaluation and rollout loops.

The vision tower and the DiT are RTPolicy's (`vision_rtpolicy`, `dit_rtpolicy`); the loss and the sampler
follow `RTPolicyDitFlowMatching.compute_loss` and `conditional_sample` at commit 2a090e5, on LeRobot's
normalized batches instead of RTPolicy's own normalizer.
"""

import builtins
import contextlib
import contextvars
import re
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TypeVar

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from transformers import DINOv3ConvNextConfig, DINOv3ConvNextModel

from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.utils import populate_queues
from lerobot.utils.constants import ACTION, OBS_STATE

from .configuration_rtpolicy import RTPolicyConfig
from .dit_rtpolicy import DiT
from .tensorrt_rtpolicy import TensorRTBackbone
from .vision_rtpolicy import RTPolicyVisionEncoder

T = TypeVar("T", bound="RTPolicyPolicy")

# False while `from_pretrained` builds the policy: the checkpoint replaces every weight, so the backbone
# is built from `vision_backbone_config` instead of downloading the (gated) Hub weights first.
_LOAD_BACKBONE_WEIGHTS = contextvars.ContextVar("rtpolicy_load_backbone_weights", default=True)

# The backbone config fields that define its architecture, kept in `vision_backbone_config`.
_BACKBONE_ARCH_KEYS = (
    "num_channels",
    "hidden_sizes",
    "depths",
    "hidden_act",
    "layer_norm_eps",
    "layer_scale_init_value",
)


def build_adapter(projector_type: str, in_features: int, out_features: int) -> nn.Module:
    """RTPolicy's `build_condition_adapter`: `linear` or `mlp<N>x_gelu`."""
    if projector_type == "linear":
        return nn.Linear(in_features, out_features)
    match = re.match(r"^mlp(\d+)x_gelu$", projector_type)
    if match is None:
        raise ValueError(f"Unknown projector type: {projector_type}")
    modules: list[nn.Module] = [nn.Linear(in_features, out_features)]
    for _ in range(1, int(match.group(1))):
        modules += [nn.GELU(approximate="tanh"), nn.Linear(out_features, out_features)]
    return nn.Sequential(*modules)


def build_backbone(config: RTPolicyConfig, load_weights: bool) -> DINOv3ConvNextModel:
    """The DINOv3 ConvNeXt backbone: pretrained from `vision_backbone`, or random from `vision_backbone_config`."""
    if load_weights:
        backbone = DINOv3ConvNextModel.from_pretrained(config.vision_backbone)
        arch = backbone.config.to_dict()
        config.vision_backbone_config = {key: arch[key] for key in _BACKBONE_ARCH_KEYS}
        return backbone
    if config.vision_backbone_config is None:
        raise ValueError(
            "`vision_backbone_config` is empty: build the policy with the pretrained backbone first, or set it."
        )
    return DINOv3ConvNextModel(DINOv3ConvNextConfig(**config.vision_backbone_config))


class RTPolicyPolicy(PreTrainedPolicy):
    """RTPolicy through LeRobot.

    Training: `forward` returns the flow-matching velocity loss on the generated part of the trajectory.
    Inference: the last `n_obs_steps` states (kept in a queue) and the latest frame of every camera
    condition `num_inference_steps` Euler steps from noise; chunks are executed `n_action_steps` at a time.
    """

    config_class = RTPolicyConfig
    name = "rtpolicy"

    def __init__(self, config: RTPolicyConfig, **kwargs: Any) -> None:
        """Build the vision tower, the adapters and the DiT, loading the pretrained backbone unless a checkpoint follows."""
        super().__init__(config)
        config.validate_features()
        self.config: RTPolicyConfig = config
        state = config.robot_state_feature
        assert state is not None  # validate_features
        self.action_dim = state.shape[0]
        num_views = len(config.ordered_camera_keys)
        # make_policy builds a policy it is about to load (resuming) with `pretrained_path` set.
        load_weights = _LOAD_BACKBONE_WEIGHTS.get() and config.pretrained_path is None
        self.vision = RTPolicyVisionEncoder(
            build_backbone(config, load_weights),
            num_views=num_views,
            freeze_backbone=config.freeze_vision,
            fuser_depth=config.fuser_depth,
            fuser_num_heads=config.fuser_num_heads,
            fuser_mlp_ratio=config.fuser_mlp_ratio,
            adapter_dim_out=config.adapter_dim_out,
            adapter_shape_out=tuple(config.adapter_shape_out),
            adapter_conv_num=config.adapter_conv_num,
        )
        tokens_per_view = self.vision.num_tokens_per_view
        self.model = DiT(
            output_dim=self.action_dim,
            horizon=config.horizon,
            hidden_size=config.hidden_size,
            depth=config.depth,
            num_heads=config.num_heads,
            scene_cond_len=num_views * tokens_per_view,
            scene_pos_embed_config=[("image", (1, num_views, tokens_per_view))],
        )
        self.scene_adaptor = build_adapter("mlp2x_gelu", config.adapter_dim_out, config.hidden_size)
        self.state_adaptor = build_adapter("mlp3x_gelu", self.action_dim, config.hidden_size)
        self.beta_dist = torch.distributions.Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.reset()

    @classmethod
    def from_pretrained(
        cls: builtins.type[T], pretrained_name_or_path: str | Path, *, strict: bool = True, **kwargs: Any
    ) -> T:
        """Load a checkpoint strictly, without downloading the backbone weights it overwrites."""
        token = _LOAD_BACKBONE_WEIGHTS.set(False)
        try:
            return super().from_pretrained(pretrained_name_or_path, strict=strict, **kwargs)
        finally:
            _LOAD_BACKBONE_WEIGHTS.reset(token)

    def train(self: T, mode: bool = True) -> T:
        """Switch mode; training drops the TensorRT engines, whose backbone weights may change."""
        if mode:
            self.__dict__.pop("_tensorrt_backbones", None)
        return super().train(mode)

    def _tensorrt_backbone(self, pixels: Tensor) -> Tensor:
        """The backbone through a TensorRT engine, one per device and input shape.

        The engines are kept out of the module tree, so they are neither saved nor moved by `.to`.
        """
        engines = self.__dict__.setdefault("_tensorrt_backbones", {})
        key = (pixels.device, tuple(pixels.shape))
        if key not in engines:
            engines[key] = TensorRTBackbone(self.vision.backbone, key[1], pixels.device)
        return engines[key](pixels)

    def _inference_vision(self, images: Tensor) -> Tensor:
        """The vision tower, with the backbone as a TensorRT engine when `vision_runtime` asks for one."""
        if self.config.vision_runtime == "tensorrt" and not self.training and images.is_cuda:
            return self.vision(images, backbone=self._tensorrt_backbone)
        return self.vision(images)

    def get_optim_params(self) -> list[nn.Parameter]:
        """Every parameter except the frozen backbone's."""
        return [p for p in self.parameters() if p.requires_grad]

    def reset(self) -> None:
        """Clear the state history and the action queue; call when the environment resets."""
        self._queues: dict[str, deque[Tensor]] = {
            OBS_STATE: deque(maxlen=self.config.n_obs_steps),
            ACTION: deque(maxlen=self.config.n_action_steps),
        }

    @property
    def _device(self) -> torch.device:
        return self.model.x_pos_embed.device

    @contextlib.contextmanager
    def _autocast(self) -> Iterator[None]:
        device_type = self._device.type
        with torch.autocast(
            device_type, dtype=torch.bfloat16, enabled=self.config.bf16_autocast and device_type == "cuda"
        ):
            yield

    def _state_history(self, batch: dict[str, Any]) -> Tensor:
        """(batch, n_obs_steps, state_dim); a single state is repeated, as the first queue fill does."""
        states = batch[OBS_STATE]
        if states.ndim == 2:
            states = states.unsqueeze(1).expand(-1, self.config.n_obs_steps, -1)
        if states.shape[1] < self.config.n_obs_steps:
            raise ValueError(
                f"`{OBS_STATE}` has {states.shape[1]} steps, RTPolicy needs {self.config.n_obs_steps}; load the "
                "dataset with the policy's `observation_delta_indices`."
            )
        return states[:, -self.config.n_obs_steps :]

    def _scene_cond(self, batch: dict[str, Any]) -> Tensor:
        """Latest frame of every camera, in `ordered_camera_keys` order, to (batch, tokens, hidden_size)."""
        keys = self.config.ordered_camera_keys
        missing = [key for key in keys if key not in batch]
        if missing:
            raise ValueError(f"Batch is missing camera(s) {missing}; RTPolicy expects {keys}.")
        frames = [batch[key][:, -1] if batch[key].ndim == 5 else batch[key] for key in keys]
        return self.scene_adaptor(self._inference_vision(torch.stack(frames, dim=1)))

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Any], **kwargs: Any) -> Tensor:
        """Normalized action chunk of shape (batch, horizon - n_obs_steps, action_dim)."""
        self.eval()
        states = self._state_history(batch).float()
        n_obs, num_steps = self.config.n_obs_steps, self.config.num_inference_steps
        traj = torch.randn(states.shape[0], self.config.horizon, self.action_dim, device=states.device)
        dt = 1.0 / num_steps
        with self._autocast():
            scene_cond = self._scene_cond(batch)
            for step in range(num_steps):
                bucket = int(step / float(num_steps) * self.config.num_train_timesteps)
                timesteps = torch.full((traj.shape[0],), bucket, device=traj.device)
                traj[:, :n_obs] = states
                velocity = self.model(self.state_adaptor(traj), timesteps, scene_cond)
                traj = traj + dt * velocity.float()
        return traj[:, n_obs:]

    @torch.no_grad()
    def select_action(self, batch: dict[str, Any], **kwargs: Any) -> Tensor:
        """Next normalized action of shape (batch, action_dim), predicting a new chunk when the queue is empty."""
        self.eval()
        # Evaluation batches can carry an `action` key (the dataset's, or None); it must not enter the queue.
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])
        if len(self._queues[ACTION]) == 0:
            history = {**batch, OBS_STATE: torch.stack(list(self._queues[OBS_STATE]), dim=1)}
            actions = self.predict_action_chunk(history)[:, : self.config.n_action_steps]
            self._queues[ACTION].extend(actions.transpose(0, 1))
        return self._queues[ACTION].popleft()

    def _sample_time(self, batch_size: int, device: torch.device) -> Tensor:
        sample = self.beta_dist.sample((batch_size,)).to(device)
        return (self.config.noise_s - sample) / self.config.noise_s

    def forward(self, batch: dict[str, Any]) -> tuple[Tensor, None]:
        """Flow-matching loss on a preprocessed batch with state histories and `chunk_size`-step action chunks.

        As in RTPolicy, the loss is the velocity MSE averaged over the whole trajectory with the state
        prefix zeroed, so its scale is `chunk_size / horizon` of the mean over the generated steps.
        Steps past the episode end repeat its last action, as RTPolicy's `pad_after` does.
        """
        actions = batch[ACTION]
        expected = (self.config.chunk_size, self.action_dim)
        if actions.ndim != 3 or tuple(actions.shape[1:]) != expected:
            raise ValueError(
                f"Expected `{ACTION}` chunks of shape (batch, {expected[0]}, {expected[1]}), got "
                f"{tuple(actions.shape)}; load the dataset with the policy's `action_delta_indices`."
            )
        n_obs = self.config.n_obs_steps
        states = self._state_history(batch).float()
        traj = torch.cat([states, actions.float()], dim=1)
        batch_size = traj.shape[0]
        noise = torch.randn_like(traj)
        t = self._sample_time(batch_size, traj.device)
        timesteps = (t * self.config.num_train_timesteps).long()
        t = t[:, None, None]
        noisy = (1 - t) * noise + t * traj
        noisy[:, :n_obs] = states
        with self._autocast():
            pred = self.model(self.state_adaptor(noisy), timesteps, self._scene_cond(batch))
        loss = F.mse_loss(pred.float(), traj - noise, reduction="none")
        return loss[:, n_obs:].sum() / loss.numel(), None
