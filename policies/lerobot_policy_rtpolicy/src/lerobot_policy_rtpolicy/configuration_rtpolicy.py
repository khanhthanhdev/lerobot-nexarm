"""LeRobot configuration for RTPolicy."""

from dataclasses import dataclass, field
from typing import Any

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamWConfig, CosineDecayWithWarmupSchedulerConfig


@PreTrainedConfig.register_subclass("rtpolicy")
@dataclass
class RTPolicyConfig(PreTrainedConfig):
    """RTPolicy (frozen DINOv3 ConvNeXt, multi-view fusion, visual compression, flow-matching DiT) as a LeRobot policy.

    The defaults are the paper's RoboTwin2 fine-tuning recipe (`configs/rtpolicy_train/ft_dinov3cnnb_3v_30k.yaml`
    on top of `policy_config/dit_fm.yaml` and `observation_config/dinov3cnnl_3v_cnn_b.yaml`): DINOv3
    ConvNeXt-Base, frozen; one fusion layer pair; every view pooled to 2 x 2 tokens of 1024 channels; an
    8-block, 2048-wide DiT over a 32-step trajectory whose first 3 steps are the observed states; four
    integration steps (NFE4) at inference. The learning rate is the from-scratch one of `dit_fm.yaml`
    (1e-4); the fine-tuning recipe starts from RTPolicy's RoboTwin2 pretraining at 2e-5.

    The trajectory is `[state(t-2), state(t-1), state(t), action(t), ..., action(t + horizon - n_obs_steps - 1)]`:
    the state prefix is the condition, the actions are generated. RTPolicy's RoboTwin2 recipe predicts
    future states instead of actions; NexArm actions are joint targets in the state's units, so the
    generated part is the recorded action. State and action are scaled to [-1, 1] by their min/max, as
    RTPolicy's range normalizer does.

    Args:
        n_obs_steps: State history length (the trajectory prefix). Images are loaded for the same steps
            and only the latest frame is used.
        horizon: Trajectory length, state prefix included.
        n_action_steps: Actions executed from each generated chunk before predicting again.
        camera_keys: Image features in the order the model sees them. Empty means the order of
            `input_features`.
        vision_backbone: Hub id or folder of the DINOv3 ConvNeXt weights.
        vision_backbone_config: Architecture of the backbone (`hidden_sizes`, `depths`, ...). Filled from
            `vision_backbone` when the policy is first built, so a checkpoint rebuilds it offline.
        freeze_vision: Keep the backbone frozen (RTPolicy trains only the fuser, adapter and DiT).
        fuser_depth: Pairs of per-view and cross-view attention layers in the multi-view fuser.
        fuser_num_heads: Attention heads of the fuser; must divide the backbone's last hidden size.
        fuser_mlp_ratio: Feed-forward width of the fuser as a multiple of the backbone's last hidden size.
        adapter_shape_out: Token grid every view is compressed to.
        adapter_dim_out: Channels of the compressed visual tokens.
        adapter_conv_num: Residual downsampling blocks of the adapter (2, 3, 5 or 6).
        hidden_size: DiT width.
        depth: DiT blocks.
        num_heads: DiT attention heads.
        num_inference_steps: Euler steps from noise to the trajectory (the paper's NFE).
        num_train_timesteps: Buckets the flow time is discretized into for the timestep embedding.
        noise_beta_alpha: Alpha of the Beta distribution flow times are drawn from during training.
        noise_beta_beta: Beta of that distribution.
        noise_s: Flow time `t = (noise_s - u) / noise_s` for `u ~ Beta(alpha, beta)`.
        bf16_autocast: Run the vision tower and the DiT under bf16 autocast on CUDA, as RTPolicy trains.
        vision_runtime: How inference runs the vision backbone on CUDA; training always runs it in PyTorch.
            `eager`: in PyTorch, as in training. `tensorrt`: as an fp16 TensorRT engine, built on the first
            chunk (about 30 s) and cached per GPU; needs the `rtpolicy_tensorrt` extra. On an RTX 5050 with
            three 480 x 640 views it cuts a chunk from 80 to 61 ms.
        optimizer_lr: AdamW learning rate.
        optimizer_betas: AdamW betas.
        optimizer_eps: AdamW epsilon.
        optimizer_weight_decay: AdamW weight decay.
        optimizer_grad_clip_norm: Gradient norm clipping.
        scheduler_warmup_steps: Linear warmup steps before the cosine decay (RTPolicy: 5 % of training).
        scheduler_decay_steps: Length of the cosine decay; shortened to `--steps` when that is smaller.
        scheduler_decay_lr: Learning rate at the end of the decay.
    """

    n_obs_steps: int = 3
    horizon: int = 32
    n_action_steps: int = 29
    camera_keys: list[str] = field(default_factory=list)

    vision_backbone: str = "facebook/dinov3-convnext-base-pretrain-lvd1689m"
    vision_backbone_config: dict[str, Any] | None = None
    freeze_vision: bool = True
    fuser_depth: int = 1
    fuser_num_heads: int = 16
    fuser_mlp_ratio: float = 2.0
    adapter_shape_out: tuple[int, int] = (2, 2)
    adapter_dim_out: int = 1024
    adapter_conv_num: int = 2

    hidden_size: int = 2048
    depth: int = 8
    num_heads: int = 32
    num_inference_steps: int = 4
    num_train_timesteps: int = 1000
    noise_beta_alpha: float = 1.5
    noise_beta_beta: float = 1.0
    noise_s: float = 0.999
    bf16_autocast: bool = True
    vision_runtime: str = "eager"

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MIN_MAX,
            "ACTION": NormalizationMode.MIN_MAX,
        }
    )

    optimizer_lr: float = 1e-4
    optimizer_betas: tuple[float, float] = (0.95, 0.999)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-6
    optimizer_grad_clip_norm: float = 1.0
    scheduler_warmup_steps: int = 1500
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 0.0

    def __post_init__(self) -> None:
        """Validate the trajectory, model and training options."""
        super().__post_init__()
        if self.n_obs_steps < 1:
            raise ValueError(f"`n_obs_steps` must be positive. Got {self.n_obs_steps}.")
        if self.horizon <= self.n_obs_steps:
            raise ValueError(f"`horizon` must exceed `n_obs_steps`={self.n_obs_steps}. Got {self.horizon}.")
        if not 1 <= self.n_action_steps <= self.chunk_size:
            raise ValueError(
                f"`n_action_steps` must be in [1, horizon - n_obs_steps = {self.chunk_size}]. "
                f"Got {self.n_action_steps}."
            )
        if self.num_inference_steps < 1:
            raise ValueError(f"`num_inference_steps` must be positive. Got {self.num_inference_steps}.")
        if self.adapter_conv_num not in (2, 3, 5, 6):
            raise ValueError(f"`adapter_conv_num` must be 2, 3, 5 or 6. Got {self.adapter_conv_num}.")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"`hidden_size` {self.hidden_size} must be divisible by `num_heads` {self.num_heads}."
            )
        if not 0.0 < self.noise_s <= 1.0:
            raise ValueError(f"`noise_s` must be in (0, 1]. Got {self.noise_s}.")
        if self.vision_runtime not in ("eager", "tensorrt"):
            raise ValueError(f"`vision_runtime` must be 'eager' or 'tensorrt'. Got {self.vision_runtime!r}.")

    @property
    def chunk_size(self) -> int:
        """Actions generated per forward pass: the trajectory after the state prefix."""
        return self.horizon - self.n_obs_steps

    @property
    def ordered_camera_keys(self) -> list[str]:
        """Image feature keys in the order the model expects its views."""
        return list(self.camera_keys) or list(self.image_features)

    def validate_features(self) -> None:
        """Require a state and an action of the same size and at least one camera."""
        state, action = self.robot_state_feature, self.action_feature
        if state is None:
            raise ValueError("RTPolicy needs an `observation.state` input feature.")
        if action is None:
            raise ValueError("RTPolicy needs an `action` output feature.")
        if state.shape != action.shape:
            raise ValueError(
                f"RTPolicy generates one trajectory of states then actions, so their shapes must match: "
                f"state {state.shape}, action {action.shape}."
            )
        if not self.image_features:
            raise ValueError("RTPolicy needs at least one image input feature.")
        unknown = [key for key in self.camera_keys if key not in self.image_features]
        if unknown:
            raise ValueError(f"`camera_keys` {unknown} are not image features: {list(self.image_features)}")

    @property
    def observation_delta_indices(self) -> list[int]:
        """The last `n_obs_steps` observations, the current one included."""
        return list(range(1 - self.n_obs_steps, 1))

    @property
    def action_delta_indices(self) -> list[int]:
        """The current action and the next `chunk_size - 1`."""
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        """Rewards are not used."""
        return None

    def get_optimizer_preset(self) -> AdamWConfig:
        """AdamW of RTPolicy's recipe."""
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> CosineDecayWithWarmupSchedulerConfig:
        """Linear warmup, then cosine decay."""
        return CosineDecayWithWarmupSchedulerConfig(
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
        )
