"""LeRobot configuration for the speed-blind Belt-ODE Jacobian-coupled policy."""

from __future__ import annotations

from dataclasses import dataclass, field

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamWConfig, CosineDecayWithWarmupSchedulerConfig
from lerobot.utils.constants import OBS_ENV_STATE, OBS_STATE

VISION_ENCODERS = ("dinov3_convnext_base", "dinov3_vit_base")
HEAD_SIZES = ("small", "new100m", "large")
CONTEXT_FUSIONS = ("cross_attention", "mot")


@PreTrainedConfig.register_subclass("belt_ode")
@dataclass
class BeltODEConfig(PreTrainedConfig):
    """Speed-blind two-variable (time + belt displacement) Jacobian-coupled policy.

    The neural network (DINOv3 vision + frozen NeoBERT language + globally conditioned transformer head)
    NEVER receives the belt speed token. Given a single-frame observation `(images, state, task)`, it
    outputs four phase-indexed functions on `phi in [0, 1]`:

    - `C_arm(phi)`: cubic B-spline control points for the 7 arm joints (normalized action space).
    - `C_grip(phi)`: piecewise-linear knots for the gripper channel(s), phase-coupled with zero overshoot.
    - `rho_r(phi) >= 0`, `rho_b(phi) >= 0`: time phase rate (`1/s`) and belt-displacement phase rate (`1/m`).
    - `sigma(phi) in (-sigma_max, +sigma_max)`: signed scalar belt-tracking coupling multiplying the
      analytical Panda damped-pseudoinverse Jacobian column `J_y^#(q)` (`rad / m`).

    A parameter-free 20 Hz ODE executor integrates:

        phi_{k+1}    = phi_k + (rho_r(phi_k) + rho_b(phi_k) * |v_k|) * dt
        offset_{k+1} = offset_k + sigma(phi_k) * J_y^#(q_k) * v_track_k * dt
        a_k          = [C_arm(phi_k) + offset_k / action_std_arm, C_grip(phi_k)]

    Trained with pure 1-step deterministic MSE (no MeanFlow, no JVP, no auxiliary velocity branch).
    """

    chunk_size: int = 16
    n_action_steps: int = 8
    camera_keys: list[str] = field(default_factory=list)
    image_size: int = 224

    vision_encoder: str = "dinov3_convnext_base"
    vision_model_name: str | None = None
    vision_feature_stage: str = "stage3"
    freeze_vision: bool = False
    vision_bf16_autocast: bool = True
    compile_vision: bool = False

    language_model: str = "chandar-lab/NeoBERT"
    language_backend: str = "neobert"
    max_language_tokens: int = 32

    head_size: str = "new100m"
    num_language_queries: int = 4
    context_fusion: str = "cross_attention"
    context_bf16_autocast: bool = True
    camera_dropout_keys: list[str] = field(default_factory=list)
    camera_dropout_prob: float = 0.3
    hidden_camera_keys: list[str] = field(default_factory=list)

    # Curve + two-variable ODE parameters
    curve_ctrl_points: int = 12
    rate_knots: int = 8
    arm_dims: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4, 5, 6])
    direct_dims: list[int] = field(default_factory=lambda: [7])
    dt: float = 0.05  # 20 Hz control period (seconds)
    init_rho_r: float = 0.45  # initial time phase rate (1/s)
    init_rho_b: float = 1.0  # initial belt phase rate (1/m)
    sigma_max: float = 2.5  # max |sigma(phi)| multiple of belt velocity

    # Analytical Panda Jacobian coupling
    use_jacobian: bool = True
    belt_axis: int = 1  # world Y axis in SWEEP-Bench
    jacobian_damping: float = 0.05
    jacobian_max_norm: float = 15.0
    jacobian_update_stride: int = 1  # 1 = exact every-step Jacobian update

    # Speed decoding for the 20 Hz executor (network itself NEVER sees environment_state)
    # SWEEP-80 stores observation.environment_state = (|v| - 0.25) / 0.15
    speed_offset: float = 0.25
    speed_scale: float = 0.15
    signed_belt_speed: bool = False

    # Training loss regularization
    phi_max_target: float = 0.90
    phi_overflow_weight: float = 1.0
    sigma_reg_weight: float = 0.0
    speed_dropout_prob: float = 0.0  # optional training aug (default 0.0)

    # Online 20 Hz execution / phase-triggered replanning
    replan_phase: float = 0.85

    default_task: str | None = None

    # Keep ENV as IDENTITY so the executor recovers exact physical belt speed in m/s.
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ENV": NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    optimizer_lr: float = 5e-5
    optimizer_vision_lr: float = 2.5e-5
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_weight_decay: float = 1e-4
    optimizer_grad_clip_norm: float = 1.0
    scheduler_warmup_steps: int = 2000
    scheduler_decay_steps: int = 200_000
    scheduler_decay_lr: float = 0.0

    def __post_init__(self) -> None:
        """Validate Belt-ODE architecture and executor options."""
        super().__post_init__()
        if self.chunk_size < 4:
            raise ValueError(f"`chunk_size` must be >= 4. Got {self.chunk_size}.")
        if not 1 <= self.n_action_steps <= self.chunk_size:
            raise ValueError(
                f"`n_action_steps` must be in [1, chunk_size={self.chunk_size}]. Got {self.n_action_steps}."
            )
        if self.vision_encoder not in VISION_ENCODERS:
            raise ValueError(
                f"`vision_encoder` must be one of {VISION_ENCODERS}. Got {self.vision_encoder!r}."
            )
        if self.head_size not in HEAD_SIZES:
            raise ValueError(f"`head_size` must be one of {HEAD_SIZES}. Got {self.head_size!r}.")
        if self.context_fusion not in CONTEXT_FUSIONS:
            raise ValueError(
                f"`context_fusion` must be one of {CONTEXT_FUSIONS}. Got {self.context_fusion!r}."
            )
        if not 4 <= self.curve_ctrl_points <= self.chunk_size:
            raise ValueError(
                f"`curve_ctrl_points` must be in [4, chunk_size={self.chunk_size}]. Got {self.curve_ctrl_points}."
            )
        if self.rate_knots < 2:
            raise ValueError(f"`rate_knots` must be >= 2. Got {self.rate_knots}.")
        if self.dt <= 0.0:
            raise ValueError(f"`dt` must be positive. Got {self.dt}.")
        if self.sigma_max <= 0.0:
            raise ValueError(f"`sigma_max` must be positive. Got {self.sigma_max}.")
        if self.use_jacobian and len(self.arm_dims) != 7:
            raise ValueError(
                f"Analytical Panda Jacobian requires 7 `arm_dims`. Got {len(self.arm_dims)} ({self.arm_dims})."
            )
        if self.belt_axis not in (0, 1, 2):
            raise ValueError(f"`belt_axis` must be 0, 1, or 2. Got {self.belt_axis}.")
        if self.jacobian_update_stride < 1:
            raise ValueError(f"`jacobian_update_stride` must be >= 1. Got {self.jacobian_update_stride}.")
        if not 0.0 < self.phi_max_target <= 1.0:
            raise ValueError(f"`phi_max_target` must be in (0, 1]. Got {self.phi_max_target}.")
        if not 0.0 < self.replan_phase <= 1.0:
            raise ValueError(f"`replan_phase` must be in (0, 1]. Got {self.replan_phase}.")

    @property
    def ordered_camera_keys(self) -> list[str]:
        """Camera keys in the order their tokens enter the head."""
        if self.camera_keys:
            return list(self.camera_keys)
        return list(self.image_features)

    @property
    def proprio_dim(self) -> int:
        """Proprioception width fed into the speed-blind network (NEVER includes belt speed)."""
        state = self.robot_state_feature
        if state is None:
            raise ValueError("BeltODE requires `observation.state` in `input_features`.")
        return state.shape[0]

    @property
    def observation_delta_indices(self) -> list[int]:
        """Single-frame observation (strictly no multi-frame velocity shortcut)."""
        return [0]

    @property
    def action_delta_indices(self) -> list[int]:
        """Relative frame offsets for the action chunk."""
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        """Belt-ODE does not consume rewards."""
        return None

    def validate_features(self) -> None:
        """Require camera frames, robot state, and action features."""
        if not self.image_features:
            raise ValueError("BeltODE requires at least one image feature in `input_features`.")
        if self.robot_state_feature is None:
            raise ValueError(f"BeltODE requires `{OBS_STATE}` in `input_features`.")
        if self.action_feature is None:
            raise ValueError("BeltODE requires an `action` feature in `output_features`.")
        action_dim = self.action_feature.shape[0]
        all_dims = sorted(self.arm_dims + self.direct_dims)
        if all_dims != list(range(action_dim)):
            raise ValueError(
                f"`arm_dims` ({self.arm_dims}) + `direct_dims` ({self.direct_dims}) must partition "
                f"range({action_dim})."
            )
        unknown = [key for key in self.camera_keys if key not in self.image_features]
        if unknown:
            raise ValueError(f"`camera_keys` {unknown} not in `input_features` {list(self.image_features)}.")
        if OBS_ENV_STATE in self.input_features:
            env_shape = self.input_features[OBS_ENV_STATE].shape
            if len(env_shape) != 1 or env_shape[0] < 1:
                raise ValueError(f"Expected 1D `{OBS_ENV_STATE}` feature, got shape {env_shape}.")

    def get_optimizer_preset(self) -> AdamWConfig:
        """Return default AdamW optimizer config."""
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> CosineDecayWithWarmupSchedulerConfig:
        """Return default cosine decay with warmup scheduler config."""
        return CosineDecayWithWarmupSchedulerConfig(
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
        )
