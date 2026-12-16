"""LeRobot configuration for DEM policies."""

from dataclasses import dataclass, field

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamWConfig, CosineDecayWithWarmupSchedulerConfig

VISION_ENCODERS = ("dinov3_convnext_base", "dinov3_vit_base")
HEAD_SIZES = ("small", "new100m", "large")
INFERENCE_NOISE = ("random", "fixed", "zero")
ACTION_PARAMS = ("velocity", "action", "curve", "curve_vel")
CLOCKS = ("uniform", "global", "conditioned", "obs")
CLOCK_OVERRIDES = ("none", "uniform", "demo_mean")


@PreTrainedConfig.register_subclass("dem")
@dataclass
class DEMConfig(PreTrainedConfig):
    """DEM (DINOv3 ConvNeXt-B vision, frozen NeoBERT language, MeanFlow action head) as a LeRobot policy.

    The model defaults are the paper's final configuration (the `dem` package README): stage-3 ConvNeXt
    tokens at 256 px fine-tuned with the head, 32 NeoBERT tokens, the 107M `new100m` head, one-step
    MeanFlow sampling, dispersive weight 0.25 and `ratio_r_eq_t = 0.5`, with the vision encoder under bf16
    autocast and the head and loss in fp32. Two defaults differ, because a run with the paper's recipe
    ignored the instruction and the state on NexArm stack-bowls and its MeanFlow error stayed unstable
    until the learning rate had decayed (the plugin README has the numbers):

    - `global_conditioning` feeds the instruction and the state into every head block through AdaLN
      (`head_dem.GlobalCondMeanFlowHead`), on top of the paper's cross-attention. `false` is the paper.
    - The learning rates are half the paper's (5e-5 head, 2.5e-5 vision) with a 2000-step warmup. The
      paper's are `--policy.optimizer_lr=1e-4 --policy.optimizer_vision_lr=5e-5 --policy.scheduler_warmup_steps=0`.

    State and action are z-scored by LeRobot's normalizer, so the `dem` model's own normalizers stay the
    identity. The paper's two-stage scheme (q01/q99 scaling, then z-scoring) is an affine map per
    dimension, which makes it the same as z-scoring the raw values.

    Args:
        chunk_size: Actions predicted per forward pass (DEM's `chunk`).
        n_action_steps: Actions executed from each chunk before predicting again (open-loop steps).
        camera_keys: Image features in the order the model sees them. Empty means the order of
            `input_features`.
        image_size: Side of the square frames fed to the vision encoder.
        vision_encoder: `dinov3_convnext_base` (paper) or `dinov3_vit_base` (the vision ablation, needs timm).
        vision_model_name: Hub id or timm name of the encoder; None is the encoder's default.
        vision_feature_stage: ConvNeXt tokens from `stage3` (16 x 16 x 512 at 256 px) or `final`.
        freeze_vision: Keep the vision encoder frozen instead of fine-tuning it with the head.
        vision_bf16_autocast: Run the vision encoder under bf16 autocast on CUDA.
        language_model: Hub id or folder of the language encoder.
        language_backend: `neobert` (the in-package NeoBERT port) or `hf` (any Hugging Face encoder).
        max_language_tokens: Instruction tokens kept, special tokens included.
        head_size: MeanFlow head configuration, `small`, `new100m` (paper) or `large`.
        ratio_r_eq_t: Fraction of training samples with `r = t` (plain flow matching).
        dispersive_weight: Weight of the dispersive regularizer on the mid-head hidden state.
        dispersive_tau: Temperature of the dispersive regularizer.
        num_inference_steps: MeanFlow steps per action chunk (the paper uses 1).
        inference_noise: Initial noise of each sampled chunk. `random` (the paper) draws fresh noise per
            chunk, so consecutive chunks can land in different modes and the arm jumps where one chunk
            hands over to the next. `fixed` draws one noise per episode (at `reset()`) and reuses it, and
            `zero` starts from the mean of the noise; both make the chunk a function of the observation
            alone. An inference option: set it at rollout, no retraining.
        temporal_ensemble_coeff: ACT-style temporal ensembling (`ACTTemporalEnsembler`): predict a chunk on
            every step and execute the exponentially weighted mean of every chunk's prediction for that
            step (weights `exp(-coeff * i)`, `i = 0` the oldest; 0.01 in ACT). None turns it off; on needs
            `n_action_steps=1`. An inference option, like `inference_noise`.
        global_conditioning: Also condition every head block on the instruction and the state through
            AdaLN. Checkpoints trained without it need `false`.
        num_language_queries: Learned queries pooling the instruction tokens for `global_conditioning`.
        history_buckets: Past-action context (TEMPO-ACT): the last `history_buckets * history_bucket_frames`
            actions, averaged per bucket of `history_bucket_frames`, enter the head as extra cross-attention
            tokens and through AdaLN. 0 turns it off. Needs `global_conditioning`. In a rollout the policy
            remembers the actions `select_action` returned since `reset()`, so it needs the synchronous engine.
        history_bucket_frames: Frames averaged into one history bucket (20 = 1 s at 20 fps).
        history_dropout: Fraction of training samples whose whole history is hidden, so the policy still
            acts without it and cannot lean on it alone.
        camera_dropout_keys: Cameras whose tokens are hidden from the head in a random fraction of training
            samples (whole-view masking, M3). Needs `global_conditioning`.
        camera_dropout_prob: Probability, per sample and camera in `camera_dropout_keys`, of hiding that view.
        hidden_camera_keys: Cameras hidden from the head at every inference call, such as a view whose camera
            has moved since the data was recorded. Set it at rollout (`--policy.hidden_camera_keys=[...]`) on
            a checkpoint that had these views in `camera_dropout_keys`, so it learned to act without them.
            The camera still has to be connected. Needs `global_conditioning`.
        env_state_as_proprio: Append `observation.environment_state` (such as an encoded conveyor speed) to the
            state the head reads, through cross-attention and AdaLN.
        action_param: What the head outputs (research, see `curve_clock.py`). `velocity` is the paper: the
            MeanFlow average velocity. `action` outputs the clean chunk and converts it to the velocity
            `u = (z - x) / t` (pixel MeanFlow's x-prediction). `curve` outputs the chunk as a cubic curve over
            progress read through a monotone clock (via x-prediction). `curve_vel` (Clock-DEM v2) uses a
            singularity-free hybrid MeanFlow velocity `u = t * (z - x) + (1 - t^2) * v_aux` with an
            observation-only clock, avoiding `1 / t` spikes while keeping exact spline decoding at `t = 1`.
            `action`, `curve` and `curve_vel` need `global_conditioning`.
        curve_ctrl_points: Control points of the `curve` / `curve_vel` spline (4 to `chunk_size`).
        curve_exclude_dims: Action dimensions excluded from the spline + clock (e.g. `[7]` or `[-1]` for a
            binary gripper), predicted directly without spline smoothing. Negative indices are allowed. When
            set and `clock_dim_weights` is empty, `demo_clock` automatically zeros out excluded dims.
        curve_phase_direct: Couple excluded direct channels (such as the binary gripper) to the continuous
            clock phase via a zero-ringing piecewise-linear hat basis (`linear_basis`), so phase servoing
            shifts discrete events in lockstep with arm motion.
        clock: `uniform` (no clock), `global` (one learned clock for every observation), `conditioned`
            (pooled from noisy action tokens, `curve` only) or `obs` (dedicated observation-only cross-attention
            + joint-knot MLP reading context and global conditioning, works with `curve` and `curve_vel`).
        clock_knots: Logits of a learned clock (2 to `chunk_size - 1`); `chunk_size - 1` is SECD's free clock.
        clock_horizon_min: Lower bound on the clock's final progress `phi[-1]` in `(0, 1]`. `1.0` keeps the
            clamped `[0, 1]` clock; values `< 1.0` (e.g. `0.25`) let a learned clock predict an unclamped
            endpoint progress `alpha` in `(clock_horizon_min, 1.0)` to modulate how much of the spatial curve
            a chunk traverses.
        clock_override: Inference only: replace the learned clock by the `uniform` one or the running mean
            of the demonstration clocks seen in training (`demo_mean`). `none` keeps it.
        clock_t_floor: Lower bound on `t` in `u = (z - x) / t` (0.05 as in pixel MeanFlow / JiT to avoid
            `1 / t^2` JVP spikes near `t = 0`).
        clock_dim_weights: Optional diagonal weights `W` (length `action_dim`) applied to normalized action
            differences in `demo_clock` (e.g. `0` for a binary gripper). Empty uses the identity `W = I`.
        action_mse_weight: Weight of the MSE between the one-step sample (at `r = 0, t = 1`) and the
            demonstrated chunk. Works with every `action_param`.
        clock_align_weight: Weight of SECD's clock alignment (MSE to the demonstration clock), on the
            one-step sample. Needs a learned clock.
        curve_align_weight: Weight of SECD's curve alignment (MSE to the demonstration resampled at uniform
            progress), on the one-step sample. Needs `action_param=curve`.
        phase_servo: Enable Dual-Rate Phase-Locked Execution (`FastPhaseServo` + `PhaseLockRuntime`), where
            the slow MeanFlow head generates continuous spline geometry and the fast servo tracks live
            visual/proprio phase at control rate. Needs `action_param="curve_vel"`.
        phase_servo_obs_deltas: Future frame offsets loaded during training to synthesize desynchronized
            closed-loop tracking, pause, latency skip, and off-curve negative regimes.
        phase_servo_image_size: Square resolution used by `FastVisualMotionEncoder`.
        phase_servo_hidden_dim: Hidden width of `FastPhaseServo` (anchor projection uses `hidden_dim // 2`).
        phase_servo_max_correction: Maximum phase adjustment magnitude `delta_s` per servo step.
        phase_servo_loss_weight: Multiplier on the `FastPhaseServo` training loss.
        phase_servo_replan_phase_ratio: Replan once current phase reaches `ratio * alpha` after `min_steps`.
        phase_servo_replan_err_threshold: Adaptive replan threshold on predicted off-curve residual (0 = off).
        phase_servo_min_steps: Minimum control steps on a curve before phase/error replan triggers can fire.
        phase_servo_max_steps: Hard upper cap on control steps executed on one curve before replanning.
        phase_servo_latency_steps: Simulated async slow-planner latency in control steps during `select_action`.
        freeze_slow_planner: Freeze `self.model` (vision, language, slow MeanFlow head) during Stage-2
            training of `FastPhaseServo` on an existing slow checkpoint.
        default_task: Instruction used when a batch has no task.
        optimizer_lr: Learning rate of the action head.
        optimizer_vision_lr: Learning rate of the vision encoder (and of the language encoder if trained).
        optimizer_betas: AdamW betas.
        optimizer_weight_decay: AdamW weight decay.
        optimizer_grad_clip_norm: Gradient norm clipping.
        scheduler_warmup_steps: Linear warmup steps before the cosine decay.
        scheduler_decay_steps: Length of the cosine decay; shortened to `--steps` when that is smaller.
        scheduler_decay_lr: Head learning rate at the end of the decay; every group decays by the same factor.
    """

    chunk_size: int = 16
    n_action_steps: int = 8
    camera_keys: list[str] = field(default_factory=list)
    image_size: int = 256

    vision_encoder: str = "dinov3_convnext_base"
    vision_model_name: str | None = None
    vision_feature_stage: str = "stage3"
    freeze_vision: bool = False
    vision_bf16_autocast: bool = True

    language_model: str = "chandar-lab/NeoBERT"
    language_backend: str = "neobert"
    max_language_tokens: int = 32

    head_size: str = "new100m"
    ratio_r_eq_t: float = 0.5
    dispersive_weight: float = 0.25
    dispersive_tau: float = 0.5
    num_inference_steps: int = 1
    inference_noise: str = "random"
    temporal_ensemble_coeff: float | None = None
    global_conditioning: bool = True
    num_language_queries: int = 4
    history_buckets: int = 0
    history_bucket_frames: int = 20
    history_dropout: float = 0.2
    camera_dropout_keys: list[str] = field(default_factory=list)
    camera_dropout_prob: float = 0.3
    hidden_camera_keys: list[str] = field(default_factory=list)
    env_state_as_proprio: bool = False

    action_param: str = "velocity"
    curve_ctrl_points: int = 12
    curve_exclude_dims: list[int] = field(default_factory=list)
    curve_phase_direct: bool = False
    clock: str = "uniform"
    clock_knots: int = 5
    clock_horizon_min: float = 1.0
    clock_override: str = "none"
    clock_t_floor: float = 0.05
    clock_dim_weights: list[float] = field(default_factory=list)
    action_mse_weight: float = 0.0
    clock_align_weight: float = 0.0
    curve_align_weight: float = 0.0

    phase_servo: bool = False
    phase_servo_obs_deltas: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4, 5, 6, 7, 8])
    phase_servo_image_size: int = 64
    phase_servo_hidden_dim: int = 256
    phase_servo_max_correction: float = 0.35
    phase_servo_max_step_delta: float = 0.04
    phase_servo_delta_l1_weight: float = 0.05
    phase_servo_loss_weight: float = 1.0
    phase_servo_replan_phase_ratio: float = 0.50
    phase_servo_replan_err_threshold: float = 0.0
    phase_servo_min_steps: int = 2
    phase_servo_max_steps: int = 12
    phase_servo_latency_steps: int = 0
    phase_servo_latency_predispatch: bool = False
    freeze_slow_planner: bool = False

    default_task: str | None = None

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ENV": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    optimizer_lr: float = 5e-5
    optimizer_vision_lr: float = 2.5e-5
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_weight_decay: float = 1e-4
    optimizer_grad_clip_norm: float = 1.0
    scheduler_warmup_steps: int = 2000
    scheduler_decay_steps: int = 100_000
    scheduler_decay_lr: float = 0.0

    def __post_init__(self) -> None:
        """Validate the chunking, model and training options."""
        super().__post_init__()
        if self.chunk_size < 1:
            raise ValueError(f"`chunk_size` must be positive. Got {self.chunk_size}.")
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
        if self.num_inference_steps < 1:
            raise ValueError(f"`num_inference_steps` must be positive. Got {self.num_inference_steps}.")
        if self.inference_noise not in INFERENCE_NOISE:
            raise ValueError(
                f"`inference_noise` must be one of {INFERENCE_NOISE}. Got {self.inference_noise!r}."
            )
        if self.temporal_ensemble_coeff is not None and self.n_action_steps != 1:
            raise ValueError(
                "`temporal_ensemble_coeff` needs `n_action_steps=1`: the ensemble needs a chunk every step. "
                f"Got n_action_steps={self.n_action_steps}."
            )
        if self.num_language_queries < 1:
            raise ValueError(f"`num_language_queries` must be positive. Got {self.num_language_queries}.")
        if not 0.0 <= self.ratio_r_eq_t <= 1.0:
            raise ValueError(f"`ratio_r_eq_t` must be in [0, 1]. Got {self.ratio_r_eq_t}.")
        if self.scheduler_warmup_steps < 0 or self.scheduler_decay_steps < 1:
            raise ValueError("`scheduler_warmup_steps` must be >= 0 and `scheduler_decay_steps` >= 1.")
        if self.history_buckets < 0 or self.history_bucket_frames < 1:
            raise ValueError("`history_buckets` must be >= 0 and `history_bucket_frames` >= 1.")
        for name in ("history_dropout", "camera_dropout_prob"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"`{name}` must be in [0, 1]. Got {getattr(self, name)}.")
        if (
            self.history_buckets or self.camera_dropout_keys or self.hidden_camera_keys
        ) and not self.global_conditioning:
            raise ValueError(
                "`history_buckets`, `camera_dropout_keys` and `hidden_camera_keys` need `global_conditioning=true`."
            )
        for name, allowed in (
            ("action_param", ACTION_PARAMS),
            ("clock", CLOCKS),
            ("clock_override", CLOCK_OVERRIDES),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"`{name}` must be one of {allowed}. Got {getattr(self, name)!r}.")
        if self.action_param != "velocity" and not self.global_conditioning:
            raise ValueError("`action_param` other than `velocity` needs `global_conditioning=true`.")
        is_curve = self.action_param in ("curve", "curve_vel")
        if is_curve and not 4 <= self.curve_ctrl_points <= self.chunk_size:
            raise ValueError(f"`curve_ctrl_points` must be in [4, chunk_size]. Got {self.curve_ctrl_points}.")
        learned_clock = is_curve and self.clock != "uniform"
        if self.clock != "uniform" and not is_curve:
            raise ValueError("A learned `clock` needs `action_param=curve` or `curve_vel`.")
        if self.action_param == "curve_vel" and self.clock == "conditioned":
            raise ValueError(
                "`action_param=curve_vel` needs an observation-only clock (`uniform`, `global` or `obs`), "
                "not `conditioned`."
            )
        if learned_clock and not 2 <= self.clock_knots <= self.chunk_size - 1:
            raise ValueError(f"`clock_knots` must be in [2, chunk_size - 1]. Got {self.clock_knots}.")
        if not 0.0 < self.clock_horizon_min <= 1.0:
            raise ValueError(f"`clock_horizon_min` must be in (0, 1]. Got {self.clock_horizon_min}.")
        if self.clock_horizon_min < 1.0 and not learned_clock:
            raise ValueError("`clock_horizon_min < 1.0` needs a learned clock.")
        if self.curve_exclude_dims and not is_curve:
            raise ValueError("`curve_exclude_dims` needs `action_param=curve` or `curve_vel`.")
        if self.curve_phase_direct and not is_curve:
            raise ValueError("`curve_phase_direct` needs `action_param=curve` or `curve_vel`.")
        if self.clock_override != "none" and not is_curve:
            raise ValueError("`clock_override` needs `action_param=curve` or `curve_vel`.")
        if min(self.action_mse_weight, self.clock_align_weight, self.curve_align_weight) < 0:
            raise ValueError("Loss weights must be >= 0.")
        if self.clock_align_weight > 0 and not learned_clock:
            raise ValueError(
                "`clock_align_weight` needs a learned clock "
                "(`action_param=curve` or `curve_vel`, `clock` != uniform)."
            )
        if self.curve_align_weight > 0 and not is_curve:
            raise ValueError("`curve_align_weight` needs `action_param=curve` or `curve_vel`.")
        if not 0.0 < self.clock_t_floor < 1.0:
            raise ValueError(f"`clock_t_floor` must be in (0, 1). Got {self.clock_t_floor}.")
        if self.clock_dim_weights:
            if not is_curve:
                raise ValueError("`clock_dim_weights` needs `action_param=curve` or `curve_vel`.")
            if any(w < 0 for w in self.clock_dim_weights) or not any(w > 0 for w in self.clock_dim_weights):
                raise ValueError("`clock_dim_weights` must be non-negative with at least one positive entry.")
        if self.freeze_slow_planner and not self.phase_servo:
            raise ValueError("`freeze_slow_planner` requires `phase_servo=True`.")
        if self.phase_servo:
            if self.action_param != "curve_vel":
                raise ValueError("`phase_servo` requires `action_param='curve_vel'`.")
            deltas = self.phase_servo_obs_deltas
            if len(deltas) < 2 or 0 not in deltas:
                raise ValueError("`phase_servo_obs_deltas` must have >= 2 entries and include 0.")
            if len(set(deltas)) != len(deltas) or deltas != sorted(deltas):
                raise ValueError("`phase_servo_obs_deltas` must be strictly increasing.")
            if deltas[0] < 0 or deltas[-1] >= self.chunk_size:
                raise ValueError(
                    f"`phase_servo_obs_deltas` entries must lie in [0, chunk_size={self.chunk_size})."
                )
            if self.phase_servo_image_size < 16 or self.phase_servo_hidden_dim < 16:
                raise ValueError("`phase_servo_image_size` and `phase_servo_hidden_dim` must be >= 16.")
            if not 0.0 < self.phase_servo_max_correction <= 1.0:
                raise ValueError(
                    f"`phase_servo_max_correction` must be in (0, 1]. Got {self.phase_servo_max_correction}."
                )
            if not 0.0 <= self.phase_servo_max_step_delta <= 1.0:
                raise ValueError(
                    f"`phase_servo_max_step_delta` must be in [0, 1]. Got {self.phase_servo_max_step_delta}."
                )
            if self.phase_servo_delta_l1_weight < 0.0:
                raise ValueError("`phase_servo_delta_l1_weight` must be >= 0.")
            if self.phase_servo_loss_weight < 0.0:
                raise ValueError("`phase_servo_loss_weight` must be >= 0.")
            if not 0.0 < self.phase_servo_replan_phase_ratio <= 1.0:
                raise ValueError(
                    f"`phase_servo_replan_phase_ratio` must be in (0, 1]. Got {self.phase_servo_replan_phase_ratio}."
                )
            if self.phase_servo_replan_err_threshold < 0.0:
                raise ValueError("`phase_servo_replan_err_threshold` must be >= 0.")
            if self.phase_servo_min_steps < 1 or self.phase_servo_max_steps < self.phase_servo_min_steps:
                raise ValueError(
                    "`phase_servo_min_steps` must be >= 1 and `phase_servo_max_steps` >= `phase_servo_min_steps`."
                )
            if self.phase_servo_latency_steps < 0:
                raise ValueError("`phase_servo_latency_steps` must be >= 0.")

    @property
    def history_frames(self) -> int:
        """Past actions loaded per sample for the history buckets."""
        return self.history_buckets * self.history_bucket_frames

    @property
    def ordered_camera_keys(self) -> list[str]:
        """Image feature keys in the order the model expects its views."""
        return list(self.camera_keys) or list(self.image_features)

    def validate_features(self) -> None:
        """Require a state, an action and at least one camera; `camera_keys` must be image features."""
        if self.robot_state_feature is None:
            raise ValueError("DEM needs an `observation.state` input feature.")
        if self.action_feature is None:
            raise ValueError("DEM needs an `action` output feature.")
        if not self.image_features:
            raise ValueError("DEM needs at least one image input feature.")
        unknown = [key for key in self.camera_keys if key not in self.image_features]
        if unknown:
            raise ValueError(f"`camera_keys` {unknown} are not image features: {list(self.image_features)}")
        for name in ("camera_dropout_keys", "hidden_camera_keys"):
            unused = [key for key in getattr(self, name) if key not in self.ordered_camera_keys]
            if unused:
                raise ValueError(f"`{name}` {unused} are not in the cameras {self.ordered_camera_keys}")
        if self.env_state_as_proprio and self.env_state_feature is None:
            raise ValueError("`env_state_as_proprio` needs an `observation.environment_state` input feature.")
        if self.clock_dim_weights and len(self.clock_dim_weights) != self.action_feature.shape[0]:
            raise ValueError(
                f"`clock_dim_weights` length ({len(self.clock_dim_weights)}) must match action_dim "
                f"({self.action_feature.shape[0]})."
            )
        if self.curve_exclude_dims:
            action_dim = self.action_feature.shape[0]
            resolved: list[int] = []
            for d in self.curve_exclude_dims:
                idx = d + action_dim if d < 0 else d
                if not 0 <= idx < action_dim:
                    raise ValueError(
                        f"`curve_exclude_dims` entry {d} out of range for action_dim={action_dim}."
                    )
                if idx in resolved:
                    raise ValueError(f"`curve_exclude_dims` contains duplicate index {idx}.")
                resolved.append(idx)
            if len(resolved) >= action_dim:
                raise ValueError("`curve_exclude_dims` must leave at least one curved action dimension.")

    @property
    def proprio_dim(self) -> int:
        """State width the head reads: the robot state, plus the environment state if appended."""
        dim = self.robot_state_feature.shape[0]
        if self.env_state_as_proprio:
            dim += self.env_state_feature.shape[0]
        return dim

    @property
    def observation_delta_indices(self) -> list[int] | None:
        """Multi-frame observation window when `phase_servo` is enabled; current observation otherwise."""
        return list(self.phase_servo_obs_deltas) if self.phase_servo else None

    @property
    def action_delta_indices(self) -> list[int]:
        """The `history_frames` past actions, then the current action and the next `chunk_size - 1`."""
        return list(range(-self.history_frames, self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        """Rewards are not used."""
        return None

    def get_optimizer_preset(self) -> AdamWConfig:
        """AdamW of the paper's runs; `get_optim_params` sets the per-group rates."""
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> CosineDecayWithWarmupSchedulerConfig:
        """Cosine decay (after optional warmup); each group keeps its own peak rate."""
        return CosineDecayWithWarmupSchedulerConfig(
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
        )
