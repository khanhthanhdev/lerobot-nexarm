import importlib.metadata

import pytest

pytest.importorskip("dem", reason="install the `dem` extra")
pytest.importorskip("lerobot_policy_dem", reason="install the `dem` extra")

import torch  # noqa: E402
from dem.head import MeanFlowObjective, MeanFlowTokenHead  # noqa: E402
from lerobot_policy_dem import DEMConfig  # noqa: E402
from lerobot_policy_dem.head_dem import CurveClockHead, GlobalCondMeanFlowHead  # noqa: E402
from lerobot_policy_dem.modeling_dem import _LOAD_BACKBONE_WEIGHTS, DEMPolicy  # noqa: E402
from lerobot_policy_dem.objective import SinglePassMeanFlowObjective  # noqa: E402

from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig  # noqa: E402
from lerobot.policies.factory import get_policy_class, make_pre_post_processors  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE  # noqa: E402
from lerobot.utils.import_utils import register_third_party_plugins  # noqa: E402

CAMERAS = ["observation.images.front", "observation.images.wrist"]
TASK = "Stack the bowls with red on bottom, blue in middle, and black on top."


def make_config(**overrides) -> DEMConfig:
    kwargs = {
        "input_features": {
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(6,)),
            "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 48, 64)),
            "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 48, 64)),
            "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 48, 64)),
        },
        "output_features": {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
        "camera_keys": CAMERAS,
        "device": "cpu",
    }
    kwargs.update(overrides)
    return DEMConfig(**kwargs)


def make_batch(batch_size: int = 2, chunk: int = 4) -> dict:
    batch = {key: torch.rand(batch_size, 3, 48, 64) for key in CAMERAS}
    batch[OBS_STATE] = torch.randn(batch_size, 6)
    batch[ACTION] = torch.randn(batch_size, chunk, 6)
    batch["task"] = [TASK] * batch_size
    return batch


@pytest.fixture(scope="module")
def small_policy() -> DEMPolicy:
    """A DEM policy with randomly initialised towers, a small head and 64 px frames (no weight download)."""
    token = _LOAD_BACKBONE_WEIGHTS.set(False)
    try:
        return DEMPolicy(make_config(head_size="small", image_size=64, chunk_size=4, n_action_steps=3))
    except OSError as error:
        pytest.skip(f"NeoBERT tokenizer is neither cached nor downloadable: {error}")
    finally:
        _LOAD_BACKBONE_WEIGHTS.reset(token)


def test_plugin_is_discovered():
    assert importlib.metadata.metadata("lerobot_policy_dem")["Name"] == "lerobot_policy_dem"
    register_third_party_plugins()
    assert "dem" in PreTrainedConfig.get_known_choices()
    assert PreTrainedConfig.get_choice_class("dem") is DEMConfig
    assert get_policy_class("dem") is DEMPolicy


def test_config_defaults():
    config = make_config()
    config.validate_features()
    assert config.ordered_camera_keys == CAMERAS
    assert make_config(camera_keys=[]).ordered_camera_keys == [*CAMERAS, "observation.images.top"]
    assert config.action_delta_indices == list(range(16))
    assert (config.image_size, config.head_size, config.max_language_tokens) == (256, "new100m", 32)
    assert (config.ratio_r_eq_t, config.dispersive_weight, config.num_inference_steps) == (0.5, 0.25, 1)
    assert config.global_conditioning and config.num_language_queries == 4
    optimizer = config.get_optimizer_preset()
    assert (optimizer.lr, optimizer.betas, optimizer.weight_decay, optimizer.grad_clip_norm) == (
        5e-5,
        (0.9, 0.95),
        1e-4,
        1.0,
    )
    assert optimizer.fused is None  # the fused AdamW kernel is for CUDA
    config.device = "cuda"
    assert config.get_optimizer_preset().fused is True
    config.device = "cpu"
    assert not config.compile_vision and config.context_fusion == "cross_attention"
    scheduler = config.get_scheduler_preset()
    assert (scheduler.num_warmup_steps, scheduler.peak_lr, scheduler.decay_lr) == (2000, 5e-5, 0.0)
    with pytest.raises(ValueError, match="n_action_steps"):
        make_config(n_action_steps=17)
    with pytest.raises(ValueError, match="head_size"):
        make_config(head_size="huge")
    with pytest.raises(ValueError, match="image_size"):
        make_config(image_size=0)
    with pytest.raises(ValueError, match="vision_feature_stage"):
        make_config(vision_feature_stage="stage2")
    with pytest.raises(ValueError, match="language_backend"):
        make_config(language_backend="bert")
    with pytest.raises(ValueError, match="max_language_tokens"):
        make_config(max_language_tokens=0)
    with pytest.raises(ValueError, match="dispersive_weight"):
        make_config(dispersive_weight=-0.1)
    with pytest.raises(ValueError, match="dispersive_tau"):
        make_config(dispersive_tau=0.0)
    with pytest.raises(ValueError, match="not image features"):
        make_config(camera_keys=["observation.images.side"]).validate_features()
    assert (config.history_buckets, config.camera_dropout_keys) == (0, [])
    history = make_config(history_buckets=2, history_bucket_frames=3, chunk_size=4, n_action_steps=4)
    assert history.action_delta_indices == list(range(-6, 4))
    with pytest.raises(ValueError, match="global_conditioning"):
        make_config(history_buckets=2, global_conditioning=False)
    with pytest.raises(ValueError, match="camera_dropout_keys"):
        make_config(camera_dropout_keys=["observation.images.top"]).validate_features()
    with pytest.raises(ValueError, match="hidden_camera_keys"):
        make_config(hidden_camera_keys=["observation.images.top"]).validate_features()


def test_processors_z_score_state_and_action():
    config = make_config(env_state_as_proprio=True)
    config.input_features[OBS_ENV_STATE] = PolicyFeature(type=FeatureType.ENV, shape=(2,))
    stats = {
        OBS_STATE: {"mean": torch.full((6,), 2048.0), "std": torch.full((6,), 100.0)},
        OBS_ENV_STATE: {"mean": torch.full((2,), 10.0), "std": torch.full((2,), 2.0)},
        ACTION: {"mean": torch.full((6,), 2048.0), "std": torch.full((6,), 100.0)},
    }
    preprocessor, postprocessor = make_pre_post_processors(config, dataset_stats=stats)
    observation = {
        OBS_STATE: torch.full((6,), 2148.0),
        OBS_ENV_STATE: torch.full((2,), 12.0),
        "observation.images.front": torch.rand(3, 48, 64),
    }
    processed = preprocessor(observation)
    assert torch.allclose(processed[OBS_STATE], torch.ones(1, 6))
    assert torch.allclose(processed[OBS_ENV_STATE], torch.ones(1, 2))
    assert processed["observation.images.front"].shape == (1, 3, 48, 64)  # resized inside the policy
    assert torch.allclose(postprocessor(torch.zeros(1, 6)), torch.full((1, 6), 2048.0))


def test_loss_backward_reaches_head_and_vision(small_policy):
    policy = small_policy
    policy.train()
    policy.zero_grad()
    # The output layer and the cross-attention gates start at zero, so nothing would reach the vision
    # encoder on the first step; open them as a few training steps would.
    with torch.no_grad():
        torch.nn.init.normal_(policy.model.head.out.weight, std=0.02)
        for block in policy.model.head.blocks:
            block.gate.fill_(0.1)
            torch.nn.init.normal_(block.ada_block.ada[-1].weight, std=0.02)
        torch.nn.init.normal_(policy.model.head.global_mlp[-1].weight, std=0.02)
    loss, info = policy.forward(make_batch())
    assert torch.isfinite(loss) and set(info) == {"meanflow_mse", "dispersive"}
    loss.backward()
    groups = policy.get_optim_params()
    assert len(groups) == 2 and [g["lr"] for g in groups] == [5e-5, 2.5e-5]
    for group in groups:
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in group["params"])
    head = policy.model.head
    for module in (head.global_lang_proj, head.global_lang_pool, head.global_prop_proj):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    assert all(p.grad is None for p in policy.model.language.parameters())  # frozen NeoBERT
    with pytest.raises(ValueError, match="action_delta_indices"):
        policy.forward({**make_batch(), ACTION: torch.randn(2, 6)})


def test_select_action_queues_chunks(small_policy):
    policy = small_policy
    policy.reset()
    observation = {k: v[:1] for k, v in make_batch().items() if k != ACTION}
    observation["task"] = [TASK]
    chunk = policy.predict_action_chunk(observation)
    assert chunk.shape == (1, 4, 6) and torch.isfinite(chunk).all()
    actions = [policy.select_action(observation) for _ in range(4)]
    assert all(a.shape == (1, 6) for a in actions)
    assert len(policy._action_queue) == 2  # n_action_steps=3: the fourth call predicted a new chunk


def test_inference_noise_makes_chunks_agree(small_policy):
    policy = small_policy
    observation = {k: v[:1] for k, v in make_batch().items() if k != ACTION}
    try:
        for mode in ("fixed", "zero"):
            policy.config.inference_noise = mode
            policy.reset()
            first = policy.predict_action_chunk(observation)
            assert torch.equal(policy.predict_action_chunk(observation), first), mode
            policy.reset()
            if mode == "fixed":  # a new episode draws new noise
                assert not torch.allclose(policy.predict_action_chunk(observation), first)
        policy.config.inference_noise = "random"
        assert not torch.allclose(
            policy.predict_action_chunk(observation), policy.predict_action_chunk(observation)
        )
    finally:
        policy.config.inference_noise = "random"
        policy.reset()


def test_temporal_ensemble_averages_overlapping_chunks(small_policy):
    token = _LOAD_BACKBONE_WEIGHTS.set(False)
    try:
        policy = DEMPolicy(
            make_config(
                head_size="small",
                image_size=64,
                chunk_size=4,
                n_action_steps=1,
                inference_noise="zero",
                temporal_ensemble_coeff=0.5,
            )
        )
    finally:
        _LOAD_BACKBONE_WEIGHTS.reset(token)
    policy.load_state_dict(small_policy.state_dict())
    observation = {k: v[:1] for k, v in make_batch().items() if k != ACTION}
    chunk = policy.predict_action_chunk(observation)[0]  # the same chunk every call: zero noise, same frame
    assert torch.allclose(policy.select_action(observation)[0], chunk[0], atol=1e-5)
    # Step 1 is chunk 0's second action (weight exp(0) = 1) averaged with chunk 1's first (exp(-0.5)).
    w = torch.exp(torch.tensor(-0.5))
    expected = (chunk[1] + w * chunk[0]) / (1 + w)
    assert torch.allclose(policy.select_action(observation)[0], expected, atol=1e-5)
    with pytest.raises(ValueError, match="n_action_steps=1"):
        make_config(temporal_ensemble_coeff=0.01, n_action_steps=8)


def test_save_and_load_round_trip(small_policy, tmp_path):
    small_policy.save_pretrained(tmp_path)
    loaded = DEMPolicy.from_pretrained(tmp_path)
    assert _LOAD_BACKBONE_WEIGHTS.get() is True
    saved = small_policy.state_dict()
    for name, tensor in loaded.state_dict().items():
        assert torch.equal(tensor, saved[name]), name
    observation = {k: v[:1] for k, v in make_batch().items() if k != ACTION}
    torch.manual_seed(0)
    expected = small_policy.predict_action_chunk(observation)
    torch.manual_seed(0)
    assert torch.allclose(loaded.predict_action_chunk(observation), expected, atol=1e-5)


def make_heads() -> tuple[MeanFlowTokenHead, GlobalCondMeanFlowHead]:
    torch.manual_seed(0)
    kwargs = {"dim": 64, "depth": 2, "heads": 4}
    base = MeanFlowTokenHead(32, 48, 6, 6, 4, **kwargs)
    with torch.no_grad():  # open the zero-initialised output, AdaLN and gate layers, as training would
        torch.nn.init.normal_(base.out.weight, std=0.1)
        for block in base.blocks:
            block.gate.fill_(0.5)
            torch.nn.init.normal_(block.ada_block.ada[-1].weight, std=0.1)
    global_head = GlobalCondMeanFlowHead(32, 48, 6, 6, 4, **kwargs)
    missing, unexpected = global_head.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(name.startswith("global_") for name in missing)
    return base, global_head


def make_cond(batch_size: int = 3) -> dict:
    mask = torch.ones(batch_size, 10, dtype=torch.bool)
    mask[:, 7:] = False
    return {
        "vis_tokens": torch.randn(batch_size, 20, 32),
        "lang_tokens": torch.randn(batch_size, 10, 48),
        "lang_mask": mask,
        "proprio": torch.randn(batch_size, 6),
    }


def test_global_head_starts_as_the_paper_head():
    base, global_head = make_heads()
    z, r, t, cond = torch.randn(3, 4, 6), torch.rand(3) * 0.5, 0.5 + torch.rand(3) * 0.5, make_cond()
    assert torch.allclose(global_head(z, r, t, cond), base(z, r, t, cond), atol=1e-6)


def test_global_head_reads_instruction_and_state():
    _, head = make_heads()
    with torch.no_grad():
        torch.nn.init.normal_(head.global_mlp[-1].weight, std=0.1)
        for block in head.blocks:
            block.gate.zero_()  # cut the cross-attention path: only AdaLN can carry the condition
    z, r, t, cond = torch.randn(3, 4, 6), torch.rand(3) * 0.5, 0.5 + torch.rand(3) * 0.5, make_cond()
    out = head(z, r, t, cond)
    other_lang = {**cond, "lang_tokens": cond["lang_tokens"].flip(0)}
    other_state = {**cond, "proprio": cond["proprio"].flip(0)}
    assert (head(z, r, t, other_lang) - out).abs().mean() > 1e-3
    assert (head(z, r, t, other_state) - out).abs().mean() > 1e-3
    padded = {**cond, "lang_tokens": cond["lang_tokens"].clone()}
    padded["lang_tokens"][:, 7:] = 100.0  # masked positions must not matter
    assert torch.allclose(head(z, r, t, padded), out, atol=1e-5)
    # The MeanFlow target differentiates the head with forward-mode AD.
    _, tangent = torch.func.jvp(
        lambda z_, r_, t_: head(z_, r_, t_, cond),
        (z, r, t),
        (torch.ones_like(z), torch.zeros_like(r), torch.ones_like(t)),
    )
    assert torch.isfinite(tangent).all()


@pytest.fixture(scope="module")
def history_policy() -> DEMPolicy:
    """`small_policy` with 2 history buckets of 3 frames and the top view hidden at random in training."""
    token = _LOAD_BACKBONE_WEIGHTS.set(False)
    try:
        return DEMPolicy(
            make_config(
                camera_keys=[*CAMERAS, "observation.images.top"],
                camera_dropout_keys=["observation.images.top"],
                camera_dropout_prob=0.5,
                history_buckets=2,
                history_bucket_frames=3,
                head_size="small",
                image_size=64,
                chunk_size=4,
                n_action_steps=3,
            )
        )
    except OSError as error:
        pytest.skip(f"NeoBERT tokenizer is neither cached nor downloadable: {error}")
    finally:
        _LOAD_BACKBONE_WEIGHTS.reset(token)


def test_history_matches_between_training_and_rollout(history_policy):
    policy = history_policy
    past = torch.randn(1, 6, 6)
    is_pad = torch.tensor([[True, True, False, False, False, False]])  # the episode started 4 frames ago
    trained = policy._history_buckets(past, is_pad)
    # Padded frames must not enter the means: bucket 0 is frame 2 alone, bucket 1 frames 3-5.
    assert torch.allclose(trained["history"][0, 0], past[0, 2])
    assert torch.allclose(trained["history"][0, 1], past[0, 3:].mean(dim=0))
    assert trained["history_mask"].tolist() == [[True, True]]

    policy.reset()
    policy._past_actions.extend(past[:, 2:].unbind(dim=1))  # what select_action returned, oldest first
    recorded = policy._recorded_history(1)
    assert torch.allclose(recorded["history"], trained["history"])
    assert torch.equal(recorded["history_mask"], trained["history_mask"])
    policy.reset()
    assert policy._recorded_history(1)["history_mask"].tolist() == [[False, False]]


def test_history_policy_trains_and_remembers_its_actions(history_policy):
    policy = history_policy
    policy.train()
    policy.zero_grad()
    head = policy.model.head
    with torch.no_grad():  # open the zero-initialised layers, as a few training steps would
        torch.nn.init.normal_(head.out.weight, std=0.02)
        torch.nn.init.normal_(head.global_history_mlp[-1].weight, std=0.02)
        for block in head.blocks:
            block.gate.fill_(0.1)
            torch.nn.init.normal_(block.ada_block.ada[-1].weight, std=0.02)
    batch = make_batch(chunk=10)  # 6 past actions + a 4-step chunk
    batch["observation.images.top"] = torch.rand(2, 3, 48, 64)
    batch[f"{ACTION}_is_pad"] = torch.zeros(2, 10, dtype=torch.bool)
    loss, _ = policy.forward(batch)
    loss.backward()
    for module in (head.history_proj, head.global_history_mlp):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    with pytest.raises(ValueError, match="action_delta_indices"):
        policy.forward(make_batch(chunk=4))

    policy.reset()
    observation = {k: v[:1] for k, v in batch.items() if k not in (ACTION, f"{ACTION}_is_pad")}
    observation["task"] = [TASK]
    returned = [policy.select_action(observation) for _ in range(7)]
    assert len(policy._past_actions) == 6  # the last 6 returned actions, oldest first
    assert all(torch.equal(a, b) for a, b in zip(policy._past_actions, returned[1:], strict=True))
    policy.reset()
    assert len(policy._past_actions) == 0


def test_hidden_camera_is_ignored_at_inference(history_policy):
    policy = history_policy
    head = policy.model.head
    with torch.no_grad():  # open the zero-initialised layers, as training would
        torch.nn.init.normal_(head.out.weight, std=0.02)
        for block in head.blocks:
            block.gate.fill_(0.1)
            torch.nn.init.normal_(block.ada_block.ada[-1].weight, std=0.02)
    observation = {key: torch.rand(1, 3, 48, 64) for key in [*CAMERAS, "observation.images.top"]}
    observation[OBS_STATE] = torch.randn(1, 6)
    observation["task"] = [TASK]
    other_top = {**observation, "observation.images.top": torch.rand(1, 3, 48, 64)}

    def chunk(batch: dict) -> torch.Tensor:
        policy.reset()
        torch.manual_seed(0)  # the same noise draw for every call
        return policy.predict_action_chunk(batch)

    assert not torch.allclose(chunk(observation), chunk(other_top))  # the top view is read
    policy.config.hidden_camera_keys = ["observation.images.top"]
    try:
        assert torch.allclose(chunk(observation), chunk(other_top))
    finally:
        policy.config.hidden_camera_keys = []


def test_head_reads_history_and_hides_masked_views_and_buckets():
    torch.manual_seed(0)
    head = GlobalCondMeanFlowHead(32, 48, 6, 6, 4, dim=64, depth=2, heads=4, num_history_buckets=3)
    with torch.no_grad():
        torch.nn.init.normal_(head.out.weight, std=0.1)
        torch.nn.init.normal_(head.global_history_mlp[-1].weight, std=0.1)
        for block in head.blocks:
            block.gate.fill_(0.5)
            torch.nn.init.normal_(block.ada_block.ada[-1].weight, std=0.1)
    cond = make_cond()
    cond["history"] = torch.randn(3, 3, 6)
    cond["history_mask"] = torch.tensor([[True, True, True], [False, True, True], [False, False, False]])
    cond["vis_mask"] = torch.ones(3, 20, dtype=torch.bool)
    cond["vis_mask"][:, 10:] = False  # the second of two 10-token views is hidden
    z, r, t = torch.randn(3, 4, 6), torch.rand(3) * 0.5, 0.5 + torch.rand(3) * 0.5
    out = head(z, r, t, cond)

    hidden = {**cond, "history": cond["history"].clone(), "vis_tokens": cond["vis_tokens"].clone()}
    hidden["history"][~cond["history_mask"]] = 100.0
    hidden["vis_tokens"][:, 10:] = 100.0
    assert torch.allclose(head(z, r, t, hidden), out, atol=1e-5)
    other_history = {**cond, "history": cond["history"] + 1.0}
    assert ((head(z, r, t, other_history) - out).abs().mean(dim=(1, 2)) > 1e-3).tolist() == [
        True,
        True,
        False,
    ]
    other_view = {**cond, "vis_tokens": cond["vis_tokens"].clone()}
    other_view["vis_tokens"][:, :10] += 1.0
    assert (head(z, r, t, other_view) - out).abs().mean() > 1e-3
    _, tangent = torch.func.jvp(
        lambda z_, r_, t_: head(z_, r_, t_, cond),
        (z, r, t),
        (torch.ones_like(z), torch.zeros_like(r), torch.ones_like(t)),
    )
    assert torch.isfinite(tangent).all()


def test_paper_head_without_global_conditioning():
    token = _LOAD_BACKBONE_WEIGHTS.set(False)
    try:
        policy = DEMPolicy(
            make_config(
                head_size="small", image_size=64, chunk_size=4, n_action_steps=3, global_conditioning=False
            )
        )
    except OSError as error:
        pytest.skip(f"NeoBERT tokenizer is neither cached nor downloadable: {error}")
    finally:
        _LOAD_BACKBONE_WEIGHTS.reset(token)
    assert type(policy.model.head) is MeanFlowTokenHead


def make_curve_head(**kwargs) -> CurveClockHead:
    """A small `CurveClockHead` on 8-step chunks with its zero-initialised layers opened, as training would."""
    torch.manual_seed(0)
    head = CurveClockHead(32, 48, 6, 6, 8, dim=64, depth=2, heads=4, **kwargs)
    with torch.no_grad():
        torch.nn.init.normal_(head.out.weight, std=0.1)
        torch.nn.init.normal_(head.global_mlp[-1].weight, std=0.1)
        for block in head.blocks:
            block.gate.fill_(0.5)
            torch.nn.init.normal_(block.ada_block.ada[-1].weight, std=0.1)
    return head


@pytest.mark.parametrize("action_param", ["action", "curve"])
def test_clean_chunk_head_returns_the_velocity_of_its_chunk(action_param):
    head = make_curve_head(action_param=action_param, curve_ctrl_points=6)
    z, zero, one, cond = torch.randn(3, 8, 6), torch.zeros(3), torch.ones(3), make_cond()
    # The one-step sample z - u(z, 0, 1) is the decoded chunk.
    assert torch.allclose(z - head(z, zero, one, cond), head.decode(z, zero, one, cond)["x"], atol=1e-5)
    # The MeanFlow target differentiates u = (z - x) / t in t with forward-mode AD (dem embeds t in float32).
    r, t = torch.rand(3) * 0.2, 0.3 + torch.rand(3) * 0.5
    _, jvp = torch.func.jvp(lambda t_: head(z, r, t_, cond), (t,), (torch.ones_like(t),))
    h = 1e-2
    finite = (head(z, r, t + h, cond) - head(z, r, t - h, cond)) / (2 * h)
    assert torch.allclose(jvp, finite, rtol=1e-2, atol=1e-2)
    assert jvp.abs().mean() > 0.1  # u = (z - x) / t depends on t, so a zero derivative would be wrong


def test_conditioned_clock_starts_uniform_then_reads_the_observation():
    head = make_curve_head(action_param="curve", curve_ctrl_points=6, clock="conditioned", clock_knots=3)
    reference = make_curve_head(action_param="curve", curve_ctrl_points=6)  # same weights, uniform clock
    reference.load_state_dict(head.state_dict(), strict=False)
    z, zero, one, cond = torch.randn(3, 8, 6), torch.zeros(3), torch.ones(3), make_cond()
    out = head.decode(z, zero, one, cond)
    assert torch.allclose(out["clock"], torch.linspace(0, 1, 8).expand(3, -1), atol=1e-6)
    assert torch.allclose(out["x"], reference.decode(z, zero, one, cond)["x"], atol=1e-6)
    with torch.no_grad():
        torch.nn.init.normal_(head.clock_out.weight, std=1.0)
    clock = head.decode(z, zero, one, cond)["clock"]
    other = head.decode(z, zero, one, {**cond, "proprio": cond["proprio"].flip(0)})["clock"]
    assert (clock - other).abs().max() > 1e-3
    assert torch.all(clock.diff(dim=-1) > 0) and torch.allclose(clock[:, -1], torch.ones(3))


def test_global_clock_ignores_the_observation_and_override_replaces_any_clock():
    head = make_curve_head(action_param="curve", curve_ctrl_points=6, clock="global", clock_knots=3)
    with torch.no_grad():
        head.global_clock_logits.copy_(torch.tensor([2.0, -1.0, 0.5]))
    z, zero, one, cond = torch.randn(3, 8, 6), torch.zeros(3), torch.ones(3), make_cond()
    clock = head.decode(z, zero, one, cond)["clock"]
    uniform = torch.linspace(0, 1, 8).expand(3, -1)
    assert torch.allclose(clock[0], clock[1]) and not torch.allclose(clock, uniform, atol=1e-2)
    head.eval()
    head.clock_override = "uniform"
    assert torch.allclose(head.decode(z, zero, one, cond)["clock"], uniform)
    head.clock_override = "demo_mean"
    head.demo_clock_mean.copy_(clock[0])
    assert torch.allclose(head.decode(z, zero, one, cond)["clock"], clock)
    head.train()  # overrides apply at inference only
    assert torch.allclose(head.decode(z, zero, one, cond)["clock"], clock)


def test_curve_clock_policy_trains_reads_the_speed_and_round_trips(tmp_path):
    token = _LOAD_BACKBONE_WEIGHTS.set(False)
    try:
        config = make_config(
            head_size="small",
            image_size=64,
            chunk_size=8,
            n_action_steps=4,
            action_param="curve",
            curve_ctrl_points=6,
            clock="conditioned",
            clock_knots=3,
            action_mse_weight=1.0,
            clock_align_weight=1.0,
            curve_align_weight=1.0,
            env_state_as_proprio=True,
        )
        config.input_features[OBS_ENV_STATE] = PolicyFeature(type=FeatureType.ENV, shape=(1,))
        policy = DEMPolicy(config)
    except OSError as error:
        pytest.skip(f"NeoBERT tokenizer is neither cached nor downloadable: {error}")
    finally:
        _LOAD_BACKBONE_WEIGHTS.reset(token)
    head = policy.model.head
    assert head.proprio_dim == 7
    with torch.no_grad():  # open the zero-initialised layers, as training would
        torch.nn.init.normal_(head.out.weight, std=0.02)
        torch.nn.init.normal_(head.global_mlp[-1].weight, std=0.02)
        for block in head.blocks:
            torch.nn.init.normal_(block.ada_block.ada[-1].weight, std=0.02)
    batch = make_batch(chunk=8)
    batch[OBS_ENV_STATE] = torch.randn(2, 1)
    policy.train()
    loss, info = policy.forward(batch)
    assert torch.isfinite(loss)
    assert set(info) == {"meanflow_mse", "dispersive", "action_mse", "clock_kl", "clock_align", "curve_align"}
    loss.backward()
    assert head.clock_out.weight.grad.abs().sum() > 0  # the clock alignment reaches the clock projection
    assert not torch.allclose(head.demo_clock_mean, torch.linspace(0, 1, 8))  # running demo clock moved

    observation = {k: v[:1] for k, v in batch.items() if k != ACTION}

    def chunk(model: DEMPolicy, obs: dict) -> torch.Tensor:
        torch.manual_seed(0)
        return model.predict_action_chunk(obs)

    faster = {**observation, OBS_ENV_STATE: observation[OBS_ENV_STATE] + 1.0}
    assert not torch.allclose(chunk(policy, observation), chunk(policy, faster))  # the speed is read
    flat = {**observation, OBS_ENV_STATE: observation[OBS_ENV_STATE][:, 0]}  # (B,) as well as (B, 1)
    assert torch.allclose(chunk(policy, flat), chunk(policy, observation))

    policy.save_pretrained(tmp_path)
    loaded = DEMPolicy.from_pretrained(tmp_path)
    assert torch.equal(loaded.model.head.demo_clock_mean, head.demo_clock_mean)
    assert torch.allclose(chunk(loaded, observation), chunk(policy, observation), atol=1e-5)


def test_curve_options_are_validated():
    with pytest.raises(ValueError, match="needs `action_param=curve`"):
        make_config(clock="conditioned")
    with pytest.raises(ValueError, match="learned clock"):
        make_config(action_param="curve", clock_align_weight=1.0)
    with pytest.raises(ValueError, match="curve_ctrl_points"):
        make_config(action_param="curve", curve_ctrl_points=20)
    with pytest.raises(ValueError, match="global_conditioning"):
        make_config(action_param="action", global_conditioning=False)


def make_mot_head(**kwargs) -> GlobalCondMeanFlowHead:
    """A small MoT head with its zero-initialised output and AdaLN layers opened, as training would.

    `global_mlp` stays at zero, so the observation reaches the action tokens through the joint attention only.
    """
    torch.manual_seed(0)
    head = GlobalCondMeanFlowHead(32, 48, 6, 6, 4, dim=64, depth=3, heads=4, context_fusion="mot", **kwargs)
    with torch.no_grad():
        torch.nn.init.normal_(head.out.weight, std=0.1)
        for block in head.blocks:
            torch.nn.init.normal_(block.ada[-1].weight, std=0.1)
    return head


def test_mot_head_reads_the_context_through_joint_attention():
    head = make_mot_head(num_history_buckets=3)
    assert not any("cross" in name or "gate" in name for name in head.state_dict())
    cond = make_cond()
    cond["history"] = torch.randn(3, 3, 6)
    cond["history_mask"] = torch.tensor([[True, True, True], [False, True, True], [False, False, False]])
    cond["vis_mask"] = torch.ones(3, 20, dtype=torch.bool)
    cond["vis_mask"][:, 10:] = False  # the second of two 10-token views is hidden
    z, r, t = torch.randn(3, 4, 6), torch.rand(3) * 0.5, 0.5 + torch.rand(3) * 0.5
    out = head(z, r, t, cond)

    for key in ("vis_tokens", "lang_tokens", "proprio"):
        other = {**cond, key: cond[key].clone()}
        other[key][:, :7] += 1.0  # the visible view, the unpadded instruction tokens, the state
        assert (head(z, r, t, other) - out).abs().mean() > 1e-3, key
    other_history = {**cond, "history": cond["history"] + 1.0}
    assert ((head(z, r, t, other_history) - out).abs().mean(dim=(1, 2)) > 1e-3).tolist() == [
        True,
        True,
        False,
    ]
    hidden = {key: value.clone() for key, value in cond.items()}
    hidden["vis_tokens"][:, 10:] = 100.0
    hidden["lang_tokens"][:, 7:] = 100.0
    hidden["history"][~cond["history_mask"]] = 100.0
    assert torch.allclose(head(z, r, t, hidden), out, atol=1e-5)

    # The context expert sees neither z nor (r, t), so one pass serves every head call.
    cached = {**cond, "_ctx": head.build_ctx(cond)}
    assert torch.allclose(head(z, r, t, cached), out, atol=1e-6)
    # The MeanFlow target differentiates the head along (v, 0, 1) with forward-mode AD.
    v = torch.randn_like(z)
    _, jvp = torch.func.jvp(
        lambda z_, r_, t_: head(z_, r_, t_, cond), (z, r, t), (v, torch.zeros_like(r), torch.ones_like(t))
    )
    h = 1e-2
    finite = (head(z + h * v, r, t + h, cached) - head(z - h * v, r, t - h, cached)) / (2 * h)
    assert jvp.abs().mean() > 1e-2 and torch.allclose(jvp, finite, rtol=1e-2, atol=1e-2)


def test_mot_policy_trains_and_round_trips(tmp_path):
    token = _LOAD_BACKBONE_WEIGHTS.set(False)
    try:
        policy = DEMPolicy(
            make_config(
                head_size="small", image_size=64, chunk_size=4, n_action_steps=3, context_fusion="mot"
            )
        )
    except OSError as error:
        pytest.skip(f"NeoBERT tokenizer is neither cached nor downloadable: {error}")
    finally:
        _LOAD_BACKBONE_WEIGHTS.reset(token)
    head = policy.model.head
    with torch.no_grad():  # open the zero-initialised layers, as a few training steps would
        torch.nn.init.normal_(head.out.weight, std=0.02)
        for block in head.blocks:
            torch.nn.init.normal_(block.ada[-1].weight, std=0.02)
    policy.train()
    loss, info = policy.forward(make_batch())
    assert torch.isfinite(loss) and set(info) == {"meanflow_mse", "dispersive"}
    loss.backward()
    for module in (head.context_blocks, policy.model.vision):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())

    observation = {k: v[:1] for k, v in make_batch().items() if k != ACTION}

    def chunk(model: DEMPolicy, obs: dict) -> torch.Tensor:
        torch.manual_seed(0)
        return model.predict_action_chunk(obs)

    other_view = {**observation, CAMERAS[0]: torch.rand(1, 3, 48, 64)}
    assert chunk(policy, observation).shape == (1, 4, 6)
    assert not torch.allclose(chunk(policy, observation), chunk(policy, other_view))
    policy.config.num_inference_steps = 2  # the sampler then builds the context once for both steps
    assert torch.isfinite(chunk(policy, observation)).all()
    policy.config.num_inference_steps = 1

    policy.save_pretrained(tmp_path)
    loaded = DEMPolicy.from_pretrained(tmp_path)
    assert loaded.config.context_fusion == "mot"
    assert torch.allclose(chunk(loaded, observation), chunk(policy, observation), atol=1e-5)

    with pytest.raises(ValueError, match="context_fusion"):
        make_config(context_fusion="concat")
    with pytest.raises(ValueError, match="global_conditioning"):
        make_config(context_fusion="mot", global_conditioning=False)


def test_single_pass_objective_matches_the_dem_objective():
    kwargs = {"ratio_r_eq_t": 0.5, "dispersive_weight": 0.25, "dispersive_tau": 0.5}
    x, cond = torch.randn(6, 4, 6), make_cond(6)
    # The paper's head, the globally conditioned one and a MoT head (whose context the objective builds).
    for head in (*make_heads(), make_mot_head()):
        results = []
        for objective in (MeanFlowObjective(**kwargs), SinglePassMeanFlowObjective(**kwargs)):
            torch.manual_seed(0)  # the same (r, t) and noise for both
            head.zero_grad()
            loss, aux = objective.loss(head, x, cond)
            loss.backward()
            grads = {name: p.grad.clone() for name, p in head.named_parameters() if p.grad is not None}
            results.append((loss.detach(), aux, grads))
        (loss, aux, grads), (single_loss, single_aux, single_grads) = results
        assert torch.allclose(single_loss, loss, atol=1e-6)
        assert single_aux == pytest.approx(aux, abs=1e-6) and set(aux) == {"raw_mse", "disp"}
        assert grads.keys() == single_grads.keys() and len(grads) > 20
        for name, grad in grads.items():
            assert torch.allclose(single_grads[name], grad, atol=1e-5), name
