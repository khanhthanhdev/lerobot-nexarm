import importlib.metadata

import pytest

pytest.importorskip("dem", reason="install the `dem` extra")
pytest.importorskip("lerobot_policy_dem", reason="install the `dem` extra")

import torch  # noqa: E402
from dem.head import MeanFlowTokenHead  # noqa: E402
from lerobot_policy_dem import DEMConfig  # noqa: E402
from lerobot_policy_dem.curve_clock import linear_basis  # noqa: E402
from lerobot_policy_dem.head_dem import (  # noqa: E402
    CurveClockHead,
    CurveClockVelocityHead,
    GlobalCondMeanFlowHead,
)
from lerobot_policy_dem.modeling_dem import _LOAD_BACKBONE_WEIGHTS, DEMPolicy  # noqa: E402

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
    scheduler = config.get_scheduler_preset()
    assert (scheduler.num_warmup_steps, scheduler.peak_lr, scheduler.decay_lr) == (2000, 5e-5, 0.0)
    with pytest.raises(ValueError, match="n_action_steps"):
        make_config(n_action_steps=17)
    with pytest.raises(ValueError, match="head_size"):
        make_config(head_size="huge")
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
    assert head.clock_out.bias is None  # softmax is shift-invariant, so a scalar bias would be dead
    assert head.t_floor == pytest.approx(0.05)
    assert not hasattr(make_curve_head(action_param="action", clock="conditioned"), "clock_out")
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
    # Forward-mode JVP passes cleanly through the clock MLP and clamped B-spline decoder.
    r, t = torch.rand(3) * 0.2, 0.3 + torch.rand(3) * 0.5
    _, jvp = torch.func.jvp(lambda t_: head(z, r, t_, cond), (t,), (torch.ones_like(t),))
    h = 1e-2
    finite = (head(z, r, t + h, cond) - head(z, r, t - h, cond)) / (2 * h)
    assert torch.allclose(jvp, finite, rtol=1e-2, atol=1e-2)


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

    # Eval forward must not mutate demo_clock_mean, and fully padded batches must not skew alignment.
    saved_mean = head.demo_clock_mean.clone()
    policy.eval()
    policy.forward(batch)
    assert torch.equal(head.demo_clock_mean, saved_mean)
    policy.train()
    padded_batch = {**batch, f"{ACTION}_is_pad": torch.ones(2, 8, dtype=torch.bool)}
    pad_loss, pad_info = policy.forward(padded_batch)
    assert torch.isfinite(pad_loss)
    assert pad_info["clock_align"] == 0.0 and pad_info["curve_align"] == 0.0
    assert torch.equal(head.demo_clock_mean, saved_mean)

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
    with pytest.raises(ValueError, match="clock_dim_weights"):
        make_config(clock_dim_weights=[1.0, 0.0])
    with pytest.raises(ValueError, match="clock_dim_weights"):
        make_config(action_param="curve", clock_dim_weights=[0.0, 0.0])
    with pytest.raises(ValueError, match="clock_dim_weights"):
        make_config(action_param="curve", clock_dim_weights=[1.0, 1.0]).validate_features()
    with pytest.raises(ValueError, match="observation-only clock"):
        make_config(action_param="curve_vel", clock="conditioned")
    with pytest.raises(ValueError, match="clock_horizon_min"):
        make_config(action_param="curve_vel", clock="obs", clock_horizon_min=0.0)
    with pytest.raises(ValueError, match="learned clock"):
        make_config(action_param="curve_vel", clock="uniform", clock_horizon_min=0.25)
    with pytest.raises(ValueError, match="curve_exclude_dims"):
        make_config(curve_exclude_dims=[-1])
    with pytest.raises(ValueError, match="out of range"):
        make_config(action_param="curve_vel", curve_exclude_dims=[10]).validate_features()
    with pytest.raises(ValueError, match="duplicate"):
        make_config(action_param="curve_vel", curve_exclude_dims=[5, -1]).validate_features()
    with pytest.raises(ValueError, match="at least one curved"):
        make_config(action_param="curve_vel", curve_exclude_dims=[0, 1, 2, 3, 4, 5]).validate_features()


def test_global_clock_curve_align_matches_global_clock_target():
    """For global/uniform clocks, `curve_align` resamples the target at the model's clock, not per-sample."""
    token = _LOAD_BACKBONE_WEIGHTS.set(False)
    try:
        config = make_config(
            head_size="small",
            image_size=64,
            chunk_size=8,
            n_action_steps=4,
            action_param="curve",
            curve_ctrl_points=6,
            clock="global",
            clock_knots=3,
            action_mse_weight=0.0,
            clock_align_weight=0.0,
            curve_align_weight=1.0,
            clock_dim_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        )
        policy = DEMPolicy(config)
    except OSError as error:
        pytest.skip(f"NeoBERT tokenizer is neither cached nor downloadable: {error}")
    finally:
        _LOAD_BACKBONE_WEIGHTS.reset(token)
    head = policy.model.head
    batch = make_batch(chunk=8)
    # Construct a target chunk that lies exactly on the uniform spline (linear in time) while having a huge
    # spike in dim 5 (zeroed out by clock_dim_weights) and non-uniform speed in dim 0.
    s = torch.linspace(0.0, 1.0, 8)
    target = torch.zeros(2, 8, 6)
    target[:, :, 0] = s**3  # exact cubic -> lies in uniform spline span
    with torch.no_grad():
        cond = policy._cond(batch, policy._states(batch), policy._vision_tokens(batch))
        cond["_ctx"] = head.build_ctx(cond)
        cond["_g"] = head.global_cond(cond)
        # Force head.out(h) to output `target` directly so curve = uniform_basis @ fit @ target == target.
        head.out.weight.zero_()
        head.out.bias.zero_()
    # With global_clock_logits = 0 (uniform clock), demo_curve(target, uniform_clock) == target,
    # whereas demo_curve(target, demo_clock(target)) != target (since s^3 is non-uniform in arc length).
    _, logs = policy._endpoint_losses(cond, target)
    # Since out = 0, curve = 0 and demo_curve(target, uniform) = target -> curve_align == target^2 mean.
    assert logs["curve_align"] == pytest.approx(target.pow(2).mean().item(), abs=1e-5)


def test_curve_vel_head_obs_clock_determinism_exact_decoding_and_small_t_stability():
    torch.manual_seed(0)
    head = CurveClockVelocityHead(
        32,
        48,
        6,
        6,
        8,
        dim=64,
        depth=2,
        heads=4,
        curve_ctrl_points=6,
        curve_exclude_dims=[-1],
        clock="obs",
        clock_knots=3,
        clock_horizon_min=0.25,
    )
    assert head.curve_dims == [0, 1, 2, 3, 4] and head.exclude_dims == [5]
    with torch.no_grad():
        torch.nn.init.normal_(head.out.weight, std=0.1)
        torch.nn.init.normal_(head.out_vel.weight, std=0.1)
        torch.nn.init.normal_(head.global_mlp[-1].weight, std=0.1)
        torch.nn.init.normal_(head.clock_out.weight, std=0.5)
        torch.nn.init.normal_(head.clock_horizon_out.weight, std=0.5)
        for block in head.blocks:
            block.gate.fill_(0.5)
            torch.nn.init.normal_(block.ada_block.ada[-1].weight, std=0.1)

    z1, z2 = torch.randn(3, 8, 6), torch.randn(3, 8, 6)
    zero, one, cond = torch.zeros(3), torch.ones(3), make_cond()
    # One-step sample eps - u(eps, 0, 1) matches decode["x"] identically, and curved dims lie on the spline.
    out1 = head.decode(z1, zero, one, cond)
    assert torch.allclose(z1 - head(z1, zero, one, cond), out1["x"], atol=1e-5)
    assert out1["ctrl"].shape == (3, 6, 5)
    assert torch.all(out1["clock"].diff(dim=-1) > 0)
    assert (out1["clock"][:, -1] > 0.25).all() and (out1["clock"][:, -1] < 1.0).all()

    # Observation-only clock is independent of noise z and (r, t), but depends on proprio and vision.
    out2 = head.decode(z2, torch.full((3,), 0.2), torch.full((3,), 0.4), cond)
    assert torch.allclose(out1["clock"], out2["clock"], atol=1e-6)
    other_prop = {**cond, "proprio": cond["proprio"].flip(0)}
    other_vis = {**cond, "vis_tokens": cond["vis_tokens"].flip(0)}
    assert (head.predict_clock(other_prop) - out1["clock"]).abs().max() > 1e-3
    assert (head.predict_clock(other_vis) - out1["clock"]).abs().max() > 1e-3

    # No 1/t singularity: velocity and JVP stay bounded even at tiny t = 1e-4.
    r_tiny, t_tiny = torch.zeros(3), torch.full((3,), 1e-4)
    u_tiny, jvp_tiny = torch.func.jvp(
        lambda z_, r_, t_: head(z_, r_, t_, cond),
        (z1, r_tiny, t_tiny),
        (torch.randn_like(z1), torch.zeros_like(r_tiny), torch.ones_like(t_tiny)),
    )
    assert torch.isfinite(u_tiny).all() and u_tiny.abs().max() < 20.0
    assert torch.isfinite(jvp_tiny).all() and jvp_tiny.abs().max() < 20.0

    # Forward-mode JVP wrt t matches finite differences.
    r, t = torch.rand(3) * 0.2, 0.3 + torch.rand(3) * 0.5
    _, jvp = torch.func.jvp(lambda t_: head(z1, r, t_, cond), (t,), (torch.ones_like(t),))
    h = 1e-2
    finite = (head(z1, r, t + h, cond) - head(z1, r, t - h, cond)) / (2 * h)
    assert torch.allclose(jvp, finite, rtol=1e-2, atol=1e-2)


def test_curve_vel_policy_trains_end_to_end_and_round_trips(tmp_path):
    token = _LOAD_BACKBONE_WEIGHTS.set(False)
    try:
        config = make_config(
            head_size="small",
            image_size=64,
            chunk_size=8,
            n_action_steps=4,
            action_param="curve_vel",
            curve_ctrl_points=6,
            curve_exclude_dims=[-1],
            clock="obs",
            clock_knots=3,
            clock_horizon_min=0.25,
            action_mse_weight=0.0,
            clock_align_weight=0.0,
            curve_align_weight=0.0,
            env_state_as_proprio=True,
        )
        config.input_features[OBS_ENV_STATE] = PolicyFeature(type=FeatureType.ENV, shape=(1,))
        policy = DEMPolicy(config)
    except OSError as error:
        pytest.skip(f"NeoBERT tokenizer is neither cached nor downloadable: {error}")
    finally:
        _LOAD_BACKBONE_WEIGHTS.reset(token)

    head = policy.model.head
    assert isinstance(head, CurveClockVelocityHead)
    assert policy._clock_dim_weights is not None
    assert policy._clock_dim_weights.tolist() == [1.0, 1.0, 1.0, 1.0, 1.0, 0.0]

    with torch.no_grad():  # open zero-initialised layers as a few steps of training would
        torch.nn.init.normal_(head.out.weight, std=0.05)
        torch.nn.init.normal_(head.out_vel.weight, std=0.05)
        torch.nn.init.normal_(head.global_mlp[-1].weight, std=0.05)
        torch.nn.init.normal_(head.clock_out.weight, std=0.1)
        torch.nn.init.normal_(head.clock_horizon_out.weight, std=0.1)
        for block in head.blocks:
            block.gate.fill_(0.1)
            torch.nn.init.normal_(block.ada_block.ada[-1].weight, std=0.05)

    batch = make_batch(chunk=8)
    batch[OBS_ENV_STATE] = torch.randn(2, 1)
    policy.train()
    policy.zero_grad()
    # Pure MeanFlow loss (zero auxiliary weights) still backpropagates cleanly into the obs clock & horizon!
    loss, info = policy.forward(batch)
    assert torch.isfinite(loss)
    assert set(info) == {"meanflow_mse", "dispersive", "clock_kl", "clock_alpha"}
    loss.backward()
    for param in (
        head.clock_queries,
        head.clock_out.weight,
        head.clock_horizon_out.weight,
        head.out_vel.weight,
    ):
        assert param.grad is not None and param.grad.abs().sum() > 0

    # Auxiliary MSE + alignment losses also work with unclamped horizon + excluded dims.
    policy.config.action_mse_weight = 1.0
    policy.config.clock_align_weight = 0.1
    policy.config.curve_align_weight = 0.1
    policy.zero_grad()
    loss_aux, info_aux = policy.forward(batch)
    assert torch.isfinite(loss_aux)
    assert {"action_mse", "clock_align", "curve_align", "clock_alpha"}.issubset(info_aux)
    loss_aux.backward()

    # Inference, clock_override, and save/load round-trip.
    observation = {k: v[:1] for k, v in batch.items() if k != ACTION}

    def chunk(model: DEMPolicy, obs: dict) -> torch.Tensor:
        torch.manual_seed(0)
        return model.predict_action_chunk(obs)

    pred = chunk(policy, observation)
    assert pred.shape == (1, 8, 6) and torch.isfinite(pred).all()
    head.clock_override = "uniform"
    pred_unif = chunk(policy, observation)
    assert not torch.allclose(pred, pred_unif)
    head.clock_override = "none"

    policy.save_pretrained(tmp_path)
    loaded = DEMPolicy.from_pretrained(tmp_path)
    assert isinstance(loaded.model.head, CurveClockVelocityHead)
    assert torch.allclose(chunk(loaded, observation), pred, atol=1e-5)


def test_curve_phase_direct_head_exact_decoding_and_jvp():
    torch.manual_seed(0)
    head = CurveClockVelocityHead(
        32,
        48,
        6,
        6,
        8,
        dim=64,
        depth=2,
        heads=4,
        curve_ctrl_points=6,
        curve_exclude_dims=[-1],
        curve_phase_direct=True,
        clock="obs",
        clock_knots=3,
        clock_horizon_min=0.25,
    )
    with torch.no_grad():
        torch.nn.init.normal_(head.out.weight, std=0.1)
        torch.nn.init.normal_(head.out_vel.weight, std=0.1)
        torch.nn.init.normal_(head.global_mlp[-1].weight, std=0.1)
        torch.nn.init.normal_(head.clock_out.weight, std=0.5)
        torch.nn.init.normal_(head.clock_horizon_out.weight, std=0.5)
        for block in head.blocks:
            block.gate.fill_(0.5)
            torch.nn.init.normal_(block.ada_block.ada[-1].weight, std=0.1)

    z, zero, one, cond = torch.randn(3, 8, 6), torch.zeros(3), torch.ones(3), make_cond()
    out = head.decode(z, zero, one, cond)
    assert torch.allclose(z - head(z, zero, one, cond), out["x"], atol=1e-5)
    assert "direct_knots" in out and out["direct_knots"].shape == (3, 8, 1)
    expected_direct = linear_basis(out["clock"], 8) @ out["direct_knots"]
    assert torch.allclose(out["x"][..., 5:], expected_direct, atol=1e-5)

    r_tiny, t_tiny = torch.zeros(3), torch.full((3,), 1e-4)
    u_tiny, jvp_tiny = torch.func.jvp(
        lambda z_, r_, t_: head(z_, r_, t_, cond),
        (z, r_tiny, t_tiny),
        (torch.randn_like(z), torch.zeros_like(r_tiny), torch.ones_like(t_tiny)),
    )
    assert torch.isfinite(u_tiny).all() and u_tiny.abs().max() < 20.0
    assert torch.isfinite(jvp_tiny).all() and jvp_tiny.abs().max() < 20.0

    r, t = torch.rand(3) * 0.2, 0.3 + torch.rand(3) * 0.5
    _, jvp = torch.func.jvp(lambda t_: head(z, r, t_, cond), (t,), (torch.ones_like(t),))
    h = 1e-2
    finite = (head(z, r, t + h, cond) - head(z, r, t - h, cond)) / (2 * h)
    assert torch.allclose(jvp, finite, rtol=1e-2, atol=1e-2)


def test_phase_servo_config_validation():
    with pytest.raises(ValueError, match="curve_phase_direct"):
        make_config(action_param="velocity", curve_phase_direct=True)
    with pytest.raises(ValueError, match="phase_servo"):
        make_config(action_param="curve", phase_servo=True)
    with pytest.raises(ValueError, match="phase_servo"):
        make_config(action_param="velocity", phase_servo=True)
    with pytest.raises(ValueError, match="freeze_slow_planner"):
        make_config(action_param="curve_vel", freeze_slow_planner=True)
    with pytest.raises(ValueError, match="phase_servo_obs_deltas"):
        make_config(action_param="curve_vel", phase_servo=True, phase_servo_obs_deltas=[1, 2])
    with pytest.raises(ValueError, match="strictly increasing"):
        make_config(action_param="curve_vel", phase_servo=True, phase_servo_obs_deltas=[0, 2, 2])
    with pytest.raises(ValueError, match="chunk_size"):
        make_config(action_param="curve_vel", chunk_size=8, n_action_steps=4, phase_servo=True)
    cfg = make_config(
        action_param="curve_vel",
        clock="obs",
        curve_exclude_dims=[-1],
        curve_phase_direct=True,
        clock_horizon_min=0.25,
        chunk_size=12,
        n_action_steps=6,
        phase_servo=True,
    )
    assert cfg.observation_delta_indices == [0, 1, 2, 3, 4, 5, 6, 7, 8]


def _make_multiframe_batch(batch_size: int = 2, t_obs: int = 6, chunk: int = 12) -> dict:
    batch = {key: torch.rand(batch_size, t_obs, 3, 48, 64) for key in CAMERAS}
    batch[OBS_STATE] = torch.randn(batch_size, t_obs, 6)
    batch[f"{OBS_STATE}_is_pad"] = torch.zeros(batch_size, t_obs, dtype=torch.bool)
    batch[OBS_ENV_STATE] = torch.randn(batch_size, t_obs, 1)
    batch[ACTION] = torch.randn(batch_size, chunk, 6)
    batch[f"{ACTION}_is_pad"] = torch.zeros(batch_size, chunk, dtype=torch.bool)
    batch["task"] = [TASK] * batch_size
    return batch


def _open_curve_vel_head(head: CurveClockVelocityHead) -> None:
    with torch.no_grad():
        torch.nn.init.normal_(head.out.weight, std=0.05)
        torch.nn.init.normal_(head.out_vel.weight, std=0.05)
        torch.nn.init.normal_(head.global_mlp[-1].weight, std=0.05)
        torch.nn.init.normal_(head.clock_out.weight, std=0.1)
        torch.nn.init.normal_(head.clock_horizon_out.weight, std=0.1)
        for block in head.blocks:
            block.gate.fill_(0.1)
            torch.nn.init.normal_(block.ada_block.ada[-1].weight, std=0.05)


def test_phase_servo_forward_backward_joint_and_frozen_and_load_slow(tmp_path):
    v2_cfg = make_config(
        head_size="small",
        image_size=64,
        chunk_size=12,
        n_action_steps=6,
        action_param="curve_vel",
        curve_ctrl_points=8,
        curve_exclude_dims=[-1],
        clock="obs",
        clock_knots=4,
        clock_horizon_min=0.25,
        action_mse_weight=1.0,
        env_state_as_proprio=True,
    )
    v2_cfg.input_features[OBS_ENV_STATE] = PolicyFeature(type=FeatureType.ENV, shape=(1,))
    token = _LOAD_BACKBONE_WEIGHTS.set(False)
    try:
        v2_policy = DEMPolicy(v2_cfg)
        v3_joint_cfg = make_config(
            head_size="small",
            image_size=64,
            chunk_size=12,
            n_action_steps=6,
            action_param="curve_vel",
            curve_ctrl_points=8,
            curve_exclude_dims=[-1],
            curve_phase_direct=True,
            clock="obs",
            clock_knots=4,
            clock_horizon_min=0.25,
            action_mse_weight=1.0,
            env_state_as_proprio=True,
            phase_servo=True,
            freeze_slow_planner=False,
        )
        v3_joint_cfg.input_features[OBS_ENV_STATE] = PolicyFeature(type=FeatureType.ENV, shape=(1,))
        v3_joint = DEMPolicy(v3_joint_cfg)

        v3_frozen_cfg = make_config(
            head_size="small",
            image_size=64,
            chunk_size=12,
            n_action_steps=6,
            action_param="curve_vel",
            curve_ctrl_points=8,
            curve_exclude_dims=[-1],
            curve_phase_direct=True,
            clock="obs",
            clock_knots=4,
            clock_horizon_min=0.25,
            action_mse_weight=1.0,
            env_state_as_proprio=True,
            phase_servo=True,
            freeze_slow_planner=True,
        )
        v3_frozen_cfg.input_features[OBS_ENV_STATE] = PolicyFeature(type=FeatureType.ENV, shape=(1,))
        v3_frozen = DEMPolicy(v3_frozen_cfg)
    except OSError as error:
        pytest.skip(f"NeoBERT tokenizer is neither cached nor downloadable: {error}")
    finally:
        _LOAD_BACKBONE_WEIGHTS.reset(token)

    _open_curve_vel_head(v2_policy.model.head)
    v2_policy.save_pretrained(tmp_path / "v2")

    # Joint training updates both slow head and fast phase servo.
    _open_curve_vel_head(v3_joint.model.head)
    batch = _make_multiframe_batch(batch_size=2, t_obs=9, chunk=12)
    v3_joint.train()
    v3_joint.zero_grad()
    loss, info = v3_joint.forward(batch)
    assert torch.isfinite(loss)
    assert {"servo_phase_l1", "servo_curve_mse", "servo_replan_l1", "servo_delta_l1", "servo_loss"}.issubset(
        info
    )
    loss.backward()
    assert v3_joint.model.head.out.weight.grad.abs().sum() > 0
    assert v3_joint.model.head.clock_out.weight.grad.abs().sum() > 0
    assert v3_joint.phase_servo is not None
    for param in (
        v3_joint.phase_servo.visual_encoder.proj[0].weight,
        v3_joint.phase_servo.anchor_proj[0].weight,
        v3_joint.phase_servo.in_proj[1].weight,
        v3_joint.phase_servo.delta_phase_head.weight,
        v3_joint.phase_servo.replan_err_head.weight,
    ):
        assert param.grad is not None and param.grad.abs().sum() > 0

    with pytest.raises(ValueError, match="observation frames"):
        v3_joint.forward({**make_batch(chunk=12), OBS_ENV_STATE: torch.randn(2, 1)})

    # Stage-2 frozen training loads v2 slow weights cleanly and optimizes only phase_servo.
    v3_frozen.load_slow_planner_from_pretrained(tmp_path / "v2")
    for k, val in v2_policy.model.state_dict().items():
        assert torch.equal(v3_frozen.model.state_dict()[k], val), k

    groups = v3_frozen.get_optim_params()
    assert len(groups) == 1
    assert set(groups[0]["params"]) == set(v3_frozen.phase_servo.parameters())
    v3_frozen.train()
    assert not v3_frozen.model.training and v3_frozen.phase_servo.training
    v3_frozen.zero_grad()
    loss_f, info_f = v3_frozen.forward(batch)
    assert torch.isfinite(loss_f) and info_f["meanflow_mse"] == 0.0
    loss_f.backward()
    assert all(p.grad is None for p in v3_frozen.model.parameters())
    assert v3_frozen.phase_servo.delta_phase_head.weight.grad.abs().sum() > 0

    # LeRobotDataset stacks scalar `(1,)` environment_state over `T_obs` into `[B, T_obs]`.
    batch_squeezed_env = {**batch, OBS_ENV_STATE: batch[OBS_ENV_STATE].squeeze(-1)}
    loss_sq, _ = v3_frozen.forward(batch_squeezed_env)
    assert torch.isfinite(loss_sq)


def test_phase_servo_runtime_dual_rate_adaptive_latency_and_roundtrip(tmp_path):
    cfg = make_config(
        head_size="small",
        image_size=64,
        chunk_size=12,
        n_action_steps=6,
        action_param="curve_vel",
        curve_ctrl_points=8,
        curve_exclude_dims=[-1],
        curve_phase_direct=True,
        clock="obs",
        clock_knots=4,
        clock_horizon_min=0.25,
        inference_noise="zero",
        phase_servo=True,
        phase_servo_replan_phase_ratio=0.5,
        phase_servo_min_steps=2,
        phase_servo_max_steps=8,
        phase_servo_latency_steps=0,
    )
    token = _LOAD_BACKBONE_WEIGHTS.set(False)
    try:
        policy = DEMPolicy(cfg)
    except OSError as error:
        pytest.skip(f"NeoBERT tokenizer is neither cached nor downloadable: {error}")
    finally:
        _LOAD_BACKBONE_WEIGHTS.reset(token)

    _open_curve_vel_head(policy.model.head)
    obs = {k: v[:1] for k, v in make_batch().items() if k != ACTION}

    # Dual-rate synchronous execution: slow calls < fast calls, monotone phase within segments.
    policy.reset()
    runtime = policy._phase_runtime
    assert runtime is not None
    phases: list[float] = []
    slow_counts: list[int] = []
    for _ in range(10):
        act = policy.select_action(obs)
        assert act.shape == (1, 6) and torch.isfinite(act).all()
        phases.append(float(runtime.stats["last_phase"]))
        slow_counts.append(int(runtime.stats["slow_calls"]))
    assert runtime.stats["fast_calls"] >= 8
    assert phases[0] == pytest.approx(0.0, abs=1e-6)
    assert 1 <= runtime.stats["slow_calls"] <= 5
    for idx in range(1, len(phases)):
        if slow_counts[idx] == slow_counts[idx - 1]:
            assert phases[idx] >= phases[idx - 1] - 1e-6

    # Adaptive early replanning triggers when predicted error exceeds threshold.
    policy.reset()
    runtime.replan_err_threshold = 0.05
    with torch.no_grad():
        policy.phase_servo.replan_err_head.bias.fill_(2.0)
    for _ in range(6):
        policy.select_action(obs)
    assert runtime.stats["adaptive_replans"] > 0

    # Latency-compensated execution (latency_steps=2).
    policy.reset()
    runtime.replan_err_threshold = 0.0
    policy.config.phase_servo_latency_steps = 2
    for _ in range(10):
        act = policy.select_action(obs)
        assert act.shape == (1, 6) and torch.isfinite(act).all()
    assert 1 <= runtime.stats["slow_calls"] < runtime.stats["fast_calls"]

    # Save / load round-trip produces identical select_action output.
    policy.config.phase_servo_latency_steps = 0
    policy.reset()
    first = policy.select_action(obs)
    second = policy.select_action(obs)
    policy.save_pretrained(tmp_path / "v3")
    loaded = DEMPolicy.from_pretrained(tmp_path / "v3")
    loaded.reset()
    assert torch.allclose(loaded.select_action(obs), first, atol=1e-5)
    assert torch.allclose(loaded.select_action(obs), second, atol=1e-5)


def test_phase_servo_v31_dense_pairs_and_step_delta_clamp():
    """Dense obs_deltas builds all consecutive 1-step pairs, and max_step_delta bounds per-step jumps."""
    cfg = make_config(
        head_size="small",
        image_size=64,
        chunk_size=12,
        n_action_steps=6,
        action_param="curve_vel",
        curve_ctrl_points=6,
        curve_exclude_dims=[5],
        clock="obs",
        clock_knots=4,
        clock_horizon_min=0.25,
        inference_noise="zero",
        phase_servo=True,
        phase_servo_obs_deltas=[0, 1, 2, 3, 4, 5, 6, 7, 8],
        phase_servo_max_step_delta=0.02,
        phase_servo_delta_l1_weight=0.05,
    )
    token = _LOAD_BACKBONE_WEIGHTS.set(False)
    try:
        policy = DEMPolicy(cfg)
    except OSError as error:
        pytest.skip(f"NeoBERT tokenizer is neither cached nor downloadable: {error}")
    finally:
        _LOAD_BACKBONE_WEIGHTS.reset(token)

    assert policy.phase_servo is not None and policy._phase_runtime is not None
    normal, pauses, skips = policy.phase_servo._build_training_pairs(cfg.phase_servo_obs_deltas)
    assert normal == [(i, i + 1) for i in range(8)]
    assert skips == [(0, 2), (2, 4), (4, 6), (6, 8)]
    assert len(pauses) == 3

    # Force servo to push +max_correction; max_step_delta=0.02 must cap the single-step jump.
    with torch.no_grad():
        policy.phase_servo.delta_phase_head.bias.fill_(10.0)
    obs = {k: v[:1] for k, v in make_batch().items() if k != ACTION}
    policy.reset()
    policy.select_action(obs)  # step 0: s_k = 0.0
    policy.select_action(obs)  # step 1: s_tilde + clamped delta
    rt = policy._phase_runtime
    assert rt.phi_nom is not None
    expected_max = float((rt.phi_nom[:, 1] - rt.phi_nom[:, 0]).item()) + 0.02 + 1e-5
    assert float(rt.stats["last_phase"]) <= expected_max


def test_phase_servo_latency_predispatch():
    """Pre-dispatch fires L steps ahead of replan_phase_ratio so delayed plans arrive before chunk tail."""
    cfg = make_config(
        head_size="small",
        image_size=64,
        chunk_size=16,
        n_action_steps=8,
        action_param="curve_vel",
        curve_ctrl_points=8,
        curve_exclude_dims=[-1],
        clock="obs",
        clock_knots=4,
        clock_horizon_min=0.25,
        inference_noise="zero",
        phase_servo=True,
        phase_servo_replan_phase_ratio=0.50,
        phase_servo_max_steps=12,
        phase_servo_latency_steps=4,
    )
    token = _LOAD_BACKBONE_WEIGHTS.set(False)
    try:
        policy = DEMPolicy(cfg)
    except OSError as error:
        pytest.skip(f"NeoBERT tokenizer is neither cached nor downloadable: {error}")
    finally:
        _LOAD_BACKBONE_WEIGHTS.reset(token)

    with torch.no_grad():
        policy.phase_servo.delta_phase_head.weight.zero_()
        policy.phase_servo.delta_phase_head.bias.zero_()
    obs = {k: v[:1] for k, v in make_batch().items() if k != ACTION}

    def rollout(predisp: bool, min_steps: int) -> tuple[int, int]:
        rt = policy._phase_runtime
        assert rt is not None
        policy.reset()
        rt.latency_predispatch = predisp
        rt.min_steps = min_steps
        max_age = 0
        for _ in range(16):
            act = policy.select_action(obs)
            assert act.shape == (1, 6) and torch.isfinite(act).all()
            max_age = max(max_age, rt.steps_on_curve)
        return max_age, int(rt.stats["slow_calls"])

    age_base, _ = rollout(predisp=False, min_steps=2)
    age_m2, calls_m2 = rollout(predisp=True, min_steps=2)
    age_m0, calls_m0 = rollout(predisp=True, min_steps=0)

    assert age_base >= 10
    assert age_m2 <= 9
    assert age_m0 <= 7
    assert calls_m2 < calls_m0
