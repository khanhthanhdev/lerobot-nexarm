import importlib.metadata

import pytest

pytest.importorskip("lerobot_policy_rtpolicy", reason="install the `rtpolicy` extra")

import torch  # noqa: E402
from lerobot_policy_rtpolicy import RTPolicyConfig  # noqa: E402
from lerobot_policy_rtpolicy.modeling_rtpolicy import _LOAD_BACKBONE_WEIGHTS, RTPolicyPolicy  # noqa: E402
from lerobot_policy_rtpolicy.vision_rtpolicy import preprocess_images  # noqa: E402

from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig  # noqa: E402
from lerobot.policies.factory import get_policy_class, make_pre_post_processors  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402
from lerobot.utils.import_utils import register_third_party_plugins  # noqa: E402

CAMERAS = ["observation.images.front", "observation.images.wrist"]
TINY_BACKBONE = {"hidden_sizes": [16, 24, 32, 48], "depths": [1, 1, 1, 1]}


def make_config(**overrides) -> RTPolicyConfig:
    kwargs = {
        "input_features": {
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(6,)),
            "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 96)),
            "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 96)),
            "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 96)),
        },
        "output_features": {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
        "camera_keys": CAMERAS,
        "device": "cpu",
    }
    kwargs.update(overrides)
    return RTPolicyConfig(**kwargs)


def make_small_config(**overrides) -> RTPolicyConfig:
    small = {
        "vision_backbone_config": dict(TINY_BACKBONE),
        "fuser_num_heads": 4,
        "adapter_dim_out": 32,
        "hidden_size": 32,
        "depth": 2,
        "num_heads": 4,
        "horizon": 8,
        "n_action_steps": 5,
    }
    return make_config(**{**small, **overrides})


def make_batch(batch_size: int = 2) -> dict:
    batch = {key: torch.rand(batch_size, 3, 3, 64, 96) for key in CAMERAS}  # (batch, n_obs_steps, C, H, W)
    batch[OBS_STATE] = torch.randn(batch_size, 3, 6)
    batch[ACTION] = torch.randn(batch_size, 5, 6)
    return batch


def open_output_layer(policy: RTPolicyPolicy) -> None:
    """The DiT output layer starts at zero (velocity 0); open it, as training would."""
    with torch.no_grad():
        torch.nn.init.normal_(policy.model.final_layer.ffn_final.fc2.weight, std=0.1)


@pytest.fixture(scope="module")
def small_policy() -> RTPolicyPolicy:
    """An RTPolicy with a random tiny backbone and a small DiT (no weight download)."""
    token = _LOAD_BACKBONE_WEIGHTS.set(False)
    try:
        torch.manual_seed(0)
        policy = RTPolicyPolicy(make_small_config())
    finally:
        _LOAD_BACKBONE_WEIGHTS.reset(token)
    open_output_layer(policy)
    return policy


def test_plugin_is_discovered():
    assert importlib.metadata.metadata("lerobot_policy_rtpolicy")["Name"] == "lerobot_policy_rtpolicy"
    register_third_party_plugins()
    assert "rtpolicy" in PreTrainedConfig.get_known_choices()
    assert PreTrainedConfig.get_choice_class("rtpolicy") is RTPolicyConfig
    assert get_policy_class("rtpolicy") is RTPolicyPolicy


def test_config_defaults():
    config = make_config()
    config.validate_features()
    assert config.ordered_camera_keys == CAMERAS
    assert make_config(camera_keys=[]).ordered_camera_keys == [*CAMERAS, "observation.images.top"]
    # Three observed states, then 29 generated actions: the paper's horizon-32 trajectory.
    assert config.observation_delta_indices == [-2, -1, 0]
    assert config.action_delta_indices == list(range(29))
    assert (config.n_action_steps, config.num_inference_steps) == (29, 4)
    assert (config.hidden_size, config.depth, config.adapter_shape_out) == (2048, 8, (2, 2))
    optimizer = config.get_optimizer_preset()
    assert (optimizer.lr, optimizer.betas, optimizer.weight_decay, optimizer.grad_clip_norm) == (
        1e-4,
        (0.95, 0.999),
        1e-6,
        1.0,
    )
    with pytest.raises(ValueError, match="n_action_steps"):
        make_config(n_action_steps=30)
    with pytest.raises(ValueError, match="not image features"):
        make_config(camera_keys=["observation.images.side"]).validate_features()
    mismatched = make_config(output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,))})
    with pytest.raises(ValueError, match="shapes must match"):
        mismatched.validate_features()


def test_processors_scale_state_and_action_to_unit_range():
    stats = {
        key: {"min": torch.full((6,), 1000.0), "max": torch.full((6,), 3000.0)} for key in (OBS_STATE, ACTION)
    }
    preprocessor, postprocessor = make_pre_post_processors(make_config(), dataset_stats=stats)
    observation = {OBS_STATE: torch.full((6,), 2500.0), "observation.images.front": torch.rand(3, 64, 96)}
    processed = preprocessor(observation)
    assert torch.allclose(processed[OBS_STATE], torch.full((1, 6), 0.5))
    assert processed["observation.images.front"].shape == (1, 3, 64, 96)  # resized inside the policy
    assert torch.allclose(postprocessor(torch.full((1, 6), -1.0)), torch.full((1, 6), 1000.0))


def test_images_resize_to_the_stride_32_grid():
    # Width rounds to a multiple of 32 and height scales with it: 240 x 320 -> 256 x 320 (7.5 rounds to 8).
    assert preprocess_images(torch.rand(1, 3, 240, 320)).shape == (1, 3, 256, 320)
    assert preprocess_images(torch.rand(1, 3, 480, 640)).shape == (1, 3, 480, 640)
    gray = preprocess_images(torch.full((1, 3, 64, 64), 0.5))
    expected = (0.5 - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
    assert torch.allclose(gray[0, :, 0, 0], expected)


def test_loss_trains_everything_but_the_frozen_backbone(small_policy):
    policy = small_policy
    policy.train()
    policy.zero_grad()
    loss, _ = policy.forward(make_batch())
    assert torch.isfinite(loss)
    loss.backward()
    for module in (
        policy.vision.mv_fuser,
        policy.vision.model_adapter,
        policy.scene_adaptor,
        policy.state_adaptor,
    ):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    assert all(p.grad is None for p in policy.vision.backbone.parameters())
    trainable = {id(p) for p in policy.get_optim_params()}
    assert not any(id(p) in trainable for p in policy.vision.backbone.parameters())
    assert id(policy.model.x_pos_embed) in trainable
    with pytest.raises(ValueError, match="action_delta_indices"):
        policy.forward({**make_batch(), ACTION: torch.randn(2, 6)})


def test_select_action_conditions_on_the_last_states_in_order(small_policy):
    policy = small_policy
    states = torch.randn(4, 1, 6)
    frames = {key: torch.rand(1, 3, 64, 96) for key in CAMERAS}
    policy.config.n_action_steps = 1  # predict a chunk at every step
    try:
        policy.reset()
        for state in states[:3]:
            policy.select_action({**frames, OBS_STATE: state})
        torch.manual_seed(7)
        action = policy.select_action({**frames, OBS_STATE: states[3]})
    finally:
        policy.config.n_action_steps = 5
        policy.reset()
    history = states[1:].transpose(0, 1)  # (1, 3, 6): the last three states, oldest first
    torch.manual_seed(7)
    expected = policy.predict_action_chunk({**frames, OBS_STATE: history})[:, 0]
    assert torch.allclose(action, expected, atol=1e-6)
    torch.manual_seed(7)
    reversed_history = policy.predict_action_chunk({**frames, OBS_STATE: history.flip(1)})[:, 0]
    assert not torch.allclose(action, reversed_history, atol=1e-4)  # the order reaches the output


def test_select_action_queues_chunks(small_policy):
    policy = small_policy
    policy.reset()
    observation = {key: torch.rand(1, 3, 64, 96) for key in CAMERAS}
    observation[OBS_STATE] = torch.randn(1, 6)
    assert policy.predict_action_chunk(observation).shape == (1, 5, 6)
    # lerobot-eval's batches carry `action: None`; it must not land in the action queue.
    actions = [policy.select_action({**observation, ACTION: None}) for _ in range(6)]
    assert all(a.shape == (1, 6) and torch.isfinite(a).all() for a in actions)
    assert len(policy._queues[ACTION]) == 4  # n_action_steps=5: the sixth call predicted a new chunk


def test_save_and_load_round_trip(small_policy, tmp_path):
    small_policy.save_pretrained(tmp_path)
    loaded = RTPolicyPolicy.from_pretrained(tmp_path)
    assert _LOAD_BACKBONE_WEIGHTS.get() is True
    assert loaded.config.vision_backbone_config == TINY_BACKBONE
    assert all(not p.requires_grad for p in loaded.vision.backbone.parameters())
    saved = small_policy.state_dict()
    for name, tensor in loaded.state_dict().items():
        assert torch.equal(tensor, saved[name]), name
    observation = {key: torch.rand(1, 3, 64, 96) for key in CAMERAS}
    observation[OBS_STATE] = torch.randn(1, 6)
    torch.manual_seed(0)
    expected = small_policy.predict_action_chunk(observation)
    torch.manual_seed(0)
    assert torch.allclose(loaded.predict_action_chunk(observation), expected, atol=1e-5)
