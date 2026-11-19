import pytest

pytest.importorskip("lerobot_policy_act_mask", reason="run `uv sync` to install the workspace policies")

import torch  # noqa: E402
from lerobot_policy_act_mask import ACTMaskConfig  # noqa: E402
from lerobot_policy_act_mask.modeling_act_mask import ACTMaskPolicy  # noqa: E402

from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig  # noqa: E402
from lerobot.policies.act.configuration_act import ACTConfig  # noqa: E402
from lerobot.policies.act.modeling_act import ACTPolicy  # noqa: E402
from lerobot.policies.factory import get_policy_class  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402
from lerobot.utils.import_utils import register_third_party_plugins  # noqa: E402

FRONT, WRIST = "observation.images.front", "observation.images.wrist"
SMALL = {
    "input_features": {
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(6,)),
        FRONT: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 96)),
        WRIST: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 96)),
    },
    "output_features": {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
    "device": "cpu",
    "pretrained_backbone_weights": None,
    "dim_model": 32,
    "n_heads": 4,
    "dim_feedforward": 64,
    "n_encoder_layers": 1,
    "n_vae_encoder_layers": 1,
    "chunk_size": 5,
    "n_action_steps": 5,
}


def make_policy(**overrides) -> ACTMaskPolicy:
    torch.manual_seed(0)
    return ACTMaskPolicy(ACTMaskConfig(**{**SMALL, **overrides}))


def make_observation(batch_size: int = 4) -> dict:
    observation = {key: torch.randn(batch_size, 3, 64, 96) + 5.0 for key in (FRONT, WRIST)}  # never 0
    observation[OBS_STATE] = torch.randn(batch_size, 6)
    return observation


def test_plugin_is_discovered():
    register_third_party_plugins()
    assert PreTrainedConfig.get_choice_class("act_mask") is ACTMaskConfig
    assert get_policy_class("act_mask") is ACTMaskPolicy


def test_defaults_are_upstream_act():
    policy = make_policy()
    act = ACTPolicy(ACTConfig(**SMALL))
    act.load_state_dict(policy.state_dict())
    policy.eval()
    act.eval()
    observation = make_observation()
    assert torch.equal(policy.predict_action_chunk(observation), act.predict_action_chunk(observation))


def test_masks_apply_to_listed_cameras_in_training_only():
    policy = make_policy(mask_camera_keys=[FRONT], mask_patch_grid=(4, 6), mask_patch_ratio=0.25)
    observation = make_observation()
    out = policy.prepare_images(observation, train=True)
    blanked = (out[FRONT] == 0).all(dim=1)
    # 6 of 24 cells (16 x 16 px) of every front frame; the wrist camera is never masked.
    assert blanked.sum(dim=(1, 2)).tolist() == [6 * 16 * 16] * 4
    assert torch.equal(out[WRIST], observation[WRIST])
    assert torch.equal(policy.prepare_images(observation, train=False)[FRONT], observation[FRONT])

    policy.config.mask_patch_ratio, policy.config.mask_view_prob = 0.0, 1.0
    assert (policy.prepare_images(observation, train=True)[FRONT] == 0).all()


def test_blank_cameras_and_image_width_apply_at_inference():
    policy = make_policy(blank_camera_keys=[WRIST], image_width=48)
    out = policy.prepare_images(make_observation(), train=False)
    assert out[FRONT].shape == out[WRIST].shape == (4, 3, 32, 48)
    assert (out[WRIST] == 0).all() and (out[FRONT] != 0).all()
    policy.train()
    loss, _ = policy.forward(
        {
            **make_observation(),
            ACTION: torch.randn(4, 5, 6),
            "action_is_pad": torch.zeros(4, 5, dtype=torch.bool),
        }
    )
    assert torch.isfinite(loss)


def test_rejects_unknown_cameras_and_ratios():
    with pytest.raises(ValueError, match="mask_camera_keys"):
        ACTMaskConfig(**SMALL, mask_camera_keys=["observation.images.top"]).validate_features()
    with pytest.raises(ValueError, match="mask_patch_ratio"):
        ACTMaskConfig(**SMALL, mask_patch_ratio=1.5)
