"""Rollouts of a local checkpoint start without downloading the ImageNet backbone it already holds."""

import pytest
import torch
from safetensors.torch import load_file, save_file

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies import get_policy_class
from lerobot.policies.act import ACTConfig
from lerobot.policies.diffusion import DiffusionConfig

IMAGENET = "ResNet18_Weights.IMAGENET1K_V1"
FEATURES = {
    "input_features": {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
        "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
        "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
    },
    "output_features": {"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
    "device": "cpu",
}
SMALL_ACT = {"dim_model": 32, "n_heads": 2, "dim_feedforward": 32, "chunk_size": 4, "n_action_steps": 4}
SMALL_UNET = {"down_dims": (16, 32), "n_groups": 4, "horizon": 16}


@pytest.fixture
def downloads(monkeypatch):
    """Replace the ImageNet download by recognisable weights; lists the URLs asked for."""
    import torchvision

    urls = []

    def fake_download(url, *args, **kwargs):
        urls.append(url)
        state = torchvision.models.resnet18(weights=None).state_dict()
        return {name: torch.full_like(tensor, 7) for name, tensor in state.items()}

    monkeypatch.setattr("torchvision.models._api.load_state_dict_from_url", fake_download)
    return urls


def save_checkpoint(config, path):
    """Save an untrained policy whose config asks for the ImageNet weights, as training does."""
    config.pretrained_backbone_weights = None
    policy = get_policy_class(config.type)(config)
    config.pretrained_backbone_weights = IMAGENET
    policy.save_pretrained(path)
    return policy.state_dict()


def drop_tensor(path, name):
    tensors = load_file(path / "model.safetensors")
    del tensors[name]
    save_file(tensors, path / "model.safetensors")


def service_config(path, tmp_path):
    pytest.importorskip("fastapi", reason="install the `service` extra")
    from nexarm_service.profiles import RobotProfile
    from nexarm_service.rollout import RolloutApi

    profile = RobotProfile(name="bench", follower_port="F", cameras={"front": {"source": "0"}})
    return RolloutApi().make_config("rollout", profile, str(path), {}, tmp_path).policy


def script_config(path, monkeypatch):
    from examples.nexarm import rollout
    from lerobot.configs import PreTrainedConfig

    monkeypatch.setattr(rollout, "build_camera_dicts", lambda args: {})
    args = rollout.parse_args(["--policy-path", str(path), "--no-joint-limits"])
    flags = [f for f in rollout.rollout_command(args) if f.startswith("--policy.pretrained_backbone_weights")]
    return PreTrainedConfig.from_pretrained(path, cli_overrides=[f.replace("--policy.", "--") for f in flags])


@pytest.mark.parametrize("entry_point", ["service", "script"])
@pytest.mark.parametrize(
    ("policy_type", "options", "backbone_tensor"),
    [
        ("act", SMALL_ACT, "model.backbone.layer4.1.bn2.weight"),
        ("diffusion", SMALL_UNET, "diffusion.rgb_encoder.1.backbone.7.1.bn2.weight"),
        (
            "diffusion",
            {**SMALL_UNET, "use_separate_rgb_encoder_per_camera": False},
            "diffusion.rgb_encoder.backbone.7.1.bn2.weight",
        ),
    ],
)
def test_backbone_is_downloaded_only_when_the_checkpoint_lacks_part_of_it(
    tmp_path, monkeypatch, downloads, entry_point, policy_type, options, backbone_tensor
):
    if policy_type == "diffusion":
        pytest.importorskip("diffusers", reason="install lerobot[diffusion]")
    config_class = {"act": ACTConfig, "diffusion": DiffusionConfig}[policy_type]
    path = tmp_path / "checkpoint"
    saved = save_checkpoint(config_class(**FEATURES, **options), path)

    def load():
        config = (
            service_config(path, tmp_path) if entry_point == "service" else script_config(path, monkeypatch)
        )
        return get_policy_class(policy_type).from_pretrained(path, config=config).state_dict()

    loaded = load()
    assert downloads == []
    assert loaded.keys() == saved.keys()
    assert all(torch.equal(loaded[name], saved[name]) for name in saved)

    # Loading is not strict, so without the download this tensor would silently stay random.
    drop_tensor(path, backbone_tensor)
    loaded = load()
    assert downloads
    assert torch.all(loaded[backbone_tensor] == 7)


def test_config_conflicts_and_adapters_keep_their_backbone_setting(tmp_path):
    from lerobot_robot_nexarm.policy_checkpoint import backbone_download_is_redundant

    config = ACTConfig(**FEATURES, **SMALL_ACT)
    save_checkpoint(config, tmp_path)
    assert backbone_download_is_redundant(config, tmp_path)
    assert not backbone_download_is_redundant(config, "owner/policy")
    config.use_peft = True  # the weights to check are the base model's
    assert not backbone_download_is_redundant(config, tmp_path)
