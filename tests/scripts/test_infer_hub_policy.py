# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
"""Commands that examples/nexarm/infer_hub_policy.py runs for the Hub presets, without network or hardware."""

import sys
from pathlib import Path

import pytest

from examples.nexarm import infer_hub_policy


def build(*argv):
    args, extra = infer_hub_policy.parse_args(list(argv))
    preset = infer_hub_policy.resolve(args)
    return infer_hub_policy.command(args, preset, Path("policy"), extra)


def test_sim_eval_uses_the_single_order_the_model_was_trained_on():
    cmd = build("planbind", "--policy.planbind_latency=6")
    assert cmd[1:3] == ["-m", "lerobot_env_nexarm.stage_eval"]
    assert "--env.stack_order=red,blue,black" in cmd
    # Unknown flags reach lerobot-nexarm-eval unchanged.
    assert cmd[-1] == "--policy.planbind_latency=6"
    # TurboVLA is prompt-conditioned with no fixed order, so the env keeps cycling orders and prompts.
    assert not any(arg.startswith("--env.stack_order") for arg in build("turbovla"))


def test_planbind_preset_points_inside_the_multi_run_repo():
    args, _ = infer_hub_policy.parse_args(
        ["planbind", "--subfolder", "/train_onestep/checkpoints/060000/pretrained_model/"]
    )
    preset = infer_hub_policy.resolve(args)
    assert (preset.repo_id, preset.subfolder) == (
        "thanhkt/plan-bind-d1",
        "train_onestep/checkpoints/060000/pretrained_model",
    )
    assert infer_hub_policy.resolve(infer_hub_policy.parse_args(["planbind"])[0]).subfolder.startswith(
        "train_planbind/"
    )


def test_downloaded_models_get_their_own_folders_and_are_reused_offline(monkeypatch, tmp_path):
    default, _ = infer_hub_policy.parse_args(["planbind"])
    other, _ = infer_hub_policy.parse_args(
        ["planbind", "--subfolder", "train_onestep/checkpoints/060000/pretrained_model"]
    )
    names = [infer_hub_policy.model_name(a, infer_hub_policy.resolve(a)) for a in (default, other)]
    assert names[0] == "planbind"
    assert names[1].startswith("planbind--") and "onestep" in names[1]

    # A folder that already holds a policy is used as is, so the robot PC needs no network.
    def no_network(*args, **kwargs):
        raise AssertionError("downloaded although the policy folder exists")

    monkeypatch.setattr(infer_hub_policy, "snapshot_download", no_network)
    folder = tmp_path / "planbind"
    folder.mkdir()
    (folder / "config.json").write_text("{}")
    assert infer_hub_policy.download_policy(infer_hub_policy.resolve(default), None, folder) == folder


def test_real_target_runs_rollout_with_the_downloaded_policy():
    cmd = build("bspline", "--target", "real", "--follower-port", "COM19", "--no-top-cam")
    assert Path(cmd[1]).name == "rollout.py"
    assert cmd[2:] == ["--policy-path", "policy", "--fps=30", "--follower-port", "COM19", "--no-top-cam"]


def test_presets_run_at_the_fps_of_their_training_data_unless_overridden():
    # The published models were trained on 30 fps data; rollout and the env default to 20 fps.
    assert "--env.fps=30" in build("planbind")
    assert [a for a in build("planbind", "--env.fps=20") if a.startswith("--env.fps")] == ["--env.fps=20"]
    assert "--fps=30" not in build("bspline", "--target", "real", "--fps", "20")


def test_repo_id_is_the_rollout_dataset_and_model_repo_the_model():
    argv = ["planbind", "--target", "real", "--model-repo", "owner/other", "--repo-id", "me/rollout_bowls"]
    args, extra = infer_hub_policy.parse_args(argv)
    assert infer_hub_policy.resolve(args).repo_id == "owner/other"
    assert extra == ["--repo-id", "me/rollout_bowls"]  # recorded by rollout.py, not downloaded
    assert infer_hub_policy.model_name(args, infer_hub_policy.resolve(args)).startswith(
        "planbind--owner_other"
    )


def test_turbovla_on_the_real_arm_requires_its_prompt(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["infer_hub_policy.py", "turbovla", "--target", "real"])
    # Fails before any download, so a missing prompt costs nothing.
    with pytest.raises(SystemExit, match="--task"):
        infer_hub_policy.main()
