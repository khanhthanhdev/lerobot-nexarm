"""Offline check of the occlusion variants on the held-out real episodes (see README.md).

For every `--stride`-th frame of the held-out episodes, each checkpoint predicts an action chunk; the first
`--steps` actions (the part a rollout executes) are compared with the recorded ones in servo ticks. Each
checkpoint is scored with whole views and with each camera blanked, which shows how much it relies on that
camera. This ranks the variants before the real-arm rollouts; it does not replace them.

    uv run --no-sync python experiments/261116-act-occlusion-masking/eval_heldout.py \
        experiments/261116-act-occlusion-masking/outputs/{baseline,patch10}/checkpoints/last/pretrained_model
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from lerobot.datasets import LeRobotDataset
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.import_utils import register_third_party_plugins


def main() -> None:
    """Score every checkpoint on the held-out episodes and write a JSON and a Markdown table."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoints", nargs="+", type=Path, help="pretrained_model folders")
    parser.add_argument("--repo-id", default="thanhkt/nexarm_stack_bowls_sim_real_realonly")
    parser.add_argument("--root", default="outputs/datasets/nexarm_stack_bowls_sim_real_realonly")
    parser.add_argument(
        "--eval-split", type=float, default=0.1, help="as in train.yaml: the last 10 %% of episodes"
    )
    parser.add_argument("--stride", type=int, default=5, help="score every n-th frame")
    parser.add_argument(
        "--steps", type=int, default=20, help="actions compared per chunk (executed per chunk)"
    )
    parser.add_argument(
        "--blank", nargs="*", default=["front", "top", "wrist"], help="cameras to blank, one at a time"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--out", type=Path, default=Path("experiments/261116-act-occlusion-masking/outputs/eval_heldout")
    )
    args = parser.parse_args()
    register_third_party_plugins()

    meta = LeRobotDataset(args.repo_id, root=args.root).meta
    total = meta.total_episodes
    joints = [name.removesuffix(".pos") for name in meta.features[ACTION]["names"]]
    held_out = list(range(total - math.ceil(total * args.eval_split), total))
    results: dict[str, dict[str, dict[str, float]]] = {}
    for path in args.checkpoints:
        name = path.parts[-4] if path.parts[-3] == "checkpoints" else str(path)
        policy_cls = get_policy_class(json.loads((path / "config.json").read_text())["type"])
        policy = policy_cls.from_pretrained(path).to(args.device).eval()
        config = policy.config
        config.device = args.device
        preprocessor, postprocessor = make_pre_post_processors(config, pretrained_path=path)
        dataset = LeRobotDataset(
            args.repo_id,
            root=args.root,
            episodes=held_out,
            delta_timestamps=resolve_delta_timestamps(config, meta),
        )
        indices = list(range(0, len(dataset), args.stride))
        loader = DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=32, num_workers=8)
        settings = {"whole": []} | {
            camera: [f"observation.images.{camera}"]
            for camera in args.blank
            if f"observation.images.{camera}" in config.image_features
        }
        errors: dict[str, list[torch.Tensor]] = {setting: [] for setting in settings}
        # Reference: the error of holding the current position for the whole chunk.
        hold: list[torch.Tensor] = []
        with torch.no_grad():
            for batch in loader:
                target = batch[ACTION][:, : args.steps].clone()  # ticks
                valid = ~batch["action_is_pad"][:, : args.steps]
                hold.append((batch[OBS_STATE][:, None] - target).abs()[valid])
                inputs = preprocessor(batch)
                for setting, blank in settings.items():
                    config.blank_camera_keys = blank
                    chunk = policy.predict_action_chunk(inputs)[:, : args.steps]
                    predicted = postprocessor(chunk).to(target.device)
                    errors[setting].append((predicted - target).abs()[valid])
        config.blank_camera_keys = []

        def summarize(chunks: list[torch.Tensor]) -> dict[str, float]:
            error = torch.cat(chunks)  # (valid actions, joints)
            return {"all": error.mean().item()} | {
                joint: error[:, i].mean().item() for i, joint in enumerate(joints)
            }

        results.setdefault("hold current position", {"whole": summarize(hold)})
        results[name] = {setting: summarize(chunks) for setting, chunks in errors.items()}
        print(name, json.dumps({s: round(r["all"], 1) for s, r in results[name].items()}), flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    gripper = next(joint for joint in joints if "gripper" in joint)
    settings = sorted({s for r in results.values() for s in r}, key=lambda s: (s != "whole", s))
    lines = [
        f"Mean absolute error of the first {args.steps} actions, servo ticks (4096 per turn), held-out episodes "
        f"{held_out[0]}-{held_out[-1]}, every {args.stride}th frame. Gripper error in parentheses.",
        "",
        "| Variant | "
        + " | ".join("whole views" if s == "whole" else f"{s} blanked" for s in settings)
        + " |",
        "| --- |" + " --- |" * len(settings),
    ]
    for name, result in results.items():
        cells = [
            f"{result[s]['all']:.1f} ({result[s][gripper]:.1f})" if s in result else "" for s in settings
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    (args.out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
