#!/usr/bin/env python

"""Fit a sim camera's colour transform so its renders take on the real camera's colour cast.

The scenes are coloured and lit to match the front webcam. A camera with a different colour response (the
RealSense ``top`` camera renders the same table with a blue, washed-out cast) gets a 3x4 affine transform that
``NexArmMujocoBackend.render`` applies to its frames: ``rgb_out = matrix @ rgb + offset``, RGB in [0, 1].

For the first frame of evenly spaced recorded episodes, this poses the sim arm at the recorded
``observation.state`` and renders the camera without any transform. Bowls and arm do not line up pixel for
pixel, so the fit matches the colour distributions of all real against all sim pixels: the linear
Monge-Kantorovich transfer, which maps the sim pixels' mean and covariance exactly onto the real ones. It then
writes the transform for that camera into ``--output`` (other cameras' entries are kept) and a
real | sim | transformed preview image.

Rendering needs OpenGL (on headless Linux set ``MUJOCO_GL=egl``).

Example:
    uv run python tools/nexarm/fit_camera_color.py --repo-id thanhkt/nexarm_stack_bowls_20fps --camera top
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from lerobot_robot_nexarm.motors.mujoco_mapping import DEFAULT_JOINT_MAPPING_PATH, load_joint_mapping
from lerobot_robot_nexarm.motors.nexarm import JOINT_NAMES
from lerobot_robot_nexarm.nexarm_sim.mujoco_backend import DEFAULT_CAMERA_COLOR_PATH, NexArmMujocoBackend

SCHEMA = "nexarm_camera_color_v1"


def _sqrtm(matrix: np.ndarray) -> np.ndarray:
    """Square root of a symmetric positive semi-definite matrix."""
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    return (eigenvectors * np.sqrt(np.clip(eigenvalues, 1e-12, None))) @ eigenvectors.T


def fit_color_transfer(sim: np.ndarray, real: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Affine ``(matrix, offset)`` mapping the (N, 3) ``sim`` colours' mean and covariance onto ``real``'s."""
    cov_sim, cov_real = np.cov(sim.T), np.cov(real.T)
    root = _sqrtm(cov_sim)
    root_inv = np.linalg.inv(root)
    matrix = root_inv @ _sqrtm(root @ cov_real @ root) @ root_inv
    offset = real.mean(axis=0) - matrix @ sim.mean(axis=0)
    return matrix, offset


def apply_color_transform(image: np.ndarray, matrix: np.ndarray, offset: np.ndarray) -> np.ndarray:
    rgb = image.astype(np.float64) / 255.0 @ matrix.T + offset
    return (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--repo-id", default="thanhkt/nexarm_stack_bowls_20fps")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--camera", default="top", help="Dataset camera and sim camera with the same name")
    parser.add_argument("--episodes", type=int, default=8, help="Evenly spaced episodes to sample")
    parser.add_argument("--model", type=Path, default=Path("sim/description/mjcf/bowl_stack_scene.xml"))
    parser.add_argument("--joint-mapping", type=Path, default=DEFAULT_JOINT_MAPPING_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_CAMERA_COLOR_PATH)
    parser.add_argument("--preview", type=Path, default=Path("outputs/nexarm/camera_color_preview.png"))
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    from PIL import Image

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    args = parse_args(argv)
    total = LeRobotDataset(args.repo_id, root=args.root, episodes=[0]).meta.total_episodes
    episodes = sorted(set(np.linspace(0, total - 1, args.episodes).round().astype(int).tolist()))
    dataset = LeRobotDataset(args.repo_id, root=args.root, episodes=episodes, return_uint8=True)
    image_key = f"observation.images.{args.camera}"
    height, width = dataset.meta.features[image_key]["shape"][:2]
    names = list(dataset.meta.features["observation.state"]["names"])
    order = [names.index(f"{name}.pos") for name in JOINT_NAMES]
    episode_index = np.asarray(dataset.hf_dataset["episode_index"])

    backend = NexArmMujocoBackend(
        model_path=args.model,
        fps=dataset.meta.fps,
        camera_width=width,
        camera_height=height,
        camera_names=(args.camera,),
        joint_mapping=load_joint_mapping(args.joint_mapping),
        camera_color_path=None,
    )
    reals, sims = [], []
    try:
        for episode in episodes:
            item = dataset[int(np.flatnonzero(episode_index == episode)[0])]
            raw = np.asarray(item["observation.state"], dtype=np.float64)[order]
            backend.set_joint_positions({f"{name}.pos": raw[i] for i, name in enumerate(JOINT_NAMES)})
            reals.append(np.asarray(item[image_key]).transpose(1, 2, 0))
            sims.append(backend.render(args.camera))
    finally:
        backend.close()

    matrix, offset = fit_color_transfer(
        np.concatenate([s.reshape(-1, 3) for s in sims]) / 255.0,
        np.concatenate([r.reshape(-1, 3) for r in reals]) / 255.0,
    )
    existing = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
    cameras = existing.get("cameras", {})
    cameras[args.camera] = {
        "matrix": np.round(matrix, 5).tolist(),
        "offset": np.round(offset, 5).tolist(),
        "source": {"repo_id": args.repo_id, "episodes": episodes, "model": args.model.as_posix()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"schema": SCHEMA, "cameras": dict(sorted(cameras.items()))}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"{args.camera}: matrix {np.round(matrix, 3).tolist()} offset {np.round(offset, 3).tolist()}")
    print(f"wrote {args.output}")

    rows = [
        np.concatenate([r, s, apply_color_transform(s, matrix, offset)], axis=1)
        for r, s in zip(reals, sims, strict=True)
    ]
    args.preview.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows[:3], axis=0)).save(args.preview)
    print(f"wrote {args.preview} (real | sim | transformed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
