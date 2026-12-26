#!/usr/bin/env python3
"""Copy a local LeRobot dataset without the still frames at the start of each episode.

A teleoperated episode starts recording before the operator moves the leader, so its first second or two
show the same scene and state while the action holds still. Every one of those frames teaches the policy
"stay at the rest pose", and the same observation a moment later teaches "move", so a policy can hesitate
at the start of a rollout. This tool cuts each episode up to ``--margin`` frames before the leader first
moves more than ``--threshold`` ticks in any joint (gripper included); the end of each episode is kept.
The cut is moved back by up to 5 frames when that makes the episode start on a keyframe of every camera, so
that deleting episodes from the copy, or splitting it, can copy the video instead of re-encoding it.

Nothing is re-encoded: the videos are hard-linked from the source (copied when the two roots are on
different filesystems), and each episode's video start time moves by the frames cut, so every kept frame
decodes to the same image as in the source. Frame indices, timestamps, global indices, episode lengths,
the per-episode stats of the non-video features and ``meta/stats.json`` are rewritten; image stats keep
the source's values.

Example:
    uv run python tools/nexarm/trim_idle_start.py \\
        --root outputs/datasets/nexarm_stack_bowls_sim_real_realonly \\
        --new-root outputs/datasets/nexarm_stack_bowls_sim_real_realonly_trimmed \\
        --new-repo-id thanhkt/nexarm_stack_bowls_sim_real_realonly_trimmed
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.datasets.compute_stats import compute_episode_stats
from lerobot.datasets.dataset_tools import recompute_stats
from lerobot_robot_nexarm.local_dataset import load_local_dataset
from lerobot_robot_nexarm.video_cuts import clean_cuts

TIMESTAMP_TOLERANCE_S = 1e-4
# Idle frames worth keeping to start on a keyframe. Recordings have one every 2 frames, so they need 1.
MAX_EXTRA_FRAMES = 5


def idle_start_frames(actions: np.ndarray, threshold: float, margin: int) -> int:
    """Frames to cut: up to `margin` frames before the action first leaves its first value by > `threshold`."""
    moved = np.abs(actions - actions[0]).max(axis=1) > threshold
    if not moved.any():
        return 0
    return max(0, int(np.argmax(moved)) - margin)


def cut_on_keyframe(idle: int, cameras: list[tuple[frozenset[int], int]]) -> int:
    """The last cut of at most `idle` frames that starts every camera on a keyframe.

    `cameras` has each camera's clean cuts and the episode's first frame in that video. Returns `idle` itself
    when the cameras share no keyframe within `MAX_EXTRA_FRAMES` (a long or a different keyframe spacing).
    """
    for n in range(idle, max(0, idle - MAX_EXTRA_FRAMES) - 1, -1):
        if all(start + n in cuts for cuts, start in cameras):
            return n
    return idle


def _episode_cameras(
    root: Path, info: dict, video_keys: list[str]
) -> dict[int, list[tuple[frozenset[int], int]]]:
    """For each episode, every camera's clean cuts and the episode's first frame in that camera's video."""
    cuts: dict[Path, frozenset[int]] = {}
    cameras: dict[int, list[tuple[frozenset[int], int]]] = {}
    for path in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        for row in _read(path)[0].to_dict("records"):
            episode = cameras.setdefault(int(row["episode_index"]), [])
            for key in video_keys:
                video = root / info["video_path"].format(
                    video_key=key,
                    chunk_index=int(row[f"videos/{key}/chunk_index"]),
                    file_index=int(row[f"videos/{key}/file_index"]),
                )
                if video not in cuts:
                    cuts[video] = clean_cuts(video)
                episode.append((cuts[video], round(row[f"videos/{key}/from_timestamp"] * info["fps"])))
    return cameras


def _read(path: Path) -> tuple[pd.DataFrame, pa.Schema]:
    table = pq.read_table(path)
    return table.to_pandas(), table.schema


def _write(df: pd.DataFrame, schema: pa.Schema, path: Path) -> None:
    pq.write_table(pa.Table.from_pandas(df, schema=schema, preserve_index=False), path)


def _column_array(column: pd.Series) -> np.ndarray:
    """A data column as an array, vector features stacked to (frames, dim)."""
    values = column.to_numpy()
    return np.stack(values) if hasattr(values[0], "__len__") else values


def _link_or_copy(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def trim_dataset(
    root: Path, new_root: Path, new_repo_id: str, threshold: float, margin: int
) -> dict[int, int]:
    """Write the trimmed copy of `root` to `new_root`; returns the frames cut per episode."""
    if new_root.exists():
        raise FileExistsError(f"{new_root} already exists")
    info = json.loads((root / "meta" / "info.json").read_text())
    fps = info["fps"]
    features = info["features"]
    video_keys = [key for key, ft in features.items() if ft["dtype"] == "video"]

    cameras = _episode_cameras(root, info, video_keys)

    # Data and metadata are rewritten, so they are copied; only the videos may share the source's files.
    shutil.copytree(root, new_root, ignore=shutil.ignore_patterns("videos"))
    if (root / "videos").exists():
        shutil.copytree(root / "videos", new_root / "videos", copy_function=_link_or_copy)

    data_files = sorted((new_root / "data").glob("*/*.parquet"))
    tables = [_read(path) for path in data_files]
    cut: dict[int, int] = {}
    next_index = 0
    episode_rows: dict[int, pd.DataFrame] = {}
    for path, (df, schema) in zip(data_files, tables, strict=True):
        kept = []
        for episode, ep in df.sort_values("index").groupby("episode_index", sort=False):
            frame = ep["frame_index"].to_numpy()
            if not np.array_equal(frame, np.arange(len(ep))):
                raise ValueError(f"episode {episode}: frame_index is not 0..{len(ep) - 1}")
            if not np.allclose(ep["timestamp"].to_numpy(), frame / fps, atol=TIMESTAMP_TOLERANCE_S):
                raise ValueError(f"episode {episode}: timestamps are not frame_index / fps")
            idle = idle_start_frames(_column_array(ep["action"]), threshold, margin)
            n = cut_on_keyframe(idle, cameras[int(episode)])
            cut[int(episode)] = n
            ep = ep.iloc[n:].copy()
            ep["frame_index"] = np.arange(len(ep))
            ep["timestamp"] = (np.arange(len(ep)) / fps).astype(np.float32)
            ep["index"] = np.arange(next_index, next_index + len(ep))
            next_index += len(ep)
            episode_rows[int(episode)] = ep
            kept.append(ep)
        _write(pd.concat(kept), schema, path)

    numeric = {key: ft for key, ft in features.items() if ft["dtype"] not in ("video", "image", "string")}
    for path in sorted((new_root / "meta" / "episodes").glob("*/*.parquet")):
        episodes, schema = _read(path)
        for row in episodes.index:
            episode = int(episodes.at[row, "episode_index"])
            ep, n = episode_rows[episode], cut[episode]
            episodes.at[row, "length"] = len(ep)
            episodes.at[row, "dataset_from_index"] = int(ep["index"].iloc[0])
            episodes.at[row, "dataset_to_index"] = int(ep["index"].iloc[-1]) + 1
            for key in video_keys:
                episodes.at[row, f"videos/{key}/from_timestamp"] += n / fps
            data = {key: _column_array(ep[key]) for key in numeric}
            for key, stats in compute_episode_stats(data, numeric).items():
                for name, value in stats.items():
                    column = f"stats/{key}/{name}"
                    old = np.asarray(episodes.at[row, column])
                    episodes.at[row, column] = np.asarray(value, dtype=old.dtype).reshape(old.shape).tolist()
        _write(episodes, schema, path)

    info["total_frames"] = next_index
    (new_root / "meta" / "info.json").write_text(json.dumps(info, indent=4))
    recompute_stats(load_local_dataset(new_repo_id, new_root))
    return cut


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, required=True, help="Source dataset root (left unchanged).")
    parser.add_argument(
        "--new-root", type=Path, required=True, help="Root of the trimmed copy; must not exist."
    )
    parser.add_argument("--new-repo-id", required=True, help="repo_id of the trimmed copy, used to load it.")
    parser.add_argument(
        "--threshold", type=float, default=10.0, help="Ticks the leader must move to end the still start."
    )
    parser.add_argument("--margin", type=int, default=3, help="Still frames kept before the first motion.")
    args = parser.parse_args()

    cut = trim_dataset(args.root, args.new_root, args.new_repo_id, args.threshold, args.margin)
    frames = np.array(list(cut.values()))
    print(
        f"Cut {frames.sum()} frames from {len(frames)} episodes "
        f"(median {np.median(frames):.0f}, max {frames.max()}) into {args.new_root}"
    )


if __name__ == "__main__":
    main()
