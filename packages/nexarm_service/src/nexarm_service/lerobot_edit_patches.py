# Copyright 2026 The NexArm authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); see the LICENSE file at the repo root.

"""Speeds up LeRobot's dataset edits by wrapping private functions of ``lerobot.datasets.dataset_tools``.

LeRobot copies the kept part of a video only when every kept episode starts on a keyframe; one that does
not makes it re-encode the whole file. ``tools/nexarm/trim_idle_start.py`` used to leave such starts. Here
the copy begins at the keyframe before the episode, and ``from_timestamp`` skips the extra frames.

LeRobot also reads a whole episodes parquet file again for each episode kept from it. Here each file is
read once while the episode metadata of one output is written.

The wrappers are installed once and stay. What one edit records is in a context variable, so edits in
other threads never see it, and outside an edit they only call LeRobot's functions. If a LeRobot upgrade
removes a wrapped function or changes its parameters, that speed-up is left out and LeRobot's own code runs.
"""

import bisect
import inspect
import logging
import threading
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

Span = tuple[int, int]  # first frame, and the frame after the last

_install_lock = threading.Lock()
_installed = False


def install() -> None:
    """Wrap LeRobot's functions, once per process."""
    global _installed
    from lerobot.datasets import dataset_tools

    with _install_lock:
        if not _installed:
            _copy_from_keyframes(dataset_tools)
            _read_episodes_files_once(dataset_tools)
            _installed = True


def _have_parameters(module: Any, expected: dict[str, list[str]]) -> bool:
    for name, parameters in expected.items():
        function = getattr(module, name, None)
        if not callable(function) or list(inspect.signature(function).parameters) != parameters:
            logger.warning("LeRobot's %s changed; dataset edits run without its speed-up", name)
            return False
    return True


# -- videos -----------------------------------------------------------------------------------
@dataclass
class _VideoEdit:
    # Source video -> the frames of every episode in it, kept or not.
    episodes: dict[Path, list[Span]] = field(default_factory=dict)
    # Output video copied from keyframes -> each kept episode's source frames and its first output frame.
    starts: dict[Path, dict[Span, int]] = field(default_factory=dict)


_video_edit: ContextVar[_VideoEdit | None] = ContextVar("nexarm_video_edit", default=None)


def _segments_from_keyframes(
    keep: list[Span], episodes: list[Span], cuts: frozenset[int]
) -> tuple[list[Span], dict[Span, int]] | None:
    """The frames to copy so that `keep` can be cut at keyframes, and where each span then starts.

    None if a span has no keyframe before it, spans overlap, or the extra frames would belong to an episode
    that is not kept: deleted footage must not stay in the file.
    """
    keyframes = sorted(cuts)
    segments: list[list[int]] = []
    starts: dict[Span, int] = {}
    copied = 0  # frames in the segments before the last one
    for start, end in sorted(keep):
        before = bisect.bisect_right(keyframes, start)
        if before == 0 or (segments and start < segments[-1][1]):
            return None
        keyframe = keyframes[before - 1]
        if segments and keyframe <= segments[-1][1]:
            keyframe = segments[-1][1]
            segments[-1][1] = end
        else:
            if segments:
                copied += segments[-1][1] - segments[-1][0]
            segments.append([keyframe, end])
        if any(keyframe < other_end and other_start < start for other_start, other_end in episodes):
            return None
        starts[(start, end)] = copied + start - segments[-1][0]
    return [(start, end) for start, end in segments], starts


def _copy_from_keyframes(dataset_tools: Any) -> None:
    if not _have_parameters(
        dataset_tools,
        {
            "_copy_and_reindex_videos": ["src_dataset", "dst_meta", "episode_mapping"],
            "_try_keep_episodes_from_video_by_stream_copy": [
                "input_path",
                "output_path",
                "episodes_to_keep",
                "fps",
            ],
        },
    ):
        return
    from lerobot_robot_nexarm.video_cuts import clean_cuts  # imports PyTorch: not at engine start

    copy_videos: Callable[..., dict[int, dict]] = dataset_tools._copy_and_reindex_videos
    stream_copy: Callable[..., bool] = dataset_tools._try_keep_episodes_from_video_by_stream_copy

    def stream_copy_from_keyframes(
        input_path: Path, output_path: Path, episodes_to_keep: list[Span], fps: float
    ) -> bool:
        if stream_copy(input_path, output_path, episodes_to_keep, fps):
            return True
        edit = _video_edit.get()
        if edit is None or input_path not in edit.episodes:
            return False
        plan = _segments_from_keyframes(episodes_to_keep, edit.episodes[input_path], clean_cuts(input_path))
        if plan is None or not stream_copy(input_path, output_path, plan[0], fps):
            return False
        edit.starts[output_path] = plan[1]
        return True

    def copy_and_reindex_videos(
        src_dataset: Any, dst_meta: Any, episode_mapping: dict[int, int]
    ) -> dict[int, dict]:
        meta = src_dataset.meta
        if meta.episodes is None:
            return copy_videos(src_dataset, dst_meta, episode_mapping)
        edit = _VideoEdit()
        spans: dict[str, list[Span]] = {}
        for key in meta.video_keys:
            chunks, files, starts, ends = (
                list(meta.episodes[f"videos/{key}/{column}"])
                for column in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
            )
            # Rounded as LeRobot does, to find the same spans again.
            spans[key] = [
                (round(s * meta.fps), round(e * meta.fps)) for s, e in zip(starts, ends, strict=True)
            ]
            for chunk, file, span in zip(chunks, files, spans[key], strict=True):
                path = src_dataset.root / meta.video_path.format(
                    video_key=key, chunk_index=chunk, file_index=file
                )
                edit.episodes.setdefault(path, []).append(span)

        token = _video_edit.set(edit)
        try:
            videos = copy_videos(src_dataset, dst_meta, episode_mapping)
        finally:
            _video_edit.reset(token)

        # LeRobot assumes the episodes lie end to end in the output; skip the frames copied before each.
        moved = set()
        for key in meta.video_keys:
            for old, new in episode_mapping.items():
                video = videos[new]
                path = dst_meta.root / dst_meta.video_path.format(
                    video_key=key,
                    chunk_index=video[f"videos/{key}/chunk_index"],
                    file_index=video[f"videos/{key}/file_index"],
                )
                if path in edit.starts:
                    start, end = spans[key][old]
                    first = edit.starts[path][(start, end)]
                    video[f"videos/{key}/from_timestamp"] = first / meta.fps
                    video[f"videos/{key}/to_timestamp"] = (first + end - start) / meta.fps
                    moved.add(path)
        if moved != set(edit.starts):
            raise RuntimeError(f"no episode uses the copied videos {sorted(set(edit.starts) - moved)}")
        return videos

    dataset_tools._copy_and_reindex_videos = copy_and_reindex_videos
    dataset_tools._try_keep_episodes_from_video_by_stream_copy = stream_copy_from_keyframes


# -- episode metadata -------------------------------------------------------------------------
# The last episodes file read, while the metadata of an edit is written. Kept episodes come in order, so one
# file is enough and a dataset with many files does not stay in memory.
_episodes_file: ContextVar[dict[Path, Any] | None] = ContextVar("nexarm_episodes_file", default=None)


def _read_episodes_files_once(dataset_tools: Any) -> None:
    if not _have_parameters(
        dataset_tools,
        {
            "_copy_and_reindex_episodes_metadata": [
                "src_dataset",
                "dst_meta",
                "episode_mapping",
                "data_metadata",
                "video_metadata",
            ],
            "_load_episode_with_stats": ["src_dataset", "episode_idx"],
        },
    ):
        return
    import pandas as pd

    from lerobot.datasets.utils import DEFAULT_EPISODES_PATH

    copy_metadata: Callable[..., None] = dataset_tools._copy_and_reindex_episodes_metadata
    load_episode: Callable[..., dict] = dataset_tools._load_episode_with_stats

    def load_episode_with_stats(src_dataset: Any, episode_idx: int) -> dict:
        cached = _episodes_file.get()
        if cached is None:
            return load_episode(src_dataset, episode_idx)
        episode = src_dataset.meta.episodes[episode_idx]
        path = src_dataset.root / DEFAULT_EPISODES_PATH.format(
            chunk_index=episode["meta/episodes/chunk_index"], file_index=episode["meta/episodes/file_index"]
        )
        if path not in cached:
            cached.clear()
            cached[path] = pd.read_parquet(path)
        episodes = cached[path]
        return episodes[episodes["episode_index"] == episode_idx].iloc[0].to_dict()

    def copy_and_reindex_episodes_metadata(
        src_dataset: Any,
        dst_meta: Any,
        episode_mapping: dict[int, int],
        data_metadata: dict[int, dict],
        video_metadata: dict[int, dict] | None = None,
    ) -> None:
        token = _episodes_file.set({})
        try:
            copy_metadata(src_dataset, dst_meta, episode_mapping, data_metadata, video_metadata)
        finally:
            _episodes_file.reset(token)

    dataset_tools._copy_and_reindex_episodes_metadata = copy_and_reindex_episodes_metadata
    dataset_tools._load_episode_with_stats = load_episode_with_stats
