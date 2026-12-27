# Copyright 2026 The NexArm authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); see the LICENSE file at the repo root.

"""Save episodes so that a killed recorder or a power cut never costs an episode that was already saved.

LeRobot keeps the data and episode parquet files open for the whole session, and neither can be read before
they are closed. It also appends each episode to the video file that holds the earlier ones, and rewrites
``info.json``, ``stats.json`` and ``tasks.parquet`` in place. So here:

- every episode gets its own data, episode and video files, closed and flushed to disk before the save
  counts. Files of earlier episodes are never opened for writing again.
- a journal beside ``meta/`` holds the three rewritten files as they were before the save, and the list of
  files that existed. It is there only while a save runs. ``repair_unfinished_save()`` uses it after a kill.

This relies on private names of the pinned LeRobot: ``DatasetWriter._latest_episode``, and
``_metadata_buffer`` and ``_close_writer()`` of ``LeRobotDatasetMetadata``.
"""

import base64
import contextlib
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import av
import pyarrow.parquet as pq
from filelock import FileLock, Timeout

logger = logging.getLogger(__name__)

JOURNAL = "unfinished_save.json"
# info.json is last: a repair that is itself cut short must not look complete before everything is back.
REWRITTEN = ("meta/stats.json", "meta/tasks.parquet", "meta/info.json")
EPISODE_FILES = ("data/*/*.parquet", "meta/episodes/*/*.parquet", "videos/*/*/*.mp4")


def save_episode_durably(dataset: Any) -> None:
    """``dataset.save_episode()``, after which the episode survives a kill or a power cut.

    If it raises, the dataset is back to the episodes saved before and is finalized: no more can be recorded.
    Open the dataset again to read it; ``dataset.meta.episodes`` holds only the last episode from here on.
    """
    root = Path(dataset.root)
    with _save_lock(root, timeout=10):  # a repair that looks at the dataset holds it for a moment
        try:
            _write_journal(root)
            dataset.save_episode()
            dataset.writer.close_writer()
            dataset.meta._close_writer()
            _flush_to_disk(root)
        except BaseException:
            _abandon(dataset)
            try:
                _repair(root)
            except Exception:  # the journal stays, so the next one to open the dataset repairs it
                logger.exception("could not undo the failed save in %s", root)
            raise
        _remove_journal(root)
    # Continue as LeRobot does after resume(): the next episode goes into new files.
    last = {key: value[0] for key, value in dataset.meta.latest_episode.items()}
    dataset.meta.episodes = [last]
    dataset.meta.latest_episode = None
    dataset.writer._latest_episode = None


def repair_unfinished_save(root: Path) -> None:
    """Undo a save that was cut short, so that the dataset loads with every episode saved before it.

    Removes only files that the cut-short save created and puts back ``info.json``, ``stats.json`` and
    ``tasks.parquet``. If that save had in fact written everything, its episode is kept. Does nothing for a
    dataset without a journal or while another recorder is saving.
    """
    if not (root / JOURNAL).exists():
        return
    try:
        with _save_lock(root, timeout=0):
            _repair(root)
    except Timeout:
        return  # that save is still running
    except (OSError, ValueError):
        logger.exception("could not repair the unfinished save in %s", root)


def _save_lock(root: Path, timeout: float) -> FileLock:
    """Held while saving; the system releases it when the process dies. Beside the dataset, not part of it."""
    return FileLock(str(root.with_name(f".{root.name}.save.lock")), timeout=timeout)


def _episode_files(root: Path) -> list[Path]:
    return [path for pattern in EPISODE_FILES for path in root.glob(pattern)]


def _new_files(root: Path, known: list[str]) -> list[Path]:
    known_files = set(known)
    return [path for path in _episode_files(root) if path.relative_to(root).as_posix() not in known_files]


def _write_journal(root: Path) -> None:
    before = {
        name: base64.b64encode((root / name).read_bytes()).decode() if (root / name).exists() else None
        for name in REWRITTEN
    }
    files = [path.relative_to(root).as_posix() for path in _episode_files(root)]
    _replace(root / JOURNAL, json.dumps({"before": before, "files": files}).encode())


def _remove_journal(root: Path) -> None:
    (root / JOURNAL).unlink(missing_ok=True)
    _sync(root)


def _flush_to_disk(root: Path) -> None:
    new = _new_files(root, json.loads((root / JOURNAL).read_bytes())["files"])
    written = [*new, *(root / name for name in REWRITTEN)]
    with ThreadPoolExecutor(len(written)) as pool:  # together they take as long as the slowest one
        list(pool.map(_sync, written))
    for folder in {parent for path in written for parent in path.parents if parent.is_relative_to(root)}:
        _sync(folder)


def _repair(root: Path) -> None:
    journal = root / JOURNAL
    if not journal.exists():
        return
    saved = json.loads(journal.read_bytes())
    new = _new_files(root, saved["files"])
    if _is_complete(root, new):
        logger.warning("the last save in %s was cut short but is complete; the episode is kept", root)
    else:
        if sum(path.is_relative_to(root / "data") for path in new) > 1:
            raise ValueError("another program added episodes after the save that was cut short")
        logger.warning("removing an episode from %s whose save was cut short", root)
        for path in new:
            path.unlink()
        for name, content in saved["before"].items():
            if content is None:
                (root / name).unlink(missing_ok=True)
            else:
                _replace(root / name, base64.b64decode(content))
    _remove_journal(root)


def _is_complete(root: Path, new: list[Path]) -> bool:
    """Whether every episode that ``info.json`` counts can be read, including one saved by another program.

    The ``new`` files are read to the end: after a power cut a file can have its header but not its contents.
    """
    try:
        info = json.loads((root / "meta/info.json").read_bytes())
        json.loads((root / "meta/stats.json").read_bytes())
        pq.read_metadata(root / "meta/tasks.parquet")
        episodes = sum(pq.read_metadata(path).num_rows for path in root.glob("meta/episodes/*/*.parquet"))
        rows = sum(pq.read_metadata(path).num_rows for path in root.glob("data/*/*.parquet"))
        for path in new:
            if path.suffix == ".parquet":
                pq.read_table(path)
                continue
            with av.open(str(path)) as video:
                if sum(1 for _ in video.decode(video=0)) != video.streams.video[0].frames:
                    return False
        return (episodes, rows) == (info["total_episodes"], info["total_frames"])
    except Exception:  # whatever a half-written file raises
        return False


def _abandon(dataset: Any) -> None:
    """Close the dataset after a failed save without letting LeRobot write the failed episode's metadata."""
    dataset.meta._metadata_buffer.clear()
    for close in (dataset.writer.close_writer, dataset.meta._close_writer, dataset.finalize):
        with contextlib.suppress(Exception):
            close()


def _replace(path: Path, content: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_bytes(content)
        _sync(temporary)
        os.replace(temporary, path)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise
    _sync(path.parent)


def _sync(path: Path) -> None:
    if os.name == "nt" and path.is_dir():
        return  # Windows cannot flush a folder
    descriptor = os.open(path, os.O_RDWR if path.is_file() else os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
