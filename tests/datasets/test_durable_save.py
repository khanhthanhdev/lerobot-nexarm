# Copyright 2026 The NexArm authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); see the LICENSE file at the repo root.

"""Saved episodes must survive a kill of the recorder at any moment, also in the middle of a save."""

import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lerobot.datasets import LeRobotDataset
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.dataset_writer import DatasetWriter
from lerobot_robot_nexarm import durable_save
from lerobot_robot_nexarm.durable_save import JOURNAL, repair_unfinished_save
from lerobot_robot_nexarm.streaming_recording import save_complete_episode

CAMERA = "observation.images.front"
FEATURES = {
    "action": {"dtype": "float32", "shape": (2,), "names": ["a", "b"]},
    CAMERA: {"dtype": "video", "shape": (48, 64, 3), "names": ["height", "width", "channels"]},
}
# (object, function after which the recorder dies) in the order a save calls them
KILL_POINTS = {
    "journal written": (durable_save, "_write_journal"),
    "data rows written": (DatasetWriter, "_save_episode_data"),
    "video in place": (DatasetWriter, "_save_episode_video"),
    "episode counted": (LeRobotDatasetMetadata, "save_episode"),
    "data file closed": (DatasetWriter, "close_writer"),
    "everything written": (durable_save, "_flush_to_disk"),
}


def record_episode(dataset, value):
    for _ in range(4):
        image = np.full((48, 64, 3), value, dtype=np.uint8)
        dataset.add_frame({"action": np.full(2, value, dtype=np.float32), CAMERA: image, "task": f"t{value}"})
    save_complete_episode(dataset, frames=4)


def open_recorder(root):
    if root.exists():
        return LeRobotDataset.resume("test/kill", root=root, streaming_encoding=True)
    return LeRobotDataset.create("test/kill", 10, root=root, features=FEATURES, streaming_encoding=True)


def saved_values(root):
    """The value recorded in each episode, after reading every row and video frame."""
    dataset = LeRobotDataset("test/kill", root=root, video_backend="pyav")
    assert len(dataset.hf_dataset) == dataset.num_frames == 4 * dataset.num_episodes
    values = []
    for start in range(0, len(dataset), 4):
        items = [dataset[start + i] for i in range(4)]
        (value,) = {float(item["action"][0]) for item in items}
        assert all(abs(float(item[CAMERA].mean()) * 255 - value) < 3 for item in items)
        assert {item["task"] for item in items} == {f"t{value:.0f}"}
        values.append(value)
    return values


def die_after(owner, name):
    original = getattr(owner, name)

    def replacement(*args, **kwargs):
        original(*args, **kwargs)
        os.kill(os.getpid(), signal.SIGKILL)

    setattr(owner, name, replacement)


def main(root, kill_point):
    """The recorder that is killed: saves two episodes, then dies while recording or saving the third."""
    dataset = open_recorder(root)
    record_episode(dataset, 50)
    record_episode(dataset, 100)
    if kill_point in KILL_POINTS:
        die_after(*KILL_POINTS[kill_point])
        record_episode(dataset, 150)
    os.kill(os.getpid(), signal.SIGKILL)


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="needs SIGKILL")
@pytest.mark.parametrize("kill_point", ["between takes", *KILL_POINTS])
def test_saved_episodes_survive_a_kill(tmp_path, kill_point):
    root = tmp_path / "data"
    command = [sys.executable, "-m", "tests.datasets.test_durable_save", str(root), kill_point]
    killed = subprocess.run(command, cwd=Path(__file__).parents[2], capture_output=True, text=True)
    assert killed.returncode == -signal.SIGKILL, killed.stderr[-2000:]

    before = {path: path.read_bytes() for path in sorted(root.glob("videos/*/*/*.mp4"))[:2]}
    repair_unfinished_save(root)
    # The third episode is kept only if its save had written everything.
    saved = [50, 100, 150] if kill_point == "everything written" else [50, 100]
    assert saved_values(root) == saved
    assert all(path.read_bytes() == content for path, content in before.items())
    assert not (root / JOURNAL).exists()

    dataset = open_recorder(root)
    record_episode(dataset, 200)
    dataset.finalize()
    assert saved_values(root) == [*saved, 200]


def test_a_failed_save_is_undone_and_a_running_one_is_left_alone(tmp_path, monkeypatch):
    root = tmp_path / "data"
    dataset = open_recorder(root)
    record_episode(dataset, 50)

    def disk_full(*args, **kwargs):
        repair_unfinished_save(root)  # what the engine does when the app lists datasets during a save
        assert (root / JOURNAL).exists()
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(LeRobotDatasetMetadata, "save_episode", disk_full)
    with pytest.raises(OSError, match="No space left"):
        record_episode(dataset, 100)
    dataset.finalize()
    assert saved_values(root) == [50]


@pytest.mark.parametrize("lost", ["videos/*/*/file-001.mp4", "data/*/file-001.parquet"])
def test_a_power_cut_that_loses_part_of_a_new_file_removes_that_episode(tmp_path, monkeypatch, lost):
    root = tmp_path / "data"
    dataset = open_recorder(root)
    record_episode(dataset, 50)
    monkeypatch.setattr(durable_save, "_remove_journal", lambda root: None)
    record_episode(dataset, 100)  # everything is written, but the journal is still there
    monkeypatch.undo()
    (path,) = root.glob(lost)
    content = path.read_bytes()
    # The file has its full length and a readable header or footer; the blocks between never reached the disk.
    start, end = (len(content) - 200, len(content)) if path.suffix == ".mp4" else (4, 400)
    path.write_bytes(content[:start] + bytes(end - start) + content[end:])
    repair_unfinished_save(root)
    assert saved_values(root) == [50]


def test_a_repair_keeps_episodes_that_another_program_added(tmp_path):
    root = tmp_path / "data"
    dataset = open_recorder(root)
    record_episode(dataset, 50)
    durable_save._write_journal(root)  # killed right after this, then another program resumed the dataset
    record_with_lerobot = LeRobotDataset.resume("test/kill", root=root)
    for value in (100, 150):
        for _ in range(4):
            image = np.full((48, 64, 3), value, dtype=np.uint8)
            action = np.full(2, value, dtype=np.float32)
            record_with_lerobot.add_frame({"action": action, CAMERA: image, "task": f"t{value}"})
        record_with_lerobot.save_episode()
    record_with_lerobot.finalize()
    repair_unfinished_save(root)
    assert saved_values(root) == [50, 100, 150]


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
