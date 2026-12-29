# Copyright 2026 The NexArm authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); see the LICENSE file at the repo root.

"""Recording with streaming video encoding must never save a take whose video lost frames."""

import sys
import threading

import numpy as np
import pytest

from examples.nexarm import record as record_script
from lerobot.datasets import LeRobotDataset, video_utils
from lerobot_robot_nexarm import streaming_recording
from lerobot_robot_nexarm.streaming_recording import IncompleteTakeError, save_complete_episode

CAMERA = "observation.images.front"


def test_only_a_take_with_every_video_frame_is_saved(tmp_path):
    root = tmp_path / "data"
    dataset = LeRobotDataset.create(
        "test/streaming",
        10,
        root=root,
        features={
            "action": {"dtype": "float32", "shape": (2,), "names": ["a", "b"]},
            CAMERA: {"dtype": "video", "shape": (48, 64, 3), "names": ["height", "width", "channels"]},
        },
        streaming_encoding=True,
    )

    def record_take():
        for _ in range(5):
            image = np.zeros((48, 64, 3), dtype=np.uint8)
            dataset.add_frame({"action": np.zeros(2, dtype=np.float32), CAMERA: image, "task": "t"})

    record_take()
    with pytest.raises(IncompleteTakeError):
        save_complete_episode(dataset, frames=6)  # the video is one frame short
    dataset.clear_episode_buffer()
    assert {path.name for path in root.iterdir()} == {"meta"}  # no data rows and no half-made videos

    for _ in range(2):  # the next takes are not affected
        record_take()
        save_complete_episode(dataset, frames=5)
    dataset.finalize()
    loaded = LeRobotDataset("test/streaming", root=root)
    assert loaded.num_episodes == 2
    assert len(loaded.hf_dataset) == loaded.num_frames == 10
    assert loaded.meta.stats[CAMERA]["count"] == 10  # weighed per frame, like episodes recorded without it


@pytest.mark.parametrize(
    ("encoder", "error"), [("slow", None), ("crashes", "out of memory"), ("stalls", "discarded")]
)
def test_a_full_frame_queue_at_the_end_of_a_take_never_hangs_the_save(tmp_path, monkeypatch, encoder, error):
    dataset = LeRobotDataset.create(
        "test/full-queue",
        10,
        root=tmp_path / "data",
        features={CAMERA: {"dtype": "video", "shape": (48, 64, 3), "names": ["height", "width", "channels"]}},
        streaming_encoding=True,
        encoder_queue_maxsize=4,
    )
    encoding, go_on = threading.Event(), threading.Event()
    to_image = video_utils.Image.fromarray

    def encode(frame):
        encoding.set()
        go_on.wait(30)
        if encoder == "crashes":
            raise RuntimeError("out of memory")
        return to_image(frame)

    monkeypatch.setattr(video_utils.Image, "fromarray", encode)
    if encoder == "stalls":
        monkeypatch.setattr(streaming_recording, "ENCODER_STALL_S", 0.3)
    for _ in range(5):  # the encoder holds the first frame, the other four fill its queue
        dataset.add_frame({CAMERA: np.zeros((48, 64, 3), dtype=np.uint8), "task": "t"})
        assert encoding.wait(10)

    errors = []

    def save():
        try:
            save_complete_episode(dataset, frames=5)
        except RuntimeError as exc:
            errors.append(str(exc))

    saving = threading.Thread(target=save, daemon=True)
    saving.start()
    if encoder != "stalls":
        threading.Timer(0.3, go_on.set).start()
    saving.join(20)
    hung = saving.is_alive()
    go_on.set()
    assert not hung
    if error is None:
        assert not errors and dataset.num_episodes == 1
    else:
        assert len(errors) == 1 and error in errors[0]
        dataset.clear_episode_buffer()
        assert dataset.num_episodes == 0
    dataset.finalize()


@pytest.mark.parametrize(("seconds", "streams"), [(10, True), (600, False)])
def test_record_script_streams_only_takes_that_fit_the_encoder_queue(monkeypatch, seconds, streams):
    commands = []
    monkeypatch.setattr(record_script.subprocess, "run", lambda cmd, check: commands.append(cmd))
    argv = ["record.py", "--repo-id", "me/x", "--no-top-cam", "--fps", "20", "--episode-time", str(seconds)]
    monkeypatch.setattr(sys, "argv", argv)
    record_script.main()
    flags = dict(arg.split("=", 1) for arg in commands[0][2:])
    assert (flags.get("--dataset.streaming_encoding") == "true") is streams
    if streams:
        assert int(flags["--dataset.encoder_queue_maxsize"]) > 20 * seconds
