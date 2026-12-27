# Copyright 2026 The NexArm authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); see the LICENSE file at the repo root.

"""Encode camera video while recording, without ever saving a take that lost frames.

LeRobot's streaming encoder drops a frame when its queue stays full for 0.1 s. It only logs that, and
``save_episode()`` then stores a video whose later frames belong to earlier rows. LeRobot has no public way
to ask whether frames were dropped, so this module reads private names of the pinned version:
``DatasetWriter._streaming_encoder``, and ``_dropped_frames``, ``_frame_queues`` and ``_threads`` of
``StreamingVideoEncoder``. ``_dropped_frames`` only ends a bad take early; what decides whether a take is
saved is the number of frames in the finished video files.
"""

import shutil
import time
from typing import Any

import av
import numpy as np

from lerobot_robot_nexarm.durable_save import save_episode_durably

ENCODER_THREADS = 2  # per camera; the codec's own choice takes three times the memory for no gain here
# Raw frames waiting for all encoders together. The queues stay almost empty unless the encoder stalls.
MAX_QUEUED_BYTES = 1_500_000_000
ENCODER_STALL_S = 120.0  # as long as LeRobot waits for an encoder to finish


class IncompleteTakeError(RuntimeError):
    def __init__(self) -> None:
        super().__init__(
            "this computer could not encode the camera video fast enough, so the current take lost frames "
            "and was discarded. Episodes saved before it are kept. Close other programs, or use fewer or "
            "smaller cameras, then resume the dataset"
        )


def take_frames(fps: int, seconds: float) -> float:
    """The most frames a take of this length can have, with a second to spare for pauses and timing."""
    return fps * (seconds + 1)


def max_queued_frames(bytes_per_tick: int) -> int:
    """Queue length per camera that keeps to the memory limit; ``bytes_per_tick`` is one frame of each."""
    return max(1, MAX_QUEUED_BYTES // bytes_per_tick)


def check_no_frames_dropped(dataset: Any) -> None:
    """Call after ``add_frame()``: a take that lost a frame cannot be saved, so there is no point going on."""
    encoder = dataset.writer._streaming_encoder
    if encoder is not None and encoder._dropped_frames:
        raise IncompleteTakeError


def save_complete_episode(dataset: Any, frames: int) -> None:
    """``save_episode_durably()``, but only if every video has all ``frames`` of the take.

    The videos are finished and counted first because ``save_episode()`` writes the data rows before it
    looks at them. On an error nothing of the take is in the dataset; the caller clears the episode buffer.
    """
    encoder = dataset.writer._streaming_encoder
    if encoder is None:
        save_episode_durably(dataset)
        return
    _wait_for_queue_room(encoder)
    videos = encoder.finish_episode()
    try:
        if any(_video_frames(path) != frames for path, _ in videos.values()):
            raise IncompleteTakeError
        for _, stats in videos.values():
            if stats is not None:
                # The encoder counts pixels where episodes recorded without it count frames; the count is the
                # episode's weight in the dataset's image statistics, so a resumed dataset would ignore those.
                stats["count"] = np.array([frames])
        encoder.finish_episode = lambda: videos  # save_episode() collects the finished videos through this
        try:
            save_episode_durably(dataset)
        finally:
            del encoder.finish_episode
    finally:
        for path, _ in videos.values():  # already gone if the episode was saved
            shutil.rmtree(path.parent, ignore_errors=True)


def _wait_for_queue_room(encoder: Any) -> None:
    """``finish_episode()`` adds an end marker to every queue, and blocks forever if one stays full.

    A full queue alone does not mean a bad take: a slow encoder may still have every frame.
    """
    deadline = time.monotonic() + ENCODER_STALL_S
    for camera, frames in encoder._frame_queues.items():
        while True:
            alive = encoder._threads[camera].is_alive()  # read first: a dead encoder's queue cannot change
            if not frames.full():
                break
            if not alive:
                frames.get_nowait()  # the take is lost; finish_episode() now raises what the encoder died of
            elif time.monotonic() > deadline:
                raise IncompleteTakeError
            else:
                time.sleep(0.01)


def _video_frames(path: Any) -> int:
    try:
        with av.open(str(path)) as container:
            return container.streams.video[0].frames
    except (av.FFmpegError, OSError):  # never finished: LeRobot gives up on an encoder after 120 s
        return 0
