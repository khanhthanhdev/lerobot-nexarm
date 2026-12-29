"""Where a video can be cut by copying its packets, without decoding or re-encoding it."""

from pathlib import Path

import av
import numpy as np


def clean_cuts(path: Path) -> frozenset[int]:
    """The frames of `path` that a stream copy can start at.

    These are the keyframes shown after every earlier packet and before every later one: a keyframe
    followed by leading pictures (an open GOP) does not qualify. LeRobot's stream copy uses the same rule.
    """
    with av.open(str(path)) as container:
        packets = [(p.pts, p.is_keyframe) for p in container.demux(video=0) if p.size]
    if not packets or any(pts is None for pts, _ in packets):
        return frozenset()
    pts = np.array([pts for pts, _ in packets])
    is_keyframe = np.array([key for _, key in packets])
    after_earlier = np.concatenate([[True], pts[1:] > np.maximum.accumulate(pts)[:-1]])
    before_later = pts == np.minimum.accumulate(pts[::-1])[::-1]
    return frozenset(np.flatnonzero(is_keyframe & after_earlier & before_later).tolist())
