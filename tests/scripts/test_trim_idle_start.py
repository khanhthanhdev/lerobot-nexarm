"""The idle-start trim keeps every remaining frame's image, state and action, and cuts only the still start."""

import numpy as np
import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot_robot_nexarm.local_dataset import load_local_dataset  # noqa: E402
from tools.nexarm.trim_idle_start import cut_on_keyframe, trim_dataset  # noqa: E402

FEATURES = {
    "action": {"dtype": "float32", "shape": (2,), "names": ["a", "b"]},
    "observation.state": {"dtype": "float32", "shape": (2,), "names": ["a", "b"]},
    "observation.images.front": {
        "dtype": "video",
        "shape": (32, 32, 3),
        "names": ["height", "width", "channels"],
    },
}
# Frames before the first motion in each episode; the second episode moves at once.
STILL = [6, 0, 3]
LENGTH = 9


def make_dataset(root):
    dataset = LeRobotDataset.create(
        repo_id="local/src", root=root, fps=10, features=FEATURES, use_videos=True
    )
    shade = 0
    for still in STILL:
        for frame in range(LENGTH):
            # The second joint moves only after the still start; the first never moves past the threshold.
            action = np.array([5.0, 100.0 * max(0, frame - still + 1)], dtype=np.float32)
            dataset.add_frame(
                {
                    "action": action,
                    "observation.state": action + 1,
                    "observation.images.front": np.full((32, 32, 3), shade, dtype=np.uint8),
                    "task": "stack",
                }
            )
            shade += 9  # every frame of the dataset has its own brightness
        dataset.save_episode()
    dataset.finalize()


def test_trim_cuts_the_still_start_and_keeps_frames_aligned(tmp_path):
    make_dataset(tmp_path / "src")
    cut = trim_dataset(tmp_path / "src", tmp_path / "dst", "local/dst", threshold=10, margin=1)
    assert cut == {0: 4, 1: 0, 2: 2}  # 5 idle frames in the first, and a keyframe every 2

    src = load_local_dataset("local/src", tmp_path / "src")
    dst = load_local_dataset("local/dst", tmp_path / "dst")
    assert dst.num_frames == len(STILL) * LENGTH - sum(cut.values())
    kept = [
        100 * max(0, f - still + 1)
        for still, n in zip(STILL, cut.values(), strict=True)
        for f in range(n, LENGTH)
    ]
    assert dst.meta.stats["action"]["mean"][1] == pytest.approx(np.mean(kept))

    index = 0
    for episode, n in cut.items():
        for frame in range(LENGTH - n):
            new = dst[index]
            old = src[episode * LENGTH + n + frame]
            assert int(new["episode_index"]) == episode
            assert int(new["frame_index"]) == frame
            assert int(new["index"]) == index
            for key in ("action", "observation.state", "observation.images.front"):
                assert np.array_equal(new[key].numpy(), old[key].numpy()), (episode, frame, key)
            index += 1


def test_the_cut_starts_every_camera_on_a_keyframe():
    every_2, every_3 = frozenset(range(0, 100, 2)), frozenset(range(0, 100, 3))
    assert cut_on_keyframe(10, [(every_2, 0), (every_3, 0)]) == 6
    assert cut_on_keyframe(10, [(every_2, 20), (every_3, 31)]) == 8  # each camera has its own first frame
    assert cut_on_keyframe(10, [(every_2, 0), (every_2, 1)]) == 10  # never both: keep the exact cut
    assert cut_on_keyframe(40, [(frozenset({0, 250}), 0)]) == 40  # not 40 idle frames for a keyframe
    assert cut_on_keyframe(7, []) == 7
