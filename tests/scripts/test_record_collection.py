"""The NexArm collection wrapper keeps lerobot-record's collection flags outside upstream code."""

import threading
import time

import numpy as np
import pytest

from examples.nexarm import record_collection as wrapper
from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.datasets import LeRobotDataset, video_utils
from lerobot.scripts import lerobot_record
from lerobot_robot_nexarm import collection_merge, recording_session, rerun_recording
from tests.mocks.mock_robot import MockRobot, MockRobotConfig
from tests.mocks.mock_teleop import MockTeleopConfig


def make_config(tmp_path, **overrides):
    dataset = DatasetRecordConfig(
        repo_id="test/session",
        single_task="Dummy task",
        root=tmp_path / "session",
        num_episodes=1,
        episode_time_s=0.1,
        reset_time_s=0,
        push_to_hub=False,
    )
    return wrapper.CollectionRecordConfig(
        robot=MockRobotConfig(),
        dataset=dataset,
        teleop=MockTeleopConfig(),
        play_sounds=False,
        **overrides,
    )


def test_rerun_save_path_requires_display_data(tmp_path):
    with pytest.raises(ValueError, match="--rerun_save_path requires --display_data=true"):
        make_config(tmp_path, rerun_save_path=str(tmp_path / "session.rrd"))


def test_rerun_save_path_reaches_the_visualization(monkeypatch, tmp_path):
    calls = []

    def fake_init_rerun(**kwargs):
        calls.append(kwargs)

    def plain_init_visualization(*args, **kwargs):
        raise AssertionError("lerobot-record must start the visualization through the NexArm helper")

    monkeypatch.setattr(rerun_recording, "init_rerun", fake_init_rerun)
    monkeypatch.setattr(lerobot_record, "init_visualization", plain_init_visualization)
    monkeypatch.setattr(lerobot_record, "shutdown_visualization", lambda *_: None)
    monkeypatch.setattr(lerobot_record, "log_visualization_data", lambda *_, **__: None)
    save_path = str(tmp_path / "session.rrd")

    dataset = wrapper.record_collection(make_config(tmp_path, display_data=True, rerun_save_path=save_path))

    assert dataset.num_episodes == 1
    assert calls == [{"session_name": "recording", "ip": None, "port": None, "save_path": save_path}]
    # The wrapper only patches lerobot-record while it runs.
    assert lerobot_record.init_visualization is plain_init_visualization


def test_without_collection_flags_the_wrapper_is_plain_lerobot_record(tmp_path):
    dataset = wrapper.record_collection(make_config(tmp_path))

    assert dataset.num_episodes == 1
    assert dataset.root == tmp_path / "session"


def test_a_take_of_one_frame_is_repeated_and_not_saved(monkeypatch, tmp_path):
    record_loop = lerobot_record.record_loop
    takes = []

    def first_take_ends_at_once(*, dataset=None, control_time_s, **kwargs):
        if dataset is not None:
            takes.append(control_time_s)
            control_time_s = 1e-9 if len(takes) == 1 else control_time_s
        record_loop(dataset=dataset, control_time_s=control_time_s, **kwargs)

    monkeypatch.setattr(lerobot_record, "record_loop", first_take_ends_at_once)
    dataset = wrapper.record_collection(make_config(tmp_path))
    assert len(takes) == 2
    assert dataset.num_episodes == 1 and dataset.num_frames > 1


class _StoppedListener:
    def stop(self):
        pass


def _press_enter_when_enabled(events, presses):
    """Simulate the operator pressing Enter: each press ends the current wait or episode once controls are on."""

    def run():
        for _ in range(presses):
            time.sleep(0.3)
            while not events.get("controls_enabled"):
                time.sleep(0.01)
            events["exit_early"] = True

    threading.Thread(target=run, daemon=True).start()


@pytest.mark.parametrize("merge_into_root", [False, True])
def test_manual_control_records_and_merges(monkeypatch, tmp_path, merge_into_root):
    events = {
        "exit_early": False,
        "rerecord_episode": False,
        "stop_recording": False,
        "controls_enabled": False,
    }

    def fake_listener(_mouse_control):
        # One press starts the episode, the second ends it.
        _press_enter_when_enabled(events, 2)
        return _StoppedListener(), events

    monkeypatch.setattr(wrapper, "init_manual_keyboard_listener", fake_listener)
    monkeypatch.setattr(collection_merge, "hub_root_info", lambda _: None)
    merge_flags = (
        {"root_repo_id": "test/root", "merge_root": str(tmp_path / "root")} if merge_into_root else {}
    )
    recording_log = tmp_path / "log" / "recording.log"

    dataset = wrapper.record_collection(
        make_config(tmp_path, manual_control=True, recording_log=str(recording_log), **merge_flags)
    )

    assert dataset.num_episodes == 1
    assert recording_log.exists()
    if merge_into_root:
        assert LeRobotDataset("test/root", root=tmp_path / "root").num_episodes == 1


class _RobotWithCamera(MockRobot):
    _cameras_ft = {"front": (48, 64, 3)}

    def get_observation(self):
        return {**super().get_observation(), "front": np.zeros((48, 64, 3), dtype=np.uint8)}


@pytest.mark.parametrize("notices_during_take", [True, False])
def test_manual_take_that_loses_video_frames_is_discarded_and_the_session_goes_on(
    monkeypatch, tmp_path, capsys, notices_during_take
):
    # Take 1 is good, the encoder is too slow in take 2, take 3 is good again.
    monkeypatch.setattr(wrapper, "QUEUED_S", 0)
    if not notices_during_take:  # then the frame count of the finished video must catch it
        monkeypatch.setattr(recording_session, "check_no_frames_dropped", lambda dataset: None)
    slow = threading.Event()
    to_image = video_utils.Image.fromarray

    def encode(frame):
        if slow.is_set():
            time.sleep(0.4)
        return to_image(frame)

    monkeypatch.setattr(video_utils.Image, "fromarray", encode)
    events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}
    monkeypatch.setattr(
        wrapper, "init_manual_keyboard_listener", lambda _mouse_control: (_StoppedListener(), events)
    )
    screens = []
    takes = []

    def show(count, status, *_args, **_kwargs):
        screens.append((count, status))
        if status.startswith("COLLECTING"):
            takes.append(count)
            slow.set() if len(takes) == 2 else slow.clear()
            threading.Timer(1.0, lambda: events.update(exit_early=True)).start()
        elif "RESET" in status or "READY" in status:
            threading.Timer(0.1, lambda: events.update(exit_early=True)).start()

    monkeypatch.setattr(recording_session, "show_recording_status", show)
    monkeypatch.setattr(wrapper, "show_recording_status", show)
    monkeypatch.setattr(wrapper, "make_robot_from_config", _RobotWithCamera)
    config = make_config(tmp_path, manual_control=True, recording_log=str(tmp_path / "recording.log"))
    config.dataset.num_episodes = 2
    config.dataset.streaming_encoding = True
    config.dataset.encoder_queue_maxsize = 2

    dataset = wrapper.record_collection(config)

    assert takes == [0, 1, 1]  # the lost take was recorded again
    assert any(count == 1 and status.startswith("LAST TAKE DISCARDED") for count, status in screens)
    assert "1 take(s) discarded" in capsys.readouterr().out
    loaded = LeRobotDataset(dataset.repo_id, root=dataset.root, video_backend="pyav")
    assert loaded.num_episodes == 2
    loaded[len(loaded) - 1]  # every row has its video frame
