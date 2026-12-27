"""Verify manual episode boundaries without moving hardware."""

from types import SimpleNamespace

import pytest

from lerobot_robot_nexarm import recording_session as session
from lerobot_robot_nexarm.recording_session import run_manual_session


def fake_dataset(monkeypatch):
    monkeypatch.setattr(session, "save_complete_episode", lambda dataset, frames: dataset.save_episode())
    dataset = SimpleNamespace(num_episodes=0, root="test-dataset", episode_buffer={"size": 0})

    def save():
        dataset.num_episodes += 1
        dataset.episode_buffer["size"] = 0

    dataset.has_pending_frames = lambda: dataset.episode_buffer["size"] > 0
    dataset.save_episode = save
    dataset.clear_episode_buffer = lambda: dataset.episode_buffer.update(size=0)
    dataset.add_frame = lambda frame: None
    dataset.writer = SimpleNamespace(_streaming_encoder=None, episode_buffer=dataset.episode_buffer)
    return dataset


def test_manual_wait_save_before_reset_and_no_reset_frames(monkeypatch):
    dataset = fake_dataset(monkeypatch)
    events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}
    calls = []
    screens = []

    def initial_wait(_):
        assert not calls
        assert dataset.episode_buffer["size"] == 0
        events["exit_early"] = True

    monkeypatch.setattr("lerobot_robot_nexarm.recording_session.time.sleep", initial_wait)

    def run_phase(target):
        calls.append(target)
        if target is None:
            assert dataset.num_episodes == 1  # saved before entering reset
            assert dataset.episode_buffer["size"] == 0
        else:
            target.episode_buffer["size"] = 10
        events["exit_early"] = True

    run_manual_session(
        dataset, events, 2, run_phase, show=lambda count, status, _: screens.append((count, status))
    )
    assert calls == [dataset, None, dataset]
    assert dataset.num_episodes == 2
    assert screens[0][1].startswith("READY")
    assert (1, "RESET THE ENVIRONMENT — Enter / → when ready") in screens


@pytest.mark.parametrize("discard", [False, True])
def test_quit_during_recording_saves_unless_discarded(monkeypatch, discard):
    dataset = fake_dataset(monkeypatch)
    events = {"exit_early": True, "rerecord_episode": False, "stop_recording": False}
    monkeypatch.setattr(
        "lerobot_robot_nexarm.recording_session.time.sleep", lambda _: events.update(exit_early=True)
    )

    def run_phase(target):
        assert target is dataset
        dataset.episode_buffer["size"] = 10
        events.update(stop_recording=True, rerecord_episode=discard)

    run_manual_session(dataset, events, 2, run_phase, show=lambda *_: None)
    assert dataset.num_episodes == (0 if discard else 1)


def test_quit_when_ready_never_records(monkeypatch):
    dataset = fake_dataset(monkeypatch)
    events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}
    monkeypatch.setattr(
        "lerobot_robot_nexarm.recording_session.time.sleep", lambda _: events.update(stop_recording=True)
    )
    run_manual_session(
        dataset, events, 2, lambda _: pytest.fail("unexpected recording"), show=lambda *_: None
    )
    assert dataset.num_episodes == 0


def test_discard_then_reset_then_record(monkeypatch):
    dataset = fake_dataset(monkeypatch)
    events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}
    monkeypatch.setattr(
        "lerobot_robot_nexarm.recording_session.time.sleep", lambda _: events.update(exit_early=True)
    )
    calls = []

    def run_phase(target):
        calls.append(target)
        if len(calls) == 1:
            dataset.episode_buffer["size"] = 10
            events["rerecord_episode"] = True
        elif target is None:
            assert dataset.num_episodes == 0
            assert dataset.episode_buffer["size"] == 0
        else:
            assert not events["rerecord_episode"]
            dataset.episode_buffer["size"] = 10

    run_manual_session(dataset, events, 1, run_phase, show=lambda *_: None)
    assert calls == [dataset, None, dataset]
    assert dataset.num_episodes == 1


def test_a_take_of_one_frame_is_repeated_and_not_saved(monkeypatch):
    dataset = fake_dataset(monkeypatch)
    events = {"exit_early": True, "rerecord_episode": False, "stop_recording": False}
    monkeypatch.setattr(
        "lerobot_robot_nexarm.recording_session.time.sleep", lambda _: events.update(exit_early=True)
    )
    lengths = [1, 10]

    def run_phase(target):
        if target is not None:
            dataset.episode_buffer["size"] = lengths.pop(0)

    run_manual_session(dataset, events, 1, run_phase, show=lambda *_: None)
    assert lengths == []  # the second take was needed
    assert dataset.num_episodes == 1


@pytest.mark.parametrize("key", ["enter", "right", "n"])
def test_manual_keys_are_quiet_and_ignored_during_save(monkeypatch, capsys, key):
    monkeypatch.setattr(session.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(session, "HAS_TERMIOS", True)
    monkeypatch.setattr(session.TerminalKeyListener, "start", lambda _: None)
    listener, events = session.init_manual_keyboard_listener()
    listener._on_key(key)
    assert not events["exit_early"]
    events["controls_enabled"] = True
    listener._on_key(key)
    assert events["exit_early"]
    assert capsys.readouterr().out == ""
    events["exit_early"] = False
    listener._on_key(key)  # key repeat doesn't immediately advance another phase
    assert not events["exit_early"]
    events["controls_enabled"] = False
    listener._on_key("esc")
    assert events["stop_recording"]


def test_manual_session_writes_real_dataset(monkeypatch, tmp_path):
    import numpy as np

    from lerobot.datasets import LeRobotDataset

    features = {
        "action": {"dtype": "float32", "shape": (1,), "names": ["joint"]},
        "observation.state": {"dtype": "float32", "shape": (1,), "names": ["joint"]},
    }
    dataset = LeRobotDataset.create(
        "local/manual_test", 30, root=tmp_path / "dataset", features=features, use_videos=False
    )
    events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}
    monkeypatch.setattr(
        "lerobot_robot_nexarm.recording_session.time.sleep", lambda _: events.update(exit_early=True)
    )
    phases = []

    def run_phase(target):
        phases.append(target)
        if target is not None:
            for _ in range(3):
                target.add_frame(
                    {
                        "action": np.array([1], dtype=np.float32),
                        "observation.state": np.array([2], dtype=np.float32),
                        "task": "test collection",
                    }
                )
        else:
            assert dataset.num_episodes == 1
            assert not dataset.has_pending_frames()

    try:
        run_manual_session(dataset, events, 2, run_phase, show=lambda *_: None)
        assert dataset.num_episodes == 2
        assert dataset.num_frames == 6
        assert phases == [dataset, None, dataset]
    finally:
        dataset.finalize()


def test_mouse_buttons_drive_the_same_controls(monkeypatch):
    import sys
    import types
    from types import SimpleNamespace

    handlers = {}

    class FakeMouseListener:
        def __init__(self, on_click):
            handlers["click"] = on_click
            self.stopped = False

        def start(self):
            pass

        def stop(self):
            self.stopped = True

    pynput = types.ModuleType("pynput")
    pynput.mouse = types.SimpleNamespace(Listener=FakeMouseListener)
    monkeypatch.setitem(sys.modules, "pynput", pynput)
    monkeypatch.setattr(session, "pynput_can_capture", lambda: True)
    monkeypatch.setattr(session.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(session, "HAS_TERMIOS", True)
    monkeypatch.setattr(session.TerminalKeyListener, "start", lambda _: None)
    monkeypatch.setattr(session.TerminalKeyListener, "stop", lambda _: None)
    listener, events = session.init_manual_keyboard_listener(mouse_control=True)
    click = handlers["click"]
    button = lambda name: SimpleNamespace(name=name)  # noqa: E731

    events["controls_enabled"] = True
    events["allow_rerecord"] = True
    click(0, 0, button("middle"), True)  # unmapped
    click(0, 0, button("left"), False)  # release ignored
    assert not events["exit_early"]
    click(0, 0, button("x2"), True)  # forward = start or stop
    assert events["exit_early"] and not events["rerecord_episode"]

    events["exit_early"] = False
    session.time.sleep(session.KEY_DEBOUNCE_S)
    click(0, 0, button("right"), True)  # right = discard
    assert events["rerecord_episode"]

    click(0, 0, button("x1"), True)  # back = finish
    assert events["stop_recording"]
    listener.stop()
    assert listener._mouse_listener.stopped


def test_mouse_control_explains_why_it_cannot_start(monkeypatch):
    stopped = []

    class FakeTerminalListener:
        def __init__(self, on_key):
            self.on_key = on_key

        def start(self):
            pass

        def stop(self):
            stopped.append(True)

    monkeypatch.setattr(session.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(session, "HAS_TERMIOS", True)
    monkeypatch.setattr(session, "TerminalKeyListener", FakeTerminalListener)
    monkeypatch.setattr(session, "pynput_can_capture", lambda: False)
    with pytest.raises(RuntimeError, match="Xorg"):
        session.init_manual_keyboard_listener(mouse_control=True)
    assert stopped == [True]
