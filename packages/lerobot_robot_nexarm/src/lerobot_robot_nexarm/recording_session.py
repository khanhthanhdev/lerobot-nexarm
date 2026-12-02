"""Manual episode collection with a small terminal dashboard."""

import contextlib
import importlib.util
import sys
import threading
import time
from collections.abc import Callable

from lerobot.utils.keyboard_input import TerminalKeyListener, create_key_listener, pynput_can_capture

# Ignore a second press this soon after the last one, so key repeat cannot skip a phase.
KEY_DEBOUNCE_S = 0.5
# The stdin key reader needs termios, which Windows lacks.
HAS_TERMIOS = importlib.util.find_spec("termios") is not None

# Mouse buttons mapped onto the keys above. pynput names the side buttons x1/x2 on Windows and
# button8/button9 on X11 (back/forward in a browser).
MOUSE_BUTTON_KEYS = {
    "left": "enter",
    "right": "left",
    "x2": "right",
    "button9": "right",
    "x1": "esc",
    "button8": "esc",
}

_DIGITS = (
    (" ███ ", "█   █", "█   █", "█   █", " ███ "),
    ("  █  ", " ██  ", "  █  ", "  █  ", " ███ "),
    (" ███ ", "█   █", "  ██ ", " █   ", "█████"),
    ("████ ", "    █", " ███ ", "    █", "████ "),
    ("█  █ ", "█  █ ", "█████", "   █ ", "   █ "),
    ("█████", "█    ", "████ ", "    █", "████ "),
    (" ███ ", "█    ", "████ ", "█   █", " ███ "),
    ("█████", "    █", "   █ ", "  █  ", " █   "),
    (" ███ ", "█   █", " ███ ", "█   █", " ███ "),
    (" ███ ", "█   █", " ████", "    █", " ███ "),
)


def show_recording_status(count: int, status: str, location: str = "", mouse_control: bool = False) -> None:
    if sys.stdout.isatty():
        print("\033[2J\033[H", end="")
    print("EPISODES RECORDED\n")
    digits = [_DIGITS[int(digit)] for digit in str(count)]
    for row in range(5):
        print("  ".join(digit[row] for digit in digits))
    print(f"\n{status}\n")
    if status not in ("SAVING...", "MERGING DATA...", "FINISHED"):
        print("Enter / →: start or stop    ←: discard current episode    Esc / q: finish")
        if mouse_control:
            print("Mouse: left or forward: start or stop    right: discard    back: finish")
    if location:
        print(f"\nDataset: {location}")
    sys.stdout.flush()


class _LockedEvents(dict):
    """Event flag dictionary paired with a lock shared across listener threads and the session loop."""

    def __init__(self, initial: dict[str, bool]) -> None:
        super().__init__(initial)
        self.lock = threading.Lock()


def init_manual_keyboard_listener(mouse_control: bool = False):
    """Keyboard listener for ``run_manual_session``: returns ``(listener, events)`` like LeRobot's.

    Enter or Right/n ends the current phase, Left/r discards the episode being recorded and Esc/q
    finishes. Keys are silent, ignored while ``events["controls_enabled"]`` is false (during saving)
    and debounced. A terminal reads keys from stdin when it can; otherwise LeRobot picks the backend.
    With ``mouse_control`` a global mouse listener also drives the same handler (see ``MOUSE_BUTTON_KEYS``);
    stopping the returned listener stops it too. Clicks anywhere on the desktop count while it runs.
    """
    events = _LockedEvents(
        {
            "exit_early": False,
            "rerecord_episode": False,
            "stop_recording": False,
            "controls_enabled": False,
        }
    )
    last_press = 0.0

    def on_key(name: str) -> None:
        nonlocal last_press
        key = name.lower()
        with events.lock:
            if key in ("esc", "q"):
                events["stop_recording"] = True
                events["exit_early"] = True
                return
            if key not in ("enter", "right", "n", "left", "r"):
                return
            if key in ("left", "r") and not events.get("allow_rerecord", False):
                return
            now = time.monotonic()
            if not events["controls_enabled"] or now - last_press < KEY_DEBOUNCE_S:
                return
            last_press = now
            if key in ("left", "r"):
                events["rerecord_episode"] = True
            events["exit_early"] = True

    if sys.stdin.isatty() and HAS_TERMIOS:
        listener = TerminalKeyListener(on_key)
        listener.start()
    else:
        controls = "Enter/Right/n: start or stop, Left/r: discard, Esc/q: finish"
        listener = create_key_listener(on_key, controls_help=controls)
    if mouse_control:
        try:
            listener = _with_mouse(listener, on_key)
        except Exception:
            if listener is not None:
                with contextlib.suppress(Exception):
                    listener.stop()
            raise
    return listener, events


class _KeyAndMouseListener:
    """Stops the key listener and the mouse listener together."""

    def __init__(self, key_listener, mouse_listener):
        self._key_listener = key_listener
        self._mouse_listener = mouse_listener

    def stop(self) -> None:
        self._mouse_listener.stop()
        if self._key_listener is not None:
            self._key_listener.stop()


def _with_mouse(key_listener, on_key: Callable[[str], None]):
    if not pynput_can_capture():
        raise RuntimeError(
            "--mouse_control needs pynput and an X11 desktop session: run `uv sync --extra hardware` and, "
            'on Ubuntu, choose "Ubuntu on Xorg" at the login screen (Wayland blocks global mouse clicks).'
        )
    from pynput import mouse

    def on_click(_x, _y, button, pressed) -> None:
        key = MOUSE_BUTTON_KEYS.get(getattr(button, "name", ""))
        if pressed and key:
            on_key(key)

    mouse_listener = mouse.Listener(on_click=on_click)
    mouse_listener.start()
    return _KeyAndMouseListener(key_listener, mouse_listener)


def run_manual_session(
    dataset, events: dict, num_episodes: int, run_phase: Callable, show=show_recording_status
):
    """Record only between deliberate key presses; reset phases never receive a dataset.

    ``run_phase(dataset_or_none)`` runs the ordinary teleoperation loop indefinitely.
    The initial wait holds the arms still until the first start key.
    """
    lock = getattr(events, "lock", contextlib.nullcontext())

    def phase(status, *, allow_rerecord=False):
        with lock:
            events["controls_enabled"] = False
            events["exit_early"] = False
            events["rerecord_episode"] = False
            events["allow_rerecord"] = allow_rerecord
        show(dataset.num_episodes, status, str(dataset.root))
        with lock:
            events["controls_enabled"] = True

    phase("READY — press Enter / → to start")
    while not events["exit_early"] and not events["stop_recording"]:
        time.sleep(0.02)
    with lock:
        events["exit_early"] = False
    recorded = 0
    while recorded < num_episodes and not events["stop_recording"]:
        phase("COLLECTING...", allow_rerecord=True)
        run_phase(dataset)
        with lock:
            events["controls_enabled"] = False
            rerecord = events["rerecord_episode"]
        # Ctrl+C propagates to the recorder's cleanup. Esc saves a nonempty current episode.
        if rerecord or not dataset.has_pending_frames():
            dataset.clear_episode_buffer()
        else:
            show(dataset.num_episodes, "SAVING...", str(dataset.root))
            dataset.save_episode()
            recorded += 1
        if events["stop_recording"] or recorded >= num_episodes:
            break
        phase("RESET THE ENVIRONMENT — Enter / → when ready")
        run_phase(None)
    with lock:
        events["controls_enabled"] = False
