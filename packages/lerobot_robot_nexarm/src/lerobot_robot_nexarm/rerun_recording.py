"""Save the Rerun stream of a NexArm session to a local ``.rrd`` file while it is also shown live.

A session whose viewer does not answer, or stops reading later, runs on without the live view.

``init_visualization`` takes the arguments of LeRobot's function of the same name plus ``rerun_save_path``.
``lerobot-nexarm-rollout`` is ``lerobot-rollout`` with an extra ``--rerun_save_path=<file.rrd>`` flag.
"""

import contextlib
import functools
import logging
import os
import socket
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from urllib.parse import urlsplit

from lerobot.utils import rerun_visualization, visualization_utils
from lerobot.utils.import_utils import require_package

logger = logging.getLogger(__name__)

# The port rr.spawn() starts the local viewer on.
SPAWNED_VIEWER_PORT = 9876
LOCAL_VIEWER_URL = f"rerun+http://127.0.0.1:{SPAWNED_VIEWER_PORT}/proxy"
# How long a viewer may take to answer: one that should already be running, and one that was just launched and
# is still starting (slow on an old computer).
REMOTE_VIEWER_WAIT_S = 5.0
LAUNCHED_VIEWER_WAIT_S = 30.0
PROBE_TIMEOUT_S = 2.0
# How long the viewer may hold up one frame of the control loop. Rerun buffers over 100 messages first, so a
# viewer that gets this far has been behind for a while.
MAX_FRAME_BLOCK_S = 1.0
# How long the viewer may hold up the end of the session: without reading anything, and in total.
MAX_IDLE_SHUTDOWN_S = 2.0
MAX_SHUTDOWN_S = 30.0
WATCH_PERIOD_S = 0.1
# Set to 1 to write the Rerun stream to the --rerun_save_path file only, without a live viewer.
FILE_ONLY_ENV = "NEXARM_RERUN_FILE_ONLY"


def _viewer_answers(host: str, port: int) -> bool:
    """Whether an HTTP/2 server, which a Rerun viewer is, replies at this address.

    An open port is not enough: the system also accepts connections for a viewer that hangs.
    """
    try:
        with socket.create_connection((host, port), timeout=PROBE_TIMEOUT_S) as sock:
            # The HTTP/2 client preface and an empty SETTINGS frame; the server replies with its SETTINGS (type 4).
            sock.sendall(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n" + b"\0\0\0\4\0\0\0\0\0")
            return sock.recv(9)[3:4] == b"\4"
    except OSError:
        return False


def _wait_for_viewer(url: str, wait_s: float, has_exited: Callable[[], bool] = lambda: False) -> bool:
    """Wait up to ``wait_s`` for the viewer at ``url`` to answer, but not once it ``has_exited``."""
    address = urlsplit(url)
    assert address.hostname is not None and address.port is not None
    deadline = time.monotonic() + wait_s
    while not _viewer_answers(address.hostname, address.port):
        if has_exited() or time.monotonic() > deadline:
            return False
        time.sleep(0.1)
    return True


def _launch_viewer(url: str) -> bool:
    """Start the local viewer, unless one is already open, and wait until it answers."""
    import psutil  # a dependency of rerun-sdk
    import rerun as rr

    this_process = psutil.Process()
    before = this_process.children()
    try:
        # Returns after a few seconds even if the viewer has died or is still starting.
        rr.spawn(
            port=SPAWNED_VIEWER_PORT,
            connect=False,
            memory_limit=os.getenv("LEROBOT_RERUN_MEMORY_LIMIT", "10%"),
        )
    except RuntimeError as error:  # no viewer executable on PATH
        logger.warning("Could not start the Rerun viewer: %s", error)
        return False
    launched = [process for process in this_process.children() if process not in before]
    return _wait_for_viewer(
        url, LAUNCHED_VIEWER_WAIT_S, has_exited=lambda: not psutil.wait_procs(launched, timeout=0)[1]
    )


def _find_call(*functions: Callable) -> FrameType | None:
    """The running call of one of ``functions``, in any thread."""
    codes = [function.__code__ for function in functions]
    for thread_frame in sys._current_frames().values():
        frame: FrameType | None = thread_frame
        while frame is not None:
            if frame.f_code in codes:
                return frame
            frame = frame.f_back
    return None


class _ViewerLink:
    """Passes Rerun's connection to the viewer through this process, to close it when the viewer blocks us.

    Rerun waits without a time limit for a viewer that stops reading, for example because its network
    dropped, but goes on at once when the connection closes. It has no way to close it from outside.
    The threads here run during such a wait, because Rerun releases the GIL.
    """

    def __init__(self, host: str, port: int) -> None:
        self._viewer = socket.create_connection((host, port), timeout=PROBE_TIMEOUT_S)
        self._viewer.settimeout(None)
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"rerun+http://127.0.0.1:{self._listener.getsockname()[1]}/proxy"
        self._closed = threading.Event()
        self._sent = False
        threading.Thread(target=self._run, name="rerun-viewer-link", daemon=True).start()

    def _run(self) -> None:
        with self._listener:
            self._rerun, _ = self._listener.accept()
        for sock in (self._rerun, self._viewer):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        threading.Thread(target=self._forward, args=(self._viewer, self._rerun), daemon=True).start()
        threading.Thread(target=self._watch, name="rerun-viewer-watch", daemon=True).start()
        self._forward(self._rerun, self._viewer)

    def _forward(self, source: socket.socket, target: socket.socket) -> None:
        buffer = memoryview(bytearray(1 << 20))
        try:
            while size := source.recv_into(buffer):
                unsent = buffer[:size]
                while unsent:
                    unsent = unsent[target.send(unsent) :]
                    if target is self._viewer:
                        self._sent = True
        except OSError:  # either side closed the connection
            pass
        self._close()

    def _close(self) -> None:
        self._closed.set()
        for sock in (self._rerun, self._viewer):
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

    def _watch(self) -> None:
        import rerun as rr

        log_rerun_data = rerun_visualization.log_rerun_data
        call, blocked_s, idle_s = None, 0.0, 0.0
        # Adds up the periods instead of reading a clock, which would count the time a session is suspended.
        while not self._closed.wait(WATCH_PERIOD_S):
            current = _find_call(log_rerun_data, rr.rerun_shutdown)
            sent, self._sent = self._sent, False
            if current is None or current is not call:
                call, blocked_s, idle_s = current, 0.0, 0.0
                continue
            blocked_s += WATCH_PERIOD_S
            idle_s = 0.0 if sent else idle_s + WATCH_PERIOD_S
            if current.f_code is log_rerun_data.__code__:
                # The first frame builds the blueprint, which alone can take a second on a busy computer.
                too_long = blocked_s > MAX_FRAME_BLOCK_S and log_rerun_data.blueprint is not None
            else:
                too_long = idle_s > MAX_IDLE_SHUTDOWN_S or blocked_s > MAX_SHUTDOWN_S
            if too_long:
                logger.warning(
                    "The Rerun viewer is not keeping up or its connection dropped: closed the live view. "
                    "The session and any .rrd recording go on."
                )
                self._close()


def _connect_viewer(url: str) -> _ViewerLink | None:
    address = urlsplit(url)
    assert address.hostname is not None and address.port is not None
    try:
        return _ViewerLink(address.hostname, address.port)
    except OSError:
        return None


def init_rerun(
    session_name: str = "lerobot_control_loop",
    ip: str | None = None,
    port: int | None = None,
    save_path: str | Path | None = None,
) -> None:
    """LeRobot's ``init_rerun`` that also saves to ``save_path`` and streams only to a viewer that answers.

    Rerun blocks every log call, and with it the control loop, once the send buffer of a missing viewer is
    full. The sinks share one stream, so that would stop the file too. A viewer that stops reading during the
    session is disconnected for the same reason, see ``_ViewerLink``.
    """
    require_package("rerun-sdk", extra="viz", import_name="rerun")
    import rerun as rr

    # Same session setup as lerobot.utils.rerun_visualization.init_rerun.
    rerun_visualization.log_rerun_data.blueprint = None
    rerun_visualization.log_rerun_data.blueprint_paths = None
    rerun_visualization._IMAGE_SIZES.clear()
    os.environ.setdefault("RERUN_FLUSH_NUM_BYTES", "8000")
    rr.init(session_name)

    sinks: list[rr.GrpcSink | rr.FileSink] = []
    if save_path is None or os.environ.get(FILE_ONLY_ENV) != "1":
        remote = bool(ip and port)
        url = f"rerun+http://{ip}:{port}/proxy" if remote else LOCAL_VIEWER_URL
        rr.GrpcSink(url)  # raises on a malformed address
        answers = _wait_for_viewer(url, REMOTE_VIEWER_WAIT_S) if remote else _launch_viewer(url)
        link = _connect_viewer(url) if answers else None
        if link is not None:
            sinks.append(rr.GrpcSink(link.url))
        else:
            logger.warning(
                "No Rerun viewer answers at %s: the session runs without a live view%s.",
                url,
                f" and is recorded to {save_path} only" if save_path else "",
            )
    if save_path is not None:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sinks.append(rr.FileSink(str(output_path)))
    # With no sinks Rerun drops what is logged; without this call it would keep it all in memory.
    rr.set_sinks(*sinks)


def init_visualization(
    display_mode: str = "rerun",
    session_name: str = "lerobot_control_loop",
    ip: str | None = None,
    port: int | None = None,
    rerun_save_path: str | Path | None = None,
) -> None:
    """LeRobot's ``init_visualization``; ``rerun_save_path`` needs ``display_mode="rerun"``."""
    if display_mode == "rerun":
        init_rerun(session_name=session_name, ip=ip, port=port, save_path=rerun_save_path)
    elif rerun_save_path is not None:
        raise ValueError("rerun_save_path requires display_mode='rerun'.")
    else:
        visualization_utils.init_visualization(display_mode, session_name=session_name, ip=ip, port=port)


def _has_display_data_true(argv: list[str]) -> bool:
    for idx, arg in enumerate(argv):
        low = arg.lower()
        if low == "--display_data=true":
            return True
        if low == "--display_data" and idx + 1 < len(argv) and argv[idx + 1].lower() == "true":
            return True
    return False


def split_save_path(argv: list[str]) -> tuple[list[str], str | None]:
    """Remove ``--rerun_save_path[=]<file>`` from LeRobot CLI arguments and return it."""
    flag = "--rerun_save_path"
    flag_eq = f"{flag}="
    paths: list[str] = []
    remaining: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg.startswith(flag_eq):
            value = arg.removeprefix(flag_eq)
            if not value:
                raise ValueError("--rerun_save_path requires a non-empty file path.")
            paths.append(value)
            i += 1
        elif arg == flag:
            if i + 1 >= len(argv) or not argv[i + 1] or argv[i + 1].startswith("-"):
                raise ValueError("--rerun_save_path requires a non-empty file path.")
            paths.append(argv[i + 1])
            i += 2
        else:
            remaining.append(arg)
            i += 1
    if len(paths) > 1:
        raise ValueError("--rerun_save_path was given more than once.")
    if paths and not _has_display_data_true(remaining):
        raise ValueError("--rerun_save_path requires --display_data=true.")
    return remaining, paths[0] if paths else None


def rollout_main() -> None:
    """``lerobot-rollout`` that also accepts ``--rerun_save_path`` and runs on without a Rerun viewer."""
    from lerobot.scripts import lerobot_rollout

    argv, save_path = split_save_path(sys.argv[1:])
    # lerobot-rollout calls init_visualization by its module-level name.
    setattr(  # noqa: B010
        lerobot_rollout,
        "init_visualization",
        functools.partial(init_visualization, rerun_save_path=save_path),
    )
    sys.argv = [sys.argv[0], *argv]
    lerobot_rollout.main()


if __name__ == "__main__":
    rollout_main()
