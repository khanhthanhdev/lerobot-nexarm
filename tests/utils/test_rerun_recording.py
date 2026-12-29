#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import socket
import subprocess
import sys

import pytest

rr = pytest.importorskip("rerun", reason="rerun-sdk is required (install lerobot[viz])")

from lerobot_robot_nexarm import rerun_recording  # noqa: E402
from lerobot_robot_nexarm.rerun_recording import init_rerun  # noqa: E402

# Logs 100 camera frames, far more than Rerun buffers for a viewer that never connects.
SESSION_WITHOUT_VIEWER = """
import sys
import numpy as np
from lerobot.utils.visualization_utils import log_rerun_data, shutdown_rerun
from lerobot_robot_nexarm import rerun_recording

rerun_recording.REMOTE_VIEWER_WAIT_S = 0.5
rerun_recording.init_rerun("no_viewer", ip="127.0.0.1", port=int(sys.argv[1]), save_path=sys.argv[2] or None)
frame = np.random.default_rng(0).integers(0, 255, (480, 640, 3), np.uint8)  # noise, which the file cannot compress
for i in range(100):
    log_rerun_data({"joint.pos": float(i), "front": frame}, {"joint.pos": float(i)})
shutdown_rerun()
"""
# Opens its port late and replies with an empty HTTP/2 SETTINGS frame.
SLOW_VIEWER = """
import socket, sys, time
time.sleep(1)
server = socket.create_server(("127.0.0.1", int(sys.argv[1])))
connection, _ = server.accept()
connection.recv(64)
connection.sendall(bytes([0, 0, 0, 4, 0, 0, 0, 0, 0]))
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _logged_file_size(path, n_scalars: int) -> int:
    for i in range(n_scalars):
        rr.set_time("step", sequence=i)
        rr.log("observation/joint", rr.Scalars(float(i)))
    rr.disconnect()
    return path.stat().st_size


def test_save_path_keeps_data_while_streaming_to_a_viewer(tmp_path):
    """The .rrd must receive the logged data, not only a header, when a viewer connection is also open."""
    # Stands in for the viewer. With nothing listening, only the file would be written.
    port = _free_port()
    viewer = rr.RecordingStream("rerun_save_test_viewer")
    viewer.serve_grpc(grpc_port=port)

    header_only = tmp_path / "header.rrd"
    init_rerun("rerun_save_test", ip="127.0.0.1", port=port, save_path=header_only)
    header_size = _logged_file_size(header_only, 0)

    recording = tmp_path / "nested" / "session.rrd"
    init_rerun("rerun_save_test", ip="127.0.0.1", port=port, save_path=recording)
    recorded_size = _logged_file_size(recording, 200)
    viewer.disconnect()

    assert recorded_size > header_size + 2000


@pytest.mark.parametrize("save", [True, False])
def test_session_without_a_viewer_runs_to_the_end(tmp_path, save):
    recording = tmp_path / "session.rrd"
    # A blocked log call holds the GIL, so only another process can end it.
    subprocess.run(
        [sys.executable, "-c", SESSION_WITHOUT_VIEWER, str(_free_port()), str(recording) if save else ""],
        check=True,
        timeout=60,
    )

    assert recording.exists() == save
    if save:
        assert recording.stat().st_size > 100 * 480 * 640 * 3


@pytest.mark.parametrize(("viewer", "answers"), [(SLOW_VIEWER, True), ("", False)], ids=["slow", "dies"])
def test_launched_viewer_is_awaited_while_it_runs(monkeypatch, viewer, answers):
    port = _free_port()
    launched = []
    monkeypatch.setattr(
        rr, "spawn", lambda **_: launched.append(subprocess.Popen([sys.executable, "-c", viewer, str(port)]))
    )

    assert rerun_recording._launch_viewer(f"rerun+http://127.0.0.1:{port}/proxy") is answers
    launched[0].wait(timeout=10)


def test_rollout_flag_is_removed_before_lerobot_rollout_parses_it():
    from lerobot_robot_nexarm.rerun_recording import split_save_path

    argv = ["--robot.type=nexarm_sim", "--display_data=true", "--rerun_save_path=out/run.rrd"]
    assert split_save_path(argv) == (["--robot.type=nexarm_sim", "--display_data=true"], "out/run.rrd")
    assert split_save_path(["--display_data", "true", "--rerun_save_path", "out/run.rrd"]) == (
        ["--display_data", "true"],
        "out/run.rrd",
    )
    assert split_save_path(["--robot.type=nexarm_sim"]) == (["--robot.type=nexarm_sim"], None)
    with pytest.raises(ValueError, match="requires --display_data=true"):
        split_save_path(["--rerun_save_path=out/run.rrd"])
    with pytest.raises(ValueError, match="non-empty"):
        split_save_path(["--display_data=true", "--rerun_save_path="])
