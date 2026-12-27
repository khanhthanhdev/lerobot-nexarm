# Copyright 2026 The NexArm authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); see the LICENSE file at the repo root.

"""A remote GPU server profile and the SSH commands used to reach its engine.

The remote engine binds 127.0.0.1 and is reached through an SSH tunnel, so no port is exposed on a
rented machine. Keys are never read by the engine: ssh uses the OS agent, or the identity file named in
the profile.
"""

import contextlib
import logging
import re
import socket
import subprocess
import threading
import time
from collections import deque
from typing import Any

from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)

_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]{0,252}$")
_USER_RE = re.compile(r"^[a-z_][a-z0-9_-]{0,31}$")

# Written by scripts/nexarm-gpu-bootstrap.sh on the server; starts the engine if it is not running.
REMOTE_START_COMMAND = "$HOME/.nexarm/start-engine.sh"
# What ssh prints when the server was reached but the login cannot succeed (a wrong key, a changed host key).
_LOGIN_REFUSED = ("Permission denied", "Host key verification failed", "Too many authentication failures")


class LoginRefusedError(ConnectionError):
    """ssh reached the server, which did not let it in: trying for longer does not help."""


class RemoteServer(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    host: str
    user: str
    ssh_port: int = Field(22, gt=0, lt=65536)
    # Optional identity file; empty means "use the SSH agent / default keys".
    key_path: str | None = None
    engine_port: int = Field(8765, gt=0, lt=65536)

    @field_validator("host")
    @classmethod
    def _host(cls, v: str) -> str:
        # No leading dash: a host must never be parsed by ssh as an option.
        if not _HOST_RE.match(v):
            raise ValueError("host must be a hostname or IPv4 address")
        return v

    @field_validator("user")
    @classmethod
    def _user(cls, v: str) -> str:
        if not _USER_RE.match(v):
            raise ValueError("user must be a plain account name")
        return v

    @field_validator("key_path")
    @classmethod
    def _key(cls, v: str | None) -> str | None:
        if v is None or not v.strip():
            return None
        if v.startswith("-") or "\n" in v:
            raise ValueError("key_path is not a valid path")
        return v


_COMMON = [
    "-o",
    "BatchMode=yes",  # never prompt: a password prompt would hang a background engine
    "-o",
    "StrictHostKeyChecking=accept-new",  # trust a new host once, refuse if its key later changes
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=3",
]


def _target(server: RemoteServer) -> list[str]:
    base = ["-p", str(server.ssh_port), *_COMMON]
    if server.key_path:
        base += ["-i", server.key_path]
    return [*base, "--", f"{server.user}@{server.host}"]


def tunnel_command(server: RemoteServer, local_port: int) -> list[str]:
    """``ssh -N -L``: forwards 127.0.0.1:local_port to the server's loopback engine port."""
    forward = f"127.0.0.1:{local_port}:127.0.0.1:{server.engine_port}"
    head = ["ssh", "-N", "-L", forward, "-o", "ExitOnForwardFailure=yes"]
    return head + _target(server)


def start_engine_command(server: RemoteServer) -> list[str]:
    return ["ssh", *_target(server), REMOTE_START_COMMAND]


def free_local_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class SshTunnel:
    """Context manager around one ``ssh -N -L`` process."""

    def __init__(
        self,
        server: RemoteServer,
        popen: Any = subprocess.Popen,
        wait_s: float = 25.0,
        stop: threading.Event | None = None,
    ) -> None:
        self._server = server
        self._popen = popen
        self._wait_s = wait_s
        self._stop = stop or threading.Event()  # when set, the tunnel stops trying to come up
        self._proc: Any = None
        self._stderr_lines: deque[str] = deque(maxlen=64)
        self._stderr_thread: threading.Thread | None = None
        self.base_url = ""

    def _drain_stderr(self, stream: Any) -> None:
        try:
            for raw in iter(stream.readline, b""):
                text = raw.decode("utf-8", "replace").rstrip()
                if text:
                    self._stderr_lines.append(text)
        except Exception:
            logger.debug("ssh stderr reader stopped", exc_info=True)
        finally:
            with contextlib.suppress(Exception):
                stream.close()

    def __enter__(self) -> str:
        port = free_local_port()
        self._stderr_lines.clear()
        self._proc = self._popen(
            tunnel_command(self._server, port), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
        )
        if getattr(self._proc, "stderr", None) is not None:
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(self._proc.stderr,),
                name="nexarm-ssh-stderr",
                daemon=True,
            )
            self._stderr_thread.start()
        deadline = time.monotonic() + self._wait_s
        while time.monotonic() < deadline and not self._stop.is_set():
            if self._proc.poll() is not None:
                if self._stderr_thread is not None:
                    self._stderr_thread.join(timeout=1.0)
                error = "\n".join(self._stderr_lines).strip()
                self.__exit__()
                refused = any(text in error for text in _LOGIN_REFUSED)
                raise (LoginRefusedError if refused else ConnectionError)(
                    f"ssh to {self._server.host} failed: {error or 'exited early'}"
                )
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                self.base_url = f"http://127.0.0.1:{port}"
                return self.base_url
            except OSError:
                self._stop.wait(0.2)
        self.__exit__()
        if self._stop.is_set():
            raise ConnectionError(f"stopped connecting to {self._server.host}")
        raise ConnectionError(f"ssh tunnel to {self._server.host} did not come up within {self._wait_s:.0f}s")

    def __exit__(self, *exc: object) -> None:
        proc, self._proc = self._proc, None
        stderr_thread, self._stderr_thread = self._stderr_thread, None
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=5)
            if getattr(proc, "stderr", None) is not None:
                with contextlib.suppress(Exception):
                    proc.stderr.close()
        if stderr_thread is not None:
            stderr_thread.join(timeout=1.0)
