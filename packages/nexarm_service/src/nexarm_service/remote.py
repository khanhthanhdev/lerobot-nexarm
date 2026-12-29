# Copyright 2026 The NexArm authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); see the LICENSE file at the repo root.

"""The ``remote_engine`` job runner: train on a GPU server by driving the engine running there.

Flow: open an SSH tunnel to the server's loopback engine, start that engine if it is not running, upload
the dataset through the engine's archive endpoint, submit the same training request to the remote jobs
API, mirror its log and metrics into the local job, and download each checkpoint once it is complete.
"""

import contextlib
import json
import logging
import re
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path, PurePath
from typing import Any

import httpx

from nexarm_service import API_VERSION
from nexarm_service.archive import extract, pack
from nexarm_service.dataset_store import DatasetStore
from nexarm_service.jobs import Job, JobRunner, JobSink
from nexarm_service.local_runner import kept_episodes
from nexarm_service.servers import RemoteServer, SshTunnel, start_engine_command

logger = logging.getLogger(__name__)

TERMINAL = ("done", "failed", "cancelled")
MAX_POLL_FAILURES = 5
# A cancelled job is reported as cancelled after this long even if the server has not confirmed it: its trainer
# gets 15 s to exit, and the network may be slow. Until the server confirms, it refuses to replace the dataset.
CANCEL_REPORT_S = 2.0
_CHECKPOINT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class RemoteError(RuntimeError):
    pass


class RemoteClient:
    """The slice of the engine API a remote runner needs, over the tunnel."""

    def __init__(self, base_url: str) -> None:
        self._http = httpx.Client(
            base_url=f"{base_url}/api/v1",
            timeout=httpx.Timeout(30.0, read=900.0),
            event_hooks={"request": [lambda request: request.extensions.update(trace=self._trace)]},
        )
        self._socket: socket.socket | None = None
        self._aborted = False

    def close(self) -> None:
        self._http.close()

    def _trace(self, event: str, info: dict[str, Any]) -> None:
        if event == "connection.connect_tcp.complete":
            self._socket = info["return_value"].get_extra_info("socket")
            if self._aborted:
                self.abort()

    def abort(self) -> None:
        """Make the request running on another thread fail now, even while it waits for the server."""
        self._aborted = True
        if self._socket is not None:
            with contextlib.suppress(OSError):  # already closed
                self._socket.shutdown(socket.SHUT_RDWR)

    def _ok(self, response: httpx.Response) -> Any:
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise RemoteError(f"{detail} (HTTP {response.status_code})")
        return response.json()

    def health(self) -> dict[str, Any]:
        return self._ok(self._http.get("/health"))

    def dataset(self, repo_id: str) -> dict[str, Any] | None:
        response = self._http.get(f"/datasets/{repo_id}")
        if response.status_code == 404:
            return None
        return self._ok(response)["summary"]

    def upload_dataset(self, repo_id: str, archive: Path, replace: bool = False) -> None:
        def body() -> Any:
            with open(archive, "rb") as f:
                while chunk := f.read(1024 * 1024):
                    yield chunk

        self._ok(
            self._http.put(
                f"/datasets/{repo_id}/archive", params={"replace": str(replace).lower()}, content=body()
            )
        )

    def submit(self, request: dict[str, Any]) -> dict[str, Any]:
        return self._ok(self._http.post("/jobs", json=request))

    def job(self, job_id: str) -> dict[str, Any]:
        return self._ok(self._http.get(f"/jobs/{job_id}"))

    def logs(self, job_id: str, offset: int) -> list[str]:
        return self._ok(self._http.get(f"/jobs/{job_id}/logs", params={"offset": offset}))

    def metrics(self, job_id: str) -> list[dict[str, Any]]:
        return self._ok(self._http.get(f"/jobs/{job_id}/metrics"))

    def checkpoints(self, job_id: str) -> list[dict[str, Any]]:
        return self._ok(self._http.get(f"/jobs/{job_id}/checkpoints"))

    def cancel(self, job_id: str) -> None:
        self._ok(self._http.delete(f"/jobs/{job_id}"))

    def download_checkpoint(self, job_id: str, step: str, destination: Path) -> None:
        with self._http.stream("GET", f"/jobs/{job_id}/checkpoints/{step}/archive") as response:
            if response.status_code >= 400:
                response.read()
                raise RemoteError(f"could not download checkpoint {step}: HTTP {response.status_code}")
            with open(destination, "wb") as f:
                for chunk in response.iter_bytes(1024 * 1024):
                    f.write(chunk)


def ensure_engine(
    server: RemoteServer, client: RemoteClient, run: Any = subprocess.run, wait_s: float = 90.0
) -> None:
    """Make sure the engine answers through the tunnel, starting it over ssh when needed."""
    try:
        client.health()
        return
    except (httpx.HTTPError, RemoteError):
        pass
    result = run(start_engine_command(server), capture_output=True, timeout=120)
    if result.returncode != 0:
        detail = (result.stderr or b"").decode("utf-8", "replace").strip()
        raise RemoteError(f"could not start the engine on {server.host}: {detail or 'ssh failed'}")
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        try:
            client.health()
            return
        except (httpx.HTTPError, RemoteError):
            time.sleep(1.0)
    raise RemoteError(f"the engine on {server.host} did not answer after it was started")


@contextmanager
def open_remote(server: RemoteServer) -> Any:
    """SSH tunnel plus a running remote engine; yields the tunnel's base URL."""
    with SshTunnel(server) as url:
        probe = RemoteClient(url)
        try:
            ensure_engine(server, probe)
        finally:
            probe.close()
        yield url


class CheckpointFetcher:
    """Downloads a remote job's checkpoints on its own thread and connection, while it trains and after."""

    def __init__(
        self,
        base_url: str,
        server_name: str,
        remote_id: str,
        output_dir: Path,
        scratch: Path,
        sink: JobSink,
        poll_s: float,
    ) -> None:
        self._client = RemoteClient(base_url)  # not shared: stopping a download cuts its connection
        self._server_name = server_name
        self._remote_id = remote_id
        self._root = (output_dir / "checkpoints").resolve()
        self._scratch = scratch
        self._sink = sink
        self._poll_s = poll_s
        self._listed: list[dict[str, Any]] = []  # the server's checkpoints, oldest first
        self._fetched: set[str] = set()
        self._failures: dict[str, Exception] = {}  # by checkpoint path, from the fetch after the job ended
        self._succeeded = False
        self._error: Exception | None = None
        self._ended = threading.Event()  # the remote job reached a final state
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"nexarm-fetch-{remote_id}", daemon=True)
        self._thread.start()

    def finish(self, error: str | None, cancel: threading.Event) -> str | None:
        """Fetch what is missing now that the job ended with ``error``; returns the job's final error.

        A cancelled job is reported as cancelled first, so the next one starts while its checkpoints are still
        coming. A cancel that arrives after training ended can only mean the download, and stops it.
        """
        self._succeeded = error is None
        self._ended.set()
        if error == "cancelled" or cancel.is_set():
            self._sink.exit("cancelled")
            self._thread.join()  # engine shutdown stops the download
            self._sink.changed()
            return "cancelled"
        while self._thread.is_alive():
            if cancel.is_set():
                self.close()
                break
            self._thread.join(0.1)
        if error is not None:
            return error
        if self._stopped.is_set():
            return "cancelled"
        if self._error is not None:
            raise self._error
        return None

    def report_cancelled(self) -> None:
        self._sink.exit("cancelled")  # ignored when the job already ended

    def stop(self) -> None:
        """End the running download; its partial files are removed by the fetching thread."""
        self._stopped.set()
        self._ended.set()
        self._client.abort()

    def close(self) -> None:
        self.stop()
        self._thread.join(timeout=10)

    def _run(self) -> None:
        tried: set[str] = set()  # a download that fails during training is tried again at the end
        try:
            while not self._ended.wait(self._poll_s):
                try:
                    # lerobot-train writes one checkpoint after another, so all but the newest are complete.
                    self._listed = self._client.checkpoints(self._remote_id)
                    for checkpoint in reversed(self._listed[:-1]):
                        if self._ended.is_set():
                            break
                        if checkpoint["path"] not in tried:
                            tried.add(checkpoint["path"])
                            self._fetch(checkpoint)
                except Exception as exc:
                    logger.warning("remote job %s: checkpoint not fetched yet: %s", self._remote_id, exc)
            if not self._stopped.is_set():
                self._fetch_missing()
        except Exception as exc:
            logger.warning("remote job %s: could not list its checkpoints: %s", self._remote_id, exc)
            self._sink.line(f"[remote] could not list the checkpoints on the server: {exc}", parse=False)
            self._error = exc
        finally:
            self._client.close()
            self._report_missing()

    def _fetch_missing(self) -> None:
        self._listed = self._client.checkpoints(self._remote_id)
        for checkpoint in reversed(self._listed):
            if checkpoint["path"] in self._fetched:
                continue
            try:
                # The newest checkpoint of a job that was killed may be half written.
                self._fetch(checkpoint, verify=not self._succeeded and checkpoint is self._listed[-1])
            except Exception as exc:  # one bad checkpoint must not cost the user the others
                self._error = self._error or exc
                self._failures[checkpoint["path"]] = exc
                if self._stopped.is_set() or isinstance(exc, httpx.TimeoutException):
                    return

    def _report_missing(self) -> None:
        """Name every checkpoint that only the server has, and where."""
        for checkpoint in self._listed:
            path = checkpoint["path"]
            if path not in self._fetched:
                reason = "stopped" if self._stopped.is_set() else self._failures.get(path, "not tried")
                self._sink.line(
                    f"[remote] checkpoint not downloaded ({reason}); it is still on {self._server_name}: {path}",
                    parse=False,
                )

    def _fetch(self, checkpoint: dict[str, Any], verify: bool = False) -> None:
        name = PurePath(checkpoint["path"].replace("\\", "/")).parent.name
        if not _CHECKPOINT_NAME_RE.match(name) or name in (".", ".."):
            raise RemoteError(f"invalid remote checkpoint name {name!r}")
        destination = (self._root / name / "pretrained_model").resolve()
        if self._root not in destination.parents:
            raise RemoteError(f"invalid remote checkpoint path {checkpoint['path']!r}")
        self._scratch.mkdir(parents=True, exist_ok=True)
        archive = self._scratch / f"checkpoint-{self._remote_id}-{name}.tar.gz"
        incoming = destination.with_name("incoming")  # not listed as a checkpoint until it is renamed
        try:
            self._client.download_checkpoint(self._remote_id, name, archive)
            if self._stopped.is_set():
                raise RemoteError("stopped")
            extract(archive, incoming)
            if verify and not _is_complete(incoming):
                raise RemoteError("the job ended while it was being written")
            incoming.rename(destination)
        finally:
            archive.unlink(missing_ok=True)
            shutil.rmtree(incoming, ignore_errors=True)
            with contextlib.suppress(OSError):  # not empty: the checkpoint is in place
                destination.parent.rmdir()
        self._fetched.add(checkpoint["path"])
        self._sink.line(f"[remote] downloaded checkpoint {name}", parse=False)


def _is_complete(pretrained_model: Path) -> bool:
    """Whether lerobot-train finished writing this directory: the postprocessor config is its last file."""
    try:
        json.loads((pretrained_model / "policy_postprocessor.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return True


Connect = Callable[[RemoteServer], AbstractContextManager[str]]


class RemoteRunner(JobRunner):
    name = "remote_engine"

    def __init__(
        self, store: DatasetStore, scratch: Path, connect: Connect = open_remote, poll_s: float = 2.0
    ) -> None:
        self._store = store
        self._scratch = scratch
        self._connect = connect
        self._poll_s = poll_s
        self._cancel: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._fetchers: dict[str, CheckpointFetcher] = {}
        self._closing = False
        self._lock = threading.Lock()

    def start(self, job: Job, sink: JobSink, output_dir: Path) -> None:
        if job.request.server is None:
            raise ValueError("a remote_engine job needs a server")
        event = threading.Event()
        thread = threading.Thread(
            target=self._run, args=(job, sink, output_dir, event), name=f"nexarm-remote-{job.id}", daemon=True
        )
        with self._lock:
            self._cancel[job.id] = event
            self._threads[job.id] = thread
        thread.start()

    def cancel(self, job_id: str) -> None:
        with self._lock:
            event = self._cancel.get(job_id)
            fetcher = self._fetchers.get(job_id)
        if event is not None:
            event.set()
        if fetcher is not None:  # submitted; before that, the job ends when its upload does
            timer = threading.Timer(CANCEL_REPORT_S, fetcher.report_cancelled)
            timer.daemon = True
            timer.start()

    def shutdown(self) -> None:
        with self._lock:
            self._closing = True
            events, threads = list(self._cancel.values()), list(self._threads.values())
            fetchers = list(self._fetchers.values())
        for event in events:
            event.set()
        for fetcher in fetchers:
            fetcher.stop()
        for thread in threads:
            thread.join(timeout=20)

    def wait(self, job_id: str, timeout: float = 60.0) -> None:
        self._threads[job_id].join(timeout)

    # -- the job ---------------------------------------------------------------------------------
    def _run(self, job: Job, sink: JobSink, output_dir: Path, cancel: threading.Event) -> None:
        error: str | None = None
        try:
            error = self._drive(job, sink, output_dir, cancel)
        except Exception as exc:  # any failure must end the job: a runner runs one job at a time
            logger.exception("remote job %s failed", job.id)
            error = f"{type(exc).__name__}: {exc}"
        finally:
            with self._lock:
                self._cancel.pop(job.id, None)
        sink.exit(error)

    def _drive(self, job: Job, sink: JobSink, output_dir: Path, cancel: threading.Event) -> str | None:
        request = job.request
        assert request.server is not None
        server = request.server
        with self._connect(server) as base_url:
            client = RemoteClient(base_url)
            try:
                health = client.health()
                if health["api_version"] != API_VERSION:
                    raise RemoteError(
                        f"the server's engine speaks API {health['api_version']}, this one speaks {API_VERSION}"
                    )
                sink.line(f"[remote] connected to {server.host} (lerobot {health['version']})", parse=False)
                self._ensure_dataset(client, request.dataset_repo_id, sink)
                if cancel.is_set():  # cancelled during the upload: nothing was submitted yet
                    return "cancelled"
                kept = kept_episodes(request, self._store)
                remote_request = request.model_copy(
                    update={"runner": "local", "server": None, "episodes": kept, "use_excluded": False}
                )
                remote = client.submit(remote_request.model_dump(mode="json"))
                sink.line(f"[remote] job {remote['id']} queued on {server.name}", parse=False)
                fetcher = CheckpointFetcher(
                    base_url, server.name, remote["id"], output_dir, self._scratch, sink, self._poll_s
                )
                with self._lock:
                    self._fetchers[job.id] = fetcher
                    if self._closing:
                        fetcher.stop()
                try:
                    return fetcher.finish(self._follow(client, remote["id"], sink, cancel), cancel)
                finally:
                    fetcher.close()
                    with self._lock:
                        self._fetchers.pop(job.id, None)
            finally:
                client.close()

    def _ensure_dataset(self, client: RemoteClient, repo_id: str, sink: JobSink) -> None:
        local = self._store.summary(repo_id)
        remote = client.dataset(repo_id)
        replace = False
        if remote is not None:
            if remote.get("fingerprint") and remote["fingerprint"] == local.fingerprint:
                sink.line(f"[remote] {repo_id} is already on the server; reusing it", parse=False)
                return
            if not remote.get("transferred"):
                raise RemoteError(
                    f"a different dataset named {repo_id} already exists on the server and was not uploaded "
                    "by this app, so it is not replaced; rename or remove it there"
                )
            replace = True
            sink.line(
                f"[remote] the copy of {repo_id} on the server is out of date; replacing it", parse=False
            )
        sink.line(f"[remote] uploading {repo_id} ({local.total_episodes} episodes) …", parse=False)
        archive = pack(self._store.path(repo_id), self._scratch)
        try:
            client.upload_dataset(repo_id, archive, replace=replace)
        finally:
            archive.unlink(missing_ok=True)
        sink.line(f"[remote] uploaded {repo_id}", parse=False)

    def _follow(
        self, client: RemoteClient, remote_id: str, sink: JobSink, cancel: threading.Event
    ) -> str | None:
        seen_lines = seen_points = failures = 0
        cancel_sent = False
        while True:
            try:
                if cancel.is_set() and not cancel_sent:
                    client.cancel(remote_id)
                    cancel_sent = True
                job = client.job(remote_id)
                for line in client.logs(remote_id, seen_lines):
                    sink.line(line, parse=False)
                    seen_lines += 1
                points = client.metrics(remote_id)
                for point in points[seen_points:]:
                    sink.metric(point["values"], point["step"])
                seen_points = len(points)
                failures = 0
            except (httpx.HTTPError, RemoteError) as exc:
                failures += 1
                if failures >= MAX_POLL_FAILURES:
                    raise RemoteError(
                        f"lost the connection to the server ({exc}); remote job {remote_id} may still be running"
                    ) from exc
                time.sleep(self._poll_s)
                continue
            if job["state"] in TERMINAL:
                break
            if cancel_sent:
                time.sleep(min(self._poll_s, 0.2))  # the server is ending the job
            else:
                cancel.wait(self._poll_s)
        if job["state"] == "cancelled":
            return "cancelled"
        if job["state"] == "failed":
            return f"the remote job failed: {job.get('error') or 'see the log'}"
        return None
