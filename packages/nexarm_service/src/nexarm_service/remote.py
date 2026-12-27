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
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from functools import partial
from pathlib import Path, PurePath
from typing import Any, Self

import httpx

from nexarm_service import API_VERSION
from nexarm_service.archive import extract, pack
from nexarm_service.dataset_store import DatasetStore
from nexarm_service.jobs import Job, JobRunner, JobSink
from nexarm_service.local_runner import kept_episodes
from nexarm_service.servers import LoginRefusedError, RemoteServer, SshTunnel, start_engine_command

logger = logging.getLogger(__name__)

TERMINAL = ("done", "failed", "cancelled")
MAX_POLL_FAILURES = 5  # in a row, while the server can be reached
# How long a lost connection is tried again before the job is given up. The server trains on without it, so this
# only has to end the wait for a server that is gone; the user can cancel earlier.
RECONNECT_LIMIT_S = 3600.0
# On engine shutdown, the time to tell the server to cancel its job before the connection is cut.
QUIT_GRACE_S = 5.0
# A cancelled job is reported as cancelled after this long even if the server has not confirmed it: its trainer
# gets 15 s to exit, and the network may be slow. Until the server confirms, it refuses to replace the dataset.
CANCEL_REPORT_S = 2.0
PROBE_READ_S = 10.0  # a health check answers at once; do not wait on a dead connection
_CHECKPOINT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class RemoteError(RuntimeError):
    pass


class ReplyError(RemoteError):
    """The server answered, with an HTTP error."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(f"{message} (HTTP {status})")
        self.status = status


class LostError(RemoteError):
    """The connection is gone and is not tried again."""


class RemoteClient:
    """The slice of the engine API a remote runner needs, over the tunnel."""

    def __init__(self, base_url: str, read_s: float = 900.0) -> None:
        self._http = httpx.Client(
            base_url=f"{base_url}/api/v1",
            timeout=httpx.Timeout(30.0, read=read_s),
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
            raise ReplyError(detail, response.status_code)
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
                raise ReplyError(f"could not download checkpoint {step}", response.status_code)
            with open(destination, "wb") as f:
                for chunk in response.iter_bytes(1024 * 1024):
                    f.write(chunk)


def ensure_engine(
    server: RemoteServer,
    client: RemoteClient,
    run: Any = subprocess.run,
    wait_s: float = 90.0,
    stop: threading.Event | None = None,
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
    stop = stop or threading.Event()
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline and not stop.is_set():
        try:
            client.health()
            return
        except (httpx.HTTPError, RemoteError):
            stop.wait(1.0)
    raise RemoteError(f"the engine on {server.host} did not answer after it was started")


@contextmanager
def open_remote(server: RemoteServer, stop: threading.Event | None = None) -> Iterator[str]:
    """SSH tunnel plus a running remote engine; yields the tunnel's base URL. ``stop`` ends the attempt."""
    with SshTunnel(server, stop=stop) as url:
        probe = RemoteClient(url, read_s=PROBE_READ_S)
        try:
            ensure_engine(server, probe, stop=stop)
        finally:
            probe.close()
        yield url


Connect = Callable[[RemoteServer], AbstractContextManager[str]]


class RemoteLink:
    """One job's tunnel to its server, opened again when it is lost. The threads of the job share it."""

    def __init__(self, connect: Connect | None, server: RemoteServer, sink: JobSink, poll_s: float) -> None:
        self.stopped = threading.Event()
        self.lost = False
        self._connect = connect or (lambda server: open_remote(server, self.stopped))
        self._server = server
        self._sink = sink
        self._poll_s = poll_s
        self._lock = threading.Lock()  # held while the tunnel is checked or replaced
        self._tunnel: AbstractContextManager[str] | None = None
        self._url = ""
        self._gave_up: LostError | None = None
        self._clients: set[RemoteClient] = set()

    def __enter__(self) -> Self:
        self._open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()
        with self._lock:
            self._close()
        for client in list(self._clients):
            client.close()

    def client(self, read_s: float = 900.0) -> RemoteClient:
        client = RemoteClient(self._url, read_s)
        self._clients.add(client)
        if self.stopped.is_set():
            client.abort()
        return client

    def stop(self) -> None:
        """Fail the running requests and any attempt to reconnect, from another thread."""
        self.stopped.set()
        for client in list(self._clients):
            client.abort()

    def restore(self, client: RemoteClient, cause: Exception) -> RemoteClient:
        """A new client for one whose request failed, once the server answers; ``LostError`` if it never does."""
        client.close()
        self._clients.discard(client)
        with self._lock:  # the first thread reconnects; the others then find the server answering
            if self._gave_up is not None:
                raise self._gave_up
            if self.stopped.is_set():
                raise LostError("stopped before the server answered")
            if not self._answers():
                self._reopen(cause)
        return self.client()

    def _open(self) -> None:
        tunnel = self._connect(self._server)
        self._url = tunnel.__enter__()
        self._tunnel = tunnel

    def _close(self) -> None:
        tunnel, self._tunnel = self._tunnel, None
        if tunnel is not None:
            tunnel.__exit__(None, None, None)

    def _answers(self) -> bool:
        probe = self.client(PROBE_READ_S)
        try:
            probe.health()
            return True
        except ReplyError:
            return True
        except httpx.HTTPError:
            return False
        finally:
            probe.close()
            self._clients.discard(probe)

    def _reopen(self, cause: Exception) -> None:
        started, attempts, refusals = time.monotonic(), 0, 0
        self.lost = True
        self._sink.line(
            f"[remote] lost the connection to {self._server.name} ({cause}); "
            f"trying again for up to {RECONNECT_LIMIT_S / 60:.0f} min",
            parse=False,
        )
        while not self.stopped.is_set():
            self._close()
            try:
                self._open()
            except (OSError, subprocess.SubprocessError, httpx.HTTPError, RemoteError) as exc:
                attempts += 1
                refusals += isinstance(exc, (LoginRefusedError, RemoteError))
                waited = time.monotonic() - started
                if refusals >= MAX_POLL_FAILURES or waited > RECONNECT_LIMIT_S:
                    after = f"{waited / 60:.0f} min" if waited >= 120 else f"{waited:.0f} s"
                    self._gave_up = LostError(
                        f"lost the connection to the server and could not restore it in {after} ({exc})"
                    )
                    raise self._gave_up from exc
                self.stopped.wait(min(attempts, 5) * self._poll_s)
            else:
                self.lost = False
                self._sink.line(
                    f"[remote] connected again after {time.monotonic() - started:.0f} s", parse=False
                )
                return
        self._gave_up = LostError("stopped while the connection to the server was lost")
        raise self._gave_up


class CheckpointFetcher:
    """Downloads a remote job's checkpoints on its own thread and connection, while it trains and after."""

    def __init__(
        self,
        link: RemoteLink,
        server_name: str,
        remote_id: str,
        output_dir: Path,
        scratch: Path,
        sink: JobSink,
        poll_s: float,
    ) -> None:
        self._link = link
        self._client = link.client()  # not shared: stopping a download cuts its connection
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
            self._sink.line(f"[remote] the job ended on {self._server_name}", parse=False)
            self._thread.join()  # engine shutdown stops the download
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
            raise RemoteError(
                f"training finished, but not every checkpoint was downloaded: {self._error}"
            ) from self._error
        return None

    def report_cancelled(self) -> None:
        if not self._ended.is_set():
            self._sink.exit("cancelled")
            self._sink.line(
                f"[remote] {self._server_name} has not confirmed the cancel; training may still be running there",
                parse=False,
            )

    def stop(self) -> None:
        """End the running download; its partial files are removed by the fetching thread."""
        self._stopped.set()
        self._ended.set()
        self._client.abort()

    def close(self) -> None:
        self.stop()
        self._link.stop()  # the job is over: do not reconnect for it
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
                    if isinstance(exc, httpx.HTTPError) and not self._stopped.is_set():
                        self._client = self._link.restore(self._client, exc)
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
        self._listed = self._retry(lambda: self._client.checkpoints(self._remote_id))
        for checkpoint in reversed(self._listed):
            if checkpoint["path"] in self._fetched:
                continue
            try:
                # The newest checkpoint of a job that was killed may be half written.
                verify = not self._succeeded and checkpoint is self._listed[-1]
                self._retry(partial(self._fetch, checkpoint, verify))
            except Exception as exc:  # one bad checkpoint must not cost the user the others
                self._error = self._error or exc
                self._failures[checkpoint["path"]] = exc
                if self._stopped.is_set() or isinstance(exc, (httpx.TimeoutException, LostError)):
                    return

    def _retry[T](self, call: Callable[[], T]) -> T:
        """Repeat ``call`` when the connection breaks; ``self._client`` is a new one each time."""
        failures = 0
        while True:
            try:
                return call()
            except httpx.HTTPError as exc:
                failures += 1
                timed_out = isinstance(exc, httpx.TimeoutException)  # the server is stuck, not out of reach
                if self._stopped.is_set() or timed_out or failures >= MAX_POLL_FAILURES:
                    raise
                self._stopped.wait(self._poll_s)
                self._client = self._link.restore(self._client, exc)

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


class RemoteRunner(JobRunner):
    name = "remote_engine"

    def __init__(
        self, store: DatasetStore, scratch: Path, connect: Connect | None = None, poll_s: float = 2.0
    ) -> None:
        self._store = store
        self._scratch = scratch
        self._connect = connect
        self._poll_s = poll_s
        self._cancel: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._links: dict[str, RemoteLink] = {}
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
            fetchers, links = list(self._fetchers.values()), list(self._links.values())
        for event in events:
            event.set()
        for fetcher in fetchers:
            fetcher.stop()
        for link in links:
            if link.lost:
                link.stop()
        deadline = time.monotonic() + QUIT_GRACE_S
        for thread in threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        for link in links:
            link.stop()
        for thread in threads:
            thread.join(timeout=15)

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
            sink.line(f"[remote] {error}", parse=False)  # a job reported as cancelled has no error to show
        finally:
            with self._lock:
                self._cancel.pop(job.id, None)
                self._links.pop(job.id, None)
        sink.exit(error)
        if cancel.is_set():  # reported as cancelled earlier: its log and checkpoints changed since
            sink.changed()

    def _drive(self, job: Job, sink: JobSink, output_dir: Path, cancel: threading.Event) -> str | None:
        request = job.request
        assert request.server is not None
        server = request.server
        link = RemoteLink(self._connect, server, sink, self._poll_s)
        with self._lock:
            self._links[job.id] = link
            if self._closing:
                link.stop()
        with link:
            client = link.client()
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
                    link, server.name, remote["id"], output_dir, self._scratch, sink, self._poll_s
                )
                with self._lock:
                    self._fetchers[job.id] = fetcher
                    if self._closing:
                        fetcher.stop()
                try:
                    return fetcher.finish(self._follow(link, remote["id"], sink, cancel), cancel)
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

    def _follow(self, link: RemoteLink, remote_id: str, sink: JobSink, cancel: threading.Event) -> str | None:
        client = link.client()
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
                if isinstance(exc, ReplyError) and exc.status == 404:
                    raise RemoteError(
                        f"the server's engine does not know job {remote_id} any more: {exc}"
                    ) from exc
                failures += 1
                try:
                    if failures >= MAX_POLL_FAILURES:
                        what = (
                            "the server keeps failing"
                            if isinstance(exc, ReplyError)
                            else "lost the connection"
                        )
                        raise LostError(f"{what} ({exc})")
                    link.stopped.wait(self._poll_s)
                    if not isinstance(exc, ReplyError):
                        client = link.restore(client, exc)
                except LostError as lost:
                    raise RemoteError(
                        f"{lost}; training may still be running on the server as job {remote_id}"
                    ) from exc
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
