# Copyright 2026 The NexArm authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); see the LICENSE file at the repo root.

"""Remote training: SSH commands, archive transfer, and a full job against a second (real) engine."""

import contextlib
import io
import json
import shutil
import socket
import sys
import tarfile
import threading
import time
from pathlib import Path

import httpx
import pytest

pytest.importorskip("fastapi", reason="install lerobot[service]")
pytest.importorskip("serial", reason="pyserial is required (install lerobot[hardware])")

from fastapi.testclient import TestClient  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from nexarm_service import archive, local_runner, remote as remote_module, servers  # noqa: E402
from nexarm_service.app import API_PREFIX, create_app  # noqa: E402
from nexarm_service.jobs import JobState, TrainRequest  # noqa: E402
from nexarm_service.models import describe_checkpoint  # noqa: E402
from nexarm_service.remote import RemoteClient, RemoteError, RemoteRunner, ensure_engine  # noqa: E402
from nexarm_service.servers import RemoteServer  # noqa: E402
from tests.nexarm_service.dataset_factory import make_dataset  # noqa: E402
from tests.nexarm_service.remote_support import SERVER, make_local, remote_request  # noqa: E402


def wait_for(predicate, timeout=60.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return False


# -- ssh commands ---------------------------------------------------------------------------
def test_tunnel_command_forwards_loopback_to_loopback_and_never_prompts():
    cmd = servers.tunnel_command(SERVER, 50123)
    assert cmd[:4] == ["ssh", "-N", "-L", "127.0.0.1:50123:127.0.0.1:8765"]
    assert "ExitOnForwardFailure=yes" in cmd and "BatchMode=yes" in cmd
    assert cmd[cmd.index("-i") + 1] == "/keys/id_ed25519"
    assert cmd[-2:] == ["--", "ubuntu@gpu.example.com"]


def test_a_profile_without_a_key_leaves_it_to_the_ssh_agent():
    cmd = servers.start_engine_command(RemoteServer(name="g", host="10.0.0.5", user="root", ssh_port=2222))
    assert "-i" not in cmd and cmd[cmd.index("-p") + 1] == "2222"
    assert cmd[-1] == servers.REMOTE_START_COMMAND


@pytest.mark.parametrize(
    "bad",
    [
        {"host": "-oProxyCommand=evil"},
        {"host": "host name"},
        {"host": "a;b"},
        {"user": "root; rm -rf /"},
        {"user": "-x"},
        {"key_path": "-oProxyCommand=x"},
    ],
)
def test_option_injection_is_rejected_at_the_profile(bad):
    with pytest.raises(ValidationError):
        RemoteServer(**{"name": "g", "host": "h.example.com", "user": "u", **bad})


def test_ssh_tunnel_comes_up_when_the_forwarded_port_accepts_connections():
    listeners = []

    class FakeProc:
        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

    def fake_popen(cmd, **kwargs):
        port = int(cmd[cmd.index("-L") + 1].split(":")[1])
        listener = socket.socket()
        listener.bind(("127.0.0.1", port))
        listener.listen(1)
        listeners.append(listener)
        return FakeProc()

    tunnel = servers.SshTunnel(SERVER, popen=fake_popen, wait_s=5)
    with tunnel as url:
        assert url.startswith("http://127.0.0.1:")
    for listener in listeners:
        listener.close()


def test_ssh_tunnel_reports_why_ssh_exited():
    class DeadProc:
        stderr = io.BytesIO(b"Permission denied (publickey).")

        def poll(self):
            return 255

    with pytest.raises(servers.LoginRefusedError, match="Permission denied"):
        servers.SshTunnel(SERVER, popen=lambda *a, **k: DeadProc(), wait_s=5).__enter__()


# -- archives -------------------------------------------------------------------------------
def make_tree(root: Path) -> Path:
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text("{}")
    (root / "data.bin").write_bytes(b"x" * 1000)
    return root


def test_pack_and_extract_round_trip(tmp_path):
    src = make_tree(tmp_path / "src")
    packed = archive.pack(src, tmp_path / "scratch")
    out = tmp_path / "out" / "copy"
    assert archive.extract(packed, out) == 1000 + 2
    assert (out / "meta" / "info.json").read_text() == "{}"
    assert (out / "data.bin").stat().st_size == 1000
    with pytest.raises(archive.ArchiveError, match="already exists"):
        archive.extract(packed, out)


def _tar_with(tmp_path, build):
    path = tmp_path / "evil.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        build(tar)
    return path


def test_extract_refuses_traversal_links_and_oversize_and_leaves_nothing_behind(tmp_path):
    def traversal(tar):
        info = tarfile.TarInfo("../escape.txt")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))

    def symlink(tar):
        info = tarfile.TarInfo("link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tar.addfile(info)

    for name, build in (("traversal", traversal), ("symlink", symlink)):
        dest = tmp_path / f"{name}-out"
        with pytest.raises(archive.ArchiveError):
            archive.extract(_tar_with(tmp_path, build), dest)
        assert not dest.exists()
        assert not any(p.name.startswith(".extract-") for p in tmp_path.iterdir())
    assert not (tmp_path.parent / "escape.txt").exists()

    packed = archive.pack(make_tree(tmp_path / "big"), tmp_path / "scratch")
    with pytest.raises(archive.ArchiveError, match="larger"):
        archive.extract(packed, tmp_path / "big-out", max_bytes=10)


def test_dataset_archive_endpoints_round_trip_and_refuse_overwrite(tmp_path, template_root):
    app = create_app(tmp_path / "home", datasets_root=template_root)
    other = create_app(tmp_path / "other", datasets_root=tmp_path / "other-datasets")
    with TestClient(app) as a, TestClient(other) as b:
        blob = a.get(f"{API_PREFIX}/datasets/me/demo/archive").content
        assert blob[:2] == b"\x1f\x8b"
        up = b.put(f"{API_PREFIX}/datasets/me/demo/archive", content=blob)
        assert up.status_code == 201 and up.json()["total_episodes"] == 3
        assert b.put(f"{API_PREFIX}/datasets/me/demo/archive", content=blob).status_code == 409
        assert b.put(f"{API_PREFIX}/datasets/me/junk/archive", content=b"not a tarball").status_code == 422
        assert not (tmp_path / "other-datasets" / "me" / "junk").exists()
        assert b.put(f"{API_PREFIX}/datasets/me/..%2Fx/archive", content=blob).status_code in (404, 422)
        assert a.get(f"{API_PREFIX}/datasets/me/missing/archive").status_code == 404


def test_replacing_a_server_copy_is_refused_while_a_job_uses_it(tmp_path, template_root):
    app = create_app(tmp_path / "home", datasets_root=template_root)
    other = create_app(tmp_path / "other", datasets_root=tmp_path / "other-datasets")
    with TestClient(app) as a, TestClient(other) as b:
        blob = a.get(f"{API_PREFIX}/datasets/me/demo/archive").content
        assert b.put(f"{API_PREFIX}/datasets/me/demo/archive", content=blob).status_code == 201
        assert b.put(f"{API_PREFIX}/datasets/me/demo/archive?replace=true", content=blob).status_code == 201
        busy = other.state.jobs.submit(TrainRequest(dataset_repo_id="me/demo", policy_type="act", steps=5))
        other.state.jobs._jobs[busy.id].state = JobState.running  # a training job is using the copy
        refused = b.put(f"{API_PREFIX}/datasets/me/demo/archive?replace=true", content=blob)
        assert refused.status_code == 409 and "training job" in refused.json()["detail"]
        other.state.jobs._jobs[busy.id].state = JobState.cancelled


def test_a_remote_job_uploads_trains_mirrors_progress_and_returns_the_checkpoint(
    tmp_path, template_root, remote_engine
):
    app, runner = make_local(tmp_path, template_root, remote_engine.url, excluded=[1])
    jobs = app.state.jobs
    job = jobs.submit(remote_request())
    assert wait_for(lambda: jobs.get(job.id).state not in ("queued", "running")), jobs.get(job.id)
    final = jobs.get(job.id)
    assert final.state == "done", final.error

    # the dataset went up, and the server was told the curated episode list explicitly
    assert (tmp_path / "remote-datasets" / "me" / "demo" / "meta" / "info.json").is_file()
    assert remote_engine.seen[0].episodes == [0, 2] and remote_engine.seen[0].server is None
    assert remote_engine.seen[0].runner == "local"

    # progress and logs from the server are mirrored without double counting
    assert [m.step for m in jobs.metrics(job.id)] == [1, 2, 3]
    assert (final.step, final.loss) == (3, 0.3)
    assert any("[remote] uploaded me/demo" in line for line in jobs.logs(job.id))

    # the checkpoint is back on this machine in the normal place
    checkpoints = jobs.checkpoints(job.id)
    assert [c["step"] for c in checkpoints] == [3]
    info = describe_checkpoint(Path(checkpoints[0]["path"]), "job", job.id)
    assert info.policy_type == "act" and info.dataset_repo_id == "me/demo"
    assert (Path(checkpoints[0]["path"]) / "model.safetensors").read_bytes() == b"weights"


def test_a_second_job_reuses_the_dataset_already_on_the_server(tmp_path, template_root, remote_engine):
    app, runner = make_local(tmp_path, template_root, remote_engine.url)
    jobs = app.state.jobs
    first = jobs.submit(remote_request())
    assert wait_for(lambda: jobs.get(first.id).state == "done")
    second = jobs.submit(remote_request())
    assert wait_for(lambda: jobs.get(second.id).state == "done")
    assert any("already on the server" in line for line in jobs.logs(second.id))


def test_a_different_dataset_with_the_same_name_on_the_server_is_never_overwritten(
    tmp_path, template_root, remote_engine
):
    make_dataset(tmp_path / "remote-datasets", "me/demo", episodes=2)
    app, runner = make_local(tmp_path, template_root, remote_engine.url)
    jobs = app.state.jobs
    job = jobs.submit(remote_request())
    assert wait_for(lambda: jobs.get(job.id).state == "failed")
    assert "different dataset named me/demo" in jobs.get(job.id).error
    assert remote_engine.seen == []


def test_cancelling_a_remote_job_cancels_it_on_the_server_too(tmp_path, template_root, remote_engine):
    remote_engine.sleep_s["value"] = 30
    app, runner = make_local(tmp_path, template_root, remote_engine.url)
    jobs = app.state.jobs
    job = jobs.submit(remote_request())
    assert wait_for(lambda: jobs.get(job.id).step >= 1)
    jobs.cancel(job.id)
    assert wait_for(lambda: jobs.get(job.id).state == "cancelled")
    remote_jobs = remote_engine.app.state.jobs.list()
    assert wait_for(lambda: remote_engine.app.state.jobs.get(remote_jobs[0].id).state == "cancelled")
    remote_engine.app.state.jobs.shutdown()


def test_losing_the_server_mid_job_fails_the_local_job_with_a_clear_message(
    tmp_path, template_root, remote_engine, monkeypatch
):
    import httpx

    remote_engine.sleep_s["value"] = 30
    app, runner = make_local(tmp_path, template_root, remote_engine.url)
    jobs = app.state.jobs
    job = jobs.submit(remote_request())
    assert wait_for(lambda: jobs.get(job.id).step >= 1)

    def dead(self, job_id):  # the tunnel drops: every later poll fails to connect
        raise httpx.ConnectError("tunnel closed")

    monkeypatch.setattr(RemoteClient, "job", dead)
    assert wait_for(lambda: jobs.get(job.id).state == "failed", 30)
    error = jobs.get(job.id).error
    assert "lost the connection" in error and "may still be running" in error
    remote_engine.app.state.jobs.shutdown()


def test_a_remote_job_needs_a_server_and_a_known_runner(tmp_path, template_root):
    app = create_app(tmp_path / "home", datasets_root=template_root)
    with pytest.raises(ValueError):
        # the runner refuses to start without a server; the manager reports it as a failed start
        RemoteRunner(app.state.dataset_store, app.state.scratch).start(
            type("J", (), {"request": TrainRequest(dataset_repo_id="me/demo", policy_type="act", steps=1)})(),
            None,
            tmp_path,
        )


def test_any_failure_in_a_remote_job_ends_it_and_the_next_queued_job_starts(
    tmp_path, template_root, remote_engine
):
    app, runner = make_local(tmp_path, template_root, remote_engine.url)
    jobs = app.state.jobs
    calls = {"n": 0}

    @contextlib.contextmanager
    def connect(server):
        calls["n"] += 1
        if calls["n"] == 1:
            raise KeyError("a surprise that is not a RemoteError")
        yield remote_engine.url

    runner._connect = connect
    first = jobs.submit(remote_request())
    second = jobs.submit(remote_request())
    assert wait_for(lambda: jobs.get(first.id).state == "failed", 20), jobs.get(first.id)
    assert "KeyError" in jobs.get(first.id).error
    assert wait_for(lambda: jobs.get(second.id).state == "done", 60), jobs.get(second.id)


def test_a_dataset_that_vanished_after_submit_fails_the_job_instead_of_wedging_the_queue(
    tmp_path, template_root, remote_engine
):
    app, runner = make_local(tmp_path, template_root, remote_engine.url)
    jobs = app.state.jobs
    shutil.rmtree(tmp_path / "local-datasets" / "me" / "demo")
    first = jobs.submit(remote_request())
    second = jobs.submit(remote_request())
    assert wait_for(lambda: jobs.get(first.id).state == "failed", 20)
    assert wait_for(lambda: jobs.get(second.id).state == "failed", 20)  # it ran too: the queue kept moving


def test_a_changed_dataset_replaces_the_servers_own_copy_but_never_one_the_app_did_not_upload(
    tmp_path, template_root, remote_engine
):
    app, runner = make_local(tmp_path, template_root, remote_engine.url)
    jobs = app.state.jobs
    first = jobs.submit(remote_request())
    assert wait_for(lambda: jobs.get(first.id).state == "done", 60)
    server_copy = tmp_path / "remote-datasets" / "me" / "demo"
    assert (server_copy / "meta" / "nexarm_transfer.json").is_file()

    # re-recorded under the same name with identical counts: the content differs, so the copy is replaced
    info_path = tmp_path / "local-datasets" / "me" / "demo" / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["description"] = "second take"
    info_path.write_text(json.dumps(info))
    second = jobs.submit(remote_request())
    assert wait_for(lambda: jobs.get(second.id).state == "done", 60), jobs.get(second.id)
    assert json.loads((server_copy / "meta" / "info.json").read_text())["description"] == "second take"
    assert any("out of date" in line for line in jobs.logs(second.id))
    assert not any(p.name.startswith((".old-", ".incoming-")) for p in server_copy.parent.iterdir())

    # a dataset the user keeps on the server (no transfer marker) is never touched
    (server_copy / "meta" / "nexarm_transfer.json").unlink()
    info["description"] = "third take"
    info_path.write_text(json.dumps(info))
    third = jobs.submit(remote_request())
    assert wait_for(lambda: jobs.get(third.id).state == "failed", 30)
    assert "not uploaded by this app" in jobs.get(third.id).error
    assert json.loads((server_copy / "meta" / "info.json").read_text())["description"] == "second take"


def test_cancelling_during_the_dataset_upload_never_submits_the_job(
    tmp_path, template_root, remote_engine, monkeypatch
):
    app, runner = make_local(tmp_path, template_root, remote_engine.url)
    jobs = app.state.jobs
    upload = RemoteClient.upload_dataset

    def cancel_mid_upload(self, *args, **kwargs):
        jobs.cancel(next(j.id for j in jobs.list()))
        return upload(self, *args, **kwargs)

    monkeypatch.setattr(RemoteClient, "upload_dataset", cancel_mid_upload)
    job = jobs.submit(remote_request())
    assert wait_for(lambda: jobs.get(job.id).state == "cancelled", 30), jobs.get(job.id)
    assert remote_engine.app.state.jobs.list() == []


def test_a_failed_cancel_request_is_retried_and_the_job_still_ends_cancelled(
    tmp_path, template_root, remote_engine, monkeypatch
):
    remote_engine.sleep_s["value"] = 30
    app, runner = make_local(tmp_path, template_root, remote_engine.url)
    jobs = app.state.jobs
    job = jobs.submit(remote_request())
    assert wait_for(lambda: jobs.get(job.id).step >= 1)
    cancel, attempts = RemoteClient.cancel, []

    def flaky_cancel(self, remote_id):
        attempts.append(remote_id)
        if len(attempts) == 1:
            raise httpx.ConnectError("tunnel hiccup")
        return cancel(self, remote_id)

    monkeypatch.setattr(RemoteClient, "cancel", flaky_cancel)
    jobs.cancel(job.id)
    assert wait_for(lambda: jobs.get(job.id).state == "cancelled", 30), jobs.get(job.id)
    assert len(attempts) == 2
    remote_engine.app.state.jobs.shutdown()


# -- engine start over ssh ------------------------------------------------------------------
class FakeClient:
    def __init__(self, healthy_after):
        self.calls = 0
        self.healthy_after = healthy_after

    def health(self):
        self.calls += 1
        if self.calls <= self.healthy_after:
            raise RemoteError("down")
        return {}


def test_ensure_engine_starts_the_remote_engine_only_when_it_is_down():
    ran = []

    def run(cmd, **kwargs):
        ran.append(cmd)
        return type("R", (), {"returncode": 0, "stderr": b""})()

    ensure_engine(SERVER, FakeClient(0), run=run)
    assert ran == []  # already up
    ensure_engine(SERVER, FakeClient(1), run=run, wait_s=5)
    assert ran and ran[0][-1] == servers.REMOTE_START_COMMAND


def test_ensure_engine_reports_an_ssh_failure():
    def run(cmd, **kwargs):
        return type("R", (), {"returncode": 255, "stderr": b"Connection refused"})()

    with pytest.raises(RemoteError, match="Connection refused"):
        ensure_engine(SERVER, FakeClient(99), run=run)


# -- the server test route ------------------------------------------------------------------
def test_server_test_route_reports_ssh_and_engine_state(tmp_path, remote_engine, monkeypatch):
    body = SERVER.model_dump()

    class OkTunnel:
        def __init__(self, server, **kw):
            pass

        def __enter__(self):
            return remote_engine.url

        def __exit__(self, *exc):
            pass

    class DeadTunnel(OkTunnel):
        def __enter__(self):
            raise ConnectionError("ssh to gpu.example.com failed: Permission denied")

    app = create_app(tmp_path / "home")
    with TestClient(app) as client:
        monkeypatch.setattr(servers, "SshTunnel", OkTunnel)
        ok = client.post(f"{API_PREFIX}/servers/test", json=body).json()
        assert ok["ssh_ok"] and ok["engine"]["api_version"] == "1"
        monkeypatch.setattr(servers, "SshTunnel", DeadTunnel)
        bad = client.post(f"{API_PREFIX}/servers/test", json=body).json()
        assert not bad["ssh_ok"] and "Permission denied" in bad["detail"]
        assert (
            client.post(f"{API_PREFIX}/servers/test", json={**body, "host": "-oProxyCommand=x"}).status_code
            == 422
        )


def test_remote_client_surfaces_engine_errors(remote_engine):
    client = RemoteClient(remote_engine.url)
    with pytest.raises(RemoteError, match="HTTP 404"):
        client.job("nope")
    assert client.dataset("me/none") is None
    client.close()


def test_an_unsafe_checkpoint_name_from_the_server_is_refused(
    tmp_path, template_root, remote_engine, monkeypatch
):
    app, runner = make_local(tmp_path, template_root, remote_engine.url)
    jobs = app.state.jobs
    evil = [{"step": 1, "path": "/tmp/evil/../pretrained_model"}]
    monkeypatch.setattr(RemoteClient, "checkpoints", lambda self, job_id: evil)
    job = jobs.submit(remote_request())
    assert wait_for(lambda: jobs.get(job.id).state == "failed", 30)
    assert "invalid remote checkpoint" in jobs.get(job.id).error


# -- checkpoints while the job trains and after it ends ---------------------------------------
STEPWISE_TRAINER = """
import json, pathlib, sys, time
out, control = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
print("step:1 loss:0.9", flush=True)
for name in sys.argv[3:]:
    ckpt = out / "checkpoints" / name.removesuffix("-partial") / "pretrained_model"
    ckpt.mkdir(parents=True)
    (ckpt / "model.safetensors").write_bytes(name.encode())
    if not name.endswith("-partial"):
        (ckpt / "policy_postprocessor.json").write_text("{}")
while not control.exists():
    time.sleep(0.02)
sys.exit(int(control.read_text()))
"""


@pytest.fixture
def stepwise(tmp_path, template_root, remote_engine, monkeypatch):
    """Start a remote job that saves the named checkpoints at once and then trains until ``end(code)``."""
    control = tmp_path / "control"

    def end(code):
        control.with_suffix(".tmp").write_text(str(code))
        control.with_suffix(".tmp").rename(control)

    def start(*names):
        monkeypatch.setattr(
            local_runner,
            "build_train_command",
            lambda job, store, out: [sys.executable, "-c", STEPWISE_TRAINER, str(out), str(control), *names],
        )
        app, runner = make_local(tmp_path, template_root, remote_engine.url)
        return app.state.jobs, runner, app.state.jobs.submit(remote_request()).id

    yield start, end
    end(0)
    remote_engine.app.state.jobs.shutdown()


def steps(jobs, job_id):
    return [c["step"] for c in jobs.checkpoints(job_id)]


def leftovers(tmp_path):
    """Files of the local engine that belong to an unfinished checkpoint download."""
    home = tmp_path / "local-home"
    saved = [p for p in home.glob("jobs/*/output/checkpoints/*") if not (p / "pretrained_model").is_dir()]
    return [*(home / "transfer").glob("*"), *saved, *home.glob("jobs/*/output/checkpoints/*/[!p]*")]


def test_finished_checkpoints_arrive_while_the_job_trains_and_only_once(stepwise, tmp_path, monkeypatch):
    start, end = stepwise
    download, downloaded = RemoteClient.download_checkpoint, []

    def record(self, job_id, step, destination):
        downloaded.append(step)
        download(self, job_id, step, destination)

    monkeypatch.setattr(RemoteClient, "download_checkpoint", record)
    jobs, _, job_id = start("001000", "002000", "003000")
    assert wait_for(lambda: steps(jobs, job_id) == [1000, 2000], 30)
    assert jobs.get(job_id).state == "running"
    end(0)
    assert wait_for(lambda: jobs.get(job_id).state == "done", 30), jobs.get(job_id)
    assert steps(jobs, job_id) == [1000, 2000, 3000]
    # the newest one may still be written during training, so it came last
    assert sorted(downloaded) == ["001000", "002000", "003000"] and downloaded[-1] == "003000"
    assert leftovers(tmp_path) == []


@pytest.mark.parametrize("how", ["failed", "cancelled"])
@pytest.mark.parametrize("newest, expected", [("002000", [1000, 2000]), ("002000-partial", [1000])])
def test_a_job_that_did_not_finish_keeps_its_complete_checkpoints(stepwise, tmp_path, how, newest, expected):
    start, end = stepwise
    jobs, runner, job_id = start("001000", newest)
    assert wait_for(lambda: steps(jobs, job_id) == [1000], 30)
    if how == "failed":
        end(1)
    else:
        jobs.cancel(job_id)
    runner.wait(job_id)
    final = jobs.get(job_id)
    assert final.state == how
    assert final.error == (
        "the remote job failed: lerobot-train exited with code 1" if how == "failed" else None
    )
    assert steps(jobs, job_id) == expected
    assert leftovers(tmp_path) == []


def test_the_next_job_starts_while_a_cancelled_one_still_fetches(
    stepwise, tmp_path, remote_engine, monkeypatch
):
    start, end = stepwise
    server = remote_engine.app.state.jobs
    requested, release = threading.Event(), threading.Event()
    download = RemoteClient.download_checkpoint

    def slow(self, job_id, step, destination):
        requested.set()
        assert release.wait(60)
        download(self, job_id, step, destination)

    monkeypatch.setattr(RemoteClient, "download_checkpoint", slow)
    jobs, runner, first = start("001000")
    second = jobs.submit(remote_request()).id
    try:
        assert wait_for(lambda: first in runner._fetchers and server.checkpoints(server.list()[0].id), 30)
        jobs.cancel(first)
        assert requested.wait(30)
        assert jobs.get(first).state == "cancelled" and steps(jobs, first) == []
        assert wait_for(lambda: any("queued on gpu1" in line for line in jobs.logs(second)), 30)
    finally:
        release.set()
    runner.wait(first)
    assert steps(jobs, first) == [1000]
    end(0)
    runner.wait(second)
    assert jobs.get(second).state == "done" and steps(jobs, second) == [1000]
    assert leftovers(tmp_path) == []


def test_a_cancelled_job_ends_even_if_the_server_is_slow_to_stop_its_trainer(stepwise, monkeypatch):
    start, _ = stepwise
    jobs, runner, job_id = start("001000")
    cancel, release = RemoteClient.cancel, threading.Event()

    def slow_cancel(self, remote_id):
        release.wait(60)
        cancel(self, remote_id)

    monkeypatch.setattr(RemoteClient, "cancel", slow_cancel)
    try:
        assert wait_for(lambda: job_id in runner._fetchers, 30)
        jobs.cancel(job_id)
        assert wait_for(lambda: jobs.get(job_id).state == "cancelled", 30)
        assert not release.is_set()
    finally:
        release.set()
    runner.wait(job_id)
    assert steps(jobs, job_id) == [1000]


def test_a_download_cut_during_training_is_repeated_at_the_end(stepwise, tmp_path, monkeypatch):
    start, end = stepwise
    download, cut = RemoteClient.download_checkpoint, []

    def cut_once(self, job_id, step, destination):
        if not cut:
            destination.write_bytes(b"half")
            cut.append(step)
            raise httpx.ReadError("connection reset")
        download(self, job_id, step, destination)

    monkeypatch.setattr(RemoteClient, "download_checkpoint", cut_once)
    jobs, _, job_id = start("001000", "002000")
    assert wait_for(lambda: cut == ["001000"], 30)
    assert wait_for(lambda: leftovers(tmp_path) == [], 10)
    assert steps(jobs, job_id) == []
    end(0)
    assert wait_for(lambda: jobs.get(job_id).state == "done", 30), jobs.get(job_id)
    assert steps(jobs, job_id) == [1000, 2000]


@pytest.mark.parametrize("training", [True, False])
def test_shutdown_ends_a_download_that_waits_for_the_server(
    stepwise, tmp_path, remote_engine, monkeypatch, training
):
    start, end = stepwise
    requested, release = threading.Event(), threading.Event()

    def stuck_pack(directory, scratch):
        requested.set()
        release.wait(60)
        raise OSError("released")

    monkeypatch.setattr(archive, "pack", stuck_pack)  # the server's; the upload uses remote.pack
    try:
        jobs, runner, job_id = start(*(("001000", "002000") if training else ("001000",)))
        if not training:
            end(0)
        assert requested.wait(30)
        jobs.shutdown()
        assert not runner._threads[job_id].is_alive()
        assert not any(t.name.startswith("nexarm-fetch-") for t in threading.enumerate())
        assert jobs.get(job_id).state == "cancelled"
        assert steps(jobs, job_id) == [] and leftovers(tmp_path) == []
        server = remote_engine.app.state.jobs
        for checkpoint in server.checkpoints(server.list()[0].id):  # the log says where they still are
            assert any(line.endswith(f"still on gpu1: {checkpoint['path']}") for line in jobs.logs(job_id))
    finally:
        release.set()


# -- a connection that is lost and comes back ----------------------------------------------------
TICKING_TRAINER = """
import pathlib, sys, time
out = pathlib.Path(sys.argv[1])
for n in range(1, 101):
    print(f"step:{n} loss:{1 / n} lr:1.0e-05", flush=True)
    time.sleep(0.02)
    if n % 50 == 0:
        ckpt = out / "checkpoints" / f"{n:06d}" / "pretrained_model"
        ckpt.mkdir(parents=True)
        (ckpt / "model.safetensors").write_bytes(b"w" * n)
        (ckpt / "policy_postprocessor.json").write_text("{}")
"""


class Tunnels:
    """Stands in for ssh: every ``connect`` forwards a new port to the engine; ``cut`` kills the open one."""

    def __init__(self, port):
        self.port, self.refusal, self.attempts, self._open = port, None, 0, []

    @contextlib.contextmanager
    def connect(self, server):
        self.attempts += 1
        if self.refusal is not None:
            raise self.refusal
        listener = socket.create_server(("127.0.0.1", 0))
        self._open.append(listener)
        threading.Thread(target=self._accept, args=(listener,), daemon=True).start()
        try:
            yield f"http://127.0.0.1:{listener.getsockname()[1]}"
        finally:
            self.cut()

    def cut(self):
        sockets, self._open = self._open, []
        for sock in sockets:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            sock.close()

    def _accept(self, listener):
        while True:
            try:
                client, _ = listener.accept()
            except OSError:
                return
            engine = socket.create_connection(("127.0.0.1", self.port))
            self._open += [client, engine]
            for pair in ((client, engine), (engine, client)):
                threading.Thread(target=self._pump, args=pair, daemon=True).start()

    @staticmethod
    def _pump(source, sink):
        with contextlib.suppress(OSError):
            while data := source.recv(65536):
                sink.sendall(data)
        with contextlib.suppress(OSError):
            sink.shutdown(socket.SHUT_RDWR)


@pytest.fixture
def ticking(tmp_path, template_root, remote_engine, monkeypatch):
    """A remote job that logs 100 steps in 2 s, over tunnels the test can cut."""
    monkeypatch.setattr(
        local_runner,
        "build_train_command",
        lambda job, store, out: [sys.executable, "-c", TICKING_TRAINER, str(out)],
    )
    app, runner = make_local(tmp_path, template_root, remote_engine.url)
    tunnels = Tunnels(remote_engine.port)
    runner._connect = tunnels.connect
    yield app.state.jobs, runner, tunnels, app.state.jobs.submit(remote_request()).id
    app.state.jobs.shutdown()
    remote_engine.app.state.jobs.shutdown()


@pytest.mark.parametrize("during", ["training", "last download"])
def test_a_lost_connection_is_restored_and_nothing_is_missing_or_repeated(
    ticking, remote_engine, monkeypatch, during
):
    jobs, runner, tunnels, job_id = ticking
    lost = threading.Event()

    def lose():
        tunnels.refusal = ConnectionError("no route to host")
        tunnels.cut()
        lost.set()

    if during == "training":
        assert wait_for(lambda: len(jobs.metrics(job_id)) >= 10)
        lose()
    else:
        download = RemoteClient.download_checkpoint

        def cut_once(self, remote_id, step, destination):
            if step == "000100" and not lost.is_set():
                lose()
            download(self, remote_id, step, destination)

        monkeypatch.setattr(RemoteClient, "download_checkpoint", cut_once)
    assert lost.wait(30)
    attempts = tunnels.attempts
    assert wait_for(lambda: tunnels.attempts >= attempts + 7, 30)  # more than the five tries of a bad reply
    tunnels.refusal = None
    runner.wait(job_id)

    assert jobs.get(job_id).state == "done", jobs.get(job_id).error
    server = remote_engine.app.state.jobs
    (remote,) = server.list()  # not submitted again
    mirrored = [line for line in jobs.logs(job_id, 1000) if not line.startswith("[remote]")]
    assert mirrored == server.logs(remote.id, 1000) and len(mirrored) == 100
    assert jobs.metrics(job_id) == server.metrics(remote.id)
    assert steps(jobs, job_id) == [50, 100]


@pytest.mark.parametrize("why", ["login refused", "time limit", "unknown job"])
def test_a_connection_that_cannot_be_restored_ends_the_job(ticking, remote_engine, monkeypatch, why):
    jobs, runner, tunnels, job_id = ticking
    assert wait_for(lambda: len(jobs.metrics(job_id)) >= 10)
    if why == "login refused":
        tunnels.refusal = servers.LoginRefusedError("Permission denied (publickey)")
    elif why == "time limit":
        monkeypatch.setattr(remote_module, "RECONNECT_LIMIT_S", 0.3)
        tunnels.refusal = ConnectionError("no route to host")
    else:

        def unknown(job_id):  # what a server engine started with a new home answers
            raise KeyError(job_id)

        monkeypatch.setattr(remote_engine.app.state.jobs, "get", unknown)
    tunnels.cut()
    runner.wait(job_id, 20)
    job = jobs.get(job_id)
    assert job.state == "failed"
    if why == "unknown job":
        assert "does not know job" in job.error
    else:
        assert str(tunnels.refusal) in job.error
        assert "training may still be running on the server" in job.error


@pytest.mark.parametrize("how", ["cancel", "quit"])
def test_cancel_and_quit_do_not_wait_for_a_lost_connection(ticking, remote_engine, how):
    jobs, runner, tunnels, job_id = ticking
    assert wait_for(lambda: len(jobs.metrics(job_id)) >= 10)
    tunnels.refusal = ConnectionError("no route to host")
    tunnels.cut()
    assert wait_for(lambda: any("lost the connection" in line for line in jobs.logs(job_id)))
    if how == "quit":
        jobs.shutdown()
        assert not runner._threads[job_id].is_alive()
        assert "training may still be running on the server" in jobs.get(job_id).error
        return
    jobs.cancel(job_id)
    assert wait_for(lambda: jobs.get(job_id).state == "cancelled", 30)
    assert runner._threads[job_id].is_alive()  # it still has to tell the server
    tunnels.refusal = None
    runner.wait(job_id)
    assert any("the job ended on gpu1" in line for line in jobs.logs(job_id))
