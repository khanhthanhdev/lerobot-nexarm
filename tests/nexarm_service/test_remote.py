# Copyright 2026 The NexArm authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); see the LICENSE file at the repo root.

"""Remote training: SSH commands, archive transfer, and a full job against a second (real) engine."""

import contextlib
import errno
import hashlib
import io
import json
import os
import shutil
import socket
import tarfile
import time
from pathlib import Path

import httpx
import numpy as np
import pytest

pytest.importorskip("fastapi", reason="install lerobot[service]")
pytest.importorskip("serial", reason="pyserial is required (install lerobot[hardware])")

from fastapi.testclient import TestClient  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from lerobot.datasets import LeRobotDataset  # noqa: E402
from nexarm_service import archive, dataset_delta, servers  # noqa: E402
from nexarm_service.app import API_PREFIX, create_app  # noqa: E402
from nexarm_service.dataset_delta import file_hashes  # noqa: E402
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

    with pytest.raises(ConnectionError, match="Permission denied"):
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


# -- uploading only the changed files ---------------------------------------------------------
MARKER = "meta/nexarm_transfer.json"


@pytest.fixture
def server_copy(tmp_path, template_root):
    """An engine holding me/demo as an earlier transfer wrote it: (client, dataset directory)."""
    app = create_app(tmp_path / "server", datasets_root=tmp_path / "server-datasets")
    with TestClient(app) as client:
        packed = archive.pack(template_root / "me" / "demo", tmp_path / "scratch")
        up = client.put(f"{API_PREFIX}/datasets/me/demo/archive", content=packed.read_bytes())
        assert up.status_code == 201
        yield client, tmp_path / "server-datasets" / "me" / "demo"


def _snapshot(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _put_changes(client, tmp_path, manifest, sent=None, link=None):
    """PUT an archive with the raw ``manifest`` text and the ``sent`` files; returns the response."""

    def build(tar):
        for name, data in {MARKER: manifest.encode(), **(sent or {})}.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
        if link:
            member = tarfile.TarInfo(link)
            member.type, member.linkname = tarfile.SYMTYPE, "/etc/passwd"
            tar.addfile(member)

    body = _tar_with(tmp_path, build).read_bytes()
    return client.put(f"{API_PREFIX}/datasets/me/demo/files", content=body)


def test_changed_files_update_the_copy_and_files_missing_from_the_manifest_go(server_copy, tmp_path):
    client, copy = server_copy
    before = _snapshot(copy)
    files = client.get(f"{API_PREFIX}/datasets/me/demo/files").json()
    assert files == {n: hashlib.sha256(d).hexdigest() for n, d in before.items() if n != MARKER}

    info = json.dumps({**json.loads(before["meta/info.json"]), "description": "x"}).encode()
    files["meta/info.json"] = hashlib.sha256(info).hexdigest()
    files["data/new.bin"] = hashlib.sha256(b"new").hexdigest()
    del files["meta/stats.json"]
    sent = {"meta/info.json": info, "data/new.bin": b"new"}
    done = _put_changes(client, tmp_path, json.dumps(files), sent)
    assert done.status_code == 200, done.text
    assert done.json()["transferred"] and done.json()["fingerprint"]
    expected = {**before, **sent}
    del expected["meta/stats.json"]
    assert _snapshot(copy) == expected
    assert [p.name for p in copy.parent.iterdir()] == ["demo"]


@pytest.mark.parametrize(
    "name",
    [
        "/etc/hostname",
        "../../../outside.txt",
        "data/../../../../outside.txt",
        "C:/outside.txt",
        "C:outside.txt",
        "..\\..\\outside.txt",
        "\\\\host\\share\\outside.txt",
        "./meta/tasks.parquet",
        "data//x",
        "data/x/",
        "",
        ".",
        "nul\x00byte",
        "lone\ud800surrogate",
        "linked.txt",
        "linked/outside.txt",
    ],
)
def test_a_manifest_path_outside_the_dataset_is_refused(server_copy, tmp_path, name):
    client, copy = server_copy
    outside = tmp_path / "outside.txt"  # what "../../../outside.txt" reaches from the incoming copy
    outside.write_bytes(b"secret")
    files = client.get(f"{API_PREFIX}/datasets/me/demo/files").json()
    if name.startswith("linked"):  # links somebody placed in the server's copy
        (copy / "linked.txt").symlink_to(outside)
        (copy / "linked").symlink_to(tmp_path, target_is_directory=True)
    before = _snapshot(copy)
    files[name] = hashlib.sha256(b"secret").hexdigest()
    refused = _put_changes(client, tmp_path, json.dumps(files))
    assert refused.status_code == 422, refused.text
    assert ("unsafe path" in refused.json()["detail"]) != name.startswith(("linked", "lone"))
    assert _snapshot(copy) == before and outside.read_bytes() == b"secret"
    assert [p.name for p in copy.parent.iterdir()] == ["demo"]


@pytest.mark.parametrize(
    "case", ["not json", "list", "bad hash", "wrong hash", "not kept", "undeclared", "link", "no info"]
)
def test_an_update_that_does_not_match_its_manifest_leaves_the_copy_intact(server_copy, tmp_path, case):
    client, copy = server_copy
    before = _snapshot(copy)
    files = client.get(f"{API_PREFIX}/datasets/me/demo/files").json()
    sent, manifest = {}, None
    if case == "not json":
        manifest = "[" * 100_000
    elif case == "list":
        manifest = "[]"
    elif case == "bad hash":
        files["meta/info.json"] = None
    elif case == "wrong hash":  # the server's copy is not what the sender thinks it is
        files["meta/stats.json"] = "0" * 64
    elif case == "not kept":
        files["data/missing.bin"] = "0" * 64
    elif case == "undeclared":
        sent["data/extra.bin"] = b"extra"
    elif case == "no info":
        del files["meta/info.json"]
    refused = _put_changes(
        client, tmp_path, manifest or json.dumps(files), sent, link="data/link" if case == "link" else None
    )
    assert refused.status_code == 422, refused.text
    assert _snapshot(copy) == before
    assert [p.name for p in copy.parent.iterdir()] == ["demo"]
    assert list((tmp_path / "server" / "transfer").iterdir()) == []


def test_an_update_with_unreadable_metadata_puts_the_old_copy_back(server_copy, tmp_path):
    client, copy = server_copy
    before = _snapshot(copy)
    files = client.get(f"{API_PREFIX}/datasets/me/demo/files").json()
    files["meta/info.json"] = hashlib.sha256(b"{}").hexdigest()
    assert _put_changes(client, tmp_path, json.dumps(files), {"meta/info.json": b"{}"}).status_code == 422
    assert _snapshot(copy) == before
    assert [p.name for p in copy.parent.iterdir()] == ["demo"]


def test_changed_files_follow_the_replace_rules(server_copy, tmp_path, monkeypatch):
    client, copy = server_copy
    url = f"{API_PREFIX}/datasets/me/missing/files"
    # a missing dataset must read differently from a missing route: old servers answer "Not Found"
    assert client.get(url).json() == {"detail": "not found: me/missing"}
    assert client.put(url, content=b"").json() == {"detail": "not found: me/missing"}
    manifest = json.dumps(client.get(f"{API_PREFIX}/datasets/me/demo/files").json())
    jobs = client.app.state.jobs
    busy = jobs.submit(TrainRequest(dataset_repo_id="me/demo", policy_type="act", steps=5))
    jobs._jobs[busy.id].state = JobState.running
    refused = _put_changes(client, tmp_path, manifest)
    assert refused.status_code == 409 and "training job" in refused.json()["detail"]
    jobs._jobs[busy.id].state = JobState.cancelled

    def start_a_job(root):  # while the server verifies the files
        jobs._jobs[busy.id].state = JobState.running
        return file_hashes(root)

    with monkeypatch.context() as patch:
        patch.setattr(dataset_delta, "file_hashes", start_a_job)
        assert _put_changes(client, tmp_path, manifest).status_code == 409
    jobs._jobs[busy.id].state = JobState.cancelled
    (copy / MARKER).unlink()  # the server user's own dataset
    refused = _put_changes(client, tmp_path, manifest)
    assert refused.status_code == 409 and "not uploaded by a transfer" in refused.json()["detail"]


@pytest.mark.parametrize("server", ["current", "no hard links", "old", "copy differs"])
def test_training_again_after_recording_more_sends_only_the_changed_files(
    tmp_path, template_root, remote_engine, monkeypatch, server
):
    app, runner = make_local(tmp_path, template_root, remote_engine.url)
    jobs = app.state.jobs
    first = jobs.submit(remote_request())
    assert wait_for(lambda: jobs.get(first.id).state == "done")
    local, remote = (tmp_path / d / "me" / "demo" for d in ("local-datasets", "remote-datasets"))
    resumed = LeRobotDataset.resume("me/demo", root=local)
    for i in range(5):
        pos = np.full(6, 2100.0 + i, dtype=np.float32)
        image = np.full((48, 64, 3), 9 * i, dtype=np.uint8)
        frame = {"action": pos, "observation.state": pos, "observation.images.front": image, "task": "more"}
        resumed.add_frame(frame)
    resumed.save_episode()
    resumed.finalize()

    if server == "no hard links":
        monkeypatch.setattr(os, "link", lambda *a: (_ for _ in ()).throw(OSError(errno.EPERM, "no links")))
    elif server == "old":
        engine = remote_engine.server.config.loaded_app

        async def without_the_route(scope, receive, send):
            if scope.get("path", "").endswith("/files"):
                scope = {**scope, "path": f"{API_PREFIX}/no-such-route"}
            await engine(scope, receive, send)

        monkeypatch.setattr(remote_engine.server.config, "loaded_app", without_the_route)
    elif server == "copy differs":  # the copy changes between the listing and the upload
        listing = RemoteClient.dataset_files

        def list_then_damage(self, repo_id):
            files = listing(self, repo_id)
            next((remote / "videos").rglob("*.mp4")).write_bytes(b"damaged")
            return files

        monkeypatch.setattr(RemoteClient, "dataset_files", list_then_damage)
    whole, upload = [], RemoteClient.upload_dataset
    monkeypatch.setattr(
        RemoteClient, "upload_dataset", lambda self, *a, **kw: (whole.append(a), upload(self, *a, **kw))
    )
    second = jobs.submit(remote_request())
    assert wait_for(lambda: jobs.get(second.id).state == "done"), jobs.get(second.id)
    assert bool(whole) == (server in ("old", "copy differs")), jobs.logs(second.id)
    assert any("older" in line for line in jobs.logs(second.id)) == (server == "old")
    expected = _snapshot(local)
    copied = _snapshot(remote)
    assert copied.pop(MARKER) and copied == expected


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


def test_fetch_checkpoints_rejects_unsafe_parent_names(tmp_path, template_root):
    app = create_app(tmp_path / "home", datasets_root=template_root)
    runner = RemoteRunner(app.state.dataset_store, app.state.scratch)

    class FakeCkptClient:
        def checkpoints(self, _remote_id):
            return [{"step": 1, "path": "/tmp/evil/../pretrained_model"}]

    class FakeSink:
        def line(self, *a, **k):
            pass

    with pytest.raises(RemoteError, match="invalid remote checkpoint"):
        runner._fetch_checkpoints(FakeCkptClient(), "job1", tmp_path / "out", FakeSink())
