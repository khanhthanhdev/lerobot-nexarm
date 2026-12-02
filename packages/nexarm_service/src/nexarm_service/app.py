# Copyright 2026 The NexArm authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); see the LICENSE file at the repo root.

"""FastAPI application factory for the NexArm engine."""

import contextlib
import logging
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from lerobot.utils.constants import HF_LEROBOT_HOME
from lerobot_robot_nexarm.motors.nexarm import DEFAULT_FPS
from nexarm_service import API_VERSION
from nexarm_service.auth import TokenAuthMiddleware
from nexarm_service.calibration import reset_non_identity_files
from nexarm_service.coaching import CoachingWorker
from nexarm_service.dataset_ops import DatasetOps
from nexarm_service.dataset_store import DatasetStore
from nexarm_service.events import EventHub
from nexarm_service.hardware_factory import Hardware
from nexarm_service.jobs import JobManager
from nexarm_service.local_runner import LocalRunner
from nexarm_service.models import ModelStore
from nexarm_service.operations import OperationRunner
from nexarm_service.profiles import ProfileStore, default_home
from nexarm_service.record import RecordingWorker
from nexarm_service.remote import RemoteRunner
from nexarm_service.remote_teleop import HostingWorker, RemoteOperatorWorker
from nexarm_service.replay import ReplayWorker
from nexarm_service.rollout import RolloutApi, RolloutWorker
from nexarm_service.routes import datasets, jobs, remote, sessions, system
from nexarm_service.session import (
    LEASE_TIMEOUT_S,
    SessionKind,
    SessionManager,
    Worker,
    WorkerFactory,
)
from nexarm_service.teleop import TeleopWorker

logger = logging.getLogger(__name__)

API_PREFIX = "/api/v1"
WATCHDOG_PERIOD_S = 2.0


def create_app(
    home: Path | None = None,
    hardware: Any | None = None,
    calibration_root: Path | None = None,
    datasets_root: Path | None = None,
    lease_timeout_s: float = LEASE_TIMEOUT_S,
    rollout_api: RolloutApi | None = None,
    token: str | None = None,
) -> FastAPI:
    state = _State(home, hardware, calibration_root, datasets_root, lease_timeout_s, rollout_api)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        state.reset_calibration()
        stop_watchdog = threading.Event()
        watchdog = threading.Thread(
            target=_watchdog, args=(state.sessions, stop_watchdog), name="nexarm-watchdog", daemon=True
        )
        watchdog.start()
        try:
            yield
        finally:
            stop_watchdog.set()
            watchdog.join(timeout=WATCHDOG_PERIOD_S + 1)
            # Engine shutdown must never leave the arm energised and unattended.
            state.sessions.stop_current("engine_shutdown")
            state.jobs.shutdown()
            state.dataset_store.close()

    app = FastAPI(
        title="NexArm engine",
        version=API_VERSION,
        description="Local engine for the NexArm desktop app.",
        lifespan=lifespan,
    )
    for name in (
        "events",
        "profiles",
        "hardware",
        "sessions",
        "dataset_store",
        "dataset_ops",
        "operations",
        "jobs",
        "models",
        "scratch",
    ):
        setattr(app.state, name, getattr(state, name))
    app.state.reset_calibration = state.reset_calibration
    app.state.archive_lock = state.archive_lock
    app.state.request_shutdown = lambda: None  # the CLI replaces this with a uvicorn exit hook
    for module in (system, sessions, datasets, jobs, remote):
        app.include_router(module.router, prefix=API_PREFIX)
    app.state.auth_token = token
    if token:
        app.add_middleware(TokenAuthMiddleware, token=token)
    return app


class _State:
    def __init__(
        self,
        home: Path | None,
        hardware: Any | None,
        calibration_root: Path | None,
        datasets_root: Path | None,
        lease_timeout_s: float,
        rollout_api: RolloutApi | None,
    ) -> None:
        home = home or default_home()
        self._rollout_api = rollout_api
        self.events = EventHub()
        self.profiles = ProfileStore(home)
        self.hardware = hardware or Hardware()
        self._calibration_root = calibration_root
        self.datasets_root = datasets_root or HF_LEROBOT_HOME
        self.dataset_store = DatasetStore(self.datasets_root, home / "curation")
        self.operations = OperationRunner(self.events)
        self.scratch = home / "transfer"  # temporary archives for dataset and checkpoint transfers
        runners = {
            "local": LocalRunner(self.dataset_store),
            "remote_engine": RemoteRunner(self.dataset_store, self.scratch),
        }
        self.jobs = JobManager(home, self.events, runners)
        self.models = ModelStore(home, self.jobs, self.dataset_store)
        factories: dict[SessionKind, WorkerFactory] = {
            SessionKind.teleoperation: self._teleop,
            SessionKind.recording: self._recording,
            SessionKind.replay: self._replay,
            SessionKind.rollout: lambda profile, params, _id: self._rollout("rollout", profile, params),
            SessionKind.eval: lambda profile, params, _id: self._rollout("eval", profile, params),
            SessionKind.coaching: lambda profile, params, _id: self._rollout("coaching", profile, params),
            SessionKind.hosting: self._hosting,
            SessionKind.remote_teleoperation: self._operator,
        }
        self.sessions = SessionManager(self.events, factories, lease_timeout_s=lease_timeout_s)
        self.dataset_ops = DatasetOps(self.dataset_store, self._recording_into)
        self._archive_locks_guard = threading.Lock()
        self._archive_locks: dict[str, threading.Lock] = {}

    def archive_lock(self, repo_id: str) -> threading.Lock:
        with self._archive_locks_guard:
            lock = self._archive_locks.get(repo_id)
            if lock is None:
                lock = threading.Lock()
                self._archive_locks[repo_id] = lock
            return lock

    def reset_calibration(self) -> list[Path]:
        """Keep engine calibration files identity; zero offsets belong in the servos."""
        if self._calibration_root is None:
            return reset_non_identity_files()
        return reset_non_identity_files(self._calibration_root)

    def _recording_into(self, repo_id: str) -> bool:
        current = self.sessions.current()
        return (
            current is not None
            and current.kind == SessionKind.recording
            and current.params.get("repo_id") == repo_id
        )

    def _profile(self, name: str) -> Any:
        profile = self.profiles.get(name)
        if profile is None:
            raise ValueError(f"no profile named {name!r}")
        return profile

    def _teleop(self, profile_name: str, params: dict[str, Any], session_id: str) -> Worker:
        return TeleopWorker(
            self._profile(profile_name), self.hardware, self.events, fps=int(params.get("fps", DEFAULT_FPS))
        )

    def _recording(self, profile_name: str, params: dict[str, Any], session_id: str) -> Worker:
        return RecordingWorker(
            self._profile(profile_name), self.hardware, self.events, self.datasets_root, params, session_id
        )

    def _rollout(self, kind: str, profile_name: str, params: dict[str, Any]) -> Worker:
        args = (
            self._profile(profile_name),
            self.events,
            self.models,
            self.datasets_root,
            params,
            self._rollout_api,
        )
        return CoachingWorker(*args) if kind == "coaching" else RolloutWorker(kind, *args)

    def _hosting(self, profile_name: str, params: dict[str, Any], session_id: str) -> Worker:
        return HostingWorker(self._profile(profile_name), self.hardware, self.events, params)

    def _operator(self, profile_name: str, params: dict[str, Any], session_id: str) -> Worker:
        return RemoteOperatorWorker(self._profile(profile_name), self.hardware, self.events, params)

    def _replay(self, profile_name: str, params: dict[str, Any], session_id: str) -> Worker:
        return ReplayWorker(
            self._profile(profile_name), self.hardware, self.events, self.dataset_store, params
        )


def _watchdog(sessions: SessionManager, stop: threading.Event) -> None:
    while not stop.wait(WATCHDOG_PERIOD_S):
        try:
            sessions.tick()
        except Exception:
            logger.exception("watchdog tick failed")


def openapi_schema() -> dict[str, Any]:
    """The contract snapshot in docs/service/openapi.json; independent of the lerobot release."""
    return create_app(Path("unused")).openapi()
