# Copyright 2026 The NexArm authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); see the LICENSE file at the repo root.

"""Loads the slow half of the engine (``stack.py``) once, for whoever asks first.

The engine answers ``/health`` before PyTorch, LeRobot and the session workers are imported; a warm-up
thread imports them afterwards. Two threads that import overlapping packages can see each other's
half-imported modules, so the load runs under one lock: a request that needs any of those packages first
calls ``load_stack()``, which waits for a load already in progress or does the load itself. What the workers
import on use (``lerobot.rollout``) is not part of the load.
"""

import importlib
import logging
import threading
from types import ModuleType

logger = logging.getLogger(__name__)

# The two largest imports. The warm-up loads them on their own so that a shutdown can stop between them.
WARM_UP_MODULES = ("torch", "torchvision")

_lock = threading.Lock()
_error: str | None = None


class StackLoadError(RuntimeError):
    """The session workers cannot be imported; only a repaired installation and a restart help."""


def load_stack() -> ModuleType:
    """The imported ``nexarm_service.stack``; the robot, env and policy plugins are registered with it."""
    return _load("nexarm_service.stack")


def warm_up(stop: threading.Event) -> None:
    """``load_stack()`` ahead of the first request; gives up between imports once ``stop`` is set."""
    for name in (*WARM_UP_MODULES, "nexarm_service.stack"):
        if stop.is_set():
            return
        _load(name)


def _load(name: str) -> ModuleType:
    global _error
    with _lock:
        if _error is None:
            try:
                return importlib.import_module(name)
            except Exception as exc:
                logger.exception("could not load the session workers; no session can start")
                # Kept, not retried: importing a half-imported package again fails with a misleading error.
                _error = (
                    f"the session workers could not be loaded ({type(exc).__name__}: {exc}); "
                    "repair the installation and restart the engine"
                )
        raise StackLoadError(_error)
