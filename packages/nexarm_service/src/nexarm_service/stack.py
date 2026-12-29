# Copyright 2026 The NexArm authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); see the LICENSE file at the repo root.

"""The slow half of the engine: the session workers, which import PyTorch, LeRobot and the robot plugins.

Reach it through ``loader.load_stack()`` only. An import of this module, or of a worker module, at the top
of anything ``app`` imports would make the desktop wait seconds for ``/health``.
"""

from lerobot.utils.import_utils import register_third_party_plugins
from lerobot_robot_nexarm.motors.nexarm import DEFAULT_FPS
from nexarm_service.calibration import build_report, reset_non_identity_files
from nexarm_service.coaching import CoachingWorker
from nexarm_service.record import RecordingWorker
from nexarm_service.remote_teleop import HostingWorker, RemoteOperatorWorker
from nexarm_service.replay import ReplayWorker
from nexarm_service.rollout import RolloutWorker
from nexarm_service.teleop import TeleopWorker

__all__ = [
    "DEFAULT_FPS",
    "CoachingWorker",
    "HostingWorker",
    "RecordingWorker",
    "RemoteOperatorWorker",
    "ReplayWorker",
    "RolloutWorker",
    "TeleopWorker",
    "build_report",
    "reset_non_identity_files",
]

# Policy checkpoints name their type (`bspline`, `dem`, ...); plugin types resolve only once imported.
register_third_party_plugins()
