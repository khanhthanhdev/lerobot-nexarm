# Copyright 2026 The NexArm authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); see the LICENSE file at the repo root.

"""Hardware-zero policy: engine calibration files are identity.

Zero positions live in the servos (desktop Servo Advanced page for the follower, Synchronizer page
for the leader). The engine never applies a software ``homing_offset``; ``check`` only reports how far
the leader and follower are from each other at the vendor Home pose (every joint at 2048 ticks).
"""

from dataclasses import asdict
from pathlib import Path

from pydantic import BaseModel

from lerobot_robot_nexarm.calibration import (
    DEFAULT_TOLERANCE_TICKS,
    build_report as _build_report,
    identity_calibration,
    is_identity,
    nexarm_calibration_files,
    reset_non_identity_files,
)

__all__ = [
    "CalibrationReport",
    "DEFAULT_TOLERANCE_TICKS",
    "JointDelta",
    "build_report",
    "identity_calibration",
    "is_identity",
    "nexarm_calibration_files",
    "reset_non_identity_files",
]


class JointDelta(BaseModel):
    joint: str
    leader_raw: int
    leader_mapped: int
    follower: int
    delta: int
    ok: bool


class CalibrationReport(BaseModel):
    tolerance_ticks: int
    joints: list[JointDelta]
    ok: bool
    reset_files: list[str]
    hint: str


def build_report(
    leader_raw: list[int],
    follower: list[int],
    reset_files: list[Path],
    tolerance: int = DEFAULT_TOLERANCE_TICKS,
) -> CalibrationReport:
    report = _build_report(leader_raw, follower, reset_files, tolerance=tolerance)
    return CalibrationReport(
        tolerance_ticks=report.tolerance_ticks,
        joints=[JointDelta(**asdict(j)) for j in report.joints],
        ok=report.ok,
        reset_files=report.reset_files,
        hint=report.hint,
    )
