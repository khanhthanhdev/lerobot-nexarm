# Copyright 2026 The NexArm authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); see the LICENSE file at the repo root.

"""Response models of the calibration check, apart from ``calibration.py`` so the routes import no robot code."""

from pydantic import BaseModel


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
