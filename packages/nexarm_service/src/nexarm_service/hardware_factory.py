# Copyright 2026 The NexArm authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); see the LICENSE file at the repo root.

"""Builds the real NexArm leader, follower and raw buses from a robot profile.

Sessions and the calibration check get this object injected, so tests substitute fakes without
touching serial ports. The robot classes are imported on use because ``app`` imports this module; every
caller has been through ``loader.load_stack()`` by then.
"""

from typing import TYPE_CHECKING, Any

from nexarm_service.profiles import CameraProfile, RobotProfile

if TYPE_CHECKING:
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot_robot_nexarm.motors import NexArmMotorsBus
    from lerobot_robot_nexarm.nexarm_follower import NexArmFollowerConfig
    from lerobot_teleoperator_nexarm import NexArmLeaderConfig


def opencv_camera_config(cam: CameraProfile) -> "OpenCVCameraConfig":
    from lerobot.cameras.opencv import OpenCVCameraConfig

    source: int | str = int(cam.source) if cam.source.isdigit() else cam.source
    # A str source stays a str: Path() would collapse the "//" of a stream URL.
    return OpenCVCameraConfig(
        index_or_path=source,
        width=cam.width,
        height=cam.height,
        fps=cam.fps,
    )


def follower_config(profile: RobotProfile, with_cameras: bool = False) -> "NexArmFollowerConfig":
    from lerobot_robot_nexarm.nexarm_follower import NexArmFollowerConfig

    return NexArmFollowerConfig(
        id=profile.name,
        port=profile.follower_port,
        baudrate=profile.baudrate,
        # The session owns idle safety (lease + watchdog); the driver's auto-relax must not cut torque
        # mid-session, and rest return plus torque-off is done by the worker.
        idle_timeout_s=0.0,
        disable_torque_on_disconnect=False,
        cameras={k: opencv_camera_config(c) for k, c in profile.cameras.items()} if with_cameras else {},
    )


def leader_config(profile: RobotProfile) -> "NexArmLeaderConfig":
    from lerobot_teleoperator_nexarm import NexArmLeaderConfig

    if profile.leader_port is None:
        raise ValueError(f"profile {profile.name!r} has no leader_port")
    return NexArmLeaderConfig(id=profile.name, port=profile.leader_port, baudrate=profile.baudrate)


class Hardware:
    def make_follower(self, profile: RobotProfile, with_cameras: bool = False) -> Any:
        from lerobot_robot_nexarm.nexarm_follower import NexArmFollower

        return NexArmFollower(follower_config(profile, with_cameras))

    def make_leader(self, profile: RobotProfile) -> Any:
        from lerobot_teleoperator_nexarm import NexArmLeader

        return NexArmLeader(leader_config(profile))

    def make_bus(self, port: str, baudrate: int) -> "NexArmMotorsBus":
        from lerobot_robot_nexarm.motors import NexArmMotorsBus

        return NexArmMotorsBus(port=port, baudrate=baudrate)
