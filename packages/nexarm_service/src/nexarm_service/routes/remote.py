# Copyright 2026 The NexArm authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); see the LICENSE file at the repo root.

"""``WS /api/v1/ws/remote``: the station end of remote teleoperation (see remote_teleop.py)."""

import asyncio
import contextlib
from typing import TYPE_CHECKING

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from nexarm_service import API_VERSION
from nexarm_service.session import SessionKind, SessionState

if TYPE_CHECKING:
    from nexarm_service.remote_teleop import HostingWorker

router = APIRouter()

STATE_PERIOD_S = 1 / 15


def _hosting_worker(ws: WebSocket) -> "HostingWorker | None":
    sessions = ws.app.state.sessions
    info = sessions.current()
    if info is None or info.kind != SessionKind.hosting or info.state != SessionState.running:
        return None
    from nexarm_service.remote_teleop import HostingWorker  # loaded: a hosting session is running

    worker = sessions.current_worker()
    return worker if isinstance(worker, HostingWorker) else None


async def _send_states(ws: WebSocket, host: "HostingWorker") -> None:
    while True:
        await asyncio.sleep(STATE_PERIOD_S)
        await ws.send_json({"type": "state", **host.snapshot()})


@router.websocket("/ws/remote")
async def remote_operator(ws: WebSocket) -> None:
    host = _hosting_worker(ws)
    await ws.accept()
    if host is None:
        await ws.send_json({"type": "refused", "reason": "this engine is not hosting a station"})
        await ws.close(code=4409)
        return
    from lerobot_robot_nexarm.motors.nexarm import DEFAULT_FPS
    from nexarm_service.remote_teleop import JOINT_KEYS, ProtocolError, parse_action

    try:
        hello = await asyncio.wait_for(ws.receive_json(), timeout=10)
        if (
            not isinstance(hello, dict)
            or hello.get("type") != "hello"
            or hello.get("api_version") != API_VERSION
            or hello.get("joints") != JOINT_KEYS
        ):
            await ws.send_json(
                {"type": "refused", "reason": "incompatible operator (api version or joint set)"}
            )
            await ws.close(code=4400)
            return
    except (TimeoutError, WebSocketDisconnect, ValueError):
        with contextlib.suppress(Exception):
            await ws.close(code=4400)
        return
    operator, conn = str(hello.get("operator", "operator")), object()
    reason = host.try_attach(operator, conn)
    if reason is not None:
        await ws.send_json({"type": "refused", "reason": reason})
        await ws.close(code=4423)
        return
    sender: asyncio.Task | None = None
    try:
        await ws.send_json(
            {
                "type": "ready",
                "api_version": API_VERSION,
                "fps": host.fps or DEFAULT_FPS,
                "rate_cap_ticks_s": host.rate_cap,
                "rest": host.rest_action(),
            }
        )
        sender = asyncio.create_task(_send_states(ws, host))
        while True:
            message = await ws.receive_json()
            if not isinstance(message, dict):
                await ws.send_json({"type": "refused", "reason": "expected a JSON object frame"})
                await ws.close(code=4400)
                return
            kind = message.get("type")
            if kind == "action":
                try:
                    seq, ticks = parse_action(message)
                except ProtocolError as exc:
                    await ws.send_json({"type": "refused", "reason": str(exc)})
                    await ws.close(code=4400)
                    return
                host.on_action(seq, ticks, operator, conn)
            elif kind == "bye":
                return
    except (WebSocketDisconnect, RuntimeError, ValueError):
        pass
    finally:
        if sender is not None:
            sender.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await sender
        host.detach("operator disconnected", conn)
