"""Serve a LeRobot checkpoint trained on sweep6 over openpi's websocket protocol for SWEEP-Bench's eval.

usage: serve_policy.py CHECKPOINT PORT [N_ACTIONS]
SWEEP-Bench's `scripts/eval.py --policy openpi --port PORT` then drives it unchanged. Each request gets a fresh
chunk (`predict_action_chunk`): {"actions": (N_ACTIONS, 8)}, 7 target joint positions and the gripper in [0, 1].
The client replans every 8 steps. If the policy reads `observation.environment_state`, the belt speed of the
request is encoded as in sweep_to_lerobot.py: (|v| - 0.25) / 0.15.

Environment variables: TRACE appends the gripper command of each chunk (one line per request), TIMING appends
the inference time in ms.
"""

import asyncio
import functools
import os
import sys
import time
from typing import Any

import msgpack
import numpy as np
import torch
import websockets.asyncio.server as ws_server

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.utils.import_utils import register_third_party_plugins


def pack_array(obj):
    """Encode numpy arrays and scalars for msgpack."""
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def unpack_array(obj):
    """Decode numpy arrays and scalars from msgpack."""
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


packb = functools.partial(msgpack.packb, default=pack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=unpack_array)

register_third_party_plugins()
ckpt, port = sys.argv[1], int(sys.argv[2])
n_actions = int(sys.argv[3]) if len(sys.argv) > 3 else 16
config = PreTrainedConfig.from_pretrained(ckpt)
policy = get_policy_class(config.type).from_pretrained(ckpt).to("cuda").eval()
pre, post = make_pre_post_processors(
    policy_cfg=policy.config,
    pretrained_path=ckpt,
    preprocessor_overrides={"device_processor": {"device": "cuda"}},
)
# The dataset always carries the speed column; DEM reads it only with `env_state_as_proprio`.
USES_SPEED = "observation.environment_state" in policy.config.input_features and getattr(
    policy.config, "env_state_as_proprio", True
)
USE_PHASE_LOCK = (
    bool(getattr(policy.config, "phase_servo", False)) and os.environ.get("PHASE_LOCK", "1") != "0"
)
if USE_PHASE_LOCK:
    if os.environ.get("LATENCY_STEPS"):
        policy.config.phase_servo_latency_steps = int(os.environ["LATENCY_STEPS"])
    if os.environ.get("REPLAN_ERR_THRESH"):
        thresh = float(os.environ["REPLAN_ERR_THRESH"])
        policy.config.phase_servo_replan_err_threshold = thresh
        if getattr(policy, "_phase_runtime", None) is not None:
            policy._phase_runtime.replan_err_threshold = thresh
    if os.environ.get("MAX_STEP_DELTA"):
        msd = float(os.environ["MAX_STEP_DELTA"])
        policy.config.phase_servo_max_step_delta = msd
        if getattr(policy, "_phase_runtime", None) is not None:
            policy._phase_runtime.max_step_delta = msd
    if os.environ.get("LATENCY_PREDISPATCH") is not None and os.environ.get("LATENCY_PREDISPATCH") != "":
        predisp = os.environ["LATENCY_PREDISPATCH"] == "1"
        policy.config.phase_servo_latency_predispatch = predisp
        if getattr(policy, "_phase_runtime", None) is not None:
            policy._phase_runtime.latency_predispatch = predisp
    if os.environ.get("MIN_STEPS") is not None and os.environ.get("MIN_STEPS") != "":
        min_steps = int(os.environ["MIN_STEPS"])
        policy.config.phase_servo_min_steps = min_steps
        if getattr(policy, "_phase_runtime", None) is not None:
            policy._phase_runtime.min_steps = min_steps
    if os.environ.get("REPLAN_PHASE_RATIO"):
        ratio = float(os.environ["REPLAN_PHASE_RATIO"])
        policy.config.phase_servo_replan_phase_ratio = ratio
        if getattr(policy, "_phase_runtime", None) is not None:
            policy._phase_runtime.replan_phase_ratio = ratio
METADATA = {"action_space": "joint_position", "speed_conditioned": USES_SPEED}
TRACE, TIMING = os.environ.get("TRACE"), os.environ.get("TIMING")
_EP_STATE: dict[str, Any] = {"prompt": None, "speed": None, "joint": None}
_LATENCIES_MS: list[float] = []
print(f"{config.type} speed={USES_SPEED} phase_lock={USE_PHASE_LOCK}", flush=True)


def _reset_phase_lock_episode() -> None:
    """Reset stateful phase-lock runtime and log summary stats for the completed episode."""
    runtime = getattr(policy, "_phase_runtime", None)
    if runtime is not None and runtime.stats.get("fast_calls", 0):
        fast = int(runtime.stats["fast_calls"])
        slow = int(runtime.stats["slow_calls"])
        avg_ms = sum(_LATENCIES_MS) / max(len(_LATENCIES_MS), 1)
        print(
            f"phase_lock episode done: fast={fast} slow={slow} ratio={slow / max(fast, 1):.3f} "
            f"adapt={runtime.stats['adaptive_replans']} phase={runtime.stats['phase_replans']} "
            f"cap={runtime.stats['cap_replans']} avg_ms={avg_ms:.2f}",
            flush=True,
        )
    _LATENCIES_MS.clear()
    _EP_STATE["prompt"] = None
    _EP_STATE["speed"] = None
    _EP_STATE["joint"] = None
    policy.reset()


def image(a: np.ndarray) -> torch.Tensor:
    """HWC uint8 frame to a 1xCxHxW float tensor in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float().div(255.0).unsqueeze(0)


def infer(req: dict) -> dict:
    """Run one observation request through the policy and return the first `n_actions` actions."""
    joint = np.asarray(req["observation/joint_position"], dtype=np.float32).reshape(-1)
    grip = np.asarray(req["observation/gripper_position"], dtype=np.float32).reshape(-1)
    state = np.concatenate([joint, grip]).astype(np.float32)
    prompt = str(req.get("prompt", ""))
    speed = float(req.get("belt_speed", 0.0))
    if USE_PHASE_LOCK:
        if _EP_STATE["joint"] is not None and (
            prompt != _EP_STATE["prompt"]
            or abs(speed - float(_EP_STATE["speed"])) > 1e-6
            or float(np.max(np.abs(joint - _EP_STATE["joint"]))) > 0.35
        ):
            _reset_phase_lock_episode()
        _EP_STATE["prompt"] = prompt
        _EP_STATE["speed"] = speed
        _EP_STATE["joint"] = joint.copy()

    ext = np.asarray(req["observation/exterior_image_1_left"])
    obs = {
        "observation.images.exterior": image(ext[-1] if ext.ndim == 4 else ext),
        "observation.images.wrist": image(req["observation/wrist_image_left"]),
        "observation.state": torch.from_numpy(state).unsqueeze(0),
        "task": [prompt],
    }
    if USES_SPEED:
        v = (abs(speed) - 0.25) / 0.15
        obs["observation.environment_state"] = torch.tensor([[v]], dtype=torch.float32)
    start = time.perf_counter()
    with torch.inference_mode():
        if USE_PHASE_LOCK:
            action = post(policy.select_action(pre(obs)))
            out = action.reshape(1, -1).float().cpu().numpy()
        else:
            actions = post(policy.predict_action_chunk(pre(obs))[:, :n_actions])
            out = actions.squeeze(0).float().cpu().numpy()
    torch.cuda.synchronize()
    elapsed = 1000 * (time.perf_counter() - start)
    if USE_PHASE_LOCK:
        _LATENCIES_MS.append(elapsed)
    if TRACE:
        with open(TRACE, "a") as f:
            f.write(" ".join(f"{g:.3f}" for g in out[:, -1]) + "\n")
    if TIMING:
        with open(TIMING, "a") as f:
            f.write(f"{elapsed:.2f}\n")
    return {"actions": out}


async def handler(conn) -> None:
    """Send the metadata, then answer each request on the connection."""
    if USE_PHASE_LOCK:
        _reset_phase_lock_episode()
    await conn.send(packb(METADATA))
    try:
        async for message in conn:
            try:
                await conn.send(packb(infer(unpackb(message))))
            except Exception as e:  # the client raises on a str reply, so the error reaches the eval log
                await conn.send(f"{type(e).__name__}: {e}")
                raise
    finally:
        if USE_PHASE_LOCK:
            _reset_phase_lock_episode()


async def main() -> None:
    """Serve the policy on every interface (the eval client runs on another host)."""
    async with ws_server.serve(handler, "0.0.0.0", port, compression=None, max_size=None) as server:  # nosec B104
        print(f"serving {ckpt} on :{port}", flush=True)
        await server.serve_forever()


asyncio.run(main())
