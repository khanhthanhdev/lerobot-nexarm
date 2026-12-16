"""Multi-worker websocket policy server sharing one GPU model with per-connection PhaseLock state.

Usage: serve_policy_multi.py CHECKPOINT PORT [N_ACTIONS]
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

torch.set_num_threads(1)


def pack_array(obj: Any) -> Any:
    """Encode numpy arrays and scalars for msgpack."""
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def unpack_array(obj: Any) -> Any:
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

# Cache encoded instruction tensors across inference requests (policy runs in eval/inference mode).
if hasattr(policy, "model") and hasattr(policy.model, "encode_language"):
    _orig_encode_language = policy.model.encode_language
    _lang_cache: dict[tuple[str, ...], tuple[torch.Tensor, torch.Tensor]] = {}

    def _cached_encode_language(instructions: list[str] | str) -> tuple[torch.Tensor, torch.Tensor]:
        key = (instructions,) if isinstance(instructions, str) else tuple(instructions)
        cached = _lang_cache.get(key)
        if cached is not None:
            return cached
        out = _orig_encode_language(instructions)
        if len(_lang_cache) >= 512:
            _lang_cache.clear()
        _lang_cache[key] = out
        return out

    policy.model.encode_language = _cached_encode_language  # type: ignore[method-assign]

# The dataset always carries the speed column; DEM reads it only with `env_state_as_proprio`.
USES_SPEED = "observation.environment_state" in policy.config.input_features and getattr(
    policy.config, "env_state_as_proprio", True
)
USE_PHASE_LOCK = (
    bool(getattr(policy.config, "phase_servo", False)) and os.environ.get("PHASE_LOCK", "1") != "0"
)
PhaseLockRuntime: type[Any] | None = None
if USE_PHASE_LOCK:
    from lerobot_policy_dem.phase_servo import PhaseLockRuntime as _PhaseLockRuntime

    PhaseLockRuntime = _PhaseLockRuntime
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
_pl_info = (
    f" lat={policy.config.phase_servo_latency_steps}"
    f" predisp={policy.config.phase_servo_latency_predispatch}"
    f" min_steps={policy.config.phase_servo_min_steps}"
    if USE_PHASE_LOCK
    else ""
)
print(f"{config.type} speed={USES_SPEED} phase_lock={USE_PHASE_LOCK} multi=True{_pl_info}", flush=True)


def _make_conn_state() -> dict[str, Any]:
    """Create isolated PhaseLock runtime and episode tracker for a single client connection."""
    runtime = None
    if USE_PHASE_LOCK:
        assert PhaseLockRuntime is not None and policy.phase_servo is not None
        cfg = policy.config
        runtime = PhaseLockRuntime(
            policy.phase_servo,
            replan_phase_ratio=cfg.phase_servo_replan_phase_ratio,
            replan_err_threshold=cfg.phase_servo_replan_err_threshold,
            min_steps=cfg.phase_servo_min_steps,
            max_steps=cfg.phase_servo_max_steps,
            max_step_delta=cfg.phase_servo_max_step_delta,
            latency_predispatch=cfg.phase_servo_latency_predispatch,
        )
    return {
        "runtime": runtime,
        "ep_state": {"prompt": None, "speed": None, "joint": None},
        "latencies_ms": [],
    }


def _reset_conn_state(conn_state: dict[str, Any]) -> None:
    """Log completed episode telemetry and reset this connection's stateful runtime."""
    runtime = conn_state["runtime"]
    latencies_ms: list[float] = conn_state["latencies_ms"]
    if runtime is not None and runtime.stats.get("fast_calls", 0):
        fast = int(runtime.stats["fast_calls"])
        slow = int(runtime.stats["slow_calls"])
        avg_ms = sum(latencies_ms) / max(len(latencies_ms), 1)
        print(
            f"phase_lock episode done: fast={fast} slow={slow} ratio={slow / max(fast, 1):.3f} "
            f"adapt={runtime.stats['adaptive_replans']} phase={runtime.stats['phase_replans']} "
            f"cap={runtime.stats['cap_replans']} avg_ms={avg_ms:.2f}",
            flush=True,
        )
    latencies_ms.clear()
    conn_state["ep_state"] = {"prompt": None, "speed": None, "joint": None}
    if runtime is not None:
        runtime.reset()


def image(a: np.ndarray) -> torch.Tensor:
    """HWC uint8 frame to a 1xCxHxW float tensor in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float().div(255.0).unsqueeze(0)


def infer(req: dict[str, Any], conn_state: dict[str, Any]) -> dict[str, np.ndarray]:
    """Run one observation request atomically using the caller's connection-scoped runtime."""
    joint = np.asarray(req["observation/joint_position"], dtype=np.float32).reshape(-1)
    grip = np.asarray(req["observation/gripper_position"], dtype=np.float32).reshape(-1)
    state = np.concatenate([joint, grip]).astype(np.float32)
    prompt = str(req.get("prompt", ""))
    speed = float(req.get("belt_speed", 0.0))
    if USE_PHASE_LOCK:
        ep_state = conn_state["ep_state"]
        if ep_state["joint"] is not None and (
            prompt != ep_state["prompt"]
            or abs(speed - float(ep_state["speed"])) > 1e-6
            or float(np.max(np.abs(joint - ep_state["joint"]))) > 0.35
        ):
            _reset_conn_state(conn_state)
            ep_state = conn_state["ep_state"]
        ep_state["prompt"] = prompt
        ep_state["speed"] = speed
        ep_state["joint"] = joint.copy()

    ext = np.asarray(req["observation/exterior_image_1_left"])
    obs: dict[str, Any] = {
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
            policy._phase_runtime = conn_state["runtime"]
            action = post(policy.select_action(pre(obs)))
            out = action.reshape(1, -1).float().cpu().numpy()
        else:
            actions = post(policy.predict_action_chunk(pre(obs))[:, :n_actions])
            out = actions.squeeze(0).float().cpu().numpy()
    if TIMING:
        torch.cuda.synchronize()
    elapsed = 1000.0 * (time.perf_counter() - start)
    if USE_PHASE_LOCK:
        conn_state["latencies_ms"].append(elapsed)
    if TRACE:
        with open(TRACE, "a") as f:
            f.write(" ".join(f"{g:.3f}" for g in out[:, -1]) + "\n")
    if TIMING:
        with open(TIMING, "a") as f:
            f.write(f"{elapsed:.2f}\n")
    return {"actions": out}


async def handler(conn: Any) -> None:
    """Send metadata, then serve requests for this worker connection."""
    conn_state = _make_conn_state()
    await conn.send(packb(METADATA))
    try:
        async for message in conn:
            try:
                await conn.send(packb(infer(unpackb(message), conn_state)))
            except Exception as e:
                await conn.send(f"{type(e).__name__}: {e}")
                raise
    finally:
        if USE_PHASE_LOCK:
            _reset_conn_state(conn_state)


async def main() -> None:
    """Serve the policy on every interface for local or remote eval workers."""
    async with ws_server.serve(handler, "0.0.0.0", port, compression=None, max_size=None) as server:  # nosec B104
        print(f"serving {ckpt} on :{port}", flush=True)
        await server.serve_forever()


asyncio.run(main())
