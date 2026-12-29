r"""Multi-worker websocket policy server for Belt-ODE on SWEEP-Bench.

Supports both:
- `LIVE_ODE=1` (default): 20 Hz step-by-step parameter-free ODE execution (`BeltODERuntime`) that reads
  live `belt_speed` every step (ideal for `--live-belt-speed` / `--accel`) and replans on either
  `step >= n_action_steps` or `phi >= replan_phase`.
- `LIVE_ODE=0`: open-loop chunk execution (`predict_action_chunk[:, :N_ACTIONS]`).

Usage:
    PYTHONPATH=experiments/261228-belt-ode-sweep80/src \\
        .venv/bin/python experiments/261228-belt-ode-sweep80/serve_belt_ode.py CHECKPOINT PORT [N_ACTIONS]
"""

from __future__ import annotations

import asyncio
import functools
import os
import sys
import time
from pathlib import Path
from typing import Any

try:
    import msgpack
except ModuleNotFoundError:
    _sweep_site = (
        Path(os.environ.get("SWEEP", str(Path.home() / "liteva-sweep-bench/third_party/SWEEP-Bench")))
        / ".venv/lib"
    )
    for _sp in sorted(_sweep_site.glob("python*/site-packages")):
        if (_sp / "msgpack").is_dir():
            sys.path.append(str(_sp))
            break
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
n_actions = int(sys.argv[3]) if len(sys.argv) > 3 else 8
config = PreTrainedConfig.from_pretrained(ckpt)
policy = get_policy_class(config.type).from_pretrained(ckpt).to("cuda").eval()
pre, post = make_pre_post_processors(
    policy_cfg=policy.config,
    pretrained_path=ckpt,
    preprocessor_overrides={"device_processor": {"device": "cuda"}},
)

# Cache encoded instruction tensors across inference requests.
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

LIVE_ODE = os.environ.get("LIVE_ODE", "1") != "0"
if os.environ.get("REPLAN_PHASE"):
    policy.config.replan_phase = float(os.environ["REPLAN_PHASE"])
if os.environ.get("N_ACTION_STEPS"):
    policy.config.n_action_steps = int(os.environ["N_ACTION_STEPS"])
SPEED_OVERRIDE = os.environ.get("SPEED_OVERRIDE")

# Report speed_conditioned=True so SWEEP-Bench workers send `belt_speed` to the 20 Hz executor.
# The neural network itself remains strictly speed-blind.
METADATA = {"action_space": "joint_position", "speed_conditioned": True}
TIMING = os.environ.get("TIMING")
print(
    f"belt_ode live_ode={LIVE_ODE} n_action_steps={policy.config.n_action_steps} "
    f"replan_phase={policy.config.replan_phase} use_jacobian={policy.config.use_jacobian}",
    flush=True,
)


def _make_conn_state() -> dict[str, Any]:
    runtime = policy.make_runtime() if LIVE_ODE else None
    return {
        "runtime": runtime,
        "ep_state": {"prompt": None, "speed": None, "joint": None, "episode_id": None},
        "latencies_ms": [],
    }


def _reset_conn_state(conn_state: dict[str, Any]) -> None:
    runtime = conn_state["runtime"]
    latencies_ms: list[float] = conn_state["latencies_ms"]
    if runtime is not None and runtime.stats.get("fast_steps", 0):
        fast = int(runtime.stats["fast_steps"])
        slow = int(runtime.stats["slow_replans"])
        avg_ms = sum(latencies_ms) / max(len(latencies_ms), 1)
        print(
            f"belt_ode episode done: fast={fast} slow={slow} ratio={slow / max(fast, 1):.3f} "
            f"phase={runtime.stats['phase_replans']} cap={runtime.stats['cap_replans']} "
            f"avg_ms={avg_ms:.2f}",
            flush=True,
        )
    latencies_ms.clear()
    conn_state["ep_state"] = {"prompt": None, "speed": None, "joint": None, "episode_id": None}
    if runtime is not None:
        runtime.reset()


def image(a: np.ndarray) -> torch.Tensor:
    """HWC uint8 frame to a 1xCxHxW float tensor in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float().div(255.0).unsqueeze(0)


def infer(req: dict[str, Any], conn_state: dict[str, Any]) -> dict[str, np.ndarray]:
    """Run one inference request with connection-scoped 20 Hz Belt-ODE runtime."""
    joint = np.asarray(req["observation/joint_position"], dtype=np.float32).reshape(-1)
    grip = np.asarray(req["observation/gripper_position"], dtype=np.float32).reshape(-1)
    state = np.concatenate([joint, grip]).astype(np.float32)
    prompt = str(req.get("prompt", ""))
    speed = float(SPEED_OVERRIDE) if SPEED_OVERRIDE is not None else float(req.get("belt_speed", 0.0))

    if LIVE_ODE:
        ep_state = conn_state["ep_state"]
        episode_id = req.get("episode_id")
        if ep_state["joint"] is None:
            new_episode = False
        elif episode_id is not None:
            new_episode = episode_id != ep_state["episode_id"]
        else:
            new_episode = (
                prompt != ep_state["prompt"] or float(np.max(np.abs(joint - ep_state["joint"]))) > 0.35
            )
        if new_episode:
            _reset_conn_state(conn_state)
            ep_state = conn_state["ep_state"]
        ep_state["episode_id"] = episode_id
        ep_state["prompt"] = prompt
        ep_state["speed"] = speed
        ep_state["joint"] = joint.copy()

    ext = np.asarray(req["observation/exterior_image_1_left"])
    v_enc = (abs(speed) - policy.config.speed_offset) / policy.config.speed_scale
    obs: dict[str, Any] = {
        "observation.images.exterior": image(ext[-1] if ext.ndim == 4 else ext),
        "observation.images.wrist": image(req["observation/wrist_image_left"]),
        "observation.state": torch.from_numpy(state).unsqueeze(0),
        "observation.environment_state": torch.tensor([[v_enc]], dtype=torch.float32),
        "task": [prompt],
    }
    v_tensor = torch.tensor([speed], dtype=torch.float32, device="cuda")

    start = time.perf_counter()
    with torch.inference_mode():
        if LIVE_ODE:
            action = post(
                policy.select_action(pre(obs), belt_speed_mps=v_tensor, runtime=conn_state["runtime"])
            )
            out = action.reshape(1, -1).float().cpu().numpy()
        else:
            actions = post(policy.predict_action_chunk(pre(obs), belt_speed_mps=v_tensor)[:, :n_actions])
            out = actions.squeeze(0).float().cpu().numpy()
    if TIMING:
        torch.cuda.synchronize()
    elapsed = 1000.0 * (time.perf_counter() - start)
    if LIVE_ODE:
        conn_state["latencies_ms"].append(elapsed)
    if TIMING:
        with open(TIMING, "a") as f:
            f.write(f"{elapsed:.2f}\n")
    return {"actions": out}


async def handler(conn: Any) -> None:
    """Serve inference requests for one websocket connection with isolated runtime state."""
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
        if LIVE_ODE:
            _reset_conn_state(conn_state)


async def main() -> None:
    """Start the websocket server on the configured port."""
    async with ws_server.serve(handler, "0.0.0.0", port, compression=None, max_size=None):  # nosec B104
        print(f"serving {ckpt} on :{port}", flush=True)
        await asyncio.Future()


asyncio.run(main())
