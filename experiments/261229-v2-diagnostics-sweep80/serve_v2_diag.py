r"""Multi-worker websocket policy server for Clock-DEM v2 / DEM e0 diagnostic ablations.

Zero-retrain inference overrides via environment variables:
  CLOCK_OVERRIDE   = none | uniform | demo_mean   (disables learned clock & alpha when 'uniform')
  CLOCK_SCALE      = 1.0                          (scales uniform clock when CLOCK_OVERRIDE=uniform, e.g. 0.9183)
  INFERENCE_NOISE  = random | zero | fixed        (tests generative stochasticity vs deterministic regression)
  N_ACTIONS        = 8                            (open-loop actions per chunk; e.g. 16 for LAAS or stale N=16)
  SPEED_OVERRIDE   = <float m/s>                  (optional constant speed override)
  SPEED_OFFSET     = 0.0                          (additive speed error epsilon in m/s: token uses max(0, |v| + eps))

Usage:
    .venv/bin/python experiments/261229-v2-diagnostics-sweep80/serve_v2_diag.py CHECKPOINT PORT [N_ACTIONS]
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
n_actions = int(sys.argv[3]) if len(sys.argv) > 3 else int(os.environ.get("N_ACTIONS", "8"))
clock_override = os.environ.get("CLOCK_OVERRIDE", "none")
clock_scale = float(os.environ.get("CLOCK_SCALE", "1.0"))
inference_noise = os.environ.get("INFERENCE_NOISE", "random")
speed_override_env = os.environ.get("SPEED_OVERRIDE", "")
speed_override = float(speed_override_env) if speed_override_env else None
speed_offset = float(os.environ.get("SPEED_OFFSET", "0.0"))
device = os.environ.get("DEVICE", "cuda")

config = PreTrainedConfig.from_pretrained(ckpt)
policy = get_policy_class(config.type).from_pretrained(ckpt).to(device).eval()

# Apply zero-retrain inference overrides cleanly on BOTH config and head.
if hasattr(policy.config, "clock_override"):
    policy.config.clock_override = clock_override
if (
    hasattr(policy, "model")
    and hasattr(policy.model, "head")
    and hasattr(policy.model.head, "clock_override")
):
    head = policy.model.head
    head.clock_override = clock_override
    if clock_override == "uniform" and abs(clock_scale - 1.0) > 1e-6:
        _orig_predict_clock = head.predict_clock

        def _scaled_uniform_clock(cond: dict[str, Any]) -> torch.Tensor:
            return _orig_predict_clock(cond) * clock_scale

        head.predict_clock = _scaled_uniform_clock  # type: ignore[method-assign]
if hasattr(policy.config, "inference_noise"):
    policy.config.inference_noise = inference_noise

pre, post = make_pre_post_processors(
    policy_cfg=policy.config,
    pretrained_path=ckpt,
    preprocessor_overrides={"device_processor": {"device": device}},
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

USES_SPEED = "observation.environment_state" in policy.config.input_features and getattr(
    policy.config, "env_state_as_proprio", True
)
METADATA = {"action_space": "joint_position", "speed_conditioned": USES_SPEED}
TIMING = os.environ.get("TIMING")

print(
    f"v2_diag type={config.type} speed={USES_SPEED} n_actions={n_actions} "
    f"clock_override={clock_override} clock_scale={clock_scale} "
    f"inference_noise={inference_noise} speed_override={speed_override} speed_offset={speed_offset}",
    flush=True,
)


def image(a: np.ndarray) -> torch.Tensor:
    """Convert an HWC uint8 image array to a 1xCxHxW float tensor in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float().div(255.0).unsqueeze(0)


def infer(req: dict[str, Any]) -> dict[str, np.ndarray]:
    """Run one inference request with configured zero-retrain diagnostic overrides."""
    joint = np.asarray(req["observation/joint_position"], dtype=np.float32).reshape(-1)
    grip = np.asarray(req["observation/gripper_position"], dtype=np.float32).reshape(-1)
    state = np.concatenate([joint, grip]).astype(np.float32)
    prompt = str(req.get("prompt", ""))
    speed = speed_override if speed_override is not None else float(req.get("belt_speed", 0.0))

    ext = np.asarray(req["observation/exterior_image_1_left"])
    obs: dict[str, Any] = {
        "observation.images.exterior": image(ext[-1] if ext.ndim == 4 else ext),
        "observation.images.wrist": image(req["observation/wrist_image_left"]),
        "observation.state": torch.from_numpy(state).unsqueeze(0),
        "task": [prompt],
    }
    if USES_SPEED:
        v_mps = max(0.0, abs(speed) + speed_offset)
        v = (v_mps - 0.25) / 0.15
        obs["observation.environment_state"] = torch.tensor([[v]], dtype=torch.float32)

    start = time.perf_counter()
    with torch.inference_mode():
        actions = post(policy.predict_action_chunk(pre(obs))[:, :n_actions])
        out = actions.squeeze(0).float().cpu().numpy()
    if TIMING and device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = 1000.0 * (time.perf_counter() - start)
    if TIMING:
        with open(TIMING, "a") as f:
            f.write(f"{elapsed:.2f}\n")
    return {"actions": out}


async def handler(conn: Any) -> None:
    """Send server metadata and serve inference requests for one client connection."""
    await conn.send(packb(METADATA))
    async for message in conn:
        try:
            await conn.send(packb(infer(unpackb(message))))
        except Exception as e:
            await conn.send(f"{type(e).__name__}: {e}")
            raise


async def main() -> None:
    """Serve the policy over websockets on all interfaces."""
    async with ws_server.serve(handler, "0.0.0.0", port, compression=None, max_size=None):  # nosec B104
        print(f"serving {ckpt} on :{port}", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
