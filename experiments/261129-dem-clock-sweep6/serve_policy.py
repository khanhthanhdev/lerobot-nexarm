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
METADATA = {"action_space": "joint_position", "speed_conditioned": USES_SPEED}
TRACE, TIMING = os.environ.get("TRACE"), os.environ.get("TIMING")
print(f"{config.type} speed={USES_SPEED}", flush=True)


def image(a: np.ndarray) -> torch.Tensor:
    """HWC uint8 frame to a 1xCxHxW float tensor in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float().div(255.0).unsqueeze(0)


def infer(req: dict) -> dict:
    """Run one observation request through the policy and return the first `n_actions` actions."""
    state = np.concatenate([req["observation/joint_position"], req["observation/gripper_position"]]).astype(
        np.float32
    )
    ext = np.asarray(req["observation/exterior_image_1_left"])
    obs = {
        "observation.images.exterior": image(ext[-1] if ext.ndim == 4 else ext),
        "observation.images.wrist": image(req["observation/wrist_image_left"]),
        "observation.state": torch.from_numpy(state).unsqueeze(0),
        "task": [str(req.get("prompt", ""))],
    }
    if USES_SPEED:
        v = (abs(float(req["belt_speed"])) - 0.25) / 0.15
        obs["observation.environment_state"] = torch.tensor([[v]], dtype=torch.float32)
    start = time.perf_counter()
    with torch.inference_mode():
        actions = post(policy.predict_action_chunk(pre(obs))[:, :n_actions])
    torch.cuda.synchronize()
    elapsed = 1000 * (time.perf_counter() - start)
    out = actions.squeeze(0).float().cpu().numpy()
    if TRACE:
        with open(TRACE, "a") as f:
            f.write(" ".join(f"{g:.3f}" for g in out[:, -1]) + "\n")
    if TIMING:
        with open(TIMING, "a") as f:
            f.write(f"{elapsed:.2f}\n")
    return {"actions": out}


async def handler(conn) -> None:
    """Send the metadata, then answer each request on the connection."""
    await conn.send(packb(METADATA))
    async for message in conn:
        try:
            await conn.send(packb(infer(unpackb(message))))
        except Exception as e:  # the client raises on a str reply, so the error reaches the eval log
            await conn.send(f"{type(e).__name__}: {e}")
            raise


async def main() -> None:
    """Serve the policy on every interface (the eval client runs on another host)."""
    async with ws_server.serve(handler, "0.0.0.0", port, compression=None, max_size=None) as server:  # nosec B104
        print(f"serving {ckpt} on :{port}", flush=True)
        await server.serve_forever()


asyncio.run(main())
