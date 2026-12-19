"""Chunk-level SAC on a frozen DEM checkpoint for one SWEEP-Bench conveyor task (README.md).

    rl_sweep.py train --ckpt CKPT --task KitFill --mode residual --out DIR
    rl_sweep.py eval  --ckpt CKPT --task KitFill [--actor DIR/actor_best.pt] --out FILE.json

Offline best-of-N (no actor): roll out widened DEM candidates, fit an IQL critic on them, then pick the
critic's best of N candidates at each replan in the official eval.

    rl_sweep.py collect    --ckpt CKPT --task KitFill --out /abs/data.pt
    rl_sweep.py fit-critic --data /abs/data.pt --out /abs/critic.pt
    rl_sweep.py eval       --ckpt CKPT --task KitFill --critic /abs/critic.pt --n 16 --out FILE.json

One decision is one replan: DEM predicts a 16-step chunk and the first 8 steps run, as in SWEEP-Bench's
openpi adapter. The actor reads frozen DEM features (the head's instruction-and-state vector `g`, the
vision tokens mean-pooled per camera, and the z-scored state with the belt speed) and outputs y in
[-1, 1]^D:

- `noise`: the start noise of DEM's one-step MeanFlow sample, z = noise_scale * y (DSRL). DEM stays as is.
- `residual`: an offset added to the 8 executed actions, y * (joint_scale rad, gripper_scale), on top of
  DEM's chunk from `base_noise` (SRS's "refine" without the select step).

Reward 1 when the episode succeeds within the chunk, else 0; every episode end is terminal. The critic is
an ensemble with LayerNorm (RLPD); targets take the minimum of two random members. Runs in the
lerobot-nexarm-clock venv overlaid with ManiSkill (run.sh), from the SWEEP-Bench checkout.
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from sweep_bench.data.frame_builder import (
    SENSOR_COMPOSITE_LAYOUT,
    build_sensor_composite,
    resize_rgb_to_schema,
)
from sweep_bench.data.schemas import get_schema
from sweep_bench.evaluation import evaluate, make_env
from sweep_bench.policies.episode_speed import episode_belt_speed
from sweep_bench.policies.prompts import episode_prompt
from sweep_bench.tasks.conveyor_base.placements import resolve_background_pool
from sweep_bench.tasks.registry import build_randomization_config, get_task
from torch import Tensor, nn

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.utils.import_utils import register_third_party_plugins

SCHEMA = get_schema("droid_panda_v3")
ARM_LO = torch.tensor([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
ARM_HI = torch.tensor([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
PANDA_FINGER_MAX = 0.04
EXEC = 8  # actions executed per chunk, as SWEEP-Bench's openpi adapter (replan_every=8)
SCENE_KNOBS = ("texture", "lighting", "camera_jitter", "clutter")


# ---------------------------------------------------------------- observations and the frozen DEM


def dem_batch(obs: dict, prompts: list[str], speeds: Tensor) -> dict:
    """SWEEP-Bench observations of every env to the sweep80 dataset's keys, as the openpi adapter renders them."""
    sensors, qpos = obs["sensor_data"], obs["agent"]["qpos"].cpu()
    ext, wrist = [], []
    for i in range(qpos.shape[0]):
        raw = {
            uid: sensors[uid]["rgb"][i].cpu().numpy().astype(np.uint8)
            for row in SENSOR_COMPOSITE_LAYOUT
            for uid in row
        }
        ext.append(build_sensor_composite(raw, SCHEMA.image_height, SCHEMA.image_width))
        rgb = sensors["wrist_camera"]["rgb"][i].cpu().numpy().astype(np.uint8)
        wrist.append(resize_rgb_to_schema(rgb, SCHEMA.image_height, SCHEMA.image_width))

    def frames(a: list[np.ndarray]) -> Tensor:
        return torch.from_numpy(np.stack(a)).permute(0, 3, 1, 2).float().div(255.0)

    return {
        "observation.images.exterior": frames(ext),
        "observation.images.wrist": frames(wrist),
        "observation.state": torch.cat([qpos[:, :7], qpos[:, 7:8] / PANDA_FINGER_MAX], dim=1).float(),
        "observation.environment_state": ((speeds.float().cpu() - 0.25) / 0.15)[:, None],
        "task": prompts,
    }


class FrozenDEM:
    """A DEM checkpoint split into an observation encoder and a one-step decoder from a given start noise."""

    def __init__(self, ckpt: str, device: str) -> None:
        """Load the checkpoint and its pre- and post-processors on `device`."""
        config = PreTrainedConfig.from_pretrained(ckpt)
        self.policy = get_policy_class(config.type).from_pretrained(ckpt).to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=ckpt,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self.device = device
        self.chunk = self.policy.model.config.chunk
        self.action_dim = self.policy.model.config.action_dim

    @torch.no_grad()
    def encode(self, batch: dict) -> tuple[dict, Tensor]:
        """The head's conditioning dict and the feature vector `[B, F]` the actor and the critic read."""
        p = self.policy
        b = self.pre(dict(batch))
        states = p._states(b)
        vis = p._vision_tokens(b)
        with torch.autocast(self.device.split(":")[0], enabled=False):
            if hasattr(p, "_prepare_cond"):  # the lerobot-nexarm-clock plugin that trained e0
                cond = p._prepare_cond(b, states, vis, use_recorded_history=False)
            else:
                cond = p._cond(b, states, vis)
            g = p.model.head.global_cond(cond)
        cams = len(p.config.ordered_camera_keys)
        pooled = vis.float().view(vis.shape[0], cams, -1, vis.shape[-1]).mean(2).flatten(1)
        return cond, torch.cat([g.float(), pooled, states.float()], dim=1)

    @torch.no_grad()
    def decode(self, cond: dict, z: Tensor) -> Tensor:
        """Raw chunks `[B, chunk, 8]` (7 joint targets in rad, gripper in [0, 1]) from start noise `z`."""
        model = self.policy.model
        with torch.autocast(self.device.split(":")[0], enabled=False):
            x = model.objective.sample(
                model.head,
                cond,
                self.chunk,
                self.action_dim,
                nfe=self.policy.config.num_inference_steps,
                z0=z,
            )
        return self.post(model.action_norm.unnormalize(x.float())).to(self.device).float()


class ActionMap:
    """Turns the actor's y in [-1, 1]^D into the env actions of the next EXEC steps."""

    def __init__(self, args: argparse.Namespace, base: FrozenDEM) -> None:
        """Read the arm (`mode`) and its scales from the command line."""
        self.mode, self.base = args.mode, base
        self.noise_scale, self.base_noise = args.noise_scale, args.base_noise
        scale = [args.joint_scale] * 7 + [args.gripper_scale]
        self.res_scale = torch.tensor(scale, device=base.device)
        self.dim = base.chunk * base.action_dim if self.mode == "noise" else EXEC * base.action_dim

    def __call__(self, cond: dict, y: Tensor) -> Tensor:
        """Env actions `[B, EXEC, 8]`: joint targets clipped to the Panda's limits, gripper in [-1, 1]."""
        n, dev = y.shape[0], y.device
        shape = (n, self.base.chunk, self.base.action_dim)
        if self.mode == "noise":
            chunk = self.base.decode(cond, self.noise_scale * y.view(shape))[:, :EXEC]
        else:
            z = (
                torch.zeros(shape, device=dev)
                if self.base_noise == "zero"
                else torch.randn(shape, device=dev)
            )
            chunk = self.base.decode(cond, z)[:, :EXEC] + y.view(n, EXEC, -1) * self.res_scale
        return to_env(chunk)


def to_env(chunk: Tensor) -> Tensor:
    """Raw DEM actions `[..., 8]` to env actions: joints clipped to the Panda's limits, gripper [0, 1] to [-1, 1]."""
    dev = chunk.device
    arm = torch.maximum(torch.minimum(chunk[..., :7], ARM_HI.to(dev)), ARM_LO.to(dev))
    grip = (2 * chunk[..., 7:] - 1).clamp(-1, 1)
    return torch.cat([arm, grip], dim=-1)


def repeat_cond(cond: Any, n: int) -> Any:
    """Repeat every batch entry of DEM's conditioning `n` times (b0, b0, ..., b1, ...)."""
    if isinstance(cond, Tensor):
        return cond.repeat_interleave(n, dim=0)
    if isinstance(cond, dict):
        return {k: repeat_cond(v, n) for k, v in cond.items()}
    if isinstance(cond, tuple | list):
        return type(cond)(repeat_cond(v, n) for v in cond)
    return cond


class Proposal:
    """Candidate chunks around DEM for best-of-N and for `collect`.

    A candidate decodes DEM's start noise scaled by `cand_noise` and, with probability `cand_res_prob`,
    adds a constant offset of up to (joint_scale, gripper_scale) over the chunk. `e0`'s chunks barely
    move with N(0, I) noise, so plain best-of-N would choose among near-copies. A `base` candidate is
    DEM's own sample (noise N(0, I), no offset).
    """

    def __init__(self, args: argparse.Namespace, base: FrozenDEM) -> None:
        """Read the candidate spread from the command line."""
        self.base, self.sigma, self.res_prob = base, args.cand_noise, args.cand_res_prob
        scale = [args.joint_scale] * 7 + [args.gripper_scale]
        self.scale = torch.tensor(scale, device=base.device)

    @torch.no_grad()
    def __call__(self, cond: dict, batch: int, n: int, base_prob: float, base_first: bool) -> Tensor:
        """Env actions `[batch, n, EXEC, 8]`; each candidate is a base one with probability `base_prob`."""
        dev, chunk, adim = self.base.device, self.base.chunk, self.base.action_dim
        is_base = torch.rand(batch, n, device=dev) < base_prob
        if base_first:
            is_base[:, 0] = True
        sigma = torch.where(is_base, 1.0, self.sigma).view(batch * n, 1, 1)
        z = torch.randn(batch * n, chunk, adim, device=dev) * sigma
        raw = self.base.decode(repeat_cond(cond, n), z)[:, :EXEC].view(batch, n, EXEC, adim)
        shift = (torch.rand(batch, n, 1, adim, device=dev) * 2 - 1) * self.scale
        use = (~is_base & (torch.rand(batch, n, device=dev) < self.res_prob)).view(batch, n, 1, 1)
        return to_env(raw + shift * use)


class ChunkCritic(nn.Module):
    """IQL critic on (DEM features, executed chunk): two Q networks and one V network."""

    def __init__(self, feat: int, hidden: int) -> None:
        """Q reads the features and the 8 x 8 executed actions; V reads the features."""
        super().__init__()
        self.q = Critics(feat, EXEC * 8, hidden, 2)
        self.v = mlp(feat, 1, hidden, 2)

    def score(self, f: Tensor, actions: Tensor) -> Tensor:
        """min-Q of candidates `actions` `[B, n, EXEC, 8]` for features `[B, F]`, as `[B, n]`."""
        batch, n = actions.shape[:2]
        q = self.q(f.repeat_interleave(n, dim=0), actions.reshape(batch * n, -1))
        return q.min(0).values.view(batch, n)


# ---------------------------------------------------------------- SAC


def mlp(inp: int, out: int, hidden: int, layers: int) -> nn.Sequential:
    """`layers` hidden layers of Linear, LayerNorm and ReLU, then a linear output."""
    mods: list[nn.Module] = []
    for i in range(layers):
        mods += [nn.Linear(inp if i == 0 else hidden, hidden), nn.LayerNorm(hidden), nn.ReLU()]
    return nn.Sequential(*mods, nn.Linear(hidden, out))


class Actor(nn.Module):
    """Tanh-Gaussian actor whose mean starts at 0 (the base policy) with standard deviation `init_std`."""

    def __init__(self, feat: int, dim: int, hidden: int, init_std: float) -> None:
        """Zero the output layer's weights so the mean and the standard deviation start the same everywhere."""
        super().__init__()
        self.net = mlp(feat, 2 * dim, hidden, 2)
        last = self.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        with torch.no_grad():
            last.bias[dim:] = math.log(init_std)

    def forward(self, f: Tensor, deterministic: bool = False) -> tuple[Tensor, Tensor]:
        """A sample y in (-1, 1)^D and its log-probability, or tanh(mean) and zeros when deterministic."""
        mean, log_std = self.net(f).chunk(2, dim=-1)
        if deterministic:
            return torch.tanh(mean), torch.zeros(f.shape[0], device=f.device)
        std = log_std.clamp(-6.0, 1.0).exp()
        u = mean + std * torch.randn_like(mean)
        y = torch.tanh(u)
        logp = (-0.5 * ((u - mean) / std) ** 2 - std.log() - 0.5 * math.log(2 * math.pi)).sum(-1)
        return y, logp - torch.log1p(-y.pow(2) + 1e-6).sum(-1)


class Critics(nn.Module):
    """An ensemble of `n` Q networks on the features and the actor's output y."""

    def __init__(self, feat: int, dim: int, hidden: int, n: int) -> None:
        """Build `n` independent MLPs."""
        super().__init__()
        self.qs = nn.ModuleList(mlp(feat + dim, 1, hidden, 2) for _ in range(n))

    def forward(self, f: Tensor, y: Tensor) -> Tensor:
        """Q values `[n, B]`."""
        x = torch.cat([f, y], dim=-1)
        return torch.stack([q(x).squeeze(-1) for q in self.qs])  # [n, B]


class Replay:
    """Ring buffer of decisions on the GPU; features are stored in fp16."""

    def __init__(self, cap: int, feat: int, dim: int, device: str) -> None:
        """Allocate `cap` transitions."""
        self.f = torch.zeros(cap, feat, device=device, dtype=torch.float16)
        self.f2 = torch.zeros_like(self.f)
        self.y = torch.zeros(cap, dim, device=device)
        self.r = torch.zeros(cap, device=device)
        self.d = torch.zeros(cap, device=device)
        self.cap, self.n, self.i = cap, 0, 0

    def add(self, f: Tensor, y: Tensor, r: Tensor, f2: Tensor, d: Tensor) -> None:
        """Append one decision of every env, overwriting the oldest when full."""
        idx = (self.i + torch.arange(f.shape[0], device=f.device)) % self.cap
        self.f[idx], self.y[idx], self.r[idx], self.f2[idx], self.d[idx] = f.half(), y, r, f2.half(), d
        self.i = (self.i + f.shape[0]) % self.cap
        self.n = min(self.n + f.shape[0], self.cap)

    def sample(self, b: int) -> tuple[Tensor, ...]:
        """`b` uniform transitions (f, y, r, f2, done)."""
        idx = torch.randint(0, self.n, (b,), device=self.f.device)
        return self.f[idx].float(), self.y[idx], self.r[idx], self.f2[idx].float(), self.d[idx]


class SAC:
    """Soft actor-critic with a critic ensemble and a learned entropy temperature."""

    def __init__(self, feat: int, dim: int, args: argparse.Namespace, device: str) -> None:
        """Build the actor, the critics with their target copy, and the optimizers."""
        self.actor = Actor(feat, dim, args.hidden, args.init_std).to(device)
        self.critic = Critics(feat, dim, args.hidden, args.critics).to(device)
        self.target = Critics(feat, dim, args.hidden, args.critics).to(device)
        self.target.load_state_dict(self.critic.state_dict())
        self.log_alpha = torch.tensor(math.log(args.init_alpha), device=device, requires_grad=True)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=args.actor_lr)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=args.critic_lr)
        self.opt_t = torch.optim.Adam([self.log_alpha], lr=args.critic_lr)
        self.target_entropy = -args.target_entropy_scale * dim
        self.gamma, self.tau = args.gamma, args.tau

    def update(self, batch: tuple[Tensor, ...], update_actor: bool) -> dict[str, float]:
        """One critic step (target: the minimum of two random members) and optionally one actor step."""
        f, y, r, f2, d = batch
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            y2, logp2 = self.actor(f2)
            q2 = self.target(f2, y2)
            pick = torch.randperm(q2.shape[0], device=q2.device)[:2]
            target = r + self.gamma * (1 - d) * (q2[pick].min(0).values - alpha * logp2)
        q = self.critic(f, y)
        c_loss = F.mse_loss(q, target.expand_as(q))
        self.opt_c.zero_grad(set_to_none=True)
        c_loss.backward()
        self.opt_c.step()
        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.target.parameters(), strict=True):
                tp.lerp_(p, self.tau)
        logs = {"critic_loss": c_loss.item(), "q": q.mean().item()}
        if update_actor:
            yn, logp = self.actor(f)
            a_loss = (alpha * logp - self.critic(f, yn).mean(0)).mean()
            self.opt_a.zero_grad(set_to_none=True)
            a_loss.backward()
            self.opt_a.step()
            t_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
            self.opt_t.zero_grad(set_to_none=True)
            t_loss.backward()
            self.opt_t.step()
            logs |= {"actor_loss": a_loss.item(), "alpha": alpha.item(), "entropy": -logp.mean().item()}
        return logs


# ---------------------------------------------------------------- training


def make_train_env(task: str, num_envs: int):
    """`num_envs` parallel envs of `task` with the protocol's per-episode randomization.

    Speed 0.10-0.40 m/s, objects and poses on the table platform; without the background pool and the
    scene knobs, which rebuild the scene and need one env per process.
    """
    task_id = f"Conveyor{task}-v0"
    env_cls = get_task(task_id).env_cls
    rcfg = build_randomization_config(env_cls, True)
    for knob in SCENE_KNOBS:
        if hasattr(rcfg, knob):
            setattr(rcfg, knob, False)
    rcfg.speed_range = (0.10, 0.40)
    objects = tuple(s.id for s in env_cls.OBJECT_CATALOG) if env_cls.OBJECT_CATALOG else None
    return make_env(
        task_id,
        "panda_wristcam",
        num_envs,
        randomization=rcfg,
        objects=objects,
        fruits=env_cls.SUPPORTED_FRUITS or None,
        platform_style="table",
        early_fail=True,
    )


def env_prompts(env, n: int) -> list[str]:
    """Each env's instruction for its current episode (tasks with several prompts draw one per episode)."""
    u = env.unwrapped
    prompts = getattr(u, "episode_prompts", None)
    return [str(p) for p in prompts] if prompts is not None else [str(u.prompt)] * n


def observe(env, obs: dict, base: FrozenDEM) -> tuple[dict, Tensor]:
    """DEM's conditioning and features for every env's observation, with its true belt speed."""
    n = obs["agent"]["qpos"].shape[0]
    speeds = env.unwrapped._velocity_belts[0].velocity.abs()
    return base.encode(dem_batch(obs, env_prompts(env, n), speeds))


def run_chunk(env, act: Tensor) -> tuple[dict, Tensor, Tensor]:
    """Execute EXEC actions in every env; return the last obs, the success flags and the episode-end flags.

    An env whose episode ended keeps stepping until the chunk ends; the caller resets it.
    """
    n = act.shape[0]
    success = torch.zeros(n, dtype=torch.bool)
    ended = torch.zeros(n, dtype=torch.bool)
    for k in range(act.shape[1]):
        obs, _, term, trunc, info = env.step(act[:, k])
        done = (term | trunc).cpu() & ~ended
        success |= done & info["success"].cpu().bool()
        ended |= done
    return obs, success, ended


@torch.no_grad()
def evaluate_in_dist(env, base: FrozenDEM, amap: ActionMap, actor: Actor, seed: int) -> float:
    """One episode per env with the actor's mean action, from a fixed seed; returns the success rate."""
    n = env.unwrapped.num_envs
    obs, _ = env.reset(seed=seed)
    finished = torch.zeros(n, dtype=torch.bool)
    success = torch.zeros(n, dtype=torch.bool)
    while not finished.all():
        cond, f = observe(env, obs, base)
        y, _ = actor(f, deterministic=True)
        obs, ok, ended = run_chunk(env, amap(cond, y))
        success |= ok & ~finished
        finished |= ended
    return success.float().mean().item()


def train(args: argparse.Namespace) -> None:
    """Collect decisions with the stochastic actor, update SAC, and evaluate and save every `eval_every`."""
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    base = FrozenDEM(args.ckpt, args.device)
    amap = ActionMap(args, base)
    env = make_train_env(args.task, args.num_envs)
    obs, _ = env.reset(seed=args.seed)
    cond, f = observe(env, obs, base)
    sac = SAC(f.shape[1], amap.dim, args, args.device)
    replay = Replay(args.buffer, f.shape[1], amap.dim, args.device)
    log = (out / "log.jsonl").open("a")
    recent: list[float] = []
    best, episodes, chunks, t0 = -1.0, 0, 0, time.perf_counter()

    def do_eval() -> None:
        nonlocal best, obs, cond, f
        rate = sum(
            evaluate_in_dist(env, base, amap, sac.actor, args.eval_seed + i) for i in range(args.eval_rounds)
        )
        rate /= args.eval_rounds
        record = {"chunks": chunks, "env_steps": chunks * EXEC * args.num_envs, "eval_success": rate}
        print(json.dumps(record), flush=True)
        log.write(json.dumps(record) + "\n")
        log.flush()
        state = {"actor": sac.actor.state_dict(), "args": vars(args), "feat_dim": f.shape[1], "dim": amap.dim}
        torch.save(state, out / "actor_last.pt")
        if rate > best:
            best = rate
            torch.save(state, out / "actor_best.pt")
        obs, _ = env.reset(seed=args.seed + 1 + chunks)
        cond, f = observe(env, obs, base)

    do_eval()  # chunk 0: the actor's mean is 0, so this is the base policy
    while chunks < args.chunks:
        with torch.no_grad():
            y, _ = sac.actor(f)
        obs, success, ended = run_chunk(env, amap(cond, y))
        chunks += 1
        if ended.any():
            idx = ended.nonzero().squeeze(-1)
            obs, _ = env.reset(options={"env_idx": idx.to(env.unwrapped.device)})
            recent = (recent + success[ended].float().tolist())[-200:]
            episodes += len(idx)
        cond2, f2 = observe(env, obs, base)
        dev = args.device
        replay.add(f, y, success.float().to(dev), f2, ended.float().to(dev))
        cond, f = cond2, f2
        if replay.n >= args.learning_starts:
            for u in range(args.updates_per_chunk):
                logs = sac.update(replay.sample(args.batch_size), update_actor=u % args.actor_every == 0)
        if chunks % args.log_every == 0:
            record = {
                "chunks": chunks,
                "env_steps": chunks * EXEC * args.num_envs,
                "episodes": episodes,
                "train_success": float(np.mean(recent)) if recent else None,
                "sps": round(chunks * EXEC * args.num_envs / (time.perf_counter() - t0), 1),
                **(logs if replay.n >= args.learning_starts else {}),
            }
            print(json.dumps(record), flush=True)
            log.write(json.dumps(record) + "\n")
            log.flush()
        if chunks % args.eval_every == 0:
            do_eval()
    env.close()


# ---------------------------------------------------------------- offline: collect, fit-critic


@torch.no_grad()
def collect(args: argparse.Namespace) -> None:
    """Roll out DEM with candidates from `Proposal` in parallel envs and save the decisions.

    Each decision executes one candidate: DEM's own sample with probability `base_prob`, else a widened
    one, so the critic sees the candidates best-of-N will choose among. Saves `f, a, r, f2, done` and
    `ep_success` (whether the decision's episode succeeded) to `--out` (a .pt file).
    """
    if not args.out:
        raise SystemExit("collect needs --out /abs/path/data.pt")
    torch.manual_seed(args.seed)
    base = FrozenDEM(args.ckpt, args.device)
    prop = Proposal(args, base)
    env = make_train_env(args.task, args.num_envs)
    n = args.num_envs
    obs, _ = env.reset(seed=args.seed)
    cond, f = observe(env, obs, base)
    rows: dict[str, list[Tensor]] = {k: [] for k in ("f", "a", "r", "f2", "done", "ep_id")}
    ep_id = torch.arange(n)  # each env's running episode
    next_id, ep_success = n, {}  # finished episode id -> success
    steps, t0 = 0, time.perf_counter()
    while len(ep_success) < args.episodes:
        act = prop(cond, n, 1, args.base_prob, base_first=False)[:, 0]
        obs, success, ended = run_chunk(env, act)
        if ended.any():
            obs, _ = env.reset(options={"env_idx": ended.nonzero().squeeze(-1).to(env.unwrapped.device)})
        cond, f2 = observe(env, obs, base)
        rows["f"].append(f.half().cpu())
        rows["a"].append(act.reshape(n, -1).cpu())
        rows["r"].append(success.float())
        rows["f2"].append(f2.half().cpu())
        rows["done"].append(ended.float())
        rows["ep_id"].append(ep_id.clone())
        for i in ended.nonzero().squeeze(-1).tolist():
            ep_success[int(ep_id[i])] = bool(success[i])
            ep_id[i], next_id = next_id, next_id + 1
        f = f2
        steps += 1
        if steps % 50 == 0:
            rate = np.mean(list(ep_success.values())) if ep_success else float("nan")
            print(
                f"decisions {steps * n}, episodes {len(ep_success)}, success {rate:.3f}, "
                f"{time.perf_counter() - t0:.0f}s",
                flush=True,
            )
    env.close()
    data = {k: torch.cat(v) for k, v in rows.items()}
    keep = torch.tensor([int(i) in ep_success for i in data["ep_id"]])  # drop unfinished episodes
    data = {k: v[keep] for k, v in data.items()}
    data["ep_success"] = torch.tensor([float(ep_success[int(i)]) for i in data["ep_id"]])
    summary = {
        "episodes": len(ep_success),
        "success": float(np.mean(list(ep_success.values()))),
        "decisions": int(keep.sum()),
    }
    print(json.dumps(summary), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(data | {"args": vars(args), "summary": summary}, args.out)


def fit_critic(args: argparse.Namespace) -> None:
    """Fit a `ChunkCritic` with IQL (Kostrikov et al., 2021) on the decisions `collect` saved.

    V regresses min-Q of the target critic with an expectile loss; Q regresses r + gamma (1 - done) V(f2).
    Saves the critic with the candidate settings of the collection, which best-of-N reuses.
    """
    torch.manual_seed(args.seed)
    dev = args.device
    data = torch.load(args.data, map_location=dev, weights_only=True)
    f, a, r, f2, d = (data[k].float() for k in ("f", "a", "r", "f2", "done"))
    critic = ChunkCritic(f.shape[1], args.hidden).to(dev)
    target = ChunkCritic(f.shape[1], args.hidden).to(dev)
    target.load_state_dict(critic.state_dict())
    opt_q = torch.optim.Adam(critic.q.parameters(), lr=args.lr)
    opt_v = torch.optim.Adam(critic.v.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, f.shape[0], (args.batch_size,), device=dev)
        fb, ab, rb, f2b, db = f[idx], a[idx], r[idx], f2[idx], d[idx]
        with torch.no_grad():
            q_t = target.q(fb, ab).min(0).values
        diff = q_t - critic.v(fb).squeeze(-1)
        v_loss = (torch.abs(args.expectile - (diff < 0).float()) * diff.pow(2)).mean()
        opt_v.zero_grad(set_to_none=True)
        v_loss.backward()
        opt_v.step()
        with torch.no_grad():
            y = rb + args.gamma * (1 - db) * critic.v(f2b).squeeze(-1)
        q = critic.q(fb, ab)
        q_loss = F.mse_loss(q, y.expand_as(q))
        opt_q.zero_grad(set_to_none=True)
        q_loss.backward()
        opt_q.step()
        with torch.no_grad():
            for p, tp in zip(critic.parameters(), target.parameters(), strict=True):
                tp.lerp_(p, args.tau)
        if step % 1000 == 0 or step == args.steps:
            with torch.no_grad():
                v_all = torch.cat([critic.v(c).squeeze(-1) for c in f.split(4096)])
            ok = data["ep_success"].bool()
            log = {
                "step": step,
                "q_loss": round(q_loss.item(), 5),
                "v_loss": round(v_loss.item(), 5),
                "V_success_eps": round(v_all[ok].mean().item(), 3),
                "V_failed_eps": round(v_all[~ok].mean().item(), 3),
            }
            print(json.dumps(log), flush=True)
    proposal = {k: data["args"][k] for k in ("cand_noise", "cand_res_prob", "joint_scale", "gripper_scale")}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    state = {"critic": critic.state_dict(), "feat_dim": f.shape[1], "hidden": args.hidden}
    torch.save(state | {"proposal": proposal}, args.out)


# ---------------------------------------------------------------- official-protocol evaluation


class InProcessPolicy:
    """SWEEP-Bench Policy (one env) that replans every EXEC steps through the frozen DEM.

    The chunk comes from the actor (SAC), from best-of-N (the `critic`'s highest-scoring of `n` candidates,
    the first being DEM's own sample), or from DEM alone when both are None.
    """

    def __init__(
        self,
        base: FrozenDEM,
        amap: ActionMap,
        actor: Actor | None,
        critic: ChunkCritic | None = None,
        prop: Proposal | None = None,
        n: int = 1,
    ) -> None:
        """`actor=None` and `critic=None` run the base policy (y = 0)."""
        self.base, self.amap, self.actor = base, amap, actor
        self.critic, self.prop, self.n = critic, prop, n
        self.picks: list[int] = []  # best-of-N: index of the chosen candidate per decision (0 = DEM's)
        self.prompt, self.belt_speed = "", 0.0
        self.chunk: Tensor | None = None
        self.pos = EXEC

    def reset(self, env_idx: Tensor | None = None) -> None:
        """Drop the current chunk, so the next step replans."""
        self.chunk, self.pos = None, EXEC

    @torch.no_grad()
    def predict(self, obs: dict) -> Tensor:
        """The next action `[1, 8]`, replanning every EXEC steps."""
        if self.chunk is None or self.pos >= EXEC:
            cond, f = self.base.encode(dem_batch(obs, [self.prompt], torch.tensor([self.belt_speed])))
            if self.critic is not None and self.prop is not None:
                cands = self.prop(cond, 1, self.n, 0.0, base_first=True)
                best = int(self.critic.score(f.float(), cands)[0].argmax())
                self.picks.append(best)
                self.chunk = cands[:, best]
            else:
                if self.actor is None:
                    y = torch.zeros(1, self.amap.dim, device=f.device)
                else:
                    y, _ = self.actor(f, deterministic=True)
                self.chunk = self.amap(cond, y)
            self.pos = 0
        action = self.chunk[:, self.pos]
        self.pos += 1
        return action


def eval_official(args: argparse.Namespace) -> None:
    """SWEEP-Bench's protocol per speed (one env, background pool, seed), as `e0`'s eval_worker runs it."""
    base = FrozenDEM(args.ckpt, args.device)
    actor = None
    if args.actor:
        state = torch.load(args.actor, map_location=args.device, weights_only=True)
        for key in ("mode", "noise_scale", "base_noise", "joint_scale", "gripper_scale", "hidden"):
            setattr(args, key, state["args"][key])
        actor = Actor(state["feat_dim"], state["dim"], args.hidden, 1.0).to(args.device).eval()
        actor.load_state_dict(state["actor"])
    critic, prop = None, None
    if args.critic:
        state = torch.load(args.critic, map_location=args.device, weights_only=True)
        for key, value in state["proposal"].items():
            setattr(args, key, value)
        critic = ChunkCritic(state["feat_dim"], state["hidden"]).to(args.device).eval()
        critic.load_state_dict(state["critic"])
        prop = Proposal(args, base)
    amap = ActionMap(args, base)
    policy = InProcessPolicy(base, amap, actor, critic, prop, args.n)
    task_id = f"Conveyor{args.task}-v0"
    env_cls = get_task(task_id).env_cls
    pool = resolve_background_pool(args.background_pool)

    def on_episode_start(pol: InProcessPolicy, env) -> None:
        p = episode_prompt("openpi", env)
        pol.prompt = p if p is not None else str(getattr(env.unwrapped, "prompt", "") or "")
        pol.belt_speed = episode_belt_speed(env)

    results = {}
    for speed in args.speeds.split(","):
        rcfg = build_randomization_config(env_cls, True)
        rcfg.speed_range = (float(speed), float(speed))
        metrics = evaluate(
            policy,
            task_id=task_id,
            robot="panda_wristcam",
            num_envs=1,
            num_episodes=args.episodes,
            randomization=rcfg,
            fruits=env_cls.SUPPORTED_FRUITS or None,
            objects=tuple(s.id for s in env_cls.OBJECT_CATALOG) if env_cls.OBJECT_CATALOG else None,
            platform_style="table",
            background_pool=pool,
            on_episode_start=on_episode_start,
            seed=args.seed,
        )
        results[speed] = metrics["success_rate"]
        print(f"{args.task} {speed} m/s: {metrics['success_rate']:.3f}", flush=True)
    summary = {
        "task": args.task,
        "actor": args.actor,
        "critic": args.critic,
        "n": args.n if args.critic else 1,
        "per_speed": results,
        "mean": float(np.mean(list(results.values()))),
    }
    if policy.picks:
        summary["picked_non_base"] = float(np.mean([i != 0 for i in policy.picks]))
    print(json.dumps(summary), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2))


def main() -> None:
    """Parse the subcommand and its flags."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("train", "eval", "collect"):
        p = sub.add_parser(name)
        p.add_argument("--ckpt", required=True)
        p.add_argument("--task", required=True, help="SWEEP-Bench task name, e.g. KitFill")
        p.add_argument("--device", default="cuda")
        p.add_argument("--mode", choices=["noise", "residual"], default="residual")
        p.add_argument("--noise-scale", type=float, default=2.0, help="noise: |z| <= noise_scale")
        p.add_argument(
            "--base-noise", choices=["zero", "random"], default="zero", help="residual: DEM's start noise"
        )
        p.add_argument("--joint-scale", type=float, default=0.05, help="residual: largest joint offset (rad)")
        p.add_argument("--gripper-scale", type=float, default=0.5, help="residual: largest gripper offset")
        p.add_argument("--hidden", type=int, default=512)
        p.add_argument("--out", default="")
        p.add_argument("--seed", type=int, default=1000)
    t = sub.choices["train"]
    t.add_argument("--num-envs", type=int, default=16)
    t.add_argument(
        "--chunks", type=int, default=20000, help="vector decisions; env steps = chunks * 8 * num_envs"
    )
    t.add_argument("--buffer", type=int, default=300_000)
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--learning-starts", type=int, default=2000)
    t.add_argument("--updates-per-chunk", type=int, default=8)
    t.add_argument("--actor-every", type=int, default=2)
    t.add_argument("--critics", type=int, default=10)
    t.add_argument("--gamma", type=float, default=0.97)
    t.add_argument("--tau", type=float, default=0.005)
    t.add_argument("--actor-lr", type=float, default=1e-4)
    t.add_argument("--critic-lr", type=float, default=3e-4)
    t.add_argument("--init-std", type=float, default=0.3)
    t.add_argument("--init-alpha", type=float, default=0.01)
    t.add_argument("--target-entropy-scale", type=float, default=1.0)
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--eval-every", type=int, default=1000)
    t.add_argument("--eval-rounds", type=int, default=2, help="eval episodes = rounds * num_envs")
    t.add_argument("--eval-seed", type=int, default=777)
    e = sub.choices["eval"]
    e.add_argument("--actor", default="", help="actor_best.pt; omit to evaluate the base policy")
    e.add_argument(
        "--speeds", default="0.10,0.125,0.15,0.175,0.20,0.225,0.25,0.275,0.30,0.325,0.35,0.375,0.40"
    )
    e.add_argument("--episodes", type=int, default=20)
    e.add_argument("--background-pool", default="outputs/sweep/bg_rc_rcasa.json")
    e.add_argument("--critic", default="", help="critic.pt from fit-critic: run best-of-N")
    e.add_argument("--n", type=int, default=16, help="best-of-N: candidates per decision, DEM's own first")
    c = sub.choices["collect"]
    c.add_argument("--num-envs", type=int, default=16)
    c.add_argument("--episodes", type=int, default=400, help="finished episodes to keep")
    c.add_argument(
        "--base-prob", type=float, default=0.3, help="share of decisions that run DEM's own sample"
    )
    c.add_argument("--cand-noise", type=float, default=2.5, help="std of DEM's start noise for candidates")
    c.add_argument("--cand-res-prob", type=float, default=0.5, help="share of candidates with an offset")
    k = sub.add_parser("fit-critic")
    k.add_argument("--data", required=True, help="the .pt file collect wrote")
    k.add_argument("--out", required=True)
    k.add_argument("--device", default="cuda")
    k.add_argument("--seed", type=int, default=1000)
    k.add_argument("--steps", type=int, default=30000)
    k.add_argument("--batch-size", type=int, default=512)
    k.add_argument("--lr", type=float, default=3e-4)
    k.add_argument("--gamma", type=float, default=0.97)
    k.add_argument("--expectile", type=float, default=0.7)
    k.add_argument("--tau", type=float, default=0.005)
    k.add_argument("--hidden", type=int, default=512)
    args = parser.parse_args()
    register_third_party_plugins()
    commands = {"train": train, "eval": eval_official, "collect": collect, "fit-critic": fit_critic}
    commands[args.cmd](args)


if __name__ == "__main__":
    main()
