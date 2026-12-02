"""Phase 0 of plans/261122-0834-mgm-onestep-head: does `bspline_mode=mgm` cover two action modes?

The observation is constant, and every action window ramps to +0.8 or to -0.8 with probability 1/2 (plus
noise 0.02). A regressor of the mean should predict about 0, and a generator should cover both modes.
Normalized tensors go straight into the policy (no processors).

One invocation trains one `mgm` setting (or `--mode onestep`) and writes a JSON with the mode coverage
every `--eval-every` steps. `--update joint` is `BsplinePolicy.forward` with one optimizer (what
`lerobot-train` does); `alternate` uses `MgmModel.losses` with one optimizer per network and
`--critic-steps` critic updates per generator update, each on its own batch (the MGM paper's loop).

    uv run python experiments/261122-mgm-toy-bimodal/toy.py --mode onestep --out onestep.json --save onestep.pt
    uv run python experiments/261122-mgm-toy-bimodal/toy.py --init onestep.pt --update alternate --out a.json
"""

import argparse
import copy
import json
import time

import torch
from lerobot_policy_bspline import BsplineConfig
from lerobot_policy_bspline.modeling_bspline import BsplinePolicy

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE

WINDOW, DIM, AMP, NOISE = 32, 2, 0.8, 0.02


def make_policy(mode: str, noise: float, device: str) -> BsplinePolicy:
    """A tiny B-spline policy over state and env-state inputs (no camera)."""
    config = BsplineConfig(
        input_features={
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(DIM,)),
            OBS_ENV_STATE: PolicyFeature(type=FeatureType.ENV, shape=(DIM,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(DIM,))},
        down_dims=(32, 64),
        diffusion_step_embed_dim=16,
        bspline_window=WINDOW,
        bspline_mode=mode,
        mgm_noise=noise,
        n_action_steps=8,
        device=device,
    )
    return BsplinePolicy(config).to(device)


def batch_of(size: int, device: str) -> dict[str, torch.Tensor]:
    """Constant observations and bimodal action windows (each one ramps to +AMP or to -AMP)."""
    sign = torch.where(torch.rand(size, device=device) < 0.5, 1.0, -1.0)
    ramp = torch.linspace(0, 1, WINDOW, device=device)
    actions = AMP * sign[:, None, None] * ramp[None, :, None].expand(size, WINDOW, DIM)
    zeros = torch.zeros(size, 2, DIM, device=device)
    return {
        OBS_STATE: zeros,
        OBS_ENV_STATE: zeros.clone(),
        ACTION: actions + NOISE * torch.randn_like(actions),
        "action_is_pad": torch.zeros(size, WINDOW, dtype=torch.bool, device=device),
    }


@torch.no_grad()
def end_values(policy: BsplinePolicy, n: int, device: str) -> torch.Tensor:
    """Value of action dim 0 at the window's last frame, for `n` samples."""
    obs = {k: v for k, v in batch_of(n, device).items() if k in (OBS_STATE, OBS_ENV_STATE)}
    model = policy.diffusion
    cond = policy._global_cond(obs)
    ctrl = model.sample(cond) if policy.config.bspline_mode == "mgm" else model.onestep(cond)
    return torch.einsum("n,bnd->bd", model.fine_basis[-1], ctrl)[:, 0]


def summary(values: torch.Tensor) -> dict:
    """Mode coverage of the end values: fractions near each mode and near the mean 0."""
    values = values.float().cpu()
    return {
        "frac_plus": float((values > AMP / 2).float().mean()),
        "frac_minus": float((values < -AMP / 2).float().mean()),
        "frac_near_zero": float((values.abs() < AMP / 4).float().mean()),
        "mean": float(values.mean()),
        "std": float(values.std()),
    }


def passes(s: dict) -> bool:
    """The plan's phase 0 pass rule: each mode 50 +- 10 %, under 5 % near 0."""
    return 0.4 <= s["frac_plus"] <= 0.6 and 0.4 <= s["frac_minus"] <= 0.6 and s["frac_near_zero"] < 0.05


def main() -> None:
    """Train one setting and write its coverage curve."""
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="mgm", choices=["mgm", "onestep"])
    p.add_argument("--init", default=None, help="onestep state dict for G and the critic (decision 7)")
    p.add_argument("--save", default=None, help="write the trained state dict here")
    p.add_argument("--update", default="joint", choices=["joint", "alternate"])
    p.add_argument("--critic-steps", type=int, default=1)
    p.add_argument("--critic-lr-scale", type=float, default=1.0)
    p.add_argument("--ema", type=float, default=0.0, help="generator EMA decay for evaluation, 0 = off")
    p.add_argument("--steps", type=int, default=3000, help="generator updates")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--noise", type=float, default=0.01)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    dev = args.device

    torch.manual_seed(args.seed)
    policy = make_policy(args.mode, args.noise, dev)
    if args.init:
        missing, unexpected = policy.load_state_dict(
            torch.load(args.init, map_location=dev, weights_only=True), strict=False
        )
        assert not unexpected and all(k.startswith("diffusion.critic.") for k in missing)
        policy.diffusion.critic.load_state_dict(policy.diffusion.unet.state_dict())
    model = policy.diffusion
    critic_params = list(model.critic.parameters()) if args.mode == "mgm" else []
    critic_ids = {id(q) for q in critic_params}
    gen_params = [q for q in policy.parameters() if id(q) not in critic_ids]
    if args.update == "joint":
        groups = [{"params": gen_params}]
        if critic_params:
            groups.append({"params": critic_params, "lr": args.lr * args.critic_lr_scale})
        opts = {"joint": torch.optim.Adam(groups, lr=args.lr)}
    else:
        opts = {
            "gen": torch.optim.Adam(gen_params, lr=args.lr),
            "critic": torch.optim.Adam(critic_params, lr=args.lr * args.critic_lr_scale),
        }
    ema_unet = copy.deepcopy(model.unet) if args.ema > 0 else None

    def evaluate(step: int, last: dict) -> dict:
        policy.eval()
        if ema_unet is not None:
            live, model.unet = model.unet, ema_unet
        s = {"step": step, **summary(end_values(policy, 2000, dev)), **last}
        if ema_unet is not None:
            model.unet = live
        policy.train()
        return s

    curve, last, t0 = [], {}, time.time()
    policy.train()
    for step in range(args.steps):
        if args.update == "joint":
            loss, out = policy.forward(batch_of(args.batch, dev))
            opts["joint"].zero_grad()
            loss.backward()
            opts["joint"].step()
            last = out or {"loss": float(loss.detach())}
        else:
            for _ in range(args.critic_steps):
                critic_loss, _ = model.losses(batch_of(args.batch, dev))
                opts["critic"].zero_grad()
                critic_loss.backward()
                opts["critic"].step()
            _, gen_loss = model.losses(batch_of(args.batch, dev))
            opts["gen"].zero_grad()
            gen_loss.backward()
            opts["gen"].step()
            last = {"critic_loss": float(critic_loss.detach()), "gen_loss": float(gen_loss.detach())}
        if ema_unet is not None:
            with torch.no_grad():
                for e, q in zip(ema_unet.parameters(), model.unet.parameters(), strict=True):
                    e.lerp_(q, 1 - args.ema)
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            curve.append(evaluate(step + 1, last))
            print(json.dumps(curve[-1]), flush=True)

    tail = curve[-max(len(curve) // 5, 1) :]  # last fifth of the evals: a stable pass, not a lucky snapshot
    result = {
        "args": vars(args),
        "seconds": time.time() - t0,
        "final": curve[-1],
        "pass_final": passes(curve[-1]),
        "pass_tail": all(passes(s) for s in tail),
        "curve": curve,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    if args.save:
        torch.save(policy.state_dict(), args.save)


if __name__ == "__main__":
    main()
