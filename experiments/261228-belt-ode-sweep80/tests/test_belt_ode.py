"""Comprehensive unit, kinematics, physics, and integration tests for `lerobot_policy_belt_ode`."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from lerobot_policy_belt_ode.configuration_belt_ode import BeltODEConfig
from lerobot_policy_belt_ode.head_belt_ode import BeltODEHead, BeltODEPlan, BeltODERuntime
from lerobot_policy_belt_ode.modeling_belt_ode import BeltODEPolicy
from lerobot_policy_belt_ode.panda_kinematics import panda_belt_pinv_column, panda_fk_and_jacobian

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE
from lerobot.utils.import_utils import register_third_party_plugins


def _panda_rest_q() -> torch.Tensor:
    return torch.tensor([0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4])


def _make_tiny_config(**overrides: object) -> BeltODEConfig:
    defaults: dict[str, object] = {
        "input_features": {
            "observation.images.exterior": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
            "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(8,)),
            OBS_ENV_STATE: PolicyFeature(type=FeatureType.ENV, shape=(1,)),
        },
        "output_features": {
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(8,)),
        },
        "camera_keys": ["observation.images.exterior", "observation.images.wrist"],
        "image_size": 64,
        "head_size": "small",
        "chunk_size": 16,
        "n_action_steps": 8,
        "device": "cpu",
        "vision_bf16_autocast": False,
        "context_bf16_autocast": False,
    }
    defaults.update(overrides)
    return BeltODEConfig(**defaults)


def _make_head(chunk: int = 16, action_dim: int = 8) -> BeltODEHead:
    return BeltODEHead(
        vis_dim=32,
        lang_dim=32,
        proprio_dim=8,
        action_dim=action_dim,
        chunk=chunk,
        dim=64,
        depth=2,
        heads=4,
        num_language_queries=2,
        curve_ctrl_points=12,
        rate_knots=8,
    )


def test_panda_jacobian_matches_finite_differences() -> None:
    """Analytical 6x7 geometric Jacobian matches central finite differences on FK."""
    torch.manual_seed(42)
    q = _panda_rest_q().unsqueeze(0).repeat(5, 1) + 0.35 * torch.randn(5, 7)
    q = q.double()
    pos, rot, jac = panda_fk_and_jacobian(q)
    assert pos.shape == (5, 3)
    assert rot.shape == (5, 3, 3)
    assert jac.shape == (5, 6, 7)

    eps = 1e-6
    j_num = torch.zeros_like(jac)
    for j in range(7):
        dq = torch.zeros_like(q)
        dq[:, j] = eps
        p_plus, r_plus, _ = panda_fk_and_jacobian(q + dq)
        p_minus, r_minus, _ = panda_fk_and_jacobian(q - dq)
        j_num[:, :3, j] = (p_plus - p_minus) / (2.0 * eps)
        # Skew-symmetric angular velocity matrix: (dR/dq) R^T
        d_rot = (r_plus - r_minus) / (2.0 * eps)
        skew = torch.bmm(d_rot, rot.transpose(1, 2))
        j_num[:, 3, j] = skew[:, 2, 1]
        j_num[:, 4, j] = skew[:, 0, 2]
        j_num[:, 5, j] = skew[:, 1, 0]

    max_err = (jac - j_num).abs().max().item()
    assert max_err < 1e-6, f"Analytical Jacobian differs from FD by {max_err:.3e}"


def test_panda_jacobian_tracks_32cm_belt_sweep_accurately() -> None:
    """RK2 midpoint analytical Jacobian integration tracks 16 cm (< 0.5 mm) and 32 cm (< 1 mm) off-axis."""
    q = _panda_rest_q().unsqueeze(0)  # [1, 7]
    p0, r0, _ = panda_fk_and_jacobian(q)

    # Integrate 16 steps at v = 0.40 m/s, dt = 0.05 s -> 16 cm at step 8, 32 cm at step 16.
    ds = 0.40 * 0.05  # 2 cm per step
    q_cur = q.clone()
    for step in range(1, 17):
        j1 = panda_belt_pinv_column(q_cur, axis=1, damping=0.02)
        jmid = panda_belt_pinv_column(q_cur + 0.5 * ds * j1, axis=1, damping=0.02)
        q_cur = q_cur + ds * jmid
        if step == 8:
            p8, _, _ = panda_fk_and_jacobian(q_cur)
            d8 = (p8 - p0)[0]
            assert abs(d8[1].item() - 0.16) < 0.002
            assert math.hypot(d8[0].item(), d8[2].item()) < 0.0005

    p1, r1, _ = panda_fk_and_jacobian(q_cur)
    delta = (p1 - p0)[0]
    y_err = abs(delta[1].item() - 0.32)
    xz_drift = math.hypot(delta[0].item(), delta[2].item())
    rot_err = (r1 - r0).abs().max().item()

    assert y_err < 0.003, f"Expected ~0.32 m Y motion, got {delta[1].item():.4f} m"
    assert xz_drift < 0.001, f"Expected < 1 mm X/Z drift over 32 cm sweep, got {xz_drift * 100:.3f} cm"
    assert rot_err < 0.005, f"Expected tiny orientation drift, got {rot_err:.4f}"


def test_network_is_strictly_speed_blind_while_executor_uses_speed() -> None:
    """Changing belt speed leaves the network's plan bitwise identical while modulating executed chunks."""
    torch.manual_seed(0)
    head = _make_head().eval()
    # Give sigma non-zero weight so belt tracking activates too.
    with torch.no_grad():
        head.rate_out.bias.view(8, 3)[:, 2] = 0.5

    cond = {
        "vis_tokens": torch.randn(2, 16, 32),
        "lang_tokens": torch.randn(2, 8, 32),
        "lang_mask": torch.ones(2, 8, dtype=torch.bool),
        "proprio": torch.randn(2, 8),
    }
    cond["_ctx"] = head.build_ctx(cond)
    cond["_g"] = head.global_cond(cond)

    plan_a = head.predict_plan(cond)
    plan_b = head.predict_plan(cond)
    assert torch.equal(plan_a.ctrl_arm, plan_b.ctrl_arm)
    assert torch.equal(plan_a.rho_r_knots, plan_b.rho_r_knots)
    assert torch.equal(plan_a.rho_b_knots, plan_b.rho_b_knots)
    assert torch.equal(plan_a.sigma_knots, plan_b.sigma_knots)

    mean_arm = _panda_rest_q()
    std_arm = torch.full((7,), 0.4)

    out_slow = head.rollout_plan(
        plan_a, torch.tensor([0.10, 0.10]), action_mean_arm=mean_arm, action_std_arm=std_arm
    )
    out_fast = head.rollout_plan(
        plan_a, torch.tensor([0.40, 0.40]), action_mean_arm=mean_arm, action_std_arm=std_arm
    )
    out_zero = head.rollout_plan(
        plan_a, torch.tensor([0.00, 0.00]), action_mean_arm=mean_arm, action_std_arm=std_arm
    )

    assert (out_fast["phi"][:, -1] > out_slow["phi"][:, -1]).all()
    assert (out_slow["phi"][:, -1] > out_zero["phi"][:, -1]).all()
    assert (out_zero["phi"][:, -1] > 0.0).all()  # robot-timed progress still advances at v = 0
    assert torch.allclose(out_zero["offset_raw"], torch.zeros_like(out_zero["offset_raw"]))
    assert (out_fast["offset_raw"][:, -1].norm(dim=-1) > out_slow["offset_raw"][:, -1].norm(dim=-1)).all()


def test_live_runtime_matches_batched_rollout_under_accel_and_phase_replan() -> None:
    """Online 20 Hz `BeltODERuntime` matches batched rollout under `--accel` and triggers phase replans."""
    torch.manual_seed(1)
    head = _make_head().eval()
    mean_arm = _panda_rest_q()
    std_arm = torch.full((7,), 0.4)

    # Constant synthetic plan with non-zero tracking and moderately fast belt rate.
    plan = BeltODEPlan(
        ctrl_arm=torch.randn(1, 12, 7) * 0.2,
        direct_knots=torch.linspace(-1.0, 1.0, 16).view(1, 16, 1),
        rho_r_knots=torch.full((1, 8), 0.5),
        rho_b_knots=torch.full((1, 8), 1.5),
        sigma_knots=torch.full((1, 8), 1.0),
    )

    # 1. Exact parity under accelerating belt speed v_k = 0.20 + 0.02 * k over 8 steps (before replan).
    v_seq = torch.tensor([[0.20 + 0.02 * k for k in range(8)]])
    batched = head.rollout_plan(plan, v_seq, action_mean_arm=mean_arm, action_std_arm=std_arm, horizon=8)[
        "actions"
    ]

    rt = BeltODERuntime(
        head,
        action_mean_arm=mean_arm,
        action_std_arm=std_arm,
        n_action_steps=8,
        replan_phase=0.95,
    )
    online_actions = []
    for k in range(8):
        v_k = v_seq[:, max(k - 1, 0)]
        online_actions.append(rt.step(v_k, lambda: plan))
    online = torch.stack(online_actions, dim=1)
    assert rt.stats["slow_replans"] == 1
    assert torch.allclose(online, batched, atol=1e-5), (online - batched).abs().max().item()

    # 2. High speed v = 0.40 with fast rate triggers phase replan BEFORE n_action_steps=12.
    fast_plan = BeltODEPlan(
        ctrl_arm=plan.ctrl_arm,
        direct_knots=plan.direct_knots,
        rho_r_knots=torch.full((1, 8), 1.2),
        rho_b_knots=torch.full((1, 8), 3.0),
        sigma_knots=torch.full((1, 8), 1.0),
    )
    rt_fast = BeltODERuntime(
        head,
        action_mean_arm=mean_arm,
        action_std_arm=std_arm,
        n_action_steps=12,
        replan_phase=0.80,
    )
    for _ in range(10):
        rt_fast.step(torch.tensor([0.40]), lambda: fast_plan)
    assert rt_fast.stats["phase_replans"] >= 1
    assert rt_fast.stats["slow_replans"] >= 2


def test_backward_gradients_reach_all_five_heads() -> None:
    """Pure MSE loss backpropagates clean finite gradients to curve, gripper, rho_r, rho_b, and sigma."""
    torch.manual_seed(7)
    head = _make_head().train()
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2)
    target = torch.randn(4, 16, 8)
    speeds = torch.tensor([0.10, 0.20, 0.30, 0.40])

    # Run 2 steps: step 0 wakes zero-initialized DiT `out` layer; step 1 exercises full dC/dphi -> rho_r, rho_b.
    for _ in range(2):
        opt.zero_grad()
        cond = {
            "vis_tokens": torch.randn(4, 16, 32),
            "lang_tokens": torch.randn(4, 8, 32),
            "lang_mask": torch.ones(4, 8, dtype=torch.bool),
            "proprio": torch.randn(4, 8),
        }
        cond["_ctx"] = head.build_ctx(cond)
        cond["_g"] = head.global_cond(cond)
        plan = head.predict_plan(cond)
        out = head.rollout_plan(
            plan,
            speeds,
            action_mean_arm=_panda_rest_q(),
            action_std_arm=torch.full((7,), 0.4),
        )
        loss = (out["actions"] - target).pow(2).mean() + torch.relu(out["phi"][:, -1] - 0.9).pow(2).mean()
        loss.backward()
        if _ == 0:
            opt.step()

    assert head.out.weight.grad is not None and torch.isfinite(head.out.weight.grad).all()
    assert head.out.weight.grad.abs().sum().item() > 0.0
    assert head.rate_out.bias.grad is not None and torch.isfinite(head.rate_out.bias.grad).all()
    rate_bias_grad = head.rate_out.bias.grad.view(8, 3)
    # All three rate/coupling channels (rho_r, rho_b, sigma) must get non-zero gradients!
    assert rate_bias_grad[:, 0].abs().sum().item() > 0.0, "rho_r received zero gradient"
    assert rate_bias_grad[:, 1].abs().sum().item() > 0.0, "rho_b received zero gradient"
    assert rate_bias_grad[:, 2].abs().sum().item() > 0.0, "sigma received zero gradient"


def test_plugin_discovery_processor_and_save_load_roundtrip(tmp_path: Path) -> None:
    """Plugin registers as `belt_ode`, keeps ENV identity, is speed-blind, and roundtrips checkpoints."""
    register_third_party_plugins()
    assert "belt_ode" in PreTrainedConfig.get_known_choices()
    assert get_policy_class("belt_ode") is BeltODEPolicy

    cfg = _make_tiny_config()
    stats = {
        OBS_STATE: {"mean": torch.zeros(8), "std": torch.ones(8)},
        OBS_ENV_STATE: {"mean": torch.tensor([0.123]), "std": torch.tensor([0.456])},
        ACTION: {
            "mean": torch.cat([_panda_rest_q(), torch.tensor([0.5])]),
            "std": torch.full((8,), 0.35),
        },
    }
    pre, post = make_pre_post_processors(cfg, dataset_stats=stats)

    # Verify ENV stays identity (NOT z-scored by preprocessor) while STATE/ACTION are normalized.
    raw_batch = {
        "observation.images.exterior": torch.rand(3, 64, 64),
        "observation.images.wrist": torch.rand(3, 64, 64),
        OBS_STATE: torch.ones(8),
        OBS_ENV_STATE: torch.tensor([1.0]),  # corresponds to v = 0.25 + 0.15 * 1.0 = 0.40 m/s
        "task": "pick up the apple",
    }
    proc = pre(raw_batch)
    assert torch.allclose(proc[OBS_ENV_STATE], torch.tensor([[1.0]]))

    # Build BeltODEPolicy without downloading real DINOv3 / NeoBERT weights by mocking DEM towers.
    class _FakeDEM(torch.nn.Module):
        def __init__(self, mcfg: object) -> None:
            super().__init__()
            self.config = mcfg
            self.device = torch.device("cpu")
            self.compute_dtype = torch.float32
            self.action_norm = type(
                "N", (), {"normalize": staticmethod(lambda x: x), "unnormalize": staticmethod(lambda x: x)}
            )()
            self.language = type("L", (), {"tokenizer": None})()
            self.head = type(
                "H",
                (),
                {
                    "vis_dim": 32,
                    "lang_dim": 32,
                    "proprio_dim": mcfg.proprio_dim,
                    "action_dim": mcfg.action_dim,
                    "chunk": mcfg.chunk,
                },
            )()
            self.vis_proj = torch.nn.Linear(3, 32)

        def encode_vision(self, images: torch.Tensor) -> torch.Tensor:
            # images: [B, K, 3, H, W] -> pool to [B, 4, 32]
            pooled = images.mean(dim=(-1, -2))  # [B, K, 3]
            return self.vis_proj(pooled).repeat(1, 2, 1)

        def encode_language(self, instructions: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
            b = len(instructions)
            return torch.ones(b, 4, 32), torch.ones(b, 4, dtype=torch.bool)

        def build_cond(
            self, vis: torch.Tensor, lang: torch.Tensor, mask: torch.Tensor, state: torch.Tensor
        ) -> dict:
            return {"vis_tokens": vis, "lang_tokens": lang, "lang_mask": mask, "proprio": state}

        def parameter_groups(self, lr_head: float, lr_vision: float) -> list[dict]:
            return [{"params": list(self.head.parameters()), "lr": lr_head}]

    with (
        patch("lerobot_policy_belt_ode.modeling_belt_ode.DEM", _FakeDEM),
        patch("lerobot_policy_belt_ode.modeling_belt_ode.load_tokenizer", return_value=None),
        patch("dem.head.MeanFlowTokenHead.SIZES", {"small": (64, 2, 4)}),
    ):
        policy = BeltODEPolicy(cfg, dataset_stats=stats)
        assert torch.allclose(policy.action_mean_arm, _panda_rest_q())
        assert torch.allclose(policy.action_std_arm, torch.full((7,), 0.35))

        # Verify strict speed-blindness end-to-end on policy.predict_plan!
        b_slow = {
            "observation.images.exterior": torch.rand(2, 3, 64, 64),
            "observation.images.wrist": torch.rand(2, 3, 64, 64),
            OBS_STATE: torch.randn(2, 8),
            OBS_ENV_STATE: torch.tensor([[-1.0], [-1.0]]),  # v = 0.10 m/s
            "task": ["task a", "task b"],
            ACTION: torch.randn(2, 16, 8),
        }
        b_fast = {**b_slow, OBS_ENV_STATE: torch.tensor([[1.0], [1.0]])}  # v = 0.40 m/s

        policy.eval()
        p_slow = policy.predict_plan(b_slow)
        p_fast = policy.predict_plan(b_fast)
        assert torch.equal(p_slow.ctrl_arm, p_fast.ctrl_arm)
        assert torch.equal(p_slow.rho_r_knots, p_fast.rho_r_knots)
        assert torch.equal(p_slow.rho_b_knots, p_fast.rho_b_knots)
        assert torch.equal(p_slow.sigma_knots, p_fast.sigma_knots)

        # Forward training step + backward works cleanly.
        policy.train()
        loss, logs = policy.forward(b_fast)
        assert torch.isfinite(loss)
        loss.backward()
        assert {"action_mse", "arm_mse", "grip_mse", "phi_end", "rho_r", "rho_b", "sigma_abs"} <= logs.keys()

        # Save & reload checkpoint preserves persistent action_mean_arm / action_std_arm buffers.
        ckpt_dir = tmp_path / "ckpt"
        policy.save_pretrained(ckpt_dir)
        reloaded = BeltODEPolicy.from_pretrained(ckpt_dir)
        assert torch.allclose(reloaded.action_mean_arm, _panda_rest_q())
        assert torch.allclose(reloaded.action_std_arm, torch.full((7,), 0.35))
        assert post(reloaded.predict_action_chunk(b_fast)).shape == (2, 16, 8)


if __name__ == "__main__":
    for _fn in (
        test_panda_jacobian_matches_finite_differences,
        test_panda_jacobian_tracks_32cm_belt_sweep_accurately,
        test_network_is_strictly_speed_blind_while_executor_uses_speed,
        test_live_runtime_matches_batched_rollout_under_accel_and_phase_replan,
        test_backward_gradients_reach_all_five_heads,
    ):
        _fn()
        print(f"PASS: {_fn.__name__}", flush=True)
    with tempfile.TemporaryDirectory() as _d:
        test_plugin_discovery_processor_and_save_load_roundtrip(Path(_d))
        print("PASS: test_plugin_discovery_processor_and_save_load_roundtrip", flush=True)
