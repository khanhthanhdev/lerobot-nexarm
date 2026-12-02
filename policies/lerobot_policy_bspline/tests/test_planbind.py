import pytest
import torch
from lerobot_policy_bspline import BsplineConfig
from lerobot_policy_bspline.mgm import MgmModel
from lerobot_policy_bspline.modeling_bspline import BsplineModel, BsplinePolicy
from lerobot_policy_bspline.planbind import PlanBindModel
from lerobot_policy_bspline.task_condition import tokenize_tasks
from lerobot_policy_bspline.uniform_spline import (
    basis_matrix,
    derivative_bounds,
    lift_matrix,
    n_ctrl_points,
    n_frozen,
    project,
    shift_ctrl,
)

from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

IMAGE_KEY = "observation.images.top"
STATE_DIM = 6
ACTION_DIM = 6
WINDOW = 32
BATCH = 2


def make_config(**overrides) -> BsplineConfig:
    kwargs = {
        "input_features": {
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,)),
            IMAGE_KEY: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32)),
        },
        "output_features": {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
        "pretrained_backbone_weights": None,
        "use_group_norm": True,
        "down_dims": (32, 64),
        "diffusion_step_embed_dim": 16,
        "spatial_softmax_num_keypoints": 8,
        "bspline_window": WINDOW,
        "bspline_mode": "planbind",
        "planbind_max_plan_age": 8,
        "n_action_steps": 8,
        "device": "cpu",
    }
    kwargs.update(overrides)
    return BsplineConfig(**kwargs)


def make_batch(config: BsplineConfig) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    n_obs = config.n_obs_steps
    n_actions = len(config.action_delta_indices)
    t = torch.linspace(0, 1, n_actions)[None, :, None]
    actions = 0.8 * torch.sin(2 * torch.pi * t * torch.arange(1, ACTION_DIM + 1) / 4).expand(BATCH, -1, -1)
    is_pad = torch.zeros(BATCH, n_actions, dtype=torch.bool)
    is_pad[1, :3] = True  # an episode start inside the stale history
    return {
        OBS_STATE: torch.randn(BATCH, n_obs, STATE_DIM),
        IMAGE_KEY: torch.rand(BATCH, n_obs, 3, 32, 32),
        ACTION: actions.clone(),
        "action_is_pad": is_pad,
    }


def curve(ctrl: torch.Tensor, times: torch.Tensor, spacing: float) -> torch.Tensor:
    return torch.einsum("tn,bnd->btd", basis_matrix(times, ctrl.shape[1], spacing), ctrl.double())


def test_lift_is_exact():
    n_coarse, subdivision = 6, 4
    n_fine = 3 + (n_coarse - 3) * subdivision
    coarse = torch.randn(3, n_coarse, 2, dtype=torch.float64)
    fine = torch.einsum("fc,bcd->bfd", lift_matrix(n_coarse, n_fine, subdivision), coarse)
    times = torch.linspace(0, (n_coarse - 3) * subdivision, 101, dtype=torch.float64)
    torch.testing.assert_close(curve(fine, times, 1.0), curve(coarse, times, subdivision), atol=1e-10, rtol=0)


def test_shift_reanchors_the_curve():
    ctrl = torch.randn(2, 12, 3, dtype=torch.float64)
    spacing, spans = 4.0, torch.tensor([1, 3])
    shifted = shift_ctrl(ctrl, spans)
    times = torch.linspace(0, 20, 41, dtype=torch.float64)
    for b in range(2):
        torch.testing.assert_close(
            curve(shifted[b : b + 1], times, spacing),
            curve(ctrl[b : b + 1], times + float(spans[b]) * spacing, spacing),
        )


@pytest.mark.parametrize("latency", [0, 3, 4, 9])
def test_latency_commit_keeps_the_curve_until_the_swap(latency):
    spacing = 4
    running, fresh = torch.randn(1, 12, 2), torch.randn(1, 12, 2)
    frozen = n_frozen(latency, spacing, "latency")
    joined = torch.cat([running[:, :frozen], fresh[:, frozen:]], dim=1)
    times = torch.linspace(0, latency, 4 * latency + 1, dtype=torch.float64)
    torch.testing.assert_close(curve(joined, times, spacing), curve(running, times, spacing))
    # Value and first two derivatives match at the swap: compare one-sided finite differences.
    h = 1e-3
    near = torch.tensor([latency - 2 * h, latency - h, float(latency)], dtype=torch.float64)
    torch.testing.assert_close(curve(joined, near, spacing), curve(running, near, spacing))
    assert n_frozen(latency, spacing, "none") == 0 and n_frozen(latency, spacing, "now") == 3
    with pytest.raises(ValueError):
        n_frozen(latency, spacing, "sometimes")


def test_projection_bounds_position_and_velocity():
    torch.manual_seed(1)
    spacing, pos, vel = 4.0, 0.8, 0.05
    ctrl = 2 * torch.randn(4, 16, 3)
    ctrl[:, :3] = 0.0  # feasible frozen prefix
    out = project(ctrl, 3, spacing, pos, vel)
    torch.testing.assert_close(out[:, :3], ctrl[:, :3])
    times = torch.linspace(0, (16 - 3) * spacing, 2001, dtype=torch.float64)
    values = curve(out, times, spacing)
    assert values.abs().max() <= pos + 1e-6
    speed = (values[:, 1:] - values[:, :-1]).abs() / (times[1] - times[0])
    assert speed.max() <= vel + 1e-6
    assert project(ctrl, 3, spacing, 0.0, 0.0) is ctrl


def _dense_derivatives(ctrl: torch.Tensor, spacing: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Values, speed and acceleration of the curve, by finite differences on dense samples."""
    times = torch.linspace(0, (ctrl.shape[1] - 3) * spacing, 4001, dtype=torch.float64)
    dt = times[1] - times[0]
    values = curve(ctrl, times, spacing)
    speed = values.diff(dim=1) / dt
    return values, speed, speed.diff(dim=1) / dt


def test_projection_bounds_acceleration():
    torch.manual_seed(5)
    spacing, vel, acc = 4.0, 0.05, 0.004
    ctrl = 2 * torch.randn(4, 16, 3)
    ctrl[:, :3] = 0.0  # feasible frozen prefix
    out = project(ctrl, 3, spacing, 0.0, vel, acc)
    torch.testing.assert_close(out[:, :3], ctrl[:, :3])
    max_vel, max_acc = derivative_bounds(out, spacing)
    assert (max_vel <= vel + 1e-6).all() and (max_acc <= acc + 1e-6).all()
    _, speed, accel = _dense_derivatives(out, spacing)
    assert speed.abs().max() <= vel + 1e-5
    assert accel.abs().max() <= acc + 1e-4
    assert project(ctrl, 3, spacing, 0.0, 0.0, 0.0) is ctrl


def test_projection_at_the_position_wall_keeps_position_and_velocity():
    spacing, pos, vel, acc = 4.0, 0.8, 0.05, 0.002
    # Running at full speed towards the bound, too close to brake within the acceleration limit.
    prefix = torch.tensor([0.4, 0.6, 0.78])
    ctrl = torch.cat([prefix, torch.full((9,), 2.0)])[None, :, None]
    out = project(ctrl, 3, spacing, pos, vel, acc)
    max_vel, max_acc = derivative_bounds(out, spacing)
    values, _, _ = _dense_derivatives(out, spacing)
    assert values.abs().max() <= pos + 1e-6
    assert max_vel.item() <= vel + 1e-6
    assert max_acc.item() > acc, "expected the acceleration bound to give way at the position limit"


def test_default_mode_is_unchanged():
    config = make_config(bspline_mode="diffusion")
    assert config.action_delta_indices == list(range(WINDOW))
    policy = BsplinePolicy(config)
    assert isinstance(policy.diffusion, BsplineModel) and policy.runtime is None
    assert make_config(bspline_mode="onestep").action_delta_indices == list(range(WINDOW))
    assert make_config().action_delta_indices == list(range(-8, WINDOW))


def test_config_validation():
    with pytest.raises(ValueError, match="bspline_mode"):
        make_config(bspline_mode="twostep")
    with pytest.raises(ValueError, match="planbind_max_plan_age"):
        make_config(planbind_max_plan_age=6)
    with pytest.raises(ValueError, match="planbind_commit"):
        make_config(planbind_commit="later")
    with pytest.raises(ValueError, match="planbind_latency"):
        make_config(planbind_latency=WINDOW)
    with pytest.raises(ValueError, match="cubic"):
        make_config(bspline_degree=2, bspline_chunk_size=12)
    with pytest.raises(ValueError, match="planbind_call_every"):
        make_config(planbind_call_every=6)
    with pytest.raises(ValueError, match="call period"):
        make_config(planbind_latency=20, planbind_call_every=12)
    with pytest.raises(ValueError, match="planbind_onestep_input"):
        make_config(bspline_mode="onestep", planbind_onestep_input="ramp")
    for mode in ("planbind", "diffusion"):
        with pytest.raises(ValueError, match="planbind_onestep_input"):
            make_config(bspline_mode=mode, planbind_onestep_input="learned")
    with pytest.raises(ValueError, match="planbind_acceleration_limit"):
        make_config(planbind_acceleration_limit=-1.0)
    with pytest.raises(ValueError, match="mgm_noise"):
        make_config(bspline_mode="mgm", mgm_noise=-0.1)


@pytest.mark.parametrize("mode", ["onestep", "planbind"])
def test_forward_backward_and_chunk(mode):
    config = make_config(bspline_mode=mode)
    policy = BsplinePolicy(config)
    assert isinstance(policy.diffusion, PlanBindModel)
    batch = make_batch(config)
    loss, output = policy.forward(batch)
    assert output is None and loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert policy.diffusion.unet.final_conv[-1].weight.grad is not None
    assert not any(k.endswith(("fine_basis", "lift", "coarse_fit")) for k in policy.state_dict())

    policy.eval()
    chunk = policy.predict_action_chunk({k: v for k, v in batch.items() if k != ACTION})
    assert chunk.shape == (BATCH, config.n_action_steps, ACTION_DIM)


def _run(policy: BsplinePolicy, steps: int) -> list[dict]:
    """Step the policy; record, at each swap, the running and the new command's value at that frame."""
    torch.manual_seed(2)
    policy.reset()
    obs_state = torch.randn(BATCH, STATE_DIM)
    image = torch.rand(BATCH, 3, 32, 32)
    runtime = policy.runtime
    basis = policy.diffusion.fine_basis
    swaps = []
    for _ in range(steps):
        pending = runtime.pending
        if pending is not None and runtime.frame >= pending[0]:
            frame = runtime.frame
            before = torch.einsum("n,bnd->bd", basis[frame - runtime.cmd_anchor], runtime.cmd)
            action = policy.select_action({OBS_STATE: obs_state, IMAGE_KEY: image})
            swaps.append({"frame": frame, "before": before, "after": action})
        else:
            action = policy.select_action({OBS_STATE: obs_state, IMAGE_KEY: image})
        assert action.shape == (BATCH, ACTION_DIM) and torch.isfinite(action).all()
        # Vary the observation so consecutive calls disagree.
        obs_state = obs_state + 0.5 * torch.randn_like(obs_state)
    return swaps


def test_mgm_losses_train_only_their_own_network():
    config = make_config(bspline_mode="mgm")
    policy = BsplinePolicy(config)
    model = policy.diffusion
    assert isinstance(model, MgmModel)
    batch = make_batch(config)
    loss, output = policy.forward(batch)
    assert torch.isfinite(loss) and set(output) == {"critic_loss", "gen_loss"}
    # Single-step batches (n_obs_steps=1) may carry 2D states and 4D images.
    single_step_policy = BsplinePolicy(make_config(bspline_mode="mgm", n_obs_steps=1))
    single_step_batch = {
        OBS_STATE: batch[OBS_STATE][:, 0],
        IMAGE_KEY: batch[IMAGE_KEY][:, 0],
        ACTION: batch[ACTION],
    }
    single_loss, _ = single_step_policy.forward(single_step_batch)
    assert torch.isfinite(single_loss)

    batch[OBS_IMAGES] = torch.stack([batch[IMAGE_KEY]], dim=-4)

    def grads(module: torch.nn.Module) -> float:
        return sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None)

    critic_loss, gen_loss = model.losses(batch)
    gen_loss.backward()
    assert grads(model.unet) > 0
    assert grads(model.critic) == 0 and grads(model.rgb_encoder) == 0
    policy.zero_grad(set_to_none=True)
    critic_loss, _ = model.losses(batch)
    critic_loss.backward()
    assert grads(model.critic) > 0 and grads(model.rgb_encoder) > 0
    assert grads(model.unet) == 0


def test_mgm_samples_depend_on_the_noise(tmp_path):
    config = make_config(bspline_mode="mgm")
    policy = BsplinePolicy(config).eval()
    model = policy.diffusion
    batch = make_batch(config)
    obs = {OBS_STATE: batch[OBS_STATE], IMAGE_KEY: batch[IMAGE_KEY]}
    cond = policy._global_cond(dict(obs))
    z = torch.randn(BATCH, model.n_fine, ACTION_DIM)
    torch.testing.assert_close(model.sample(cond, z), model.sample(cond, z))
    assert model.sample(cond, z).shape == (BATCH, model.n_fine, ACTION_DIM)
    assert not torch.allclose(model.sample(cond, z), model.sample(cond, torch.randn_like(z)))

    torch.manual_seed(7)
    chunk = policy.predict_action_chunk(dict(obs))
    assert chunk.shape == (BATCH, config.n_action_steps, ACTION_DIM)
    policy.save_pretrained(tmp_path)
    loaded = BsplinePolicy.from_pretrained(tmp_path).eval()
    assert loaded.config.bspline_mode == "mgm"
    torch.manual_seed(7)
    torch.testing.assert_close(loaded.predict_action_chunk(dict(obs)), chunk)


@pytest.mark.parametrize("mode", ["onestep", "planbind", "mgm"])
def test_select_action_with_latency_swaps_without_jumps(mode):
    config = make_config(bspline_mode=mode, planbind_latency=6, planbind_replan_threshold=0.01)
    swaps = _run(BsplinePolicy(config).eval(), 60)
    assert len(swaps) >= 4
    for swap in swaps:
        torch.testing.assert_close(swap["after"], swap["before"], atol=1e-5, rtol=0)

    naive = _run(
        BsplinePolicy(make_config(bspline_mode=mode, planbind_latency=6, planbind_commit="none")).eval(), 60
    )
    jumps = [float((s["after"] - s["before"]).abs().max()) for s in naive]
    assert max(jumps) > 1e-3


def _call_frames(policy: BsplinePolicy, steps: int) -> tuple[list[int], torch.Tensor]:
    """Frames at which the runtime called the network, and the actions it returned."""
    runtime, frames = policy.runtime, []
    call = runtime._call

    def counting_call(global_cond):
        frames.append(runtime.frame)
        return call(global_cond)

    runtime._call = counting_call
    torch.manual_seed(3)
    policy.reset()
    obs = {OBS_STATE: torch.randn(BATCH, STATE_DIM), IMAGE_KEY: torch.rand(BATCH, 3, 32, 32)}
    actions = torch.stack([policy.select_action(dict(obs)) for _ in range(steps)])
    del runtime._call
    return frames, actions


@pytest.mark.parametrize("mode", ["onestep", "planbind"])
def test_call_every_sets_the_update_rate(mode):
    torch.manual_seed(4)
    policy = BsplinePolicy(make_config(bspline_mode=mode)).eval()
    default_frames, default_actions = _call_frames(policy, 40)
    assert default_frames == list(range(0, 40, 4))

    policy.config.planbind_call_every = 4
    frames, actions = _call_frames(policy, 40)
    assert frames == default_frames
    torch.testing.assert_close(actions, default_actions, atol=0, rtol=0)

    policy.config.planbind_call_every = 12
    assert _call_frames(policy, 40)[0] == [0, 12, 24, 36]
    # A pending call delays the next one: latency 9 with a call every 4 frames calls every 12.
    policy.config.planbind_call_every, policy.config.planbind_latency = 4, 9
    assert _call_frames(policy, 40)[0] == [0, 4, 16, 28]


def test_diffusion_runs_through_the_runtime():
    config = make_config(
        bspline_mode="diffusion",
        bspline_runtime=True,
        noise_scheduler_type="DDIM",
        num_inference_steps=3,
        planbind_latency=6,
    )
    policy = BsplinePolicy(config).eval()
    assert isinstance(policy.diffusion, BsplineModel) and policy.runtime is not None
    assert not any(k.endswith(("fine_basis", "fine_fit")) for k in policy.state_dict())
    swaps = _run(policy, 30)
    assert len(swaps) >= 2
    for swap in swaps:
        torch.testing.assert_close(swap["after"], swap["before"], atol=1e-5, rtol=0)
    assert BsplinePolicy(make_config(bspline_mode="diffusion")).runtime is None


def test_diffusion_runtime_chunk_of_one_env_ignores_the_others():
    """A short spline of one env must not cut the window of another env (results must not depend on batch)."""
    config = make_config(bspline_mode="diffusion", bspline_runtime=True)
    policy = BsplinePolicy(config).eval()
    t = torch.linspace(0, 1, WINDOW)[None, :, None]
    actions = 0.8 * torch.sin(2 * torch.pi * t * torch.arange(1, ACTION_DIM + 1) / 8).expand(2, -1, -1)
    is_pad = torch.zeros(2, WINDOW, dtype=torch.bool)
    is_pad[1, 6:] = True  # env 1's spline ends at frame 5: an episode end
    params = policy.encode_actions(actions.contiguous(), is_pad)
    # Stand in for the denoiser: global_cond's first column picks the env's spline.
    policy.diffusion.conditional_sample = lambda batch_size, global_cond: params[global_cond[:, 0].long()]

    alone = policy._diffusion_ctrl(torch.tensor([[0.0]]))
    together = policy._diffusion_ctrl(torch.tensor([[0.0], [1.0]]))
    torch.testing.assert_close(together[:1], alone)
    torch.testing.assert_close(together[1:], policy._diffusion_ctrl(torch.tensor([[1.0]])))
    # Env 0 follows its own spline to the window's end; env 1 holds its last action after frame 5.
    traj = torch.einsum("tn,bnd->btd", policy.diffusion.fine_basis, together)
    torch.testing.assert_close(traj[0, -4:], actions[0, -4:], atol=0.05, rtol=0)
    assert (traj[0, -4:] - traj[0, 5]).abs().max() > 0.1


@pytest.mark.parametrize("latency", [0, 6, 9, 13])
def test_runtime_reads_a_chunk_up_to_the_validated_bound(latency):
    """The config bound (2 * latency + call period - 2, or call period - 1 at latency 0) is the longest read."""
    config = make_config(bspline_mode="onestep", planbind_latency=latency)
    assert config.call_period == 4
    policy = BsplinePolicy(config).eval()
    obs = {OBS_STATE: torch.randn(BATCH, STATE_DIM), IMAGE_KEY: torch.rand(BATCH, 3, 32, 32)}
    reads = []
    for _ in range(60):
        policy.select_action(dict(obs))
        reads.append(policy.runtime.frame - 1 - policy.runtime.cmd_anchor)
    assert max(reads) <= config.longest_read < WINDOW
    # The bound is reached at latency 0 and when the latency is one past a multiple of the call period.
    if latency in (0, 9, 13):
        assert max(reads) == config.longest_read


def test_latency_bound_rejects_reads_past_the_window():
    assert make_config(planbind_latency=14).longest_read == 30  # 2 * 14 + 4 - 2 < 32
    with pytest.raises(ValueError, match="planbind_latency"):
        make_config(planbind_latency=15)  # 15 + 4 < 32 passed the former bound, but reads frame 32
    with pytest.raises(ValueError, match="call period"):
        make_config(planbind_latency=11, planbind_call_every=12)  # 2 * 11 + 12 - 2 = 32


def test_plan_expires_at_the_trained_age():
    config = make_config(planbind_max_plan_age=8, planbind_fine_spacing=4)
    policy = BsplinePolicy(config).eval()
    _run(policy, 40)
    runtime = policy.runtime
    assert (
        runtime.frame - 1 - runtime.plan_anchor <= config.planbind_max_plan_age + config.planbind_fine_spacing
    ).all()


def test_save_and_load_round_trip(tmp_path):
    config = make_config(planbind_latency=3, planbind_commit="now")
    policy = BsplinePolicy(config).eval()
    policy.save_pretrained(tmp_path)
    loaded_config = PreTrainedConfig.from_pretrained(tmp_path)
    assert isinstance(loaded_config, BsplineConfig)
    assert loaded_config.bspline_mode == "planbind" and loaded_config.planbind_commit == "now"
    loaded = BsplinePolicy.from_pretrained(tmp_path).eval()
    batch = make_batch(config)
    obs = {OBS_STATE: batch[OBS_STATE], IMAGE_KEY: batch[IMAGE_KEY]}
    torch.testing.assert_close(policy.predict_action_chunk(dict(obs)), loaded.predict_action_chunk(dict(obs)))
    assert n_ctrl_points(WINDOW, 4) <= loaded.diffusion.n_fine


def test_onestep_learned_input_trains_and_round_trips(tmp_path):
    zeros_policy = BsplinePolicy(make_config(bspline_mode="onestep"))
    assert zeros_policy.diffusion.onestep_input is None
    assert not any("onestep_input" in k for k in zeros_policy.state_dict())

    config = make_config(bspline_mode="onestep", planbind_onestep_input="learned")
    policy = BsplinePolicy(config)
    model = policy.diffusion
    assert model.onestep_input.shape == (model.n_fine, ACTION_DIM)
    torch.testing.assert_close(model.onestep_input[:, 0], torch.linspace(-1.0, 1.0, model.n_fine))
    # Only the new input is added to the zeros model.
    assert set(policy.state_dict()) - set(zeros_policy.state_dict()) == {"diffusion.onestep_input"}

    batch = make_batch(config)
    loss, _ = policy.forward(batch)
    loss.backward()
    assert model.onestep_input.grad is not None and model.onestep_input.grad.abs().sum() > 0
    with torch.no_grad():
        model.onestep_input.add_(0.1 * torch.randn_like(model.onestep_input))

    policy.eval()
    policy.save_pretrained(tmp_path)
    loaded = BsplinePolicy.from_pretrained(tmp_path).eval()
    assert loaded.config.planbind_onestep_input == "learned"
    torch.testing.assert_close(loaded.diffusion.onestep_input, model.onestep_input)
    obs = {OBS_STATE: batch[OBS_STATE], IMAGE_KEY: batch[IMAGE_KEY]}
    torch.testing.assert_close(policy.predict_action_chunk(dict(obs)), loaded.predict_action_chunk(dict(obs)))


@pytest.mark.parametrize("mode", ["onestep", "planbind", "diffusion"])
def test_task_condition_depends_on_the_instruction(mode):
    config = make_config(bspline_mode=mode, task_condition="hash")
    policy = BsplinePolicy(config)
    batch = make_batch(config)
    batch["task"] = ["put the bowl on the plate"] * BATCH
    loss, _ = policy.forward(batch)
    loss.backward()
    assert policy.diffusion.task_embed.weight.grad.abs().sum() > 0
    with torch.no_grad():
        policy.diffusion.task_embed.weight.normal_()  # the embedding starts untrained
    obs = {k: v for k, v in batch.items() if k not in (ACTION, "action_is_pad")}
    cond_a = policy._global_cond(obs)
    cond_b = policy._global_cond({**obs, "task": ["open the top drawer"] * BATCH})
    assert not torch.allclose(cond_a, cond_b)
    assert torch.allclose(cond_a, policy._global_cond(obs))
    with pytest.raises(ValueError, match="task"):
        policy._global_cond({k: v for k, v in obs.items() if k != "task"})


@pytest.mark.parametrize("mode", ["onestep", "diffusion"])
def test_select_action_keeps_the_task_through_the_queues(mode):
    """DiffusionPolicy rebuilds its batch from the queues; the instruction must survive that."""
    policy = BsplinePolicy(make_config(bspline_mode=mode, task_condition="hash", n_action_steps=4))
    policy.eval()
    obs = {OBS_STATE: torch.randn(BATCH, STATE_DIM), IMAGE_KEY: torch.rand(BATCH, 3, 32, 32)}
    for _ in range(3):
        action = policy.select_action({**obs, "task": ["open the top drawer"] * BATCH})
        assert action.shape == (BATCH, ACTION_DIM)


def test_task_tokens_ignore_punctuation_and_case():
    tokens = tokenize_tasks(
        ["Put the bowl on the plate.", "put the bowl on the plate", "put_the_bowl, on the plate!"], 4096, 24
    )
    assert (tokens[0] > 0).sum() == 6
    torch.testing.assert_close(tokens[1], tokens[0])
    torch.testing.assert_close(tokens[2], tokens[0])


def test_task_condition_keeps_the_compiled_unet():
    policy = BsplinePolicy(make_config(bspline_mode="onestep", task_condition="hash", compile_model=True))
    assert isinstance(policy.diffusion.unet, torch._dynamo.eval_frame.OptimizedModule)
