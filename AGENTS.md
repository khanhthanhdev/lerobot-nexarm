Guidance for AI agents working in this repository. `CLAUDE.md` is a symlink to this file.

> **User-facing help → [`docs/README.md`](./docs/README.md)** (start-here index with copy-pasteable commands).

## Project Overview

The **Hiwonder NexArm** research repo on top of LeRobot. It contains no LeRobot sources: `lerobot` comes from upstream (<https://github.com/huggingface/lerobot>), pinned by commit in `[tool.uv.sources]` of the root `pyproject.toml` (a never-published workspace root: pin, extras, tool config). This repo adds the NexArm robot, teleoperator, env and desktop-service plugins, research policies, sim assets and tools; upstream robots, policies and envs stay available. Stack: Python 3.12+, PyTorch, Hugging Face (datasets, Hub, accelerate), draccus, Gymnasium, uv. LeRobot docs: <https://huggingface.co/docs/lerobot>.

NexArm code is LeRobot plugins in `packages/` (uv workspace members, installed by plain `uv sync`). LeRobot's CLIs import them through `register_third_party_plugins()`; the registered type names are unchanged. The first ten paths below are under `packages/<package>/src/<package>/`.

- `lerobot_robot_nexarm/motors/`: CommProtocol UART framing, 6-servo sync read/write, torque, bridge mode (CMD 56/68/96/97/98)
- `lerobot_robot_nexarm/nexarm_follower/`: `NexArmFollower` + config (`nexarm_follower`)
- `lerobot_robot_nexarm/nexarm_sim/`: `NexArmSim` + config (`nexarm_sim`), single-arm MuJoCo sim
- `lerobot_robot_nexarm/mobile_bi_nexarm_sim/`: `MobileBiNexArmSim` + config (`mobile_bi_nexarm_sim`), bimanual mobile sim
- `lerobot_robot_nexarm/{collection_merge,recording_session}.py`: collection recording and manual-control keys (`examples/nexarm/record_collection.py`)
- `lerobot_robot_nexarm/{local_dataset,rerun_recording}.py`: local-only dataset loading; `.rrd` recording, `lerobot-nexarm-rollout`
- `lerobot_robot_nexarm/gravity_compensation.py`: `lerobot-nexarm-gravcomp`, PWM-mode gravity compensation of the follower (firmware 1.0.3+)
- `lerobot_robot_nexarm/camera_config.py`: the shared `--front-cam`/`--wrist-cam`/`--top-cam` flags and camera configs
- `lerobot_teleoperator_nexarm/`: `NexArmLeader` + config (`nexarm_leader`), leader→follower mapping
- `lerobot_env_nexarm/`: `NexArmEnv` (`--env.type=nexarm`), gym envs, `lerobot-nexarm-eval`, `lerobot-nexarm-sim-benchmark`
- `nexarm_service/`: desktop-app engine (`lerobot-nexarm-service`, `--extra service`)
- `policies/`: Policy plugins: `lerobot_policy_{turbovla,dem,bspline,rtpolicy,act_mask}`; tests in `policies/*/tests/`
- `sim/`: MuJoCo MJCF, URDF description, Isaac Lab configs, meshes, exporters
- `sim/mobile_nexarm/`: mobile bimanual assets, ManiSkill/Isaac configs, video2sim
- `examples/nexarm/`: teleoperate, record, rollout, sim demos, sim dataset generators, ACT/TurboVLA launchers
- `tools/nexarm/`: calibration, joint-mapping and servo probes, dataset audits, merges, uploads, videos
- `scripts/`: protocol vectors, GPU bootstrap; `scripts/nexarm/`: collection, multi-GPU, Slurm launchers
- `experiments/`: one `YYMMDD-<slug>` folder per experiment (README with hypothesis, data, command, results; configs)
- `tests/`: pytest suite by module; mocks in `tests/mocks/`
- `docs/`: user guides, indexed by `docs/README.md`; `docs/service/`: engine API snapshots
- `plans/`: dated plans and reports (`plans/reports/`), indexed by `plans/README.md`
- `firmware/`, `hardware/`: vendor firmware and protocol docs; mechanical, 3D-printing, reliability
- Other: `media/readme/` (README images), `docker/Dockerfile.user` (CPU image), `Makefile` (E2E)

CI (`.github/workflows/`): `quality.yml` (pre-commit), `tests.yml` (NexArm and policy tests; `make test-nexarm-ete` runs locally only), `security.yml` (TruffleHog).

## Commands

```bash
uv sync --locked                            # Pinned lerobot + NexArm plugins + B-spline policy
uv sync --locked --extra test --extra dev   # Test + dev tools
uv sync --locked --extra all                # Everything (lerobot[all])
git lfs install && git lfs pull             # Sim meshes (STL) and firmware binaries

uv run pytest tests policies -svv --maxfail=10       # All tests (NexArm + research policies)
uv run pytest tests/robots/test_nexarm_follower.py::test_config_defaults -svv  # Single test
uv run pytest tests -k nexarm -svv                   # All NexArm-related tests (hardware is mocked)
make test-nexarm-ete                                 # NexArm sim gym integration test
make test-end-to-end                                 # E2E tests (NexArm sim)

uv run pre-commit install --install-hooks            # Once per clone
uv run pre-commit run --all-files --show-diff-on-failure  # Lint, format, type, spelling, security
uv run ruff check . --no-fix && uv run ruff format . --check   # Python lint and format, no changes
```

Run the full pre-commit suite before submitting. `pyproject.toml` owns the Ruff, Bandit, Typos and Mypy settings; `.pre-commit-config.yaml` wires them into local hooks and CI.

## LeRobot (upstream, pinned)

LeRobot's code lives in `.venv` (`uv run python -c "import lerobot; print(lerobot.__file__)"`); read it there or in the upstream repo at the pinned commit. The parts NexArm code builds on:

- **`lerobot.scripts`**: the `lerobot-*` CLIs; `register_third_party_plugins()` imports the installed `lerobot_{robot,teleoperator,env,policy}_*` packages.
- **`lerobot.configs`**: draccus dataclass configs; polymorphism via `draccus.ChoiceRegistry` and `@register_subclass("name")`. `TrainPipelineConfig` in `train.py`, `PreTrainedConfig` in `policies.py`.
- **`lerobot.policies`**: `PreTrainedPolicy` (`nn.Module` + `HubMixin`) in `pretrained.py`; factory with lazy imports in `factory.py`.
- **`lerobot.processor`**: `ProcessorStep` registry, `DataProcessorPipeline` / `PolicyProcessorPipeline`. **`lerobot.datasets`**: `LeRobotDataset`, `LeRobotDatasetMetadata`.
- **`lerobot.envs`**: `EnvConfig` and the env factory; each env defines `gym_kwargs` and `create_envs()`. **`lerobot.robots`, `.motors`, `.cameras`, `.teleoperators`**: the hardware layers the NexArm plugins subclass.

To move to a newer LeRobot, follow "Upgrading LeRobot" in `CONTRIBUTING.md`.

## Scope of the Fork

LeRobot is used unmodified: NexArm behavior LeRobot lacks lives in the plugins (`local_dataset`, `rerun_recording`, the manual-control keys in `recording_session`, `lerobot-nexarm-eval` for per-stage rates). Keep it that way: add NexArm behavior to `packages/`, fix LeRobot bugs upstream. `lerobot-find-joint-limits` and the HIL-SERL commands do not load plugins, so they do not see the NexArm types. The NexArm collection flags for recording (`--manual_control`, `--recording_log`, `--root_repo_id`, `--merge_root`, `--rerun_save_path`) live in the wrapper `examples/nexarm/record_collection.py`, not in `lerobot-record`. Upstream policies (`act`, `diffusion`, `smolvla`, `pi0*`, `groot`, ...) and simulation envs (`aloha`, `pusht`, `libero`, `metaworld`, ...) are still registered.

## TurboVLA and B-spline Policy

No git submodules. TurboVLA is the `turbovla` package (<https://github.com/khanhthanhdev/TurboVLA>), pinned by commit in `[tool.uv.sources]`; `uv sync --extra turbovla` installs it and the plugin `policies/lerobot_policy_turbovla/` (`--policy.type=turbovla`, trains with `lerobot-train`, runs with `lerobot-eval`/`lerobot-rollout`; its `convert_checkpoint.py` converts checkpoints of the former `train_turbovla.py`). For local development point that source at a checkout (`turbovla = { path = "../TurboVLA", editable = true }`) and never commit it; see `docs/guides/turbovla.md`. `examples/nexarm/setup_turbovla.py` sets it up. B-spline Policy is `policies/lerobot_policy_bspline/` (`--policy.type=bspline`), installed by plain `uv sync`.

## User-Facing Guides

Point to these rather than re-deriving workflows. Each topic has one owning page that the others link to; update the owner when behaviour changes, and `docs/running.md` (every command on one page) when a command or default changes. Owners: install `docs/getting-started/install.md`; quickstarts `docs/getting-started/`; record, train, benchmark `docs/guides/pipeline.md`; rollout and real success rate `docs/guides/rollout.md`; the collection rig `docs/guides/data-collection.md`; policy choice and training length `docs/guides/training-tips.md`; every calibration, incl. sim-to-real `docs/guides/calibration.md`; TurboVLA, multi-GPU, server `docs/guides/`; conventions, troubleshooting `docs/reference/`; vendor tutorials `docs/hiwonder/`; tests `CONTRIBUTING.md`; sim assets and exporters `sim/README.md`. When helping a user (not developing the repo), first ask the questions in `docs/README.md`, "For AI assistants helping someone use NexArm".

## Notes

- **Mypy** (`[tool.mypy]`, run with `pre-commit run mypy --all-files`) checks `packages/` and `scripts/`. `lerobot` ships no `py.typed`, so calls into it are `Any` and the tests cover that boundary. Add type annotations when modifying code.
- **Imports**: top-level; relative (`from .sibling import X`) within a module, absolute (`from lerobot.module import X`) across modules.
- **Optional dependencies** (extras such as `--extra turbovla`, `--extra service`, see `pyproject.toml`): check them at use time with `lerobot.utils.import_utils.require_package(...)`, as `lerobot_policy_bspline` does for `diffusers`.
- **Video decoding**: datasets can store camera frames as video; tests that decode them need ffmpeg.
- Run Python through `uv run`, not raw `python` or `pip`.
- **NexArm conventions** (shared constants in `packages/lerobot_robot_nexarm/src/lerobot_robot_nexarm/motors/nexarm.py`; keep code and docs consistent): leader `/dev/ttyUSB0`, follower `/dev/ttyUSB1`; gripper raw 1195 = open, 2833 = closed; arm joints `rad = (raw - 2048) * 2π / 4096` in both hardware and sim, plus by default in sim the standard joint mapping `sim/calibration/joint_mapping.json`; the sim training dataset is `thanhkt/nexarm_stack_bowls_sim_mapped`; sim datasets use `robot_type="nexarm_follower"`; the RealSense `top` camera is on by default (`--no-top-cam` disables it); `lerobot-record` appends `_YYYYMMDD_HHMMSS` to `repo_id`; the real rig, the sim robot and env, and the sim dataset generators all control and record at 20 fps (`DEFAULT_FPS`) while the cameras capture at 30 (`CAMERA_FPS`).
