Guidance for AI agents working in this repository. `CLAUDE.md` is a symlink to this file.

> **User-facing help → [`docs/README.md`](./docs/README.md)** (start-here index with copy-pasteable commands).

## Project Overview

The **Hiwonder NexArm** research repo on top of LeRobot. It contains no LeRobot sources: `lerobot` comes from upstream (<https://github.com/huggingface/lerobot>), pinned by commit in `[tool.uv.sources]` of the root `pyproject.toml` (a never-published workspace root: pin, extras, tool config). This repo adds the NexArm robot, teleoperator, env and desktop-service plugins, research policies, sim assets and tools; upstream robots, policies and envs stay available. Stack: Python 3.12+, PyTorch, Hugging Face (datasets, Hub, accelerate), draccus, Gymnasium, uv. LeRobot docs: <https://huggingface.co/docs/lerobot>.

NexArm code is LeRobot plugins in `packages/` (uv workspace members, installed by plain `uv sync`). LeRobot's CLIs import them through `register_third_party_plugins()`; the registered type names are unchanged. The first ten paths below are under `packages/<package>/src/<package>/`.

- `lerobot_robot_nexarm/motors/`: CommProtocol UART framing, 6-servo sync read/write, torque, bridge mode (CMD 56/68/96/97/98)
- `lerobot_robot_nexarm/nexarm_follower/`: `NexArmFollower` + config (`nexarm_follower`)
- `lerobot_robot_nexarm/nexarm_sim/`: `NexArmSim` + config (`nexarm_sim`), single-arm MuJoCo sim
- `lerobot_robot_nexarm/{collection_merge,recording_session}.py`: collection recording and manual-control keys (`examples/nexarm/record_collection.py`)
- `lerobot_robot_nexarm/{local_dataset,rerun_recording}.py`: local-only dataset loading; `.rrd` recording, `lerobot-nexarm-rollout`
- `lerobot_robot_nexarm/streaming_recording.py`: video encoding while recording; refuses to save a take that lost frames
- `lerobot_robot_nexarm/durable_save.py`: episode saves that survive a kill or power cut, and the repair of a cut-short save
- `lerobot_robot_nexarm/gravity_compensation.py`: `lerobot-nexarm-gravcomp`, PWM-mode gravity compensation of the follower (firmware 1.0.3+)
- `lerobot_robot_nexarm/camera_config.py`: the shared `--front-cam`/`--wrist-cam`/`--top-cam` flags and camera configs
- `lerobot_teleoperator_nexarm/`: `NexArmLeader` + config (`nexarm_leader`), leader→follower mapping
- `lerobot_env_nexarm/`: `NexArmEnv` (`--env.type=nexarm`), gym envs, `lerobot-nexarm-eval`, `lerobot-nexarm-sim-benchmark`
- `nexarm_service/`: desktop-app engine (`lerobot-nexarm-service`, `--extra service`)
- Research policies live in their own repos, pinned by commit in `[tool.uv.sources]` and installed by extras: DEM in <https://github.com/khanhthanhdev/clock-dem> (`--extra dem`), B-spline Policy in <https://github.com/khanhthanhdev/lerobot-policy-bspline> (`--extra bspline`)
- `sim/`: MuJoCo MJCF, URDF description, Isaac Lab configs, meshes, exporters
- `examples/nexarm/`: teleoperate, record, rollout, sim demos, sim dataset generators, ACT launcher
- `tools/nexarm/`: calibration, joint-mapping and servo probes, dataset audits, merges, uploads, videos
- `scripts/`: protocol vectors, GPU bootstrap; `scripts/nexarm/`: collection, multi-GPU, Slurm launchers
- `experiments/`: one `YYMMDD-<slug>` folder per experiment (README with hypothesis, data, command, results; configs)
- `tests/`: pytest suite by module; mocks in `tests/mocks/`
- `docs/`: user guides, indexed by `docs/README.md`; `docs/service/`: engine API snapshots
- `plans/`: dated plans and reports (`plans/reports/`), indexed by `plans/README.md`
- `firmware/`, `hardware/`: vendor firmware and protocol docs; mechanical, 3D-printing, reliability
- Other: `media/readme/` (README images), `docker/Dockerfile.user` (CPU image), `Makefile` (E2E)

CI (`.github/workflows/`): `quality.yml` (pre-commit), `security.yml` (TruffleHog). Tests run locally only: run `uv run pytest tests -n 8 --dist worksteal` before pushing to `main`.

## Commands

```bash
uv sync --locked                            # Pinned lerobot + NexArm plugins
uv sync --locked --extra test --extra dev   # Test + dev tools
uv sync --locked --extra all                # Everything (lerobot[all])
git lfs install && git lfs pull             # Sim meshes (STL) and firmware binaries

uv run pytest tests -n 8 --dist worksteal            # All tests, 8 workers (lower -n when short of RAM)
uv run pytest tests -svv --maxfail=10                # All tests in one process, with live output
uv run pytest tests/robots/test_nexarm_follower.py::test_config_defaults -svv  # Single test
uv run pytest tests -k nexarm -svv                   # All NexArm-related tests (hardware is mocked)
make test-nexarm-ete                                 # NexArm sim gym integration test
make test-end-to-end                                 # E2E tests (NexArm sim)

uv run pre-commit install --install-hooks            # Once per clone
uv run pre-commit run --all-files --show-diff-on-failure  # Lint, format, type, spelling, security
uv run ruff check . --no-fix && uv run ruff format . --check   # Python lint and format, no changes
```

Run the full pre-commit suite before submitting. `pyproject.toml` owns the Ruff, Bandit, Typos and Mypy settings; `.pre-commit-config.yaml` wires them into local hooks and CI.

## Waiting for long jobs

Training, Slurm jobs, sim dataset generation, eval grids and Hub uploads often run for more than five minutes. Start such a job detached, writing to a log whose last line is `exit <code>`. Read the log once after about a minute to catch a startup failure, then schedule one check for the estimated finish time instead of polling: every poll is a model turn that rereads the whole conversation. If you cannot schedule, tell the user when to ask again.

For a shorter wait, run one command that returns when the job does, such as `until grep -q '^exit' run.log; do sleep 5; done`, instead of a fixed `sleep` followed by a check.

## LeRobot (upstream, pinned)

LeRobot's code lives in `.venv` (`uv run python -c "import lerobot; print(lerobot.__file__)"`); read it there or in the upstream repo at the pinned commit. The parts NexArm code builds on:

- **`lerobot.scripts`**: the `lerobot-*` CLIs; `register_third_party_plugins()` imports the installed `lerobot_{robot,teleoperator,env,policy}_*` packages.
- **`lerobot.configs`**: draccus dataclass configs; polymorphism via `draccus.ChoiceRegistry` and `@register_subclass("name")`. `TrainPipelineConfig` in `train.py`, `PreTrainedConfig` in `policies.py`.
- **`lerobot.policies`**: `PreTrainedPolicy` (`nn.Module` + `HubMixin`) in `pretrained.py`; factory with lazy imports in `factory.py`.
- **`lerobot.processor`**: `ProcessorStep` registry, `DataProcessorPipeline` / `PolicyProcessorPipeline`. **`lerobot.datasets`**: `LeRobotDataset`, `LeRobotDatasetMetadata`.
- **`lerobot.envs`**: `EnvConfig` and the env factory; each env defines `gym_kwargs` and `create_envs()`. **`lerobot.robots`, `.motors`, `.cameras`, `.teleoperators`**: the hardware layers the NexArm plugins subclass.

To move to a newer LeRobot, follow "Upgrading LeRobot" in `CONTRIBUTING.md`.

## User-Facing Guides

Point to these rather than re-deriving workflows. Each topic has one owning page that the others link to; update the owner when behaviour changes, and `docs/running.md` (every command on one page) when a command or default changes. Owners: install `docs/getting-started/install.md`; quickstarts `docs/getting-started/`; record, train, benchmark `docs/guides/pipeline.md`; rollout and real success rate `docs/guides/rollout.md`; the collection rig `docs/guides/data-collection.md`; policy choice and training length `docs/guides/training-tips.md`; every calibration, incl. sim-to-real `docs/guides/calibration.md`; multi-GPU sim training `docs/guides/sim-training.md`; conventions, troubleshooting `docs/reference/`; vendor tutorials `docs/hiwonder/`; tests `CONTRIBUTING.md`; sim assets and exporters `sim/README.md`. When helping a user (not developing the repo), first ask the questions in `docs/README.md`, "For AI assistants helping someone use NexArm".
