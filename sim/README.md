# NexArm MuJoCo simulation

> This page documents the simulation assets, joint mapping and exporters, and the
> sim-only workflows (driving the sim with the physical leader, recording,
> replaying and rolling out on `nexarm_sim`). For a first look start with the
> [simulation quickstart](../docs/getting-started/simulation.md); dataset
> generation flags, training and benchmarking are owned by the
> [pipeline guide](../docs/guides/pipeline.md).

The NexArm simulation is ready for interactive control, physical-leader
teleoperation, LeRobot data collection, dataset replay, and policy rollout. It
is not a firmware-in-the-loop simulator: the simulated follower uses MuJoCo
position actuators instead of executing the Hiwonder ESP32/AT32 firmware.

The shortest complete workflow is:

1. Run `examples/nexarm/pick_place_sim.py` to verify the scene and controls.
2. Generate successful scripted demonstrations entirely in MuJoCo.
3. Inspect at least one episode with `lerobot-dataset-viz`.
4. Train a policy with `lerobot-train`.
5. Run it with `lerobot-rollout`, then record good and failed rollouts as a
   separate evaluation dataset.
6. Compare checkpoints with `lerobot-nexarm-sim-benchmark` on identical seeds.

## What is ready

| Capability                                        | Status          | Notes                                                                                                         |
| ------------------------------------------------- | --------------- | ------------------------------------------------------------------------------------------------------------- |
| MuJoCo viewer and actuator sliders                | Ready           | Six controls: five arm joints and the gripper.                                                                |
| Physical NexArm leader to simulated follower      | Ready           | The leader uses the Hiwonder firmware and USB protocol.                                                       |
| LeRobot `Robot` interface                         | Ready           | `--robot.type=nexarm_sim`; reports `robot_type="nexarm_follower"`.                                            |
| Front, wrist and top RGB cameras                  | Ready           | All three render at 640 x 480 by default.                                                                     |
| Object contact and grasping                       | Ready           | The scene contains a free red cube and jaw collision bodies.                                                  |
| LeRobot record, replay, and rollout               | Ready           | Uses the same six action/state feature names as the physical follower.                                        |
| Seeded pick/place reset and success detection     | Ready           | `NexArmPickPlaceTask` checks grasp, release, stable placement, drop, and timeout.                             |
| Gymnasium reward environments                     | Ready           | `NexArmPickPlace-v0` and `NexArmStackBowls-v0` (`--env.type=nexarm`).                                         |
| Hiwonder follower firmware in the simulation loop | Not implemented | MuJoCo replaces the follower firmware and servo controller.                                                   |
| HX servo dynamics (`hx_servo_v2`)                 | Fitted          | Torque, speed, acceleration and stiffness are fitted to real demos; deadband and backlash are not identified. |
| Isaac Sim model and stack-bowls task              | Ready           | Mirrored from the MJCF; not run on Isaac yet. See `isaac_lab/README.md`.                                      |

## Controller and firmware boundary

The physical NexArm follower follows this path:

```text
LeRobot action (raw servo positions)
  -> NexArmFollower
  -> USB CommProtocol
  -> CMD 68/96/97/98
  -> follower ESP32 and AT32
  -> HX-series bus servos
```

The simulated follower follows a different path:

```text
LeRobot action (same raw servo positions)
  -> NexArmSim
  -> raw-position to radian/metre conversion
  -> MuJoCo position actuators
  -> physics step and rendered cameras
```

Therefore, MuJoCo does not execute `CMD 68`, `CMD 97`, servo acceleration
registers, or the Hiwonder follower control loop. It preserves the external
LeRobot action contract so datasets and policies can address the real and
simulated followers with the same feature names.

### Servo model (`hx_servo_v2`)

The sim stands in for the servos with a model fitted to the HX specs and the real demos
(`thanhkt/nexarm_stack_bowls`). Its name, `SIM_DYNAMICS_MODEL` in `mujoco_backend.py`, is recorded in sim
calibrations and dataset reports.

- **Joints** (`nexarm.xml` classes `hx65hm`, `hx30hm`, `hx12h`): damping is stall torque ÷ no-load speed
  (5.51 rad/s, 0.19 s/60°, on joints 1–4; 5.24 rad/s, 0.2 s/60°, on the HX-12H wrist roll), and armature
  and frictionloss are the STS3215 priors from MuJoCo Menagerie's SO-101. `forcerange` is the stall torque.
  The servo of each joint is listed in [`hardware/README.md`](../hardware/README.md#servo-per-joint).
- **Actuators:** `kp=998.22`, a stiff hold like the real arm's 0–2 tick steady error. `kv` per joint sets
  `(kv + damping) / kp` to the time constant that best replays the real demos (0.028–0.061 s). Scaling `kp`
  or damping (`scale_joint_dynamics`, calibrations, domain randomization) recomputes `kv`, so the time
  constant changes only when it is scaled itself.
- **Gripper:** the HX-12H converts through its 10.15 mm pinion to 116 N. Its damping comes from the real
  saturated speed (3870 ticks/s), and the jaw pads use a direct contact stiffness.
- **Setpoint:** `set_action` sets a target, and each physics substep moves the actuator setpoint toward it.
  - Speed: at most `max_speed_ticks_s` (3413 ticks/s for the arm, the 0.2 s/60° = 5.24 rad/s HX spec;
    3870 for the gripper).
  - Acceleration: at most `max_accel_ticks_s2` (40k ticks/s² on the arm, none on the gripper). Without the
    cap, the stiff arm's jerk shakes the cube out of the scripted grasp (pick-place 0/20).

  Both caps are `NexArmSimConfig` and `--env.*` options. The acceleration cap is the lowest value that no
  longer distorts the replay of the real demos: at 20k the fitted time constants shrink to make up for it
  (holdout arm RMSE 13.0 raw units), while 40k and no cap both reach 11.8.

- **Observations:** `NexArmSim` and the gym envs report joint positions in whole raw ticks, like the real
  servos. With domain randomization on, each arm servo also rests up to 6 ticks off its command for the
  episode (`DomainRandomizationRanges.servo_offset_ticks`; the real follower rests 2–9 ticks off, median per
  joint), and the gym envs draw the action delay per episode within one step of the configured one, as the
  dataset generators do.

The Isaac Lab twin (`sim/isaac_lab/`) mirrors the joint and drive values, but it has no setpoint speed or
acceleration limiter yet, so its arm moves faster than this model.

Measured with the default config: arm joints reach 2500–3200 ticks/s, a full gripper stroke takes 0.5 s, and
the arm holds grasp poses within about 1 mrad. `hx_servo_v2` replaced `hx_servo_v1` (time constants
0.055–0.112 s from a first-order fit that ignored the setpoint caps, and a 20k acceleration cap), which lagged
the real arm. Before `hx_servo_v1` the arm was a soft PD with no speed limit:
joints ran at 4500–8200 ticks/s, the gripper closed in one frame, and the arm sagged about 13 mrad. Sim
datasets, policies and calibrations made under another model saw different dynamics. Calibrations are refused, and
appending to an older dataset warns. Numbers and method: `plans/261014-1423-nexarm-sim-fidelity/reports/servo-baseline.md`.

When a physical leader is used, its side of the pipeline does use the Hiwonder
firmware:

```text
physical leader arm
  -> leader ESP32 firmware
  -> CMD 96 position read over USB
  -> NexArmLeader.map_leader_to_follower()
  -> NexArmSim
  -> MuJoCo
```

The existing leader mapping mirrors `shoulder_lift` and maps the useful gripper
range before the command reaches the simulator. Do not run two programs against
the same leader serial port at the same time.

## Model files

Every model loads from one tree, with no symlinks, from any working directory:

- `description/mjcf/nexarm.xml` contains the robot, inertias, joints, limits,
  six position actuators, the jaw equality constraint, wrist camera, and primitive
  contact geometry.
- `description/mjcf/scene.xml` includes the robot and the workcell and adds the
  front and top cameras, floor, lighting, red cube, and green target zone.
  `description/mjcf/bowl_stack_scene.xml` is the three-bowl scene. Both scenes
  match the real workcell's look: oak tabletop (`assets/textures/table_oak.png`,
  written by `make_table_texture.py`; the `table` material sets its colour),
  diffuse ceiling light with soft shadows, and bowl colours taken from the front
  camera of `thanhkt/nexarm_stack_bowls_20fps`. The `top` camera's renders get
  the RealSense colour cast from `calibration/camera_color.json`
  (`tools/nexarm/fit_camera_color.py`).
- `description/mjcf/workcell.xml` holds the fixtures around the arm (mounting
  plate, rails, frame, panels, plate clamps), synced from the SolidCraft workcell
  `../hardware/nexarm_ws/workspace.sc`. A Fusion merge (section 11) overwrites it.
- `description/urdf/nexarm.urdf` and `nexarm.urdf.xacro` describe the same robot
  for Isaac Sim and ROS, with the MJCF collision boxes and joint dynamics.
- `isaac_lab/nexarm_scene.json` describes the scene around the robot (workcell,
  cameras, bowls, task) for Isaac Lab. `isaac_lab/build_isaac_assets.py` derives it
  and the URDF collisions from the MJCF.
- `curobo/nexarm.yml` is the [cuRobo](https://github.com/NVlabs/curobo) robot
  config built from the URDF: collision spheres fitted to its collision boxes, the
  jaws locked open, and the jaw pad center as the `pinch_frame` tool. Its header
  lists how it was made. `../examples/nexarm/compare_curobo_ik.py` checks its IK
  against the bowl generator's `solve_ik_jaw` on the stack-bowls grasp targets
  (`uv sync --extra curobo`, Linux and an NVIDIA GPU only). Its `attached_object`
  link holds a carried bowl's spheres for `../examples/nexarm/curobo_planning.py`,
  the planner behind `generate_stack_bowls_dataset.py --planner curobo`. Refit it
  when the URDF collision boxes change.
- `assets/meshes/visual/` is the only mesh folder. The MJCF points at it with
  `meshdir="../../assets/meshes/visual"` and the URDF with relative mesh paths.
  The meshes are visual-only because using the complete meshes for contact
  produced unstable overlapping convex hulls. All three bowls share `bowl.stl`.
- `fusion_export/` is not tracked: it is where a Fusion export stages its meshes
  and `fusion_extract.json` before `apply_fusion_extract.py` merges them.
- `run_export.py` extracts meshes, inertials and the workcell from Fusion, and
  `apply_fusion_extract.py` merges them into the committed models (section 11).
- `../packages/lerobot_robot_nexarm/src/lerobot_robot_nexarm/nexarm_sim/` contains the LeRobot simulation backend
  and `NexArmSim` robot implementation. `pick_place_task.py` adds the optional
  seeded single-arm task without changing the six-feature robot contract.
- `../examples/nexarm/simulate.py` launches the viewer and optional leader
  control loop.
- `../examples/nexarm/pick_place_sim.py` launches the seeded pick/place test.

The model declares a 2 ms physics timestep. The simulator rounds that to a whole
number of physics steps per control frame and then shrinks the timestep so the
frame is covered exactly: at the default 20 Hz control rate each action advances
25 steps of exactly 2 ms (at 30 Hz it would be 17 steps of 1/510 s, about 1.96 ms),
so simulated time per frame equals the 1/fps timestamp stored in datasets.

`nexarm_mount` recenters the Fusion assembly around the base axis and provides
one transform for placing the complete robot in a larger scene. Arm joints use
damped, actuated defaults; the lightweight jaw joints use separate defaults so
pinion-scale inertia cannot lock the gripper. Non-adjacent primitive
self-collision is enabled, while explicit exclusions cover connected link pairs.

## Joint and action mapping

The simulated robot exposes the same LeRobot keys as the physical follower:

| LeRobot feature     | MuJoCo joint               | Raw input | MuJoCo joint range (clamp) | Reachable raw |
| ------------------- | -------------------------- | --------: | -------------------------: | ------------: |
| `shoulder_pan.pos`  | `joint_1_base_to_link_1`   |    0-4095 |  -2.356194 to 2.356194 rad |      512-3584 |
| `shoulder_lift.pos` | `joint_2_link_1_to_link_2` |    0-4095 |  -2.094395 to 2.094395 rad |      683-3413 |
| `elbow_flex.pos`    | `joint_3_link_2_to_link_3` |    0-4095 |  -2.356194 to 2.356194 rad |      512-3584 |
| `wrist_flex.pos`    | `joint_4_link_3_to_link_4` |    0-4095 |  -1.745329 to 1.745329 rad |      910-3186 |
| `wrist_roll.pos`    | `joint_5_link_4_to_link_5` |    0-4095 |  -3.141593 to 3.141593 rad |        0-4095 |
| `gripper.pos`       | `right_jaw_slide_joint`    | 1195-2833 |              0 to 0.0255 m |     1195-2833 |

Arm joints use the HX-series bus servo constant (4096 ticks per revolution around the
2048 center; the servo model of each joint is listed in
[`hardware/README.md`](../hardware/README.md#servo-per-joint)), the same scale as the physical follower. The MuJoCo joint range
only clamps, like a hard stop, so raw values outside "Reachable raw" saturate:

```text
angle_rad = clamp((raw - 2048) * 2*pi / 4096, joint_min, joint_max)
raw       = 2048 + angle_rad * 4096 / (2*pi)
```

The gripper maps its raw range linearly and inverted onto the jaw slide joint
(not `gripper_pinion_joint`), so raw `2833` is closed and raw `1195` fully open:

```text
slide_m = slide_min + (2833 - raw) / (2833 - 1195) * (slide_max - slide_min)
```

One implementation, `packages/lerobot_robot_nexarm/src/lerobot_robot_nexarm/motors/mujoco_mapping.py`
(`raw_to_joint_position` / `joint_position_to_raw`), is shared by the simulator
backend and `NexArmKinematicsDynamics`. It reads the MuJoCo joint range, not the
actuator `ctrlrange`, so kinematics-only models work too. Datasets and
calibrations produced with the earlier per-joint linear stretch over
`ctrlrange` encode different angles and must be regenerated.

The five arm joints reset to raw position `2048` (0 rad plus the joint mapping's offset, see below). The gripper resets to
`2833`, the closed position. An equality constraint moves the left jaw in the opposite direction,
giving 51 mm of total additional jaw travel.

The pinion remains in the visual model but is fixed to the gripper body. A
246:1 pinion-to-slide equality made the constraint poorly conditioned without
improving manipulation physics, so jaw motion is represented by the two linear
slides only.

The tick scale matches the servo, and the joints are assumed to be
direct-drive. The CAD zero is the real follower's Home pose: an L with the
upper-arm tube vertical and the forearm and gripper horizontal, pointing forward,
with the jaws closed (`servo_4096_v2`; `v1` data used an earlier CAD zero with the
arm bent differently and must be regenerated). The servo signs and small zero
errors of a real arm differ from the CAD, so the sim applies a measured joint
mapping on top of the formula above:
`qpos = sign * (raw - 2048) * 2*pi / 4096 + offset_rad` per arm joint.

The standard mapping, [`calibration/joint_mapping.json`](calibration/joint_mapping.json),
was measured on the owner's follower with `tools/nexarm/probe_joint_mapping.py`
(version `servo_4096_v2+probe-607a0f442b09`). It is the default of the sim robot
(`--robot.joint_mapping_path`), the gym env (`--env.joint_mapping_path`), both
dataset generators (`--joint-mapping`), `tools/nexarm/calibrate_sim.py` and
`SimCalibration`, and the published sim dataset
`thanhkt/nexarm_stack_bowls_sim_mapped` was generated with it. So raw `2048` lands
on the CAD pose plus that file's offsets, not on the CAD pose itself. Re-measure
the mapping only for another arm or after re-assembly, then pass your file to
those flags, as described in
[Calibration, Step 0](../docs/guides/calibration.md#step-0-before-you-start). Each
mapping gets its own version, so calibrations and datasets made under a
different mapping (including the identity mapping, `servo_4096_v2`, of the earlier
sim datasets) are refused instead of mixed.

## 1. Install

From the repository root:

```bash
uv sync --locked
```

For a physical leader, recording, and visualization tools:

```bash
uv sync --locked --extra core_scripts
```

Confirm the model loads:

```bash
uv run python -c 'import mujoco; m=mujoco.MjModel.from_xml_path("sim/description/mjcf/scene.xml"); print(f"actuators={m.nu}, cameras={m.ncam}, geoms={m.ngeom}")'
```

Expected output includes six actuators and three cameras (front, top, wrist).

## 2. Play using MuJoCo sliders

```bash
uv run python examples/nexarm/simulate.py
```

Use the MuJoCo viewer's Control panel to move the six position actuators. The
red cube is a free dynamic object and the invisible simplified robot collision
bodies can contact it.

You can load a different scene explicitly:

```bash
uv run python examples/nexarm/simulate.py --model sim/description/mjcf/scene.xml --fps 20
```

For the repeatable single-arm test, use:

```bash
uv run python examples/nexarm/pick_place_sim.py --seed 0
```

Move the red cube into the green zone, open the gripper, and leave the cube
stable for 0.5 seconds. Add `--auto-reset` to start the next deterministic seed
after success, drop, or timeout.

## 3. Control MuJoCo with the physical leader

Find the leader serial port:

```bash
uv run lerobot-find-port
```

Linux example:

```bash
uv run python examples/nexarm/simulate.py --leader-port /dev/ttyUSB0 --fps 20
```

Windows example:

```powershell
uv run python examples/nexarm/simulate.py --leader-port COM18 --fps 20
```

This command opens the MuJoCo viewer, reads the physical leader through the
Hiwonder protocol, applies the existing leader-to-follower mapping, and sends
the result to `NexArmSim`. It does not connect to or power the physical follower.

## 4. Use standard LeRobot teleoperation

The standard CLI is useful when camera observations should be sent to Rerun:

```bash
uv run lerobot-teleoperate \
  --robot.type=nexarm_sim \
  --robot.id=nexarm_sim \
  --robot.model_path=sim/description/mjcf/scene.xml \
  --robot.fps=20 \
  --teleop.type=nexarm_leader \
  --teleop.id=nexarm_leader \
  --teleop.port=/dev/ttyUSB0 \
  --display_data=true
```

This path renders the `front`, `wrist` and `top` camera observations but does not open
the interactive MuJoCo viewer. Use `examples/nexarm/simulate.py` when the main
goal is visually playing with the scene.

## 5. Generate a LeRobot dataset entirely in simulation

No physical follower or leader is required. The generator uses damped
least-squares IK, moves through approach/grasp/lift/transfer/release waypoints,
and writes only episodes that pass `NexArmPickPlaceTask`'s physical success
gate:

```bash
MUJOCO_GL=egl uv run python examples/nexarm/generate_sim_dataset.py \
  --repo-id=local/nexarm_sim_pick_place \
  --root=outputs/datasets/nexarm_sim_pick_place \
  --episodes=20 \
  --max-attempts=60
```

Each accepted episode contains the six raw NexArm state values, the six raw
NexArm actions, and 640 x 480 `front`, `wrist` and `top` camera videos at 20 FPS,
with `robot_type="nexarm_follower"` like a real recording. Seeds randomize the
cube and target poses, failed IK or manipulation attempts are discarded, and the
command exits nonzero if it cannot produce the requested accepted episode count.
`generation_report.json` records the accepted seeds, rejection reasons,
camera/FPS contract, and model SHA-256 so a dataset can be reproduced against
the same scene; `generation_episodes.jsonl` logs one line per attempt.

Domain randomization, calibration, held-out splits, multi-GPU workers and
`--resume` are described in
[the pipeline guide, section 1a](../docs/guides/pipeline.md#1a-simulation-scripted-demonstrations);
`generate_stack_bowls_dataset.py` accepts the same options. Both generators
use the standard joint mapping by default. Datasets and calibrations made under
another mapping (before the servo-constant formula, or with the identity
mapping before the standard one became the default) encode different angles
and must be regenerated. For stack bowls, the published dataset
`thanhkt/nexarm_stack_bowls_sim_mapped` (300 episodes, 20 fps) is the one to
train on; see
[Sim training](../docs/guides/sim-training.md#the-published-simulation-dataset).

Use a small image-backed dataset to verify a new machine before committing to
full-resolution video rendering:

```bash
MUJOCO_GL=egl uv run python examples/nexarm/generate_sim_dataset.py \
  --repo-id=local/nexarm_sim_smoke \
  --root=outputs/datasets/nexarm_sim_smoke \
  --episodes=1 \
  --max-attempts=3 \
  --camera-width=96 \
  --camera-height=96 \
  --no-video
```

`--no-video` still stores every camera stream, but keeps individual images
instead of encoding MP4 shards. A fresh run on an existing `--root` is an
error, which prevents an accidental mixture of schemas, resolutions, or
partially generated runs. To extend a dataset, rerun with `--resume` (also with
`--workers`/`--gpus`): it checks that the features still match and continues
after the last seed logged in `generation_episodes.jsonl`, which it requires.

### Record with the physical leader later

Set a Hub-compatible repository ID even when keeping the dataset local:

```bash
uv run python examples/nexarm/record_collection.py \
  --robot.type=nexarm_sim \
  --robot.id=nexarm_sim \
  --robot.model_path=sim/description/mjcf/scene.xml \
  --robot.fps=20 \
  --teleop.type=nexarm_leader \
  --teleop.id=nexarm_leader \
  --teleop.port=/dev/ttyUSB0 \
  --dataset.repo_id=YOUR_HF_USERNAME/nexarm_sim_pick_cube \
  --dataset.single_task="Pick up the red cube" \
  --dataset.num_episodes=20 \
  --dataset.episode_time_s=15 \
  --dataset.reset_time_s=10 \
  --dataset.push_to_hub=false \
  --display_data=true
```

The dataset contains six raw joint state values, six raw action values, and the
front, wrist and top RGB streams. `record_collection.py` takes the `lerobot-record`
flags, appends `_YYYYMMDD_HHMMSS` to the repo id and prints the final `Dataset repo_id:` and `Dataset root:`
(under `~/.cache/huggingface/lerobot/`); pass those to visualization, replay
and training. A fixed `--dataset.root` is not timestamped and fails with
`FileExistsError` on the second run, so leave it unset or make it unique per
session.
`NexArmPickPlaceTask.reset(seed=...)` provides
repeatable cube and target randomization for custom recording loops. The
standard `lerobot-record` command still calls `NexArmSim.reset()` directly, so
it does not opt into task randomization automatically.

## 6. Inspect the generated camera video, state, and actions

Install the local dataset viewer:

```bash
uv sync --locked --extra dataset_viz
```

The full NexArm profile from [install guide](../docs/getting-started/install.md#dependency-profiles) already
includes it; add `--extra dataset_viz` to your existing extras rather than
syncing it alone, because `uv sync` removes extras you do not list.

Open episode 0 in Rerun:

```bash
uv run lerobot-dataset-viz \
  --repo-id=local/nexarm_sim_pick_place \
  --root=outputs/datasets/nexarm_sim_pick_place \
  --episode-index=0
```

`lerobot-dataset-viz` decodes with TorchCodec when it is installed. If TorchCodec is installed but
cannot decode the videos (a common Windows case), open the episode with PyAV instead:

```bash
uv run python -c "from lerobot.datasets import LeRobotDataset; from lerobot.scripts.lerobot_dataset_viz import visualize_dataset; visualize_dataset(LeRobotDataset('local/nexarm_sim_pick_place', root='outputs/datasets/nexarm_sim_pick_place', episodes=[0], video_backend='pyav'), episode_index=0)"
```

Rerun shows every camera stream next to the six state and six action curves, so
use it to find blurred frames, control lag, bad demonstrations, and inconsistent
end states before training. Save a portable Rerun recording instead of opening
the viewer immediately with:

```bash
uv run lerobot-dataset-viz \
  --repo-id=local/nexarm_sim_pick_place \
  --root=outputs/datasets/nexarm_sim_pick_place \
  --episode-index=0 \
  --save=1 \
  --output-dir=outputs/dataset_visualizations
```

The encoded source camera videos are under
`outputs/datasets/nexarm_sim_pick_place/videos/`. LeRobot v3 may concatenate
multiple episodes into an MP4 shard, so `lerobot-dataset-viz` is the reliable
way to seek one episode using its metadata. If the dataset was pushed to the
Hub, paste its repository ID into the
[LeRobot Dataset Visualizer](https://huggingface.co/spaces/lerobot/visualize_dataset).

## 7. Replay a recorded episode

```bash
uv run lerobot-replay \
  --robot.type=nexarm_sim \
  --robot.id=nexarm_sim \
  --robot.model_path=sim/description/mjcf/scene.xml \
  --dataset.repo_id=local/nexarm_sim_pick_place \
  --dataset.root=outputs/datasets/nexarm_sim_pick_place \
  --dataset.episode=0
```

Replay is a useful action-contract test: the same dataset action keys can be
sent to `nexarm_sim`, and a simulation dataset can later be tested cautiously
against `nexarm_follower` after joint calibration is verified.

## 8. Train an ACT policy

After checking the recorded camera frames and actions:

```bash
uv run lerobot-train \
  --dataset.repo_id=local/nexarm_sim_pick_place \
  --dataset.root=outputs/datasets/nexarm_sim_pick_place \
  --policy.type=act \
  --policy.device=cuda \
  --output_dir=outputs/train/act_nexarm_sim \
  --job_name=act_nexarm_sim \
  --batch_size=8 \
  --trackio.enable=false \
  --policy.repo_id=YOUR_HF_USERNAME/act_nexarm_sim
```

Use `--policy.device=mps` on Apple silicon or an appropriate CPU/device setting
when CUDA is unavailable.

## 9. Run a policy in MuJoCo

For a quick autonomous test without recording a dataset:

```bash
uv run lerobot-nexarm-rollout \
  --strategy.type=base \
  --policy.path=outputs/train/act_nexarm_sim/checkpoints/last/pretrained_model \
  --robot.type=nexarm_sim \
  --robot.id=nexarm_sim \
  --robot.model_path=sim/description/mjcf/scene.xml \
  --robot.fps=20 \
  --task="Pick up the red cube" \
  --duration=60 \
  --display_data=true \
  --rerun_save_path=outputs/rollouts/act_nexarm_sim.rrd
```

`base` runs the policy autonomously and exits after `--duration` seconds. It
does not save a dataset. `--display_data=true` streams the simulated camera
observations to Rerun; it does not open the interactive MuJoCo viewer.
`lerobot-nexarm-rollout` is `lerobot-rollout` plus `--rerun_save_path`, which
preserves the visual trace so it can be opened again with
`uv run rerun outputs/rollouts/act_nexarm_sim.rrd`.

To record the policy rollout as an evaluation dataset, switch to `sentry` and
provide a dataset destination:

```bash
uv run lerobot-rollout \
  --strategy.type=sentry \
  --policy.path=outputs/train/act_nexarm_sim/checkpoints/last/pretrained_model \
  --robot.type=nexarm_sim \
  --robot.id=nexarm_sim \
  --robot.model_path=sim/description/mjcf/scene.xml \
  --robot.fps=20 \
  --dataset.repo_id=YOUR_HF_USERNAME/eval_nexarm_sim \
  --dataset.root=outputs/datasets/eval_nexarm_sim \
  --dataset.single_task="Pick up the red cube" \
  --duration=60 \
  --display_data=true
```

This is policy rollout through the LeRobot `Robot` interface. It does not run
the seeded task success gate or produce comparable policy metrics; use the
benchmark command below for that. Inspect this evaluation dataset with the same
`lerobot-dataset-viz` command from step 6, changing `--repo-id` and `--root`.

## 10. Benchmark ACT, pi0, and SmolVLA

Install the policy-specific server dependencies once:

```bash
uv sync --locked --extra dataset --extra pi --extra smolvla
```

On a machine with the full NexArm profile, add `--extra pi --extra smolvla` to
that line instead (see [the install guide](../docs/getting-started/install.md#dependency-profiles)).

Pass each trained checkpoint with a unique label. Policies are loaded one at a
time so large VLA checkpoints do not remain together in GPU memory:

```bash
MUJOCO_GL=egl uv run lerobot-nexarm-sim-benchmark \
  --policy act=outputs/train/act_nexarm_sim/checkpoints/last/pretrained_model \
  --policy pi0=outputs/train/pi0_nexarm_sim/checkpoints/last/pretrained_model \
  --policy smolvla=outputs/train/smolvla_nexarm_sim/checkpoints/last/pretrained_model \
  --episodes=20 \
  --device=cuda \
  --output-dir=outputs/nexarm_sim_benchmark
```

Its flags, outputs, metrics and checkpoint requirements are described in
[the pipeline guide, section 4](../docs/guides/pipeline.md#4-benchmark). The gym
environment (`--env.type=nexarm`) exposes the benchmark's calibration, delay and
randomization options as `--env.calibration_path`, `--env.action_delay_steps`
and `--env.enable_domain_randomization`.

## 11. Re-export from Fusion 360

The Fusion design is the source of truth for the arm's geometry and mass. The
committed `workcell.xml` is newer than the Fusion workcell: it comes from SolidCraft
(`hardware/nexarm_ws/workspace.sc`), so restore `workcell.xml`, the `nexarm_mount`
height and the `top` camera after a merge unless the Fusion workcell matches. The
committed MJCF and URDF are the source of truth for everything tuned by hand
(actuator gains and force limits, contacts, materials, sensors, keyframes), so the
export does not regenerate them. It runs in two steps:

1. `sim/exporter/fusion_export_all.py` runs inside Fusion. It stages one STL per
   robot body and `fusion_extract.json` in `sim/fusion_export/`, all in the arm
   frame (the `base_link` component frame), whatever the arm's placement in the
   assembly.
2. `sim/apply_fusion_extract.py` checks the extract, merges it into
   `sim/description/` and copies the staged meshes into `sim/assets/meshes/visual/`.
   It then runs `sim/isaac_lab/build_isaac_assets.py`, which copies the result to the
   URDF collisions and `sim/isaac_lab/nexarm_scene.json`. Rebuild the Isaac USDs
   afterwards with `sim/isaac_lab/build_usd.py`.

With Fusion open on the design and the MCP add-in running:

```bash
uv run python sim/run_export.py                                   # extract + merge into this checkout
uv run python sim/run_export.py --sim-dir /tmp/trial --skip-apply # extract only, somewhere else
uv run python sim/apply_fusion_extract.py --check                 # validate an extract without writing
```

From WSL, `run_export.py` converts the output path with `wslpath` for Fusion.

The design must contain:

- occurrences ending in `base_link:1`, `link_1:1` … `link_5:1`,
  `link_6:1+gripper_base:1`, `link_6:1+pinion_gear:1`, `link_6:1+left_jaw:1`,
  `link_6:1+right_jaw:1` and `cam_mount:1`;
- joints named `joint1` … `joint5`, `gripper_base_joint`, `left_jaw_joint` and
  `right_jaw_joint` (the older `joint_1_base_to_link_1`-style names also work),
  all at value 0, with value 0 being the real Home pose (raw `2048` on every arm
  servo, gripper closed at raw `2833` with the jaws touching);
- a `workbench` occurrence whose top face is the table surface, and optionally a
  `d435i` occurrence for the overhead camera (lens along its -Z, sensor bar along
  its X) and a `C270` mount occurrence for the front webcam.

The merge refuses an extract whose joint axes or axis lines differ from the
committed MJCF by more than 1 mm (the raw-to-joint mapping and calibrations
depend on them), or whose centres of mass fall outside their meshes. If it passes,
it updates every body's mass, centre of mass and inertia in the MJCF, URDF and
xacro, raises `nexarm_mount` so the tabletop is z = 0, writes `workcell.xml` from
the box-shaped fixtures (non-box bodies are listed and skipped), includes it in
every scene, and places the `top` camera (RealSense D435i) at the Fusion camera,
looking straight down. The image has the open front of the enclosure at the top
and the back wall at the bottom, as on the real rig.

The `front` camera (Logitech C270) keeps its pose in the scene files: the top
left of the enclosure, looking back at the arm. The merge does not move it, even
though the extract still reports the Fusion C270 mount, because that mount does
not sit where the real webcam does.

Each camera's `fovy` lives in the scene files and is kept by the merge. `front`
uses 37.6 degrees: the C270's 55-degree diagonal (720p) gives 48.8 degrees
horizontal, and a 640 x 480 stream of the 4:3 sensor keeps that width. `top`
(RealSense D435i colour stream at 640 x 480) uses 42.6 degrees, from the nominal
`fy` of 615 px. Read the camera's own `fy` with `tools/nexarm/realsense_fovy.py`
on the robot PC and use the `fovy` it prints. Aligning each camera with the real
one is in [Calibration, Step 7](../docs/guides/calibration.md#step-7-align-the-cameras).

The merge also refits the arm-link collision boxes from the exported meshes
(`COLLISION_BOXES` in `apply_fusion_extract.py`): one box for `base_link`,
`link_1`, `link_4` and `link_5`, an oriented box for `link_3`, three oriented
boxes for `link_2` and two for `cam_mount`. They enclose every mesh vertex. The
jaw pads (`finger_collision`) are tuned for grasping and stay hand-maintained.
Re-run the validation tests after a refit; the scripted stack-bowls and
pick-place generators should still succeed on fixed seeds.

## 12. Validate after model or controller changes

Run the focused simulation tests:

```bash
uv run --locked --extra test pytest tests/robots/test_nexarm_sim.py -q
```

The tests verify:

- raw servo value to MuJoCo control conversion and reverse conversion;
- simulation stepping and the front, wrist and top camera outputs;
- the same six LeRobot features as the physical follower;
- active damping, friction loss, armature, and collision masks;
- increasing jaw separation for the documented open command;
- stable two-jaw contact with the 20 mm task cube.

Run the style check for the simulation implementation:

```bash
uv run --locked --extra dev ruff check packages/lerobot_robot_nexarm/src/lerobot_robot_nexarm/nexarm_sim examples/nexarm/simulate.py tests/robots/test_nexarm_sim.py
```

## 13. Troubleshooting

**The model file is missing:** Re-export from Fusion or pass an explicit
`--robot.model_path`. The default is `sim/description/mjcf/scene.xml`.

**The Controls panel is empty:** Load `scene.xml` or `nexarm.xml` from
`description/mjcf/`. A model without the six `<position>` actuators cannot expose
control sliders.

**The robot shakes or explodes:** Keep detailed STL geometry visual-only. Check
for overlapping primitive collision bodies, invalid inertias, excessive gains,
or a collision shape intersecting the floor at the reset pose.

**A camera is reported missing:** The default `camera_names` are `front`,
`wrist` and `top`. All must exist in the loaded MJCF, or pass a different configured
camera list.

**The leader times out:** Confirm the correct serial port, 1 Mbps support,
power, USB permissions, and that no second process has opened the port.

**A physical joint moves in the opposite direction:** Stop sim-to-real testing
and measure the real follower mapping ([Calibration, Step 0](../docs/guides/calibration.md#step-0-before-you-start)).
Correct the per-joint direction/zero mapping instead of changing the CAD axis
only to hide a controller mismatch.

**Running without a desktop:** The interactive viewer needs a display. For
offscreen LeRobot camera rendering on a Linux server, set `MUJOCO_GL=egl` and
use record or rollout without launching `examples/nexarm/simulate.py`.

## Remaining work for a high-fidelity simulator

1. Confirm on hardware that the physical follower's raw zero and direction
   match the simulation for all six joints (especially `shoulder_lift`).
   `calibrate_sim.py` already fits latency and the per-joint time constant (gain with
   `--fit-kp`, damping and friction with `--fit-friction`) from real recordings (see `docs/guides/calibration.md`).
2. Identify servo deadband and backlash. The servo model above covers torque, speed, acceleration and
   stiffness; `motion_speed` caps nothing on the real arm, so it is not modelled.
3. Add sensor noise and physical friction measurements; control delay, camera
   alignment and visual/dynamics/object randomization already exist.
