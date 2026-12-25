# 🛠️ NexArm Hardware & Sim-to-Real Reliability Specifications

This directory provides mechanical guidelines, 3D printing recommendations, and physical reliability protections for the **Hiwonder NexArm 6-DOF robot**, designed to ensure robust physical rollouts and repeatable Sim-to-Real policy transfer (modeled after the `reBot-DevArm` design standards).

---

## 📋 Table of Contents

- [1. 3D-Printable Brackets & Cable Management](#1-3d-printable-brackets--cable-management)
- [2. Standard Wrist Camera Mount Specifications](#2-standard-wrist-camera-mount-specifications)
- [3. Operational Envelope & Thermal Protection Guidelines](#3-operational-envelope--thermal-protection-guidelines)
- [4. Power Supply & Electrical Recommendations](#4-power-supply--electrical-recommendations)

---

## 1. 3D-Printable Brackets & Cable Management

NexArm uses daisy-chained 3-pin serial bus cables connecting six HX-series bus servos (4096 ticks/turn). During high-speed rollouts and continuous teleoperation, cable twisting and connector chafing represent a common failure mode.

### Servo per joint

The follower mixes three HX models. This table is the reference for the other docs; the simulation models the same split (servo classes `hx65hm`, `hx30hm` and `hx12h` in `sim/description/mjcf/nexarm.xml`).

| Servo ID | Joint           | Servo   | Stall torque (sim) |
| -------: | :-------------- | :------ | -----------------: |
|        1 | `shoulder_pan`  | HX-30HM |           2.94 N·m |
|        2 | `shoulder_lift` | HX-65HM |           6.37 N·m |
|        3 | `elbow_flex`    | HX-30HM |           2.94 N·m |
|        4 | `wrist_flex`    | HX-30HM |           2.94 N·m |
|        5 | `wrist_roll`    | HX-12H  |           1.18 N·m |
|        6 | `gripper`       | HX-12H  |           1.18 N·m |

### Recommended 3D-Printed Parts:

| Component                                                        | Function                                                                                                        | Recommended Material | Print Settings                       |
| :--------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------- | :------------------- | :----------------------------------- |
| **Joint 1 Base Harness Clip**                                    | Anchors the bus harness to the base plate to prevent wire strain on Joint 1 yaw rotations.                      | ABS / PETG           | 0.2mm layer, 35% infill              |
| **Link 2/3 Middle Cable Channel**                                | Guides the serial bus cable along Link 2 without sagging into the elbow pinch point.                            | PLA / PETG           | 0.2mm layer, 20% infill              |
| **Wrist Cable Restraint (Joint 4/5)**                            | Secures the wiring loop entering the wrist roll servo (Joint 5) and gripper.                                    | ABS                  | 0.2mm layer, 40% infill              |
| **Desktop G-Clamp Reinforcement Plate**                          | Flat mounting base with screw holes for 4-inch/6-inch desktop G-clamps to prevent base wobble.                  | PLA / PETG           | 0.2mm layer, 50% infill              |
| **Base Plate Edge Clamp** ([files](robot_plate_clamp/README.md)) | Four clamps hold the robot base plate on the 2020 rails: M5 into the rail, M4 through the plate's corner holes. | PETG                 | 0.2mm layer, 50% infill, no supports |
| **D435i Pan-Tilt Mount** ([files](d435i_mount/README.md))        | Holds the RealSense D435i on 2020 extrusion with knob-locked pan and tilt.                                      | PETG / PLA           | 0.2mm layer, 40% infill, no supports |

---

## 2. Standard Wrist Camera Mount Specifications

In imitation learning (ACT, Diffusion Policy, SmolVLA), the relative extrinsic pose between the wrist camera and the gripper center must be rigid and repeatable between the physical table and the simulation model (`sim/description/mjcf/nexarm.xml`).

### Supported Sensors & Coordinate Targets:

The `wrist` camera is a USB (UVC) webcam streaming 640×480 RGB, opened through OpenCV like the `front` camera (`--wrist-cam`, see [Hardware quickstart](../docs/getting-started/hardware.md)). Depth is not used.

- **Sensor**: a small UVC webcam, e.g. a 32×32 mm module.
- **Mount Location**: on the printed `cam_mount` bracket on the Link 5 wrist roll collar, looking at the jaws.
- **Optical Center Offset**: `pos="0.53937 -0.205316 0.379929"` (the `wrist` camera in `sim/description/mjcf/nexarm.xml`).
- **Lens**: the simulated camera is a 120° diagonal wide-angle lens: `fovy="92.2"` at 640×480, about 108° horizontal (the derivation is next to the camera in `nexarm.xml`). Pick a webcam close to that, with low distortion; MuJoCo renders an ideal pinhole, so a fisheye lens will not match.
- **Field of view is not measured yet**: `fovy="92.2"` is a nominal value, not taken from the real webcam. To measure it, calibrate the webcam at 640×480 with a printed checkerboard (OpenCV `calibrateCamera` or any camera-calibration app) to get `fy`, convert it with `uv run python tools/nexarm/realsense_fovy.py --height 480 --fy <fy>` (its offline mode needs no RealSense), set the printed `fovy` on the `wrist` camera, and check the overlay as in [Calibration, Step 7](../docs/guides/calibration.md#step-7-align-the-cameras).
- **Weight**: < 25 grams (preserves payload capacity of wrist joints 4 & 5). The sim's `cam_mount` mass (0.1 kg) is an estimate pending weighing.

---

## 3. Operational Envelope & Thermal Protection Guidelines

Empirical testing on high-torque serial bus servos (the HX-series servos [listed above](#servo-per-joint)) demonstrates that holding static poses under load causes rapid coil temperature buildup.

### Recommended Operating Constraints:

1. **Maximum Workspace Reach**:
   - Total kinematic reach: ~500 mm from the shoulder-lift axis (joint 2), arm stretched. In `sim/description/mjcf/nexarm.xml` the joint axes give 0.228 m (shoulder to elbow) + 0.145 m (elbow to wrist flex) + 0.123 m (wrist flex to `pinch_site`) = 0.496 m, and the jaw tips reach about 0.505 m.
   - **Recommended (comfortable) working radius**: $\le 70\%$ of reach (**~350 mm**).
   - Operating at 100% reach places maximum cantilever load on Joint 2 (shoulder lift), dramatically increasing motor current.

2. **Maximum Safe Payload**:
   - Nominal dynamic payload: **$\le 300\text{ g}$**.
   - Maximum instantaneous payload: **$500\text{ g}$**.

3. **Software Idle Thermal Protection**:
   - `NexArmFollowerConfig` defaults to `idle_timeout_s = 20.0`.
   - When the arm is stationary between teleoperation episodes or evaluation rollouts for $> 20$ seconds, the driver automatically disengages holding torque to keep servo temperatures below 60°C.
   - Any new command (`send_action`) instantly re-engages torque without manual intervention.

4. **Continuous Duty Cycle**:
   - After **30 minutes** of continuous evaluation, allow a **5-minute resting interval** to extend servo gear and motor life.

---

## 4. Power Supply & Electrical Recommendations

- **Voltage**: **DC 11.1V – 12.0V** regulated.
- **Current Rating**: Minimum **5A**, recommended **8A – 10A** power supply (e.g. MeanWell LRS-100-12 or 3S LiPo battery).
- **Wiring**: Ensure power ground and USB serial ground are common to prevent logic packet corruption on the 1 Mbps bus.
