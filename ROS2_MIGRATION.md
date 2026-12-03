# Windows/NeuraPy → ROS 2 migration

`main` is the ROS 2 version: it ports Scratch Robot Blocks from **Windows + NeuraPy** to
**Ubuntu + ROS 2**. The Windows version is frozen and stays usable:

| | Windows version | ROS 2 version |
|---|---|---|
| Git | branch `windows-neurapy` (frozen, commit `63dd3ba`, 2 Dec 2026) | branch `main` |
| PC | Windows lab PC | Ubuntu lab PC (`robotikag-Precision-5820-Tower`) |
| OS | Windows | Ubuntu 22.04 |
| Isaac Sim | 6.2 | 5.1.0 (6.2 needs NVIDIA driver ≥ 595.58; PC has 580.178) |
| Python in Isaac | 3.12 | 3.11 |
| Robot connection | NeuraPy 5.1.105 (Python lib) | NEURA's official ROS 2 driver (`neura_ros2`, C++ comm stack) |
| ROS | — | ROS 2 Humble |

To use the Windows version: `git checkout windows-neurapy`.

---

## 1. What changes and what stays

The extension already sends **all real-robot motion through one class**
(`NeuraPyBackend`). The port replaces that class and the NeuraPy "reader"
connection; the editor, blocks, runner, simulation and safety workflow stay.

```
Windows:  blocks UI → runner.py → NeuraPyBackend → NeuraPy ─────────────────→ LARA 8
ROS 2:    blocks UI → runner.py → RosBackend     → ROS 2 → neura_driver ─────→ LARA 8
```

| Part | File(s) | Change |
|---|---|---|
| Block editor, canvas, projects, positions, copy/paste | `extension.py` (UI parts), `model.py` | **none** |
| Simulation (sim arm, IK, linear planning, gripper in sim) | `robot_*.py`, `urdf_kinematics.py`, `gripper_mount.py` | **none** (check Isaac 5.1 API differences) |
| Program runner, REPEAT validation | `runner.py` | type hints only (`NeuraPyBackend` → common backend) |
| Real-arm commands | `neurapy_backend.py` | **new `ros_backend.py` with the same methods** |
| Real-arm reading (Sync, live mirror) | `real_robot.connect()` → NeuraPy `Robot` | **new `RosReader` with `get_current_joint_angles()`** — `real_arm_mirror.py` unchanged |
| Settings / safety constants | `real_robot.py` | add `REAL_BACKEND = "ros" \| "neurapy"` switch; speed % → trajectory durations |
| Gripper on real arm | NeuraPy `set_tool` + `grasp()/release()` | **still NeuraPy**, called from inside `RosBackend` (NEURA's ROS driver has no gripper interface) |

### Method mapping

| `NeuraPyBackend` | `RosBackend` |
|---|---|
| `initialize()` | check `/joint_states` arrives and the action server exists; joint count from the names |
| `read_joint_angles()` | latest `/joint_states`, **matched by name** (ROS order is 1,3,4,5,2,6) |
| `move_all_joints(deg)` | `FollowJointTrajectory` goal, 1 point; duration from datasheet max speed × speed % |
| `move_single_joint(i, deg)` | same, other joints at their current angle |
| `move_joint_path(points)` (MOVE LINEAR/RELATIVE) | **one goal with all points** (native in ROS, replaces `enable_blending`) |
| `wave_single_joint(...)` | one goal with all wave points |
| after every move | **verify arrival from `/joint_states`** (see pitfalls) |
| `select_gripper()`, `gripper()` | NeuraPy connection opened at INIT GRIPPER, same calls as Windows |
| `finish()` | nothing to close (driver keeps running) |

---

## 2. Robot / PC setup for the ROS version (verified 2 Dec 2026)

1. **Robot GUI: Settings → Interfaces → C++ → activate** ("Successful activation").
   Without it ROS can read but **every motion is silently ignored**.
   While active, the pendant can't jog or run programs. **Deactivate when done**
   (also required for the Windows/NeuraPy version).
2. **Terminal 1 — driver** (leave running, type nothing else in it):
   ```bash
   conda deactivate 2>/dev/null
   source /opt/ros/humble/setup.bash
   source ~/ros2_ws_neura/install/setup.bash
   ros2 launch neura_driver neura_robot_bringup.launch.py robot_name:=lara8
   ```
3. **Isaac Sim terminal** (do NOT source system ROS here):
   ```bash
   conda deactivate 2>/dev/null
   export ROS_DISTRO=humble
   export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
   export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/isaac-sim/exts/isaacsim.ros2.bridge/humble/lib
   export FASTRTPS_DEFAULT_PROFILES_FILE=$HOME/fastdds_udp.xml
   cd ~/isaac-sim && ./isaac-sim.sh
   ```
   Extension `isaacsim.ros2.bridge` (NVIDIA) must be enabled.
4. **Lara8 model for Isaac 5.1:** NEURA's `lara8.usda` is broken in 5.1 (joints 2–6
   have no bodies). Import the URDF with absolute mesh paths instead:
   ```bash
   SHARE=$(ros2 pkg prefix neura_robot_description)/share
   sed "s#package://#$SHARE/#g" $SHARE/neura_robot_description/lara8/urdf/lara8.urdf > ~/hasan-ros/lara8_abs.urdf
   ```
   Import with Static Base, Stiffness mode; drive gains stiffness 100000 / damping 10000.

---

## 3. Pitfalls learned on 2 Dec 2026

- **"SUCCEEDED" does not mean the arm moved.** With empty `goal_tolerance` the
  trajectory controller reports success when the time runs out. Always check
  `/joint_states` afterwards.
- **Match joints by name.** `/joint_states` order is `joint1, joint3, joint4, joint5, joint2, joint6`.
- The trajectory controller **holds its last target**: before re-enabling motion,
  send a goal to the current pose so it doesn't jump to an old target.
- After a night the C++ interface was off again and "Act on real" reported "did not move at all" (3 Dec) — activate it at the start of every session.
- `/set_robot_power_state` returned `False` every time, also when motion worked
  (robot powered from the GUI). Don't treat it as an error.
- The driver has **no simulation/mock mode** — launching it always connects to the real arm.
- `Ctrl+C` on the driver ends with `Aborted (exit -6)` — harmless.
- Blocking waits on Isaac's main thread freeze the UI **and stop physics**.
  Real-arm calls run in a worker thread (as with NeuraPy) or as asyncio tasks.

---

## 4. How the ROS backend works (`ros_backend.py`)

- One ROS node per Isaac process (`scratch_blocks_ros_backend`), spun in a background thread.
- **Reading:** `/joint_states`, matched by name, must be fresh (< 0.5 s).
- **Moving:** publishes a `JointTrajectory` to `/joint_trajectory_arm_controller/joint_trajectory`.
  Segment times come from the datasheet max speeds × `ROS_SPEED_PERCENT` (25 %) × `REAL_OVERRIDE`,
  ×1.5 so cubic peaks stay under the limit. Single moves and WAVE stop smoothly at each point;
  MOVE LINEAR paths pass through their points without stopping.
- **Safety:** joint range checked before sending (nothing moves if any point is outside);
  arrival verified from `/joint_states` (0.5°); if the arm hasn't arrived within the planned
  time + 3 s, it is told to hold where it is and the run stops with an error
  (with a C++-interface hint if it didn't move at all).
- **Real gripper (hybrid):** the 2FG7 is a tool on the NEURA controller and NEURA's ROS driver has
  no gripper interface, so INIT GRIPPER / GRIPPER use NeuraPy (`set_tool`, `release()` = open,
  `grasp()` = close) through `real_robot.connect_neurapy`. Lab-tested 3 Dec 2026 outside Isaac:
  works while the C++ interface is active. NeuraPy is found in `~/neurapy-env` automatically
  (or `NEURAPY_SITE_PACKAGES`). Install once:
  `python3 -m venv ~/neurapy-env && ~/neurapy-env/bin/pip install neurapy-5.1.105-py3-none-any.whl`
- Pure-ROS alternative for later: the lab's OnRobot ROS driver (`onrobot_robot_driver`, Touchlab,
  ros2_control) talks to the gripper directly at 192.168.131.5:502 — needs an OnRobot Compute Box.
- Switch back to NeuraPy: `REAL_BACKEND = "neurapy"` in `real_robot.py`.

## 5. Prototype

`ros/prototype/ros_blocks.py` — the Script Editor engine proven on the real arm
on 2 Dec 2026: read pose from `/joint_states`, limit/speed checks against the
LARA 8 datasheet, send a trajectory, verify arrival, run a list of blocks in the
background with `stop_program()`. It is the reference for `ros_backend.py`.

---

## 6. Plan / status

| # | Step | Status |
|---|---|---|
| 0 | Driver connects, `/joint_states`, RViz, Isaac twin via Action Graph | ✅ 2 Dec |
| 0 | Real arm moves from ROS (CLI, Script Editor, async runner with stop) | ✅ 2 Dec |
| 1 | Extension loads in Isaac Sim 5.1 on Ubuntu (simulation only) | ✅ 2 Dec (loads, runs blocks in sim) |
| 2 | `ros_backend.py`: `RosReader` + `RosBackend` (joint moves, paths, wave, verify) | ✅ reader + single joint lab-tested 3 Dec; paths/wave not yet |
| 3 | `REAL_BACKEND` switch in `real_robot.py`; `extension.py` builds the backend from it | ✅ 3 Dec |
| 4 | Lab test: Sync → SINGLE JOINT → MOVE ALL → REPEAT → MOVE LINEAR on the real arm | Sync ✅, SINGLE JOINT ✅ 3 Dec (Sync → Run → Act on real through ROS); rest ☐ |
| 5 | Real gripper in ROS mode (NeuraPy inside `RosBackend`) | written + offline test; NeuraPy grasp/release with C++ active ✅ 3 Dec; from the extension ☐ |
| 6 | MoveIt (`neura_moveit`): collision objects (table), planned moves | ☐ |
| 7 | Decide: Isaac Sim 6.2 on Ubuntu (driver update) vs. stay on 5.1 | ☐ |
