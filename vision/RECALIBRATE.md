# Recalibrating the camera

The calibration (`camera_calibration.json`) links two things:
- **camera ↔ mat**: where the mat's markers are in the camera image (`marker_check.py`)
- **mat ↔ robot**: where the robot's gripper tip touched each marker (`robot_touches.json`)

So what you need to redo depends on **what moved**.

| What moved | What to redo | Time |
|---|---|---|
| **Only the camera** (mat still in the same place) | camera side only: steps 1–3 | ~2 min, robot not needed |
| **The mat** (or the robot) | camera side **and** the 6 touches: steps 1–4 | ~20 min |

Keep the mat taped down and mark its corners on the table, so a camera bump never forces you to redo the touches.

## 1. Start the camera (terminal 1)
```bash
pkill cheese; pkill -f realsense2_camera_node; sleep 1
conda deactivate 2>/dev/null; source /opt/ros/humble/setup.bash
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true initial_reset:=true \
  rgb_camera.color_profile:=1280x720x30 depth_module.depth_profile:=1280x720x30
```
Wait for `RealSense Node Is Up!`. Camera stuck with `Connection timed out`? Unplug, wait 10 s, plug directly into the PC (no hub), start again.

## 2. Measure the mat with the camera (terminal 2)
Park the arm away from the mat, then:
```bash
conda deactivate 2>/dev/null; source /opt/ros/humble/setup.bash
cd ~/hasan-ros/scratch-neura-arm-isaacsim && git pull
python3 vision/marker_check.py
```
- The window must show `seen [20, 21, 22, 23, 24, 25]` (no `MISSING`).
- The terminal report must show a **reprojection error below 1 px**.
- This writes `vision/calib_camera_points.json`. Press `q` to quit.
- `--long` is optional here: `calibrate_camera.py` works out the mat's real print scale itself.

## 3. Compute the calibration
```bash
python3 vision/calibrate_camera.py
```
Check the printed **fit error: RMS should be about 2–3 mm** (7 Dec 2026: 2.1 mm, worst 2.8 mm) and the **mat print scale about 0.941**. If the RMS is much larger, the mat or the robot has moved → do step 4.
This writes `vision/camera_calibration.json`. Commit it if you want to keep it:
```bash
git add vision/camera_calibration.json && git commit -m "recalibrated camera" && git push
```

## 4. Only if the mat (or robot) moved: redo the 6 touches
1. Robot GUI: **deactivate the C++ interface** (needed for hand-guiding); the NEURA driver keeps running.
2. Gripper **vertical**, touch point = the centre between the fingertips (or closed fingertips if the fingers are mounted normally), **just touching** the red cross of a marker.
3. Read the flange pose:
   ```bash
   ros2 run tf2_ros tf2_echo lara8_root_link lara8_flange
   ```
4. In `vision/robot_touches.json`, enter for that marker ID:
   - `flange_xyz` = the **Translation**
   - `flange_z_axis` = the **third column** of the Matrix (should be close to `[0, 0, -1]`)
5. Repeat for all 6 markers (20–25), then run steps 2 and 3.
6. If the gripper or fingers changed, measure flange face → touch point and update `tool_length_m` (now 0.144).

## 5. Quick check that it worked
Click a cube with `python3 vision/click_to_3d.py`, convert the point with the calibration, send the arm 10 cm above it (in Isaac: **+0.025 m in z** until the sim floor offset is fixed), and check with `tf2_echo` that the real flange lands on x/y to within a few mm.
