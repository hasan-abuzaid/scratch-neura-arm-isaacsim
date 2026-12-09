# Vision: RealSense D455 + camera→robot calibration (7 Dec 2026)

## Camera
- Intel RealSense D455, serial 037322251471, FW 5.17.3.10, ROS wrapper `ros-humble-realsense2-camera` 4.59.2 (librealsense 2.59.2).
- Launch: `ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true initial_reset:=true rgb_camera.color_profile:=1280x720x30 depth_module.depth_profile:=1280x720x30` (conda off, `/opt/ros/humble` sourced). Topics: `/camera/camera/color/image_raw`, `/camera/camera/aligned_depth_to_color/image_raw`, `/camera/camera/color/camera_info` (~28.5 Hz).
- Intrinsics 1280×720: fx≈637.5, fy≈636.0, cx 623.2, cy 354.3; distortion plumb_bob [-0.0575, 0.0623, -0.0009, -0.0007, -0.0198].
- **Camera stalls with `UVCIOC_CTRL_QUERY ... Connection timed out` (dmesg `-110`)** after the camera app (`cheese`) used it, and while it sat behind two USB hubs (port 2-3.2.2). Fix: unplug/replug, plug directly into the PC, never run `cheese` together with the ROS driver; `initial_reset:=true` helps.
- Python tools must run with conda OFF (`conda deactivate`) — conda's python has no cv2; system python + `/opt/ros/humble` has OpenCV with ArUco.
- Mounted on a tripod, at an angle from the side of the 49 × 100 cm white table area (robot plate at the far end). Original calibrated position (7 Dec) ≈ 1.19 m from the robot base, 0.66 m above it, looking ~51° down.
- **9 Dec 2026: tripod was moved (same height/tilt) → recalibrated camera-only (mat unchanged, old robot touches reused).** New position in `lara8_root_link`: (−0.094, −1.349, 0.654) m, looking along (0.024, 0.641, −0.767), 50° below horizontal. Fit RMS 2.2 mm, worst 2.8 mm (20:0.7, 21:2.7, 22:2.8, 23:2.1, 24:1.7, 25:2.3). The tripod is not fixed — it should be weighed down/clamped and its feet taped; any move invalidates the calibration.
- In `marker_check.py`'s depth sanity check, the "true" distances are nominal (unscaled) — errors of 20–50 mm there are mostly the 0.941 print scale; after scaling, depth distances agreed within ~±8 mm (9 Dec). All 6 markers must be in view before calibrating (first try on 9 Dec only saw 22–24).
- Depth accuracy: on a ruler at ~1 m −1.2 %; on the mat (oblique, 0.7–0.9 m) about −3 % (reads distances short). Depth jitter ±5–8 mm frame to frame at ~1 m. Stereo depth is unreliable on object edges and on black/dark surfaces.

## Calibration mat
- `aruco_calibration_mat_2x3_A4_38x83cm.pdf`: 6 A4 sheets, ArUco DICT_4X4_50, **IDs 20–25** (20/21 one short side, 24/25 middle, 23/22 other short side), nominal marker 70 mm, centres 290 mm across / 741 mm along.
- **It was printed scaled: real print scale 0.941** (from the robot touches) → markers ≈ 65.9 mm, 20–23 ≈ 697.5 mm. A ruler measurement of one marker (67.5 mm → 0.964) was wrong; the robot's distances are the reference.
- The chess project next door also uses ArUco markers (low IDs) — filter by ID.

## Robot frames (NEURA ROS 2 driver)
- TF chain: `world → lara8_root_link → lara8_link0 … lara8_link6 → lara8_flange`. There is **no `base_link`**.
- Flange pose: `ros2 run tf2_ros tf2_echo lara8_root_link lara8_flange` (works with the C++ interface off, so the arm can be hand-guided while reading).
- 2FG7 fingers are currently mounted flipped (can't close to a point); touch point = centre between the fingertips; flange face → fingertip bottom = 144 mm (measured 7 Dec).

## Calibration result (repo `vision/`, commit 8ad3eff)
- Method: touch-point calibration. Camera side = whole-mat ArUco pose (all corners in one PnP, sub-pixel corners), `vision/marker_check.py`; robot side = tip on each red cross, `vision/robot_touches.json`; fit = Umeyama with scale, `vision/calibrate_camera.py`.
- **`vision/camera_calibration.json`: p_robot = R·p_camera + t (lara8_root_link ← camera_color_optical_frame), RMS 2.1 mm, worst 2.8 mm** (per marker 20:0.7, 21:2.7, 22:2.8, 23:2.1, 24:1.6, 25:2.2). (Overwritten 9 Dec after the tripod move — see Camera section.)
- Depth-image points (pixel + depth) go into the formula directly; only `marker_check.py` points need × `camera_points_scale`.
- Single-marker PnP at this distance overestimates distances by ~2–2.5 % (≈60 px markers); the whole-mat pose was 0.5 mm accurate on a synthetic test.
- Gripper-tip heights at the mat: z ≈ −0.008 … −0.011 m in `lara8_root_link`; the 23/24 side reads ~3 mm higher than the 21/22 side.
- **Recalibration guide: `vision/RECALIBRATE.md`** (commit 391970c). Camera moved only → marker_check + calibrate_camera, ~2 min, no robot. Mat/robot moved → also redo the 6 touches.

## First camera-guided move (7 Dec 2026, verified)
- Clicked a cube in `click_to_3d.py`: camera (0.14, 0.11, 0.73) → robot (0.093, −0.810, 0.026) = cube top.
- MOVE LINEAR in Isaac to flange target (0.093, −0.810, 0.270) → real flange measured with tf2_echo: **(0.093, −0.810, 0.245): x/y exact to the mm, z 2.5 cm low.**
- Cause: **Isaac's world is 2.5 cm higher than `lara8_root_link`** (the sim robot base was lifted for the plate). Fix not done yet — options: (A) +0.025 m in z for Isaac targets, (B, recommended) lower the sim floor instead of lifting the robot so Isaac world = lara8_root_link.
- Mistake to avoid: `click_to_3d.py` prints **camera** coordinates, not robot coordinates — typing them into MOVE LINEAR sends the arm elsewhere. (Solved by `detect_cubes.py`, which prints robot coordinates and Isaac targets.)
- MOVE LINEAR keeps the start orientation (here ~1.8° tilt → ~4–5 mm at the fingertip); start grasps from a vertical pose.
- Isaac `Sync failed: No /joint_states received` = NEURA driver not running or Isaac not started via `~/hasan-ros/start_isaac.sh` (that script exists since 7 Dec: ROS env vars + `--/renderer/multiGpu/enabled=false --/renderer/activeGpu=1 --/physics/cudaDevice=1`, which fixed the general Isaac lag — monitor is on GPU 1).

## Automatic cube detection (8 Dec 2026 — written, offline-tested, NOT yet tested on the real camera)
- Decision (Hasan, 8 Dec): digital twin approach **A — known objects** (camera detects cubes → Isaac places exact cube models); raw point cloud maybe later as a visual overlay. Build it step by step.
- Files: `vision/cube_detection.py` (logic, no ROS), `vision/detect_cubes.py` (live ROS node + window), `tests/test_cube_detection.py` (offline test, fake depth image rendered from the real calibration).
- Method = **geometry, not colour**: depth → robot frame → fit table plane → points > 12 mm above it → 4 mm top-view grid → blobs → top face of each blob gives centre, top height, yaw (−45…45°), size. Colour from the image is only a label. Works for any non-black object; stacks detected by height (stack = height / 4 cm). Cube = top face 4 cm ± 1.5 cm.
- Tracker: smooths over frames, an object is reported after 3 frames in a row, dropped after 5 missed.
- Workspace (searched area): default x −0.58…0.35, y −1.03…−0.53 in `lara8_root_link` (mat markers + 10 cm, excludes the robot plate). Override with `vision/workspace.json` `{"x": [..], "y": [..]}`. Shown as a blue frame in the window.
- Offline test result: worst xy error 2.8 mm, top heights exact, yaw within 3°, 10 cm box correctly "not a cube", empty table → nothing; ~26 ms per frame.
- Run: camera driver as above, then `conda deactivate; source /opt/ros/humble/setup.bash; python3 vision/detect_cubes.py`. Keys p = print, q = quit.
- Publishes in `lara8_root_link`: `/detected_cubes` (PoseArray, centre of the top cube, yaw) and `/detected_cubes_info` (String JSON: id, colour, stack, size, z_top …).
- Prints Isaac MOVE LINEAR flange targets (above = top − 2 cm + 14.4 cm + 8 cm; grip = top − 2 cm + 14.4 cm) **including +0.025 m `ISAAC_Z_OFFSET_M`** → set it to 0.0 in `detect_cubes.py` after the Isaac floor fix.
- Known limits: the arm blocks the view when above the cubes (park it away while detecting); black objects give no depth; cubes touching each other merge into one "not a cube" blob.
