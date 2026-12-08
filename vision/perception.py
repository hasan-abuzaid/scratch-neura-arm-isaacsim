#!/usr/bin/env python3
"""Perception: camera -> VLM (MolmoPoint) -> objects in robot coordinates -> ROS 2 topic for Isaac Sim.

Built part by part (Hasan decides, 8 Dec 2026):
    Part 1  camera input: colour + depth + camera info, paired by time          (done 8 Dec)
    Part 2  change detection: notice when an object appears / disappears / moves (done 8 Dec)
    Part 3  VLM: points only, objects numbered, paper only, depth check (done 8 Dec)
    Part 4  object outline from depth around each VLM point                      (done 8 Dec)
    Part 5  measure: centre, size, height, rotation -> robot coordinates          (done 8 Dec)
    Part 6  publish the scene on a ROS 2 topic (boxes for Isaac)                 <- THIS PART
    Part 7  check picture with outlines and names

Run in a terminal with BOTH the AI env and ROS (order matters):
    conda deactivate 2>/dev/null
    source ~/vlm-env/bin/activate
    source /opt/ros/humble/setup.bash
    python vision/perception.py --test-camera     # part 1
    python vision/perception.py --test-change     # part 2 (also needs the NEURA driver for /joint_states)
    python vision/perception.py --scan-once       # part 3: load the VLM, point at the objects once, stop
    python vision/perception.py --run             # parts 1-3: watch the table, VLM scan on every change
The camera driver must be running in another (normal) terminal, see vision/RECALIBRATE.md step 1.

Note: no cv_bridge here on purpose - it is built for the system's numpy and can clash with the
AI libraries in vlm-env. ROS images are turned into numpy arrays by hand (to_numpy below).
"""
import argparse
import json
import os
import threading
import time
import warnings

import numpy as np
import rclpy
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, JointState
from visualization_msgs.msg import Marker, MarkerArray

COLOR = "/camera/camera/color/image_raw"
DEPTH = "/camera/camera/aligned_depth_to_color/image_raw"   # depth re-projected onto the colour pixels
INFO = "/camera/camera/color/camera_info"
JOINTS = "/joint_states"                                    # NEURA driver: where the arm is
DEPTH_SCALE = 0.001                                         # D455 depth is uint16 millimetres

HERE = os.path.dirname(os.path.abspath(__file__))
CALIBRATION_FILES = [os.path.join(HERE, "camera_calibration.json"),      # next to this script, or
                     os.path.expanduser("~/hasan-ros/scratch-neura-arm-isaacsim/vision/camera_calibration.json")]

# Part 2 settings (Hasan, 8 Dec): white table only, objects >= 2 cm, scene still for 1 s,
# no scans while the arm moves.
TABLE_X = (-0.58, 0.35)          # white table area in robot coordinates (lara8_root_link), metres
TABLE_Y = (-1.03, -0.56)         # (calibration mat + 10 cm, stops before the robot's steel plate)
CELL_M = 0.01                    # height map: 1 x 1 cm cells, seen from above
BELOW_TABLE_M = 0.03             # points more than 3 cm BELOW the table are dropped: the camera sees the
                                 # floor UNDER the table past its front edge - same x/y as table cells,
                                 # 80 cm lower -> cells mixed table+floor and "jumped" (49 % ignored, 8 Dec)
CHANGE_M = 0.02                  # a cell "changed" if its height differs by more than 2 cm
MIN_CHANGE_CELLS = 4             # ... and at least 4 changed cells (2 x 2 cm) -> real object, not noise
STILL_S = 1.0                    # scene must be still this long before a scan
ARM_MOVE_DEG = 0.2               # arm counts as moving if any joint moved more than this ...
ARM_WINDOW_S = 0.5               # ... within this time
SMOOTH_FRAMES = 5                # each cell = median of the last 5 frames (single jumpy values vanish)
LEARN_S = 2.0                    # first 2 s: learn which cells flicker on their own (black markers, edges)
NOISY_STD_M = 0.008              # ... a cell is "noisy" if it jumps more than 8 mm (std) while nothing moves
NOISY_MISSING = 0.3              # ... or has no depth in more than 30 % of the frames
MOVING_LOOKBACK = 5              # "something is moving" = smoothed map differs from 5 frames ago

# Part 3 settings: MolmoPoint-8B, points only (Hasan, 8 Dec). Does not fit on GPU 0 alone ->
# split over both GPUs (8 Dec test: GPU 0 7.8 GB, GPU 1 9.5 GB). Isaac Sim also uses GPU 1.
VLM_MODEL = os.path.expanduser("~/models/MolmoPoint-8B")
VLM_MAX_MEMORY = {0: "16GiB", 1: "10GiB"}
VLM_PROMPT = "Point to all objects on the paper."
# The VLM only sees the calibration paper (Hasan, 8 Dec: on the full photo it also pointed at the robot
# base, steel plate, rails, paper roll). Paper edges in robot coordinates, from the 6 marker touches
# (centres x -0.467..0.239, y -0.919..-0.639) + 4.2 cm marker-centre-to-paper-edge (45 mm x print scale 0.941):
PAPER_X = (-0.51, 0.28)
PAPER_Y = (-0.96, -0.60)
PAPER_MARGIN_M = 0.01            # 1 cm extra around the paper
PAPER_UP_M = 0.10                # include 10 cm ABOVE the paper: tops of tall objects near the far edge
# Depth check of every VLM dot (Hasan, 8 Dec: the VLM sometimes points at the 6 printed markers - flat):
DOT_RADIUS_M = 0.02              # look at the depth within ~2 cm around the dot (1.5 cm: a dot low on a
                                 # cube side face measured only 1.3 cm, too close to the 1 cm limit)
DOT_MIN_HEIGHT_M = 0.01          # keep the dot only if something there sticks up > 1 cm above the table
DOT_MIN_PIXELS = 5               # need at least 5 pixels with depth there, else it can't be checked -> drop

# Parts 4 + 5: outline + box (Hasan, 8 Dec: every object becomes a box in Isaac)
OBJ_MIN_HEIGHT_M = 0.01          # object = everything sticking up > 1 cm above the table ...
OBJ_SEARCH_M = 0.20              # ... connected to the VLM dot, looked for within 20 cm of it
OBJ_CELL_M = 0.005               # top-view grid for "connected": 5 mm cells
SCENE_TOPIC = "/perception/objects"   # Part 6: the scene for Isaac (and RViz), robot coordinates
ROBOT_FRAME = "lara8_root_link"
OBJ_FOOT_FRACTION = 0.3          # footprint = points higher than 30 % of the object's height (drops the
                                 # low 'flying pixels' that stereo depth smears around every edge)


# ---------------------------------------------------------------- Part 1: camera input
def to_numpy(msg: Image) -> np.ndarray:
    """ROS Image -> numpy array. Colour comes out as RGB (h, w, 3) uint8, depth as (h, w) uint16."""
    if msg.encoding in ("rgb8", "bgr8"):
        a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
        a = a.reshape(msg.height, msg.width, 3)
        return a[:, :, ::-1].copy() if msg.encoding == "bgr8" else a.copy()
    if msg.encoding in ("16UC1", "mono16"):
        a = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2)[:, :msg.width]
        return a.copy()
    raise ValueError(f"unsupported image encoding {msg.encoding}")


class CameraInput(Node):
    """Keeps the newest (colour, depth) pair that was taken at the same moment, plus the
    camera's lens numbers K (fx, fy, cx, cy). Other parts call latest() to get them."""

    def __init__(self):
        super().__init__("perception_camera")
        self.K = None
        self._lock = threading.Lock()
        self._pair = None                    # (stamp_seconds, rgb, depth)
        self.pairs_received = 0
        self.create_subscription(CameraInfo, INFO, self._on_info, 10)
        sync = ApproximateTimeSynchronizer([Subscriber(self, Image, COLOR), Subscriber(self, Image, DEPTH)],
                                           queue_size=10, slop=0.05)          # max 50 ms apart
        sync.registerCallback(self._on_pair)

    def _on_info(self, msg: CameraInfo):
        if self.K is None:
            self.K = np.array(msg.k, dtype=float).reshape(3, 3)

    def _on_pair(self, color: Image, depth: Image):
        stamp = color.header.stamp.sec + color.header.stamp.nanosec * 1e-9
        pair = (stamp, to_numpy(color), to_numpy(depth))
        with self._lock:
            self._pair = pair
            self.pairs_received += 1

    def latest(self):
        """-> (stamp, rgb, depth) or None if nothing has arrived yet."""
        with self._lock:
            return self._pair


def start_ros(node: Node):
    """Run ROS in the background, so the main program (VLM etc.) can work at the same time.
    Returns a function that stops it cleanly (stopping ROS while it still runs = crash at exit)."""
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    def spin():
        try:
            executor.spin()
        except ExternalShutdownException:      # Ctrl+C: ROS already shut down, that's fine
            pass
        except Exception:                      # other shutdown variants ("context is not valid", 8 Dec)
            if rclpy.ok():
                raise
    t = threading.Thread(target=spin, daemon=True)
    t.start()

    def stop():
        executor.shutdown()
        t.join(timeout=2.0)
    return stop


def test_camera(cam: CameraInput):
    """Part 1 test: are pictures arriving, how fast, how much depth is valid? Saves one pair."""
    print(f"waiting for {COLOR} + {DEPTH} + {INFO} ...")
    t0 = time.time()
    while cam.latest() is None or cam.K is None:
        if time.time() - t0 > 10:
            raise SystemExit("nothing received in 10 s - is the camera driver running "
                             "(with align_depth.enable:=true)?")
        time.sleep(0.1)
    n0, t0 = cam.pairs_received, time.time()
    time.sleep(3.0)
    rate = (cam.pairs_received - n0) / (time.time() - t0)
    stamp, rgb, depth = cam.latest()
    valid = (depth > 0).mean() * 100
    print(f"pairs per second: {rate:.1f}")
    print(f"colour {rgb.shape[1]}x{rgb.shape[0]}, depth {depth.shape[1]}x{depth.shape[0]}, "
          f"valid depth pixels {valid:.0f} %")
    print(f"lens: fx={cam.K[0, 0]:.1f} fy={cam.K[1, 1]:.1f} cx={cam.K[0, 2]:.1f} cy={cam.K[1, 2]:.1f}")
    h, w = depth.shape
    centre = depth[h // 2 - 2:h // 2 + 3, w // 2 - 2:w // 2 + 3]
    centre = centre[centre > 0]
    if centre.size:
        print(f"distance at the image centre: {np.median(centre) * DEPTH_SCALE * 1000:.0f} mm")
    from PIL import Image as PILImage
    PILImage.fromarray(rgb).save("snapshot_color.png")
    np.save("snapshot_depth.npy", depth)
    print("saved snapshot_color.png + snapshot_depth.npy (in the current folder)")


# ---------------------------------------------------------------- Part 2: change detection
def load_calibration():
    """camera -> robot: p_robot = R @ p_camera + t (from the touch calibration, 7 Dec)."""
    for path in CALIBRATION_FILES:
        if os.path.exists(path):
            c = json.load(open(path))
            return np.array(c["R"], float), np.array(c["t"], float), path
    raise SystemExit(f"camera_calibration.json not found in {CALIBRATION_FILES}")


class HeightMap:
    """Turns a depth image into a top view of the white table: for every 1 x 1 cm cell, how high
    is the stuff there (metres above the table). Cells the camera can't see = NaN."""

    def __init__(self, K, R, t, stride=2):
        self.K, self.R, self.t, self.stride = K, R, t, stride
        self.nx = int(round((TABLE_X[1] - TABLE_X[0]) / CELL_M))
        self.ny = int(round((TABLE_Y[1] - TABLE_Y[0]) / CELL_M))
        self.plane = None                       # table surface z = a*x + b*y + c

    def points(self, depth):
        """depth image -> 3D points in robot coordinates (every 2nd pixel; every 4th left cells at the far
        end empty in some frames -> 36 % of the table wrongly 'noisy', 8 Dec)."""
        s = self.stride
        h, w = depth.shape
        v, u = np.mgrid[0:h:s, 0:w:s]
        z = depth[::s, ::s].astype(np.float64) * DEPTH_SCALE
        ok = z > 0
        u, v, z = u[ok], v[ok], z[ok]
        K = self.K
        p_cam = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=1)
        p = p_cam @ self.R.T + self.t
        inside = (p[:, 0] > TABLE_X[0]) & (p[:, 0] < TABLE_X[1]) & (p[:, 1] > TABLE_Y[0]) & (p[:, 1] < TABLE_Y[1])
        return p[inside]

    def fit_table(self, p):
        """Table plane from the points: most of them ARE table. Start at the median height, keep
        points close to it, least squares, repeat tighter (objects drop out)."""
        keep = np.abs(p[:, 2] - np.median(p[:, 2])) < 0.015
        coef = None
        for band in (0.010, 0.005):
            A = np.c_[p[keep, 0], p[keep, 1], np.ones(keep.sum())]
            coef, *_ = np.linalg.lstsq(A, p[keep, 2], rcond=None)
            keep = np.abs(p[:, 2] - (p[:, :2] @ coef[:2] + coef[2])) < band
        self.plane = coef
        return coef

    def compute(self, depth):
        p = self.points(depth)
        if self.plane is None:
            self.fit_table(p)
        h = p[:, 2] - (p[:, :2] @ self.plane[:2] + self.plane[2])          # height above the table
        keep = h > -BELOW_TABLE_M                                          # nothing ON the table is below it
        p, h = p[keep], h[keep]
        ix = ((p[:, 0] - TABLE_X[0]) / CELL_M).astype(int).clip(0, self.nx - 1)
        iy = ((p[:, 1] - TABLE_Y[0]) / CELL_M).astype(int).clip(0, self.ny - 1)
        total = np.zeros((self.ny, self.nx))
        count = np.zeros((self.ny, self.nx))
        np.add.at(total, (iy, ix), h)
        np.add.at(count, (iy, ix), 1)
        with np.errstate(invalid="ignore"):
            return np.where(count > 0, total / np.maximum(count, 1), np.nan)   # mean height per cell


def changed_cells(a, b):
    """Cells whose height differs by more than CHANGE_M between two height maps. A cell only
    counts if at least 2 of its 8 neighbours changed too (single noisy cells are ignored)."""
    diff = np.abs(a - b) > CHANGE_M                    # NaN compares False = 'no change'
    pad = np.pad(diff, 1)
    neighbours = sum(np.roll(np.roll(pad, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                     if (dy, dx) != (0, 0))[1:-1, 1:-1]
    return diff & (neighbours >= 2)


class ArmWatcher:
    """Is the arm moving? Reads /joint_states from the NEURA driver (matched by joint NAME,
    the driver's order is 1,3,4,5,2,6). Moving = any joint moved > 0.2 deg within 0.5 s."""

    def __init__(self, node: Node):
        self._history = []                     # (time, {name: angle})
        self._lock = threading.Lock()
        node.create_subscription(JointState, JOINTS, self._on_joints, 10)

    def _on_joints(self, msg: JointState):
        now = time.time()
        with self._lock:
            self._history.append((now, dict(zip(msg.name, msg.position))))
            self._history = [h for h in self._history if now - h[0] < ARM_WINDOW_S]

    def state(self):
        """'moving', 'still' or 'unknown' (no /joint_states = NEURA driver not running)."""
        with self._lock:
            hist = list(self._history)
        if not hist or time.time() - hist[-1][0] > 1.0:
            return "unknown"
        names = hist[-1][1].keys()
        for n in names:
            vals = [h[1][n] for h in hist if n in h[1]]
            if np.degrees(max(vals) - min(vals)) > ARM_MOVE_DEG:
                return "moving"
        return "still"


def save_noise_map(noisy, missing):
    """noise_map.png: the white table seen from above (robot at the top, camera side at the bottom),
    10 px per cm. White = used, red = ignored (jumping depth), blue = ignored (often no depth)."""
    from PIL import Image as PILImage
    img = np.full(noisy.shape + (3,), 255, np.uint8)
    img[noisy & ~missing] = (220, 40, 40)
    img[missing] = (40, 80, 220)
    img = img[::-1]                              # robot (larger y) at the top
    PILImage.fromarray(img).resize((noisy.shape[1] * 10, noisy.shape[0] * 10), PILImage.NEAREST).save("noise_map.png")
    print("saved noise_map.png (top view of the table: red = jumping depth, blue = often no depth)")


class ChangeDetector:
    """Decides WHEN to scan with the VLM:
       - compares the table now with the table at the last scan
       - waits until the scene has been still for 1 s (a hand putting a cube down keeps changing it)
       - never while the arm moves; after it stops, the 1 s wait starts again
    Real depth is noisy (8 Dec: black markers made it 'never still'), so
       - every cell is the median of the last 5 frames
       - during the first 2 s it learns which cells flicker on their own and ignores them
    update() returns (reason, height map): reason is a string when it is time to scan, else None."""

    def __init__(self, hmap: HeightMap, arm: ArmWatcher):
        self.hmap, self.arm = hmap, arm
        self.reference = None                  # smoothed height map at the last scan
        self.recent = []                       # last raw height maps (for the median)
        self.history = []                      # last smoothed maps (for "is something moving")
        self.learn = []                        # raw maps of the first 2 s
        self.raw_recent = []                   # unmasked raw maps of the last ~1 s (re-learning at each scan)
        self.noisy = None                      # cells to ignore (learned)
        self.started = time.time()
        self.still_since = time.time()
        self.changed_since = None              # since when the table differs from the last scan
        self.status = ""

    def scanned(self, current):
        """Call after a scan: re-learn the ignored spots from the still frames of the last second
        (a spot hidden behind a cube at start-up is watched again once the cube is gone - Hasan, 8 Dec),
        then the scene as it is now becomes the new reference. Returns the new reference."""
        still = self.raw_recent[-int(STILL_S * 15):]               # frames of the still time
        if len(still) >= 10:
            self._learn_noise(still, quiet=True)
            masked = [np.where(self.noisy, np.nan, m) for m in still[-SMOOTH_FRAMES:]]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                current = np.nanmedian(np.array(masked), axis=0)
            self.recent, self.history = masked, [current]
        self.reference = current
        self.changed_since = None
        return current

    def _learn_noise(self, maps=None, quiet=False):
        stack = np.array(self.learn if maps is None else maps)
        missing = np.isnan(stack).mean(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            std = np.nanstd(stack, axis=0)
        self.noisy = (missing > NOISY_MISSING) | (np.nan_to_num(std, nan=1.0) > NOISY_STD_M)
        if quiet:
            return
        print(f"\nlearned noise: {int(self.noisy.sum())} of {self.noisy.size} cells ignored "
              f"({self.noisy.mean() * 100:.0f} %): {int((missing > NOISY_MISSING).sum())} for missing depth, "
              f"{int((np.nan_to_num(std, nan=1.0) > NOISY_STD_M).sum())} for jumping")
        save_noise_map(self.noisy, missing > NOISY_MISSING)

    def update(self, depth):
        raw = self.hmap.compute(depth)
        now = time.time()
        if self.noisy is None:                         # learning phase: keep the table still!
            self.learn.append(raw)
            self.status = f"learning the table's noise ... {now - self.started:3.1f} s (keep the table still)"
            if now - self.started >= LEARN_S:
                self._learn_noise()
                self.still_since = now
            return None, raw
        self.raw_recent = (self.raw_recent + [raw])[-30:]          # ~1-2 s, unmasked
        raw = np.where(self.noisy, np.nan, raw)
        self.recent = (self.recent + [raw])[-SMOOTH_FRAMES:]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN cells give NaN, that's fine
            current = np.nanmedian(np.array(self.recent), axis=0)
        self.history = (self.history + [current])[-(MOVING_LOOKBACK + 1):]
        arm = self.arm.state()
        n_moving = int(changed_cells(current, self.history[0]).sum()) if len(self.history) > MOVING_LOOKBACK else 0
        if n_moving >= MIN_CHANGE_CELLS or arm == "moving":
            self.still_since = now                     # something is moving: restart the 1 s wait
        if self.reference is None:
            n_changed, reason = 0, "first scan"
        else:
            n_changed = int(changed_cells(current, self.reference).sum())
            reason = f"{n_changed} cells changed ({n_changed} cm2)" if n_changed >= MIN_CHANGE_CELLS else None
            # A real object STAYS changed; noise flickers for a frame (8 Dec: false '4 cells' scans
            # every few seconds). So the change must hold for the whole still time.
            if reason is None:
                self.changed_since = None
            elif self.changed_since is None:
                self.changed_since = now
            if reason and now - self.changed_since < STILL_S:
                reason = None
        still_for = now - self.still_since
        self.status = (f"arm {arm:7s} | moving cells {n_moving:3d} | changed since last scan {n_changed:4d} | "
                       f"still for {still_for:4.1f} s")
        if reason and still_for >= STILL_S and arm != "moving":
            return reason, current
        return None, current


def save_scan_pictures(folder, n, rgb, before, after, noisy):
    """Into its own folder (Hasan, 8 Dec), one pair per scan:
       scan_NNN.png   - the camera photo at the moment of the scan (what the VLM will get, part 3)
       change_NNN.png - top view of the white table (robot at the top), 10 px per cm:
                        white = table, black/grey = objects (darker = taller), red = changed since
                        the previous scan, light blue = ignored spots"""
    from PIL import Image as PILImage
    os.makedirs(folder, exist_ok=True)
    PILImage.fromarray(rgb).save(os.path.join(folder, f"scan_{n:03d}.png"))
    h = np.nan_to_num(after, nan=0.0)
    img = np.full(h.shape + (3,), 255, np.uint8)
    tall = h > CHANGE_M / 2
    shade = (200 - np.clip(h / 0.10, 0, 1) * 200).astype(np.uint8)       # 0 cm -> light, 10 cm -> black
    img[tall] = np.stack([shade, shade, shade], -1)[tall]
    img[noisy] = (190, 215, 255)
    if before is not None:
        img[changed_cells(after, before)] = (230, 30, 30)
    img = img[::-1]
    PILImage.fromarray(img).resize((h.shape[1] * 10, h.shape[0] * 10), PILImage.NEAREST).save(
        os.path.join(folder, f"change_{n:03d}.png"))


def wait_for_camera(cam: CameraInput):
    """Wait for the first pictures; say so every 5 s instead of waiting silently."""
    t0 = time.time()
    while cam.latest() is None or cam.K is None:
        if time.time() - t0 > 5:
            print(f"still no camera pictures on {COLOR} - is the camera driver running "
                  f"(with align_depth.enable:=true)?")
            t0 = time.time()
        time.sleep(0.1)


def test_change(cam: CameraInput, arm: ArmWatcher, pointer=None, scene=None):
    """Part 2 test: prints the state ~5x per second and 'SCAN' whenever a VLM scan would start.
    Put a cube on the table, move it, take it away, move the arm - watch what happens. Ctrl+C to stop."""
    R, t, path = load_calibration()
    print(f"calibration: {path}")
    wait_for_camera(cam)
    hmap = HeightMap(cam.K, R, t)
    det = ChangeDetector(hmap, arm)
    a, b, c = hmap.fit_table(hmap.points(cam.latest()[2]))
    print(f"table plane: z = {a:+.4f}*x {b:+.4f}*y {c:+.4f} m   (grid {hmap.nx} x {hmap.ny} cells of 1 cm)")
    if arm.state() == "unknown":
        print("WARNING: no /joint_states - NEURA driver not running? Arm movement can't be detected.")
    folder = os.path.join("scans", time.strftime("%Y-%m-%d_%H%M%S"))
    print(f"scan pictures go to {folder}/")
    n_scans = 0
    last_print, last_stamp = 0.0, None
    while True:
        stamp, rgb, depth = cam.latest()
        if stamp == last_stamp:
            time.sleep(0.01)
            continue
        last_stamp = stamp
        reason, current = det.update(depth)
        if reason:
            n_scans += 1
            before = det.reference
            after = det.scanned(current)
            save_scan_pictures(folder, n_scans, rgb, before, after, det.noisy)
            print(f"\n>>> SCAN {n_scans:03d}  ({reason})"
                  f"  [{int(det.noisy.mean() * 100)} % ignored after re-learning]")
            if pointer is not None:                    # part 3: the VLM looks at this exact photo (paper only)
                polygon = paper_area(cam.K, hmap.R, hmap.t, hmap.plane, rgb.shape)
                points, answer, secs = pointer.point(rgb, polygon)
                kept, dropped = check_dots(points, depth, cam.K, hmap.R, hmap.t, hmap.plane)
                report_points(kept, dropped, answer, secs)
                objects = measure_objects(kept, depth, cam.K, hmap.R, hmap.t, hmap.plane)
                report_objects(objects)
                if scene is not None:
                    scene.publish(objects)
                save_objects_picture(os.path.join(folder, f"objects_{n_scans:03d}.png"), rgb, objects,
                                     cam.K, hmap.R, hmap.t, polygon, dropped)
                det.still_since = time.time()          # the table was not watched while the VLM thought
        if time.time() - last_print > 0.2:
            print("\r" + det.status, end="", flush=True)
            last_print = time.time()


def paper_area(K, R, t, plane, shape):
    """Outline of the paper in the photo (pixels): the paper's corners at table height and 10 cm above,
    projected into the camera (robot -> camera = R^T (p - t), then the pinhole model), convex hull."""
    x0, x1 = PAPER_X[0] - PAPER_MARGIN_M, PAPER_X[1] + PAPER_MARGIN_M
    y0, y1 = PAPER_Y[0] - PAPER_MARGIN_M, PAPER_Y[1] + PAPER_MARGIN_M
    pix = []
    for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        z_table = plane[0] * x + plane[1] * y + plane[2]
        for z in (z_table, z_table + PAPER_UP_M):
            pc = R.T @ (np.array([x, y, z]) - t)
            pix.append((K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]))
    hull = convex_hull(pix)
    h, w = shape[:2]
    return [(min(max(u, 0), w - 1), min(max(v, 0), h - 1)) for u, v in hull]


def convex_hull(points):
    """Smallest convex outline around the points (Andrew's monotone chain)."""
    pts = sorted(set(points))
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def cut_to_paper(rgb, polygon):
    """-> (cut-out image for the VLM, (left, top) offset). Outside the paper outline = grey."""
    from PIL import Image as PILImage, ImageDraw
    h, w = rgb.shape[:2]
    mask = PILImage.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon(polygon, fill=255)
    m = np.array(mask) > 0
    out = np.where(m[..., None], rgb, np.uint8(128))
    us, vs = [p[0] for p in polygon], [p[1] for p in polygon]
    left, top = int(max(min(us), 0)), int(max(min(vs), 0))
    right, bottom = int(min(max(us) + 1, w)), int(min(max(vs) + 1, h))
    return out[top:bottom, left:right], (left, top)


def inside_polygon(x, y, polygon):
    """Is pixel (x, y) inside the outline? (ray casting)"""
    inside, n = False, len(polygon)
    for i in range(n):
        (x1, y1), (x2, y2) = polygon[i], polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def check_dots(points, depth, K, R, t, plane):
    """Depth check of the VLM's dots. For each dot: the 3D points within ~2 cm around it, their height
    above the table; keep the dot if the tallest part (90th percentile) is > 1 cm. A printed marker is
    flat (0 cm) -> dropped; a 4 cm cube -> kept, even if the dot sits on its side face.
    -> (kept: list of (x, y, height_m), dropped: list of (x, y, reason))"""
    h, w = depth.shape
    kept, dropped = [], []
    for x, y in points:
        u, v = int(round(x)), int(round(y))
        zc = depth[max(v - 2, 0):v + 3, max(u - 2, 0):u + 3]
        zc = zc[zc > 0]
        z0 = float(np.median(zc)) * DEPTH_SCALE if zc.size else 0.9
        r = max(3, int(DOT_RADIUS_M * K[0, 0] / z0))          # 2 cm in pixels at that distance
        vv, uu = np.mgrid[max(v - r, 0):min(v + r + 1, h), max(u - r, 0):min(u + r + 1, w)]
        ring = (uu - u) ** 2 + (vv - v) ** 2 <= r * r
        z = depth[vv[ring], uu[ring]].astype(np.float64) * DEPTH_SCALE
        ok = z > 0
        if ok.sum() < DOT_MIN_PIXELS:
            dropped.append((x, y, f"no depth there ({int(ok.sum())} pixels)"))
            continue
        uu, vv, z = uu[ring][ok], vv[ring][ok], z[ok]
        p = np.stack([(uu - K[0, 2]) * z / K[0, 0], (vv - K[1, 2]) * z / K[1, 1], z], axis=1) @ R.T + t
        height = float(np.percentile(p[:, 2] - (p[:, :2] @ plane[:2] + plane[2]), 90))
        if height > DOT_MIN_HEIGHT_M:
            kept.append((x, y, height))
        else:
            dropped.append((x, y, f"flat ({height * 100:.1f} cm high)"))
    return kept, dropped


# ---------------------------------------------------------------- Parts 4 + 5: outline -> box
def dot_to_robot_xy(x, y, depth, K, R, t, plane):
    """The VLM dot (pixel) -> where it is on the table, robot x/y. Uses the depth at the dot; if there is
    none (black surfaces), the point where that pixel's view ray hits the table + 2 cm."""
    u, v = int(round(x)), int(round(y))
    z = depth[max(v - 2, 0):v + 3, max(u - 2, 0):u + 3]
    z = z[z > 0]
    ray = R @ np.array([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], 1.0])   # view ray, robot frame
    if z.size:
        p = R @ (np.array([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], 1.0]) * np.median(z) * DEPTH_SCALE) + t
        return p[:2]
    # ray: t + s*ray hits z = plane(x, y) + 0.02 (solve approximately with the plane's height at the camera)
    s = (plane[2] + 0.02 - t[2]) / ray[2]
    return (t + s * ray)[:2]


def min_area_rect(xy, trim=1.0):
    """Smallest rectangle around 2D points: try every rotation 0..89 deg in 0.5 deg steps.
    The outermost `trim` % of points on each side are ignored (noisy edge pixels stretched the box
    by 5-9 mm in the 8 Dec test).
    -> (centre_x, centre_y, length, width, yaw_deg) with length >= width, yaw = direction of the length."""
    best = None
    for a in np.arange(0.0, 90.0, 0.5):
        c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
        r = xy @ np.array([[c, -s], [s, c]])                 # rotate points by -a
        lo, hi = np.percentile(r, trim, axis=0), np.percentile(r, 100 - trim, axis=0)
        area = (hi[0] - lo[0]) * (hi[1] - lo[1])
        if best is None or area < best[0]:
            best = (area, a, lo, hi)
    _, a, lo, hi = best
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    mid = (lo + hi) / 2
    centre = np.array([[c, -s], [s, c]]) @ mid                 # rotate the box middle back
    dx, dy = hi - lo
    length, width, yaw = (dx, dy, a) if dx >= dy else (dy, dx, a + 90.0)
    yaw = (yaw + 90.0) % 180.0 - 90.0                          # -90..90
    return float(centre[0]), float(centre[1]), float(length), float(width), float(yaw)


def measure_objects(kept, depth, K, R, t, plane, stride=2):
    """For every kept VLM dot: find the whole object in the depth image (everything > 1 cm high that is
    connected to the dot, seen from above), then measure it as a box in robot coordinates.
    -> list of dicts: dot, x, y (box centre on the table), z (box centre height), length, width,
       height (m), yaw_deg, n_points. Two dots on the same object -> one box."""
    h, w = depth.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[::stride, ::stride].astype(np.float64) * DEPTH_SCALE
    ok = z > 0
    u, v, z = u[ok], v[ok], z[ok]
    p = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=1) @ R.T + t
    hgt = p[:, 2] - (p[:, :2] @ plane[:2] + plane[2])
    obj = hgt > OBJ_MIN_HEIGHT_M
    p, hgt = p[obj], hgt[obj]                                 # only points sticking up out of the table
    objects, used = [], []
    for x, y, *_ in kept:
        cx, cy = dot_to_robot_xy(x, y, depth, K, R, t, plane)
        near = (np.abs(p[:, 0] - cx) < OBJ_SEARCH_M) & (np.abs(p[:, 1] - cy) < OBJ_SEARCH_M)
        if near.sum() < 10:
            print(f"      dot x={x:.0f} y={y:.0f}: nothing > 1 cm high near it -> no object")
            continue
        q, qh = p[near], hgt[near]
        # top-view grid of the local points, then 'flood fill' from the cell under the dot
        n = int(2 * OBJ_SEARCH_M / OBJ_CELL_M)
        ix = ((q[:, 0] - (cx - OBJ_SEARCH_M)) / OBJ_CELL_M).astype(int).clip(0, n - 1)
        iy = ((q[:, 1] - (cy - OBJ_SEARCH_M)) / OBJ_CELL_M).astype(int).clip(0, n - 1)
        occ = np.zeros((n, n), bool)
        occ[iy, ix] = True
        filled = flood_fill(occ, n // 2, n // 2, search=int(0.02 / OBJ_CELL_M))
        if filled is None:
            print(f"      dot x={x:.0f} y={y:.0f}: object not found within 2 cm of the dot")
            continue
        inside = filled[iy, ix]
        key = frozenset(zip(np.round(q[inside, 0], 3), np.round(q[inside, 1], 3)))
        if any(len(key & u_) > 0.5 * len(key) for u_ in used):
            continue                                            # second dot on an object we already have
        used.append(key)
        oq, oh = q[inside], qh[inside]
        top = float(np.percentile(oh, 90))
        top = float(np.median(oh[oh > top - 0.01]))         # the top surface itself (90 % alone sits on noise)
        foot = oq[oh >= OBJ_FOOT_FRACTION * top, :2]
        bx, by, length, width, yaw = min_area_rect(foot)
        base_z = plane[0] * bx + plane[1] * by + plane[2]
        objects.append({"dot": (x, y), "x": bx, "y": by, "z": base_z + top / 2, "length": length,
                        "width": width, "height": top, "yaw_deg": yaw, "n_points": int(inside.sum())})
    return objects


def flood_fill(occ, r0, c0, search):
    """All occupied cells connected (8 neighbours) to the occupied cell nearest to (r0, c0),
    looked for within `search` cells. -> boolean grid, or None if nothing occupied near the start."""
    rs, cs = np.nonzero(occ[max(r0 - search, 0):r0 + search + 1, max(c0 - search, 0):c0 + search + 1])
    if rs.size == 0:
        return None
    k = np.argmin((rs - min(search, r0)) ** 2 + (cs - min(search, c0)) ** 2)
    start = (int(rs[k]) + max(r0 - search, 0), int(cs[k]) + max(c0 - search, 0))
    filled = np.zeros_like(occ)
    filled[start] = True
    stack = [start]
    n0, n1 = occ.shape
    while stack:
        r, c = stack.pop()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if 0 <= rr < n0 and 0 <= cc < n1 and occ[rr, cc] and not filled[rr, cc]:
                    filled[rr, cc] = True
                    stack.append((rr, cc))
    return filled


def box_corners(o):
    """The 8 corners of an object's box, robot frame."""
    c, s = np.cos(np.radians(o["yaw_deg"])), np.sin(np.radians(o["yaw_deg"]))
    L, W, H = o["length"] / 2, o["width"] / 2, o["height"] / 2
    out = []
    for dz in (-H, H):
        for dl, dw in ((L, W), (-L, W), (-L, -W), (L, -W)):
            out.append((o["x"] + c * dl - s * dw, o["y"] + s * dl + c * dw, o["z"] + dz))
    return np.array(out)


def report_objects(objects):
    print(f"    {len(objects)} object(s) measured (robot coordinates, lara8_root_link):")
    for i, o in enumerate(objects, 1):
        print(f"      #{i}  centre x={o['x']:+.3f} y={o['y']:+.3f} z={o['z']:+.3f} m   "
              f"box {o['length'] * 100:.1f} x {o['width'] * 100:.1f} x {o['height'] * 100:.1f} cm   "
              f"rotation {o['yaw_deg']:+.0f} deg")


def save_objects_picture(path, rgb, objects, K, R, t, polygon=None, dropped=()):
    """The photo with every measured box drawn as a green 3D wireframe + its number, the VLM dot in red,
    dropped dots as grey crosses, the paper outline in blue."""
    from PIL import Image as PILImage, ImageDraw
    img = PILImage.fromarray(rgb)
    d = ImageDraw.Draw(img)
    if polygon:
        d.polygon(polygon, outline=(40, 120, 255))
    for x, y, _ in dropped:
        d.line((x - 6, y - 6, x + 6, y + 6), fill=(150, 150, 150), width=2)
        d.line((x - 6, y + 6, x + 6, y - 6), fill=(150, 150, 150), width=2)
    for i, o in enumerate(objects, 1):
        pc = (box_corners(o) - t) @ R                          # robot -> camera (R^T (p - t)) for all corners
        px = [(K[0, 0] * a / c + K[0, 2], K[1, 1] * b / c + K[1, 2]) for a, b, c in pc]
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)):
            d.line((px[a], px[b]), fill=(0, 220, 0), width=2)
        dx, dy = o["dot"]
        d.ellipse((dx - 4, dy - 4, dx + 4, dy + 4), outline=(255, 0, 0), width=2)
        top = min(px, key=lambda q: q[1])
        d.text((top[0] + 4, top[1] - 14), f"#{i}", fill=(0, 220, 0))
    img.save(path)


# ---------------------------------------------------------------- Part 6: publish the scene
class ScenePublisher:
    """Sends the scene on /perception/objects as a visualization_msgs/MarkerArray (standard ROS message
    for boxes: RViz shows it directly, Isaac reads the same topic). Every scan REPLACES the scene: a
    DELETEALL first, then one CUBE marker per object (+ a text label for RViz). 'Transient local' =
    a listener that starts later (Isaac, RViz) still gets the latest scene immediately."""

    def __init__(self, node: Node):
        self.node = node
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.pub = node.create_publisher(MarkerArray, SCENE_TOPIC, qos)

    def publish(self, objects):
        stamp = self.node.get_clock().now().to_msg()
        msg = MarkerArray()
        clear = Marker()
        clear.header.frame_id, clear.header.stamp = ROBOT_FRAME, stamp
        clear.action = Marker.DELETEALL
        msg.markers.append(clear)
        for i, o in enumerate(objects, 1):
            m = Marker()
            m.header.frame_id, m.header.stamp = ROBOT_FRAME, stamp
            m.ns, m.id, m.type, m.action = "objects", i, Marker.CUBE, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = o["x"], o["y"], o["z"]
            yaw = np.radians(o["yaw_deg"])
            m.pose.orientation.z, m.pose.orientation.w = float(np.sin(yaw / 2)), float(np.cos(yaw / 2))
            m.scale.x, m.scale.y, m.scale.z = max(o["length"], 0.005), max(o["width"], 0.005), max(o["height"], 0.005)
            m.color.r, m.color.g, m.color.b, m.color.a = 0.2, 0.8, 0.2, 0.8
            m.text = f"object {i}"                     # the name (dropdown); RViz ignores text on CUBEs
            msg.markers.append(m)
            label = Marker()
            label.header.frame_id, label.header.stamp = ROBOT_FRAME, stamp
            label.ns, label.id, label.type, label.action = "labels", i, Marker.TEXT_VIEW_FACING, Marker.ADD
            label.pose.position.x, label.pose.position.y = o["x"], o["y"]
            label.pose.position.z = o["z"] + o["height"] / 2 + 0.03
            label.pose.orientation.w = 1.0
            label.scale.z = 0.025
            label.color.r = label.color.g = label.color.b = label.color.a = 1.0
            label.text = f"object {i}"
            msg.markers.append(label)
        self.pub.publish(msg)
        print(f"    published {len(objects)} object(s) on {SCENE_TOPIC}")


# ---------------------------------------------------------------- Part 3: VLM (points only)
class Pointer:
    """MolmoPoint-8B: give it a photo + a 'Point to ...' question, get back pixel points.
    Loading takes ~11 s (once); one question ~6 s. Same steps as the model card / vlm_point_test.py."""

    def __init__(self):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        t = time.time()
        print(f"loading the VLM from {VLM_MODEL} ...")
        self.model = AutoModelForImageTextToText.from_pretrained(
            VLM_MODEL, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto", max_memory=VLM_MAX_MEMORY)
        self.processor = AutoProcessor.from_pretrained(VLM_MODEL, trust_remote_code=True, padding_side="left")
        placed = set(str(d) for d in self.model.hf_device_map.values())
        if placed - {"0", "1", "cuda:0", "cuda:1"}:
            raise SystemExit(f"VLM pieces not on a GPU: {placed} -> raise VLM_MAX_MEMORY")
        print(f"VLM loaded in {time.time() - t:.0f} s (GPU 0 {torch.cuda.memory_allocated(0) / 1e9:.1f} GB, "
              f"GPU 1 {torch.cuda.memory_allocated(1) / 1e9:.1f} GB)")

    def point(self, rgb, polygon=None, question=VLM_PROMPT):
        """-> (list of (x, y) pixel points in the FULL photo, the model's raw answer, seconds).
        With `polygon` (paper outline), the VLM only gets the cut-out of the paper."""
        from PIL import Image as PILImage
        torch = self.torch
        t = time.time()
        img, (left, top) = cut_to_paper(rgb, polygon) if polygon else (rgb, (0, 0))
        messages = [{"role": "user", "content": [{"type": "text", "text": question},
                                                 {"type": "image", "image": PILImage.fromarray(img)}]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
            return_dict=True, padding=True, return_pointing_metadata=True)
        metadata = inputs.pop("metadata")
        inputs = {k: v.to("cuda:0") for k, v in inputs.items()}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model.generate(**inputs, logits_processor=self.model.build_logit_processor_from_inputs(inputs),
                                      max_new_tokens=200)
        answer = self.processor.post_process_image_text_to_text(
            out[:, inputs["input_ids"].size(1):], skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]
        pts = self.model.extract_image_points(answer, metadata["token_pooling"], metadata["subpatch_mapping"],
                                              metadata["image_sizes"])
        pts = [(float(x) + left, float(y) + top) for _, _, x, y in pts]          # back to full-photo pixels
        if polygon:
            pts = [p for p in pts if inside_polygon(p[0], p[1], polygon)]   # dots on the grey area: drop
        return pts, answer, time.time() - t


def save_points_picture(path, rgb, points, polygon=None, dropped=()):
    """The photo with a numbered red circle on every kept object (+ the paper outline in blue,
    dropped dots as small grey crosses)."""
    from PIL import Image as PILImage, ImageDraw
    img = PILImage.fromarray(rgb)
    d = ImageDraw.Draw(img)
    if polygon:
        d.polygon(polygon, outline=(40, 120, 255))
    for x, y, _ in dropped:
        d.line((x - 6, y - 6, x + 6, y + 6), fill=(150, 150, 150), width=2)
        d.line((x - 6, y + 6, x + 6, y - 6), fill=(150, 150, 150), width=2)
    for i, (x, y, *_) in enumerate(points, 1):
        d.ellipse((x - 9, y - 9, x + 9, y + 9), outline=(255, 0, 0), width=3)
        d.text((x + 12, y - 12), f"#{i}", fill=(255, 0, 0))
    img.save(path)


def report_points(kept, dropped, answer, secs):
    print(f"    VLM answered in {secs:.1f} s: {len(kept) + len(dropped)} dot(s) -> "
          f"{len(kept)} object(s) after the depth check")
    for i, (x, y, hgt) in enumerate(kept, 1):
        print(f"      #{i}  pixel x={x:.0f}  y={y:.0f}   {hgt * 100:.1f} cm high")
    for x, y, why in dropped:
        print(f"      dropped  pixel x={x:.0f}  y={y:.0f}   {why}")
    if not kept and not dropped:
        print(f"      (no dots - raw answer: {answer[:200]})")


def scan_once(cam: CameraInput, pointer: Pointer, scene=None):
    """Part 3 test: one VLM question on the current camera picture, no change detection."""
    wait_for_camera(cam)
    stamp, rgb, depth = cam.latest()
    R, t, _ = load_calibration()
    hmap = HeightMap(cam.K, R, t)
    plane = hmap.fit_table(hmap.points(depth))
    polygon = paper_area(cam.K, R, t, plane, rgb.shape)
    points, answer, secs = pointer.point(rgb, polygon)
    kept, dropped = check_dots(points, depth, cam.K, R, t, plane)
    report_points(kept, dropped, answer, secs)
    objects = measure_objects(kept, depth, cam.K, R, t, plane)
    report_objects(objects)
    if scene is not None:
        scene.publish(objects)
        time.sleep(0.5)                                # give the message time to leave before we stop
    folder = os.path.join("scans", time.strftime("%Y-%m-%d_%H%M%S") + "_once")
    os.makedirs(folder, exist_ok=True)
    PILsave = os.path.join(folder, "points_001.png")
    save_objects_picture(PILsave, rgb, objects, cam.K, R, t, polygon, dropped)
    print(f"saved {PILsave}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-camera", action="store_true", help="Part 1 test: check the camera input")
    ap.add_argument("--test-change", action="store_true", help="Part 2 test: change detection")
    ap.add_argument("--scan-once", action="store_true", help="Part 3 test: one VLM question, then stop")
    ap.add_argument("--run", action="store_true", help="Parts 1-3: change detection + VLM scan on every change")
    args = ap.parse_args()
    rclpy.init()
    cam = CameraInput()
    arm = ArmWatcher(cam)                      # listens on the same ROS node
    scene = ScenePublisher(cam)                # part 6: sends on the same ROS node
    stop_ros = start_ros(cam)
    try:
        if args.test_camera:
            test_camera(cam)
        elif args.test_change:
            test_change(cam, arm)
        elif args.scan_once:
            scan_once(cam, Pointer(), scene)
        elif args.run:
            test_change(cam, arm, Pointer(), scene)
        else:
            print("use --test-camera (part 1), --test-change (part 2), --scan-once or --run (part 3)")
    except KeyboardInterrupt:
        print()
    finally:
        stop_ros()
        cam.destroy_node()
        if rclpy.ok():                         # after Ctrl+C ROS has already shut itself down
            rclpy.shutdown()


if __name__ == "__main__":
    main()
