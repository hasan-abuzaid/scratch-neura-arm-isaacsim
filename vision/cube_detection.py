"""Find cubes on the table from one RealSense depth image -> positions in ROBOT coordinates.

Pure numpy/OpenCV, no ROS: the ROS node (detect_cubes.py) and the offline test
(tests/test_cube_detection.py) both use these functions.

The idea (geometry, not colour):
  1. every depth pixel -> 3D point in the camera frame (pinhole model, same as click_to_3d.py)
  2. camera frame -> robot frame with the calibration: p_robot = R @ p_camera + t
  3. fit the table surface (a plane) to the points: most of the image IS table
  4. height of every point above that plane; points > MIN_HEIGHT_M stick out = objects
  5. top view grid of the object points -> connected blobs = one blob per object
  6. per blob: its TOP FACE (points near the blob's highest height) gives centre, rotation, size

Why the top face: the camera looks at the cubes from the side (~51 deg down). Side faces and
edge pixels have bad depth ("flying pixels" smeared along the view ray), the top face is seen
well. Heights are measured from the fitted table, so a constant depth error (the D455 reads
~3 % short at this angle) mostly cancels out.
"""
import json
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

DEPTH_SCALE = 0.001          # D455 aligned depth: uint16 millimetres
PIXEL_STRIDE = 2             # use every 2nd pixel in u and v (1280x720 -> 230k points, fast enough)
CELL_M = 0.004               # top-view grid cell, 4 mm
MIN_HEIGHT_M = 0.012         # a point must stick out at least 12 mm above the table (depth jitter is +-5-8 mm)
MAX_HEIGHT_M = 0.30          # ignore anything taller (the arm reaching into the view, a person)
MIN_FOOTPRINT_M = 0.020      # blobs smaller than 2 x 2 cm are noise
TOP_BAND_M = 0.010           # top face = points within 10 mm of the blob's top
CUBE_M = 0.040               # the 4 cm cubes
CUBE_SIZE_TOL_M = 0.015      # a blob counts as a cube if its top face is 4 cm +- 1.5 cm


@dataclass
class Calibration:
    R: np.ndarray            # 3x3, camera optical frame -> robot frame
    t: np.ndarray            # 3
    robot_frame: str

    @staticmethod
    def load(path: str) -> "Calibration":
        c = json.load(open(path))
        return Calibration(np.array(c["R"], float), np.array(c["t"], float), c.get("robot_frame", "lara8_root_link"))


@dataclass
class Workspace:
    """Only look inside this box (robot frame, metres). Default = the calibration mat
    (marker centres x -0.47..0.24, y -0.92..-0.64) + 10 cm margin: excludes the robot's plate."""
    x: tuple = (-0.58, 0.35)
    y: tuple = (-1.03, -0.53)

    @staticmethod
    def load(path: str) -> "Workspace":
        w = json.load(open(path))
        return Workspace(tuple(w["x"]), tuple(w["y"]))


@dataclass
class Detection:
    x: float                 # centre of the top face, robot frame (m)
    y: float
    z_top: float             # height of the top face (m, robot frame)
    height: float            # top face above the table (m)
    yaw_deg: float           # rotation about z, -45..45 (a square looks the same every 90 deg)
    size: tuple              # top face side lengths (m)
    is_cube: bool
    stack: int               # cubes in the stack (height / 4 cm), 0 if not a cube
    color: str
    uv: tuple                # pixel of the centre, for drawing
    n_points: int
    extra: dict = field(default_factory=dict)


def depth_to_robot(depth: np.ndarray, K: np.ndarray, cal: Calibration, stride: int = PIXEL_STRIDE):
    """Depth image -> (N,3) points in the robot frame + their pixel coords (N,2)."""
    h, w = depth.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[::stride, ::stride].astype(np.float64) * DEPTH_SCALE
    ok = z > 0                                       # 0 = no depth at that pixel
    u, v, z = u[ok], v[ok], z[ok]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    p_cam = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=1)   # pinhole model, inverted
    p_rob = p_cam @ cal.R.T + cal.t                   # = R @ p for every point
    return p_rob, np.stack([u, v], axis=1)


def fit_table_plane(p: np.ndarray):
    """Plane z = a*x + b*y + c through the table points. Robust: start at the median height
    (most points are table), keep points close to it, least squares, repeat tighter."""
    keep = np.abs(p[:, 2] - np.median(p[:, 2])) < 0.015
    coef = np.array([0.0, 0.0, np.median(p[:, 2])])
    for band in (0.010, 0.005):
        A = np.c_[p[keep, 0], p[keep, 1], np.ones(keep.sum())]
        coef, *_ = np.linalg.lstsq(A, p[keep, 2], rcond=None)
        keep = np.abs(p[:, 2] - (p[:, :2] @ coef[:2] + coef[2])) < band
    resid = p[keep, 2] - (p[keep, :2] @ coef[:2] + coef[2])
    return coef, float(np.std(resid)), float(keep.mean())


def color_name(bgr_pixels: np.ndarray) -> str:
    """Rough colour label from the median colour of the top-face pixels."""
    if len(bgr_pixels) == 0:
        return "?"
    b, g, r = np.median(bgr_pixels, axis=0).astype(np.uint8)
    hue, sat, val = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0]
    if val < 50:
        return "black"
    if sat < 50:
        return "white" if val > 170 else "grey"
    hue = int(hue) * 2                                  # OpenCV hue is 0..180
    for limit, name in ((15, "red"), (40, "orange"), (70, "yellow"), (160, "green"),
                        (200, "cyan"), (260, "blue"), (320, "purple"), (361, "red")):
        if hue < limit:
            return name
    return "?"


def find_cubes(depth: np.ndarray, K: np.ndarray, cal: Calibration, ws: Workspace = Workspace(),
               color: np.ndarray | None = None):
    """-> (list of Detection, info dict). `color` (BGR image, same size) is only used for labels."""
    p, uv = depth_to_robot(depth, K, cal)
    inside = (p[:, 0] > ws.x[0]) & (p[:, 0] < ws.x[1]) & (p[:, 1] > ws.y[0]) & (p[:, 1] < ws.y[1])
    p, uv = p[inside], uv[inside]
    info = {"points": int(len(p))}
    if len(p) < 1000:
        info["error"] = "almost no depth points inside the workspace - camera or workspace box wrong?"
        return [], info

    coef, noise, table_frac = fit_table_plane(p)
    info.update(table_plane=coef.tolist(), table_noise_mm=noise * 1000, table_fraction=table_frac)
    hgt = p[:, 2] - (p[:, :2] @ coef[:2] + coef[2])     # height above the table
    obj = (hgt > MIN_HEIGHT_M) & (hgt < MAX_HEIGHT_M)
    p, uv, hgt = p[obj], uv[obj], hgt[obj]

    # top-view grid: which 4 mm cells contain object points
    nx = int(math.ceil((ws.x[1] - ws.x[0]) / CELL_M))
    ny = int(math.ceil((ws.y[1] - ws.y[0]) / CELL_M))
    ix = ((p[:, 0] - ws.x[0]) / CELL_M).astype(int).clip(0, nx - 1)
    iy = ((p[:, 1] - ws.y[0]) / CELL_M).astype(int).clip(0, ny - 1)
    grid = np.zeros((ny, nx), np.uint8)
    np.add.at(grid, (iy, ix), 1)
    mask = (grid >= 1).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)   # fill small holes inside an object
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)    # remove single noisy cells
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    point_label = labels[iy, ix]

    dets = []
    min_cells = (MIN_FOOTPRINT_M / CELL_M) ** 2
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < min_cells:
            continue
        sel = point_label == k
        if sel.sum() < 30:
            continue
        hp, pp, uvp = hgt[sel], p[sel], uv[sel]
        top_h = float(np.percentile(hp, 95))
        top = hp > top_h - TOP_BAND_M
        if top.sum() < 20:
            continue
        top_h = float(np.median(hp[top]))      # the 95th percentile sits on the noise; the median is the face
        # top face outline: cells with top points, cleaned, largest piece
        tmask = np.zeros_like(mask)
        tmask[iy[sel][top], ix[sel][top]] = 1
        tmask = cv2.morphologyEx(tmask, cv2.MORPH_CLOSE, kernel)
        tn, tl, ts, _ = cv2.connectedComponentsWithStats(tmask, connectivity=8)
        if tn < 2:
            continue
        big = 1 + int(np.argmax(ts[1:, cv2.CC_STAT_AREA]))
        cy_, cx_ = np.nonzero(tl == big)
        cells = np.stack([ws.x[0] + (cx_ + 0.5) * CELL_M, ws.y[0] + (cy_ + 0.5) * CELL_M], axis=1).astype(np.float32)
        (rx, ry), (w, h), ang = cv2.minAreaRect(cells)
        w, h = w + CELL_M, h + CELL_M                        # cell centres -> cell edges
        yaw = ((ang + 45.0) % 90.0) - 45.0                    # square: same every 90 deg -> -45..45
        is_cube = all(abs(s - CUBE_M) < CUBE_SIZE_TOL_M for s in (w, h))
        plane_z = coef[0] * rx + coef[1] * ry + coef[2]
        cols = []
        if color is not None:
            tuv = uvp[top]
            cols = color[tuv[:, 1], tuv[:, 0]]
        centre_px = np.median(uvp[top], axis=0).astype(int)
        dets.append(Detection(
            x=float(rx), y=float(ry), z_top=float(plane_z + top_h), height=top_h, yaw_deg=float(yaw),
            size=(float(w), float(h)), is_cube=is_cube,
            stack=max(1, round(top_h / CUBE_M)) if is_cube else 0,
            color=color_name(cols) if color is not None else "?",
            uv=(int(centre_px[0]), int(centre_px[1])), n_points=int(sel.sum())))
    dets.sort(key=lambda d: (d.x, d.y))
    return dets, info


class CubeTracker:
    """Smooths detections over frames (depth jitters +-5-8 mm) and only reports an object
    after it was seen in CONFIRM frames in a row; forgets it after DROP missed frames."""
    MATCH_M, ALPHA, CONFIRM, DROP = 0.02, 0.3, 3, 5

    def __init__(self):
        self.tracks = []                                  # dicts: det, hits, misses, id
        self.next_id = 1

    def update(self, dets):
        unused = list(dets)
        for tr in self.tracks:
            best = min(unused, key=lambda d: math.hypot(d.x - tr["det"].x, d.y - tr["det"].y), default=None)
            if best and math.hypot(best.x - tr["det"].x, best.y - tr["det"].y) < self.MATCH_M:
                unused.remove(best)
                tr["det"] = self._blend(tr["det"], best)
                tr["hits"] += 1
                tr["misses"] = 0
            else:
                tr["misses"] += 1
        for d in unused:
            self.tracks.append({"det": d, "hits": 1, "misses": 0, "id": self.next_id})
            self.next_id += 1
        self.tracks = [t for t in self.tracks if t["misses"] < self.DROP]
        return [t for t in self.tracks if t["hits"] >= self.CONFIRM and t["misses"] == 0]

    def _blend(self, old: Detection, new: Detection) -> Detection:
        a = self.ALPHA
        mix = lambda o, n: (1 - a) * o + a * n
        # yaw is periodic every 90 deg: average on a circle (angle x 4)
        ang = math.atan2(mix(math.sin(math.radians(old.yaw_deg * 4)), math.sin(math.radians(new.yaw_deg * 4))),
                         mix(math.cos(math.radians(old.yaw_deg * 4)), math.cos(math.radians(new.yaw_deg * 4))))
        return Detection(x=mix(old.x, new.x), y=mix(old.y, new.y), z_top=mix(old.z_top, new.z_top),
                         height=mix(old.height, new.height), yaw_deg=math.degrees(ang) / 4,
                         size=(mix(old.size[0], new.size[0]), mix(old.size[1], new.size[1])),
                         is_cube=new.is_cube, stack=new.stack, color=new.color, uv=new.uv,
                         n_points=new.n_points)
