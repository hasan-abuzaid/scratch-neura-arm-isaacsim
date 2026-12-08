"""Offline test of vision/cube_detection.py - no camera needed:  python3 tests/test_cube_detection.py

Renders a fake D455 depth image: the real calibration (camera pose) and intrinsics, a table at
z = -0.010 m (robot frame) and 4 cm cubes at KNOWN positions, plus depth noise. Then checks
that find_cubes() gives those positions back.
"""
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vision"))
import cube_detection as cd  # noqa: E402

K = np.array([[637.5, 0, 623.2], [0, 636.0, 354.3], [0, 0, 1]])
W, H = 1280, 720
TABLE_Z = -0.010
cal = cd.Calibration.load(str(ROOT / "vision/camera_calibration.json"))


def render(boxes, noise_mm=3.0, seed=0):
    """Ray-cast every pixel. boxes: (cx, cy, z_bottom, size, height, yaw_deg).
    Returns the depth image (uint16 mm, = z in the camera frame) and a BGR colour image."""
    v, u = np.mgrid[0:H, 0:W]
    d_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)  # z = 1
    d = d_cam @ cal.R.T                                  # ray directions in the robot frame
    o = cal.t                                            # camera centre in the robot frame
    lam = (TABLE_Z - o[2]) / d[..., 2]                   # hit the table plane
    lam[lam <= 0] = np.inf
    color = np.full((H, W, 3), 235, np.uint8)            # white table
    for (cx, cy, zb, s, hgt, yaw, bgr) in boxes:          # slab test in the box's own frame
        c, sn = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        Rb = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
        ol = Rb.T @ (o - [cx, cy, zb + hgt / 2])
        dl = d @ Rb                                       # = Rb.T @ d for every ray
        half = np.array([s / 2, s / 2, hgt / 2])
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (-half - ol) / dl, (half - ol) / dl
        tn = np.minimum(t1, t2).max(-1)
        tf = np.maximum(t1, t2).min(-1)
        hit = (tn <= tf) & (tn > 0) & (tn < lam)
        lam[hit] = tn[hit]
        color[hit] = bgr
    rng = np.random.default_rng(seed)
    depth = lam + rng.normal(0, noise_mm / 1000, lam.shape)  # lam = z in camera frame (ray has z = 1)
    depth[~np.isfinite(lam)] = 0
    return np.clip(depth * 1000, 0, 65535).astype(np.uint16), color


cubes = [  # (x, y, z_bottom, size, height, yaw, colour BGR)
    (0.093, -0.810, TABLE_Z, 0.04, 0.04, 0, (40, 40, 220)),        # red, where the real one was on 7 Dec
    (-0.30, -0.70, TABLE_Z, 0.04, 0.04, 30, (200, 60, 30)),        # blue, rotated 30 deg
    (-0.10, -0.95, TABLE_Z, 0.04, 0.08, -20, (40, 200, 40)),       # green 2-cube stack, -20 deg
    (0.20, -0.65, TABLE_Z, 0.10, 0.03, 10, (40, 200, 230)),        # yellow 10 cm box: NOT a cube
]
depth, color = render(cubes)
dets, info = cd.find_cubes(depth, K, cal, color=color)
print(f"table plane {np.round(info['table_plane'], 4).tolist()}, noise {info['table_noise_mm']:.1f} mm, "
      f"{len(dets)} objects")
for d in dets:
    print(f"  x={d.x:+.3f} y={d.y:+.3f} top z={d.z_top:+.3f} h={d.height * 100:.1f} cm yaw={d.yaw_deg:+.0f} "
          f"size={d.size[0] * 100:.1f}x{d.size[1] * 100:.1f} cm cube={d.is_cube} stack={d.stack} {d.color}")

assert len(dets) == 4, f"expected 4 objects, got {len(dets)}"
worst = 0.0
for (x, y, zb, s, hgt, yaw, _), name, cube, stack in zip(
        cubes, ["red", "blue", "green", "yellow"], [True, True, True, False], [1, 1, 2, 0]):
    d = min(dets, key=lambda d: math.hypot(d.x - x, d.y - y))
    err = math.hypot(d.x - x, d.y - y) * 1000
    worst = max(worst, err)
    assert err < 6, f"{name}: xy error {err:.1f} mm"
    assert abs(d.z_top - (zb + hgt)) < 0.006, f"{name}: top z {d.z_top:.3f} vs {zb + hgt:.3f}"
    assert d.is_cube == cube and d.stack == stack, f"{name}: cube={d.is_cube} stack={d.stack}"
    assert d.color == name, f"colour {d.color} vs {name}"
    if cube:
        dyaw = (d.yaw_deg - yaw + 45) % 90 - 45
        assert abs(dyaw) < 6, f"{name}: yaw {d.yaw_deg:.1f} vs {yaw}"
print(f"positions ok, worst xy error {worst:.1f} mm")

# tracker: jittery frames -> smooth, confirmed after 3 frames
tr = cd.CubeTracker()
for i in range(6):
    dep, col = render(cubes[:2], noise_mm=6.0, seed=i + 1)
    out = tr.update(cd.find_cubes(dep, K, cal, color=col)[0])
    assert (len(out) == 2) == (i >= 2), f"frame {i}: {len(out)} confirmed"
print("tracker ok")

# empty table -> nothing
dep, _ = render([], noise_mm=6.0)
assert cd.find_cubes(dep, K, cal)[0] == [], "found objects on an empty table"
print("empty table ok")
print("ALL OK")
