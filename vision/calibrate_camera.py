#!/usr/bin/env python3
"""Camera -> robot calibration from the mat (camera side) and the gripper touches (robot side).

Inputs (both in this folder):
  calib_camera_points.json  marker centres in the camera frame, written by marker_check.py
  robot_touches.json        flange pose for each marker while the gripper tip touched its cross
Output:
  camera_calibration.json   R, t with  p_robot = R @ p_camera + t   (metres, metric camera points)

Plain Python + numpy, no ROS needed:  python3 vision/calibrate_camera.py

The fit also estimates the mat's real print scale, so the --long value used in
marker_check.py does not need to be exact: the camera points are rescaled to the scale
that matches the robot's touches (the robot measures distances far more precisely than a ruler).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def fit_similarity(src: np.ndarray, dst: np.ndarray):
    """Umeyama: scale s, rotation R, translation t minimising |s R src + t - dst|^2."""
    ms, md = src.mean(0), dst.mean(0)
    A, B = src - ms, dst - md
    U, S, Vt = np.linalg.svd(A.T @ B / len(src))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    s = float((S * np.diag(D)).sum() / ((A ** 2).sum() / len(src)))
    return s, R, md - s * R @ ms


def main():
    cam = json.load(open(os.path.join(HERE, "calib_camera_points.json")))
    rob = json.load(open(os.path.join(HERE, "robot_touches.json")))
    saved_scale = float(cam.get("print_scale", 1.0))
    L = float(rob["tool_length_m"])
    ids = sorted(set(cam["points"]) & set(rob["touches"]), key=int)
    if len(ids) < 3:
        raise SystemExit(f"need at least 3 markers in both files, have {ids}")
    C = np.array([cam["points"][i] for i in ids], dtype=float)
    P = np.array([np.add(rob["touches"][i]["flange_xyz"], L * np.asarray(rob["touches"][i]["flange_z_axis"]))
                  for i in ids])                                   # tip = flange + L * flange z-axis
    s, R, t = fit_similarity(C, P)                                 # P ~ s R C + t
    true_scale = saved_scale * s                                   # real print scale of the mat
    res = np.linalg.norm((s * (R @ C.T)).T + t - P, axis=1) * 1000
    cam_pos, view = t, R @ np.array([0.0, 0.0, 1.0])
    print(f"markers used: {ids}")
    print(f"mat print scale: {true_scale:.4f}  (marker {70 * true_scale:.1f} mm, 20-23 {741 * true_scale:.1f} mm;"
          f" camera points were saved at {saved_scale:.4f})")
    print(f"fit error: RMS {np.sqrt((res ** 2).mean()):.1f} mm, worst {res.max():.1f} mm  per marker: "
          + ", ".join(f"{i}:{r:.1f}" for i, r in zip(ids, res)))
    print(f"camera position in {rob['base_frame']} (m): {np.round(cam_pos, 3).tolist()}, "
          f"looking along {np.round(view, 3).tolist()} ({np.degrees(np.arcsin(-view[2])):.0f} deg below horizontal)")
    out = {
        "description": "p_robot = R @ p_camera + t. p_camera: metric point in the RealSense colour optical frame "
                       "(x right, y down, z out of the lens), e.g. from pixel + depth or from marker_check.py "
                       "points multiplied by camera_points_scale. p_robot: point in the robot base frame.",
        "camera_frame": cam.get("frame", "camera_color_optical_frame"),
        "robot_frame": rob["base_frame"],
        "R": np.round(R, 6).tolist(), "t": np.round(t, 5).tolist(),
        "camera_points_scale": round(s, 5), "mat_print_scale": round(true_scale, 5),
        "tool_length_m": L, "markers": ids,
        "rms_mm": round(float(np.sqrt((res ** 2).mean())), 2),
        "per_marker_mm": {i: round(float(r), 2) for i, r in zip(ids, res)},
    }
    with open(os.path.join(HERE, "camera_calibration.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved -> {os.path.join(HERE, 'camera_calibration.json')}")


if __name__ == "__main__":
    main()
