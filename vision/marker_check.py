#!/usr/bin/env python3
"""Check the camera against the calibration mat (ArUco DICT_4X4_50, IDs 20-25, 70 mm).

What it does, over 30 camera frames:
  1. finds markers 20-25 in the colour image (other IDs, e.g. the chess board, are ignored)
  2. computes the marker centres in 3D (camera frame, metres) in three ways:
       mat   - pose of the whole mat from all marker corners together      <- used for calibration
       PnP   - each marker alone, from its 4 corners and its size (70 mm)  <- independent check
       depth - from the depth image at each marker centre                  <- independent check
  3. compares the independently measured centre distances with the true ones on the mat
  4. fits the true mat layout onto the measured points and prints the leftover error (RMS)
  5. saves the averaged whole-mat centres to vision/calib_camera_points.json (input for calibration)

Run (camera driver running with align_depth.enable:=true; park the arm away from the mat):
    conda deactivate; source /opt/ros/humble/setup.bash
    python3 vision/marker_check.py --long 714.0 714.5
--long: the measured distances (mm) between the red crosses 20-23 and 21-22. The mat was
printed scaled; the tool scales the true layout and the marker size by their mean / 741 mm.
Without --long the mat is assumed to be printed at exactly 100 %.
Keys in the window:  r = measure again,  q = quit.
"""
import argparse
import json
import os
import sys
from itertools import combinations

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

COLOR = "/camera/camera/color/image_raw"
DEPTH = "/camera/camera/aligned_depth_to_color/image_raw"
INFO = "/camera/camera/color/camera_info"
NOMINAL_MARKER_M = 0.070
NOMINAL_LONG_MM = 741.0          # red cross 20-23 and 21-22 at 100 % print scale
FRAMES = 30
# Marker centres on the mat as designed (metres, mat frame: x across, y along, z = 0).
NOMINAL_MAT = {20: (0.045, 0.045), 21: (0.335, 0.045), 24: (0.045, 0.4155),
               25: (0.335, 0.4155), 23: (0.045, 0.786), 22: (0.335, 0.786)}
SCALE = 1.0                      # print scale, set from --long in main()
MARKER_M = NOMINAL_MARKER_M
MAT = dict(NOMINAL_MAT)


def set_scale(scale: float) -> None:
    """Use the mat as it was really printed: every length times `scale`."""
    global SCALE, MARKER_M, MAT
    SCALE = scale
    MARKER_M = NOMINAL_MARKER_M * scale
    MAT = {i: (x * scale, y * scale) for i, (x, y) in NOMINAL_MAT.items()}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib_camera_points.json")


def make_detector() -> "cv2.aruco.ArucoDetector":
    """ArUco detector with sub-pixel corner refinement: a 70 mm marker is only ~60 px wide
    here, so a 1 px corner error would already change the PnP distance by ~2 %."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)


def marker_centre_pnp(corners: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray | None:
    """3D centre of a square marker from its 4 image corners and known side length."""
    h = MARKER_M / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)  # ArUco corner order
    ok, rvec, tvec = cv2.solvePnP(obj, corners.astype(np.float64), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return tvec.reshape(3) if ok else None


def mat_corners_3d(i: int) -> np.ndarray:
    """The 4 corners of marker i on the mat (mat frame, z = 0), in ArUco's corner order
    (top-left, top-right, bottom-right, bottom-left as printed; the mat's y axis points down the page)."""
    x, y = MAT[i]
    h = MARKER_M / 2
    return np.array([[x - h, y - h, 0], [x + h, y - h, 0], [x + h, y + h, 0], [x - h, y + h, 0]])


def mat_pose(found: dict, K: np.ndarray, dist: np.ndarray):
    """Pose of the WHOLE mat from all visible marker corners at once (one PnP with up to 24
    points). Much more stable than one marker alone. Returns (R, t, reprojection error px)."""
    obj = np.vstack([mat_corners_3d(i) for i in found])
    img = np.vstack([found[i] for i in found]).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    return cv2.Rodrigues(rvec)[0], tvec.reshape(3), err


def marker_centre_depth(corners: np.ndarray, depth: np.ndarray, K: np.ndarray) -> np.ndarray | None:
    """3D centre from the depth image: median depth over the inner part of the marker."""
    c = corners.mean(axis=0)
    r = max(2, int(0.25 * np.linalg.norm(corners[0] - corners[2]) / 2))
    u, v = int(round(c[0])), int(round(c[1]))
    win = depth[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1]
    valid = win[win > 0]
    if valid.size == 0:
        return None
    z = float(np.median(valid)) * 0.001
    return np.array([(c[0] - K[0, 2]) * z / K[0, 0], (c[1] - K[1, 2]) * z / K[1, 1], z])


def fit_rigid(src: np.ndarray, dst: np.ndarray):
    """Best rotation R and translation t with R @ src + t ~ dst (Kabsch / SVD, least squares)."""
    cs, cd = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
    S = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ S @ U.T
    return R, cd - R @ cs


def report(points: dict, label: str) -> None:
    ids = sorted(points)
    print(f"\n--- {label}: distances between marker centres ---")
    print("  pair     measured    true     error")
    errs = []
    for a, b in combinations(ids, 2):
        true = np.linalg.norm(np.subtract(MAT[a], MAT[b])) * 1000
        meas = np.linalg.norm(points[a] - points[b]) * 1000
        errs.append(meas - true)
        print(f"  {a}-{b}   {meas:8.1f}  {true:7.1f}  {meas - true:+6.1f} mm")
    print(f"  mean |error| {np.mean(np.abs(errs)):.1f} mm, worst {np.max(np.abs(errs)):.1f} mm")
    if len(ids) >= 3:
        src = np.array([[*MAT[i], 0.0] for i in ids])
        dst = np.array([points[i] for i in ids])
        R, t = fit_rigid(src, dst)
        res = np.linalg.norm((R @ src.T).T + t - dst, axis=1) * 1000
        print(f"  mat layout fitted onto the measured points: RMS {np.sqrt(np.mean(res ** 2)):.1f} mm, "
              f"per marker " + ", ".join(f"{i}:{r:.1f}" for i, r in zip(ids, res)))


class MarkerCheck(Node):
    def __init__(self):
        super().__init__("marker_check")
        self.bridge = CvBridge()
        self.K = self.dist = None
        self.detector = make_detector()
        self.image = None
        self.reset()
        self.create_subscription(CameraInfo, INFO, self.on_info, 10)
        sync = ApproximateTimeSynchronizer([Subscriber(self, Image, COLOR), Subscriber(self, Image, DEPTH)], 10, 0.05)
        sync.registerCallback(self.on_images)
        self.get_logger().info("waiting for camera ... (park the arm away from the mat)")

    def reset(self):
        self.samples = {"mat": {i: [] for i in MAT}, "pnp": {i: [] for i in MAT}, "depth": {i: [] for i in MAT}}
        self.reproj = []
        self.frames = 0
        self.reported = False

    def on_info(self, msg: CameraInfo):
        if self.K is None:
            self.K = np.array(msg.k, dtype=float).reshape(3, 3)
            self.dist = np.array(msg.d, dtype=float) if len(msg.d) else np.zeros(5)
            self.get_logger().info(f"intrinsics fx={self.K[0,0]:.1f} fy={self.K[1,1]:.1f}, "
                                   f"distortion ({msg.distortion_model}) {np.round(self.dist, 4).tolist()}")

    def on_images(self, color: Image, depth: Image):
        if self.K is None:
            return
        img = self.bridge.imgmsg_to_cv2(color, "bgr8")
        dep = self.bridge.imgmsg_to_cv2(depth, "passthrough")
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        seen, found = [], {}
        if ids is not None:
            for c, i in zip(corners, ids.flatten()):
                i = int(i)
                if i not in MAT:
                    continue
                c = c.reshape(4, 2)
                seen.append(i)
                found[i] = c
                cv2.polylines(img, [c.astype(int)], True, (0, 255, 0), 2)
                cv2.putText(img, str(i), tuple(c[0].astype(int) + [0, -6]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                if self.frames < FRAMES:
                    p = marker_centre_pnp(c, self.K, self.dist)
                    d = marker_centre_depth(c, dep, self.K)
                    if p is not None:
                        self.samples["pnp"][i].append(p)
                    if d is not None:
                        self.samples["depth"][i].append(d)
        if self.frames < FRAMES and len(found) >= 2:
            pose = mat_pose(found, self.K, self.dist)
            if pose is not None:
                R, t, err = pose
                self.reproj.append(err)
                for i in MAT:
                    self.samples["mat"][i].append(R @ np.array([*MAT[i], 0.0]) + t)
        missing = sorted(set(MAT) - set(seen))
        txt = f"seen {sorted(seen)}" + (f"  MISSING {missing}" if missing else "")
        cv2.putText(img, txt, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255) if missing else (0, 200, 0), 2)
        self.image = img
        if self.frames < FRAMES:
            self.frames += 1
        elif not self.reported:
            self.reported = True
            self.finish()

    def finish(self):
        print(f"\n===== marker check over {FRAMES} frames =====")
        pts = {}
        for method in ("mat", "pnp", "depth"):
            pts[method] = {i: np.mean(v, axis=0) for i, v in self.samples[method].items() if len(v) >= FRAMES // 2}
        if pts["mat"]:
            print(f"\nWHOLE-MAT POSE (all corners together): reprojection error {np.mean(self.reproj):.2f} px "
                  f"(how well the true mat layout matches what the camera sees; < 1 px is good)")
            print("marker centres in the camera frame (metres) and their jitter over the frames:")
            for i in sorted(pts["mat"]):
                s = np.array(self.samples["mat"][i]) * 1000
                print(f"  {i}: x={pts['mat'][i][0]:+.4f} y={pts['mat'][i][1]:+.4f} z={pts['mat'][i][2]:.4f}   "
                      f"jitter {np.linalg.norm(s.std(0)):.1f} mm")
            with open(OUT, "w") as f:
                json.dump({"frame": "camera_color_optical_frame", "unit": "m", "method": "aruco_mat_pose",
                           "print_scale": round(SCALE, 5), "mat_points_m": {str(i): list(MAT[i]) for i in sorted(MAT)},
                           "frames": FRAMES, "marker_size_m": MARKER_M,
                           "reprojection_error_px": round(float(np.mean(self.reproj)), 3),
                           "points": {str(i): pts["mat"][i].round(5).tolist() for i in sorted(pts["mat"])}}, f, indent=2)
            print(f"saved -> {OUT}")
        print("\nINDEPENDENT CHECKS (each marker measured on its own; the errors show how good the camera is):")
        for method, label in (("pnp", "single-marker PnP (marker size 70 mm)"), ("depth", "depth image")):
            missing = sorted(set(MAT) - set(pts[method]))
            if missing:
                print(f"[{label}] not seen reliably: {missing}")
            if len(pts[method]) >= 2:
                report(pts[method], label)
        print("\npress r in the window to measure again, q to quit")

    def draw(self) -> bool:
        if self.image is not None:
            cv2.imshow("marker_check", self.image)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("r"):
            self.reset()
            print("\nmeasuring again ...")
        return key != ord("q")


def main():
    parser = argparse.ArgumentParser(description="ArUco calibration mat check")
    parser.add_argument("--long", nargs=2, type=float, metavar=("MM_20_23", "MM_21_22"),
                        help="measured red-cross distances 20-23 and 21-22 in mm")
    args, ros_args = parser.parse_known_args()
    if args.long:
        a, b = args.long
        if abs(a - b) > 2.0:
            print(f"WARNING: the two long sides differ by {abs(a - b):.1f} mm - the sheets are probably "
                  f"not joined straight; a reprint at 100 % is the safer fix.")
        set_scale((a + b) / 2 / NOMINAL_LONG_MM)
    print(f"mat print scale {SCALE:.4f} -> marker size {MARKER_M * 1000:.2f} mm, "
          f"20-21 = {(MAT[21][0] - MAT[20][0]) * 1000:.1f} mm, 20-23 = {(MAT[23][1] - MAT[20][1]) * 1000:.1f} mm")
    rclpy.init(args=[sys.argv[0]] + ros_args)
    node = MarkerCheck()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            if not node.draw():
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
