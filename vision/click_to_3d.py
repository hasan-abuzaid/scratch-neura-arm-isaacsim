#!/usr/bin/env python3
"""Click a pixel in the RealSense colour image -> its 3D point in the camera frame.

Step 1 of the vision pipeline: pixel + depth + camera intrinsics = 3D point.

Run (camera driver already running with align_depth.enable:=true):
    conda deactivate; source /opt/ros/humble/setup.bash
    python3 click_to_3d.py

Left-click a point in the window: the terminal prints the pixel, the depth and the
3D point (metres) in the camera's OPTICAL frame:
    x -> right in the image, y -> down in the image, z -> straight out of the lens.
Press q in the window to quit.
"""
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

COLOR = "/camera/camera/color/image_raw"
DEPTH = "/camera/camera/aligned_depth_to_color/image_raw"   # depth re-projected onto the colour pixels
INFO = "/camera/camera/color/camera_info"                   # intrinsics of the colour camera
DEPTH_SCALE = 0.001     # D455 aligned depth is uint16 in millimetres
PATCH = 2               # median over a (2*PATCH+1)^2 window: one pixel is often 0 (no depth)


def deproject(u: float, v: float, z: float, K: np.ndarray) -> np.ndarray:
    """THE core formula (pinhole camera model, inverted).

    A 3D point (X, Y, Z) in the camera frame lands on pixel
        u = fx * X / Z + cx,     v = fy * Y / Z + cy
    fx, fy = focal length in pixels, cx, cy = principal point (where the lens axis
    hits the image). Solving for X and Y, with Z measured by the depth camera:
    """
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.array([x, y, z])


def depth_at(depth: np.ndarray, u: int, v: int) -> float | None:
    """Depth in metres at (u, v): median of the valid pixels around it, None if none."""
    h, w = depth.shape
    win = depth[max(0, v - PATCH):min(h, v + PATCH + 1), max(0, u - PATCH):min(w, u + PATCH + 1)]
    valid = win[win > 0]
    return float(np.median(valid)) * DEPTH_SCALE if valid.size else None


class ClickTo3D(Node):
    def __init__(self):
        super().__init__("click_to_3d")
        self.bridge = CvBridge()
        self.K = None
        self.color = self.depth = None
        self.marks = []                      # (u, v, text) drawn on the image
        self.create_subscription(CameraInfo, INFO, self.on_info, 10)
        sync = ApproximateTimeSynchronizer([Subscriber(self, Image, COLOR), Subscriber(self, Image, DEPTH)],
                                           queue_size=10, slop=0.05)
        sync.registerCallback(self.on_images)
        cv2.namedWindow("click_to_3d")
        cv2.setMouseCallback("click_to_3d", self.on_click)
        self.get_logger().info(f"waiting for {COLOR}, {DEPTH}, {INFO} ...")

    def on_info(self, msg: CameraInfo):
        if self.K is None:
            self.K = np.array(msg.k, dtype=float).reshape(3, 3)
            self.get_logger().info(f"intrinsics {msg.width}x{msg.height}: fx={self.K[0,0]:.1f} "
                                   f"fy={self.K[1,1]:.1f} cx={self.K[0,2]:.1f} cy={self.K[1,2]:.1f}")

    def on_images(self, color: Image, depth: Image):
        self.color = self.bridge.imgmsg_to_cv2(color, "bgr8")
        self.depth = self.bridge.imgmsg_to_cv2(depth, "passthrough")

    def on_click(self, event, u, v, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or self.depth is None or self.K is None:
            return
        z = depth_at(self.depth, u, v)
        if z is None:
            print(f"pixel ({u}, {v}): no depth there (too close, too shiny/dark, or shadowed)")
            self.marks.append((u, v, "no depth"))
            return
        x, y, z = deproject(u, v, z, self.K)
        print(f"pixel ({u:4d}, {v:4d})  depth {z * 1000:6.1f} mm  ->  "
              f"camera frame  x={x:+.3f}  y={y:+.3f}  z={z:.3f} m")
        if len(self.marks) >= 1 and self.marks[-1][2] != "no depth":
            pu, pv, _ = self.marks[-1]
            zp = depth_at(self.depth, pu, pv)
            if zp:
                d = np.linalg.norm(deproject(u, v, z, self.K) - deproject(pu, pv, zp, self.K))
                print(f"    distance to previous click: {d * 1000:.1f} mm")
        self.marks = (self.marks + [(u, v, f"{x:+.2f} {y:+.2f} {z:.2f}")])[-6:]

    def draw(self):
        if self.color is None:
            return True
        img = self.color.copy()
        for u, v, text in self.marks:
            cv2.drawMarker(img, (u, v), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(img, text, (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.imshow("click_to_3d", img)
        return (cv2.waitKey(1) & 0xFF) != ord("q")


def main():
    rclpy.init()
    node = ClickTo3D()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            if not node.draw():
                break
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
