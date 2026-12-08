#!/usr/bin/env python3
"""Live cube detection from the RealSense D455 -> cube positions in ROBOT coordinates.

Step 2 of the vision pipeline (step 1 was click_to_3d.py): no clicking - every object
sticking out of the table is found automatically (see cube_detection.py for how).

Run (camera driver running with align_depth.enable:=true, see vision/RECALIBRATE.md step 1):
    conda deactivate; source /opt/ros/humble/setup.bash
    python3 vision/detect_cubes.py

Window: green box = cube, orange box = something else (not 4 cm), blue frame = workspace.
Terminal: the cube list is printed whenever it changes (and on key p), with the targets to
type into Isaac's MOVE LINEAR. Keys: p = print again, q = quit.

Publishes (frame lara8_root_link):
    /detected_cubes        geometry_msgs/PoseArray  centre of each (top) cube, yaw about z
    /detected_cubes_info   std_msgs/String          JSON with colour, stack height, size, ...
"""
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose, PoseArray
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cube_detection as cd  # noqa: E402

COLOR = "/camera/camera/color/image_raw"
DEPTH = "/camera/camera/aligned_depth_to_color/image_raw"
INFO = "/camera/camera/color/camera_info"
RATE_HZ = 5.0                # detections per second (one takes ~30 ms)

# Targets for Isaac's MOVE LINEAR (flange position). Same numbers as the PICK & PLACE preset.
TOOL_LENGTH_M = 0.144        # flange face -> fingertip bottom (measured 7 Dec)
GRIP_DEPTH_M = 0.020         # fingertips this far below the cube top when gripping (grip_cm = 2)
APPROACH_M = 0.080           # approach this far above the grip pose (lift_cm = 8)
# Isaac's world is 2.5 cm HIGHER than lara8_root_link (sim robot was lifted for the plate).
# Set to 0.0 once the sim floor is lowered instead (vision-calibration notes, option B).
ISAAC_Z_OFFSET_M = 0.025


class DetectCubes(Node):
    def __init__(self):
        super().__init__("detect_cubes")
        self.cal = cd.Calibration.load(os.path.join(HERE, "camera_calibration.json"))
        ws_file = os.path.join(HERE, "workspace.json")
        self.ws = cd.Workspace.load(ws_file) if os.path.exists(ws_file) else cd.Workspace()
        self.bridge = CvBridge()
        self.tracker = cd.CubeTracker()
        self.K = None
        self.color = self.depth = None
        self.cubes, self.info = [], {}
        self.last_printed = None
        self.create_subscription(CameraInfo, INFO, self.on_info, 10)
        sync = ApproximateTimeSynchronizer([Subscriber(self, Image, COLOR), Subscriber(self, Image, DEPTH)],
                                           queue_size=10, slop=0.05)
        sync.registerCallback(self.on_images)
        self.pub_poses = self.create_publisher(PoseArray, "/detected_cubes", 10)
        self.pub_info = self.create_publisher(String, "/detected_cubes_info", 10)
        self.create_timer(1.0 / RATE_HZ, self.detect)
        self.get_logger().info(f"workspace x {self.ws.x} y {self.ws.y} ({self.cal.robot_frame}); "
                               f"waiting for camera topics ...")

    def on_info(self, msg: CameraInfo):
        if self.K is None:
            self.K = np.array(msg.k, dtype=float).reshape(3, 3)

    def on_images(self, color: Image, depth: Image):
        self.color = self.bridge.imgmsg_to_cv2(color, "bgr8")
        self.depth = self.bridge.imgmsg_to_cv2(depth, "passthrough")

    def detect(self):
        if self.depth is None or self.K is None:
            return
        dets, self.info = cd.find_cubes(self.depth, self.K, self.cal, self.ws, self.color)
        if "error" in self.info:
            self.get_logger().warn(self.info["error"], throttle_duration_sec=5.0)
        self.cubes = self.tracker.update(dets)
        self.publish()
        key = [(round(t["det"].x, 2), round(t["det"].y, 2), t["det"].stack) for t in self.cubes]
        if key != self.last_printed:                     # print only when something changed
            self.last_printed = key
            self.print_list()

    def publish(self):
        stamp = self.get_clock().now().to_msg()
        msg = PoseArray()
        msg.header.stamp, msg.header.frame_id = stamp, self.cal.robot_frame
        info = []
        for t in self.cubes:
            d = t["det"]
            p = Pose()
            p.position.x, p.position.y = d.x, d.y
            p.position.z = d.z_top - (cd.CUBE_M / 2 if d.is_cube else d.height / 2)  # centre of the (top) cube
            p.orientation.z, p.orientation.w = math.sin(math.radians(d.yaw_deg) / 2), math.cos(math.radians(d.yaw_deg) / 2)
            msg.poses.append(p)
            info.append({"id": t["id"], "x": round(d.x, 4), "y": round(d.y, 4), "z_top": round(d.z_top, 4),
                         "height": round(d.height, 4), "yaw_deg": round(d.yaw_deg, 1),
                         "size": [round(s, 4) for s in d.size], "is_cube": d.is_cube, "stack": d.stack,
                         "color": d.color})
        self.pub_poses.publish(msg)
        self.pub_info.publish(String(data=json.dumps({"frame": self.cal.robot_frame, "objects": info})))

    def print_list(self):
        i = self.info
        print(f"\n[{time.strftime('%H:%M:%S')}] {len(self.cubes)} object(s)   "
              f"table z={i.get('table_plane', [0, 0, float('nan')])[2]:+.3f} m, "
              f"table noise {i.get('table_noise_mm', float('nan')):.1f} mm   (frame {self.cal.robot_frame})")
        for t in self.cubes:
            d = t["det"]
            kind = f"cube x{d.stack}" if d.is_cube else f"NOT a cube ({d.size[0] * 100:.0f}x{d.size[1] * 100:.0f} cm)"
            print(f"  #{t['id']:<3} {d.color:<7} {kind:<22} centre x={d.x:+.3f} y={d.y:+.3f}  "
                  f"top z={d.z_top:+.3f}  yaw {d.yaw_deg:+5.1f} deg")
            if d.is_cube:
                grip = d.z_top - GRIP_DEPTH_M + TOOL_LENGTH_M
                print(f"       Isaac MOVE LINEAR (flange): above x={d.x:.3f} y={d.y:.3f} "
                      f"z={grip + APPROACH_M + ISAAC_Z_OFFSET_M:.3f}  |  grip z={grip + ISAAC_Z_OFFSET_M:.3f}")

    def draw(self):
        if self.color is None:
            return True
        img = self.color.copy()
        if self.K is not None:
            self.draw_workspace(img)
        for t in self.cubes:
            d = t["det"]
            col = (0, 200, 0) if d.is_cube else (0, 140, 255)
            cv2.rectangle(img, (d.uv[0] - 25, d.uv[1] - 25), (d.uv[0] + 25, d.uv[1] + 25), col, 2)
            cv2.putText(img, f"#{t['id']} {d.x:+.3f} {d.y:+.3f} {d.z_top:+.3f}", (d.uv[0] - 25, d.uv[1] - 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        cv2.imshow("detect_cubes", img)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("p"):
            self.print_list()
        return k != ord("q")

    def draw_workspace(self, img):
        """Project the workspace box (at table height) into the image: shows what is searched."""
        z = self.info.get("table_plane", [0, 0, -0.01])[2]
        corners = [(self.ws.x[0], self.ws.y[0]), (self.ws.x[1], self.ws.y[0]),
                   (self.ws.x[1], self.ws.y[1]), (self.ws.x[0], self.ws.y[1])]
        pts = []
        for x, y in corners:
            pc = self.cal.R.T @ (np.array([x, y, z]) - self.cal.t)       # robot -> camera
            if pc[2] <= 0:
                return
            pts.append((int(self.K[0, 0] * pc[0] / pc[2] + self.K[0, 2]), int(self.K[1, 1] * pc[1] / pc[2] + self.K[1, 2])))
        cv2.polylines(img, [np.array(pts, np.int32)], True, (255, 120, 0), 2)


def main():
    rclpy.init()
    node = DetectCubes()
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
