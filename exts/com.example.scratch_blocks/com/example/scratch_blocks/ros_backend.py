"""ROS 2 backend for Scratch Robot Blocks - same interface as NeuraPyBackend.

Talks to NEURA's official ROS 2 driver (neura_driver, ros2_control):
  reads  /joint_states                                       (sensor_msgs/JointState)
  sends  /joint_trajectory_arm_controller/joint_trajectory   (trajectory_msgs/JointTrajectory)

Requirements (see ROS2_MIGRATION.md):
  * neura_driver running:  ros2 launch neura_driver neura_robot_bringup.launch.py robot_name:=lara8
  * robot GUI: Settings -> Interfaces -> C++ -> activate  (otherwise motion is silently ignored)
  * Isaac Sim started with its internal ROS 2 Humble libraries (rclpy importable)

Like NeuraPyBackend, every move method BLOCKS until the real arm has arrived.
Call them from a worker thread (the runner already does), never from Isaac's main thread.

Lessons from the lab (2 Dec 2026) built in here:
  * joints are matched by NAME - /joint_states order is 1,3,4,5,2,6
  * the controller's "goal reached" proves nothing, so arrival is verified from /joint_states
  * if the arm doesn't arrive in time, the controller is told to hold where the arm is
  * the real 2FG7 gripper goes over NeuraPy (NEURA's ROS driver has no gripper interface)
"""
from __future__ import annotations

import math
import threading
import time
from math import isfinite, radians

DEFAULT_JOINT_NAMES = tuple(f"lara8_joint{i}" for i in range(1, 7))
JOINT_STATES_TOPIC = "/joint_states"
TRAJECTORY_TOPIC = "/joint_trajectory_arm_controller/joint_trajectory"

# NEURA LARA 8 datasheet V7 (01.11.2026): working range (+/- deg) and max speed (deg/s).
LARA8_LIMITS = {
    "lara8_joint1": (180.0, 130.0),
    "lara8_joint2": (180.0, 130.0),
    "lara8_joint3": (150.0, 150.0),
    "lara8_joint4": (180.0, 150.0),
    "lara8_joint5": (180.0, 180.0),
    "lara8_joint6": (360.0, 180.0),
}
UNKNOWN_JOINT_LIMITS = (180.0, 90.0)   # conservative for joints not in the table

ARRIVAL_TOLERANCE_DEG = 0.5   # real arm must end within this of the last target
ARRIVAL_MARGIN_S = 3.0        # extra time after the planned duration before giving up
TIME_FACTOR = 1.5             # cubic segments peak at 1.5x the average speed
MIN_SEGMENT_S = 0.2
MIN_MOVE_S = 1.0
HOLD_SECONDS = 0.5


# --------------------------------------------------------------------------- timing
def plan_timing(current: list[float], points: list[list[float]], max_speed_rad_s: list[float],
                stop_at_each: bool) -> tuple[list[float], list[list[float]]]:
    """Times (s from start) and velocities (rad/s) for a list of joint points.

    Each segment gets enough time that no joint exceeds its max speed, even at the
    peak of a cubic segment (TIME_FACTOR). stop_at_each=True: zero velocity at every
    point (WAVE, single moves). False: smooth pass-through velocities (linear paths),
    zero at the end.
    """
    times, t, previous = [], 0.0, current
    for point in points:
        segment = max(abs(b - a) / v for a, b, v in zip(previous, point, max_speed_rad_s))
        t += max(segment * TIME_FACTOR, MIN_SEGMENT_S)
        times.append(t)
        previous = point
    if times[-1] < MIN_MOVE_S:
        scale = MIN_MOVE_S / times[-1]
        times = [x * scale for x in times]

    dof = len(current)
    if stop_at_each:
        velocities = [[0.0] * dof for _ in points]
    else:
        velocities = []
        for i in range(len(points)):
            if i == len(points) - 1:
                velocities.append([0.0] * dof)
                continue
            before = points[i - 1] if i > 0 else current
            t_before = times[i - 1] if i > 0 else 0.0
            dt = times[i + 1] - t_before
            velocities.append([(b - a) / dt for a, b in zip(before, points[i + 1])])
    return times, velocities


# --------------------------------------------------------------------------- ROS link
class _RosLink:
    """One ROS node per Isaac Sim process: /joint_states subscriber + trajectory publisher,
    spun in a background thread so blocking callers can simply wait."""

    _instance: "_RosLink | None" = None
    _create_lock = threading.Lock()

    @classmethod
    def get(cls) -> "_RosLink":
        with cls._create_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self) -> None:
        try:
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from sensor_msgs.msg import JointState
            from trajectory_msgs.msg import JointTrajectory
        except ImportError as error:
            raise RuntimeError(
                f"ROS 2 is not available in this Isaac Sim ({error}). Start Isaac Sim with its "
                "internal ROS 2 libraries (see ROS2_MIGRATION.md) and enable isaacsim.ros2.bridge."
            ) from error
        if not rclpy.ok():
            rclpy.init()
        self._lock = threading.Lock()
        self._positions: dict[str, float] = {}
        self._stamp = 0.0
        self.node = rclpy.create_node("scratch_blocks_ros_backend")
        self.node.create_subscription(JointState, JOINT_STATES_TOPIC, self._on_state, 10)
        self.publisher = self.node.create_publisher(JointTrajectory, TRAJECTORY_TOPIC, 10)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)
        self._thread = threading.Thread(target=self._executor.spin, name="ros-backend-spin",
                                        daemon=True)
        self._thread.start()

    def _on_state(self, msg) -> None:
        with self._lock:
            self._positions.update(zip(msg.name, msg.position))
            self._stamp = time.monotonic()

    def joint_positions(self, names: tuple[str, ...], timeout: float = 2.0,
                        max_age: float = 0.5) -> list[float]:
        """Latest angles (rad) in the order of `names`; waits for a fresh /joint_states."""
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                age = time.monotonic() - self._stamp
                missing = [n for n in names if n not in self._positions]
                values = None if missing else [float(self._positions[n]) for n in names]
            if values is not None and age <= max_age and all(map(isfinite, values)):
                return values
            if time.monotonic() >= deadline:
                if self._stamp == 0.0:
                    raise RuntimeError(f"No {JOINT_STATES_TOPIC} received - is neura_driver running?")
                if missing:
                    raise RuntimeError(f"Joints not in {JOINT_STATES_TOPIC}: {missing}")
                raise RuntimeError(f"{JOINT_STATES_TOPIC} is stale ({age:.1f} s old)")
            time.sleep(0.01)

    def wait_for_controller(self, timeout: float = 2.0) -> None:
        deadline = time.monotonic() + timeout
        while self.publisher.get_subscription_count() == 0:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Nobody listens on {TRAJECTORY_TOPIC} - "
                                   "is neura_driver running with joint_trajectory_arm_controller?")
            time.sleep(0.02)

    def send(self, names, points, times, velocities=None) -> None:
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        from builtin_interfaces.msg import Duration
        msg = JointTrajectory()          # header stamp 0 = start now
        msg.joint_names = list(names)
        for i, (point, t) in enumerate(zip(points, times)):
            p = JointTrajectoryPoint()
            p.positions = [float(v) for v in point]
            if velocities is not None:
                p.velocities = [float(v) for v in velocities[i]]
            seconds = int(t)
            p.time_from_start = Duration(sec=seconds, nanosec=int(round((t - seconds) * 1e9)))
            msg.points.append(p)
        self.publisher.publish(msg)

    def shutdown(self) -> None:
        try:
            self._executor.shutdown()
            self.node.destroy_node()
        finally:
            _RosLink._instance = None


def shutdown_ros() -> None:
    """Call from the extension's on_shutdown to remove the node (optional)."""
    if _RosLink._instance is not None:
        _RosLink._instance.shutdown()


# --------------------------------------------------------------------------- reader
class RosReader:
    """Replaces the NeuraPy `Robot` used for Sync and the live mirror."""

    def __init__(self, joint_names: tuple[str, ...] = DEFAULT_JOINT_NAMES) -> None:
        self._names = tuple(joint_names)
        self._link = _RosLink.get()
        self.robot_name = "lara8 (ROS 2)"
        self._link.joint_positions(self._names, timeout=3.0)   # fail fast if the driver is off

    @property
    def dof(self) -> int:
        return len(self._names)

    def get_current_joint_angles(self) -> list[float]:
        """Radians, in the order of joint_names (joint 1..6 by default)."""
        return self._link.joint_positions(self._names)

    def stop(self) -> None:
        """NeuraPy compatibility - nothing to close, the driver keeps running."""


# --------------------------------------------------------------------------- backend
class RosBackend:
    """Real-arm commands over ROS 2. Same methods as NeuraPyBackend.

    joint_names: controller axis order used by the runner (the sim arm's dof_names).
    speed_percent / override: fraction of the datasheet max speed, like NeuraPy.
    acceleration_percent is accepted for compatibility; ROS timing uses TIME_FACTOR.
    """

    def __init__(self, joint_names: tuple[str, ...] = DEFAULT_JOINT_NAMES,
                 speed_percent: float = 25.0, acceleration_percent: float | None = None,
                 override: float = 1.0, gripper_connect=None) -> None:
        self._names = tuple(joint_names)
        # Real gripper: NEURA's ROS driver has no gripper interface, so the 2FG7 (a tool
        # on the NEURA controller) is driven over NeuraPy. gripper_connect() opens that
        # NeuraPy connection, only when INIT GRIPPER runs. Lab-tested 3 Dec 2026:
        # set_tool/release/grasp work while the C++ interface is active.
        self._gripper_connect = gripper_connect
        self._gripper_backend = None
        self._fraction = max(0.01, min(1.0, float(speed_percent) / 100.0 * float(override)))
        self._acceleration = acceleration_percent
        self._link = _RosLink.get()
        self._ready = False
        limits = [LARA8_LIMITS.get(n, UNKNOWN_JOINT_LIMITS) for n in self._names]
        self._range_rad = [radians(r) for r, _ in limits]
        self._max_speed = [radians(v) * self._fraction for _, v in limits]

    # ---- same interface as NeuraPyBackend
    def initialize(self) -> tuple[str, int]:
        self._ready = False
        self._link.joint_positions(self._names, timeout=3.0)
        self._link.wait_for_controller()
        self._ready = True
        return "lara8 (ROS 2)", len(self._names)

    def read_joint_angles(self) -> list[float]:
        return self._link.joint_positions(self._names)

    def move_all_joints(self, targets_degrees: list[float]) -> None:
        self._require_ready()
        if len(targets_degrees) != len(self._names):
            raise ValueError(f"Expected {len(self._names)} joint angles.")
        self._execute([[radians(a) for a in targets_degrees]], stop_at_each=True)

    def move_single_joint(self, axis_index: int, target_degrees: float) -> None:
        self._require_ready()
        if type(axis_index) is not int or not 0 <= axis_index < len(self._names):
            raise ValueError(f"Joint index must be between 0 and {len(self._names) - 1}.")
        target = self.read_joint_angles()
        target[axis_index] = radians(target_degrees)
        self._execute([target], stop_at_each=True)

    def wave_single_joint(self, axis_index: int, low_degrees: float, high_degrees: float,
                          cycles: float) -> int:
        """WAVE as one trajectory: high, low, high, ... with a smooth stop at each turn."""
        self._require_ready()
        if type(axis_index) is not int or not 0 <= axis_index < len(self._names):
            raise ValueError(f"Joint index must be between 0 and {len(self._names) - 1}.")
        if not (isfinite(low_degrees) and isfinite(high_degrees)) or high_degrees <= low_degrees:
            raise ValueError("WAVE: high must be larger than low.")
        half_swings = int(round(2 * float(cycles)))
        if half_swings < 1:
            raise ValueError("WAVE: at least half a cycle is required.")
        current = self.read_joint_angles()
        points = []
        for k in range(half_swings + 1):
            point = list(current)
            point[axis_index] = radians(high_degrees if k % 2 == 0 else low_degrees)
            points.append(point)
        self._execute(points, stop_at_each=True)
        return len(points)

    def move_joint_path(self, points_rad: list[list[float]]) -> int:
        """MOVE LINEAR / RELATIVE: all validated waypoints as ONE trajectory (no stops)."""
        self._require_ready()
        if not points_rad:
            raise ValueError("Empty joint path.")
        self._execute([list(map(float, p)) for p in points_rad], stop_at_each=False)
        return len(points_rad)

    def select_gripper(self, real_config: dict) -> str:
        """INIT GRIPPER on the real arm: NeuraPy connection + set_tool (same as Windows)."""
        if self._gripper_connect is None:
            raise RuntimeError("Real gripper: no NeuraPy connection configured.")
        if self._gripper_backend is None:
            try:
                from .neurapy_backend import NeuraPyBackend
            except ImportError:            # loaded outside the package (offline test)
                from neurapy_backend import NeuraPyBackend
            self._gripper_backend = NeuraPyBackend(self._gripper_connect())
        return self._gripper_backend.select_gripper(real_config)

    def gripper(self, action: str) -> float:
        """Open or close the real gripper over NeuraPy; returns the seconds taken."""
        if self._gripper_backend is None:
            raise RuntimeError("INIT GRIPPER is required before GRIPPER on the real robot.")
        return self._gripper_backend.gripper(action)

    def finish(self) -> None:
        """Close the NeuraPy gripper connection if one was opened. The ROS node is shared
        and the driver keeps running, so nothing else is closed."""
        if self._gripper_backend is not None:
            try:
                self._gripper_backend.finish()
            finally:
                self._gripper_backend = None

    def halt(self) -> None:
        """Stop where the arm is now (new target = current pose)."""
        current = self._link.joint_positions(self._names)
        self._link.send(self._names, [current], [HOLD_SECONDS], [[0.0] * len(current)])

    # ---- internals
    def _require_ready(self) -> None:
        if not self._ready:
            raise RuntimeError("INIT ROBOT is required before joint motion.")

    def _execute(self, points: list[list[float]], stop_at_each: bool) -> None:
        dof = len(self._names)
        for point in points:
            if len(point) != dof or not all(isfinite(v) for v in point):
                raise ValueError("Invalid joint target.")
            for name, value, limit in zip(self._names, point, self._range_rad):
                if abs(value) > limit:
                    raise RuntimeError(f"{name} target {math.degrees(value):.1f} deg is outside "
                                       f"+/-{math.degrees(limit):.0f} deg - nothing was moved.")
        current = self.read_joint_angles()
        times, velocities = plan_timing(current, points, self._max_speed, stop_at_each)
        self._link.wait_for_controller()
        self._link.send(self._names, points, times, velocities)

        final = points[-1]
        started = time.monotonic()
        deadline = started + times[-1] + ARRIVAL_MARGIN_S
        error = float("inf")
        while True:
            now = self._link.joint_positions(self._names)
            error = max(abs(math.degrees(a - b)) for a, b in zip(now, final))
            if error <= ARRIVAL_TOLERANCE_DEG:
                return
            if time.monotonic() >= deadline:
                break
            time.sleep(0.02)
        try:
            self.halt()
        finally:
            moved = max(abs(math.degrees(a - b)) for a, b in zip(now, current))
            hint = (" The arm did not move at all: is the C++ interface activated on the robot "
                    "GUI (Settings -> Interfaces -> C++)?" if moved < ARRIVAL_TOLERANCE_DEG else "")
            raise RuntimeError(f"Real arm did not reach the target: still {error:.1f} deg off "
                               f"after {time.monotonic() - started:.1f} s.{hint}")
