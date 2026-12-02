"""ros_blocks.py - ROS 2 block runner prototype for the NEURA LARA 8 (Isaac Sim 5.1, 2 Dec 2026).

Proven on the real arm on 2 Dec 2026 from Isaac Sim's Script Editor.
Reference for ros_backend.py - see ROS2_MIGRATION.md.

Needs: neura_driver running, C++ interface activated on the robot GUI,
Isaac Sim started with its internal ROS 2 Humble libraries.

Blocking (freezes Isaac while running):  move_joint(j, deg, s), run_program([...])
Background (Isaac stays responsive):     start_program([...]), stop_program()
"""
import math, time, asyncio
import rclpy
import omni.kit.app
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

# ---------------- settings ----------------
# LARA 8 datasheet limits (deg, deg/s), joint 1..6
LIMITS_DEG   = [180, 180, 150, 180, 180, 360]
MAX_SPEED    = [130, 130, 150, 150, 180, 180]
SPEED_FACTOR = 0.25          # only allow 25 % of max speed for now
NAMES = [f"lara8_joint{i}" for i in range(1, 7)]
TRAJ_TOPIC = "/joint_trajectory_arm_controller/joint_trajectory"

# ---------------- ROS connection (created once, reused on every run) ----------------
if not rclpy.ok():
    rclpy.init()
if "_node" not in globals():
    _node = rclpy.create_node("isaac_block_sender")
    _latest = {}
    _node.create_subscription(JointState, "/joint_states",
                              lambda m: _latest.update(dict(zip(m.name, m.position))), 10)
    _pub = _node.create_publisher(JointTrajectory, TRAJ_TOPIC, 10)

_app = omni.kit.app.get_app()
if "_task" not in globals():
    _task = None
_stop_requested = False


# ---------------- shared helpers ----------------
def _send(pose, seconds):
    """Publish one trajectory point: all 6 joints to `pose` (rad) in `seconds`."""
    msg = JointTrajectory()
    msg.joint_names = NAMES
    pt = JointTrajectoryPoint()
    pt.positions = list(pose)
    pt.time_from_start = Duration(sec=int(seconds), nanosec=int((seconds % 1) * 1e9))
    msg.points = [pt]
    _pub.publish(msg)


def _check(pose, joint, degrees, seconds):
    """Safety check. Returns (target_deg, None) if OK, or (None, reason) if refused."""
    i = joint - 1
    target_deg = math.degrees(pose[i]) + degrees
    if abs(target_deg) > LIMITS_DEG[i]:
        return None, f"joint {joint} target {target_deg:.1f} deg outside ±{LIMITS_DEG[i]}"
    speed = abs(degrees) / seconds
    if speed > MAX_SPEED[i] * SPEED_FACTOR:
        return None, f"{speed:.1f} deg/s > allowed {MAX_SPEED[i]*SPEED_FACTOR:.1f} deg/s"
    return target_deg, None


# ---------------- blocking versions (simple, but freeze Isaac) ----------------
def read_pose():
    """Current real joint angles (rad), joint 1..6, matched by name."""
    _latest.clear()
    t0 = time.time()
    while len(_latest) < 6 and time.time() - t0 < 2.0:
        rclpy.spin_once(_node, timeout_sec=0.1)
    return [_latest[n] for n in NAMES]


def move_joint(joint, degrees, seconds):
    """Relative move of one joint (1..6) by `degrees` over `seconds`. Checks limits first."""
    pose = read_pose()
    target_deg, err = _check(pose, joint, degrees, seconds)
    if err:
        print(f"REFUSED: {err}")
        return False
    target = list(pose)
    target[joint - 1] = math.radians(target_deg)
    _send(target, seconds)
    print(f"SENT: joint {joint} {degrees:+} deg -> {target_deg:.1f} deg in {seconds} s")
    return True


def run_program(steps, tolerance_deg=0.5):
    """Blocking: steps = list of (joint, degrees, seconds), verified arrival on the real arm."""
    for n, (joint, degrees, seconds) in enumerate(steps, 1):
        expected = math.degrees(read_pose()[joint - 1]) + degrees
        print(f"--- block {n}: joint {joint} {degrees:+} deg in {seconds} s")
        if not move_joint(joint, degrees, seconds):
            print("PROGRAM STOPPED (block refused)")
            return False
        t0 = time.time()
        while True:
            now = math.degrees(read_pose()[joint - 1])
            if abs(now - expected) < tolerance_deg:
                print(f"    reached {now:.2f} deg after {time.time() - t0:.1f} s")
                break
            if time.time() - t0 > seconds + 3:
                print(f"PROGRAM STOPPED: joint {joint} at {now:.2f}, expected {expected:.2f}")
                return False
    print("PROGRAM DONE")
    return True


# ---------------- background versions (Isaac stays responsive) ----------------
async def read_pose_async(timeout=2.0):
    """Like read_pose(), but lets Isaac draw a frame between tries instead of blocking."""
    _latest.clear()
    t0 = time.time()
    while len(_latest) < 6:
        rclpy.spin_once(_node, timeout_sec=0)
        if time.time() - t0 > timeout:
            raise RuntimeError("no /joint_states received - is the driver running?")
        await _app.next_update_async()
    return [_latest[n] for n in NAMES]


async def run_program_async(steps, tolerance_deg=0.5):
    global _stop_requested
    _stop_requested = False

    # 1) check ALL blocks before the first move
    pose = await read_pose_async()
    planned = list(pose)
    for n, (joint, degrees, seconds) in enumerate(steps, 1):
        target_deg, err = _check(planned, joint, degrees, seconds)
        if err:
            print(f"PROGRAM REFUSED at block {n}: {err} (nothing moved)")
            return False
        planned[joint - 1] = math.radians(target_deg)
    print(f"all {len(steps)} blocks checked OK - running")

    # 2) run block by block, verifying arrival on the real arm
    for n, (joint, degrees, seconds) in enumerate(steps, 1):
        pose = await read_pose_async()
        target_deg, _ = _check(pose, joint, degrees, seconds)
        target = list(pose)
        target[joint - 1] = math.radians(target_deg)
        _send(target, seconds)
        print(f"--- block {n}: joint {joint} {degrees:+} deg in {seconds} s")
        t0 = time.time()
        while True:
            if _stop_requested:
                hold = await read_pose_async()
                _send(hold, 0.5)                    # new target = where it is now -> stops
                print("PROGRAM STOPPED by user")
                return False
            now = math.degrees((await read_pose_async())[joint - 1])
            if abs(now - target_deg) < tolerance_deg:
                print(f"    reached {now:.2f} deg after {time.time() - t0:.1f} s")
                break
            if time.time() - t0 > seconds + 3:
                print(f"PROGRAM STOPPED: joint {joint} at {now:.2f}, expected {target_deg:.2f}")
                return False
    print("PROGRAM DONE")
    return True


def start_program(steps):
    """Start a program in the background."""
    global _task
    if _task is not None and not _task.done():
        print("a program is already running - call stop_program() first")
        return
    _task = asyncio.ensure_future(run_program_async(steps))


def stop_program():
    """Stop the running background program; the arm halts where it is."""
    global _stop_requested
    _stop_requested = True
    print("stop requested")


print("ros_blocks ready (sync + async runner)")
