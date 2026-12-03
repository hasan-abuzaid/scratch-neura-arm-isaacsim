"""Helpers for acting on the real Neura arm. No UI code, no Isaac Sim objects.

The safety rules of the "Act on real" workflow live here, in one place:
  * REAL_SPEED_PERCENT / REAL_ACCEL_PERCENT / REAL_OVERRIDE: fixed, slow motion
  * REAL_BLOCK_TYPES: blocks allowed to reach the real arm in this version
  * START_POSE_TOLERANCE_DEG: how far the real arm may be from the validated start
  * REAL_BACKEND: which connection drives the real arm - "ros" or "neurapy"
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterable

# Which connection drives the real arm:
#   "ros"     - Ubuntu + NEURA's ROS 2 driver (ros_backend.py), see ROS2_MIGRATION.md
#   "neurapy" - NeuraPy library (neurapy_backend.py), the Windows version
REAL_BACKEND = "ros"
ROS_SPEED_PERCENT = 25.0        # ROS: % of the datasheet max joint speed (times REAL_OVERRIDE)
ROS_UNSUPPORTED_BLOCKS: set[str] = set()   # gripper: NeuraPy inside RosBackend (3 Dec 2026)

REAL_ROBOT_IP = "192.168.2.13"
REAL_SPEED_PERCENT = 50.0       # NeuraPy move_joint speed, % of max (manual p. 118)
REAL_ACCEL_PERCENT = 10.0       # NeuraPy move_joint acceleration, % of max
REAL_OVERRIDE = 1.0             # set_override 0..1, multiplies the speed; 1.0 = no reduction (manual p. 212)
START_POSE_TOLERANCE_DEG = 0.5  # real arm must still be at the validated start pose
REAL_BLOCK_TYPES = {
    "initialize_robot", "move_joint", "move_all_joints", "wait", "set_speed",
    "print", "repeat", "end_repeat", "stop_program",
    "initialize_gripper", "gripper",   # 2FG7 via set_tool + release()/grasp(), lab-tested 20 Nov 2026
    "wave",   # one blended move_joint call (enable_blending) - added 23 Nov 2026, NOT yet lab-tested
    "move_linear", "move_relative",   # validated sim joint path as one blended move_joint - 26 Nov 2026, NOT yet lab-tested
    "pick_place",   # preset: expands to MOVE ALL / MOVE RELATIVE / GRIPPER (3 Dec 2026)
}

# NEURA LARA 8 datasheet (V7, 01.11.2026): max joint speed in deg/s, by joint number.
# The datasheet gives no acceleration limits.
LARA8_MAX_JOINT_SPEED_DEG_S = {1: 130.0, 2: 130.0, 3: 150.0, 4: 150.0, 5: 180.0, 6: 180.0}


def max_joint_speed_deg_s(joint_name: str, default: float = 180.0) -> float:
    """Datasheet max speed for 'lara8_jointN'; `default` for joints without a number."""
    import re
    match = re.search(r"(\d+)\s*$", str(joint_name))
    if match is None:
        return default
    return LARA8_MAX_JOINT_SPEED_DEG_S.get(int(match.group(1)), default)


def prepare_neurapy_import() -> None:
    """Prepare NeuraPy imports on Linux and Windows."""

    if sys.platform == "linux":
        # NeuraPy installed in a separate venv: set NEURAPY_SITE_PACKAGES to its
        # site-packages folder (several folders: separate with ':') before starting
        # Isaac Sim, e.g. export NEURAPY_SITE_PACKAGES=$HOME/neurapy-env/lib/python3.12/site-packages
        import glob
        paths = [p for p in os.environ.get("NEURAPY_SITE_PACKAGES", "").split(os.pathsep) if p]
        # default: the venv used in the lab, ~/neurapy-env (any Python 3 version)
        paths += sorted(glob.glob(os.path.expanduser("~/neurapy-env/lib/python3*/site-packages")))
        for path in paths:
            if os.path.isdir(path) and path not in sys.path:
                sys.path.append(path)
        return

    if sys.platform != "win32":
        return

    try:
        import win32api  # noqa: F401  (already works: nothing to do)
        return
    except ImportError:
        pass
    for parent in Path(sys.executable).resolve().parents:
        prebundle = parent / "exts" / "omni.pip.cloud" / "pip_prebundle"
        if prebundle.is_dir():
            for sub in ("win32", os.path.join("win32", "lib")):
                path = str(prebundle / sub)
                if path not in sys.path:
                    sys.path.append(path)
            dll_dir = prebundle / "pywin32_system32"
            if dll_dir.is_dir() and hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(dll_dir))
            break
    import pywintypes  # noqa: F401  (loads pywintypes3xx.dll)
    import win32api  # noqa: F401,F811


def connect(ip: str = REAL_ROBOT_IP) -> Any:
    """Open a reading connection to the real arm (Sync, live mirror).
    Blocks on the network: call from a worker thread."""
    if REAL_BACKEND == "ros":
        from .ros_backend import RosReader
        return RosReader()
    return connect_neurapy(ip)


def connect_neurapy(ip: str = REAL_ROBOT_IP) -> Any:
    """Open a NeuraPy connection. Blocks on the network: call from a worker thread."""
    prepare_neurapy_import()
    from neurapy.robot import Robot
    return Robot(socket_address=ip)


def make_backend(connection: Any, axis_names: tuple[str, ...]) -> Any:
    """Command backend for "Act on real" - RosBackend or NeuraPyBackend, same methods."""
    if REAL_BACKEND == "ros":
        from .ros_backend import RosBackend
        return RosBackend(joint_names=tuple(axis_names), speed_percent=ROS_SPEED_PERCENT,
                          override=REAL_OVERRIDE, gripper_connect=connect_neurapy)
    from .neurapy_backend import NeuraPyBackend
    return NeuraPyBackend(connection, speed_percent=REAL_SPEED_PERCENT,
                          acceleration_percent=REAL_ACCEL_PERCENT, override=REAL_OVERRIDE)


def describe_backend() -> str:
    if REAL_BACKEND == "ros":
        return f"ROS 2, speed {ROS_SPEED_PERCENT:g} % of datasheet max, override {REAL_OVERRIDE:g}"
    return f"NeuraPy, speed {REAL_SPEED_PERCENT:g} %, override {REAL_OVERRIDE:g}"


def program_fingerprint(blocks: Iterable[Any]) -> str:
    """Text that changes whenever any block type or value changes."""
    return json.dumps([[block.type, block.value] for block in blocks],
                      sort_keys=True, default=str)


def unsupported_blocks(blocks: Iterable[Any]) -> list[str]:
    allowed = REAL_BLOCK_TYPES - (ROS_UNSUPPORTED_BLOCKS if REAL_BACKEND == "ros" else set())
    return sorted({block.type for block in blocks if block.type not in allowed})


def max_deviation_deg(a: list[float], b: list[float]) -> float:
    """Largest joint difference in degrees; infinite if the lists don't match."""
    if len(a) != len(b):
        return math.inf
    return max((abs(math.degrees(x - y)) for x, y in zip(a, b)), default=0.0)
