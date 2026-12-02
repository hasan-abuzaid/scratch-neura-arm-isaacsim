"""Configured multi-joint gripper positioning with simple grasp detection.

A close that is stopped by an object (fingers moved, then stalled before the
closed position) counts as a grasp; the closed target stays commanded so the
drive keeps squeezing the object.
"""
from __future__ import annotations
import asyncio
import math
import time
import numpy as np
import omni.timeline
from isaacsim.core.utils.types import ArticulationAction

# Grasp detection while closing: if the fingers stay within STALL_RANGE for
# STALL_SECONDS (contact jitter included) after having travelled, an object
# stopped them. If that never triggers, a close that ends at the timeout with
# travelled fingers is still treated as a grasp instead of an error.
STALL_RANGE = 0.0005   # m (or rad): max finger spread inside the window
STALL_SECONDS = 0.3
GRIPPER_CODE_VERSION = "grasp-detect-2"


def gripper_parameters(robot, profile: dict, action: str):
    config = profile.get("gripper")
    if not config:
        raise ValueError(f"Profile {profile['name']} has no configured gripper")
    if action not in ("open", "close"):
        raise ValueError("GRIPPER action must be open or close")
    names = config.get("joint_names", [])
    if not names or len(set(names)) != len(names):
        raise ValueError("Gripper joint names must be non-empty and unique")
    all_names = list(robot.dof_names)
    indices = np.asarray([all_names.index(name) for name in names], dtype=np.int32)
    target = np.asarray(config["open_positions" if action == "open" else "closed_positions"], dtype=float)
    if target.shape != (len(names),) or not np.all(np.isfinite(target)):
        raise ValueError("Invalid configured gripper targets")
    tolerance = float(config.get("tolerance", 0.001))
    duration = float(config.get("duration_seconds", 1.0))
    timeout = float(config.get("timeout_seconds", 5.0))
    if any(not math.isfinite(x) or x <= 0 for x in (tolerance, duration, timeout)):
        raise ValueError("Invalid gripper tolerance/duration/timeout")
    if config.get("position_unit") == "m":
        import omni.usd
        from pxr import UsdGeom
        stage = omni.usd.get_context().get_stage()
        if stage is None or not math.isclose(float(UsdGeom.GetStageMetersPerUnit(stage)), 1.0, abs_tol=1e-9):
            raise ValueError("Metre gripper profile requires metre stage units")
    elif config.get("position_unit") != "rad":
        raise ValueError("Gripper position_unit must be m or rad")
    # Existing project API for model limits, checked before any action.
    limits = np.asarray(robot._articulation_view.get_dof_limits(), dtype=float)
    if limits.ndim == 3:
        limits = limits[0]
    # PhysX stores limits as float32: 0.019 m reads back as 0.0189999994.
    # Accept targets within a micrometre/microradian of a limit and clamp them.
    lower, upper = limits[indices, 0], limits[indices, 1]
    epsilon = 1e-6
    if not np.all((target >= lower - epsilon) & (target <= upper + epsilon)):
        raise ValueError(f"Configured gripper target {target.tolist()} is outside loaded "
                         f"robot joint limits {np.stack([lower, upper], axis=1).tolist()}")
    target = np.clip(target, lower, upper)
    return indices, target, tolerance, duration, timeout


async def set_gripper(robot, profile: dict, action: str) -> dict:
    """Open/close a configured gripper and await the result.

    open:  waits until all fingers reach the open positions; a blocked open times out.
    close: finishes when the fingers reach the closed positions (grasped=False,
           nothing between the fingers) or when they moved and then stalled on an
           object (grasped=True). After a grasp the closed target stays commanded,
           so the drive keeps squeezing. Fingers that never move still time out.
    Stop/errors cancel new targets and request a hold at measured finger positions.
    """
    indices, target, tolerance, duration, timeout = gripper_parameters(robot, profile, action)
    timeline = omni.timeline.get_timeline_interface()
    if not timeline.is_playing():
        raise RuntimeError("Start simulation before using the gripper")
    def measured():
        values = np.asarray(robot.get_joint_positions(), dtype=float).reshape(-1)[indices]
        if not np.all(np.isfinite(values)):
            raise RuntimeError("Invalid gripper joint readback")
        return values
    start = measured().copy()
    def send(values):
        robot.apply_action(ArticulationAction(joint_positions=values.copy(), joint_indices=indices))
    try:
        for step in range(1, 41):
            if not timeline.is_playing():
                raise RuntimeError("Simulation stopped during gripper movement")
            send(start + (target - start) * step / 40.0)
            await asyncio.sleep(duration / 40.0)
        deadline = time.monotonic() + timeout
        unit = profile["gripper"]["position_unit"]
        history = []   # (time, positions) of the last STALL_SECONDS
        print(f"[Gripper] {action}: start={start.tolist()} target={target.tolist()} ({GRIPPER_CODE_VERSION})")

        def grasp_result(current, error, reason):
            print(f"[Gripper] close stopped by object ({reason}): positions={current.tolist()} "
                  f"gap to closed={error:.4f} {unit} -> grasp")
            # The closed target stays commanded, so the drive keeps squeezing.
            return {"action": action, "positions": current.tolist(), "max_error": error,
                    "unit": unit, "grasped": True}

        while True:
            if not timeline.is_playing():
                raise RuntimeError("Simulation stopped during gripper movement")
            now = time.monotonic()
            current = measured()
            error = float(np.max(np.abs(current - target)))
            if error <= tolerance:
                print(f"[Gripper] {action}: target reached, positions={current.tolist()}")
                return {"action": action, "positions": current.tolist(), "max_error": error,
                        "unit": unit, "grasped": False}
            travelled = float(np.max(np.abs(current - start)))
            if action == "close":
                history.append((now, current.copy()))
                history = [(t, v) for t, v in history if now - t <= STALL_SECONDS]
                window_full = now - history[0][0] >= STALL_SECONDS * 0.9
                spread = float(np.max(np.ptp(np.stack([v for _, v in history]), axis=0)))
                if window_full and spread < STALL_RANGE and travelled > tolerance:
                    return grasp_result(current, error, f"stalled, spread {spread * 1000:.3f} mm")
            if now >= deadline:
                if action == "close" and travelled > tolerance:
                    return grasp_result(current, error, "timeout after travel")
                raise TimeoutError(f"Gripper {action} target not reached; error={error:g}; check obstruction/configuration")
            await asyncio.sleep(0.05)
    except (asyncio.CancelledError, Exception):
        if timeline.is_playing():
            try:
                send(measured())
            except Exception:
                pass
        raise
