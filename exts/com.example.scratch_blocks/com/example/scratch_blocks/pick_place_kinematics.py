"""PICK & PLACE approach poses: the joint angles `lift` metres straight above a saved pose.

Pick and Place are both saved at the table surface. The block approaches them from
(cubes x cube + lift) above, so it needs the pose that high above each of them with
the same gripper orientation. That pose is found with the same Lula IK the MOVE LINEAR
planner uses, stepping up in 5 mm increments so the solution stays on the same arm
configuration (no flips). Needs Isaac Sim with the simulation playing.
"""
from __future__ import annotations

import math

STEP_M = 0.005          # IK every 5 mm on the way up (same as MOVE LINEAR)
MAX_JUMP_RAD = 0.2      # larger joint change between steps = configuration flip


def above_pose_targets(robot, profile: dict, targets_text: str, lift_m: float) -> str:
    """Joint targets text ("name=deg, ...") of the pose lift_m straight above targets_text."""
    import numpy as np
    import omni.usd
    from isaacsim.core.utils.rotations import rot_matrix_to_quat
    from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver
    from .model import parse_joint_targets
    from .robot_profiles import resolve_kinematics
    from .robot_linear_adapter import kinematic_root_world_pose

    config = resolve_kinematics(profile, {})
    frame = config["end_effector_frame"]
    solver = LulaKinematicsSolver(robot_description_path=config["robot_description_path"],
                                  urdf_path=config["urdf_path"])
    stage = omni.usd.get_context().get_stage()
    solver.set_robot_base_pose(*kinematic_root_world_pose(stage, robot, config["robot_description_path"]))

    names = list(solver.get_joint_names())
    saved = parse_joint_targets(targets_text)
    missing = [n for n in names if n not in saved]
    if missing:
        raise ValueError(f"saved position has no angle for {missing}")
    joints = np.radians([float(saved[n]) for n in names])

    position, rotation = solver.compute_forward_kinematics(frame, joints)
    position = np.asarray(position, dtype=float).reshape(3)
    orientation = rot_matrix_to_quat(np.asarray(rotation, dtype=float).reshape(3, 3))

    steps = max(1, int(math.ceil(lift_m / STEP_M)))
    previous = joints
    for i in range(1, steps + 1):
        target = position + np.array([0.0, 0.0, lift_m * i / steps])
        solution, ok = solver.compute_inverse_kinematics(
            frame_name=frame, target_position=target, target_orientation=orientation,
            warm_start=previous)
        solution = np.asarray(solution, dtype=float).reshape(-1)
        if not ok or not np.all(np.isfinite(solution)):
            raise RuntimeError(f"no IK solution {lift_m * i / steps * 100:.1f} cm above the saved pose")
        if float(np.max(np.abs(solution - previous))) > MAX_JUMP_RAD:
            raise RuntimeError("the arm would flip configuration on the way up")
        previous = solution
    return ", ".join(f"{n}={round(math.degrees(v), 3):g}" for n, v in zip(names, previous))
