
from __future__ import annotations

import asyncio
import copy
import math
import time

import carb
from collections.abc import Callable

from .model import ProgramBlock, validate_linear_parameters, validate_initialize_parameters
from .neurapy_backend import NeuraPyBackend
from . import robot_control as control
from .robot_control import get_robot_properties

# Real REPEAT from a one-cycle validation (see start(validation=True)):
# - every REPEAT must end where it starts (sim joint poses within this tolerance),
#   otherwise later cycles would start from a pose that was never simulated;
# - before each replayed linear path the real arm must be at that path's start.
LOOP_CLOSURE_TOLERANCE_DEG = 1.0
REAL_PATH_START_TOLERANCE_DEG = 1.0


class ProgramRunner:

    def __init__(
        self,
        on_status: Callable[[str], None],
        on_active_block: Callable[[str | None], None],
        on_finished: Callable[[bool, bool], None] | None = None,
        on_real_gripper: Callable[[str], None] | None = None,
    ) -> None:

        self._on_status = on_status
        self._on_active_block = on_active_block
        # Called once per run: on_finished(success, real_robot).
        self._on_finished = on_finished
        # Called on the main thread when the REAL gripper is commanded ("open"/"close"),
        # so the simulated gripper can follow (NeuraPy cannot read the finger position).
        self._on_real_gripper = on_real_gripper

        self._task: asyncio.Task | None = None
        self._robot = None
        self._linear_plan = None
        self._profile = None
        # Joint paths of MOVE LINEAR / MOVE RELATIVE blocks validated in simulation,
        # by block id: a block inside a REPEAT is validated once and replayed in
        # every real cycle.
        self._validated_paths_by_id: dict[str, dict] = {}
        self._validation_run = False
        self._loops: list[dict] = []

    @property
    def is_running(self) -> bool:
        return (
            self._task is not None
            and not self._task.done()
        )

    def start(
        self,
        blocks: list[ProgramBlock],
        *,
        offline_joint_target: tuple[NeuraPyBackend, tuple[str, ...]] | None = None,
        validation: bool = False,
    ) -> bool:
        """validation=True (simulation run after Sync): every REPEAT runs ONCE.
        The run records each linear path and checks that every loop ends where
        it starts, so the real robot can later run all repetitions."""

        if self.is_running:
            return False

        snapshot = [
            ProgramBlock(
                id=block.id,
                type=block.type,
                value=copy.deepcopy(block.value),
                x=block.x,
                y=block.y,
                parent_id=block.parent_id,
                next_id=block.next_id,
            )
            for block in blocks
        ]

        # Expand matched REPEAT / END REPEAT pairs into a sequential snapshot.
        # The robot is initialized only once; ordinary actions are repeated.
        once = validation and offline_joint_target is None
        try:
            snapshot, loops = self._expand(snapshot, once=once)
        except ValueError as error:
            self._on_status(f"Repeat error: {error}")
            return False
        self._validation_run = once
        self._loops = loops if once else []
        self._task = asyncio.ensure_future(
            self._run(snapshot, offline_joint_target)
        )

        return True

    @staticmethod
    def _expand_repeats(blocks: list[ProgramBlock]) -> list[ProgramBlock]:
        """Expand nested, paired loops while preserving block IDs for highlighting."""
        return ProgramRunner._expand(blocks)[0]

    @staticmethod
    def _expand(blocks: list[ProgramBlock], once: bool = False):
        """Expand loops. once=True runs every REPEAT body a single time and also
        returns the loops as [{"id", "count", "start", "end"}] (indices into the
        expanded list, end exclusive) for the loop-closure check."""
        loops: list[dict] = []

        def section(start: int, nested: bool = False):
            expanded = []
            i = start
            while i < len(blocks):
                current = blocks[i]
                if current.type == "end_repeat":
                    if not nested:
                        raise ValueError("END REPEAT without REPEAT")
                    return expanded, i + 1
                if current.type == "repeat":
                    count = float(current.value)
                    if not math.isfinite(count) or not count.is_integer() or not 1 <= count <= 100:
                        raise ValueError("REPEAT expects an integer from 1 to 100")
                    first_child = len(loops)
                    inner, i = section(i + 1, nested=True)
                    if not inner:
                        raise ValueError("REPEAT is empty")
                    if len(expanded) + int(count) * len(inner) > 2000:
                        raise ValueError("Too many repeated actions (limit 2000)")
                    offset = len(expanded)
                    for loop in loops[first_child:]:      # nested loops: relative -> parent
                        loop["start"] += offset
                        loop["end"] += offset
                    loops.append({"id": current.id, "count": int(count),
                                  "start": offset, "end": offset + len(inner)})
                    for _ in range(1 if once else int(count)):
                        expanded.extend(inner)
                    continue
                if current.type == "initialize_robot" and nested:
                    raise ValueError("INIT ROBOT must be outside REPEAT")
                if current.type == "pick_place":          # a preset: run as its primitive blocks
                    from .model import expand_pick_place
                    expanded.extend(expand_pick_place(current))
                    i += 1
                    continue
                expanded.append(current)
                i += 1
            if nested:
                raise ValueError("REPEAT is missing END REPEAT")
            return expanded, i
        return section(0)[0], loops

    def _loop_checkpoint(self, index: int) -> None:
        """Validation run: remember the simulated arm pose where loops start/end."""
        if not self._loops or self._robot is None:
            return
        try:
            pose = [float(a) for a in self._robot.get_joint_positions()]
        except Exception:
            return
        for loop in self._loops:
            if loop["start"] == index:
                loop["start_pose"] = pose
            if loop["end"] == index:
                loop["end_pose"] = pose

    def _check_loop_closure(self) -> None:
        """Every validated REPEAT must end where it started, so that cycle 2..N
        start from the same pose as the simulated cycle 1."""
        for loop in self._loops:
            if loop["count"] <= 1 or "start_pose" not in loop or "end_pose" not in loop:
                continue
            a, b = loop["start_pose"], loop["end_pose"]
            deviation = max((abs(math.degrees(x - y)) for x, y in zip(a, b)), default=0.0)
            print(f"[Scratch Blocks][validate] REPEAT {loop['count']}x: end vs start pose "
                  f"{deviation:.2f} deg (limit {LOOP_CLOSURE_TOLERANCE_DEG:g})")
            if deviation > LOOP_CLOSURE_TOLERANCE_DEG:
                raise RuntimeError(
                    f"REPEAT {loop['count']}x does not end where it starts ({deviation:.1f} deg). "
                    "The real robot could not repeat the validated cycle: make the last moves "
                    "of the loop return to the pose at its beginning.")

    def stop(self) -> None:

        if self._task is not None:
            if not self._task.done():
                self._task.cancel()

    async def _run(
        self,
        blocks: list[ProgramBlock],
        offline_joint_target: tuple[NeuraPyBackend, tuple[str, ...]] | None = None,
    ) -> None:

        real = offline_joint_target is not None
        self._on_status("Running on REAL robot" if real else "Running")
        succeeded = False
        completed_detail = None
        joint_speed = None  # No speed block: preserve existing movement behavior.
        # Require an INIT ROBOT block in each new run.
        self._robot = None
        self._robot_path = None
        self._linear_plan = None
        self._profile = None
        if not real:
            self._validated_paths_by_id = {}
        elif self._validation_run:
            self._validation_run = False   # never treat a real run as validation

        try:
            if offline_joint_target is not None:
                if not blocks or blocks[0].type != "initialize_robot":
                    raise ValueError("Offline NeuraPy runs must start with INIT ROBOT.")
                # Refuse BEFORE the first move, not halfway through the program.
                gripper_ready = False
                for item in blocks:
                    if item.type == "initialize_gripper":
                        gripper_ready = True
                    elif item.type == "gripper" and not gripper_ready:
                        raise ValueError("GRIPPER on the real robot needs INIT GRIPPER before it.")

            last_end = None  # [timing] end of the previous real NeuraPy call

            if self._validation_run and self._loops:
                self._on_status("Validation run: each REPEAT runs once here, the real robot repeats it")
            ended_by_stop = False
            for index, block in enumerate(blocks):

                if self._validation_run:
                    self._loop_checkpoint(index)
                self._on_active_block(block.id.split("#", 1)[0])   # PICK & PLACE steps light up their block

                # STOP PROGRAM: end the block sequence, including enclosing REPEAT loops.
                # This is a program-flow stop, not an emergency or drive-level stop.
                if block.type == "stop_program":
                    self._on_status("STOP PROGRAM: sequence ended")
                    completed_detail = "STOP PROGRAM"
                    ended_by_stop = True
                    break

                if offline_joint_target is not None:
                    # Real robot. Timing/flow blocks run here; anything that talks
                    # to NeuraPy runs on a worker thread, because NeuraPy blocks
                    # until the move is done and Isaac Sim must keep running.
                    if block.type == "wait":
                        seconds = max(0.0, float(block.value))
                        self._on_status(f"REAL: waiting {seconds:g} s")
                        await asyncio.sleep(seconds)
                        continue
                    if block.type == "print":
                        print(f"[Scratch Blocks] {block.value}")
                        self._on_status(f"Print: {block.value}")
                        continue
                    if block.type == "set_speed":
                        self._on_status("REAL: Set Speed ignored - real moves use the fixed safe speed")
                        continue
                    if block.type in ("gripper", "initialize_gripper") and self._on_real_gripper is not None:
                        try:
                            self._on_real_gripper("open" if block.type == "initialize_gripper"
                                                  else str(block.value).strip().lower())
                        except Exception as error:  # the sim view must never stop the real run
                            carb.log_warn(f"[Scratch Blocks] sim gripper mirror failed: {error}")
                    t0 = time.perf_counter()
                    if block.type in ("move_linear", "move_relative"):
                        # Replay the joint path that was validated in simulation.
                        path = self._validated_paths_by_id.get(block.id)
                        if path is None:
                            raise RuntimeError("No validated MOVE LINEAR path: Sync and Run in simulation first.")
                        completed_detail = await self._in_thread(
                            self._run_real_linear_path, path, *offline_joint_target)
                    else:
                        completed_detail = await self._in_thread(
                            self._run_offline_joint_block, block, *offline_joint_target
                        )
                    t1 = time.perf_counter()
                    gap = (t0 - last_end) if last_end is not None else 0.0
                    print(f"[timing] {block.type}: call {t1 - t0:.2f} s | gap before it {gap:.2f} s")
                    last_end = t1
                    self._on_status(completed_detail)
                    continue

                # PRINT
                if block.type == "print":

                    message = str(block.value)

                    print(
                        f"[Scratch Blocks] {message}"
                    )

                    self._on_status(
                        f"Print: {message}"
                    )

                    await asyncio.sleep(0)

                elif block.type == "set_speed":
                    from .model import validate_speed
                    joint_speed = validate_speed(block.value)
                    completed_detail = f"Joint target speed: {joint_speed:g} deg/s"
                    self._on_status(completed_detail)
                    carb.log_info(f"[Scratch Blocks] {completed_detail}; applies to MOVE JOINT and MOVE ALL")

                # WAIT
                elif block.type == "wait":

                    seconds = max(
                        0.0,
                        float(block.value)
                    )

                    self._on_status(
                        f"Waiting {seconds:g} s"
                    )

                    await control.wait(seconds)

                # INITIALIZE ROBOT
                elif block.type == "initialize_robot":

                    init_value = validate_initialize_parameters(block.value)
                    robot_path = init_value["robot_path"]
                    self._on_status(f"Initializing {robot_path} | profile={init_value['profile']}")
                    self._robot, self._profile = control.initialize_configured_robot(init_value)
                    self._robot_path = robot_path
                    carb.log_info(f"[Scratch Blocks] Profile selected: {self._profile['name']}")

                    print(
                        "[Scratch Blocks] "
                        f"Robot initialized: {robot_path}"
                    )

                    self._on_status(
                        f"Robot initialized: {robot_path}"
                    )

                    carb.log_info(f"[Scratch Blocks] Robot initialized: {robot_path}")
                    await asyncio.sleep(0)

                # INIT GRIPPER: use the gripper mounted on the INIT ROBOT arm.
                elif block.type == "initialize_gripper":
                    if self._robot is None:
                        raise RuntimeError("INIT GRIPPER requires INIT ROBOT before it.")
                    self._profile = control.attach_configured_gripper(
                        self._robot, self._profile, self._robot_path, block.value)
                    # Known start state: INIT GRIPPER always opens the gripper.
                    self._on_status("INIT GRIPPER: opening")
                    await control.set_gripper(self._robot, self._profile, "open")
                    completed_detail = (f"Gripper initialized and opened: {block.value['gripper_path']} "
                                        f"| profile={self._profile['gripper']['name']}")
                    print(f"[Scratch Blocks] {completed_detail}")
                    self._on_status(completed_detail)
                    await asyncio.sleep(0)

                # ROBOT PROPERTIES: use the robot initialized in this run.
                elif block.type == "robot_properties":
                    if self._robot is None:
                        raise RuntimeError(
                            "ROBOT PROPERTIES requires INIT ROBOT before it."
                        )

                    self._on_status("Reading robot properties")
                    properties = get_robot_properties(self._robot)
                    dof_count = int(properties["num_dof"])
                    names = properties["joint_names"]
                    positions = properties["joint_positions"]
                    limits = properties["joint_limits"]
                    carb.log_info(
                        f"[Scratch Blocks] Robot Properties: {dof_count} DOF"
                    )
                    for index, name in enumerate(names):
                        carb.log_info(
                            f"[Scratch Blocks] {index}: {name}, "
                            f"position={positions[index]:.4f} rad, "
                            f"limits={limits[index]}"
                        )
                    completed_detail = f"Robot Properties: {dof_count} DOF"
                    self._on_status(completed_detail)
                    await asyncio.sleep(0)

                elif block.type in ("move_linear", "move_relative"):
                    if self._robot is None:
                        raise RuntimeError("MOVE LINEAR requires INIT ROBOT before it.")
                    parameters = validate_linear_parameters(block.value)
                    is_relative = block.type == "move_relative"
                    parameters["coordinate_mode"] = "relative" if is_relative else "absolute"
                    self._on_status(f"{block.type.upper()}: planning")
                    await asyncio.sleep(0)
                    action = control.move_relative if is_relative else control.move_linear
                    result = await action(self._robot, self._profile, parameters, self._on_status)
                    self._linear_plan = result["plan"]
                    self._validated_paths_by_id[block.id] = {
                        "joint_names": list(result["plan"]["joint_names"]),
                        "waypoints": [list(map(float, q)) for q in result["plan"]["waypoints"]],
                    }
                    completed_detail = f"{'RELATIVE' if is_relative else 'LINEAR'} EXECUTED | estimated error {result['estimated_error_mm']:.3f} mm"
                    self._on_status(completed_detail)

                elif block.type == "gripper":
                    if self._robot is None:
                        raise RuntimeError("GRIPPER requires INIT ROBOT before it.")
                    action = str(block.value).strip().lower()
                    self._on_status(f"Gripper {action}")
                    result = await control.set_gripper(self._robot, self._profile, action)
                    if result.get("grasped"):
                        completed_detail = "GRIPPER CLOSE | object grasped"
                    elif action == "close":
                        completed_detail = "GRIPPER CLOSE | closed, nothing between the fingers"
                    else:
                        completed_detail = f"GRIPPER {action.upper()} | target positions reached"
                    carb.log_info(f"[Scratch Blocks] {completed_detail}; readback={result['positions']}; max error={result['max_error']:g} {result['unit']}")
                    self._on_status(completed_detail)

                elif block.type == "move_all_joints":
                    if self._robot is None:
                        raise RuntimeError("MOVE ALL requires INIT ROBOT")
                    from .model import parse_joint_targets
                    targets = parse_joint_targets(block.value["targets"])
                    self._on_status("Moving all arm joints")
                    reached = await control.move_all_joints(self._robot, self._profile, targets, speed_degrees_per_second=joint_speed)
                    completed_detail = "MOVE ALL: all joint targets reached"
                    carb.log_info(f"[Scratch Blocks] {completed_detail}; degrees={reached}")
                    self._on_status(completed_detail)

                # WAVE: continuous swing of one joint (preset motion).
                elif block.type == "wave":
                    if self._robot is None:
                        raise RuntimeError("WAVE requires INIT ROBOT before it.")
                    from .model import validate_wave_parameters
                    value = validate_wave_parameters(block.value)
                    self._on_status(f"WAVE {value['joint_name']}: {value['low']:g}..{value['high']:g} deg, "
                                    f"{value['frequency']:g} Hz, {value['cycles']:g} cycles")
                    actual_name = await control.wave_joint(
                        self._robot, self._profile, value["joint_name"], value["low"], value["high"],
                        value["frequency"], value["cycles"],
                        approach_speed_degrees_per_second=joint_speed)
                    completed_detail = f"WAVE {actual_name}: done"
                    self._on_status(completed_detail)
                    await asyncio.sleep(0)

                # MOVE JOINT: send target and wait until reached.
                elif block.type == "move_joint":
                    if self._robot is None:
                        raise RuntimeError("MOVE JOINT requires INIT ROBOT before it.")
                    if not isinstance(block.value, dict):
                        raise ValueError("MOVE JOINT requires joint_name and target_degrees.")

                    joint_name = str(block.value.get("joint_name", "")).strip()
                    if not joint_name:
                        raise ValueError("MOVE JOINT: joint name is empty.")
                    target_degrees = float(block.value["target_degrees"])
                    if not math.isfinite(target_degrees):
                        raise ValueError("MOVE JOINT: target angle must be finite.")

                    self._on_status(f"Moving {joint_name} to {target_degrees:g} deg")
                    actual_name, reached_degrees = await control.move_joint(
                        self._robot, self._profile, joint_name, target_degrees,
                        speed_degrees_per_second=joint_speed
                    )
                    joint_name = actual_name
                    completed_detail = (
                        f"MOVE JOINT: {joint_name} = {reached_degrees:.2f} deg"
                    )
                    carb.log_info(f"[Scratch Blocks] {completed_detail} (target reached)")
                    self._on_status(completed_detail)
                    await asyncio.sleep(0)

                else:

                    raise ValueError(
                        f"Unknown block: {block.type}"
                    )

            if self._validation_run and not ended_by_stop:
                self._loop_checkpoint(len(blocks))
                self._check_loop_closure()

            self._on_status(
                f"Completed | {completed_detail}" if completed_detail else "Completed"
            )
            succeeded = True

        except asyncio.CancelledError:

            self._on_status("Stopped" + (" - real robot finished its last move" if real else ""))

        except Exception as error:

            carb.log_error(f"[Scratch Blocks] Error: {error}")

            self._on_status(
                f"Error: {error}"
            )

        finally:

            if real:
                # NeuraPy: call stop() once at the end of every script (manual p. 216).
                try:
                    await asyncio.to_thread(offline_joint_target[0].finish)
                except Exception as error:
                    carb.log_error(f"[Scratch Blocks] NeuraPy finish failed: {error}")
            self._on_active_block(None)
            self._task = None
            if self._on_finished is not None:
                self._on_finished(succeeded, real)

    async def _in_thread(self, function, *args):
        """Run a blocking call on a worker thread.

        If Stop is pressed meanwhile, the running NeuraPy move is NOT interrupted
        (a thread can't be killed, and interrupting a real move from outside is
        not documented). We wait for it to finish, then stop before the next block.
        """
        future = asyncio.ensure_future(asyncio.to_thread(function, *args))
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            self._on_status("Stopping: the real robot finishes its current move first")
            try:
                await future
            except Exception:
                pass
            raise

    @staticmethod
    def _run_real_linear_path(path: dict, backend: NeuraPyBackend, axis_names: tuple[str, ...]) -> str:
        """MOVE LINEAR on the real arm: the IK joint path from the simulation
        (one point every 5 mm, already checked there) as ONE blended move_joint."""
        names = path["joint_names"]
        missing = [n for n in names if n not in axis_names]
        if missing:
            raise ValueError(f"Linear path joints not on the controller: {missing}")
        current = backend.read_joint_angles()
        # The path was validated from its first waypoint: the real arm must be there.
        start = path["waypoints"][0]
        deviation = max(abs(math.degrees(current[axis_names.index(n)] - float(v)))
                        for n, v in zip(names, start))
        if deviation > REAL_PATH_START_TOLERANCE_DEG:
            raise RuntimeError(
                f"Real arm is {deviation:.1f} deg away from the validated start of this "
                f"MOVE LINEAR (limit {REAL_PATH_START_TOLERANCE_DEG:g} deg) - stopped before moving")
        points = []
        for q in path["waypoints"][1:]:              # [0] is the start pose the arm is at
            full = list(current)
            for name, value in zip(names, q):
                full[axis_names.index(name)] = float(value)
            points.append(full)
        count = backend.move_joint_path(points)
        return f"NeuraPy | MOVE LINEAR ({count} blended points from the validated path)"

    @staticmethod
    def _run_offline_joint_block(
        block: ProgramBlock,
        backend: NeuraPyBackend,
        axis_names: tuple[str, ...],
    ) -> str:
        """Dispatch a block to an injected test robot using explicit axis order."""
        if block.type == "initialize_robot":
            robot_name, dof = backend.initialize()
            if len(axis_names) != dof or len(set(axis_names)) != dof:
                raise ValueError(f"Expected {dof} distinct controller axis names.")
            return f"NeuraPy offline | {robot_name} | {dof} joints"

        if block.type == "move_joint":
            joint_name = str(block.value.get("joint_name", "")).strip()
            if joint_name not in axis_names:
                raise ValueError(f"Unknown controller axis: {joint_name}")
            backend.move_single_joint(
                axis_names.index(joint_name), float(block.value["target_degrees"])
            )
            return f"NeuraPy offline | MOVE JOINT {joint_name}"

        if block.type == "move_all_joints":
            from .model import parse_joint_targets
            targets = parse_joint_targets(block.value["targets"])
            if set(targets) != set(axis_names):
                raise ValueError("MOVE ALL requires one angle per controller axis.")
            backend.move_all_joints([targets[name] for name in axis_names])
            return "NeuraPy offline | MOVE ALL"

        if block.type == "wave":
            from .model import validate_wave_parameters
            value = validate_wave_parameters(block.value)
            joint_name = value["joint_name"]
            if joint_name not in axis_names:
                raise ValueError(f"Unknown controller axis: {joint_name}")
            points = backend.wave_single_joint(
                axis_names.index(joint_name), value["low"], value["high"], value["cycles"])
            return f"NeuraPy | WAVE {joint_name} ({points} blended points)"

        if block.type == "initialize_gripper":
            from .robot_profiles import load_gripper_profile
            config = load_gripper_profile(str(block.value.get("profile", "")))
            real_config = config.get("real")
            if not real_config:
                raise ValueError(f"Gripper profile {config['name']} has no 'real' settings")
            tool = backend.select_gripper(real_config)
            seconds = backend.gripper("open")   # known start state: always open
            return f"NeuraPy | INIT GRIPPER {config['name']} (tool {tool}) | opened ({seconds:.1f} s)"

        if block.type == "gripper":
            action = str(block.value).strip().lower()
            seconds = backend.gripper(action)
            return f"NeuraPy | GRIPPER {action.upper()} ({seconds:.1f} s)"

        raise ValueError(f"Block is not available on the real robot in this version: {block.type}")
