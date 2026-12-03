"""Offline test of the PICK & PLACE preset (model only): python3 tests/test_pick_place.py"""
import importlib.util, pathlib, sys
pkg = pathlib.Path(__file__).resolve().parents[1] / "exts/com.example.scratch_blocks/com/example/scratch_blocks"
spec = importlib.util.spec_from_file_location("model", pkg / "model.py")
m = importlib.util.module_from_spec(spec); sys.modules["model"] = m; spec.loader.exec_module(m)

P1 = "lara8_joint1=-116.4, lara8_joint2=28, lara8_joint3=92.2, lara8_joint4=0, lara8_joint5=61.6, lara8_joint6=43.4"
P2 = "lara8_joint1=-75.5, lara8_joint2=23.2, lara8_joint3=102.4, lara8_joint4=0, lara8_joint5=53, lara8_joint6=83.6"
# approach poses (in Isaac computed by IK in pick_place_kinematics.py; fixed values here)
P1_UP = "lara8_joint1=-116.4, lara8_joint2=24, lara8_joint3=88, lara8_joint4=0, lara8_joint5=68, lara8_joint6=43.4"
P2_UP = "lara8_joint1=-75.5, lara8_joint2=19, lara8_joint3=98, lara8_joint4=0, lara8_joint5=60, lara8_joint6=83.6"

def with_approach(value):
    value = dict(value, pick_above_targets=P1_UP, place_above_targets=P2_UP)
    value["above_for"] = m.pick_place_above_key(value)
    return m.validate_pick_place_parameters(value)

b = m.ProgramBlock.create("pick_place", 0, 0)
assert b.value["count"] == 1 and b.value["cube_cm"] == 4.0 and b.value["lift_cm"] == 8.0
try: m.expand_pick_place(b); raise SystemExit("no position check")
except ValueError as e: print("1 needs positions ok:", e)

b.value = m.validate_pick_place_parameters(dict(b.value, pick="P1", place="P2", pick_targets=P1, place_targets=P2))
try: m.expand_pick_place(b); raise SystemExit("no approach-pose check")
except ValueError as e: print("1b needs approach poses ok:", e)
b.value = with_approach(b.value)
steps = m.expand_pick_place(b)
moves = [s.value["targets"] for s in steps if s.type == "move_all_joints"]
assert moves == [P1_UP, P2_UP], "MOVE ALL must go to the poses ABOVE Pick/Place"
kinds = [s.type for s in steps]
assert kinds == ["move_relative", "move_all_joints", "move_relative", "gripper", "move_relative",
                 "move_all_joints", "move_relative", "gripper", "move_relative"], kinds
z = [round(s.value["z"], 3) for s in steps if s.type == "move_relative"]
assert z == [0.08, -0.08, 0.08, -0.08, 0.08], z   # first: straight up
assert [s.value for s in steps if s.type == "gripper"] == ["close", "open"]
assert len({s.id for s in steps}) == len(steps) and all(s.id.startswith(b.id + "#") for s in steps)
print("2 one cube = the manual program ok:", z)

b.value = with_approach(dict(b.value, count=3, lift_cm=10))
z = [round(s.value["z"], 3) for s in m.expand_pick_place(b) if s.type == "move_relative"]
# cube i: pick depth 0.10 + 0.04 i (tower shrinks), place depth 0.10 - 0.04 i (tower grows)
assert z == [0.10, -0.10, 0.10, -0.10, 0.10, -0.14, 0.14, -0.06, 0.06, -0.18, 0.18, -0.02, 0.02], z
print("3 tower of 3 ok:", z)

try: m.validate_pick_place_parameters(dict(b.value, count=3, lift_cm=8)); raise SystemExit("no lift check")
except ValueError as e: print("4 lift too small refused ok:", e)

# changing the lift or a position makes the cached approach poses stale
stale = dict(b.value, lift_cm=9)
try: m.expand_pick_place(m.ProgramBlock("x", "pick_place", m.validate_pick_place_parameters(stale), 0, 0)); raise SystemExit("stale not detected")
except ValueError: print("4b stale approach poses detected ok")
d = b.to_dict(); again = m.ProgramBlock.from_dict(d)
assert again.value == b.value; print("5 save/load ok")
# 6) the exact sequence for 2 cubes of 4 cm, lift 8 cm (as specified by Hasan, 3 Dec 2026)
b.value = with_approach(dict(b.value, count=2, lift_cm=8))
seq = []
for st in m.expand_pick_place(b):
    if st.type == "move_all_joints": seq.append("ABOVE PICK" if st.value["targets"] == P1_UP else "ABOVE PLACE")
    elif st.type == "gripper": seq.append(st.value.upper())
    else: seq.append(f"{st.value['z'] * 100:+g}cm")
assert seq == ["+8cm", "ABOVE PICK", "-8cm", "CLOSE", "+8cm", "ABOVE PLACE", "-8cm", "OPEN", "+8cm",
               "ABOVE PICK", "-12cm", "CLOSE", "+12cm", "ABOVE PLACE", "-4cm", "OPEN", "+4cm"], seq
print("6 two cubes:", " -> ".join(seq))
print("ALL OK")
