"""Offline test of the PICK & PLACE preset (model only): python3 tests/test_pick_place.py"""
import importlib.util, pathlib, sys
pkg = pathlib.Path(__file__).resolve().parents[1] / "exts/com.example.scratch_blocks/com/example/scratch_blocks"
spec = importlib.util.spec_from_file_location("model", pkg / "model.py")
m = importlib.util.module_from_spec(spec); sys.modules["model"] = m; spec.loader.exec_module(m)

P1 = "lara8_joint1=-116.4, lara8_joint2=28, lara8_joint3=92.2, lara8_joint4=0, lara8_joint5=61.6, lara8_joint6=43.4"
P2 = "lara8_joint1=-75.5, lara8_joint2=23.2, lara8_joint3=102.4, lara8_joint4=0, lara8_joint5=53, lara8_joint6=83.6"

b = m.ProgramBlock.create("pick_place", 0, 0)
assert b.value["count"] == 1 and b.value["cube_cm"] == 4.0 and b.value["lift_cm"] == 8.0
try: m.expand_pick_place(b); raise SystemExit("no position check")
except ValueError as e: print("1 needs positions ok:", e)

b.value = m.validate_pick_place_parameters(dict(b.value, pick="P1", place="P2", pick_targets=P1, place_targets=P2))
steps = m.expand_pick_place(b)
kinds = [s.type for s in steps]
assert kinds == ["move_relative", "move_all_joints", "move_relative", "gripper", "move_relative",
                 "move_all_joints", "move_relative", "gripper", "move_relative"], kinds
z = [round(s.value["z"], 3) for s in steps if s.type == "move_relative"]
assert z == [0.08, -0.08, 0.08, -0.08, 0.08], z   # first: straight up
assert [s.value for s in steps if s.type == "gripper"] == ["close", "open"]
assert len({s.id for s in steps}) == len(steps) and all(s.id.startswith(b.id + "#") for s in steps)
print("2 one cube = the manual program ok:", z)

b.value = m.validate_pick_place_parameters(dict(b.value, count=3, lift_cm=10))
z = [round(s.value["z"], 3) for s in m.expand_pick_place(b) if s.type == "move_relative"]
# cube i: pick depth 0.10 + 0.04 i (tower shrinks), place depth 0.10 - 0.04 i (tower grows)
assert z == [0.10, -0.10, 0.10, -0.10, 0.10, -0.14, 0.14, -0.06, 0.06, -0.18, 0.18, -0.02, 0.02], z
print("3 tower of 3 ok:", z)

try: m.validate_pick_place_parameters(dict(b.value, count=3, lift_cm=8)); raise SystemExit("no lift check")
except ValueError as e: print("4 lift too small refused ok:", e)

d = b.to_dict(); again = m.ProgramBlock.from_dict(d)
assert again.value == b.value; print("5 save/load ok")
# 6) the exact sequence for 2 cubes of 4 cm, lift 8 cm (as specified by Hasan, 3 Dec 2026)
b.value = m.validate_pick_place_parameters(dict(b.value, count=2, lift_cm=8))
seq = []
for st in m.expand_pick_place(b):
    if st.type == "move_all_joints": seq.append("PICK" if st.value["targets"] == P1 else "PLACE")
    elif st.type == "gripper": seq.append(st.value.upper())
    else: seq.append(f"{st.value['z'] * 100:+g}cm")
assert seq == ["+8cm", "PICK", "-8cm", "CLOSE", "+8cm", "PLACE", "-8cm", "OPEN", "+8cm",
               "PICK", "-12cm", "CLOSE", "+12cm", "PLACE", "-4cm", "OPEN", "+4cm"], seq
print("6 two cubes:", " -> ".join(seq))
print("ALL OK")
