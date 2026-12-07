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
assert b.value["count"] == 1 and b.value["cube_cm"] == 4.0 and b.value["lift_cm"] == 8.0 and b.value["grip_cm"] == 2.0
try: m.expand_pick_place(b); raise SystemExit("no position check")
except ValueError as e: print("1 needs positions ok:", e)

b.value = m.validate_pick_place_parameters(dict(b.value, pick="P1", place="P2", pick_targets=P1, place_targets=P2))
try: m.expand_pick_place(b); raise SystemExit("no approach-pose check")
except ValueError as e: print("1b needs approach poses ok:", e)

def sequence(block):
    seq = []
    for st in m.expand_pick_place(block):
        if st.type == "move_all_joints": seq.append("ABOVE P1" if st.value["targets"] == P1_UP else "ABOVE P2")
        elif st.type == "gripper": seq.append(st.value.upper())
        else: seq.append(f"{st.value['z'] * 100:+g}cm")
    return seq

# 2) Hasan's example (7 Dec 2026): P1 and P2 both at the surface, 2 cubes of 4 cm,
#    grip 2, lift 8 -> approach 16 cm above both. Top cube grasped at 6 cm (down 10),
#    first cube released at 2 cm above P2 (down 14), second cube from 2 cm (down 14)
#    released at 6 cm (down 10).
b.value = with_approach(dict(b.value, count=2))
assert m.pick_place_approach_cm(b.value) == 16
seq = sequence(b)
assert seq == ["+8cm",
               "ABOVE P1", "-10cm", "CLOSE", "+10cm", "ABOVE P2", "-14cm", "OPEN", "+14cm",
               "ABOVE P1", "-14cm", "CLOSE", "+14cm", "ABOVE P2", "-10cm", "OPEN", "+10cm"], seq
steps = m.expand_pick_place(b)
assert len({s.id for s in steps}) == len(steps) and all(s.id.startswith(b.id + "#") for s in steps)
print("2 two cubes:", " -> ".join(seq))

# 3) grip heights above the surface for every cube, both sides, and the clearance
def heights(block):
    v = block.value; app = m.pick_place_approach_cm(v); out = {"P1": [], "P2": []}
    side = None
    for st in m.expand_pick_place(block)[1:]:
        if st.type == "move_all_joints": side = "P1" if st.value["targets"] == P1_UP else "P2"
        elif st.type == "move_relative" and st.value["z"] < 0: out[side].append(round(app + st.value["z"] * 100, 6))
    return out
b.value = with_approach(dict(b.value, count=3, lift_cm=8))
h = heights(b)
assert h == {"P1": [10, 6, 2], "P2": [2, 6, 10]}, h          # mirror images: swap-safe
print("3 tower of 3, grip heights (cm above surface):", h)

# 4) swapping Pick and Place gives the same heights (the reported crash)
sw = m.ProgramBlock("s", "pick_place", with_approach(dict(b.value, pick="P2", place="P1",
                    pick_targets=P2, place_targets=P1)), 0, 0)
sw.value = m.validate_pick_place_parameters(dict(sw.value, pick_above_targets=P2_UP, place_above_targets=P1_UP))
zs = [round(st.value["z"], 6) for st in m.expand_pick_place(sw) if st.type == "move_relative"]
zb = [round(st.value["z"], 6) for st in m.expand_pick_place(b) if st.type == "move_relative"]
assert zs == zb; print("4 swapped Pick/Place: identical heights ok")

# 5) the gripper never goes below the surface, and the fingers never reach the table
for count in range(1, 6):
    for grip in (0.5, 2, 3.5):
        v = with_approach(dict(b.value, count=count, grip_cm=grip))
        hh = heights(m.ProgramBlock("x", "pick_place", v, 0, 0))
        assert min(hh["P1"] + hh["P2"]) == 4 - grip > 0
for bad in (0, 4, 5, -1):
    try: m.validate_pick_place_parameters(dict(b.value, grip_cm=bad)); raise SystemExit(f"grip {bad} accepted")
    except ValueError: pass
print("5 grip limits ok")

# 6) changing count / cube / lift makes the cached approach poses stale; grip does not
for change in ({"lift_cm": 9}, {"count": 4}, {"cube_cm": 5}):
    stale = m.validate_pick_place_parameters(dict(b.value, **change))
    try: m.expand_pick_place(m.ProgramBlock("x", "pick_place", stale, 0, 0)); raise SystemExit(f"stale {change} not detected")
    except ValueError: pass
m.expand_pick_place(m.ProgramBlock("x", "pick_place", m.validate_pick_place_parameters(dict(b.value, grip_cm=1)), 0, 0))
print("6 stale approach poses detected ok")

d = b.to_dict(); again = m.ProgramBlock.from_dict(d)
assert again.value == b.value; print("7 save/load ok")
print("ALL OK")
