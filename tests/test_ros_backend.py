"""Offline test of ros_backend.py with a simulated arm (no ROS needed): python3 tests/test_ros_backend.py"""
import importlib.util, math, sys, threading, time
spec = importlib.util.spec_from_file_location("ros_backend",
    str(__import__("pathlib").Path(__file__).resolve().parents[1] / "exts/com.example.scratch_blocks/com/example/scratch_blocks/ros_backend.py"))
rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)
rb.ARRIVAL_MARGIN_S = 0.3

class FakeLink:
    """Simulated arm: follows the last trajectory linearly in time (or ignores it)."""
    def __init__(self, start, obey=True, speedup=20.0):
        self.pos = dict(start); self.obey = obey; self.speedup = speedup; self.traj = None; self.sent = []
    def joint_positions(self, names, timeout=2.0, max_age=0.5):
        if self.traj and self.obey:
            names_t, start, points, times, t0 = self.traj
            t = (time.monotonic() - t0) * self.speedup
            prev_q, prev_t = start, 0.0
            for q, tt in zip(points, times):
                if t <= tt:
                    f = (t - prev_t) / (tt - prev_t)
                    cur = [a + (b - a) * f for a, b in zip(prev_q, q)]; break
                prev_q, prev_t = q, tt
            else:
                cur = points[-1]
            self.pos.update(zip(names_t, cur))
        return [self.pos[n] for n in names]
    def wait_for_controller(self, timeout=2.0): pass
    def send(self, names, points, times, velocities=None):
        start = [self.pos[n] for n in names]
        self.sent.append((list(points), list(times), velocities))
        self.traj = (names, start, [list(p) for p in points], list(times), time.monotonic())

NAMES = rb.DEFAULT_JOINT_NAMES
start = dict(zip(NAMES, [math.radians(v) for v in (-116.4, 29.6, 92.3, 0.0, 57.6, 43.6)]))

# 1) timing respects max speed (cubic peak 1.5x avg must stay <= vmax)
vmax = [math.radians(130) * 0.25] * 6
cur = [0.0] * 6; tgt = [math.radians(90)] + [0.0] * 5
times, vel = rb.plan_timing(cur, [tgt], vmax, True)
avg = math.radians(90) / times[0]
assert avg * 1.5 <= vmax[0] * 1.0001, (avg, vmax[0]); print("1 timing ok:", round(times[0], 2), "s for 90 deg at 25 %")

# 2) single joint move arrives, others untouched, uses names
link = FakeLink(start); rb._RosLink.get = classmethod(lambda cls: link)
b = rb.RosBackend(speed_percent=25.0)
assert b.initialize() == ("lara8 (ROS 2)", 6)
b.move_single_joint(0, -100.0)
now = b.read_joint_angles()
assert abs(math.degrees(now[0]) + 100.0) < 0.5 and abs(now[1] - start["lara8_joint2"]) < 1e-9
print("2 single joint ok:", [round(math.degrees(v), 1) for v in now])

# 3) path: velocities pass through (nonzero inside, zero at end), times increasing
pts = [[now[0] + math.radians(d)] + now[1:] for d in (2, 4, 6, 8)]
assert b.move_joint_path(pts) == 4
p, t, v = link.sent[-1]
assert all(t[i] < t[i + 1] for i in range(3)) and v[1][0] > 0 and v[-1] == [0.0] * 6
print("3 path ok: times", [round(x, 2) for x in t])

# 4) wave: zero velocity at every turn
n = b.wave_single_joint(4, 50.0, 60.0, 1.0); p, t, v = link.sent[-1]
assert n == 3 and all(row == [0.0] * 6 for row in v); print("4 wave ok:", n, "points")

# 5) out of range refused before sending
sent_before = len(link.sent)
try: b.move_single_joint(2, 170.0); raise SystemExit("no refusal")
except RuntimeError as e: assert len(link.sent) == sent_before; print("5 limit refusal ok:", e)

# 6) arm ignores commands (C++ interface off) -> error with hint + hold sent
deaf = FakeLink(start, obey=False); rb._RosLink.get = classmethod(lambda cls: deaf)
b2 = rb.RosBackend(speed_percent=100.0); b2.initialize()
try: b2.move_single_joint(0, -110.0); raise SystemExit("no error")
except RuntimeError as e:
    assert "C++ interface" in str(e) and len(deaf.sent) == 2; print("6 not-moving detection ok:", e)

# 7) INIT required
sys.path.insert(0, str(__import__("pathlib").Path(rb.__file__).parent))
try: rb.RosBackend().move_all_joints([0] * 6); raise SystemExit("no init check")
except RuntimeError as e: print("7 init check ok:", e)

# 8) real gripper goes over an injected NeuraPy-like robot
class FakeNeuraPy:
    def __init__(self): self.calls = []
    def set_tool(self, tool_name): self.calls.append(("set_tool", tool_name)); return True
    def release(self): self.calls.append("release"); return True
    def grasp(self): self.calls.append("grasp"); return True
    def stop(self): self.calls.append("stop")
fake = FakeNeuraPy()
rb._RosLink.get = classmethod(lambda cls: link)
b3 = rb.RosBackend(gripper_connect=lambda: fake); b3.initialize()
try: b3.gripper("open"); raise SystemExit("no INIT GRIPPER check")
except RuntimeError: pass
cfg = {"tool_name": "2FG7", "open_call": "release", "close_call": "grasp", "settle_seconds": 0.05}
assert b3.select_gripper(cfg) == "2FG7"
b3.gripper("close"); b3.gripper("open"); b3.finish()
assert fake.calls == [("set_tool", "2FG7"), "grasp", "release", "stop"], fake.calls
print("8 gripper over NeuraPy ok:", fake.calls)
print("ALL OK")
