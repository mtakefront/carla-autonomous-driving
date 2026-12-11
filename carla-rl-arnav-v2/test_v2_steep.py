#!/usr/bin/env python3
"""v2 (steep red line): per-step target-speed term at a red, old (off) vs new (w = 10)."""
import sys
import test_reward as T
fails = 0
def check(name, got, want, tol=0.03):
    global fails
    ok = abs(got - want) <= tol
    fails += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} {name:46s} {got:+.3f} (want {want:+.3f})")
def r(v, d, w):
    env = T.make_env(red_line_overspeed_w=w)
    p, _, _ = T.run(env, speed=v, progress_m=v / 3.6 * 0.1, rule_ctrl=("red", d, 7, None), waiting_ok=True)
    return p["target_speed"]
print("| distance | speed | off | w=10 |")
for d in (5.0, 3.0, 2.0, 1.0):
    for v in (0.0, 1.0, 1.5, 3.0, 5.0, 10.0):
        print(f"| {d} m | {v} km/h | {r(v, d, 0.0):+.2f} | {r(v, d, 10.0):+.2f} |")
check("1 m, standing unchanged", r(0.0, 1.0, 10.0), 1.25)
check("1 m, 1 km/h", r(1.0, 1.0, 10.0), 1.25 * (1 - 10 * (1 / 3.6) / (30 / 3.6)))
check("1 m, 3 km/h -> 0", r(3.0, 1.0, 10.0), 0.0)
check("1 m, 10 km/h floored at -1", r(10.0, 1.0, 10.0), -1.25)
check("3 m (outside 2 m) unchanged, 5 km/h", r(5.0, 3.0, 10.0), r(5.0, 3.0, 0.0))
env = T.make_env(red_line_overspeed_w=10.0)
p, _, _ = T.run(env, speed=5.0, progress_m=5 / 3.6 * 0.1, rule_ctrl=("green", 1.0, 7, None), waiting_ok=False)
env0 = T.make_env()
p0, _, _ = T.run(env0, speed=5.0, progress_m=5 / 3.6 * 0.1, rule_ctrl=("green", 1.0, 7, None), waiting_ok=False)
check("green light: unchanged", p["target_speed"], p0["target_speed"])
print("ALL CHECKS PASSED" if fails == 0 else f"{fails} CHECKS FAILED")
sys.exit(1 if fails else 0)
