#!/usr/bin/env python3
"""v24b front_target_v21k: obstacle ahead lowers the target with v21k's ramp."""
import sys
import test_reward as T
fails = 0
def check(name, got, want, tol=0.03):
    global fails
    ok = abs(got - want) <= tol
    fails += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} {name:56s} {got:+.3f} (want {want:+.3f})")
def r(gap, moving, v21k, v=30.0):
    env = T.make_env(front_gap=True, front_target_v21k=v21k)
    p, _, _ = T.run(env, speed=v, progress_m=v / 3.6 * 0.1, front=(gap, 0.0, moving, 0.0))
    return p["target_speed"]
for gap, moving in ((20.0, True), (8.0, True), (3.0, True), (8.0, False), (0.3, False)):
    centre = gap + 4.5
    vt = 30.0 * min(1.0, max(0.0, (centre - 5.0) / 10.0))
    want = 1.25 * (1 - 2 * abs(30.0 - vt) / 30.0) if 30.0 > vt else 1.25
    check(f"v21k ramp, gap {gap} m, {'moving' if moving else 'standing'} (target {vt:.1f} km/h)", r(gap, moving, True), want)
print("  current (v21r) formula, gap 8 m standing:", round(r(8.0, False, False), 3))
print("ALL CHECKS PASSED" if fails == 0 else f"{fails} CHECKS FAILED")
sys.exit(1 if fails else 0)
