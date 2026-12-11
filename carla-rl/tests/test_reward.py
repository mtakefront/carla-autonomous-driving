#!/usr/bin/env python3
"""Reward tests: driving scenarios through the real CarlaEnv._reward_parts(), with the
training settings (helpers.make_env), each checked against its expected per-step reward.
No CARLA server needed.

Usage:  python test_reward.py      (exit code 0 = every scenario gives the expected reward)
"""
import sys

from helpers import FakeCollisionEvent, FakeVec, FakeVehicle, check_close, finish, make_env, run


def parts(p):
    """The non-zero reward terms of one step, e.g. "target_speed=+1.25 lane=-0.10"."""
    return " ".join(f"{k}={v:+.2f}" for k, v in p.items() if v)


def main():
    """Runs every reward scenario; returns the exit code."""
    env = make_env()

    print("per-step rewards at 10 Hz, through the real _reward_parts() "
          "(target 30 km/h, v_max 8.33 m/s):")
    p, r, _ = run(env, speed=30.0, progress_m=0.833)
    check_close("cruising at target, centred", r, 1.25, detail=parts(p))
    p, r, _ = run(env, speed=15.0, progress_m=0.417)
    check_close("cruising at half target", r, 0.62, detail=parts(p))
    p, r, _ = run(env, speed=0.0, progress_m=0.0,
                  rule_ctrl=("red", 2.0, 1, None), waiting_ok=True)
    check_close("stopped AT red line (2 m, target 0)", r, 1.25, detail=parts(p))
    p, r, _ = run(env, speed=0.0, progress_m=0.0,
                  rule_ctrl=("red", 17.0, 1, None), waiting_ok=True)
    check_close("stopped 17 m back from red", r, -0.21, detail=parts(p))
    p, r, _ = run(env, speed=0.0, progress_m=0.0,
                  rule_ctrl=("red", 30.0, 1, None), waiting_ok=True)
    check_close("stopped 30 m back from red", r, -0.60, detail=parts(p))
    p, r, _ = run(env, speed=0.0, progress_m=0.0, waiting_ok=False)
    check_close("stopped, open road, no reason [standstill]", r, -1.25, detail=parts(p))
    p, r, _ = run(env, speed=10.0, progress_m=-0.30)
    check_close("reversing 3 m/s, open road", r, -0.45, detail=parts(p))
    p, r, _ = run(env, speed=30.0, progress_m=0.0, wp="offlane")
    check_close("off-lane (waypoint None, no progress)", r, -0.80, detail=parts(p))
    p, r, _ = run(env, speed=30.0, progress_m=0.833,
                  vehicle=FakeVehicle(FakeVec(0.0, 1.0, 0.0), 10.0))
    check_close("1 m off centre, 10 deg heading err", r, 1.13, detail=parts(p))
    p, r, _ = run(env, speed=30.0, progress_m=0.833,
                  front=(6.0, 5.0, True, 4.0))
    # The leader slows the target (0.83 m/s at a 6 m gap), so the target term is
    # -1.00, plus the TTC term -0.70 (6 m at 5 m/s closing): -1.70.
    check_close("closing on leader: 6 m gap, 5 m/s", r, -1.70, detail=parts(p))
    p, r, _ = run(env, speed=30.0, progress_m=0.833, steer=1.0, prev_steer=-1.0)
    check_close("full steer swing in one step", r, 1.05, detail=parts(p))
    p, r, _ = run(env, speed=0.0, progress_m=0.0, stop_reward=5.0,
                  rule_ctrl=("red", 2.0, 1, None), waiting_ok=True)
    check_close("stop bonus collected", r, 6.25, detail=parts(p))

    print("\nmore checks:")
    # The same 17 m stop without the waiting exemption: standstill (-1.25)
    # plus the graded stand penalty (-0.21) = -1.46 per step, no termination.
    p, r, _ = run(env, speed=0.0, progress_m=0.0,
                  rule_ctrl=("red", 17.0, 1, None), waiting_ok=False)
    check_close("stopped 17 m back, waiting_ok=False", r, -1.46, detail=parts(p))
    # A parked car 8 m ahead slows the target.
    p, r, _ = run(env, speed=30.0, progress_m=0.833,
                  front=(8.0, 0.0, False, 0.0))
    check_close("parked car 8 m ahead, cruising", r, -0.50, detail=parts(p))
    # step_scale applies to every per-step term (dt=0.05 -> scale 0.5).
    env2 = make_env(step_scale=0.5)
    p, r, _ = run(env2, speed=30.0, progress_m=0.833, illegal_crossing=True)
    check_close("illegal crossing, dt=0.05", r, -1.88, detail=parts(p))
    # Off the lane costs the off-lane cost.
    check_close("_lane_cost(None) = off-lane cost", env._lane_cost(None), 0.80)
    # _on_collision records the impulse (it grades the collision penalty).
    env._on_collision(FakeCollisionEvent(10, (100.0, 0.0, 0.0)))
    check_close("_on_collision records the impulse", env._collision_impulse, 100.0)

    print("\nterminal penalties (terminal term only):")
    cases = [
        ("goal", dict(reached_goal=True), 80.0),
        ("collision soft", dict(collided=True, impulse=50.0), -21.0),
        ("collision hard", dict(collided=True, impulse=2000.0), -50.0),
        ("off_road", dict(off_road=True), -30.0),
        ("red_light", dict(control_violation="red_light"), -40.0),
        ("stuck", dict(stuck=True), -15.0),
        ("wrong_road", dict(status={"wrong_road": True, "wrong_way": False}), -25.0),
    ]
    for name, kw, want in cases:
        p, r, reason = run(env, **kw)
        check_close(f"terminal {name}", p.get("terminal"), want)

    return finish("REWARD")


if __name__ == "__main__":
    sys.exit(main())
