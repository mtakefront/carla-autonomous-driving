#!/usr/bin/env python3
"""Steep red line: in the last 2 m before a red (or a yellow it can still stop for), the
per-step target-speed term is 1.25 * max(-1, 1 - 10 * speed / v_max), so creeping over the
line costs and standing still keeps the full +1.25. Outside 2 m and on green nothing changes.
Runs the real reward with the training settings (helpers.make_env). No CARLA server needed.

Usage:  python test_red_line.py      (exit code 0 = every check passed)
"""
import sys

from helpers import check_close, finish, make_env, run

SPEEDS_KMH = (0.0, 1.0, 1.5, 3.0, 5.0, 10.0)
DISTANCES_M = (5.0, 3.0, 2.0, 1.0)


def target_term(speed_kmh, dist_m, ctrl="red", waiting_ok=True):
    """The target-speed reward term of one step at speed_kmh, dist_m before a <ctrl> line."""
    p, _, _ = run(make_env(), speed=speed_kmh, progress_m=speed_kmh / 3.6 * 0.1,
                  rule_ctrl=(ctrl, dist_m, 7, None), waiting_ok=waiting_ok)
    return p["target_speed"]


def main():
    """Prints the red-line table and runs the checks; returns the exit code."""
    print("target-speed term before a red line (rows: distance to the line, columns: speed km/h)")
    print("         " + " ".join(f"{v:>6}" for v in SPEEDS_KMH))
    for d in DISTANCES_M:
        print(f"  {d:3.0f} m  " + " ".join(f"{target_term(v, d):+6.2f}" for v in SPEEDS_KMH))
    print()
    check_close("1 m, standing: full reward", target_term(0.0, 1.0), 1.25, tol=0.03)
    check_close("1 m, 1 km/h", target_term(1.0, 1.0), 1.25 * (1 - 10 * (1 / 3.6) / (30 / 3.6)), tol=0.03)
    check_close("1 m, 3 km/h -> 0", target_term(3.0, 1.0), 0.0, tol=0.03)
    check_close("1 m, 10 km/h floored at -1", target_term(10.0, 1.0), -1.25, tol=0.03)
    check_close("3 m (outside 2 m), 5 km/h: braking profile", target_term(5.0, 3.0), 1.112, tol=0.03)
    check_close("green light, 1 m, 5 km/h: normal term", target_term(5.0, 1.0, "green", False), 0.208, tol=0.03)
    return finish("RED LINE")


if __name__ == "__main__":
    sys.exit(main())
