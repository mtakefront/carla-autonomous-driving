#!/usr/bin/env python3
"""Observation noise (OBS_NOISE) through the real CarlaEnv._get_state, with fixed fake sensor
values (no CARLA server):
  1) noise off: the observation is the plain concatenation of the sensor values, no randomness;
  2) noise on, over 20000 steps: the measurement errors and the misdetection rates match the
     NOISE_* constants, and route command / speed limit / previous steer are never touched.

Usage:  python test_obs_noise.py      (exit code 0 = every check passed)
"""
import sys
import types
from collections import Counter

import numpy as np

from helpers import carla_env as ce, check, finish

N_STEPS = 20000
STATUS = {"waypoint": types.SimpleNamespace(is_junction=False)}
# Observation layout (79 values, see the CarlaEnv docstring):
SPEED, LIMIT, PREV_STEER, YAW, ACCEL = 0, 1, 2, 3, 4
CMD, MANEUVER_DIST, LANES = [5, 6, 7], 8, [9, 10]
RED, YELLOW, LIGHT_DIST = 11, 12, 15
FRONT_PRESENT, FRONT_DIST, OFFSET, HEADING, CLEAR_RIGHT, LINES = 17, 18, 20, 21, 32, 33


def fake_env(seed=0, light="red"):
    """A CarlaEnv (no __init__) whose sensor helpers return fixed values."""
    env = object.__new__(ce.CarlaEnv)
    env.observation_space = types.SimpleNamespace(low=np.full(79, -1e9, np.float32),
                                                  high=np.full(79, 1e9, np.float32))
    env.prev_steer, env.route_s = 0.12, 50.0
    env._diag = Counter()
    env._noise_light_miss = 0
    env._np_random = np.random.default_rng(seed)
    wp = types.SimpleNamespace(is_junction=False)
    k = {"red": 0, "yellow": 1, "green": 2}[light]
    env.vehicle = types.SimpleNamespace(get_angular_velocity=lambda: types.SimpleNamespace(z=3.0))
    env._perceive_ahead = lambda w: ("tf", {d: wp for d in ce.LOOKAHEAD}, [1.0, 20.0, 2.0])
    env._speed_and_limit = lambda: (30.0, 50.0, True)
    env._next_maneuver = lambda: ([0.0, 1.0, 0.0], 35.0, None)
    env._line_features = lambda tf, w, side: [5.0, -1.75 if side == "left" else 1.75, 2.0, 1.0, 0.0]
    env._lane_counts = lambda w: (1, 0)
    env._longitudinal_accel = lambda tf: 0.5
    env._control_features = lambda: [1.0 if i == k else 0.0 for i in range(4)] + [30.0, 0.0]
    env._offset_obs = lambda tf, w: (0.2, 1.5)
    env._side_features = lambda tf, w: [1.0, -5.0, 1.0, 0.0, 0.0, 0.0, 1.0, -10.0, -2.0]
    env._side_clearance = lambda tf: [1.0, 3.0]
    return env


def clean_observation():
    """The observation of the fake env without noise."""
    ce.OBS_NOISE = False
    return fake_env()._get_state(STATUS)


def test_noise_off():
    """Noise off: the observation is exactly the sensor values, independent of the seed."""
    print("1) noise off: plain sensor values, no randomness")
    ce.OBS_NOISE = False
    lines = [-1.75, 2.0, 1.75, 2.0] + [5.0, -1.75, 2.0, 5.0, 1.75, 2.0] * (len(ce.LOOKAHEAD) - 1)
    expected = ([30.0, 50.0, 0.12, 3.0, 0.5] + [0.0, 1.0, 0.0, 35.0] + [1.0, 0.0]
                + [1.0, 0.0, 0.0, 0.0, 30.0, 0.0] + [1.0, 20.0, 2.0] + [0.2, 1.5]
                + [1.0, -5.0, 1.0, 0.0, 0.0, 0.0, 1.0, -10.0, -2.0] + [1.0, 3.0] + lines)
    a = fake_env(seed=0)._get_state(STATUS)
    b = fake_env(seed=99)._get_state(STATUS)
    check("vector = sensor values in order", np.allclose(a, expected), f"len {len(a)}")
    check("same output for any random seed", np.array_equal(a, b))


def miss_lengths(unseen):
    """Lengths of the runs of consecutive True values."""
    runs, cur = [], 0
    for r in unseen:
        if r:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    return runs


def test_noise_statistics():
    """Noise on: error sizes and misdetection rates over N_STEPS steps."""
    print(f"2) noise on: statistics over {N_STEPS} steps")
    clean = clean_observation()
    ce.OBS_NOISE = True
    env = fake_env(seed=1)
    X = np.array([env._get_state(STATUS) for _ in range(N_STEPS)])
    d = X - clean
    std = lambda i: d[:, i].std()
    check("limit, prev steer, route cmd, maneuver dist untouched",
          np.all(d[:, [LIMIT, PREV_STEER] + CMD + [MANEUVER_DIST]] == 0))
    lane_err = d[:, LANES]
    check("lane counts off by one ~0.5% per side",
          0.003 < np.mean(lane_err != 0) < 0.008 and set(np.unique(lane_err)) <= {-1.0, 0.0, 1.0},
          f"{100 * np.mean(lane_err != 0):.2f}%")
    check("lane counts never negative", np.all(X[:, LANES] >= 0))
    check("speed sigma ~0.36 km/h", abs(std(SPEED) - 0.36) < 0.03, f"{std(SPEED):.3f}")
    check("yaw-rate sigma ~0.5 deg/s", abs(std(YAW) - 0.5) < 0.04, f"{std(YAW):.3f}")
    check("accel sigma ~0.1", abs(std(ACCEL) - 0.1) < 0.01, f"{std(ACCEL):.3f}")
    red = X[:, RED]
    check("red not seen ~2% of steps (1%/step x 1-3 steps)", 0.012 < np.mean(red == 0) < 0.03,
          f"{100 * np.mean(red == 0):.2f}%")
    check("red read as yellow ~0.2%", 0.0005 < np.mean(X[:, YELLOW] == 1) < 0.005,
          f"{100 * np.mean(X[:, YELLOW] == 1):.2f}%")
    runs = miss_lengths(np.all(X[:, RED:RED + 3] == 0, axis=1))  # a swap still shows a light
    check("misses last 1-3 steps", bool(runs) and max(runs) <= 3, f"lengths {sorted(Counter(runs).items())}")
    dist = X[red == 1, LIGHT_DIST] - 30.0
    check("light distance sigma ~0.8 m (2% of 30 m + 0.2)", abs(dist.std() - 0.8) < 0.06, f"{dist.std():.3f}")
    check("front car missed ~0.5%", 0.002 < np.mean(X[:, FRONT_PRESENT] == 0) < 0.009,
          f"{100 * np.mean(X[:, FRONT_PRESENT] == 0):.2f}%")
    fd = X[X[:, FRONT_PRESENT] == 1, FRONT_DIST] - 20.0
    check("front distance sigma ~0.5 m (2% of 20 m + 0.1)", abs(fd.std() - 0.5) < 0.04, f"{fd.std():.3f}")
    check("offset sigma ~0.05 m, heading ~0.5 deg",
          abs(std(OFFSET) - 0.05) < 0.005 and abs(std(HEADING) - 0.5) < 0.04,
          f"{std(OFFSET):.3f}, {std(HEADING):.3f}")
    check("clearance 3.0 (= nothing there) stays 3.0", np.all(X[:, CLEAR_RIGHT] == 3.0))
    first_codes = X[:, LINES:][:, [1, 3]]  # the lines at 0 m: [y, code] per side
    check("dashed read as solid ~1% per line", 0.006 < np.mean(first_codes == 3.0) < 0.015,
          f"{100 * np.mean(first_codes == 3.0):.2f}%")
    print("   misdetection counts:", dict(env._diag))


def main():
    """Runs the noise checks; returns the exit code."""
    test_noise_off()
    test_noise_statistics()
    ce.OBS_NOISE = False
    return finish("OBS NOISE")


if __name__ == "__main__":
    sys.exit(main())
