#!/usr/bin/env python3
"""Collision logging (offline, no CARLA server): CarlaEnv._describe_collision reports what was
hit (vehicle / walker / static) and from which side of the ego car (front / rear / left / right).
The ego stands at (0, 0); with yaw 0 it faces +x, and CARLA's y axis points to its right.

Usage:  python test_collision_log.py      (exit code 0 = every case is classified correctly)
"""
import math
import sys
import types

from helpers import carla_env, check, finish


def vec(x=0.0, y=0.0, z=0.0):
    """A minimal CARLA Vector3D stand-in."""
    return types.SimpleNamespace(x=x, y=y, z=z)


class FakeActor:
    """The parts of a CARLA actor that _describe_collision reads."""

    def __init__(self, type_id, x=0.0, y=0.0, vx=0.0, yaw=0.0):
        self.type_id, self._loc, self._v, self._yaw = type_id, vec(x, y), vec(vx), yaw

    def get_location(self):
        """The actor's location."""
        return self._loc

    def get_velocity(self):
        """The actor's velocity."""
        return self._v

    def get_transform(self):
        """The actor's location and yaw."""
        return types.SimpleNamespace(location=self._loc, rotation=types.SimpleNamespace(yaw=self._yaw))


def describe(env, other, impulse, yaw=0.0):
    """_describe_collision for the ego at (0, 0) with this yaw, hit by `other` with `impulse`."""
    env.vehicle = FakeActor("vehicle.ego", 0, 0, yaw=yaw)
    event = types.SimpleNamespace(other_actor=other, normal_impulse=impulse)
    return env._describe_collision(event, math.sqrt(impulse.x ** 2 + impulse.y ** 2 + impulse.z ** 2))


# (case, other actor, impulse on the ego, ego yaw, expected what, expected side)
CASES = [
    ("car ahead (we rear-end it)", FakeActor("vehicle.tesla.model3", 5, 0, vx=2), vec(-900), 0.0, "vehicle", "front"),
    ("car behind hits us", FakeActor("vehicle.audi.tt", -5, 0, vx=10), vec(900), 0.0, "vehicle", "rear"),
    ("car on our right", FakeActor("vehicle.mini.cooper", 0.5, 2.5), vec(0, -500), 0.0, "vehicle", "right"),
    ("walker on our left", FakeActor("walker.pedestrian.0001", 1, -1.5, vx=1), vec(0, 50), 0.0, "walker", "left"),
    ("pole ahead (the impulse pushes us back)", FakeActor("static.prop.streetlight", 100, 100), vec(-700), 0.0,
     "static", "front"),
    ("ego yaw 90, car ahead at +y", FakeActor("vehicle.x", 0, 5), vec(), 90.0, "vehicle", "front"),
    ("unknown other actor (None)", None, vec(-300), 0.0, "static", "front"),
]


def main():
    """Checks every case in CASES; returns the exit code."""
    env = object.__new__(carla_env.CarlaEnv)
    print("collision classification:")
    for name, other, impulse, yaw, what, side in CASES:
        got = describe(env, other, impulse, yaw)
        check(name, got["what"] == what and got["side"] == side,
              f"{got['what']} / {got['side']}, impulse {got['impulse']:.0f}, other {got['other_speed_kmh']:.0f} km/h")
    return finish("COLLISION LOG")


if __name__ == "__main__":
    sys.exit(main())
