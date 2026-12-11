"""Shared helpers for the offline tests (no CARLA server needed).

carla_env.py cannot be imported as-is: it imports the CARLA simulator package,
gymnasium, networkx and CARLA's route planner. Importing this module first replaces
those with small stubs, so carla_env (and the trainers that import it) load without a
server. It also provides:
  - fakes (FakeVec, FakeWaypoint, FakeVehicle, FakeCollisionEvent, ...) for the CARLA
    objects the reward code reads,
  - make_env(): a CarlaEnv built with object.__new__ (no __init__, no server) with the
    training settings, and run(): one call of the real _reward_parts() with staged inputs,
  - check() / check_close() / finish(): uniform "ok / FAIL" lines and the exit code.
"""
import math
import os
import sys
import types
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # carla-rl/ (the code); tests live in carla-rl/tests/
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

# ---------------------------------------------------------------- stubs
# carla (only needed as a name at import time; the reward path never touches it)
sys.modules["carla"] = types.ModuleType("carla")

# gymnasium: Env base class + spaces.Box (only used in __init__, not called here)
_gym = types.ModuleType("gymnasium")


class _Env:
    metadata = {}

    @property
    def np_random(self):  # like gymnasium.Env: the generator seeded in reset()
        """Like gymnasium.Env: the random generator seeded in reset()."""
        return self._np_random


_gym.Env = _Env
_spaces = types.ModuleType("gymnasium.spaces")


class _Box:
    def __init__(self, low=None, high=None, dtype=None, shape=None):
        self.low, self.high, self.dtype, self.shape = low, high, dtype, shape


_spaces.Box = _Box
_gym.spaces = _spaces
sys.modules["gymnasium"] = _gym
sys.modules["gymnasium.spaces"] = _spaces

# networkx: only NetworkXException is named (in _sample_route's except clause)
_nx = types.ModuleType("networkx")


class _NetworkXException(Exception):
    pass


_nx.NetworkXException = _NetworkXException
sys.modules["networkx"] = _nx

# agents.navigation.* + hero (only named at import time)
_agents = types.ModuleType("agents")
_agents.__path__ = []
_nav = types.ModuleType("agents.navigation")
_nav.__path__ = []
_grp = types.ModuleType("agents.navigation.global_route_planner")


class _GlobalRoutePlanner:
    def __init__(self, *a, **k):
        pass


_grp.GlobalRoutePlanner = _GlobalRoutePlanner
_lp = types.ModuleType("agents.navigation.local_planner")


class _RoadOption:
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    STRAIGHT = "STRAIGHT"
    VOID = "VOID"


_lp.RoadOption = _RoadOption
_hero = types.ModuleType("hero")
_hero.find_hero = lambda world: None
_hero.HERO_ROLE = "hero"  # spawn_vehicle.py (imported by evaluate.py)
for _name, _mod in [("agents", _agents), ("agents.navigation", _nav),
                    ("agents.navigation.global_route_planner", _grp),
                    ("agents.navigation.local_planner", _lp),
                    ("hero", _hero)]:
    sys.modules[_name] = _mod
# torch's lazy imports call find_spec() on loaded modules: give the stubs a spec.
import importlib.machinery  # noqa: E402
for _name in ("carla", "gymnasium", "gymnasium.spaces", "networkx", "agents", "agents.navigation",
              "agents.navigation.global_route_planner", "agents.navigation.local_planner", "hero"):
    sys.modules[_name].__spec__ = importlib.machinery.ModuleSpec(_name, loader=None)

import carla_env  # noqa: E402  (after the stubs above)

# ---------------------------------------------------------------- fakes
class FakeVec:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z


class FakeRot:
    def __init__(self, yaw=0.0):
        self.yaw = yaw


class FakeTransform:
    def __init__(self, location=None, rotation=None):
        self.location = location or FakeVec()
        self.rotation = rotation or FakeRot()

    def get_right_vector(self):
        """Unit vector to the right of the heading (CARLA: +y is right)."""
        yaw = math.radians(self.rotation.yaw)
        return FakeVec(-math.sin(yaw), math.cos(yaw), 0.0)

    def get_forward_vector(self):
        """Unit vector along the heading."""
        yaw = math.radians(self.rotation.yaw)
        return FakeVec(math.cos(yaw), math.sin(yaw), 0.0)


class FakeWaypoint:
    """A driving-lane waypoint at the origin, yaw 0 (car centred unless moved)."""
    def __init__(self, location=None, yaw=0.0, is_junction=False):
        self.transform = FakeTransform(location or FakeVec(), FakeRot(yaw))
        self.is_junction = is_junction


class FakeVehicle:
    def __init__(self, location=None, yaw=0.0):
        self._tf = FakeTransform(location or FakeVec(), FakeRot(yaw))

    def get_transform(self):
        """The fixed transform of the fake car."""
        return self._tf

    def get_acceleration(self):
        """Zero acceleration."""
        return FakeVec()


class FakeCollisionEvent:
    def __init__(self, frame, impulse):
        self.frame = frame
        self.normal_impulse = FakeVec(*impulse)


def make_env(**over):
    """A CarlaEnv with __init__ skipped (no server), with the rules enforced, a 400 m route
    and the per-episode state of a fresh episode; keyword arguments override attributes."""
    env = object.__new__(carla_env.CarlaEnv)
    env.traffic_rules = True
    env.step_scale = 1.0
    env.dt = carla_env.DT
    env.route_total = 400.0
    env._front = None
    env._stopped_sign = None
    env._stop_wait = 0
    env._ramp_v = None
    env._prev_red_like = False
    env._go_timer = None
    env._diag = Counter()
    env._collision_impulse = 0.0
    env._prev_accel = 0.0
    env.episode_start_frame = 0
    env.collided = False
    env.vehicle = FakeVehicle()
    env.__dict__.update(over)
    return env


def run(env, *, speed=0.0, speed_limit=30.0, speed_limit_valid=True,
        progress_m=0.0, rule_ctrl=None, waiting_ok=False, wp="default",
        illegal_crossing=False, approach_cost=0.0, stop_reward=0.0,
        control_violation=None, stuck=False, off_road=False,
        status=None, reached_goal=False, steer=0.0, prev_steer=0.0,
        accel=0.0, prev_accel=0.0, collided=False, impulse=0.0, front=None, vehicle=None):
    """One call of the real _reward_parts() with staged inputs."""
    env.collided = collided
    env._collision_impulse = impulse
    env._front = front
    # Fresh default vehicle each call: a vehicle passed for one scenario
    # (e.g. the 1 m offset case) must not leak into the next one.
    env.vehicle = vehicle if vehicle is not None else FakeVehicle()
    if wp == "default":
        wp = FakeWaypoint()
    elif wp == "offlane":
        wp = None
    status = status or {"wrong_road": False, "wrong_way": False}
    parts, reward, reason = env._reward_parts(
        speed=speed, speed_limit=speed_limit,
        speed_limit_valid=speed_limit_valid, progress_m=progress_m,
        rule_ctrl=rule_ctrl, waiting_ok=waiting_ok, wp=wp,
        illegal_crossing=illegal_crossing, approach_cost=approach_cost,
        stop_reward=stop_reward,
        control_violation=control_violation, stuck=stuck,
        off_road=off_road, status=status, reached_goal=reached_goal,
        steer=steer, prev_steer=prev_steer, accel=accel,
        prev_accel=prev_accel,
    )
    return parts, reward, reason


# ---------------------------------------------------------------- checks
FAILS = []


def check(name, ok, detail=""):
    """Prints one "ok"/"FAIL" line and records a failure."""
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)
    return ok


def check_close(name, got, want, tol=0.011, detail=""):
    """check() for a number: |got - want| <= tol."""
    info = f"got {got:+.3f}, want {want:+.3f}" + (f"; {detail}" if detail else "")
    return check(name, abs(got - want) <= tol, info)


def finish(title):
    """Prints the summary; returns the exit code (0 = all checks passed)."""
    print()
    if FAILS:
        print(f"FAILED: {len(FAILS)} check(s): {', '.join(FAILS)}")
        return 1
    print(f"ALL {title} CHECKS PASSED")
    return 0
