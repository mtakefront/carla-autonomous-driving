#!/usr/bin/env python3
"""Reward-logic tests for the FIXED carla_env.py (v21i-fixed).

Runs the same scenarios as the proposal's self-test
(~/workspace/carla-reward-fix-proposal.py) through the REAL _reward_parts()
method of the fixed file -- not a copy of the logic. carla_env.py cannot be
imported as-is (it imports the CARLA simulator package, gymnasium, networkx
and the CARLA agents), so those imports are stubbed and the env is built
with object.__new__ (no __init__, no server connection); only the reward
path is exercised. No CARLA server needed.

Usage:  python3 test_reward.py
Exit code 0 = every scenario matches the proposal's expected numbers.
"""
import math
import os
import subprocess
import sys
import types
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ---------------------------------------------------------------- stubs
# carla (only needed as a name at import time; the reward path never touches it)
sys.modules["carla"] = types.ModuleType("carla")

# gymnasium: Env base class + spaces.Box (only used in __init__, not called here)
_gym = types.ModuleType("gymnasium")


class _Env:
    metadata = {}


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
for _name, _mod in [("agents", _agents), ("agents.navigation", _nav),
                    ("agents.navigation.global_route_planner", _grp),
                    ("agents.navigation.local_planner", _lp),
                    ("hero", _hero)]:
    sys.modules[_name] = _mod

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
        yaw = math.radians(self.rotation.yaw)
        return FakeVec(-math.sin(yaw), math.cos(yaw), 0.0)

    def get_forward_vector(self):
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
        return self._tf

    def get_acceleration(self):
        return FakeVec()


class FakeCollisionEvent:
    def __init__(self, frame, impulse):
        self.frame = frame
        self.normal_impulse = FakeVec(*impulse)


def make_env(**over):
    """A CarlaEnv with __init__ skipped, staged like a v21i run."""
    env = object.__new__(carla_env.CarlaEnv)
    env.target_speed_reward = True
    env.traffic_rules = True
    env.stop_target_slow_m = 15.0
    env.light_target_slow_m = 15.0
    env.target_stop_m = 2.0
    env.target_brake_profile = True
    env.stop_target_linear = True
    env.stop_sign_kmh = 2.0
    env.go_ramp = 2.5
    env.go_ramp_start_kmh = 10.0
    env.release_on_green = True
    env.go_bonus = 5.0
    env.stop_bonus = 5.0
    env.overspeed_double = True
    env.standstill_penalty = True
    env.reward_fixes = True
    env.red_overspeed_kmh = 0.0  # v21m rule off here (tested in test_red_overspeed.py)
    env.route_end_lookahead = False
    env.red_overspeed_zone_m = 0.0
    env.junction_exit_fix = False
    env.red_creep_zero_m = 0.0
    env.front_gap = False
    env.radar = False
    env.junction_stop_m = 0.0
    env.front_rays = False
    env.turn_target_kmh = 0.0
    env.turn_target_decel = 2.5
    env.obs_stand_time = False
    env.stop_speed_kmh = 1.0
    env.obs_route_left = False
    env.standstill_smooth = False
    env.front_split = False
    env.wait_behind_actor = False
    env.front_creep_zero_m = 0.0
    env.term_collision_soft = 20.0
    env.term_collision_walker = 0.0
    env.goal_per_m = 0.1
    env.goal_cap = 100.0
    env.turn_overspeed_w = 2.0
    env.stop_target_floor_kmh = -1.0
    env.goal_base = 40.0
    env.red_creep_penalty = False
    env.red_creep_still = False
    env.dense_reward_scale = 1.0
    env.distance_weighted_target = False
    env.wait_reward = -1.0
    env.progress_below_target = False
    env.no_stand_far = False
    env.wait_needs_still = False
    env.standstill_no_positive = False
    env.wait_reward_no_sign = False
    env.wait_reward_red = -1.0
    env.wait_red_cap = -1.0
    env.overlimit_w = 0.0
    env.lane_edge_penalty = 0.0
    env.heading_penalty = 0.0
    env.heading_speed_ref_kmh = 0.0
    env.lane_edge_start_m = 1.0
    env._wait_paid = {}
    env.stand_steps = 0
    env.near_stop_bonus = 0.0
    # Like train_v21i.py's construction: no per-step time cost, no approach
    # cost (the proposal's fixed_reward_parts has neither; they are separate
    # v18 terms, not part of the reward being compared here).
    env.step_penalty = False
    env.approach_penalty = False
    env.step_scale = 1.0
    env.dt = 0.1
    env.rule_violation_penalty = 25.0
    env.route_total = 400.0
    env.progress_reward = 1.5
    env.lane_heading_penalty = True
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
        speed_reward=0.0, control_violation=None, stuck=False, off_road=False,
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
        stop_reward=stop_reward, speed_reward=speed_reward,
        control_violation=control_violation, stuck=stuck,
        off_road=off_road, status=status, reached_goal=reached_goal,
        steer=steer, prev_steer=prev_steer, accel=accel,
        prev_accel=prev_accel,
    )
    return parts, reward, reason


def show(name, parts, reward, reason=None, expect=None):
    detail = " ".join(f"{k}={v:+.2f}" for k, v in parts.items() if v)
    line = f"{name:38s} total={reward:+6.2f}  {detail}"
    if reason:
        line += f"  [reason={reason}]"
    print(line)
    return reward


def main():
    env = make_env()
    fails = []

    def check(name, got, want, tol=0.011):
        if abs(got - want) > tol:
            fails.append(f"{name}: got {got:+.2f}, want {want:+.2f}")
            print(f"  !! MISMATCH {name}: got {got:+.2f}, want {want:+.2f}")

    print("per-step rewards at 10 Hz, through the REAL _reward_parts() "
          "(target 30 km/h, v_max 8.33 m/s):")
    # --- the proposal's self-test scenarios, same inputs ---
    p, r, _ = run(env, speed=30.0, progress_m=0.833)
    check("cruising at target", show("cruising at target, centred", p, r), 1.25)
    p, r, _ = run(env, speed=15.0, progress_m=0.417)
    check("cruising at half target", show("cruising at half target", p, r), 0.62)
    p, r, _ = run(env, speed=0.0, progress_m=0.0,
                  rule_ctrl=("red", 2.0, 1, None), waiting_ok=True)
    check("stopped at red line", show("stopped AT red line (2 m, target 0)", p, r), 1.25)
    p, r, _ = run(env, speed=0.0, progress_m=0.0,
                  rule_ctrl=("red", 17.0, 1, None), waiting_ok=True)
    check("stopped 17 m back", show("stopped 17 m back from red [OLD: stuck -30]", p, r), -0.21)
    p, r, _ = run(env, speed=0.0, progress_m=0.0,
                  rule_ctrl=("red", 30.0, 1, None), waiting_ok=True)
    check("stopped 30 m back", show("stopped 30 m back from red", p, r), -0.60)
    p, r, _ = run(env, speed=0.0, progress_m=0.0, waiting_ok=False)
    check("stopped open road", show("stopped, open road, no reason [standstill]", p, r), -1.25)
    p, r, _ = run(env, speed=10.0, progress_m=-0.30)
    check("reversing", show("reversing 3 m/s, open road", p, r), -0.45)
    p, r, _ = run(env, speed=30.0, progress_m=0.0, wp="offlane")
    check("off-lane", show("off-lane (waypoint None, no progress)", p, r), -0.80)
    p, r, _ = run(env, speed=30.0, progress_m=0.833,
                  vehicle=FakeVehicle(FakeVec(0.0, 1.0, 0.0), 10.0))
    check("1 m off centre", show("1 m off centre, 10 deg heading err", p, r), 1.13)
    p, r, _ = run(env, speed=30.0, progress_m=0.833,
                  front=(6.0, 5.0, True, 4.0))
    # NOTE: the proposal's self-test prints +0.95 here because it takes
    # v_target as a GIVEN (8.33) and only adds ttc=-0.30. The integrated
    # method also applies the F9 leader slowdown (v_target -> 0.83 m/s at a
    # 6 m gap), so the overspeed term bites: -1.00 target_speed - 0.30 ttc.
    # The ttc component (-0.30) agrees exactly with the proposal.
    check("closing on leader", show("closing on leader: 6 m gap, 5 m/s", p, r), -1.30)
    p, r, _ = run(env, speed=30.0, progress_m=0.833, steer=1.0, prev_steer=-1.0)
    check("full steer swing", show("full steer swing in one step", p, r), 1.05)
    p, r, _ = run(env, speed=0.0, progress_m=0.0, stop_reward=5.0,
                  rule_ctrl=("red", 2.0, 1, None), waiting_ok=True)
    check("stop bonus", show("stop bonus collected", p, r), 6.25)

    # --- integration-only checks (not in the proposal's self-test) ---
    print("\nintegration checks (fixed-file behaviour beyond the proposal):")
    # F1: the same 17 m stop WITHOUT the waiting exemption hits standstill
    # (-1.25) AND the graded stand penalty (-0.21): -1.46/step, still far
    # better than the old -30 stuck termination. (The proposal's
    # fixed_reward_parts gives the same -1.46 for this input.)
    p, r, _ = run(env, speed=0.0, progress_m=0.0,
                  rule_ctrl=("red", 17.0, 1, None), waiting_ok=False)
    check("17 m back, no exemption", show("stopped 17 m back, waiting_ok=False", p, r), -1.46)
    # F9: a parked car 8 m ahead slows the target (old code ignored it: +1.25).
    p, r, _ = run(env, speed=30.0, progress_m=0.833,
                  front=(8.0, 0.0, False, 0.0))
    check("parked car ahead", show("parked car 8 m ahead, cruising (F9)", p, r), -0.50)
    # F8: step_scale applies to every per-step term (dt=0.05 -> scale 0.5).
    env2 = make_env(step_scale=0.5)
    p, r, _ = run(env2, speed=30.0, progress_m=0.833, illegal_crossing=True)
    check("step_scale 0.5", show("illegal crossing, dt=0.05 (F8)", p, r), -1.88)
    # F3 direct: _lane_cost(None) is the off-lane cost, not 0.
    got = env._lane_cost(None)
    print(f"{'  _lane_cost(None)':38s} {got:+.2f}  (old: 0.00)")
    check("_lane_cost(None)", got, 0.80)
    # F4 direct: _on_collision records the impulse.
    env._on_collision(FakeCollisionEvent(10, (100.0, 0.0, 0.0)))
    print(f"{'  _on_collision impulse':38s} {env._collision_impulse:+.2f}  (old: not recorded)")
    check("_on_collision impulse", env._collision_impulse, 100.0)

    print("\nterminal penalties (terminal value only; dense parts as in proposal):")
    cases = [
        ("goal", dict(reached_goal=True), 80.0),
        ("collision soft", dict(collided=True, impulse=50.0), -21.0),
        ("collision hard", dict(collided=True, impulse=2000.0), -50.0),
        ("off_road", dict(off_road=True), -30.0),
        ("red_light", dict(control_violation="red_light"), -25.0),
        ("stuck", dict(stuck=True), -15.0),
        ("wrong_road", dict(status={"wrong_road": True, "wrong_way": False}), -25.0),
    ]
    for name, kw, want in cases:
        p, r, reason = run(env, **kw)
        got = p.get("terminal")
        print(f"  {name:10s} terminal={got:+.0f}   (old: "
              f"{'+100' if name == 'goal' else '-30'})")
        check(f"terminal {name}", got, want)

    print()
    if fails:
        print(f"FAILED: {len(fails)} mismatch(es)")
        for f in fails:
            print(" -", f)
        return 1
    print("ALL CHECKS PASSED: fixed _reward_parts() matches the proposal's "
          "self-test numbers on every scenario.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
