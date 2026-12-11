#!/usr/bin/env python3
"""Test the FIXED CARLA code on a set of observations.

Builds 8 named driving scenarios, each as one 79-float observation in the
train script's config (obs_accel=True, obs_crossability=False,
obs_in_junction=False), plus the matching staged env state, and runs the
REAL code on them — no simulator needed:

  1. the hand-built PPO policy (ActorCritic from train_v21i.py) forward pass
     on every observation and on a random batch: actions finite and in
     range, values finite, entropy > 0, same input -> same action;
  2. the real _reward_parts() from carla_env.py on the matching state:
     the reward moves the right way for each scenario (green cruise +1.25,
     red approach costs the approach penalty, a correct stop collects +5,
     closing on a leader costs the TTC term, off-lane costs -0.80).

Observation layout (train config), indices:
   0 speed_kmh, 1 speed_limit_kmh, 2 prev_steer, 3 yaw_rate_dps,
   4 longitudinal_accel_mps2,
   5-7 maneuver one-hot (LEFT, RIGHT, STRAIGHT), 8 distance_to_maneuver_m,
   9 lanes_to_left, 10 lanes_to_right,
   11-14 control one-hot (red, yellow, green, stop),
   15 distance_to_stop_line_m, 16 stopped_at_this_sign,
   17 front_object_present, 18 front_distance_m, 19 front_closing_speed_mps,
   20 lane_offset_m, 21 lane_heading_deg,
   22-24 left lane [present, longitudinal_m, rel_speed_mps],
   25-27 right lane, 28-30 own lane behind,
   31 side_clearance_left_m, 32 side_clearance_right_m,
   33-36 lane lines at d=0 (left [y, code], right [y, code]),
   37-78 lane lines at d in [5,10,15,20,30,40,50], per side [x, y, code].

Usage:  ~/workspace/.venv/bin/python test_observations.py
        (needs torch, for the policy; the reward part needs no simulator)
Exit code 0 = every check passed.
"""
import math
import os
import sys
import types
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ---------------------------------------------------------------- stubs
# (same as test_reward.py: carla_env.py cannot be imported as-is)
sys.modules["carla"] = types.ModuleType("carla")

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

_nx = types.ModuleType("networkx")


class _NetworkXException(Exception):
    pass


_nx.NetworkXException = _NetworkXException
sys.modules["networkx"] = _nx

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
import torch  # noqa: E402
from train_v21i import ActorCritic, RunningMeanStd, ENT_COEF, LR_MIN_FRAC  # noqa: E402

# ---------------------------------------------------------------- fakes
# (same harness as test_reward.py: env built with __init__ skipped)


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


def make_env(**over):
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
    env.near_stop_bonus = 0.0
    env.step_penalty = False
    env.approach_penalty = True  # Dec 10: on in training now (was False)
    env.step_scale = 1.0
    env.dt = 0.1
    env.rule_violation_penalty = 40.0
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
        accel=0.0, prev_accel=0.0, collided=False, impulse=0.0, front=None,
        vehicle=None):
    env.collided = collided
    env._collision_impulse = impulse
    env._front = front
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


# ---------------------------------------------------------------- obs set
# Field indices (train config: obs_accel=True, crossability=False).
SPEED, LIMIT, STEER, YAW, ACCEL = 0, 1, 2, 3, 4
MAN_LEFT, MAN_RIGHT, MAN_STRAIGHT, MAN_DIST = 5, 6, 7, 8
LANES_L, LANES_R = 9, 10
CTL_RED, CTL_YEL, CTL_GRN, CTL_STOP, CTL_DIST, CTL_STOPPED = 11, 12, 13, 14, 15, 16
FRONT_P, FRONT_D, FRONT_C = 17, 18, 19
OFFSET, HEADING = 20, 21
SIDE_L, SIDE_R, SIDE_REAR = 22, 25, 28
CLEAR_L, CLEAR_R = 31, 32
LINES0 = 33  # d=0 lines: left [y, code] at 33-34, right at 35-36; then 37-78


def obs_bounds():
    """The env's Box bounds for the train config, rebuilt from its constants."""
    low = ([0.0, 0.0, -1.0, -carla_env.YAW_RATE_MAX] + [0.0] * 3 + [0.0]
           + [0.0, 0.0] + [0.0] * 4 + [0.0, 0.0] + [0.0, 0.0, -30.0]
           + [-3.0, -90.0] + [0.0, -carla_env.SIDE_RANGE_M, -30.0] * 3
           + [-1.0, -1.0])
    high = ([200.0, 200.0, 1.0, carla_env.YAW_RATE_MAX] + [1.0] * 3 + [100.0]
            + [float(carla_env.MAX_LANES)] * 2 + [1.0] * 4 + [100.0, 1.0]
            + [1.0, carla_env.FRONT_RANGE_M, 30.0] + [3.0, 90.0]
            + [1.0, carla_env.SIDE_RANGE_M, 30.0] * 3
            + [carla_env.CLEARANCE_MAX_M, carla_env.CLEARANCE_MAX_M])
    low.insert(4, -carla_env.ACCEL_MAX)
    high.insert(4, carla_env.ACCEL_MAX)
    for distance in carla_env.LOOKAHEAD:
        for _side in ("left", "right"):
            if distance == 0.0:
                low.extend([-60.0, 0.0])
                high.extend([60.0, float(carla_env.VIRTUAL_MARKING)])
            else:
                low.extend([-60.0, -60.0, 0.0])
                high.extend([60.0, 60.0, float(carla_env.VIRTUAL_MARKING)])
    return np.asarray(low, dtype=np.float32), np.asarray(high, dtype=np.float32)


def base_obs():
    """Neutral observation: cruising at 30 km/h, open road, going straight."""
    o = np.zeros(79, dtype=np.float32)
    o[SPEED] = 30.0
    o[LIMIT] = 30.0
    o[MAN_STRAIGHT] = 1.0
    o[MAN_DIST] = 100.0
    o[LANES_L] = 1.0
    o[LANES_R] = 1.0
    o[CTL_DIST] = 100.0
    o[FRONT_D] = carla_env.FRONT_RANGE_M
    o[CLEAR_L] = carla_env.CLEARANCE_MAX_M
    o[CLEAR_R] = carla_env.CLEARANCE_MAX_M
    # Lane lines: solid-ish lines 1.75 m to each side, code 2 (broken).
    o[LINES0 + 0] = -1.75
    o[LINES0 + 1] = 2.0
    o[LINES0 + 2] = 1.75
    o[LINES0 + 3] = 2.0
    idx = LINES0 + 4
    for d in (5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0):
        o[idx:idx + 3] = [d, -1.75, 2.0]
        o[idx + 3:idx + 6] = [d, 1.75, 2.0]
        idx += 6
    return o


def build_scenarios():
    """(name, observation, staged _reward_parts kwargs)."""
    out = []

    o = base_obs()
    o[CTL_GRN] = 1.0
    o[CTL_DIST] = 60.0
    out.append(("cruising, green 60 m ahead", o,
                dict(speed=30.0, progress_m=0.833,
                     rule_ctrl=("green", 60.0, 1, None))))

    o = base_obs()
    o[CTL_RED] = 1.0
    o[CTL_DIST] = 8.0
    out.append(("red light 8 m ahead, still at 30 km/h", o,
                dict(speed=30.0, progress_m=0.833,
                     rule_ctrl=("red", 8.0, 1, None),
                     approach_cost="formula")))

    o = base_obs()
    o[SPEED] = 0.0
    o[CTL_RED] = 1.0
    o[CTL_DIST] = 2.0
    out.append(("stopped at the red line", o,
                dict(speed=0.0, progress_m=0.0,
                     rule_ctrl=("red", 2.0, 1, None), waiting_ok=True,
                     stop_reward=5.0)))

    o = base_obs()
    o[FRONT_P] = 1.0
    o[FRONT_D] = 6.0
    o[FRONT_C] = 5.0
    out.append(("leader 6 m ahead, closing 5 m/s", o,
                dict(speed=30.0, progress_m=0.833,
                     front=(6.0, 5.0, True, 4.0))))

    o = base_obs()
    o[FRONT_P] = 1.0
    o[FRONT_D] = 2.0
    o[FRONT_C] = 8.0
    out.append(("leader 2 m ahead, closing 8 m/s", o,
                dict(speed=30.0, progress_m=0.833,
                     front=(2.0, 8.0, True, 4.0))))

    o = base_obs()
    o[OFFSET] = 2.5
    o[HEADING] = 15.0
    out.append(("off-lane, 2.5 m right, heading 15 deg", o,
                dict(speed=30.0, progress_m=0.833, wp="offlane")))

    o = base_obs()
    o[SPEED] = 0.0
    o[CTL_STOP] = 1.0
    o[CTL_DIST] = 2.0
    o[CTL_STOPPED] = 1.0
    out.append(("full stop at a stop sign", o,
                dict(speed=0.0, progress_m=0.0,
                     rule_ctrl=("stop", 2.0, 1, None), waiting_ok=True,
                     stop_reward=5.0)))

    o = base_obs()
    o[SPEED] = 0.0
    o[CTL_RED] = 1.0
    o[CTL_DIST] = 17.0
    out.append(("stopped 17 m back from a red (old stuck cliff)", o,
                dict(speed=0.0, progress_m=0.0,
                     rule_ctrl=("red", 17.0, 1, None), waiting_ok=True)))
    return out


def main():
    fails = []

    def check(name, cond, detail=""):
        mark = "ok  " if cond else "FAIL"
        print(f"  {mark} {name}" + (f"  ({detail})" if detail else ""))
        if not cond:
            fails.append(name)

    # --- config regression: the Dec 10 training fix is actually in the code
    print("config (Dec 10 training fix):")
    check("ENT_COEF == 0.01", ENT_COEF == 0.01, f"ENT_COEF={ENT_COEF}")
    check("LR_MIN_FRAC == 0.1", LR_MIN_FRAC == 0.1, f"LR_MIN_FRAC={LR_MIN_FRAC}")
    check("rule_violation_penalty default == 40",
          "rule_violation_penalty=40.0" in open(
              os.path.join(HERE, "carla_env.py")).read())

    scenarios = build_scenarios()
    low, high = obs_bounds()
    print(f"\nobservation set: {len(scenarios)} scenarios, "
          f"{len(low)} floats each (bounds {len(low)} = Box size)")
    for name, o, _ in scenarios:
        check(f"obs in bounds: {name}", bool(np.all(o >= low) and np.all(o <= high)))

    # --- policy forward pass on the observation set
    print("\npolicy forward pass (fresh random ActorCritic, seed 0):")
    torch.manual_seed(0)
    policy = ActorCritic(79, 2)
    policy.eval()
    normalizer = RunningMeanStd((79,))
    batch = np.stack([o for _, o, _ in scenarios]).astype(np.float32)
    for o in batch:
        normalizer.update(o[None, :])
    normed = np.stack([normalizer.normalize(o) for o in batch])
    check("normalizer output finite and clipped to [-10, 10]",
          bool(np.all(np.isfinite(normed)) and np.all(np.abs(normed) <= 10.0)))
    actions = []
    with torch.no_grad():
        for o in normed:
            a, logp, v = policy.act(torch.as_tensor(o))
            actions.append(a.numpy())
            check(f"act() finite: value={float(v):+.2f}",
                  bool(np.all(np.isfinite(a.numpy()))
                       and math.isfinite(float(logp)) and math.isfinite(float(v))))
        obs_t = torch.as_tensor(normed)
        acts_t = torch.as_tensor(np.stack(actions))
        logp, entropy, values = policy.evaluate(obs_t, acts_t)
    clipped = np.clip(np.stack(actions), -1.0, 1.0)
    check("actions finite, clipped to [-1, 1]",
          bool(np.all(np.isfinite(clipped))))
    check("values finite", bool(np.all(np.isfinite(values.numpy()))))
    check("entropy finite and > 0 (policy not collapsed)",
          bool(np.all(np.isfinite(entropy.numpy()))
               and float(entropy.mean()) > 0.0),
          f"mean entropy={float(entropy.mean()):.3f}")
    print(f"  info actions (steer, pedal) per scenario:")
    for (name, _, _), a in zip(scenarios, actions):
        print(f"       {name:42s} [{a[0]:+.2f}, {a[1]:+.2f}]")

    # determinism: same observation + same seed -> same sampled action
    torch.manual_seed(123)
    a1, _, _ = policy.act(torch.as_tensor(normed[0]))
    torch.manual_seed(123)
    a2, _, _ = policy.act(torch.as_tensor(normed[0]))
    check("same obs + same seed -> same action",
          bool(np.allclose(a1.numpy(), a2.numpy())))

    # random batch: 32 uniform observations in bounds
    rng = np.random.default_rng(7)
    rand = rng.uniform(low, high, size=(32, 79)).astype(np.float32)
    with torch.no_grad():
        ra, rlogp, rval = policy.act(torch.as_tensor(
            np.stack([normalizer.normalize(o) for o in rand])))
        _, rent, rvals = policy.evaluate(
            torch.as_tensor(np.stack([normalizer.normalize(o) for o in rand])),
            ra)
    check("random batch (32 obs): actions/values/entropy all finite",
          bool(np.all(np.isfinite(ra.numpy())) and np.all(np.isfinite(rval.numpy()))
               and np.all(np.isfinite(rent.numpy()))),
          f"mean entropy={float(rent.mean()):.3f}")

    # --- reward on the matching state, through the real _reward_parts()
    print("\nreward on the matching state (real _reward_parts(), 10 Hz):")
    env = make_env()
    for name, _, kw in scenarios:
        kw = dict(kw)
        if kw.get("approach_cost") == "formula":
            v_ms = 30.0 / 3.6
            allowed = math.sqrt(2.0 * carla_env.APPROACH_DECEL_MPS2 * 8.0)
            kw["approach_cost"] = (carla_env.APPROACH_PENALTY
                                   * max(v_ms - allowed, 0.0))
        parts, reward, reason = run(env, **kw)
        detail = " ".join(f"{k}={v:+.2f}" for k, v in parts.items() if v)
        print(f"  {name:42s} total={reward:+6.2f}  {detail}")
        if name.startswith("cruising"):
            check("cruising at target, green ahead: +1.25",
                  abs(reward - 1.25) < 0.011, f"got {reward:+.2f}")
        elif name.startswith("red light 8 m"):
            # Train config (Dec 10) has approach_penalty=True, so the reward
            # here is the braking-profile term (+0.45: at 8 m the target drops
            # to v_max*sqrt((8-2)/(15-2)), and 30 km/h against that reduced
            # target earns less than the cruising +1.25) minus the approach
            # cost (-0.60): total -0.15.
            check("red approach: profile + approach cost = -0.15",
                  abs(reward - (-0.15)) < 0.011, f"got {reward:+.2f}")
            check("red approach: approach term present",
                  abs(parts.get("approach", 0.0)
                      - (-kw["approach_cost"])) < 0.011,
                  f"approach={parts.get('approach', 0.0):+.2f}")
            # With the approach penalty switched off, the same state is just
            # the profile term (+0.45).
            env_noap = make_env(approach_penalty=False)
            _, reward_noap, _ = run(env_noap, **kw)
            check("approach penalty off: profile term alone is +0.45",
                  abs(reward_noap - 0.45) < 0.011, f"got {reward_noap:+.2f}")
        elif name.startswith("stopped at the red"):
            check("stopped at red line + stop bonus: +6.25",
                  abs(reward - 6.25) < 0.011, f"got {reward:+.2f}")
        elif name.startswith("leader 6 m"):
            want_ttc = -carla_env.TTC_MAX_PENALTY * (1.0 - (6.0 / 5.0)
                                                     / carla_env.TTC_HORIZON_S)
            check("leader 6 m: TTC term matches the formula",
                  abs(parts.get("ttc", 0.0) - want_ttc) < 0.011,
                  f"ttc={parts.get('ttc', 0.0):+.2f}, want {want_ttc:+.2f}")
            check("leader 6 m: total matches the verified -1.70",
                  abs(reward - (-1.70)) < 0.011, f"got {reward:+.2f}")
        elif name.startswith("leader 2 m"):
            want_ttc = -carla_env.TTC_MAX_PENALTY * (1.0 - (2.0 / 8.0)
                                                     / carla_env.TTC_HORIZON_S)
            check("leader 2 m: TTC term matches the formula",
                  abs(parts.get("ttc", 0.0) - want_ttc) < 0.011,
                  f"ttc={parts.get('ttc', 0.0):+.2f}, want {want_ttc:+.2f}")
            check("leader 2 m: worse than the 6 m case",
                  reward < -1.70, f"got {reward:+.2f}")
        elif name.startswith("off-lane"):
            check("off-lane: lane term is -0.80",
                  abs(parts.get("lane", 0.0) - (-0.80)) < 0.011,
                  f"lane={parts.get('lane', 0.0):+.2f}")
            check("off-lane: total is +0.45 (driving +1.25, lane -0.80)",
                  abs(reward - 0.45) < 0.011, f"got {reward:+.2f}")
        elif name.startswith("full stop at a stop sign"):
            check("stop-sign stop: stop bonus collected (+5.00)",
                  abs(parts.get("stop_bonus", 0.0) - 5.0) < 0.011,
                  f"stop_bonus={parts.get('stop_bonus', 0.0):+.2f}")
            check("stop-sign stop: total beats the same stop with no bonus",
                  reward > 5.0, f"got {reward:+.2f}")
        elif name.startswith("stopped 17 m back"):
            check("stopped 17 m back: no stuck termination, small penalty",
                  reason is None and reward > -2.0,
                  f"total={reward:+.2f}, reason={reason}")

    print()
    if fails:
        print(f"FAILED: {len(fails)} check(s): {fails}")
        sys.exit(1)
    print("ALL OBSERVATION CHECKS PASSED")


if __name__ == "__main__":
    main()
