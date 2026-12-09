"""Deterministic evaluation of a trained v21i model (no exploration noise).

Same fixed-seed routes for every model (like evaluate_v17.py), the policy's
mean action, and the v20 environment settings. Besides endings and junction
pass rates it records, inside junctions, the car's speed against the next
control the car sees there (v20 shows the next light/sign inside junctions),
and for every failure the last 2 s before it.

  cd carla-rl
  python evaluate_v21i.py --mode only_rule --no-render 2>&1 | tee eval_v21i_only_rule.log
  python evaluate_v21i.py --mode only_rule --model checkpoints/v21i_only_rule/ppo_v21i_only_rule_150000_steps \
      --norm checkpoints/v21i_only_rule/ppo_v21i_only_rule_vecnormalize_150000_steps.pkl ...
"""
import argparse
import math
from collections import Counter, defaultdict, deque

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import carla_env

MODES = {
    "no_rule":      dict(traffic=0, pedestrians=0, rules=False),
    "only_rule":    dict(traffic=0, pedestrians=0, rules=True),
    "full_traffic": dict(traffic=15, pedestrians=20, rules=True),
}
parser = argparse.ArgumentParser()
parser.add_argument("--mode", required=True, choices=sorted(MODES))
parser.add_argument("--tag", default="", help="same --tag as in training")
parser.add_argument("--model", default=None, help="default: ppo_v21i_<mode>")
parser.add_argument("--norm", default=None, help="default: vecnormalize_v21i_<mode>.pkl")
parser.add_argument("--episodes", type=int, default=50)
parser.add_argument("--seed", type=int, default=12345)
parser.add_argument("--no-render", action="store_true")
args = parser.parse_args()
cfg = MODES[args.mode]
name = f"v21i_{args.mode}" + (f"_{args.tag}" if args.tag else "")
args.model = args.model or f"ppo_{name}"
args.norm = args.norm or f"vecnormalize_{name}.pkl"

# The same settings as train_v21i.py (env identical to v20)
raw_env = carla_env.CarlaEnv(
    min_route_length=60.0, traffic_vehicles=cfg["traffic"], pedestrians=cfg["pedestrians"],
    no_rendering=args.no_render, traffic_rules=cfg["rules"],
    obs_crossability=False, obs_accel=True,
    step_penalty=False, approach_penalty=False, crawl_penalty=False, creep_throttle=0.0,
    control_from_route=True, light_wait_m=15.0, follow_route_lanes=True, maneuver_to_entry=True,
    target_speed_reward=True,
    stop_zone_m=15.0, stop_free_m=15.0,
    stop_target_slow_m=15.0, light_target_slow_m=15.0,
    target_brake_profile=True,
    overspeed_double=True,
    stop_target_linear=True, stop_sign_kmh=2.0, go_ramp=2.5,
    stop_bonus=10.0, stop_bonus_red_m=5.0, go_bonus=10.0,
    go_ramp_start_kmh=10.0, release_on_green=True,
    stop_wait_steps=0)

# Per-step record: what the car saw and did (kept for the last 2 s)
recent = deque(maxlen=20)
junction_speed = defaultdict(list)    # (maneuver, next control kind) -> speeds inside junctions
connector_speed = defaultdict(list)   # (connector road, maneuver) -> speeds inside that connector
failures = []
_env_step = raw_env.step


def _step_with_record(action):
    out = _env_step(action)
    info = out[4]
    e = raw_env
    wp = e.prev_lane_wp
    v = e.vehicle.get_velocity()
    speed = 3.6 * math.hypot(v.x, v.y)
    cmd, _, valid = e._next_maneuver()
    man = carla_env.TURN_OPTIONS[cmd.index(1.0)].name if valid else "NONE"
    ctrl = e._control
    kind = "none" if ctrl is None else ctrl[0]
    in_j = wp is not None and wp.is_junction
    recent.append((round(speed, 1), kind, None if ctrl is None else round(ctrl[1], 1),
                   in_j, round(float(action[1]), 2)))
    if in_j:
        junction_speed[(man, kind)].append(speed)
        connector_speed[(wp.road_id, man)].append(speed)
    reason = info.get("termination_reason")
    if reason not in (None, "goal", "time_limit"):
        failures.append((reason, man, list(recent)))
    if reason is not None:
        recent.clear()
    return out


raw_env.step = _step_with_record
venv = VecNormalize.load(args.norm, DummyVecEnv([lambda: raw_env]))
venv.training, venv.norm_reward = False, False
venv.seed(args.seed)
model = PPO.load(args.model, env=venv, device="cpu")

reasons = Counter()
junctions = Counter()
try:
    obs = venv.reset()
    ep = 0
    while ep < args.episodes:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, dones, infos = venv.step(action)
        info = infos[0]
        for maneuver, passed in info.get("maneuver_results", ()):
            junctions[(maneuver, passed)] += 1
        if dones[0]:
            ep += 1
            reason = info.get("termination_reason") or "unknown"
            reasons[reason] += 1
            done_m = info.get("route_progress_m", 0.0)
            total_m = done_m + info.get("route_remaining_m", 0.0)
            print(f"episode {ep:3d}: {reason:10s} {done_m:5.0f}/{total_m:4.0f} m", flush=True)
finally:
    raw_env.close()

n = sum(reasons.values())
print(f"\n{n} episodes, deterministic policy, model {args.model}")
print("endings:", ", ".join(f"{k} {v} ({100 * v / n:.0f}%)" for k, v in reasons.most_common()))
for m in ("LEFT", "RIGHT", "STRAIGHT"):
    ok, fail = junctions[(m, True)], junctions[(m, False)]
    print(f"  {m:8s} passed {ok}/{ok + fail}  {f'{100 * ok / (ok + fail):.0f}%' if ok + fail else '-'}")

print("\nspeed inside junctions (km/h) by maneuver and the next control seen there:")
for (man, kind), sp in sorted(junction_speed.items()):
    sp = np.array(sp)
    print(f"  {man:8s} next={kind:6s} steps {len(sp):5d}  mean {sp.mean():5.1f}  p90 {np.percentile(sp, 90):5.1f}  max {sp.max():5.1f}")
print("\nRIGHT/LEFT turns, speed by connector road (most used first):")
for (road, man), sp in sorted(connector_speed.items(), key=lambda kv: -len(kv[1]))[:12]:
    if man in ("LEFT", "RIGHT"):
        sp = np.array(sp)
        print(f"  connector {road:4d} {man:5s} steps {len(sp):4d}  mean {sp.mean():5.1f}  p90 {np.percentile(sp, 90):5.1f}")
print(f"\nfailures ({len(failures)}): last 2 s as (speed, next control, its distance, in junction, pedal)")
for reason, man, rec in failures:
    print(f"  {reason:10s} {man:8s}", " ".join(f"[{s},{k},{d},{'J' if j else '-'},{p}]" for s, k, d, j, p in rec[-10:]))
