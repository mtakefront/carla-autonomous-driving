"""Deterministic evaluation of a trained v18 model (no exploration noise).

Runs N episodes on random routes (fixed seed, so every model gets the same
routes) with the policy's mean action and reports how episodes ended and how
many junction maneuvers were passed, per type. Needs a running CARLA server
with the hero vehicle (like training); don't run it while a training uses the
same server.

  cd carla-rl
  python evaluate_v18.py --mode only_rule --no-render 2>&1 | tee eval_v18_only_rule.log
  # v17 models: evaluate_v17.py (same env file, v17 observation by default)
"""
import argparse
import importlib.util
import sys
from collections import Counter

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# Same modes as train_v18.py: traffic, rules, and the model's file names.
MODES = {
    "no_rule":      dict(traffic=0, pedestrians=0, rules=False),
    "only_rule":    dict(traffic=0, pedestrians=0, rules=True),
    "full_traffic": dict(traffic=15, pedestrians=20, rules=True),
}
parser = argparse.ArgumentParser()
parser.add_argument("--mode", required=True, choices=sorted(MODES))
parser.add_argument("--no-stop-signs", action="store_true",
                    help="for models trained with --no-stop-signs")
parser.add_argument("--tag", default="", help="same --tag as in training")
parser.add_argument("--model", default=None, help="default: ppo_v18_<mode>")
parser.add_argument("--norm", default=None, help="default: vecnormalize_v18_<mode>.pkl")
parser.add_argument("--episodes", type=int, default=50)
parser.add_argument("--seed", type=int, default=12345)
parser.add_argument("--no-render", action="store_true")
parser.add_argument("--env-file", default=None,
                    help="carla_env.py version the model was trained with")
parser.add_argument("--only", default=None,
                    help="drive only these episode numbers (e.g. 10,28,41); the others "
                         "are reset without driving, so the routes stay the same")
args = parser.parse_args()
cfg = MODES[args.mode]
name = (f"v18_{args.mode}" + ("_nostop" if args.no_stop_signs else "")
        + (f"_{args.tag}" if args.tag else ""))
args.model = args.model or f"ppo_{name}"
args.norm = args.norm or f"vecnormalize_{name}.pkl"
only = {int(x) for x in args.only.split(",")} if args.only else None
if only:
    args.episodes = max(only)

if args.env_file:
    spec = importlib.util.spec_from_file_location("carla_env", args.env_file)
    carla_env = importlib.util.module_from_spec(spec)
    sys.modules["carla_env"] = carla_env
    spec.loader.exec_module(carla_env)
else:
    import carla_env

kwargs = dict(min_route_length=60.0, traffic_vehicles=cfg["traffic"],
              pedestrians=cfg["pedestrians"], no_rendering=args.no_render,
              traffic_rules=cfg["rules"],
              obs_crossability=True, obs_accel=True)
if args.no_stop_signs:
    kwargs["stop_signs"] = False
raw_env = carla_env.CarlaEnv(**kwargs)

# Stuck episodes print nothing in the env; snapshot the car's situation at
# the last step (DummyVecEnv resets right after, so it must happen in step).
stuck_cases = []
_env_step = raw_env.step


def _step_with_snapshot(action):
    out = _env_step(action)
    info = out[4]
    if info.get("termination_reason") == "stuck":
        e = raw_env
        loc = e.vehicle.get_location()
        wp = e.prev_lane_wp
        cmd, man_dist, man_valid = e._next_maneuver()
        man = carla_env.TURN_OPTIONS[cmd.index(1.0)].name if man_valid else "NONE"
        # junction ahead on the route (its id tells repeat offenders apart)
        jid = None
        for seg in e.route_segments[e.route_segment_idx:]:
            if seg["junction"]:
                jid = e.route[seg["start"]].get_junction().id
                break
        ctrl = e._control
        front = e._front
        v = e.vehicle.get_velocity()
        offset, heading = e._lane_offset(e.vehicle.get_transform(), wp)
        stuck_cases.append(dict(
            maneuver=man, maneuver_dist=round(man_dist, 1), junction_id=jid,
            in_junction=None if wp is None else wp.is_junction,
            light=None if ctrl is None else f"{ctrl[0]} {ctrl[1]:.1f} m",
            front=None if front is None else
            f"{'moving' if front[2] else 'parked'} {front[0]:.1f} m",
            speed_kmh=round(3.6 * (v.x ** 2 + v.y ** 2) ** 0.5, 1),
            action=[round(float(a), 2) for a in action],
            lane_offset_m=round(offset, 2), heading_deg=round(heading, 1),
            road_lane=None if wp is None else (wp.road_id, wp.lane_id),
            xy=(round(loc.x, 1), round(loc.y, 1)),
            progress=f"{e.route_s:.0f}/{e.route_total:.0f} m"))
    return out


raw_env.step = _step_with_snapshot
venv = VecNormalize.load(args.norm, DummyVecEnv([lambda: raw_env]))
venv.training, venv.norm_reward = False, False  # use the saved stats as-is
venv.seed(args.seed)
model = PPO.load(args.model, env=venv, device="cpu")

reasons = Counter()
junctions = Counter()  # (maneuver, passed) -> count
lengths, progress = [], []
try:
    obs = venv.reset()
    ep = 0
    while ep < args.episodes:
        # Route selection only happens in reset() (step() draws no random
        # numbers), so resetting past an episode keeps later routes the same.
        if only and (ep + 1) not in only:
            ep += 1
            if ep < args.episodes:
                obs = venv.reset()
            continue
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
            lengths.append(total_m)
            progress.append(done_m / total_m if total_m else 0.0)
            print(f"episode {ep:3d}: {reason:10s} {done_m:5.0f}/{total_m:4.0f} m", flush=True)
            if reason == "stuck" and stuck_cases:
                print("    stuck at:", stuck_cases[-1], flush=True)
finally:
    raw_env.close()

n = sum(reasons.values())
print(f"\n{n} episodes, deterministic policy, model {args.model}")
print("endings:", ", ".join(f"{k} {v} ({100 * v / n:.0f}%)" for k, v in reasons.most_common()))
print(f"route length mean {np.mean(lengths):.0f} m, share of route driven mean {100 * np.mean(progress):.0f}%")
for m in ("LEFT", "RIGHT", "STRAIGHT"):
    ok, fail = junctions[(m, True)], junctions[(m, False)]
    rate = f"{100 * ok / (ok + fail):.0f}%" if ok + fail else "-"
    print(f"  {m:8s} passed {ok}/{ok + fail}  {rate}")
if stuck_cases:
    print(f"\nstuck episodes ({len(stuck_cases)}): situation at the last step")
    for c in stuck_cases:
        print("  ", c)
    print("stuck by next maneuver:", dict(Counter(c["maneuver"] for c in stuck_cases)))
    print("stuck by junction id:", dict(Counter(c["junction_id"] for c in stuck_cases)))
