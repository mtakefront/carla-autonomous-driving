# v24b = v24 with v21k's reward only (2026-12-10, user: use 21k's reward only).
#   Reward options back to v21k: no red_creep_zero_m, go_ramp 2.5, standstill_smooth off,
#   stop_speed_kmh 1.0, junction_stop_m off, wait_behind_actor off, front target = v21k ramp
#   (front_target_v21k). Kept from v24: the 98 observations and yellow 3 s / red cap 23 s.
#   Outputs v24b_<mode>.
# v24 = v21o reward on the v23a environment (user 2026-12-10: "v21o reward, keep bug fixes, env settings, obs").
#   Reward = v21o exactly: v21k/Arnav target-speed reward (per step, x1.25), sqrt brake profile,
#   standstill penalty, stop/go bonus 5, red bonus within 5 m, red/stop -25, goal 40 + 0.1/m (cap 100),
#   stuck -15, collision -20, + red_creep_zero_m 2 (moving >= 1 km/h within 2 m of a red earns <= 0).
#   Removed from v23a: per-metre pay, wait reward / cap, goal 0.4/m, bonuses 10/20, stuck/coll 30,
#   overlimit, lane edge, heading, front_creep_zero, red_creep_still.
#   Kept: bug fixes (standstill_smooth, stop_speed 2 km/h, go_ramp 0, wait_behind_actor, junction_stop_m 15),
#   env (yellow 3 s, red cap 23 s), all 98 obs. Constant lr 1e-4. Outputs v24b_<mode>.
# v23a = v23 + goal base 40 (goal 40 + 0.4/m, cap 500) + wait_red_cap 15 (at most 15 points of wait reward per red light). Outputs v24b_<mode>. + overlimit_w 10 (above the speed limit: 0 at +3 km/h, -1 at +6 km/h). wait_red_cap raised to 60 (15 made waiting at a red barely pay: only_rule v23a learned reds slower than v23). + lane_edge_penalty 1.0 (from 1.0 m off the lane centre to the edge, only toward a shoulder / kerb side; lane changes free). + heading_penalty 1.0 (per rad of heading error from the lane / junction path). + heading penalty scaled by speed (0 standing, full from 20 km/h).
# v23 = v21v as of 2026-12-10 (final): per-metre driving reward (distance_weighted_target + progress_below_target), wait reward 0.4 x (1 - target/limit) only when really stopped (< 0.5 km/h) at a red/yellow or in a traffic queue (wait_needs_still, wait_reward_no_sign), no positive reward for standing without a reason (standstill_no_positive), no stand_far, red line: moving in the last 2 m earns 0 (red_creep_still), goal 100 + 0.4/m (cap 500), dense scale 1.0, turn rule 15 km/h x3, linear red approach, stop target 0; 98 obs (v21u). Same env as v21v. wait_reward_red 1.0: waiting at a red / yellow pays 1.0 x (1 - target/limit) (queue stays 0.4). stop_bonus_sign 20 (stop-sign stop bonus; red stays 10). Stuck terminal -30 (was -15). Turn speed rule OFF (turn_target_kmh 0): with per-metre pay the turn zone (target 15) halved the turn signal and the overspeed penalty; v23 no_rule plateaued at ~70% with 20-30% off-road in turns. Goal base back to 40 (goal 40 + 0.4/m): larger goals coincided with lower no_rule plateaus. wait_red_cap 15: at most 15 points of wait reward per red light (waiting longer earns 0; catching reds cannot pay).
# v21v = v21u (current) + per-metre driving reward and a small wait reward: distance_weighted_target (a positive target-speed term x v_target/v_max while driving) and wait_reward 0.4 (standing with a reason to wait pays 0.4 x (1 - v_target/v_max) per step instead of 1.25); dense_reward_scale back to 1.0. Driving pays per metre, waiting longer no longer beats driving on. Goal back to 40 + 0.4/m (cap 500, never reached on 60-600 m routes): every no_rule run with 100 + 0.8/m plateaued at 77-85% vs 91-98% with 40 + 0.4/m. Red line rule: red_creep_still instead of red_creep_penalty (moving >= 0.5 km/h in the last 2 m earns 0, not negative; red stop bonus back to < 2 km/h): d08 never learned reds with the negative version. Goal base 100 (goal = 100 + 0.4/m): on short routes the +20 stop/go bonuses and the wait reward made catching a red slightly profitable with base 40. progress_below_target (below the target the driving term = speed along the route / limit: paid per metre of progress, 0 without progress) + no_stand_far (stand_far removed: its 2 km/h switch rewarded moving without progress). wait_needs_still: the wait reward needs < 0.5 km/h (creeping at 0.5-2 km/h is paid per metre). standstill_no_positive: standing with no reason to wait earns at most 0 (behind a parked car it paid +1.25/step until stuck). wait_reward_no_sign: the wait reward needs a red/yellow light or a traffic queue (none before a stop sign).
# v21u = v21t + obs_in_junction + obs_route_left (+2 obs) + front_split (+7 obs: route and straight-ahead obstacle separately, each with its left/right edge in the car frame and a traffic-actor flag; 87 -> 98) + wait_behind_actor (waiting behind a standing traffic car / pedestrian is free, not stuck) + stop_speed_kmh 2.0 + no go-ramp (target = limit right after a stop / green: no hidden state) + standstill_smooth (standing scored 1 - 2|v - target|/v_max always, no cliff). + front_creep_zero_m 2 (no reward for creeping within 2 m of a standing obstacle, as at reds). + collision penalty floor 30 (was 20), pedestrian always 50. + goal 40 + 0.4/m (cap 300; was 0.1/m, cap 100) + x3 above the turn target (was x2). Turn speed rule ON (15 km/h, x3 above). Red approach LINEAR (target_brake_profile off; at 5 m 7 km/h instead of 14) and the stop-sign target falls to 0 (was 2 km/h = the stopped limit): v21u only_rule rolled over reds / stops at 3-14 km/h after 200k. Goal 40 + 0.8/m (cap 500; was 0.4, 300). Goal base 100 (was 40). red_creep_penalty: within 2 m of a red only < 0.5 km/h counts as standing, any movement there is negative (-v/5, down to -1); red stop bonus needs < 0.5 km/h. dense_reward_scale 0.4: every per-step term x0.4 (target speed 1.25 -> 0.5), goal/terminals/bonuses unchanged, so the goal dominates the episode. dense_reward_scale 0.8 (0.4 made standing too cheap: no_rule d04 stuck 15-18% at 140-150k; target speed is the teacher for slowing/stopping).
"""Deterministic evaluation of a trained v23 model (no exploration noise).

Same fixed-seed routes for every model (like evaluate_v17.py), the policy's
mean action, and the v20 environment settings. Besides endings and junction
pass rates it records, inside junctions, the car's speed against the next
control the car sees there (v20 shows the next light/sign inside junctions),
and for every failure the last 2 s before it.

  cd carla-rl
  python evaluate_v23.py --mode only_rule --no-render 2>&1 | tee eval_v24b_only_rule.log
  python evaluate_v23.py --mode only_rule --model checkpoints/v24b_only_rule/ppo_v24bb_only_rule_150000_steps \
      --norm checkpoints/v24b_only_rule/ppo_v24bb_only_rule_vecnormalize_150000_steps.pkl ...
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
parser.add_argument("--model", default=None, help="default: ppo_v24bb_<mode>")
parser.add_argument("--norm", default=None, help="default: vecnormalize_v24b_<mode>.pkl")
parser.add_argument("--episodes", type=int, default=50)
parser.add_argument("--seed", type=int, default=12345)
parser.add_argument("--no-render", action="store_true")
args = parser.parse_args()
cfg = MODES[args.mode]
name = f"v24b_{args.mode}" + (f"_{args.tag}" if args.tag else "")
args.model = args.model or f"ppo_{name}"
args.norm = args.norm or f"vecnormalize_{name}.pkl"

# The same settings as train_v21s.py (env identical to v20)
raw_env = carla_env.CarlaEnv(
    min_route_length=60.0, traffic_vehicles=cfg["traffic"], pedestrians=cfg["pedestrians"],
    no_rendering=args.no_render, traffic_rules=cfg["rules"],
    obs_crossability=False, obs_accel=True, obs_in_junction=True, obs_route_left=True, front_split=True, front_target_v21k=True,  # v24b: v21k reward (stop speed 1, no smooth standstill, no wait_behind_actor)  # v24: obs + bug fixes from v23a; reward = v21o (all v21v/v23 reward options at their defaults = off)
    step_penalty=False, approach_penalty=False, crawl_penalty=False, creep_throttle=0.0,
    control_from_route=True, light_wait_m=15.0, follow_route_lanes=True, maneuver_to_entry=True,
    target_speed_reward=True,
    stop_zone_m=15.0, stop_free_m=15.0,
    stop_target_slow_m=15.0, light_target_slow_m=15.0,
    target_brake_profile=True,   # v24: v21o sqrt brake profile
    overspeed_double=True,
    stop_target_linear=True, stop_sign_kmh=2.0, go_ramp=2.5,
    stop_bonus=5.0, stop_bonus_red_m=5.0, go_bonus=5.0,  # v24: v21o
    go_ramp_start_kmh=10.0, release_on_green=True,
    stop_wait_steps=0,
    # v21s: Arnav's reward (v22): fixes F1-F6, F8-F10, red/stop -25, standstill penalty
    reward_fixes=True, rule_violation_penalty=25.0, standstill_penalty=True,
    # v21s: within 2 m of a red line, moving (>= 1 km/h) earns at most 0 (standing: +1.25)
    red_creep_zero_m=0.0,
    # v21s: bumper gap to anything on the path (1.5 s headway / 3 m/s^2 stop, 0 at 2.5 m)
    # + 8-sector radar instead of the side/rear lane sensors (observation 79 -> 86)
    front_gap=True, radar=True,
    # v21s: rays for the side clearance (boxes read ~0 along lamp-lined streets), lookahead past
    # the route's end, and no stop counted / no free waiting inside a junction > 5 m from the sign
    side_clearance_rays=True, clearance_ahead_m=10.0, route_end_lookahead=True, junction_stop_m=0.0,
    # v21s: + seconds standing still as the last observation (87)
    obs_stand_time=True,
    # v21s: standing obstacles ahead from 9 rays (heading + route) instead of the map list;
    # vehicles / pedestrians also when straight ahead of the car
    front_rays=True,
    # v21s: yellow 3 s (was 2: a car 13.6-16.7 m away at 30 km/h had to stop but could not
    # make it on a plain brake); red cap 23 s keeps the greens as long as before (4-way 4.3 s)
    light_yellow_s=3.0, light_red_max_s=23.0,
    # v21s: LEFT/RIGHT turns: target at most 15 km/h in the junction, 2.5 m/s^2 slow-down before it
    turn_target_kmh=0.0, turn_target_decel=2.5)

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
