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
# v23a = v23 + goal base 40 (goal 40 + 0.4/m, cap 500) + wait_red_cap 15 (at most 15 points of wait reward per red light). Outputs v24b_<mode>. + overlimit_w 10 (above the speed limit: 0 at +3 km/h, -1 at +6 km/h). wait_red_cap raised to 60 (15 made waiting at a red barely pay: only_rule v23a learned reds slower than v23). + lane_edge_penalty 1.0 (from 1.0 m off the lane centre to the edge, only toward a shoulder / kerb side; lane changes free). + heading_penalty 1.0 (per rad of heading error from the lane / junction path). + heading penalty scaled by speed (0 standing, full from 20 km/h). + overlimit without the -1 floor (keeps falling: 45 km/h -5/step, 55 km/h -9/step; late off-roads were at 45-55 km/h).
# v23 = v21v as of 2026-12-10 (final): per-metre driving reward (distance_weighted_target + progress_below_target), wait reward 0.4 x (1 - target/limit) only when really stopped (< 0.5 km/h) at a red/yellow or in a traffic queue (wait_needs_still, wait_reward_no_sign), no positive reward for standing without a reason (standstill_no_positive), no stand_far, red line: moving in the last 2 m earns 0 (red_creep_still), goal 100 + 0.4/m (cap 500), dense scale 1.0, turn rule 15 km/h x3, linear red approach, stop target 0; 98 obs (v21u). Same env as v21v. wait_reward_red 1.0: waiting at a red / yellow pays 1.0 x (1 - target/limit) (queue stays 0.4). stop_bonus_sign 20 (stop-sign stop bonus; red stays 10). Stuck terminal -30 (was -15). Turn speed rule OFF (turn_target_kmh 0): with per-metre pay the turn zone (target 15) halved the turn signal and the overspeed penalty; v23 no_rule plateaued at ~70% with 20-30% off-road in turns. Goal base back to 40 (goal 40 + 0.4/m): larger goals coincided with lower no_rule plateaus. wait_red_cap 15: at most 15 points of wait reward per red light (waiting longer earns 0; catching reds cannot pay).
# v21v = v21u (current) + per-metre driving reward and a small wait reward: distance_weighted_target (a positive target-speed term x v_target/v_max while driving) and wait_reward 0.4 (standing with a reason to wait pays 0.4 x (1 - v_target/v_max) per step instead of 1.25); dense_reward_scale back to 1.0. Driving pays per metre, waiting longer no longer beats driving on. Goal back to 40 + 0.4/m (cap 500, never reached on 60-600 m routes): every no_rule run with 100 + 0.8/m plateaued at 77-85% vs 91-98% with 40 + 0.4/m. Red line rule: red_creep_still instead of red_creep_penalty (moving >= 0.5 km/h in the last 2 m earns 0, not negative; red stop bonus back to < 2 km/h): d08 never learned reds with the negative version. Goal base 100 (goal = 100 + 0.4/m): on short routes the +20 stop/go bonuses and the wait reward made catching a red slightly profitable with base 40. progress_below_target (below the target the driving term = speed along the route / limit: paid per metre of progress, 0 without progress) + no_stand_far (stand_far removed: its 2 km/h switch rewarded moving without progress). wait_needs_still: the wait reward needs < 0.5 km/h (creeping at 0.5-2 km/h is paid per metre). standstill_no_positive: standing with no reason to wait earns at most 0 (behind a parked car it paid +1.25/step until stuck). wait_reward_no_sign: the wait reward needs a red/yellow light or a traffic queue (none before a stop sign).
# v21u = v21t + obs_in_junction + obs_route_left (+2 obs) + front_split (+7 obs: route and straight-ahead obstacle separately, each with its left/right edge in the car frame and a traffic-actor flag; 87 -> 98) + wait_behind_actor (waiting behind a standing traffic car / pedestrian is free, not stuck) + stop_speed_kmh 2.0 + no go-ramp (target = limit right after a stop / green: no hidden state) + standstill_smooth (standing scored 1 - 2|v - target|/v_max always, no cliff). + front_creep_zero_m 2 (no reward for creeping within 2 m of a standing obstacle, as at reds). + collision penalty floor 30 (was 20), pedestrian always 50. + goal 40 + 0.4/m (cap 300; was 0.1/m, cap 100) + x3 above the turn target (was x2). Turn speed rule ON (15 km/h, x3 above). Red approach LINEAR (target_brake_profile off; at 5 m 7 km/h instead of 14) and the stop-sign target falls to 0 (was 2 km/h = the stopped limit): v21u only_rule rolled over reds / stops at 3-14 km/h after 200k. Goal 40 + 0.8/m (cap 500; was 0.4, 300). Goal base 100 (was 40). red_creep_penalty: within 2 m of a red only < 0.5 km/h counts as standing, any movement there is negative (-v/5, down to -1); red stop bonus needs < 0.5 km/h. dense_reward_scale 0.4: every per-step term x0.4 (target speed 1.25 -> 0.5), goal/terminals/bonuses unchanged, so the goal dominates the episode. dense_reward_scale 0.8 (0.4 made standing too cheap: no_rule d04 stuck 15-18% at 140-150k; target speed is the teacher for slowing/stopping).
# Inside a junction the light/sign shown is the next junction's and the 15 m in-junction stop
# rule applies; before, the policy could only guess this from the virtual lane-marking code.
# Fresh runs only (obs size changed; v21t checkpoints cannot be resumed).
# v21s training = v21r with ray-based standing obstacles ahead (front_rays):
#   9 rays at 0.6 m - 3 along the car's heading (left edge, centre, right
#   edge, bumper to +20 m) and 6 along the route (bumper..+10 m, +10..+20 m,
#   same offsets) - give the bumper gap to the nearest standing thing; road
#   surface, lane markings, ground, sidewalks ignored (no manhole covers, no
#   lamp arms, no odd map boxes). Vehicles / pedestrians still come from the
#   actor list (with their speed), now also when straight ahead of the car:
#   v21r only looked along the route's corridor, so a car 1.7 m off the route
#   did not see the prop it hit (3 of 4 late v21r collisions, junction 875).
#   ~9 more rays per step. Observation unchanged in size (87): fresh runs only.
#   Also: learning rate 1e-4 until 200k, then linear to 2e-5 at 400k.
#   Also: lights yellow 3 s (was 2) with the red cap at 23 s (was 20).
#   Also: target speed at most 15 km/h in LEFT/RIGHT turns (v21r left the road in
#   turns at 18-29 km/h), sqrt(15^2 km/h + 2 * 2.5 m/s^2 * distance) before them.
#   Log: collisions/<what|direction> counts per rollout and last25k/coll_*.
#   python train_v21s.py --mode only_rule --steps 400000 --no-render 2>&1 | tee train_v21s_only_rule.log
# v21r training = v21o (v21k + no reward for creeping within 2 m of a red line)
#   with traffic perception fixes:
#   - front sensor: bumper gap (was centre to centre: '5 m' = ~0.4 m gap) to
#     anything on the path ahead - vehicles, pedestrians on the road, parked
#     cars, walls, fences, guard rails, props (poles/signs left out: their
#     boxes include the arm over the road); target speed 0 at a 2.5 m gap,
#     (gap - 2.5) / 1.5 s behind a moving obstacle, sqrt(2 * 3 m/s^2 *
#     (gap - 2.5)) before a standing one (was 15 -> 5 m centre to centre,
#     which invited creeping to ~0.5 m: most traffic collisions were < 5 km/h);
#     queue rule and F5 close-gap use the gap too (7.5 m / 2 m);
#   - 8-sector radar around the car (front, front-right, right, rear-right,
#     rear, rear-left, left, front-left): edge-to-edge gap and closing speed
#     of the nearest vehicle / pedestrian per sector, 30 m, also inside
#     junctions; replaces the left/right/rear lane sensors (off in junctions,
#     same road only: no cross traffic).
#   - side clearance from rays at bumper height, 10 m past the bumper (v21n;
#     the boxes read ~0 along lamp-lined streets; the v21q n2048 run showed the
#     rays do not stop red-light learning - the failed 8192 run did);
#   - stop/go bonuses back to v21i's 10 (v21k/v21o: 5);
#   - lookahead continues past the route's end (v21p);
#   - inside a junction, a stop counts at a stop sign (and waiting for it is
#     free) only within 5 m of its line: v21q stopped in junction 848 ~9 m
#     before the next sign, got the stop bonus and never moved (28 of 36
#     late stuck endings).
#   - red-light stop bonus for a full stop within 15 m of the line (was 5 m:
#     first stops happen 10-20 m back and got nothing; the fixed v21s run
#     never learned to stop at reds by 172k);
#   - junction_stop_m 15 (stop-sign stops inside a junction count within 15 m;
#     5 m in the first v21s);
#   - + 1 observation at the end: seconds standing still (< 1 km/h), capped 20 s.
#   Observation 79 -> 87: fresh runs only. (First v21s version, 86 obs, 5 m:
#   outputs in backup/v21s_v1/.)
#   python train_v21s.py --mode full_traffic --steps 400000 --no-render 2>&1 | tee train_v21s_full_traffic.log
# v21k training = v21i (same SB3 PPO, same settings) with Arnav Karnik's reward
#   (the v22 reward, branch arnav 668797c + d8c5763, README-REWARD-FIX.md):
#   reward_fixes=True in carla_env.py (F1 waiting free within 50 m of a
#   red/yellow/stop, F2 graded stand penalty, F3 off-lane 0.8, F4 graded
#   terminals: collision -20..-50, off_road/wrong_way -30, wrong_road -25,
#   stuck -15, F5 time-to-collision / close-gap, F6 steering-rate + jerk
#   comfort, F8 step_scale on every term, F9 parked cars slow the target,
#   F10 goal min(100, 40 + 0.1 m)), red/stop -25, standstill penalty on,
#   stop/go bonuses 5 (F7). Only the reward differs from v21i; PPO,
#   VecNormalize (reward normalization on) and n_steps 2048 are unchanged.
#   Fresh runs only (v21i models learned another reward).
#   python train_v21s.py --mode only_rule --no-render 2>&1 | tee train_v21s_only_rule.log
# v21i training = v21g + one-time stop and go rewards (stopping and starting
#   off are the hard actions for the policy):
#   stop: +10 once per light/sign for a full stop (<1 km/h) within 5 m of a
#   red light's line (outside junctions), or the legal stop at a stop sign.
#   go: +10 once for reaching 10 km/h within 5 s after that stop at a sign, or
#   after a red/yellow the car had stopped for (<5 km/h) turns green.
#   The start ramp begins at 10 km/h (v21g: the car's speed, ~0), so standing
#   right after the stop no longer pays the full target-speed reward; only a
#   light turning green starts the ramp / go bonus (not a yellow the car is
#   within 2 m of, which counts as 'cannot stop').
#   No free waiting after the stop at a sign (v21g: 3 s): the stuck timer
#   (10 s) runs from the stop.
#   Resume from v21g:
#   python train_v21s.py --mode only_rule --resume v21g_only_rule_res --tag res --no-render ...
# v21g = v21f with stop-sign target changes:
#   Driving above the target speed counts the gap twice:
#   1 - 2(v - v_target)/v_max (target 0 at 30 km/h: -1 instead of 0).
#   Before stop signs the target falls linearly from 30 km/h at 15 m to 2 km/h
#   at 2 m (red lights keep the v21f sqrt curve), and a stop at a sign counts
#   below 2 km/h (v21f: 1). After that stop, and when a red/yellow the car
#   slowed for turns green, the target rises from the car's speed at 2.5 m/s^2
#   (0 -> 30 km/h in 3.3 s) instead of jumping to the limit.
#   No near-stop bonus (v21f +0.5 within 4 m): the reward is the target-speed
#   term only.
#   Initial std 0.35 for steering and pedal (v21f: 0.4) in fresh
#   runs only. Fresh, or resumed from the v21f model:
#   python train_v21s.py --mode only_rule --resume v21f_only_rule_res --tag res --no-render ...
# v21f = v21e with a steeper target-speed curve before red lights and
#   stop signs: v_target = v_limit * sqrt((d - 2) / 13) (a constant-deceleration
#   stop, ~2.7 m/s^2 from 30 km/h at 15 m) instead of linear, so standing 8 m
#   back pays 0.40 instead of 0.67, and standing within 4 m of the line of a red
#   (or a stop sign before stopping) gets +0.5 more per step (x1.25): 2 m 1.88,
#   4 m 1.39, 8 m 0.40, 12 m 0.15.
#   Tolerances 15 m (v21e: 10 m): free waiting at a red, the stop-sign stop zone
#   and free waiting before a sign; where to stop is left to the reward.
# v21e = v21c with the target speed falling from 15 m (v21c: 25 m) before
#   both red lights and stop signs, and free waiting at a red only within 10 m
#   of the line (v21c: 30 m). Stop sign zone 10 m as in v21c; no stand penalty.
# v21c = v21 with a Roach-style target-speed reward instead of
#   progress and the overspeed penalty (no stop bonus): per step
#   1.25 * (1 - |v_route - v_target| / v_limit), v_target = the limit, falling linearly
#   to 0 from 25 m to 2 m before a red light or a stop sign not yet stopped at.
#   Stop signs: a full stop counts within 10 m of the line (was 6 m), and waiting
#   before a sign is free only within those 10 m (was 14 m), so standing short
#   of a sign can't collect target-speed reward forever.
#   Waiting at a red light's line now pays like driving; lane, illegal_crossing,
#   goal +100 and failures -30 unchanged.
# v21 = v20 with the free red/yellow waiting zone at 30 m (as v19;
#   v20's 15 m made it run reds) and initial steering std 0.4 (v20: 0.5).
#   Pedal mean 0.4 / std 0.4 and GAE lambda 0.95 as in v20.
# v20 = v19 with two traffic-control fixes:
#   - the next light/sign is found along the route, also from inside a junction
#     (before: along the ego lane, nothing inside junctions; at junctions only
#     ~9-21 m apart, e.g. roads 14, 2, 18, 19 and the stop sign on road 9, the
#     next control appeared only 6-20 m before its line; now >= 30 m);
#   - waiting at red/yellow is free only within 15 m of the line (was 30 m;
#     5 m made stopping as costly as running the red, so the model stopped
#     stopping: red 48% of episodes at 135-165k);
#   - lane walks (lines up to the junction, light lookup) take the route's
#     branch instead of the straightest (identical on Town10's 300-route check);
#   - maneuver distance measured to the junction entry from the front bumper,
#     like the stop-line distance (was: planner label start, from the center).
#   Observation size unchanged (79), its meaning in junctions changed: train fresh.
# v19 (= v18h, made v19 on 8 Dec). Log tables: per-rollout counts
#   plus a last25k/ section (rates over the last 25k steps, see WINDOW_STEPS).
# v18h = v18d without the built-in creep (action 0 = no pedal:
#   > 0 throttle, < 0 brake), with plain Gaussian PPO started with a throttle
#   bias: initial pedal mean +0.4, std 0.35 (steering mean 0, std 0.35; v21i). Only
#   the starting point of the learned policy; PPO updates mean and std freely,
#   and --resume keeps what was learned. Symmetric start (6 Dec) never moved.
#   v18d = v18c (v17 + longitudinal acceleration, obs 79, no step and
#   no approach cost) without the low-speed (crawl) cost. reward_parts/speed
#   is then the overspeed penalty only; stuck detection is unchanged.
#   python train_v21s.py --mode only_rule --no-render 2>&1 | tee train_v21s_only_rule.log
# Saves ppo_v21s_<mode>.zip, vecnormalize_v21s_<mode>.pkl, checkpoints/v21s_<mode>/.
#   python train_v21s.py --mode full_traffic --resume only_rule ...   (curriculum)
# v18 models can't resume from v17 ones (different observation).
import argparse
import math
import os
import signal
import sys
import traceback
from collections import Counter, deque

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from carla_env import CarlaEnv

REASONS = ("goal", "collision", "off_road", "wrong_road", "wrong_way", "red_light",
           "stop_sign", "stuck", "time_limit")
# "lane" includes the junction path cost (v17 logged it separately as "path").
REWARD_PARTS = ("target_speed", "stop_bonus", "go_bonus", "illegal_crossing", "lane",
                "stand_far", "ttc", "close_gap", "comfort", "terminal", "lane_edge", "heading")  # v23: + Arnav's parts
MANEUVERS = ("LEFT", "RIGHT", "STRAIGHT")
# v21s: collision counts: what was hit and from which side (front / rear /
# side = left or right); see CarlaEnv._classify_collision
COLL_DIAG = ("walker", "vehicle", "other", "front", "rear", "side")
# Diagnostic counts from the env (not reward): steps with an illegal_crossing
# penalty, split by which check fired; sensor_touch = the car stayed in its lane
DIAG = ("illegal_steps", "illegal_map", "illegal_sensor_touch",
        "illegal_sensor_change", "sensor_Solid", "sensor_SolidSolid",
        "red_stops", "red_stops_in_junction", "red_creep_steps", "turn_slow_steps", "front_creep_steps", "wait_steps", "overlimit_steps", "lane_edge_steps")  # v23: + red_creep_steps
# Discount per 10 Hz step. Town10 red lights last ~28-41 s (300-400 steps);
# 0.998 still keeps ~55% of what follows a 30 s wait, so waiting out a red
# pays off. Horizon ~500 steps, about an episode's length.
GAMMA = 0.998
# v21s: learning rate 1e-4 until 200k steps, then linear down to 2e-5 at 400k
# (then held). v21k-res, v21o and v21r all drifted away from their best
# policy after ~300k with a constant 1e-4 (red violations crept back up).
LR_START, LR_FINAL = 1e-4, 1e-4  # v23a: no decay (constant 1e-4)
LR_DECAY_START, LR_DECAY_END = 200_000, 400_000


def lr_schedule(total_steps):
    """SB3 calls this with progress_remaining (1 -> 0 over learn(); with
    --resume SB3 counts it over the absolute total, start + --steps), so the
    absolute step is (1 - progress_remaining) * total_steps."""
    def lr(progress_remaining):
        step = (1.0 - progress_remaining) * total_steps
        if step <= LR_DECAY_START:
            return LR_START
        frac = min(1.0, (step - LR_DECAY_START) / (LR_DECAY_END - LR_DECAY_START))
        return LR_START + (LR_FINAL - LR_START) * frac
    return lr
# last25k/ in every table covers the rollouts of the last WINDOW_STEPS steps.
WINDOW_STEPS = 25_000
INIT_PEDAL_MEAN = 0.4  # initial policy mean of the pedal action (bias of action_net)
INIT_PEDAL_STD = 0.35  # initial pedal exploration std (v21f: 0.4)
INIT_STEER_STD = 0.35  # initial steering exploration std (v21f: 0.4)
GAE_LAMBDA = 0.95      # how far back a reward is credited (SB3 default, ~2 s)


class TerminationStatsCallback(BaseCallback):
    """Per table (one rollout, i.e. since the previous table): episodes/ =
    how many episodes ended for each reason, junctions/ = maneuvers passed /
    tried, reward_parts/ and diag/ = per-episode averages. last25k/ = the
    rollouts of the last WINDOW_STEPS steps: steps covered, episodes, share
    of episodes per ending (%) and junction pass rates (%)."""

    def __init__(self):
        super().__init__()
        self.rollout = None
        self.window = deque()  # (timesteps at rollout end, this rollout's Counter)

    def _on_rollout_start(self):
        self.rollout = Counter()

    def _on_step(self):
        r = self.rollout
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            for maneuver, passed in info.get("maneuver_results", ()):
                r[("junction", maneuver, passed)] += 1
            if done:
                r[("end", info.get("termination_reason") or "unknown")] += 1
                for name, value in (info.get("reward_parts") or {}).items():
                    r[("part", name)] += value
                for name, value in (info.get("diagnostics") or {}).items():
                    r[("diag", name)] += value
        return True

    def _on_rollout_end(self):
        r = self.rollout
        # This rollout
        for reason in REASONS:
            self.logger.record(f"episodes/{reason}", r[("end", reason)])
        episodes = sum(v for k, v in r.items() if k[0] == "end")
        if episodes:
            for name in REWARD_PARTS:
                self.logger.record(f"reward_parts/{name}", round(r[("part", name)] / episodes, 1))
            for name in DIAG:
                self.logger.record(f"diag/{name}", round(r[("diag", name)] / episodes, 1))
        for m in MANEUVERS:
            ok, fail = r[("junction", m, True)], r[("junction", m, False)]
            self.logger.record(f"junctions/{m}", f"{ok}/{ok + fail}")

        # Last WINDOW_STEPS steps
        self.window.append((self.num_timesteps, r))
        while self.window[0][0] <= self.num_timesteps - WINDOW_STEPS:
            self.window.popleft()
        w = Counter()
        for _, c in self.window:
            w.update(c)
        n = sum(v for k, v in w.items() if k[0] == "end")
        self.logger.record("last25k/steps", len(self.window) * self.model.n_steps)
        self.logger.record("last25k/episodes", n)
        for reason in REASONS:
            self.logger.record(f"last25k/{reason}_pct", round(100 * w[("end", reason)] / n, 1) if n else 0.0)
        for m in MANEUVERS:
            ok, fail = w[("junction", m, True)], w[("junction", m, False)]
            self.logger.record(f"last25k/{m}_pass_pct", round(100 * ok / (ok + fail), 1) if ok + fail else 0.0)
        # Where the car comes to rest at red/yellow: mean distance to the line (m)
        stops = w[("diag", "red_stops")]
        self.logger.record("last25k/red_stops", stops)
        self.logger.record("last25k/red_stop_dist_m",
                           round(w[("diag", "red_stop_dist_sum")] / stops, 1) if stops else 0.0)
        # v21s: collisions by what / direction, as counts (rare: the
        # per-episode diag/ averages would round to 0.0)
        for name in COLL_DIAG:
            self.logger.record(f"collisions/{name}", int(r[("diag", f"coll_{name}")]))
            self.logger.record(f"last25k/coll_{name}", int(w[("diag", f"coll_{name}")]))


# One thread: the MLP is tiny, and extra threads only compete with CARLA
# for the job's few CPUs.
torch.set_num_threads(1)

parser = argparse.ArgumentParser()
# v18 runs: the mode sets traffic and rules, and names every output file.
MODES = {
    "no_rule":      dict(traffic=0, pedestrians=0, rules=False),
    "only_rule":    dict(traffic=0, pedestrians=0, rules=True),
    "full_traffic": dict(traffic=15, pedestrians=20, rules=True),
}
parser.add_argument("--mode", required=True, choices=sorted(MODES),
                    help="no_rule | only_rule | full_traffic; outputs are named v24b_<mode>")
parser.add_argument("--steps", type=int, default=200_000, help="timesteps to train in this run")
parser.add_argument("--no-render", action="store_true",
                    help="CARLA draws nothing: faster, but no Live View")
parser.add_argument("--tag", default="",
                    help="extra name suffix so a run doesn't overwrite another (e.g. 1m -> v24b_only_rule_1m)")
parser.add_argument("--no-stop-signs", action="store_true",
                    help="stop signs observed but not enforced (outputs get a _nostop suffix)")
parser.add_argument("--seed", type=int, default=None,
                    help="fix PPO/route randomness (same seed = same start for two versions)")
parser.add_argument("--resume", nargs="?", const="", default=None, metavar="MODE",
                    help="continue from a saved v18 model: this mode's, or another's "
                         "(e.g. --mode full_traffic --resume only_rule)")
args = parser.parse_args()
cfg = MODES[args.mode]
NAME = (f"v24b_{args.mode}" + ("_nostop" if args.no_stop_signs else "")
        + (f"_{args.tag}" if args.tag else ""))
MODEL_FILE, NORM_FILE = f"ppo_{NAME}", f"vecnormalize_{NAME}.pkl"
if args.resume is not None:
    # --resume alone: this run's own model; --resume X: ppo_v21s_X
    src = args.resume or NAME[len("v24b_"):]
    # A full run name ("v21e_only_rule_180k") continues that version's model
    # (same observation and actions); otherwise ppo_v21s_<src>.
    full = src if src[:2] in ("v1", "v2") else f"v24b_{src}"
    RESUME_MODEL, RESUME_NORM = f"ppo_{full}", f"vecnormalize_{full}.pkl"
    if not (os.path.exists(RESUME_MODEL + ".zip") and os.path.exists(RESUME_NORM)):
        parser.error(f"--resume: {RESUME_MODEL}.zip / {RESUME_NORM} not found")

# SIGTERM (kill, Slurm time limit) -> normal exit so finally/close() runs
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

# routes 60-600 m, with autopilot traffic and pedestrians
raw_env = CarlaEnv(min_route_length=60.0, traffic_vehicles=cfg["traffic"],
                   pedestrians=cfg["pedestrians"], no_rendering=args.no_render,
                   traffic_rules=cfg["rules"], stop_signs=not args.no_stop_signs,
                   obs_crossability=False, obs_accel=True, obs_in_junction=True, obs_route_left=True, front_split=True, front_target_v21k=True,  # v24b: v21k reward (stop speed 1, no smooth standstill, no wait_behind_actor)  # v24: obs + bug fixes from v23a; reward = v21o (all v21v/v23 reward options at their defaults = off)
                   step_penalty=False, approach_penalty=False,
                   crawl_penalty=False, creep_throttle=0.0,
                   control_from_route=True, light_wait_m=15.0,
                   follow_route_lanes=True, maneuver_to_entry=True,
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
venv = DummyVecEnv([lambda: Monitor(raw_env)])
if args.resume is not None:
    env = VecNormalize.load(RESUME_NORM, venv)
    env.training, env.norm_reward = True, True
else:
    # gamma must match PPO's: reward scaling is based on discounted returns
    env = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=GAMMA)

checkpoint_callback = CheckpointCallback(
    save_freq=10000,
    save_path=f"./checkpoints/{NAME}/",
    name_prefix=f"ppo_{NAME}",
    save_vecnormalize=True,
)

model = None
completed = False
try:
    if args.resume is not None:
        model = PPO.load(RESUME_MODEL, env=env, device="cpu")
        # v21s: the schedule continues from the loaded step count
        model.learning_rate = lr_schedule(model.num_timesteps + args.steps)
        model._setup_lr_schedule()
        print(f"Resuming {RESUME_MODEL} at {model.num_timesteps} timesteps", flush=True)
    else:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            # 2048 steps per update so each one sees ~10 turns (turns are
            # rare in random routes); 16 minibatches per epoch.
            n_steps=2048,
            batch_size=128,
            # Small updates: a low rate plus target_kl (stops a rollout's
            # epochs once KL passes 0.03) keep the policy from collapsing.
            learning_rate=lr_schedule(args.steps),  # v23: 1e-4, from 200k down to 2e-5 at 400k
            target_kl=0.03,
            gamma=GAMMA,
            gae_lambda=GAE_LAMBDA,
            # Start with std ~0.5 (SB3's default 1 flails).
            # 256x256 (default 64x64) so the policy can act differently per maneuver
            policy_kwargs=dict(log_std_init=-0.7, net_arch=[256, 256]),
            # Small MLP policy: CPU is faster than GPU here
            device="cpu",
            seed=args.seed,
        )

    if args.resume is None:
        # action_net is the policy's last linear layer; SB3 initializes its
        # weights tiny (orthogonal, gain 0.01), so its bias sets the starting
        # mean. Index 0 = steering, 1 = pedal.
        with torch.no_grad():
            model.policy.action_net.bias[0] = 0.0
            model.policy.action_net.bias[1] = INIT_PEDAL_MEAN
            model.policy.log_std[0] = math.log(INIT_STEER_STD)
            model.policy.log_std[1] = math.log(INIT_PEDAL_STD)

    model.learn(
        total_timesteps=args.steps,
        callback=CallbackList([checkpoint_callback, TerminationStatsCallback()]),
        reset_num_timesteps=args.resume is None,
    )
    completed = True

except BaseException:
    # Show the cause now; cleanup below can take a while.
    traceback.print_exc()
    sys.stdout.flush()
    raise

finally:
    # Also save when stopped early (Ctrl+C, Slurm time limit)
    if model is not None:
        model.save(MODEL_FILE)
        env.save(NORM_FILE)
        status = "completed" if completed else "stopped early, saved"
        print(f"Training {status}: {MODEL_FILE}")
    raw_env.close()
