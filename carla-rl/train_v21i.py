# v21i-fixed (this copy): v21i + the reward fixes from the CARLA reward
#   evaluation (see README.md in this folder and the FIX comments in
#   carla_env.py). Changes vs v21i:
#   - stop/go bonuses 10 -> 5 each (F7); stop_bonus_red_m unchanged.
#   - fresh runs use VecNormalize(norm_reward=False): the fixed reward is
#     hand-scaled, so normalizing by the running return std only adds
#     non-stationarity (proposal appendix 5). Resume keeps the saved
#     normalizer as it was. Revert with one line if you prefer the old way.
#   - REWARD_PARTS now logs the new stand_far / ttc / close_gap / comfort
#     terms per episode.
#   - Run with --tag fixed so outputs are named v21i_<mode>_fixed and do
#     not overwrite the v21i models, e.g.:
#     python train_v21i.py --mode only_rule --resume v21g_only_rule_res --tag fixed --no-render ...
#   Requires the fixed carla_env.py in this same directory.
# v21i training = v21g + one-time stop and go rewards (stopping and starting
#   off are the hard actions for the policy):
#   stop: +5 once per light/sign (fixed: was +10) for a full stop (<1 km/h) within 5 m of a
#   red light's line (outside junctions), or the legal stop at a stop sign.
#   go: +5 once (fixed: was +10) for reaching 10 km/h within 5 s after that stop at a sign, or
#   after a red/yellow the car had stopped for (<5 km/h) turns green.
#   The start ramp begins at 10 km/h (v21g: the car's speed, ~0), so standing
#   right after the stop no longer pays the full target-speed reward; only a
#   light turning green starts the ramp / go bonus (not a yellow the car is
#   within 2 m of, which counts as 'cannot stop').
#   No free waiting after the stop at a sign (v21g: 3 s): the stuck timer
#   (10 s) runs from the stop.
#   Resume from v21g:
#   python train_v21i.py --mode only_rule --resume v21g_only_rule_res --tag res --no-render ...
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
#   python train_v21i.py --mode only_rule --resume v21f_only_rule_res --tag res --no-render ...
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
#   python train_v21i.py --mode only_rule --no-render 2>&1 | tee train_v21i_only_rule.log
# Saves ppo_v21i_<mode>.zip, vecnormalize_v21i_<mode>.pkl, checkpoints/v21i_<mode>/.
#   python train_v21i.py --mode full_traffic --resume only_rule ...   (curriculum)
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
# FIX (F2/F5/F6): the fixed env adds stand_far, ttc, close_gap and comfort
# parts; log them per episode like the others.
REWARD_PARTS = ("target_speed", "stop_bonus", "go_bonus", "illegal_crossing", "lane",
                "stand_far", "ttc", "close_gap", "comfort", "terminal")
MANEUVERS = ("LEFT", "RIGHT", "STRAIGHT")
# Diagnostic counts from the env (not reward): steps with an illegal_crossing
# penalty, split by which check fired; sensor_touch = the car stayed in its lane
DIAG = ("illegal_steps", "illegal_map", "illegal_sensor_touch",
        "illegal_sensor_change", "sensor_Solid", "sensor_SolidSolid",
        "red_stops", "red_stops_in_junction")
# Discount per 10 Hz step. Town10 red lights last ~28-41 s (300-400 steps);
# 0.998 still keeps ~55% of what follows a 30 s wait, so waiting out a red
# pays off. Horizon ~500 steps, about an episode's length.
GAMMA = 0.998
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
                    help="no_rule | only_rule | full_traffic; outputs are named v21i_<mode>")
parser.add_argument("--steps", type=int, default=200_000, help="timesteps to train in this run")
parser.add_argument("--no-render", action="store_true",
                    help="CARLA draws nothing: faster, but no Live View")
parser.add_argument("--tag", default="",
                    help="extra name suffix so a run doesn't overwrite another (e.g. 1m -> v21i_only_rule_1m)")
parser.add_argument("--no-stop-signs", action="store_true",
                    help="stop signs observed but not enforced (outputs get a _nostop suffix)")
parser.add_argument("--seed", type=int, default=None,
                    help="fix PPO/route randomness (same seed = same start for two versions)")
parser.add_argument("--resume", nargs="?", const="", default=None, metavar="MODE",
                    help="continue from a saved v18 model: this mode's, or another's "
                         "(e.g. --mode full_traffic --resume only_rule)")
args = parser.parse_args()
cfg = MODES[args.mode]
NAME = (f"v21i_{args.mode}" + ("_nostop" if args.no_stop_signs else "")
        + (f"_{args.tag}" if args.tag else ""))
MODEL_FILE, NORM_FILE = f"ppo_{NAME}", f"vecnormalize_{NAME}.pkl"
if args.resume is not None:
    # --resume alone: this run's own model; --resume X: ppo_v21i_X
    src = args.resume or NAME[len("v21i_"):]
    # A full run name ("v21e_only_rule_180k") continues that version's model
    # (same observation and actions); otherwise ppo_v21i_<src>.
    full = src if src[:2] in ("v1", "v2") else f"v21i_{src}"
    RESUME_MODEL, RESUME_NORM = f"ppo_{full}", f"vecnormalize_{full}.pkl"
    if not (os.path.exists(RESUME_MODEL + ".zip") and os.path.exists(RESUME_NORM)):
        parser.error(f"--resume: {RESUME_MODEL}.zip / {RESUME_NORM} not found")

# SIGTERM (kill, Slurm time limit) -> normal exit so finally/close() runs
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

# routes 60-600 m, with autopilot traffic and pedestrians
raw_env = CarlaEnv(min_route_length=60.0, traffic_vehicles=cfg["traffic"],
                   pedestrians=cfg["pedestrians"], no_rendering=args.no_render,
                   traffic_rules=cfg["rules"], stop_signs=not args.no_stop_signs,
                   obs_crossability=False, obs_accel=True,
                   step_penalty=False, approach_penalty=False,
                   crawl_penalty=False, creep_throttle=0.0,
                   control_from_route=True, light_wait_m=15.0,
                   follow_route_lanes=True, maneuver_to_entry=True,
                   target_speed_reward=True,
                   stop_zone_m=15.0, stop_free_m=15.0,
                   stop_target_slow_m=15.0, light_target_slow_m=15.0,
                   target_brake_profile=True,
                   overspeed_double=True,
    stop_target_linear=True, stop_sign_kmh=2.0, go_ramp=2.5,
    stop_bonus=5.0, stop_bonus_red_m=5.0, go_bonus=5.0,  # FIX (F7): bonuses 10 -> 5
    go_ramp_start_kmh=10.0, release_on_green=True,
    stop_wait_steps=0)
venv = DummyVecEnv([lambda: Monitor(raw_env)])
if args.resume is not None:
    # Resume keeps the saved normalizer exactly as it was: a v21g/v21i
    # checkpoint was trained with norm_reward=True, and flipping it
    # mid-training would rescale the reward the policy was trained on.
    env = VecNormalize.load(RESUME_NORM, venv)
    env.training, env.norm_reward = True, True
else:
    # FIX (proposal appendix 5): norm_reward=False for fresh runs. The fixed
    # reward is hand-scaled (dense terms ~<=1.25/step, terminals -50..+100),
    # so normalizing by the running return std only adds non-stationarity:
    # the effective weight of the +5/-50 terms drifts as return variance
    # changes over training (part of the run-to-run variation the README
    # notes). gamma must match PPO's: reward scaling is based on
    # discounted returns.
    env = VecNormalize(venv, norm_obs=True, norm_reward=False, gamma=GAMMA)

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
            learning_rate=1e-4,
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
