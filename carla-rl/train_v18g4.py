# v18g4 training = v18g3 with progress 3.0 per meter (was 1.5): moving pays
#   more relative to the -30 stuck, so standing still is no longer the safe
#   choice. v18g3 = v18g2 (gSDE every 2 steps) with smaller steering noise than
#   pedal noise (initial std 0.27 vs 0.44) and learning rate 2e-4 (v18g: 1e-4;
#   its KL stayed under target_kl). v18g = v18d (v17 + longitudinal acceleration, obs 79; no step,
#   approach or crawl cost; lane includes the junction path; SolidSolid-touch
#   cost kept: dropping it in v18e broke left turns)
#   without the built-in creep: action 0 = no pedal (> 0 throttle, < 0 brake),
#   with gSDE exploration: the noise stays the same for SDE_FREQ steps, so the
#   car gets sustained throttle and actually speeds up. With per-step noise
#   (Gaussian 6 Dec, Beta v18f) throttle and brake cancel and the car never
#   starts. No squash_output (it was on in the 6 Dec gSDE run that lost lanes).
#   python train_v18g4.py --mode only_rule --no-render 2>&1 | tee train_v18g4_only_rule.log
# Saves ppo_v18g4_<mode>.zip, vecnormalize_v18g4_<mode>.pkl, checkpoints/v18g4_<mode>/.
#   python train_v18g4.py --mode full_traffic --resume only_rule ...   (curriculum)
# v18 models can't resume from v17 ones (different observation).
import argparse
import os
import signal
import sys
import traceback
from collections import Counter

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from carla_env import CarlaEnv

REASONS = ("goal", "collision", "off_road", "wrong_road", "wrong_way", "red_light",
           "stop_sign", "stuck", "time_limit")
# "lane" includes the junction path cost (v17 logged it separately as "path").
REWARD_PARTS = ("progress", "speed", "illegal_crossing", "lane", "terminal")
MANEUVERS = ("LEFT", "RIGHT", "STRAIGHT")
# Diagnostic counts from the env (not reward): steps with an illegal_crossing
# penalty, split by which check fired; sensor_touch = the car stayed in its lane
DIAG = ("illegal_steps", "illegal_map", "illegal_sensor_touch",
        "illegal_sensor_change", "sensor_Solid", "sensor_SolidSolid")
# Discount per 10 Hz step. Town10 red lights last ~28-41 s (300-400 steps);
# 0.998 still keeps ~55% of what follows a 30 s wait, so waiting out a red
# pays off. Horizon ~500 steps, about an episode's length.
GAMMA = 0.998
SDE_FREQ = 2            # steps the exploration noise stays fixed (as v18g2; v18g: 4)
# gSDE's std multiplies the policy's latent features, so log_std_init means
# something else than for the plain Gaussian. Measured initial action std
# (256x256, obs 79): -3 -> 0.44, -2 -> 1.2 (the 6 Dec run: actions hit +-1,
# likely why it lost lanes), -1 -> 3.3. -3 matches the usual ~0.5.
SDE_LOG_STD_INIT = -3.0      # pedal column -> std 0.44
SDE_STEER_LOG_STD_INIT = -3.5  # steering column -> std 0.27 (measured; less lane drift)


class TerminationStatsCallback(BaseCallback):
    """Logs how many episodes ended for each reason during every rollout,
    how often each junction maneuver was passed or failed, and the average
    per-episode sum of each reward term."""

    def __init__(self):
        super().__init__()
        self.counts = Counter()
        self.parts = Counter()
        self.diag = Counter()
        self.junctions = Counter()        # this rollout
        self.junctions_total = Counter()  # whole run

    def _on_rollout_start(self):
        self.counts.clear()
        self.parts.clear()
        self.diag.clear()
        self.junctions.clear()

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            for maneuver, passed in info.get("maneuver_results", ()):
                self.junctions[(maneuver, passed)] += 1
                self.junctions_total[(maneuver, passed)] += 1
            if done:
                self.counts[info.get("termination_reason") or "unknown"] += 1
                for name, value in (info.get("reward_parts") or {}).items():
                    self.parts[name] += value
                for name, value in (info.get("diagnostics") or {}).items():
                    self.diag[name] += value
        return True

    def _on_rollout_end(self):
        for reason in REASONS:
            self.logger.record(f"episodes/{reason}", self.counts[reason])
        episodes = sum(self.counts.values())
        if episodes:
            for name in REWARD_PARTS:
                self.logger.record(f"reward_parts/{name}",
                                   round(self.parts[name] / episodes, 1))
            # Per-episode averages
            for name in DIAG:
                self.logger.record(f"diag/{name}", round(self.diag[name] / episodes, 1))
        for m in MANEUVERS:
            ok, fail = self.junctions[(m, True)], self.junctions[(m, False)]
            self.logger.record(f"junctions/{m}", f"{ok}/{ok + fail}")
            ok_t, fail_t = self.junctions_total[(m, True)], self.junctions_total[(m, False)]
            rate = ok_t / (ok_t + fail_t) if ok_t + fail_t else 0.0
            self.logger.record(f"junctions_total/{m}_pass_rate", round(rate, 3))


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
                    help="no_rule | only_rule | full_traffic; outputs are named v18g4_<mode>")
parser.add_argument("--steps", type=int, default=200_000, help="timesteps to train in this run")
parser.add_argument("--no-render", action="store_true",
                    help="CARLA draws nothing: faster, but no Live View")
parser.add_argument("--tag", default="",
                    help="extra name suffix so a run doesn't overwrite another (e.g. 1m -> v18g4_only_rule_1m)")
parser.add_argument("--no-stop-signs", action="store_true",
                    help="stop signs observed but not enforced (outputs get a _nostop suffix)")
parser.add_argument("--seed", type=int, default=None,
                    help="fix PPO/route randomness (same seed = same start for two versions)")
parser.add_argument("--resume", nargs="?", const="", default=None, metavar="MODE",
                    help="continue from a saved v18 model: this mode's, or another's "
                         "(e.g. --mode full_traffic --resume only_rule)")
args = parser.parse_args()
cfg = MODES[args.mode]
NAME = (f"v18g4_{args.mode}" + ("_nostop" if args.no_stop_signs else "")
        + (f"_{args.tag}" if args.tag else ""))
MODEL_FILE, NORM_FILE = f"ppo_{NAME}", f"vecnormalize_{NAME}.pkl"
if args.resume is not None:
    # --resume alone: this run's own model; --resume X: ppo_v18g4_X
    src = args.resume or NAME[len("v18g4_"):]
    RESUME_MODEL, RESUME_NORM = f"ppo_v18g4_{src}", f"vecnormalize_v18g4_{src}.pkl"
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
                   progress_reward=3.0)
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
            learning_rate=2e-4,
            target_kl=0.03,
            gamma=GAMMA,
            # gSDE: state-dependent noise, resampled every SDE_FREQ steps (0.2 s).
            use_sde=True,
            sde_sample_freq=SDE_FREQ,
            # 256x256 (default 64x64) so the policy can act differently per maneuver
            policy_kwargs=dict(log_std_init=SDE_LOG_STD_INIT, net_arch=[256, 256]),
            # Small MLP policy: CPU is faster than GPU here
            device="cpu",
            seed=args.seed,
        )

    if args.resume is None:
        # log_std is (latent features, actions); column 0 = steering.
        with torch.no_grad():
            model.policy.log_std[:, 0] = SDE_STEER_LOG_STD_INIT
        model.policy.reset_noise()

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
