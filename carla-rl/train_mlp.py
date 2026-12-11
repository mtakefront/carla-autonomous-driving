"""PPO training of the MLP policy, written from scratch in PyTorch (no RL library).

Policy: separate 256x256 Tanh actor and critic MLPs over the 79-value observation; the
actor outputs a Gaussian over [steering, pedal] with a learned per-action std. PPO: clipped
surrogate and clipped value loss, GAE, minibatch epochs with a KL early stop, entropy bonus,
gradient clipping, Adam with a linear learning-rate decay. Observations are normalized with a
running mean/std (rewards are not: the reward is hand-scaled). The rollout buffer stores the
UNCLIPPED sampled action, the one its log-prob belongs to; only the env gets the clipped copy.
train_lstm.py and train_stacked.py reuse this file's PPO pieces, statistics and checkpoints.

Usage (a CARLA server with the hero car must be running: see carla/start_train_cpu_keep.sh):
    python -u train_mlp.py --mode only_rule --steps 500000 --no-render
    python -u train_mlp.py --mode only_rule --steps 300000 --no-render --resume <checkpoint.pt>
Outputs, named <name> = <mode>_mlp[_nostop][_noise][_imperfect][_tag] (full_traffic: "traffic"):
    <name>.jsonl     one line per 2048-step update: episode outcomes, reward terms, PPO stats
                     and last25k/ success rates
    stdout           the same tables, plus one [fail] line per failed episode
    checkpoints/<name>/<name>_<step>.pt    every 10k steps
    <name>_<start>k-<end>k.pt               at the end, also when stopped (Ctrl+C, SIGTERM)
"""
import argparse
import json
import math
import os
import random
import signal
import sys
import traceback
from collections import Counter, deque

import numpy as np
import torch
import torch.nn as nn
import carla_env

# Observation noise (carla_env NOISE_*: small sensor errors + momentary misdetections such as
# a red light not seen for 1-3 steps). Only the observation is noisy; reward and rules are not.
# True: the run trains with it and its files get the _noise suffix (e.g. traffic_mlp_noise).
OBS_NOISE = False
# Imperfect traffic (carla_env IMP_*: other cars sometimes run a red light, drive above the
# limit or change lanes; some pedestrians cross anywhere or run). Only matters with traffic.
# True: the run trains with it and its files get the _imperfect suffix.
IMPERFECT_TRAFFIC = False

REASONS = ("goal", "collision", "off_road", "wrong_road", "wrong_way", "red_light",
           "stop_sign", "stuck", "time_limit")
# Reward terms logged per episode ("lane" includes the junction path cost).
REWARD_PARTS = ("target_speed", "stop_bonus", "go_bonus", "illegal_crossing", "lane",
                "stand_far", "ttc", "close_gap", "comfort", "terminal")
MANEUVERS = ("LEFT", "RIGHT", "STRAIGHT")
# Diagnostic counts from the env (not reward): steps with an illegal_crossing
# penalty, split by which check fired; sensor_touch = the car stayed in its lane
DIAG = ("red_line_steps", "illegal_steps", "illegal_map", "illegal_sensor_touch",
        "illegal_sensor_change", "sensor_Solid", "sensor_SolidSolid",
        "red_stops", "red_stops_in_junction",
        "coll_vehicle", "coll_walker", "coll_static", "coll_front", "coll_rear", "coll_side",
        "noise_light_miss", "noise_red_yellow_swap", "noise_front_miss", "noise_side_miss",
        "noise_line_flip", "noise_lane_count")
# Discount per 10 Hz step. Town10 red lights last ~28-41 s (300-400 steps);
# 0.998 still keeps ~55% of what follows a 30 s wait, so waiting out a red
# pays off. Horizon ~500 steps, about an episode's length.
GAMMA = 0.998
# last25k/ in every table covers the rollouts of the last WINDOW_STEPS steps.
WINDOW_STEPS = 25_000
INIT_PEDAL_MEAN = 0.4  # initial policy mean of the pedal action (bias of action_net)
INIT_PEDAL_STD = 0.35  # initial pedal exploration std
INIT_STEER_STD = 0.35  # initial steering exploration std
GAE_LAMBDA = 0.95      # how far back a reward is credited (~2 s)
# PPO hyperparameters
N_STEPS = 2048         # steps per update, so each one sees ~10 turns
N_EPOCHS = 4           # epochs over each rollout (more = more fitting to one batch); --epochs
BATCH_SIZE = 128       # 16 minibatches per epoch
LEARNING_RATE = 1e-4
LR_MIN_FRAC = 0.1      # linear LR decay floor (fraction of LEARNING_RATE)
CLIP_RANGE = 0.2
CLIP_RANGE_VF = 0.2
ENT_COEF = 0.01        # entropy bonus: keeps exploring instead of collapsing on one habit
VF_COEF = 0.5
MAX_GRAD_NORM = 0.5
TARGET_KL = 0.03       # stop a rollout's epochs once approx KL passes 1.5x this
NET_ARCH = (256, 256)  # separate actor and critic MLPs, Tanh activations
CHECKPOINT_FREQ = 10_000


def run_name(mode, model, tag="", nostop=False, noise=False, imperfect=False):
    """Output name of a run: <mode>_<model>[_nostop][_noise][_imperfect][_tag], mode
    full_traffic -> traffic.
    The trainers and evaluate.py use it, so a model is found under the name it was trained as."""
    return (("traffic" if mode == "full_traffic" else mode) + f"_{model}" + ("_nostop" if nostop else "")
            + ("_noise" if noise else "") + ("_imperfect" if imperfect else "")
            + (f"_{tag}" if tag else ""))


# ----------------------------------------------------------------------
# Observation normalizer
# ----------------------------------------------------------------------
class RunningMeanStd:
    """Running mean/variance of the observations (Welford, parallel form); saved in every
    checkpoint. Rewards are not normalized: the reward is hand-scaled."""

    def __init__(self, shape, epsilon=1e-4, clip=10.0):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon
        self.clip = clip

    def update(self, x):
        """Adds a batch of observations (rows of x) to the running mean and variance."""
        x = np.asarray(x, dtype=np.float64)
        batch_mean = x.mean(axis=0)
        batch_var = x.var(axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        self.mean += delta * batch_count / tot
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta ** 2 * self.count * batch_count / tot
        self.var = m2 / tot
        self.count = tot

    def normalize(self, x):
        """(x - mean) / std, clipped to +-clip, as float32."""
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8),
                       -self.clip, self.clip).astype(np.float32)

    def state_dict(self):
        """Mean, variance and count, as stored in checkpoints."""
        return {"mean": self.mean, "var": self.var, "count": self.count}


def _mlp(sizes, activation=nn.Tanh):
    """Sequential MLP over `sizes` with `activation` between layers (none after the last)."""
    layers = []
    for j in range(len(sizes) - 1):
        act = activation if j < len(sizes) - 2 else nn.Identity
        layers += [nn.Linear(sizes[j], sizes[j + 1]), act()]
    return nn.Sequential(*layers)


def _layer_init(layer, std, bias=0.0):
    """Orthogonal weights with gain `std` and a constant bias (the usual PPO initialisation)."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


# ----------------------------------------------------------------------
# Hand-built PPO: Gaussian actor-critic, separate actor/critic MLPs
# ----------------------------------------------------------------------
class ActorCritic(nn.Module):
    """Actor and critic are separate [256, 256] Tanh MLPs over the 79-dim observation;
    the actor outputs a 2-dim Gaussian mean (steer, pedal) with a learned per-action
    log-std. Action 0 = steering, action 1 = pedal (>0 throttle, <0 brake)."""

    def __init__(self, obs_dim, act_dim=2):
        super().__init__()
        self.actor = _mlp([obs_dim, *NET_ARCH])
        self.critic = _mlp([obs_dim, *NET_ARCH])
        self.action_mean = _layer_init(nn.Linear(NET_ARCH[-1], act_dim), 0.01)
        self.value_head = _layer_init(nn.Linear(NET_ARCH[-1], 1), 1.0)
        # Starting point only: steer mean 0 / pedal mean +0.4 (the car moves off from
        # the first step), std 0.35 each; PPO then learns mean and std freely.
        with torch.no_grad():
            self.action_mean.bias[0] = 0.0
            self.action_mean.bias[1] = INIT_PEDAL_MEAN
        self.log_std = nn.Parameter(torch.tensor(
            [math.log(INIT_STEER_STD), math.log(INIT_PEDAL_STD)],
            dtype=torch.float32))

    def _dist(self, obs):
        """Gaussian action distribution for a batch of observations."""
        mean = self.action_mean(self.actor(obs))
        std = self.log_std.exp().expand_as(mean)
        return torch.distributions.Normal(mean, std)

    def act(self, obs):
        """Sample one action; returns (action, log_prob, value), all detached."""
        with torch.no_grad():
            dist = self._dist(obs)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(-1)
            value = self.value_head(self.critic(obs)).squeeze(-1)
        return action, log_prob, value

    def value(self, obs):
        """Critic value of observations (no gradient)."""
        with torch.no_grad():
            return self.value_head(self.critic(obs)).squeeze(-1)

    def evaluate(self, obs, action):
        """Log-prob, entropy and value of given (obs, action) pairs."""
        dist = self._dist(obs)
        return (dist.log_prob(action).sum(-1), dist.entropy().sum(-1),
                self.value_head(self.critic(obs)).squeeze(-1))


# ----------------------------------------------------------------------
# Rollout buffer + GAE
# ----------------------------------------------------------------------
class RolloutBuffer:
    def __init__(self, n_steps, obs_dim, act_dim=2):
        self.obs = np.zeros((n_steps, obs_dim), dtype=np.float32)
        self.actions = np.zeros((n_steps, act_dim), dtype=np.float32)
        self.log_probs = np.zeros(n_steps, dtype=np.float32)
        self.rewards = np.zeros(n_steps, dtype=np.float32)
        self.values = np.zeros(n_steps, dtype=np.float32)
        self.terminated = np.zeros(n_steps, dtype=bool)
        self.ptr = 0

    def add(self, obs, action, log_prob, reward, value, terminated):
        """Stores one step: observation, sampled (unclipped) action, its log-prob, reward,
        value estimate and whether the episode terminated here.
        """
        i = self.ptr
        self.obs[i] = obs
        self.actions[i] = action
        self.log_probs[i] = log_prob
        self.rewards[i] = reward
        self.values[i] = value
        self.terminated[i] = terminated
        self.ptr += 1

    def compute_gae(self, last_value, gamma=GAMMA, lam=GAE_LAMBDA):
        """Advantages and returns. `last_value` is the bootstrap value of
        the final observation (0 if the rollout ended in a termination)."""
        n = self.ptr
        adv = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        next_value = float(last_value)
        for t in reversed(range(n)):
            nonterminal = 0.0 if self.terminated[t] else 1.0
            delta = (self.rewards[t] + gamma * next_value * nonterminal
                     - self.values[t])
            last_gae = delta + gamma * lam * nonterminal * last_gae
            adv[t] = last_gae
            next_value = self.values[t]
        returns = adv + self.values[:n]
        return adv, returns


def ppo_update(policy, optimizer, buf, adv, returns, n_epochs=N_EPOCHS):
    """Clipped-surrogate PPO update over the rollout. Returns a dict of
    mean losses / KL / clip fraction for logging."""
    n = buf.ptr
    obs = torch.as_tensor(buf.obs[:n])
    actions = torch.as_tensor(buf.actions[:n])
    old_log_probs = torch.as_tensor(buf.log_probs[:n])
    old_values = torch.as_tensor(buf.values[:n])
    adv_t = torch.as_tensor(adv, dtype=torch.float32)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)  # normalize advantages
    ret_t = torch.as_tensor(returns, dtype=torch.float32)

    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
             "approx_kl": 0.0, "clip_frac": 0.0, "epochs": 0}
    batches = 0
    for _ in range(n_epochs):
        idx = np.random.permutation(n)
        for start in range(0, n, BATCH_SIZE):
            mb = idx[start:start + BATCH_SIZE]
            log_prob, entropy, value = policy.evaluate(obs[mb], actions[mb])
            log_ratio = log_prob - old_log_probs[mb]
            ratio = log_ratio.exp()
            surr1 = ratio * adv_t[mb]
            surr2 = torch.clamp(ratio, 1 - CLIP_RANGE, 1 + CLIP_RANGE) * adv_t[mb]
            policy_loss = -torch.min(surr1, surr2).mean()
            # Clipped value loss (same clip range as the policy).
            v_clipped = old_values[mb] + torch.clamp(
                value - old_values[mb], -CLIP_RANGE_VF, CLIP_RANGE_VF)
            value_loss = 0.5 * torch.max(
                (value - ret_t[mb]) ** 2, (v_clipped - ret_t[mb]) ** 2).mean()
            loss = policy_loss + VF_COEF * value_loss - ENT_COEF * entropy.mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            with torch.no_grad():
                approx_kl = (old_log_probs[mb] - log_prob).mean().item()
                clip_frac = ((ratio - 1.0).abs() > CLIP_RANGE).float().mean().item()
            stats["policy_loss"] += policy_loss.item()
            stats["value_loss"] += value_loss.item()
            stats["entropy"] += entropy.mean().item()
            stats["approx_kl"] = approx_kl
            stats["clip_frac"] += clip_frac
            batches += 1
        stats["epochs"] += 1
        if stats["approx_kl"] > 1.5 * TARGET_KL:
            break  # KL too high: stop this rollout's epochs
    for k in ("policy_loss", "value_loss", "entropy", "clip_frac"):
        stats[k] /= max(batches, 1)
    return stats


# ----------------------------------------------------------------------
# Per-rollout statistics
# ----------------------------------------------------------------------
class StatsTracker:
    """Per table (one rollout, i.e. since the previous table): episodes/ =
    how many episodes ended for each reason, junctions/ = maneuvers passed /
    tried, reward_parts/ and diag/ = per-episode averages. last25k/ = the
    rollouts of the last WINDOW_STEPS steps: steps covered, episodes, share
    of episodes per ending (%) and junction pass rates (%)."""

    def __init__(self):
        self.rollout = Counter()
        self.window = deque()  # (timesteps at rollout end, this rollout's Counter)
        self.ep_rews, self.ep_lens = [], []

    def on_step(self, info, done, ep_rew, ep_len):
        """Counts one env step: junction results, and at an episode's end its ending, reward
        parts, diagnostics, return and length.
        """
        r = self.rollout
        for maneuver, passed in info.get("maneuver_results", ()):
            r[("junction", maneuver, passed)] += 1
        if done:
            r[("end", info.get("termination_reason") or "unknown")] += 1
            for name, value in (info.get("reward_parts") or {}).items():
                r[("part", name)] += value
            for name, value in (info.get("diagnostics") or {}).items():
                r[("diag", name)] += value
            self.ep_rews.append(ep_rew)
            self.ep_lens.append(ep_len)

    def on_rollout_end(self, total_steps):
        """The table of one rollout (see the class docstring); starts the next rollout's counts."""
        r = self.rollout
        out = {}
        # This rollout: endings, mean reward terms and diagnostics per episode, junction results.
        for reason in REASONS:
            out[f"episodes/{reason}"] = r[("end", reason)]
        episodes = sum(v for k, v in r.items() if k[0] == "end")
        if episodes:
            for name in REWARD_PARTS:
                out[f"reward_parts/{name}"] = round(r[("part", name)] / episodes, 1)
            for name in DIAG:
                out[f"diag/{name}"] = round(r[("diag", name)] / episodes, 1)
        for m in MANEUVERS:
            ok, fail = r[("junction", m, True)], r[("junction", m, False)]
            out[f"junctions/{m}"] = f"{ok}/{ok + fail}"

        # The last WINDOW_STEPS steps: shares of episodes per ending, junction pass rates.
        self.window.append((total_steps, r))
        while self.window and self.window[0][0] <= total_steps - WINDOW_STEPS:
            self.window.popleft()
        w = Counter()
        for _, c in self.window:
            w.update(c)
        n = sum(v for k, v in w.items() if k[0] == "end")
        out["last25k/steps"] = len(self.window) * N_STEPS
        out["last25k/episodes"] = n
        for reason in REASONS:
            out[f"last25k/{reason}_pct"] = round(100 * w[("end", reason)] / n, 1) if n else 0.0
        for m in MANEUVERS:
            ok, fail = w[("junction", m, True)], w[("junction", m, False)]
            out[f"last25k/{m}_pass_pct"] = round(100 * ok / (ok + fail), 1) if ok + fail else 0.0
        # Where the car comes to rest at red/yellow: mean distance to the line (m)
        stops = w[("diag", "red_stops")]
        out["last25k/red_stops"] = stops
        out["last25k/red_stop_dist_m"] = (
            round(w[("diag", "red_stop_dist_sum")] / stops, 1) if stops else 0.0)
        if self.ep_rews:
            out["rollout/ep_rew_mean"] = round(float(np.mean(self.ep_rews)), 1)
            out["rollout/ep_len_mean"] = round(float(np.mean(self.ep_lens)), 1)
        self.rollout = Counter()
        self.ep_rews, self.ep_lens = [], []
        return out

    @staticmethod
    def print_table(out):
        """Prints a stats table to stdout (the training log)."""
        print("---- rollout stats ----", flush=True)
        for k, v in out.items():
            print(f"  {k:28s} {v}", flush=True)


def save_checkpoint(policy, optimizer, normalizer, total_steps, path, name, extra=None):
    """Plain torch checkpoint: model, optimizer, obs normalizer and step count (loaded back
    by --resume and by evaluate.load_policy)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)  # the final model has no dir part
    payload = {
        "model": policy.state_dict(),
        "optimizer": optimizer.state_dict(),
        "obs_rms": normalizer.state_dict(),
        "total_timesteps": total_steps,
        "name": name,
        "format": "torch-state-dict",
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


# ----------------------------------------------------------------------
# What every trainer shares around its own rollout loop
# ----------------------------------------------------------------------
def make_parser(model):
    """Command-line options of the trainers (train_lstm.py adds --seq-len)."""
    parser = argparse.ArgumentParser(description=f"PPO training of the {model} policy in CARLA.")
    parser.add_argument("--mode", required=True, choices=sorted(carla_env.MODES),
                        help=f"no_rule | only_rule | full_traffic; outputs are named <mode>_{model}"
                             f" (full_traffic: traffic_{model})")
    parser.add_argument("--steps", type=int, default=200_000, help="timesteps to train in this run")
    parser.add_argument("--no-render", action="store_true",
                        help="CARLA draws nothing: faster, but no Live View")
    parser.add_argument("--resume", default=None,
                        help="continue from this .pt checkpoint (model, optimizer, obs normalizer, "
                             "step count) for --steps more steps")
    parser.add_argument("--lr-total", type=int, default=None,
                        help="with --resume: the total steps of the LR schedule (default: the "
                             "checkpoint's step, so the LR stays at its floor)")
    parser.add_argument("--tag", default="",
                        help=f"extra name suffix so a run doesn't overwrite another "
                             f"(e.g. 1m -> only_rule_{model}_1m)")
    parser.add_argument("--no-stop-signs", action="store_true",
                        help="stop signs observed but not enforced (outputs get a _nostop suffix)")
    parser.add_argument("--seed", type=int, default=None,
                        help="fix PPO/route randomness (same seed = same start)")
    parser.add_argument("--epochs", type=int, default=N_EPOCHS,
                        help="PPO epochs per rollout (lower = less fitting to each rollout batch)")
    return parser


class TrainingRun:
    """Everything a trainer does around its own rollout loop: the output name, seeds, SIGTERM
    handling, the environment, the .jsonl log, --resume, the learning-rate decay, the table
    after every update, the checkpoints and the final save. Used as

        run = TrainingRun(args, "mlp", OBS_NOISE, IMPERFECT_TRAFFIC)
        ...build policy, optimizer and normalizer for run.env...
        obs = run.begin(policy, optimizer, normalizer)
        with run:                      # the final model is saved even when stopped
            while run.total_steps < run.end_steps:
                ...one rollout, run.total_steps += 1 per env step...
                run.end_update(ppo_stats)
    """

    def __init__(self, args, model, obs_noise, imperfect_traffic=False):
        # One thread: the networks are small, and extra threads only compete with CARLA
        # for the job's few CPUs.
        torch.set_num_threads(1)
        carla_env.OBS_NOISE = obs_noise
        carla_env.IMPERFECT_TRAFFIC = imperfect_traffic
        self.args = args
        self.name = run_name(args.mode, model, tag=args.tag, nostop=args.no_stop_signs,
                             noise=obs_noise, imperfect=imperfect_traffic)
        if args.seed is not None:
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
        # SIGTERM (kill, Slurm time limit) -> normal exit, so the final save and close() run
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        self.env = carla_env.make_env(args.mode, no_render=args.no_render,
                                      stop_signs=not args.no_stop_signs)
        self.total_steps = 0

    def begin(self, policy, optimizer, normalizer):
        """Opens the log, resets the env (with --seed) and loads the --resume checkpoint into
        policy, optimizer and normalizer. Returns the first observation."""
        self.policy, self.optimizer, self.normalizer = policy, optimizer, normalizer
        self.stats = StatsTracker()
        self.log_f = open(f"{self.name}.jsonl", "a")
        policy.train()
        obs, _ = self.env.reset(seed=self.args.seed)
        self.lr_total = self.args.steps
        if self.args.resume:
            ck = torch.load(self.args.resume, map_location="cpu", weights_only=False)
            policy.load_state_dict(ck["model"])
            optimizer.load_state_dict(ck["optimizer"])
            normalizer.mean, normalizer.var, normalizer.count = (
                ck["obs_rms"]["mean"], ck["obs_rms"]["var"], ck["obs_rms"]["count"])
            self.total_steps = int(ck["total_timesteps"])
            self.lr_total = self.args.lr_total or self.total_steps
            print(f"Resuming {self.args.resume} at {self.total_steps} timesteps", flush=True)
        self.start_steps = self.total_steps
        self.end_steps = self.total_steps + self.args.steps
        return obs

    def end_update(self, ppo_stats):
        """After a PPO update: decay the LR, print and log the stats table, and save a
        checkpoint every CHECKPOINT_FREQ steps."""
        # Linear LR decay to LR_MIN_FRAC * LEARNING_RATE over the run (with --resume: over
        # --lr-total), so late updates cannot wreck a good policy.
        lr_frac = max(LR_MIN_FRAC, 1.0 - self.total_steps / self.lr_total)
        for g in self.optimizer.param_groups:
            g["lr"] = LEARNING_RATE * lr_frac
        table = self.stats.on_rollout_end(self.total_steps)
        table.update({f"ppo/{k}": (round(v, 4) if isinstance(v, float) else v)
                      for k, v in ppo_stats.items()})
        table["ppo/lr"] = round(LEARNING_RATE * lr_frac, 6)
        table["total_timesteps"] = self.total_steps
        StatsTracker.print_table(table)
        self.log_f.write(json.dumps(table) + "\n")
        self.log_f.flush()
        # Rollouts are N_STEPS long, so save when a CHECKPOINT_FREQ multiple was crossed.
        if (self.total_steps // CHECKPOINT_FREQ > (self.total_steps - N_STEPS) // CHECKPOINT_FREQ
                or self.total_steps >= self.end_steps):
            ckpt = f"./checkpoints/{self.name}/{self.name}_{self.total_steps}.pt"
            save_checkpoint(self.policy, self.optimizer, self.normalizer, self.total_steps, ckpt, self.name)
            print(f"checkpoint saved: {ckpt}", flush=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        """Saves <name>_<start>k-<end>k.pt, also when stopped early (Ctrl+C, Slurm time
        limit, an error: then the cause is printed first), and closes the log and the env."""
        if exc_type is not None:
            traceback.print_exception(exc_type, exc, tb)  # now: the cleanup can take a while
            sys.stdout.flush()
        model_file = f"{self.name}_{self.start_steps // 1000}k-{int(round(self.total_steps / 1000))}k.pt"
        save_checkpoint(self.policy, self.optimizer, self.normalizer, self.total_steps, model_file, self.name)
        status = "completed" if exc_type is None else "stopped early, saved"
        print(f"Training {status}: {model_file}", flush=True)
        self.log_f.close()
        self.env.close()
        return False  # re-raise the exception, if any


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
def main():
    """Trains the MLP policy (see the module docstring for options and outputs)."""
    args = make_parser("mlp").parse_args()
    run = TrainingRun(args, "mlp", OBS_NOISE, IMPERFECT_TRAFFIC)
    env = run.env
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    print(f"obs_dim={obs_dim} act_dim={act_dim} mode={args.mode} steps={args.steps}", flush=True)

    policy = ActorCritic(obs_dim, act_dim)
    optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)
    normalizer = RunningMeanStd((obs_dim,))
    obs = run.begin(policy, optimizer, normalizer)
    with run:
        while run.total_steps < run.end_steps:
            buf = RolloutBuffer(N_STEPS, obs_dim, act_dim)
            ep_rew, ep_len = 0.0, 0
            for _ in range(N_STEPS):
                normalizer.update(obs[None, :])
                obs_n = normalizer.normalize(obs)
                action, log_prob, value = policy.act(torch.as_tensor(obs_n))
                act = np.clip(action.numpy(), -1.0, 1.0)
                next_obs, reward, terminated, truncated, info = env.step(act)
                done = terminated or truncated
                buf.add(obs_n, action.numpy(), log_prob.item(), reward, value.item(), terminated)  # unclipped action (its log-prob's)
                run.stats.on_step(info, done, ep_rew + reward, ep_len + 1)
                ep_rew += reward
                ep_len += 1
                run.total_steps += 1
                if done:
                    obs, _ = env.reset()
                    ep_rew, ep_len = 0.0, 0
                else:
                    obs = next_obs
                if run.total_steps >= run.end_steps:
                    break
            # Bootstrap value of the last observation (0 if it terminated).
            last_value = 0.0 if (done and terminated) else policy.value(
                torch.as_tensor(normalizer.normalize(obs))).item()
            adv, returns = buf.compute_gae(last_value)
            run.end_update(ppo_update(policy, optimizer, buf, adv, returns, n_epochs=args.epochs))


if __name__ == "__main__":
    main()
