# v24b_arnav = Arnav's hand-built PyTorch PPO (train_v22.py, unchanged) on the v24b environment
# (v24 observations, yellow 3 s / red 23 s, v21k reward). Outputs ppo_v24b_arnav_<mode>.pt,
# checkpoints/v24b_arnav_<mode>/, train_v24b_arnav_<mode>.jsonl. Known issues of this trainer kept as is
# (e.g. checkpoint every 10k steps never fires with 2048-step rollouts until 640k; the final model is saved).
# v22 = v21i + Arnav Karnik's changes (branch arnav, commits 668797c + d8c5763),
#   taken as they are: the reward fixes F1-F6, F8-F10 in carla_env.py (switched
#   on here with reward_fixes=True; off = v21i reward for older versions),
#   stop/go bonuses 5 (F7), rule violation -25, standstill penalty on, and the
#   hand-built PyTorch PPO below (no Stable Baselines, fresh runs only, no
#   reward normalization). Arnav's notes from here on call this "v21i-fixed".
#   python train_v22.py --mode only_rule --no-render 2>&1 | tee train_v22_only_rule.log
# v21i-fixed, SB3-free edition (this copy): v21i + the reward fixes from the
#   CARLA reward evaluation (see README.md in this folder and the FIX comments
#   in carla_env.py), with the training loop rewritten as hand-built PPO in
#   pure PyTorch. Two hard constraints, both enforced in this file:
#   - NO Stable Baselines anywhere: no stable_baselines3 import, no PPO /
#     Monitor / DummyVecEnv / VecNormalize from SB3. The PPO below (MLP
#     actor-critic, clipped surrogate, GAE, minibatch epochs, entropy bonus,
#     value loss, gradient clipping, Adam) is written out in this file.
#   - NO pretrained models: training ALWAYS starts from fresh random
#     initialization. There is no --resume flag, no checkpoint loading, no
#     PPO.load / VecNormalize.load, and nothing in this script reads the
#     repo's ppo_v17 / ppo_v21*.zip or *.pkl files. Saving is fine (plain
#     torch state_dict checkpoints of this run's own model), but loading a
#     checkpoint to continue training does not exist as a feature.
#   Changes vs the SB3 version (same CLI otherwise, same env construction,
#   same seeds, same hyperparameters where they exist):
#   - stop/go bonuses 10 -> 5 each (F7); stop_bonus_red_m unchanged.
#   - fresh running-mean-std observation normalizer, initialized fresh every
#     run (replaces VecNormalize); reward normalization OFF -- the fixed
#     reward is hand-scaled, so normalizing by the running return std only
#     adds non-stationarity (proposal appendix 5).
#   - REWARD_PARTS logs the new stand_far / ttc / close_gap / comfort terms.
#   - saves ppo_v21i_<mode>.pt (torch state_dict) + checkpoints/<name>/
#     ppo_<name>_<steps>.pt, and a train_<name>.jsonl log (one record per
#     rollout). No .zip, no vecnormalize .pkl.
#   - (v22: outputs are named v24b_arnav_<mode>, so no --tag is needed.)
#   Requires the fixed carla_env.py in this same directory, plus torch
#   (CPU is fine: pip install torch --index-url
#   https://download.pytorch.org/whl/cpu).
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
#   Fresh runs only -- there is no resume from earlier versions.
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
#   runs only.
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
#   the starting point of the learned policy; PPO updates mean and std freely.
#   Symmetric start (6 Dec) never moved.
#   v18d = v18c (v17 + longitudinal acceleration, obs 79, no step and
#   no approach cost) without the low-speed (crawl) cost. reward_parts/speed
#   is then the overspeed penalty only; stuck detection is unchanged.
# Saves ppo_v22_<mode>.pt and checkpoints/v22_<mode>/, plus train_v22_<mode>.jsonl.
import argparse
import json
import math
import os
import random
import signal
import sys
import time
import traceback
from collections import Counter, deque

import numpy as np
import torch
import torch.nn as nn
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
GAE_LAMBDA = 0.95      # how far back a reward is credited (~2 s)
# PPO hyperparameters (same values as the SB3 version).
N_STEPS = 2048         # steps per update, so each one sees ~10 turns
N_EPOCHS = 10
BATCH_SIZE = 128       # 16 minibatches per epoch
LEARNING_RATE = 1e-4
CLIP_RANGE = 0.2
CLIP_RANGE_VF = 0.2
ENT_COEF = 0.0
VF_COEF = 0.5
MAX_GRAD_NORM = 0.5
TARGET_KL = 0.03       # stop a rollout's epochs once approx KL passes 1.5x this
NET_ARCH = (256, 256)  # separate actor and critic MLPs, Tanh activations
CHECKPOINT_FREQ = 10_000


# ----------------------------------------------------------------------
# Observation normalizer (replaces SB3 VecNormalize; fresh every run)
# ----------------------------------------------------------------------
class RunningMeanStd:
    """Running mean/variance (Welford, parallel form). Initialized fresh on
    every run -- nothing is loaded from disk. Rewards are NOT normalized:
    the fixed reward is hand-scaled (proposal appendix 5)."""

    def __init__(self, shape, epsilon=1e-4, clip=10.0):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon
        self.clip = clip

    def update(self, x):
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
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8),
                       -self.clip, self.clip).astype(np.float32)

    def state_dict(self):
        return {"mean": self.mean, "var": self.var, "count": self.count}


def _mlp(sizes, activation=nn.Tanh):
    layers = []
    for j in range(len(sizes) - 1):
        act = activation if j < len(sizes) - 2 else nn.Identity
        layers += [nn.Linear(sizes[j], sizes[j + 1]), act()]
    return nn.Sequential(*layers)


def _layer_init(layer, std, bias=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


# ----------------------------------------------------------------------
# Hand-built PPO: Gaussian actor-critic, separate actor/critic MLPs
# ----------------------------------------------------------------------
class ActorCritic(nn.Module):
    """MlpPolicy equivalent, written out: actor and critic are separate
    [256, 256] Tanh MLPs over the 79-dim observation; the actor outputs a
    2-dim Gaussian mean (steer, pedal) with a learned per-action log-std.
    Action 0 = steering, action 1 = pedal (>0 throttle, <0 brake)."""

    def __init__(self, obs_dim, act_dim=2):
        super().__init__()
        self.actor = _mlp([obs_dim, *NET_ARCH])
        self.critic = _mlp([obs_dim, *NET_ARCH])
        self.action_mean = _layer_init(nn.Linear(NET_ARCH[-1], act_dim), 0.01)
        self.value_head = _layer_init(nn.Linear(NET_ARCH[-1], 1), 1.0)
        # Starting point only: steer mean 0 / pedal mean +0.4, std 0.35 each.
        # (SB3 did the same by setting action_net.bias and log_std.)
        with torch.no_grad():
            self.action_mean.bias[0] = 0.0
            self.action_mean.bias[1] = INIT_PEDAL_MEAN
        self.log_std = nn.Parameter(torch.tensor(
            [math.log(INIT_STEER_STD), math.log(INIT_PEDAL_STD)],
            dtype=torch.float32))

    def _dist(self, obs):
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


def ppo_update(policy, optimizer, buf, adv, returns):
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
    for _ in range(N_EPOCHS):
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
            break  # KL too high: stop this rollout's epochs (as SB3 target_kl)
    for k in ("policy_loss", "value_loss", "entropy", "clip_frac"):
        stats[k] /= max(batches, 1)
    return stats


# ----------------------------------------------------------------------
# Per-rollout statistics (same tables as the old SB3 callback)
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
        r = self.rollout
        out = {}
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
        """Same layout as SB3's logger (sections sorted, keys indented), so the
        SB3 log parsers and comparisons read this log too. Logging only."""
        rename = {"policy_loss": "policy_gradient_loss", "clip_frac": "clip_fraction", "epochs": "n_epochs"}
        groups = {}
        for k, v in out.items():
            if k == "total_timesteps":
                sec, name = "time", k
            elif "/" in k:
                sec, name = k.split("/", 1)
            else:
                sec, name = "misc", k
            if sec == "ppo":
                sec, name = "train", rename.get(name, name)
            groups.setdefault(sec, {})[name] = v

        def fmt(v):
            if isinstance(v, float):
                return f"{v:.3g}"
            return str(v)
        rows = []
        for sec in sorted(groups):
            rows.append((f"{sec}/", ""))
            for name in sorted(groups[sec]):
                rows.append((f"   {name}", fmt(groups[sec][name])))
        kw = max(len(k) for k, _ in rows)
        vw = max(max(len(v) for _, v in rows), 8)
        line = "-" * (kw + vw + 7)
        print(line, flush=True)
        for k, v in rows:
            print(f"| {k.ljust(kw)} | {v.ljust(vw)} |", flush=True)
        print(line, flush=True)


def save_checkpoint(policy, optimizer, normalizer, total_steps, path, name, extra=None):
    """Plain torch checkpoint of THIS run's own model + obs normalizer.
    Saving only -- nothing in this script loads a checkpoint back."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)  # final model in the run folder: dirname is empty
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
# Training
# ----------------------------------------------------------------------
def main():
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
                        help="no_rule | only_rule | full_traffic; outputs are named v24b_arnav_<mode>")
    parser.add_argument("--steps", type=int, default=200_000, help="timesteps to train in this run")
    parser.add_argument("--no-render", action="store_true",
                        help="CARLA draws nothing: faster, but no Live View")
    parser.add_argument("--tag", default="",
                        help="extra name suffix so a run doesn't overwrite another (e.g. 1m -> v22_only_rule_1m)")
    parser.add_argument("--no-stop-signs", action="store_true",
                        help="stop signs observed but not enforced (outputs get a _nostop suffix)")
    parser.add_argument("--seed", type=int, default=None,
                        help="fix PPO/route randomness (same seed = same start for two versions)")
    # NOTE: no --resume. Training always starts from fresh random weights;
    # pretrained models are not allowed, so no checkpoint is ever loaded.
    args = parser.parse_args()
    cfg = MODES[args.mode]
    NAME = (f"v24b_arnav_{args.mode}" + ("_nostop" if args.no_stop_signs else "")
            + (f"_{args.tag}" if args.tag else ""))
    MODEL_FILE = f"ppo_{NAME}.pt"
    LOG_FILE = f"train_{NAME}.jsonl"

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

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
    obs_dim = int(np.prod(raw_env.observation_space.shape))
    act_dim = int(np.prod(raw_env.action_space.shape))
    print(f"obs_dim={obs_dim} act_dim={act_dim} mode={args.mode} "
          f"total_steps={args.steps} (fresh run, no pretrained model)", flush=True)

    # Fresh policy + fresh obs normalizer. Nothing is loaded from disk.
    policy = ActorCritic(obs_dim, act_dim)
    optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)
    normalizer = RunningMeanStd((obs_dim,))
    stats = StatsTracker()
    log_f = open(LOG_FILE, "a")

    policy.train()
    obs, _ = raw_env.reset(seed=args.seed)
    total_steps = 0
    completed = False
    t_start, iterations = time.time(), 0
    try:
        while total_steps < args.steps:
            buf = RolloutBuffer(N_STEPS, obs_dim, act_dim)
            ep_rew, ep_len = 0.0, 0
            for _ in range(N_STEPS):
                normalizer.update(obs[None, :])
                obs_n = normalizer.normalize(obs)
                obs_t = torch.as_tensor(obs_n)
                action, log_prob, value = policy.act(obs_t)
                act = np.clip(action.numpy(), -1.0, 1.0)
                next_obs, reward, terminated, truncated, info = raw_env.step(act)
                done = terminated or truncated
                buf.add(obs_n, act, log_prob.item(), reward, value.item(), terminated)
                stats.on_step(info, done, ep_rew + reward, ep_len + 1)
                ep_rew += reward
                ep_len += 1
                total_steps += 1
                if done:
                    obs, _ = raw_env.reset()
                    ep_rew, ep_len = 0.0, 0
                else:
                    obs = next_obs
                if total_steps >= args.steps:
                    break
            # Bootstrap value of the last observation (0 if it terminated).
            last_value = 0.0 if (done and terminated) else policy.value(
                torch.as_tensor(normalizer.normalize(obs))).item()
            adv, returns = buf.compute_gae(last_value)
            upd = ppo_update(policy, optimizer, buf, adv, returns)
            table = stats.on_rollout_end(total_steps)
            table.update({f"ppo/{k}": (round(v, 4) if isinstance(v, float) else v)
                          for k, v in upd.items()})
            iterations += 1
            table["time/fps"] = int(total_steps / max(time.time() - t_start, 1e-6))
            table["time/iterations"] = iterations
            table["ppo/learning_rate"] = LEARNING_RATE
            table["ppo/std"] = round(float(policy.log_std.exp().mean().item()), 3)
            table["total_timesteps"] = total_steps
            StatsTracker.print_table(table)
            log_f.write(json.dumps(table) + "\n")
            log_f.flush()
            # every 10k steps: the first rollout end past each multiple of CHECKPOINT_FREQ
            # (total_steps % 10000 == 0 never happens with 2048-step rollouts before 640k)
            if total_steps // CHECKPOINT_FREQ > (total_steps - N_STEPS) // CHECKPOINT_FREQ or total_steps >= args.steps:
                ckpt = f"./checkpoints/{NAME}/ppo_{NAME}_{total_steps}.pt"
                save_checkpoint(policy, optimizer, normalizer, total_steps, ckpt, NAME)
                print(f"checkpoint saved: {ckpt}", flush=True)
        completed = True
    except BaseException:
        # Show the cause now; cleanup below can take a while.
        traceback.print_exc()
        sys.stdout.flush()
        raise
    finally:
        # Also save when stopped early (Ctrl+C, Slurm time limit)
        save_checkpoint(policy, optimizer, normalizer, total_steps, MODEL_FILE, NAME)
        status = "completed" if completed else "stopped early, saved"
        print(f"Training {status}: {MODEL_FILE}", flush=True)
        log_f.close()
        raw_env.close()


if __name__ == "__main__":
    main()
