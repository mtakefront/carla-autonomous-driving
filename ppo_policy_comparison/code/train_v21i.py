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
from carla_env import CarlaEnv

REASONS = ("goal", "collision", "off_road", "wrong_road", "wrong_way", "red_light",
           "stop_sign", "stuck", "time_limit")
REWARD_PARTS = ("target_speed", "stop_bonus", "go_bonus", "illegal_crossing", "lane",
                "stand_far", "ttc", "close_gap", "comfort", "terminal")
MANEUVERS = ("LEFT", "RIGHT", "STRAIGHT")
DIAG = ("illegal_steps", "illegal_map", "illegal_sensor_touch",
        "illegal_sensor_change", "sensor_Solid", "sensor_SolidSolid",
        "red_stops", "red_stops_in_junction")
GAMMA = 0.998
WINDOW_STEPS = 25_000
INIT_PEDAL_MEAN = 0.4
INIT_PEDAL_STD = 0.35
INIT_STEER_STD = 0.35
GAE_LAMBDA = 0.95
N_STEPS = 2048
N_EPOCHS = 4  # was 10, 4 overfits less to one rollout
BATCH_SIZE = 128
LEARNING_RATE = 1e-4
LR_MIN_FRAC = 0.1  # lr goes down linearly to 10% at the end
CLIP_RANGE = 0.2
CLIP_RANGE_VF = 0.2
ENT_COEF = 0.01  # entropy bonus, was 0
VF_COEF = 0.5
MAX_GRAD_NORM = 0.5
TARGET_KL = 0.03
NET_ARCH = (256, 256)
CHECKPOINT_FREQ = 10_000


# running mean and var of the observations, used to normalize them
class RunningMeanStd:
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

    # normalize and clip to +-10
    def normalize(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8),
                       -self.clip, self.clip).astype(np.float32)

    def state_dict(self):
        return {"mean": self.mean, "var": self.var, "count": self.count}


# small mlp with tanh layers
def _mlp(sizes, activation=nn.Tanh):
    layers = []
    for j in range(len(sizes) - 1):
        act = activation if j < len(sizes) - 2 else nn.Identity
        layers += [nn.Linear(sizes[j], sizes[j + 1]), act()]
    return nn.Sequential(*layers)


# orthogonal init like in sb3
def _layer_init(layer, std, bias=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


# actor and critic are separate networks, gaussian policy for steer and pedal
class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim=2):
        super().__init__()
        self.actor = _mlp([obs_dim, *NET_ARCH])
        self.critic = _mlp([obs_dim, *NET_ARCH])
        self.action_mean = _layer_init(nn.Linear(NET_ARCH[-1], act_dim), 0.01)
        self.value_head = _layer_init(nn.Linear(NET_ARCH[-1], 1), 1.0)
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

    # sample an action for the rollout, returns action, log prob and value
    def act(self, obs):
        with torch.no_grad():
            dist = self._dist(obs)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(-1)
            value = self.value_head(self.critic(obs)).squeeze(-1)
        return action, log_prob, value

    def value(self, obs):
        with torch.no_grad():
            return self.value_head(self.critic(obs)).squeeze(-1)

    # used in the ppo update, gives log prob, entropy and value for a batch
    def evaluate(self, obs, action):
        dist = self._dist(obs)
        return (dist.log_prob(action).sum(-1), dist.entropy().sum(-1),
                self.value_head(self.critic(obs)).squeeze(-1))


# stores one rollout of N_STEPS steps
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

    # gae advantages and returns
    def compute_gae(self, last_value, gamma=GAMMA, lam=GAE_LAMBDA):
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


# ppo update: clipped loss, value loss, entropy bonus, stop early if kl is too big
def ppo_update(policy, optimizer, buf, adv, returns, n_epochs=N_EPOCHS):
    n = buf.ptr
    obs = torch.as_tensor(buf.obs[:n])
    actions = torch.as_tensor(buf.actions[:n])
    old_log_probs = torch.as_tensor(buf.log_probs[:n])
    old_values = torch.as_tensor(buf.values[:n])
    adv_t = torch.as_tensor(adv, dtype=torch.float32)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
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
            break
    for k in ("policy_loss", "value_loss", "entropy", "clip_frac"):
        stats[k] /= max(batches, 1)
    return stats


# counts episode endings and prints a table after each rollout
class StatsTracker:
    def __init__(self):
        self.rollout = Counter()
        self.window = deque()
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
        print("---- rollout stats ----", flush=True)
        for k, v in out.items():
            print(f"  {k:28s} {v}", flush=True)


# saves policy, optimizer and the obs normalizer in one .pt file
def save_checkpoint(policy, optimizer, normalizer, total_steps, path, name, extra=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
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


# training loop
def main():
    torch.set_num_threads(1)

    parser = argparse.ArgumentParser()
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
    parser.add_argument("--epochs", type=int, default=N_EPOCHS,
                        help="PPO epochs per rollout (default 4; lower = less fitting to each rollout batch, higher = more reuse)")
    args = parser.parse_args()
    cfg = MODES[args.mode]
    NAME = (f"v21i_{args.mode}" + ("_nostop" if args.no_stop_signs else "")
            + (f"_{args.tag}" if args.tag else ""))
    MODEL_FILE = f"ppo_{NAME}.pt"
    LOG_FILE = f"train_{NAME}.jsonl"

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    raw_env = CarlaEnv(min_route_length=60.0, traffic_vehicles=cfg["traffic"],
                       pedestrians=cfg["pedestrians"], no_rendering=args.no_render,
                       traffic_rules=cfg["rules"], stop_signs=not args.no_stop_signs,
                       obs_crossability=False, obs_accel=True,
                       step_penalty=False, approach_penalty=True,
                       crawl_penalty=False, creep_throttle=0.0,
                       control_from_route=True, light_wait_m=15.0,
                       follow_route_lanes=True, maneuver_to_entry=True,
                       target_speed_reward=True,
                       stop_zone_m=15.0, stop_free_m=15.0,
                       stop_target_slow_m=15.0, light_target_slow_m=15.0,
                       target_brake_profile=True,
                       overspeed_double=True,
                       stop_target_linear=True, stop_sign_kmh=2.0, go_ramp=2.5,
                       stop_bonus=5.0, stop_bonus_red_m=5.0, go_bonus=5.0,
                       go_ramp_start_kmh=10.0, release_on_green=True,
                       stop_wait_steps=0)
    obs_dim = int(np.prod(raw_env.observation_space.shape))
    act_dim = int(np.prod(raw_env.action_space.shape))
    print(f"obs_dim={obs_dim} act_dim={act_dim} mode={args.mode} "
          f"total_steps={args.steps} (fresh run, no pretrained model)", flush=True)

    policy = ActorCritic(obs_dim, act_dim)
    optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)
    normalizer = RunningMeanStd((obs_dim,))
    stats = StatsTracker()
    log_f = open(LOG_FILE, "a")

    policy.train()
    obs, _ = raw_env.reset(seed=args.seed)
    total_steps = 0
    completed = False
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
            last_value = 0.0 if (done and terminated) else policy.value(
                torch.as_tensor(normalizer.normalize(obs))).item()
            adv, returns = buf.compute_gae(last_value)
            upd = ppo_update(policy, optimizer, buf, adv, returns,
                             n_epochs=args.epochs)
            lr_frac = max(LR_MIN_FRAC, 1.0 - total_steps / args.steps)
            for g in optimizer.param_groups:
                g["lr"] = LEARNING_RATE * lr_frac
            table = stats.on_rollout_end(total_steps)
            table.update({f"ppo/{k}": (round(v, 4) if isinstance(v, float) else v)
                          for k, v in upd.items()})
            table["ppo/lr"] = round(LEARNING_RATE * lr_frac, 6)
            table["total_timesteps"] = total_steps
            StatsTracker.print_table(table)
            log_f.write(json.dumps(table) + "\n")
            log_f.flush()
            if total_steps // CHECKPOINT_FREQ > (total_steps - N_STEPS) // CHECKPOINT_FREQ or total_steps >= args.steps:  # rollout is 2048 so % 10000 never hit
                ckpt = f"./checkpoints/{NAME}/ppo_{NAME}_{total_steps}.pt"
                save_checkpoint(policy, optimizer, normalizer, total_steps, ckpt, NAME)
                print(f"checkpoint saved: {ckpt}", flush=True)
        completed = True
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        raise
    finally:
        save_checkpoint(policy, optimizer, normalizer, total_steps, MODEL_FILE, NAME)
        status = "completed" if completed else "stopped early, saved"
        print(f"Training {status}: {MODEL_FILE}", flush=True)
        log_f.close()
        raw_env.close()


if __name__ == "__main__":
    main()
