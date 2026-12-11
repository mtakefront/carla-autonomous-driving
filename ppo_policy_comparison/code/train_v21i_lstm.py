#!/usr/bin/env python3
import argparse
import json
import math
import random
import signal
import sys
import traceback

import numpy as np
import torch
import torch.nn as nn

import carla_env
import train_v21i as tv
from train_v21i import (
    CHECKPOINT_FREQ,
    CLIP_RANGE,
    CLIP_RANGE_VF,
    ENT_COEF,
    GAE_LAMBDA,
    GAMMA,
    INIT_PEDAL_MEAN,
    INIT_PEDAL_STD,
    INIT_STEER_STD,
    LEARNING_RATE,
    LR_MIN_FRAC,
    MAX_GRAD_NORM,
    N_STEPS,
    TARGET_KL,
    VF_COEF,
    RolloutBuffer,
    RunningMeanStd,
    StatsTracker,
    _layer_init,
    _mlp,
    save_checkpoint,
)

HIDDEN_DIM = 128
SEQ_LEN = 64


# encoder -> lstm -> actor and critic, so the car can remember things it saw before
class LSTMActorCritic(nn.Module):
    def __init__(self, obs_dim=79, act_dim=2, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.encoder = _mlp([obs_dim, hidden_dim])
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.actor = _mlp([hidden_dim, 256, 256])
        self.critic = _mlp([hidden_dim, 256, 256])
        self.action_mean = _layer_init(nn.Linear(256, act_dim), 0.01)
        self.value_head = _layer_init(nn.Linear(256, 1), 1.0)
        with torch.no_grad():
            self.action_mean.bias[0] = 0.0
            self.action_mean.bias[1] = INIT_PEDAL_MEAN
        self.log_std = nn.Parameter(torch.tensor(
            [math.log(INIT_STEER_STD), math.log(INIT_PEDAL_STD)],
            dtype=torch.float32))

    # zero hidden state at the start of an episode
    def initial_state(self, batch=1):
        z = torch.zeros(1, batch, self.hidden_dim)
        return z.clone(), z.clone()

    def _encode(self, obs):
        x = torch.as_tensor(obs, dtype=torch.float32)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return self.encoder(x)

    def _step(self, obs, h, c):
        emb = self._encode(obs).unsqueeze(1)
        out, (h_next, c_next) = self.lstm(emb, (h, c))
        return out[:, 0, :], h_next, c_next

    def _dist(self, hidden):
        mean = self.action_mean(self.actor(hidden))
        std = self.log_std.exp().expand_as(mean)
        return torch.distributions.Normal(mean, std)

    def act(self, obs, h, c):
        with torch.no_grad():
            hidden, h_next, c_next = self._step(obs, h, c)
            dist = self._dist(hidden)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(-1)
            value = self.value_head(self.critic(hidden)).squeeze(-1)
        return action, log_prob, value, h_next, c_next

    # mean action with no sampling, used in evaluation
    def deterministic_action(self, obs, h, c):
        with torch.no_grad():
            hidden, h_next, c_next = self._step(obs, h, c)
            mean = self.action_mean(self.actor(hidden))
        return mean, h_next, c_next

    def value(self, obs, h, c):
        with torch.no_grad():
            hidden, _, _ = self._step(obs, h, c)
            return self.value_head(self.critic(hidden)).squeeze(-1)

    # runs a whole sequence again from its saved hidden state, for the update
    def evaluate_sequence(self, obs_seq, actions, h0, c0):
        emb = self.encoder(torch.as_tensor(obs_seq, dtype=torch.float32))
        out, _ = self.lstm(emb.unsqueeze(0), (h0, c0))
        hidden = out[0]
        dist = self._dist(hidden)
        act_t = torch.as_tensor(actions, dtype=torch.float32)
        return (dist.log_prob(act_t).sum(-1),
                dist.entropy().sum(-1),
                self.value_head(self.critic(hidden)).squeeze(-1))


# same buffer plus the lstm hidden states and done flags
class LSTMBuffer(RolloutBuffer):
    def __init__(self, n_steps, obs_dim, act_dim=2, hidden_dim=HIDDEN_DIM):
        super().__init__(n_steps, obs_dim, act_dim)
        self.h = np.zeros((n_steps, hidden_dim), dtype=np.float32)
        self.c = np.zeros((n_steps, hidden_dim), dtype=np.float32)
        self.dones = np.zeros(n_steps, dtype=bool)

    def add(self, obs, action, log_prob, reward, value, terminated, h, c, done):
        super().add(obs, action, log_prob, reward, value, terminated)
        i = self.ptr - 1
        self.h[i] = h[0, 0].detach().cpu().numpy()
        self.c[i] = c[0, 0].detach().cpu().numpy()
        self.dones[i] = done


# cuts the rollout into sequences at episode ends, max length seq_len
def split_sequences(dones, max_len=SEQ_LEN):
    seqs = []
    start = 0
    for t, d in enumerate(dones):
        if t - start + 1 >= max_len or d:
            seqs.append((start, t + 1))
            start = t + 1
    if start < len(dones):
        seqs.append((start, len(dones)))
    return seqs


# ppo update for the lstm, shuffles sequences not single steps
def ppo_update_lstm(policy, optimizer, buf, adv, returns, n_epochs=4,
                    seq_len=SEQ_LEN):
    n = buf.ptr
    obs = torch.as_tensor(buf.obs[:n])
    actions = torch.as_tensor(buf.actions[:n])
    old_log_probs = torch.as_tensor(buf.log_probs[:n])
    old_values = torch.as_tensor(buf.values[:n])
    adv_t = torch.as_tensor(adv, dtype=torch.float32)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
    ret_t = torch.as_tensor(returns, dtype=torch.float32)
    seqs = split_sequences(buf.dones[:n], seq_len)

    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
             "approx_kl": 0.0, "clip_frac": 0.0, "epochs": 0}
    batches = 0
    stop = False
    for _ in range(n_epochs):
        order = np.random.permutation(len(seqs))
        for si in order:
            start, end = seqs[si]
            h0 = torch.as_tensor(buf.h[start])[None, None, :]
            c0 = torch.as_tensor(buf.c[start])[None, None, :]
            log_prob, entropy, value = policy.evaluate_sequence(
                obs[start:end], actions[start:end], h0, c0)
            old_lp = old_log_probs[start:end]
            log_ratio = log_prob - old_lp
            ratio = log_ratio.exp()
            surr1 = ratio * adv_t[start:end]
            surr2 = torch.clamp(ratio, 1 - CLIP_RANGE, 1 + CLIP_RANGE) * adv_t[start:end]
            policy_loss = -torch.min(surr1, surr2).mean()
            v_clipped = old_values[start:end] + torch.clamp(
                value - old_values[start:end], -CLIP_RANGE_VF, CLIP_RANGE_VF)
            value_loss = 0.5 * torch.max(
                (value - ret_t[start:end]) ** 2,
                (v_clipped - ret_t[start:end]) ** 2).mean()
            loss = policy_loss + VF_COEF * value_loss - ENT_COEF * entropy.mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            with torch.no_grad():
                approx_kl = (old_lp - log_prob).mean().item()
                clip_frac = ((ratio - 1.0).abs() > CLIP_RANGE).float().mean().item()
            stats["policy_loss"] += policy_loss.item()
            stats["value_loss"] += value_loss.item()
            stats["entropy"] += entropy.mean().item()
            stats["approx_kl"] = approx_kl
            stats["clip_frac"] += clip_frac
            batches += 1
            if stats["approx_kl"] > 1.5 * TARGET_KL:
                stop = True
                break
        stats["epochs"] += 1
        if stop:
            break
    for k in ("policy_loss", "value_loss", "entropy", "clip_frac"):
        stats[k] /= max(batches, 1)
    return stats


# training loop for the lstm version
def main():
    torch.set_num_threads(1)

    parser = argparse.ArgumentParser()
    MODES = {
        "no_rule":      dict(traffic=0, pedestrians=0, rules=False),
        "only_rule":    dict(traffic=0, pedestrians=0, rules=True),
        "full_traffic": dict(traffic=15, pedestrians=20, rules=True),
    }
    parser.add_argument("--mode", required=True, choices=sorted(MODES),
                        help="no_rule | only_rule | full_traffic; outputs are named v21i_<mode>_lstm")
    parser.add_argument("--steps", type=int, default=200_000, help="timesteps to train in this run")
    parser.add_argument("--no-render", action="store_true",
                        help="CARLA draws nothing: faster, but no Live View")
    parser.add_argument("--tag", default="",
                        help="extra name suffix so a run doesn't overwrite another (e.g. 1m -> v21i_only_rule_lstm_1m)")
    parser.add_argument("--no-stop-signs", action="store_true",
                        help="stop signs observed but not enforced (outputs get a _nostop suffix)")
    parser.add_argument("--seed", type=int, default=None,
                        help="fix PPO/route randomness (same seed = same start for two versions)")
    parser.add_argument("--epochs", type=int, default=4,
                        help="PPO epochs per rollout (default 4; lower = less fitting to each rollout batch, higher = more reuse)")
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN,
                        help="max sequence length per update chunk (default 64)")
    args = parser.parse_args()
    cfg = MODES[args.mode]
    NAME = (f"v21i_{args.mode}_lstm" + ("_nostop" if args.no_stop_signs else "")
            + (f"_{args.tag}" if args.tag else ""))
    MODEL_FILE = f"ppo_{NAME}.pt"
    LOG_FILE = f"train_{NAME}.jsonl"

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    raw_env = carla_env.CarlaEnv(
        min_route_length=60.0, traffic_vehicles=cfg["traffic"],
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

    policy = LSTMActorCritic(obs_dim, act_dim)
    optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)
    normalizer = RunningMeanStd((obs_dim,))
    stats = StatsTracker()
    log_f = open(LOG_FILE, "a")

    policy.train()
    obs, _ = raw_env.reset(seed=args.seed)
    h, c = policy.initial_state()
    total_steps = 0
    completed = False
    try:
        while total_steps < args.steps:
            buf = LSTMBuffer(N_STEPS, obs_dim, act_dim)
            ep_rew, ep_len = 0.0, 0
            for _ in range(N_STEPS):
                normalizer.update(obs[None, :])
                obs_n = normalizer.normalize(obs)
                obs_t = torch.as_tensor(obs_n)
                action, log_prob, value, h_next, c_next = policy.act(obs_t, h, c)
                act = np.clip(action.numpy().reshape(-1), -1.0, 1.0)  # lstm gives shape (1, 2), env wants (2,)
                next_obs, reward, terminated, truncated, info = raw_env.step(act)
                done = terminated or truncated
                buf.add(obs_n, act, log_prob.item(), reward, value.item(),
                        terminated, h, c, done)
                stats.on_step(info, done, ep_rew + reward, ep_len + 1)
                ep_rew += reward
                ep_len += 1
                total_steps += 1
                if done:
                    obs, _ = raw_env.reset()
                    h, c = policy.initial_state()
                    ep_rew, ep_len = 0.0, 0
                else:
                    obs = next_obs
                    h, c = h_next, c_next
                if total_steps >= args.steps:
                    break
            last_value = 0.0 if (done and terminated) else policy.value(
                torch.as_tensor(normalizer.normalize(obs)), h, c).item()
            adv, returns = buf.compute_gae(last_value)
            upd = ppo_update_lstm(policy, optimizer, buf, adv, returns,
                                  n_epochs=args.epochs, seq_len=args.seq_len)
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
