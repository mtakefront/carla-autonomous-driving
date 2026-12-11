#!/usr/bin/env python3
"""LSTM PPO for v21i (DRQN-style). NO Stable Baselines, no pretrained models.

Our model, built around El Sallab, Abdou, Perot & Yogamani (2017),
"Deep Reinforcement Learning framework for Autonomous Driving"
(arXiv:1704.02532): their framework is a pipeline of spatial aggregation
(sensor fusion/CNN + attention) -> recurrent temporal aggregation -> RL
planning (DQN for discrete actions, DDAC for continuous). Their recurrent
network is specifically an **LSTM** (in DRQN form) for **information
integration** over time, so the car handles **partially observable**
scenarios — their POMDP framing: the true state is not revealed by a single
observation but forms gradually over multiple observations. The LSTM
controls which information to keep from the previous state, which to
forget, and what to add from the new input. Their TORCS results are
qualitative only (lane keeping with both DQN and DDAC; DDAC's continuous
actions smoother and better), and the paper gives no explicit reward
formula.

Our LSTM: per-frame encoder (79 -> 128) -> 1-layer LSTM (hidden 128) ->
separate actor/critic MLPs (256x256 Tanh) -> Gaussian policy (steer,
pedal) + value head. The 4-frame stacked-attention model in
train_v21i_stacked.py is the same idea with a fixed window; the LSTM
keeps a running hidden state instead, so it can remember arbitrarily far
back (a red light seen 5 s ago, a car that just went out of view).

What stays OURS (unchanged from train_v21i.py):
- hand-built PPO (clipped surrogate, GAE, entropy bonus, LR decay, 4 epochs)
- the fixed reward (target-speed profile, TTC, lane, differentiated
  terminals, red/stop penalty -40, approach penalty on)
- the 79-dim engineered observation, continuous actions, fresh random
  weights every run, plain torch .pt checkpoints (policy + obs normalizer)

PPO + LSTM, done correctly: minibatch shuffling breaks temporal
continuity, so the update does NOT shuffle individual steps. The rollout
buffer stores the LSTM hidden state at the start of every step; the
update splits the rollout into sequences (cut at episode ends, capped at
64 steps), shuffles the ORDER of sequences, and replays each sequence
from its stored hidden state. Same clipped-surrogate / KL early-stop
rules as the MLP version.

Usage (same as train_v21i.py, outputs are named v21i_<mode>_lstm):
  python train_v21i_lstm.py --mode only_rule --tag fixed --no-render
  python train_v21i_lstm.py --mode full_traffic --tag fixed --no-render
Evaluate with: python evaluate_fixed.py --mode only_rule --tag fixed --lstm
"""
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

HIDDEN_DIM = 128        # LSTM hidden size (same as the per-frame embedding)
SEQ_LEN = 64            # max sequence length per update chunk


class LSTMActorCritic(nn.Module):
    """Actor-critic with an LSTM over per-frame embeddings.

    obs (79) -> encoder (128) -> LSTM (hidden 128) -> actor/critic MLPs
    (256x256 Tanh) -> Gaussian policy + value head. Hidden state (h, c)
    is carried across steps and reset to zeros at episode ends.
    """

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

    def initial_state(self, batch=1):
        """Zero hidden state (h, c), each (1, batch, hidden_dim)."""
        z = torch.zeros(1, batch, self.hidden_dim)
        return z.clone(), z.clone()

    def _encode(self, obs):
        """obs (..., 79) -> (batch, 128) frame embeddings."""
        x = torch.as_tensor(obs, dtype=torch.float32)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return self.encoder(x)

    def _step(self, obs, h, c):
        """One LSTM step: returns (hidden (batch, 128), h_next, c_next)."""
        emb = self._encode(obs).unsqueeze(1)      # (batch, 1, 128)
        out, (h_next, c_next) = self.lstm(emb, (h, c))
        return out[:, 0, :], h_next, c_next

    def _dist(self, hidden):
        mean = self.action_mean(self.actor(hidden))
        std = self.log_std.exp().expand_as(mean)
        return torch.distributions.Normal(mean, std)

    def act(self, obs, h, c):
        """Sample one action; returns (action, log_prob, value, h_next, c_next)."""
        with torch.no_grad():
            hidden, h_next, c_next = self._step(obs, h, c)
            dist = self._dist(hidden)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(-1)
            value = self.value_head(self.critic(hidden)).squeeze(-1)
        return action, log_prob, value, h_next, c_next

    def deterministic_action(self, obs, h, c):
        """Mean action (used by evaluate_fixed.py); returns (mean, h_next, c_next)."""
        with torch.no_grad():
            hidden, h_next, c_next = self._step(obs, h, c)
            mean = self.action_mean(self.actor(hidden))
        return mean, h_next, c_next

    def value(self, obs, h, c):
        with torch.no_grad():
            hidden, _, _ = self._step(obs, h, c)
            return self.value_head(self.critic(hidden)).squeeze(-1)

    def evaluate_sequence(self, obs_seq, actions, h0, c0):
        """Forward over a whole sequence: obs_seq (seq, 79), actions
        (seq, 2), h0/c0 (1, 1, hidden). Returns per-step (log_prob,
        entropy, value), each (seq,)."""
        emb = self.encoder(torch.as_tensor(obs_seq, dtype=torch.float32))
        out, _ = self.lstm(emb.unsqueeze(0), (h0, c0))  # (1, seq, 128)
        hidden = out[0]                                  # (seq, 128)
        dist = self._dist(hidden)
        act_t = torch.as_tensor(actions, dtype=torch.float32)
        return (dist.log_prob(act_t).sum(-1),
                dist.entropy().sum(-1),
                self.value_head(self.critic(hidden)).squeeze(-1))


class LSTMBuffer(RolloutBuffer):
    """RolloutBuffer plus the LSTM hidden state at the start of each step
    and a per-step `done` flag (terminated OR truncated — either ends the
    episode, so the hidden state resets there; `terminated` keeps its
    original meaning for GAE)."""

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


def split_sequences(dones, max_len=SEQ_LEN):
    """Split a rollout into (start, end) sequences: a new sequence starts
    at 0 and right after every done; no sequence spans a done, and none is
    longer than max_len."""
    seqs = []
    start = 0
    for t, d in enumerate(dones):
        if t - start + 1 >= max_len or d:
            seqs.append((start, t + 1))
            start = t + 1
    if start < len(dones):
        seqs.append((start, len(dones)))
    return seqs


def ppo_update_lstm(policy, optimizer, buf, adv, returns, n_epochs=4,
                    seq_len=SEQ_LEN):
    """Clipped-surrogate PPO update over sequences. Same losses and KL
    early-stop rule as train_v21i.ppo_update; sequences are shuffled, steps
    inside a sequence stay in order and replay from the stored hidden state."""
    n = buf.ptr
    obs = torch.as_tensor(buf.obs[:n])
    actions = torch.as_tensor(buf.actions[:n])
    old_log_probs = torch.as_tensor(buf.log_probs[:n])
    old_values = torch.as_tensor(buf.values[:n])
    adv_t = torch.as_tensor(adv, dtype=torch.float32)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)  # normalize advantages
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
            # Clipped value loss (same clip range as the policy).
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
                break  # KL too high: stop this rollout's epochs (as SB3 target_kl)
        stats["epochs"] += 1
        if stop:
            break
    for k in ("policy_loss", "value_loss", "entropy", "clip_frac"):
        stats[k] /= max(batches, 1)
    return stats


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
    parser.add_argument("--lr-total", type=int, default=None,
                        help="v1a: with --resume, the LR schedule's total steps (e.g. 400000 = the original run); "
                             "default: the checkpoint's step (LR stays at the floor)")
    parser.add_argument("--resume", default=None,
                        help="continue from this .pt checkpoint (model, optimizer, obs normalizer, step count); "
                             "--steps more steps; LR stays on the original run's schedule (added 2026-12-10)")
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
    # NOTE: no --resume. Training always starts from fresh random weights;
    # pretrained models are not allowed, so no checkpoint is ever loaded.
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

    # SIGTERM (kill, Slurm time limit) -> normal exit so finally/close() runs
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    # Same fixed env as train_v21i.py (fixed reward, Dec 10).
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
        stop_wait_steps=0,
                       red_line_overspeed_w=10.0)  # v2: steep cost of any speed in the last 2 m before a red
    obs_dim = int(np.prod(raw_env.observation_space.shape))
    act_dim = int(np.prod(raw_env.action_space.shape))
    print(f"obs_dim={obs_dim} act_dim={act_dim} mode={args.mode} "
          f"total_steps={args.steps} (fresh run, no pretrained model)", flush=True)

    # Fresh policy + fresh obs normalizer. Nothing is loaded from disk.
    policy = LSTMActorCritic(obs_dim, act_dim)
    optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)
    normalizer = RunningMeanStd((obs_dim,))
    stats = StatsTracker()
    log_f = open(LOG_FILE, "a")

    policy.train()
    obs, _ = raw_env.reset(seed=args.seed)
    h, c = policy.initial_state()
    total_steps = 0
    lr_total = args.steps
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        policy.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        normalizer.mean, normalizer.var, normalizer.count = (ck["obs_rms"]["mean"], ck["obs_rms"]["var"],
                                                             ck["obs_rms"]["count"])
        total_steps = int(ck["total_timesteps"])
        lr_total = args.lr_total or total_steps
        print(f"Resuming {args.resume} at {total_steps} timesteps", flush=True)
    end_steps = total_steps + args.steps
    completed = False
    try:
        while total_steps < end_steps:
            buf = LSTMBuffer(N_STEPS, obs_dim, act_dim)
            ep_rew, ep_len = 0.0, 0
            for _ in range(N_STEPS):
                normalizer.update(obs[None, :])
                obs_n = normalizer.normalize(obs)
                obs_t = torch.as_tensor(obs_n)
                action, log_prob, value, h_next, c_next = policy.act(obs_t, h, c)
                act = np.clip(action.numpy().reshape(-1), -1.0, 1.0)  # fix: LSTM step returns shape (1, 2); env needs (2,)
                next_obs, reward, terminated, truncated, info = raw_env.step(act)
                done = terminated or truncated
                buf.add(obs_n, action.numpy().reshape(-1), log_prob.item(), reward, value.item(),  # v1a: unclipped action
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
                if total_steps >= end_steps:
                    break
            # Bootstrap value of the last observation (0 if it terminated).
            last_value = 0.0 if (done and terminated) else policy.value(
                torch.as_tensor(normalizer.normalize(obs)), h, c).item()
            adv, returns = buf.compute_gae(last_value)
            upd = ppo_update_lstm(policy, optimizer, buf, adv, returns,
                                  n_epochs=args.epochs, seq_len=args.seq_len)
            # Dec 10: linear LR decay to LR_MIN_FRAC * LEARNING_RATE over the
            # run, so late updates cannot wreck a good policy.
            lr_frac = max(LR_MIN_FRAC, 1.0 - total_steps / lr_total)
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
            if total_steps // CHECKPOINT_FREQ > (total_steps - N_STEPS) // CHECKPOINT_FREQ or total_steps >= end_steps:  # fix: % 10000 never hit with 2048-step rollouts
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
