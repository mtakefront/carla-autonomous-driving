#!/usr/bin/env python3
"""PPO training of the LSTM policy (DRQN-style), in PyTorch (no RL library).

Idea from El Sallab, Abdou, Perot & Yogamani (2017), "Deep Reinforcement Learning framework
for Autonomous Driving" (arXiv:1704.02532): driving is partially observable (the state forms
over several observations), so a recurrent network (an LSTM, in DRQN form) integrates the
information over time.

Network: per-frame encoder (79 -> 128) -> 1-layer LSTM (hidden 128) -> separate actor and
critic MLPs (256x256 Tanh) -> Gaussian policy (steer, pedal) and value. Unlike the fixed
4-frame window of train_stacked.py, the hidden state can remember arbitrarily far back
(a red light seen 5 s ago, a car that just went out of view).

PPO with an LSTM: shuffling single steps would break the temporal order, so the buffer
stores the hidden state at every step and the update replays whole sequences (cut at
episode ends, at most --seq-len steps) from their stored state, shuffling only the order
of the sequences. Everything else (PPO settings, environment, reward, statistics,
checkpoints) is shared with train_mlp.py.

Usage (as train_mlp.py; outputs are named <mode>_lstm, e.g. only_rule_lstm):
  python -u train_lstm.py --mode only_rule --steps 500000 --no-render
Evaluate with: python evaluate.py --mode only_rule --lstm --no-render
"""
import math

import numpy as np
import torch
import torch.nn as nn

from train_mlp import (
    CLIP_RANGE,
    CLIP_RANGE_VF,
    ENT_COEF,
    INIT_PEDAL_MEAN,
    INIT_PEDAL_STD,
    INIT_STEER_STD,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    N_STEPS,
    TARGET_KL,
    VF_COEF,
    _layer_init,
    make_parser,
    _mlp,
    RolloutBuffer,
    RunningMeanStd,
    TrainingRun,
)

# Observation noise (carla_env NOISE_*: small sensor errors + momentary misdetections such as
# a red light not seen for 1-3 steps). Only the observation is noisy; reward and rules are not.
# True: the run trains with it and its files get the _noise suffix (e.g. traffic_mlp_noise).
OBS_NOISE = False
# Imperfect traffic (carla_env IMP_*: other cars sometimes run a red light, drive above the
# limit or change lanes; some pedestrians cross anywhere or run). Only matters with traffic.
# True: the run trains with it and its files get the _imperfect suffix.
IMPERFECT_TRAFFIC = False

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
        """Gaussian action distribution from actor features."""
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
        """Mean action (used by evaluate.py); returns (mean, h_next, c_next)."""
        with torch.no_grad():
            hidden, h_next, c_next = self._step(obs, h, c)
            mean = self.action_mean(self.actor(hidden))
        return mean, h_next, c_next

    def value(self, obs, h, c):
        """Critic value of one observation given the hidden state (no gradient)."""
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
        """Stores one step plus the LSTM hidden state (h, c) the step started from and whether the
        episode ended here (sequences are cut there).
        """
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
    early-stop rule as train_mlp.ppo_update; sequences are shuffled, steps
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
                break  # KL too high: stop this rollout's epochs
        stats["epochs"] += 1
        if stop:
            break
    for k in ("policy_loss", "value_loss", "entropy", "clip_frac"):
        stats[k] /= max(batches, 1)
    return stats


def main():
    """Trains the LSTM policy (options as train_mlp.py, plus --seq-len)."""
    parser = make_parser("lstm")
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN,
                        help="max sequence length per update chunk (default 64)")
    args = parser.parse_args()
    run = TrainingRun(args, "lstm", OBS_NOISE, IMPERFECT_TRAFFIC)
    env = run.env
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    print(f"obs_dim={obs_dim} act_dim={act_dim} mode={args.mode} steps={args.steps}", flush=True)

    policy = LSTMActorCritic(obs_dim, act_dim)
    optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)
    normalizer = RunningMeanStd((obs_dim,))
    obs = run.begin(policy, optimizer, normalizer)
    h, c = policy.initial_state()
    with run:
        while run.total_steps < run.end_steps:
            buf = LSTMBuffer(N_STEPS, obs_dim, act_dim)
            ep_rew, ep_len = 0.0, 0
            for _ in range(N_STEPS):
                normalizer.update(obs[None, :])
                obs_n = normalizer.normalize(obs)
                action, log_prob, value, h_next, c_next = policy.act(torch.as_tensor(obs_n), h, c)
                act = np.clip(action.numpy().reshape(-1), -1.0, 1.0)  # the LSTM step returns shape (1, 2); the env needs (2,)
                next_obs, reward, terminated, truncated, info = env.step(act)
                done = terminated or truncated
                buf.add(obs_n, action.numpy().reshape(-1), log_prob.item(), reward, value.item(),  # unclipped action (its log-prob's)
                        terminated, h, c, done)
                run.stats.on_step(info, done, ep_rew + reward, ep_len + 1)
                ep_rew += reward
                ep_len += 1
                run.total_steps += 1
                if done:
                    obs, _ = env.reset()
                    h, c = policy.initial_state()
                    ep_rew, ep_len = 0.0, 0
                else:
                    obs = next_obs
                    h, c = h_next, c_next
                if run.total_steps >= run.end_steps:
                    break
            # Bootstrap value of the last observation (0 if it terminated).
            last_value = 0.0 if (done and terminated) else policy.value(
                torch.as_tensor(normalizer.normalize(obs)), h, c).item()
            adv, returns = buf.compute_gae(last_value)
            run.end_update(ppo_update_lstm(policy, optimizer, buf, adv, returns,
                                           n_epochs=args.epochs, seq_len=args.seq_len))


if __name__ == "__main__":
    main()
