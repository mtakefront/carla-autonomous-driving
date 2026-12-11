#!/usr/bin/env python3
"""PPO training of the stacked-frame + attention policy, in PyTorch (no RL library).

Ideas from two papers, applied to our 79-value feature observation instead of images:
- Fayjie, Hossain, Oualid & Lee (2018), "Driverless Car: Autonomous Driving Using Deep
  Reinforcement Learning in Urban Environment" (UR 2018): the input is the last 4 frames.
  We keep their temporal window but use continuous steering/pedal, not discrete actions.
- El Sallab, Abdou, Perot & Yogamani (2017), "Deep Reinforcement Learning framework for
  Autonomous Driving" (arXiv:1704.02532): attention to focus on the relevant information
  in a partially observable scene. Here a learned attention pooling weights the 4 frames.

Network: each of the last 4 observations -> shared encoder (128) -> attention pooling over
the frames -> separate actor and critic MLPs (256x256 Tanh) -> Gaussian policy and value.
The fixed window keeps PPO's minibatch shuffling valid (no hidden state to carry, unlike
train_lstm.py). Everything else (PPO, environment, reward, statistics, checkpoints) is
shared with train_mlp.py.

Usage (as train_mlp.py; outputs are named <mode>_stacked, e.g. only_rule_stacked):
  python -u train_stacked.py --mode only_rule --steps 500000 --no-render
Evaluate with: python evaluate.py --mode only_rule --stacked --no-render
"""
import math
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from train_mlp import (
    INIT_PEDAL_MEAN,
    INIT_PEDAL_STD,
    INIT_STEER_STD,
    LEARNING_RATE,
    N_STEPS,
    _layer_init,
    make_parser,
    _mlp,
    ppo_update,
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

N_FRAMES = 4            # Fayjie et al.: 4 consecutive frames as the input
FRAME_DIM = 79          # the env's observation size (same as train_mlp.py)
ENC_DIM = 128           # per-frame embedding size
STACKED_DIM = N_FRAMES * FRAME_DIM


class FrameStack:
    """Sliding window of the last N_FRAMES raw observations.

    reset() zero-pads the past (no history leaks across episodes); push()
    appends the newest observation. The stacked vector is
    [frame t-3, t-2, t-1, t], each FRAME_DIM floats.
    """

    def __init__(self, frame_dim=FRAME_DIM, n_frames=N_FRAMES):
        self.frame_dim = frame_dim
        self.n_frames = n_frames
        self.buf = deque(maxlen=n_frames)

    def reset(self, obs):
        """Starts a new episode's window: zeros and then the first observation."""
        self.buf = deque(
            [np.zeros(self.frame_dim, dtype=np.float32)] * (self.n_frames - 1)
            + [np.asarray(obs, dtype=np.float32)],
            maxlen=self.n_frames)
        return self.stack()

    def push(self, obs):
        """Adds an observation (dropping the oldest) and returns the stacked vector."""
        self.buf.append(np.asarray(obs, dtype=np.float32))
        return self.stack()

    def stack(self):
        """The window as one flat vector, oldest frame first."""
        return np.concatenate(list(self.buf)).astype(np.float32)


class StackedAttentionActorCritic(nn.Module):
    """Actor-critic over a 4-frame observation window with attention pooling.

    Per-frame encoder (shared 79 -> 128 linear) -> learned attention over
    the 4 frames (El Sallab et al.: attend to the relevant information) ->
    weighted context -> separate actor/critic MLPs (256x256 Tanh, as in
    train_mlp.py) -> Gaussian policy (steer, pedal) + value head.

    Same interface as train_mlp.ActorCritic (act / value / evaluate /
    deterministic_action / state_dict), so ppo_update, save_checkpoint and
    evaluate.py work unchanged.
    """

    def __init__(self, frame_dim=FRAME_DIM, n_frames=N_FRAMES, act_dim=2):
        super().__init__()
        self.frame_dim = frame_dim
        self.n_frames = n_frames
        self.encoder = _mlp([frame_dim, ENC_DIM])
        self.attn_scorer = nn.Linear(ENC_DIM, 1)
        self.actor = _mlp([ENC_DIM, 256, 256])
        self.critic = _mlp([ENC_DIM, 256, 256])
        self.action_mean = _layer_init(nn.Linear(256, act_dim), 0.01)
        self.value_head = _layer_init(nn.Linear(256, 1), 1.0)
        with torch.no_grad():
            self.action_mean.bias[0] = 0.0
            self.action_mean.bias[1] = INIT_PEDAL_MEAN
        self.log_std = nn.Parameter(torch.tensor(
            [math.log(INIT_STEER_STD), math.log(INIT_PEDAL_STD)],
            dtype=torch.float32))

    def _context(self, obs_stack):
        """(..., 316) stacked obs -> (..., 128) attention-pooled context."""
        x = obs_stack.reshape(*obs_stack.shape[:-1], self.n_frames, self.frame_dim)
        h = self.encoder(x)                       # (..., 4, 128)
        scores = self.attn_scorer(h).squeeze(-1)  # (..., 4)
        w = torch.softmax(scores, dim=-1)
        return (w.unsqueeze(-1) * h).sum(dim=-2)  # (..., 128)

    def attention_weights(self, obs_stack):
        """Softmax weights over the 4 frames (for inspection/logging)."""
        with torch.no_grad():
            x = obs_stack.reshape(*obs_stack.shape[:-1], self.n_frames,
                                  self.frame_dim)
            h = self.encoder(x)
            scores = self.attn_scorer(h).squeeze(-1)
            return torch.softmax(scores, dim=-1)

    def _dist(self, obs_stack):
        """Gaussian action distribution from the attention-pooled features."""
        mean = self.action_mean(self.actor(self._context(obs_stack)))
        std = self.log_std.exp().expand_as(mean)
        return torch.distributions.Normal(mean, std)

    def act(self, obs_stack):
        """Sample one action; returns (action, log_prob, value), all detached."""
        with torch.no_grad():
            dist = self._dist(obs_stack)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(-1)
            value = self.value_head(self.critic(self._context(obs_stack))).squeeze(-1)
        return action, log_prob, value

    def deterministic_action(self, obs_stack):
        """Mean action (used by evaluate.py); clipped by the caller."""
        with torch.no_grad():
            return self.action_mean(self.actor(self._context(obs_stack)))

    def value(self, obs_stack):
        """Critic value of stacked observations (no gradient)."""
        with torch.no_grad():
            return self.value_head(
                self.critic(self._context(obs_stack))).squeeze(-1)

    def evaluate(self, obs_stack, action):
        """Log-prob, entropy and value of given (obs, action) pairs."""
        dist = self._dist(obs_stack)
        return (dist.log_prob(action).sum(-1), dist.entropy().sum(-1),
                self.value_head(self.critic(self._context(obs_stack))).squeeze(-1))


def main():
    """Trains the stacked-frame attention policy (options as train_mlp.py)."""
    args = make_parser("stacked").parse_args()
    run = TrainingRun(args, "stacked", OBS_NOISE, IMPERFECT_TRAFFIC)
    env = run.env
    raw_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    assert raw_dim == FRAME_DIM, f"env obs {raw_dim} != FRAME_DIM {FRAME_DIM}"
    print(f"raw_dim={raw_dim} stacked_dim={STACKED_DIM} act_dim={act_dim} "
          f"mode={args.mode} steps={args.steps}", flush=True)

    # The normalizer works on the 316-dim stacked vector.
    policy = StackedAttentionActorCritic(FRAME_DIM, N_FRAMES, act_dim)
    optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)
    normalizer = RunningMeanStd((STACKED_DIM,))
    obs = run.begin(policy, optimizer, normalizer)
    frame_stack = FrameStack(FRAME_DIM, N_FRAMES)
    stack = frame_stack.reset(obs)
    with run:
        while run.total_steps < run.end_steps:
            buf = RolloutBuffer(N_STEPS, STACKED_DIM, act_dim)
            ep_rew, ep_len = 0.0, 0
            for _ in range(N_STEPS):
                normalizer.update(stack[None, :])
                stack_n = normalizer.normalize(stack)
                action, log_prob, value = policy.act(torch.as_tensor(stack_n))
                act = np.clip(action.numpy(), -1.0, 1.0)
                next_obs, reward, terminated, truncated, info = env.step(act)
                done = terminated or truncated
                buf.add(stack_n, action.numpy(), log_prob.item(), reward, value.item(), terminated)  # unclipped action (its log-prob's)
                run.stats.on_step(info, done, ep_rew + reward, ep_len + 1)
                ep_rew += reward
                ep_len += 1
                run.total_steps += 1
                if done:
                    obs, _ = env.reset()
                    stack = frame_stack.reset(obs)
                    ep_rew, ep_len = 0.0, 0
                else:
                    obs = next_obs
                    stack = frame_stack.push(obs)
                if run.total_steps >= run.end_steps:
                    break
            # Bootstrap value of the last observation (0 if it terminated).
            last_value = 0.0 if (done and terminated) else policy.value(
                torch.as_tensor(normalizer.normalize(stack))).item()
            adv, returns = buf.compute_gae(last_value)
            run.end_update(ppo_update(policy, optimizer, buf, adv, returns, n_epochs=args.epochs))


if __name__ == "__main__":
    main()
