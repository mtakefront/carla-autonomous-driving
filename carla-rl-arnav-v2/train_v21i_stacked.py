#!/usr/bin/env python3
"""Stacked-frame + attention PPO for v21i. NO Stable Baselines, no pretrained models.

Our model, built around ideas from two papers:

- Fayjie, Hossain, Oualid & Lee (2018), "Driverless Car: Autonomous Driving
  Using Deep Reinforcement Learning in Urban Environment" (UR 2018, pp.
  896-901): they feed their DQN **4 consecutive frames** of camera/laser
  input and train on discrete actions (Keep Going / Left / Right /
  Accelerate / ...). We take the temporal window — the last 4 observations —
  but keep our continuous steer/pedal control instead of their discrete
  actions.
- El Sallab, Abdou, Perot & Yogamani (2017), "Deep Reinforcement Learning
  framework for Autonomous Driving" (arXiv:1704.02532): they use **recurrent
  networks for information integration** so the car handles **partially
  observable** scenarios, and **attention models to focus on relevant
  information**, reducing compute for embedded deployment. We take the
  attention idea — a learned attention pooling over the 4-frame window, so
  the policy weights the frames that matter and the model stays small — and
  the partial-observability framing: the window is our information
  integration over time. Two honest notes from the paper: their RNN is
  specifically an **LSTM** (in DRQN form), which is now built as
  `train_v21i_lstm.py`; and they prefer **glimpse/action networks**
  over a post-CNN attention filter, because a filter does not reduce
  compute on raw images. Our input is a 79-dim feature vector, not pixels,
  so attention over 4 frame embeddings is cheap by construction and serves
  the same "focus on relevant information" purpose without the compute
  cost. (The 4-frame window also keeps PPO's minibatch shuffling valid,
  which a recurrent policy would break without sequence handling.)

What stays OURS (unchanged from train_v21i.py):
- hand-built PPO (clipped surrogate, GAE, entropy bonus, LR decay, 4 epochs)
- the fixed reward (target-speed profile, TTC, lane, differentiated
  terminals, red/stop penalty -40, approach penalty on)
- the 79-dim engineered observation, continuous actions, fresh random
  weights every run, plain torch .pt checkpoints (policy + obs normalizer)

Usage (same as train_v21i.py, outputs are named v21i_<mode>_stacked):
  python train_v21i_stacked.py --mode only_rule --tag fixed --no-render
  python train_v21i_stacked.py --mode full_traffic --tag fixed --no-render
Evaluate with: python evaluate_fixed.py --mode only_rule --tag fixed --stacked
"""
import argparse
import json
import math
import random
import signal
import sys
import traceback
from collections import deque

import numpy as np
import torch
import torch.nn as nn

import carla_env
from train_v21i import (
    CHECKPOINT_FREQ,
    INIT_PEDAL_MEAN,
    INIT_PEDAL_STD,
    INIT_STEER_STD,
    LEARNING_RATE,
    LR_MIN_FRAC,
    N_STEPS,
    RolloutBuffer,
    RunningMeanStd,
    StatsTracker,
    _layer_init,
    _mlp,
    ppo_update,
    save_checkpoint,
)

N_FRAMES = 4            # Fayjie et al.: 4 consecutive frames as the input
FRAME_DIM = 79          # the env's observation size (same as train_v21i.py)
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
        self.buf = deque(
            [np.zeros(self.frame_dim, dtype=np.float32)] * (self.n_frames - 1)
            + [np.asarray(obs, dtype=np.float32)],
            maxlen=self.n_frames)
        return self.stack()

    def push(self, obs):
        self.buf.append(np.asarray(obs, dtype=np.float32))
        return self.stack()

    def stack(self):
        return np.concatenate(list(self.buf)).astype(np.float32)


class StackedAttentionActorCritic(nn.Module):
    """Actor-critic over a 4-frame observation window with attention pooling.

    Per-frame encoder (shared 79 -> 128 linear) -> learned attention over
    the 4 frames (El Sallab et al.: attend to the relevant information) ->
    weighted context -> separate actor/critic MLPs (256x256 Tanh, as in
    train_v21i.py) -> Gaussian policy (steer, pedal) + value head.

    Same interface as train_v21i.ActorCritic (act / value / evaluate /
    deterministic_action / state_dict), so ppo_update, save_checkpoint and
    evaluate_fixed.py work unchanged.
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
        """Mean action (used by evaluate_fixed.py); clipped by the caller."""
        with torch.no_grad():
            return self.action_mean(self.actor(self._context(obs_stack)))

    def value(self, obs_stack):
        with torch.no_grad():
            return self.value_head(
                self.critic(self._context(obs_stack))).squeeze(-1)

    def evaluate(self, obs_stack, action):
        """Log-prob, entropy and value of given (obs, action) pairs."""
        dist = self._dist(obs_stack)
        return (dist.log_prob(action).sum(-1), dist.entropy().sum(-1),
                self.value_head(self.critic(self._context(obs_stack))).squeeze(-1))


def main():
    torch.set_num_threads(1)

    parser = argparse.ArgumentParser()
    MODES = {
        "no_rule":      dict(traffic=0, pedestrians=0, rules=False),
        "only_rule":    dict(traffic=0, pedestrians=0, rules=True),
        "full_traffic": dict(traffic=15, pedestrians=20, rules=True),
    }
    parser.add_argument("--mode", required=True, choices=sorted(MODES),
                        help="no_rule | only_rule | full_traffic; outputs are named v21i_<mode>_stacked")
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
                        help="extra name suffix so a run doesn't overwrite another (e.g. 1m -> v21i_only_rule_stacked_1m)")
    parser.add_argument("--no-stop-signs", action="store_true",
                        help="stop signs observed but not enforced (outputs get a _nostop suffix)")
    parser.add_argument("--seed", type=int, default=None,
                        help="fix PPO/route randomness (same seed = same start for two versions)")
    parser.add_argument("--epochs", type=int, default=4,
                        help="PPO epochs per rollout (default 4; lower = less fitting to each rollout batch, higher = more reuse)")
    # NOTE: no --resume. Training always starts from fresh random weights;
    # pretrained models are not allowed, so no checkpoint is ever loaded.
    args = parser.parse_args()
    cfg = MODES[args.mode]
    NAME = (f"v21i_{args.mode}_stacked" + ("_nostop" if args.no_stop_signs else "")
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
    raw_dim = int(np.prod(raw_env.observation_space.shape))
    act_dim = int(np.prod(raw_env.action_space.shape))
    assert raw_dim == FRAME_DIM, f"env obs {raw_dim} != FRAME_DIM {FRAME_DIM}"
    print(f"raw_dim={raw_dim} stacked_dim={STACKED_DIM} act_dim={act_dim} "
          f"mode={args.mode} total_steps={args.steps} "
          f"(fresh run, no pretrained model)", flush=True)

    # Fresh policy + fresh obs normalizer (over the 316-dim stacked vector).
    # Nothing is loaded from disk.
    policy = StackedAttentionActorCritic(FRAME_DIM, N_FRAMES, act_dim)
    optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)
    normalizer = RunningMeanStd((STACKED_DIM,))
    stats = StatsTracker()
    log_f = open(LOG_FILE, "a")

    policy.train()
    obs, _ = raw_env.reset(seed=args.seed)
    frame_stack = FrameStack(FRAME_DIM, N_FRAMES)
    stack = frame_stack.reset(obs)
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
            buf = RolloutBuffer(N_STEPS, STACKED_DIM, act_dim)
            ep_rew, ep_len = 0.0, 0
            for _ in range(N_STEPS):
                normalizer.update(stack[None, :])
                stack_n = normalizer.normalize(stack)
                stack_t = torch.as_tensor(stack_n)
                action, log_prob, value = policy.act(stack_t)
                act = np.clip(action.numpy(), -1.0, 1.0)
                next_obs, reward, terminated, truncated, info = raw_env.step(act)
                done = terminated or truncated
                buf.add(stack_n, action.numpy(), log_prob.item(), reward, value.item(), terminated)  # v1a: unclipped action
                stats.on_step(info, done, ep_rew + reward, ep_len + 1)
                ep_rew += reward
                ep_len += 1
                total_steps += 1
                if done:
                    obs, _ = raw_env.reset()
                    stack = frame_stack.reset(obs)
                    ep_rew, ep_len = 0.0, 0
                else:
                    obs = next_obs
                    stack = frame_stack.push(obs)
                if total_steps >= end_steps:
                    break
            # Bootstrap value of the last observation (0 if it terminated).
            last_value = 0.0 if (done and terminated) else policy.value(
                torch.as_tensor(normalizer.normalize(stack))).item()
            adv, returns = buf.compute_gae(last_value)
            upd = ppo_update(policy, optimizer, buf, adv, returns,
                             n_epochs=args.epochs)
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
