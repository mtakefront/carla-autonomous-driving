#!/usr/bin/env python3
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

N_FRAMES = 4
FRAME_DIM = 79
ENC_DIM = 128
STACKED_DIM = N_FRAMES * FRAME_DIM


# keeps the last 4 observations
class FrameStack:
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


# 4 frames go through an encoder, attention mixes them, then actor and critic
class StackedAttentionActorCritic(nn.Module):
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
        x = obs_stack.reshape(*obs_stack.shape[:-1], self.n_frames, self.frame_dim)
        h = self.encoder(x)
        scores = self.attn_scorer(h).squeeze(-1)
        w = torch.softmax(scores, dim=-1)
        return (w.unsqueeze(-1) * h).sum(dim=-2)

    # attention weight of each frame, only for looking at it
    def attention_weights(self, obs_stack):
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
        with torch.no_grad():
            dist = self._dist(obs_stack)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(-1)
            value = self.value_head(self.critic(self._context(obs_stack))).squeeze(-1)
        return action, log_prob, value

    def deterministic_action(self, obs_stack):
        with torch.no_grad():
            return self.action_mean(self.actor(self._context(obs_stack)))

    def value(self, obs_stack):
        with torch.no_grad():
            return self.value_head(
                self.critic(self._context(obs_stack))).squeeze(-1)

    def evaluate(self, obs_stack, action):
        dist = self._dist(obs_stack)
        return (dist.log_prob(action).sum(-1), dist.entropy().sum(-1),
                self.value_head(self.critic(self._context(obs_stack))).squeeze(-1))


# training loop for the stacked version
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
    parser.add_argument("--tag", default="",
                        help="extra name suffix so a run doesn't overwrite another (e.g. 1m -> v21i_only_rule_stacked_1m)")
    parser.add_argument("--no-stop-signs", action="store_true",
                        help="stop signs observed but not enforced (outputs get a _nostop suffix)")
    parser.add_argument("--seed", type=int, default=None,
                        help="fix PPO/route randomness (same seed = same start for two versions)")
    parser.add_argument("--epochs", type=int, default=4,
                        help="PPO epochs per rollout (default 4; lower = less fitting to each rollout batch, higher = more reuse)")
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
    raw_dim = int(np.prod(raw_env.observation_space.shape))
    act_dim = int(np.prod(raw_env.action_space.shape))
    assert raw_dim == FRAME_DIM, f"env obs {raw_dim} != FRAME_DIM {FRAME_DIM}"
    print(f"raw_dim={raw_dim} stacked_dim={STACKED_DIM} act_dim={act_dim} "
          f"mode={args.mode} total_steps={args.steps} "
          f"(fresh run, no pretrained model)", flush=True)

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
    completed = False
    try:
        while total_steps < args.steps:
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
                buf.add(stack_n, act, log_prob.item(), reward, value.item(), terminated)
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
                if total_steps >= args.steps:
                    break
            last_value = 0.0 if (done and terminated) else policy.value(
                torch.as_tensor(normalizer.normalize(stack))).item()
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
