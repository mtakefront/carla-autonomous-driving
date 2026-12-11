#!/usr/bin/env python3
"""Rollout-buffer action test for all three trainers (train_mlp.py, train_lstm.py, train_stacked.py).

The buffer must store the UNCLIPPED sampled action (the one its log-prob belongs to);
only the env gets the clipped copy. Storing the clipped action would make the PPO ratio
new_logp(stored) / old_logp wrong on every saturated action (sharp steering, full
throttle/brake) and approx_kl negative, which disables the target_kl early stop.

Checks per trainer:
  1. source: the training loop stores the unclipped action (no `buf.add(..., act, ...)`);
  2. numeric: with the pedal mean near +1 many samples fall outside [-1, 1];
     at unchanged weights the ratio is exactly 1 for every stored (unclipped) action,
     while clipped storage would give a wrong ratio on the clipped ones.
No CARLA server needed:  python test_ppo_buffer.py
"""
import os
import sys

import numpy as np

from helpers import ROOT, check, finish  # noqa: E402  (helpers first: carla_env import stubs)
import torch  # noqa: E402
import train_mlp  # noqa: E402
import train_lstm  # noqa: E402
import train_stacked  # noqa: E402

def ratios(sample, logp):
    """sample() -> (inputs, action, old_logp) for N steps; logp(inputs, actions) -> new log-probs."""
    acts, olds, ins = [], [], []
    for _ in range(400):
        x, a, lp = sample()
        ins.append(x); acts.append(a); olds.append(lp)
    acts = np.array(acts, dtype=np.float32); olds = np.array(olds, dtype=np.float32)
    clipped = np.abs(acts).max(1) > 1.0
    r_fix = np.exp(logp(ins, acts) - olds)
    r_bug = np.exp(logp(ins, np.clip(acts, -1, 1)) - olds)
    return clipped, r_fix, r_bug


def numeric(name, clipped, r_fix, r_bug):
    """Checks the ratio for one trainer: exactly 1 for stored unclipped actions at unchanged
    weights, and visibly wrong if the clipped action had been stored.
    """
    print(f"  info {name}: {clipped.sum()} of {len(clipped)} sampled actions outside [-1, 1]")
    check(f"{name}: ratio = 1 for every stored action at unchanged weights",
          np.allclose(r_fix, 1.0, atol=1e-4), f"max |ratio-1| = {np.abs(r_fix - 1).max():.2e}")
    check(f"{name}: clipped storage would give a wrong ratio",
          clipped.any() and np.abs(r_bug[clipped] - 1).mean() > 0.01,
          f"mean |ratio-1| on clipped = {np.abs(r_bug[clipped] - 1).mean():.3f}")


def main():
    """Runs the buffer checks for the MLP, stacked and LSTM trainers; returns the exit code."""
    torch.manual_seed(0)
    np.random.seed(0)
    print("PPO rollout buffer: unclipped actions (no CARLA server):")

    # 1. Source checks.
    for fname, good in (("train_mlp.py", "buf.add(obs_n, action.numpy(),"),
                        ("train_lstm.py", "buf.add(obs_n, action.numpy().reshape(-1),"),
                        ("train_stacked.py", "buf.add(stack_n, action.numpy(),")):
        src = open(os.path.join(ROOT, fname)).read()
        check(f"{fname}: stores the unclipped action",
              good in src and "buf.add(obs_n, act," not in src and "buf.add(stack_n, act," not in src)

    # 2. Numeric checks.
    # MLP
    p = train_mlp.ActorCritic(obs_dim=79, act_dim=2)
    with torch.no_grad():
        p.action_mean.bias[1] = 0.95
    def s_mlp():
        """One MLP sample: (input, unclipped action, its log-prob)."""
        x = torch.as_tensor(np.random.randn(79).astype(np.float32))
        a, lp, _ = p.act(x)
        return x, a.numpy(), lp.item()
    def lp_mlp(xs, acts):
        """MLP log-probs of the stored actions."""
        with torch.no_grad():
            return p.evaluate(torch.stack(xs), torch.as_tensor(acts))[0].numpy()
    numeric("MLP", *ratios(s_mlp, lp_mlp))

    # Stacked
    ps = train_stacked.StackedAttentionActorCritic(train_stacked.FRAME_DIM, train_stacked.N_FRAMES, 2)
    with torch.no_grad():
        ps.action_mean.bias[1] = 0.95
    def s_st():
        """One stacked-model sample: (input, unclipped action, its log-prob)."""
        x = torch.as_tensor(np.random.randn(train_stacked.STACKED_DIM).astype(np.float32))
        a, lp, _ = ps.act(x)
        return x, a.numpy(), lp.item()
    def lp_st(xs, acts):
        """Stacked-model log-probs of the stored actions."""
        with torch.no_grad():
            return ps.evaluate(torch.stack(xs), torch.as_tensor(acts))[0].numpy()
    numeric("Stacked", *ratios(s_st, lp_st))

    # LSTM (one step from a fixed hidden state; log-prob recomputed from the same step)
    pl = train_lstm.LSTMActorCritic(79, 2)
    with torch.no_grad():
        pl.action_mean.bias[1] = 0.95
    h0, c0 = pl.initial_state()
    def s_l():
        """One LSTM sample from a fixed hidden state: (input, unclipped action, its log-prob)."""
        x = torch.as_tensor(np.random.randn(79).astype(np.float32))
        a, lp, _, _, _ = pl.act(x, h0, c0)
        return x, a.numpy().reshape(-1), lp.item()
    def lp_l(xs, acts):
        """LSTM log-probs of the stored actions, each from the same fixed hidden state."""
        out = []
        with torch.no_grad():
            for x, a in zip(xs, acts):
                hidden, _, _ = pl._step(x, h0, c0)
                out.append(pl._dist(hidden).log_prob(torch.as_tensor(a).reshape(1, -1)).sum(-1).item())
        return np.array(out, dtype=np.float32)
    numeric("LSTM", *ratios(s_l, lp_l))

    return finish("PPO BUFFER")


if __name__ == "__main__":
    sys.exit(main())
