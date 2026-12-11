#!/usr/bin/env python3
"""Offline tests for the LSTM model (no CARLA server).

Covers: hidden-state shapes/zero init, hidden state evolving over a
sequence, step-by-step vs whole-sequence forward consistency (the key
correctness check for the update), sequence splitting at episode ends,
a full PPO update over a synthetic on-policy rollout with stored hidden
states, and checkpoint save/load round-trip through
evaluate_fixed.load_policy(lstm=True).

Run with: ~/workspace/.venv/bin/python test_lstm.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import test_reward  # noqa: E402  (sets up carla/gymnasium/networkx stubs)
# The stubs are bare ModuleType objects with __spec__ = None; torch's lazy
# dynamo import (triggered when constructing an optimizer) calls
# find_spec() on loaded modules and raises ValueError on those. Give the
# stubs a spec so torch can be imported after them.
import importlib.machinery  # noqa: E402
for _name in ("carla", "gymnasium", "gymnasium.spaces", "networkx",
              "agents", "agents.navigation",
              "agents.navigation.global_route_planner",
              "agents.navigation.local_planner", "hero"):
    _mod = sys.modules.get(_name)
    if _mod is not None and getattr(_mod, "__spec__", None) is None:
        _mod.__spec__ = importlib.machinery.ModuleSpec(_name, loader=None)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import train_v21i as tv  # noqa: E402
import train_v21i_lstm as tl  # noqa: E402
import evaluate_fixed as ef  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    print("hidden state")
    policy = tl.LSTMActorCritic()
    h, c = policy.initial_state()
    check("initial state is zeros, shape (1, 1, 128)",
          tuple(h.shape) == (1, 1, 128) and tuple(c.shape) == (1, 1, 128)
          and float(h.abs().max()) == 0.0 and float(c.abs().max()) == 0.0)
    obs = torch.as_tensor(rng.normal(size=(6, 79)).astype(np.float32))
    h0, c0 = policy.initial_state()
    hh, cc = h0, c0
    with torch.no_grad():
        for t in range(6):
            _, _, _, hh, cc = policy.act(obs[t], hh, cc)
    check("hidden state evolves over a sequence",
          not torch.allclose(hh, h0) and not torch.allclose(cc, c0))

    print("step-by-step vs whole-sequence forward")
    with torch.no_grad():
        h0, c0 = policy.initial_state()
        hh, cc = h0, c0
        step_lp, step_val = [], []
        acts = []
        for t in range(6):
            a, lp, v, hh, cc = policy.act(obs[t], hh, cc)
            acts.append(a[0])  # act() returns a (1, 2) batch; store (2,)
            step_lp.append(lp.item())
            step_val.append(v.item())
        acts_t = torch.stack(acts)
        seq_lp, seq_ent, seq_val = policy.evaluate_sequence(
            obs, acts_t, h0, c0)
    check("sequence log_probs match step-by-step act()",
          np.allclose(seq_lp.numpy(), step_lp, atol=1e-5),
          f"max diff={np.abs(seq_lp.numpy() - np.array(step_lp)).max():.2e}")
    check("sequence values match step-by-step act()",
          np.allclose(seq_val.numpy(), step_val, atol=1e-5),
          f"max diff={np.abs(seq_val.numpy() - np.array(step_val)).max():.2e}")
    check("sequence entropy finite and > 0",
          bool(torch.isfinite(seq_ent).all()) and float(seq_ent.mean()) > 0,
          f"entropy={float(seq_ent.mean()):.4f}")
    with torch.no_grad():
        m1, _, _ = policy.deterministic_action(obs[0], h0, c0)
        m2, _, _ = policy.deterministic_action(obs[0], h0, c0)
    check("deterministic action is deterministic",
          torch.allclose(m1, m2))
    with torch.no_grad():
        m3, _, _ = policy.deterministic_action(obs[0], hh, cc)
    check("same obs, different hidden state -> different action",
          not torch.allclose(m1, m3),
          "hidden state would be ignored if this failed")

    print("sequence splitting")
    dones = np.zeros(10, dtype=bool)
    dones[2] = True
    dones[5] = True
    check("splits at dones, none spans a done, max len 4",
          tl.split_sequences(dones, 4) == [(0, 3), (3, 6), (6, 10)],
          f"got {tl.split_sequences(dones, 4)}")
    check("long run without dones is capped at max_len",
          tl.split_sequences(np.zeros(10, dtype=bool), 4)
          == [(0, 4), (4, 8), (8, 10)],
          f"got {tl.split_sequences(np.zeros(10, dtype=bool), 4)}")

    print("ppo update on a synthetic on-policy rollout")
    n = 256
    buf = tl.LSTMBuffer(n, 79, 2)
    obs_np = np.clip(rng.normal(size=(n, 79)), -10, 10).astype(np.float32)
    hh, cc = policy.initial_state()
    with torch.no_grad():
        for t in range(n):
            a, lp, v, hn, cn = policy.act(torch.as_tensor(obs_np[t]), hh, cc)
            # Fake an episode end mid-rollout: hidden state must reset there.
            done = (t == 100)
            buf.add(obs_np[t], a.numpy(), lp.item(),
                    float(rng.normal() * 0.5), v.item(), done, hh, cc, done)
            hh, cc = (policy.initial_state() if done else (hn, cn))
    adv, returns = buf.compute_gae(last_value=0.0)
    opt = torch.optim.Adam(policy.parameters(), lr=1e-4)
    params_before = [p.clone() for p in policy.parameters()]
    upd = tl.ppo_update_lstm(policy, opt, buf, adv, returns, n_epochs=4)
    check("update runs 4 epochs", upd["epochs"] == 4,
          f"epochs={upd['epochs']}")
    check("update losses/KL finite",
          all(np.isfinite([upd["policy_loss"], upd["value_loss"],
                           upd["entropy"], upd["approx_kl"]])),
          f"policy_loss={upd['policy_loss']:.4f} kl={upd['approx_kl']:.4f}")
    check("update changes the policy",
          any(not torch.equal(a, b) for a, b in
              zip(params_before, policy.parameters())))
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"  info policy parameters: {n_params}")

    print("checkpoint round-trip (lstm)")
    norm = tv.RunningMeanStd((79,))
    for o in rng.normal(size=(50, 79)).astype(np.float32):
        norm.update(o[None, :])
    tv.save_checkpoint(policy, opt, norm, 250000, "/tmp/test_lstm_ckpt.pt",
                       "v21i_only_rule_lstm_fixed")
    p2, n2, ckpt = ef.load_policy("/tmp/test_lstm_ckpt.pt", 79, 2, lstm=True)
    check("loaded checkpoint is the LSTM model",
          isinstance(p2, tl.LSTMActorCritic))
    check("normalizer round-trips",
          np.allclose(n2.mean, norm.mean) and np.allclose(n2.var, norm.var)
          and n2.count == norm.count)
    with torch.no_grad():
        h0, c0 = policy.initial_state()
        m1, _, _ = policy.deterministic_action(
            torch.as_tensor(norm.normalize(obs_np[:1])), h0, c0)
        h0b, c0b = p2.initial_state()
        m2, _, _ = p2.deterministic_action(
            torch.as_tensor(n2.normalize(obs_np[:1])), h0b, c0b)
    check("loaded policy gives identical deterministic actions",
          torch.allclose(m1, m2), f"max diff={(m1 - m2).abs().max().item():.2e}")

    print()
    if FAILS:
        print(f"FAILED: {', '.join(FAILS)}")
        sys.exit(1)
    print("ALL LSTM CHECKS PASSED")


if __name__ == "__main__":
    main()
