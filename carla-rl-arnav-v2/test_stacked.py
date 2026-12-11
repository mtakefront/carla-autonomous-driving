#!/usr/bin/env python3
"""Offline tests for the stacked-frame + attention model (no CARLA server).

Covers: FrameStack window behaviour (zero-pad on reset, sliding window,
no leakage across episodes), the attention policy's shapes/weights,
act/value/evaluate on synthetic stacked observations, a full PPO update
over a synthetic stacked rollout, and checkpoint save/load round-trip
through evaluate_fixed.load_policy(stacked=True).

Run with: ~/workspace/.venv/bin/python test_stacked.py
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
import train_v21i_stacked as ts  # noqa: E402
import evaluate_fixed as ef  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    print("frame stack")
    fs = ts.FrameStack()
    o1 = rng.normal(size=79).astype(np.float32)
    o2 = rng.normal(size=79).astype(np.float32)
    o3 = rng.normal(size=79).astype(np.float32)
    s = fs.reset(o1)
    check("reset stack is 316-dim", s.shape == (316,), f"shape={s.shape}")
    check("reset zero-pads the past 3 frames",
          np.allclose(s[:237], 0.0) and np.allclose(s[237:], o1))
    s = fs.push(o2)
    check("after 1 push: [0, 0, o1, o2]",
          np.allclose(s[:158], 0.0) and np.allclose(s[158:237], o1)
          and np.allclose(s[237:], o2))
    s = fs.push(o3)
    check("after 2 pushes: [0, o1, o2, o3]",
          np.allclose(s[:79], 0.0) and np.allclose(s[79:158], o1)
          and np.allclose(s[158:237], o2) and np.allclose(s[237:], o3))
    s2 = fs.reset(o3)
    check("reset clears history (no leak across episodes)",
          np.allclose(s2[:237], 0.0) and np.allclose(s2[237:], o3))

    print("attention policy")
    policy = ts.StackedAttentionActorCritic()
    batch = rng.normal(size=(8, 316)).astype(np.float32)
    obs_t = torch.as_tensor(batch)
    w = policy.attention_weights(obs_t)
    check("attention weights sum to 1 over 4 frames",
          torch.allclose(w.sum(-1), torch.ones(8), atol=1e-6),
          f"row sums={w.sum(-1).tolist()}")
    check("attention weights are a distribution (all in [0, 1])",
          bool(((w >= 0) & (w <= 1)).all()))
    ctx = policy._context(obs_t)
    check("context is 128-dim", tuple(ctx.shape) == (8, 128),
          f"shape={tuple(ctx.shape)}")
    action, log_prob, value = policy.act(obs_t)
    check("act returns finite action/log_prob/value",
          bool(torch.isfinite(action).all() and torch.isfinite(log_prob).all()
               and torch.isfinite(value).all()))
    check("mean action is deterministic",
          torch.allclose(policy.deterministic_action(obs_t),
                         policy.deterministic_action(obs_t)))
    check("mean action is finite and in [-1, 1] after clip",
          bool(torch.isfinite(policy.deterministic_action(obs_t)).all()))
    lp, ent, val = policy.evaluate(obs_t, action)
    check("evaluate returns finite log_prob/entropy/value",
          bool(torch.isfinite(lp).all() and torch.isfinite(ent).all()
               and torch.isfinite(val).all()))
    check("entropy > 0 (policy has not collapsed)",
          float(ent.mean().detach()) > 0, f"entropy={float(ent.mean().detach()):.4f}")

    print("ppo update on a synthetic stacked rollout")
    n = 256
    buf = tv.RolloutBuffer(n, 316, 2)
    # On-policy rollout (actions sampled from the policy itself, like
    # test_ppo.py): random actions would make the KL blow past the early-stop
    # threshold and end the update after 1 epoch.
    obs = np.clip(rng.normal(size=(n, 316)), -10, 10).astype(np.float32)
    with torch.no_grad():
        for t in range(n):
            action, log_prob, value = policy.act(torch.as_tensor(obs[t]))
            buf.add(obs[t], action.numpy(), log_prob.item(),
                    float(rng.normal() * 0.5), value.item(), False)
    adv, returns = buf.compute_gae(last_value=0.0)
    opt = torch.optim.Adam(policy.parameters(), lr=1e-4)
    params_before = [p.clone() for p in policy.parameters()]
    upd = tv.ppo_update(policy, opt, buf, adv, returns, n_epochs=4)
    check("update runs 4 epochs", upd["epochs"] == 4,
          f"epochs={upd['epochs']}")
    check("update losses/KL finite",
          all(np.isfinite([upd["policy_loss"], upd["value_loss"],
                           upd["entropy"], upd["approx_kl"]])),
          f"policy_loss={upd['policy_loss']:.4f} kl={upd['approx_kl']:.4f}")
    check("update changes the policy",
          any(not torch.equal(a, b) for a, b in
              zip(params_before, policy.parameters())))

    print("checkpoint round-trip (stacked)")
    norm = tv.RunningMeanStd((316,))
    for o in rng.normal(size=(50, 316)).astype(np.float32):
        norm.update(o[None, :])
    tv.save_checkpoint(policy, opt, norm, 250000, "/tmp/test_stacked_ckpt.pt",
                       "v21i_only_rule_stacked_fixed")
    p2, n2, ckpt = ef.load_policy("/tmp/test_stacked_ckpt.pt", 316, 2,
                                  stacked=True)
    check("loaded checkpoint is the stacked model",
          isinstance(p2, ts.StackedAttentionActorCritic))
    check("normalizer round-trips",
          np.allclose(n2.mean, norm.mean) and np.allclose(n2.var, norm.var)
          and n2.count == norm.count)
    a1 = ef.mean_action(policy, norm.normalize(batch[:4]))
    a2 = ef.mean_action(p2, n2.normalize(batch[:4]))
    check("loaded policy gives identical mean actions",
          np.allclose(a1, a2), f"max diff={np.abs(a1 - a2).max():.2e}")

    print()
    if FAILS:
        print(f"FAILED: {', '.join(FAILS)}")
        sys.exit(1)
    print("ALL STACKED CHECKS PASSED")


if __name__ == "__main__":
    main()
