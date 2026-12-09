#!/usr/bin/env python3
"""Smoke tests for the hand-built PPO in train_v21i.py (SB3-free edition).

No CARLA server, no env: the policy / normalizer / GAE / PPO update are
exercised on synthetic rollout data. train_v21i.py imports carla_env at
module level, so the same import stubs as test_reward.py are needed --
importing test_reward sets them up (its __main__ guard keeps it from
running). Requires torch (CPU wheel is fine):
    ~/workspace/.venv/bin/python test_ppo.py
Exit code 0 = every check passed.
"""
import os
import sys

import numpy as np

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
import torch  # noqa: E402
import train_v21i as tv  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def main():
    print("hand-built PPO smoke test (synthetic rollout, no CARLA server):")
    torch.manual_seed(0)
    np.random.seed(0)

    # 1. No Stable Baselines anywhere in the imported module.
    check("stable_baselines3 not imported",
          "stable_baselines3" not in sys.modules)
    src = open(os.path.join(HERE, "train_v21i.py")).read()
    check("no stable_baselines3 import in source",
          "from stable_baselines3" not in src
          and "import stable_baselines3" not in src)
    def _only_in_comments(word):
        return all(l.strip().startswith("#")
                   for l in src.splitlines() if word in l)

    check("VecNormalize only in removal comments, never used",
          _only_in_comments("VecNormalize") and "VecNormalize(" not in src)
    check("no torch.load / load_state_dict (no checkpoint loading)",
          "torch.load" not in src and "load_state_dict" not in src)
    check("PPO.load only in removal comments, never used",
          _only_in_comments("PPO.load"))

    # 2. --resume is gone: no such flag is defined anywhere in the script
    # (only mentioned in removal comments). NOTE: running the script as a
    # subprocess would fail at the carla_env import here (no CARLA on this
    # machine), exactly as the SB3 original would -- so this is a source
    # check, and the import check in step 1 covers the module itself.
    check("--resume flag not defined (only in removal comments)",
          _only_in_comments("--resume")
          and 'add_argument("--resume"' not in src)

    # 3. Policy construction matches the SB3 version's starting point.
    policy = tv.ActorCritic(obs_dim=79, act_dim=2)
    check("log_std init = log(0.35) both actions",
          torch.allclose(policy.log_std.detach(),
                         torch.tensor([np.log(0.35), np.log(0.35)],
                                      dtype=torch.float32)),
          f"log_std={policy.log_std.detach().tolist()}")
    check("action mean bias = [0.0, 0.4] (steer 0, pedal +0.4)",
          torch.allclose(policy.action_mean.bias.detach(),
                         torch.tensor([0.0, 0.4], dtype=torch.float32)),
          f"bias={policy.action_mean.bias.detach().tolist()}")
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"  info policy parameters: {n_params}")

    # 4. RunningMeanStd: fresh normalizer converges and clips.
    rms = tv.RunningMeanStd((79,))
    rms.update(np.random.randn(500, 79) * 2 + 5)
    check("obs mean ~5 after update",
          abs(rms.mean.mean() - 5.0) < 0.5, f"mean={rms.mean.mean():.2f}")
    check("obs var ~4 after update",
          abs(rms.var.mean() - 4.0) < 0.5, f"var={rms.var.mean():.2f}")
    check("normalized output clipped to [-10, 10]",
          np.abs(rms.normalize(np.array([[1e6] * 79]))).max() <= 10.0)

    # 5. Synthetic rollout -> GAE -> PPO update.
    buf = tv.RolloutBuffer(tv.N_STEPS, 79, 2)
    obs = np.clip(np.random.randn(tv.N_STEPS, 79), -10, 10).astype(np.float32)
    with torch.no_grad():
        for t in range(tv.N_STEPS):
            action, log_prob, value = policy.act(torch.as_tensor(obs[t]))
            buf.add(obs[t], action.numpy(), log_prob.item(),
                    float(np.random.randn() * 0.5), value.item(), False)
    adv, returns = buf.compute_gae(last_value=0.0)
    check("GAE advantages finite", np.isfinite(adv).all())
    check("GAE returns finite", np.isfinite(returns).all())
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    opt = torch.optim.Adam(policy.parameters(), lr=tv.LEARNING_RATE)
    upd = tv.ppo_update(policy, opt, buf, adv, returns)
    after = policy.state_dict()
    max_delta = max((after[k] - before[k]).abs().max().item() for k in before)
    print(f"  info update: epochs={upd['epochs']} policy_loss={upd['policy_loss']:.4f} "
          f"value_loss={upd['value_loss']:.4f} entropy={upd['entropy']:.4f} "
          f"approx_kl={upd['approx_kl']:.4f} clip_frac={upd['clip_frac']:.3f}")
    check("losses finite",
          all(np.isfinite([upd["policy_loss"], upd["value_loss"],
                           upd["entropy"], upd["approx_kl"]])))
    check("policy parameters changed by the update", max_delta > 1e-6,
          f"max |delta|={max_delta:.2e}")
    check("approx_kl finite and < 1.5 * target_kl (early stop works)",
          np.isfinite(upd["approx_kl"]) and upd["approx_kl"] < 1.5 * tv.TARGET_KL,
          f"kl={upd['approx_kl']:.4f}")

    # 6. Checkpoint save (torch state_dict only) round-trips.
    ckpt = "/tmp/test_ppo_ckpt.pt"
    tv.save_checkpoint(policy, opt, rms, 2048, ckpt, "test")
    payload = torch.load(ckpt, weights_only=False)
    check("checkpoint has model/optimizer/obs_rms/meta, no SB3 objects",
          set(payload) >= {"model", "optimizer", "obs_rms",
                           "total_timesteps", "name", "format"})
    check("checkpoint total_timesteps recorded",
          payload["total_timesteps"] == 2048)

    print()
    if FAILS:
        print(f"FAILED: {len(FAILS)} check(s): {', '.join(FAILS)}")
        return 1
    print("ALL PPO CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
