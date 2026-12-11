#!/usr/bin/env python3
"""Tests for the MLP PPO trainer (train_mlp.py). No CARLA server needed.

The buffer's unclipped-action rule has its own test: test_ppo_buffer.py.
    python test_mlp.py      # exit code 0 = every check passed
"""
import os
import sys
import tempfile

import numpy as np

from helpers import ROOT, check, finish  # noqa: E402  (helpers first: carla_env import stubs)
import torch  # noqa: E402
import train_mlp as tv  # noqa: E402

def main():
    """Runs the MLP trainer checks; returns the exit code."""
    print("MLP PPO tests (synthetic data, no CARLA server):")
    torch.manual_seed(0)
    np.random.seed(0)
    src = open(os.path.join(ROOT, "train_mlp.py")).read()

    # 1. Resume: flag defined, loads model + optimizer + normalizer + step count.
    check("--resume flag defined", 'add_argument("--resume"' in src)
    check("--lr-total flag defined", 'add_argument("--lr-total"' in src)
    check("resume loads model, optimizer and obs normalizer",
          'policy.load_state_dict(ck["model"])' in src
          and 'optimizer.load_state_dict(ck["optimizer"])' in src
          and 'ck["obs_rms"]' in src)

    # 2. Policy init (starting point).
    policy = tv.ActorCritic(obs_dim=79, act_dim=2)
    check("log_std init = log(0.35) both actions",
          torch.allclose(policy.log_std.detach(),
                         torch.tensor([np.log(0.35), np.log(0.35)], dtype=torch.float32)))
    check("action mean bias = [0.0, 0.4]",
          torch.allclose(policy.action_mean.bias.detach(), torch.tensor([0.0, 0.4])))

    # 3. Observation normalizer.
    rms = tv.RunningMeanStd((79,))
    rms.update(np.random.randn(500, 79) * 2 + 5)
    check("obs mean ~5 after update", abs(rms.mean.mean() - 5.0) < 0.5)
    check("obs var ~4 after update", abs(rms.var.mean() - 4.0) < 0.5)
    check("normalized output clipped to [-10, 10]",
          np.abs(rms.normalize(np.array([[1e6] * 79]))).max() <= 10.0)

    # 4. Synthetic rollout -> GAE -> PPO update (unclipped actions stored, as in training).
    buf = tv.RolloutBuffer(tv.N_STEPS, 79, 2)
    o = np.clip(np.random.randn(tv.N_STEPS, 79), -10, 10).astype(np.float32)
    with torch.no_grad():
        for t in range(tv.N_STEPS):
            a, lp, v = policy.act(torch.as_tensor(o[t]))
            buf.add(o[t], a.numpy(), lp.item(), float(np.random.randn() * 0.5), v.item(), False)
    adv, returns = buf.compute_gae(last_value=0.0)
    check("GAE advantages and returns finite", np.isfinite(adv).all() and np.isfinite(returns).all())
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    opt = torch.optim.Adam(policy.parameters(), lr=tv.LEARNING_RATE)
    upd = tv.ppo_update(policy, opt, buf, adv, returns)
    max_delta = max((policy.state_dict()[k] - before[k]).abs().max().item() for k in before)
    print(f"  info update: epochs={upd['epochs']} approx_kl={upd['approx_kl']:.4f} "
          f"clip_frac={upd['clip_frac']:.3f}")
    check("losses finite", all(np.isfinite([upd["policy_loss"], upd["value_loss"],
                                             upd["entropy"], upd["approx_kl"]])))
    check("policy parameters changed", max_delta > 1e-6, f"max |delta|={max_delta:.2e}")
    check("approx_kl finite and < 1.5 * target_kl",
          np.isfinite(upd["approx_kl"]) and upd["approx_kl"] < 1.5 * tv.TARGET_KL,
          f"kl={upd['approx_kl']:.4f}")

    # 5. Checkpoint save + load (resume path) round-trip.
    with tempfile.TemporaryDirectory() as d:
        ckpt = os.path.join(d, "ckpt.pt")
        tv.save_checkpoint(policy, opt, rms, 123456, ckpt, "test")
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        check("checkpoint keys", set(ck) >= {"model", "optimizer", "obs_rms", "total_timesteps", "name", "format"})
        check("checkpoint step recorded", ck["total_timesteps"] == 123456)
        p2 = tv.ActorCritic(obs_dim=79, act_dim=2)
        p2.load_state_dict(ck["model"])
        o2 = torch.as_tensor(o[:16])
        with torch.no_grad():
            same = torch.allclose(policy._dist(o2).mean, p2._dist(o2).mean)
        check("loaded policy gives identical mean actions", same)
        n2 = tv.RunningMeanStd((79,))
        n2.mean, n2.var, n2.count = ck["obs_rms"]["mean"], ck["obs_rms"]["var"], ck["obs_rms"]["count"]
        check("loaded normalizer gives identical output",
              np.allclose(n2.normalize(o[:4]), rms.normalize(o[:4])))
        check("final save works with a bare file name (no directory part)",
              _bare_save_ok(policy, opt, rms, d))

    return finish("MLP")


def _bare_save_ok(policy, opt, rms, d):
    """True if save_checkpoint works with a file name without a folder (the final model)."""
    cwd = os.getcwd()
    try:
        os.chdir(d)
        tv.save_checkpoint(policy, opt, rms, 1, "bare_name.pt", "test")
        return os.path.exists(os.path.join(d, "bare_name.pt"))
    except Exception:
        return False
    finally:
        os.chdir(cwd)


if __name__ == "__main__":
    sys.exit(main())
