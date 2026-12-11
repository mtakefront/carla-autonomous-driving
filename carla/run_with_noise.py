#!/usr/bin/env python3
"""Run a trainer with observation noise ON, without editing its OBS_NOISE constant
(so nothing else started later picks the noise up by accident).
  cd carla-rl && python -u ../carla/run_with_noise.py train_mlp.py --mode no_rule --steps 500000 --no-render
Outputs get the _noise suffix (e.g. no_rule_mlp_noise.jsonl, checkpoints/no_rule_mlp_noise/,
no_rule_mlp_noise_0k-500k.pt)."""
import importlib, os, sys
sys.path.insert(0, os.getcwd())
trainer = sys.argv[1]
sys.argv = sys.argv[1:]
mod = importlib.import_module(os.path.splitext(os.path.basename(trainer))[0])
mod.OBS_NOISE = True
print(f"run_with_noise: {trainer} with OBS_NOISE=True", flush=True)
mod.main()
