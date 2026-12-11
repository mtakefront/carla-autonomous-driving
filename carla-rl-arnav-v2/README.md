# Final Version (carla-rl-arnav-v2)

Hand-built PyTorch PPO (MLP / LSTM / stacked) for CARLA Town10, based on Arnav's Dec-10 package
(`README-REWARD-FIX.md`: reward fixes F1-F10, 79-dim observation, rule penalty 40, TTC 1.0/4 s,
entropy 0.01, LR decay, 4 epochs). Run from this folder; it needs `agents/`, `hero.py`,
`spawn_vehicle.py` and the Python env from `../carla-rl/` (symlinked on Explorer).

## Changes on top of Arnav's package
1. **PPO log-prob fix** (`train_v21i.py`, `train_v21i_lstm.py`, `train_v21i_stacked.py`): the rollout
   buffer stores the *unclipped* sampled action, so the old and new log-probabilities refer to the same
   action. Before, the buffer stored the clipped action with the log-prob of the unclipped sample, so
   the PPO ratio was wrong on every saturated action (sharp-turn steering, full throttle/brake) and
   `approx_kl` came out negative, which disabled the `target_kl` early stop.
2. **Steep red line** (`carla_env.py`, option `red_line_overspeed_w`, trainers pass 10): within the last
   `target_stop_m` (2 m) before a red / stoppable-yellow line, where the target speed is 0, speed above
   the target costs x10 instead of x2 (floored at -1). Creeping over the line no longer pays almost as
   much as standing (1 km/h: +1.17 -> +0.83, 3 km/h: +1.00 -> 0, 5 km/h: +0.83 -> -0.83). Nothing changes
   outside the last 2 m. Test: `test_v2_steep.py`.
3. **Checkpoints and resume**: a checkpoint after every 10k steps (the old `% 10000` check never fired
   with 2048-step rollouts), the final save no longer crashes on an empty directory name,
   `--resume <ckpt.pt>` (model, optimizer, obs normalizer, step count) and `--lr-total N` (LR schedule
   length on resume; default: stay at the LR floor).
4. **Logs**: SB3-style tables are not used here (Arnav's printer); a `red_line_steps` diag counter is added.
5. **LSTM**: the action from the LSTM step is reshaped to (2,) for the env (training and `evaluate_fixed.py`).

## Usage
```
python train_v21i.py      --mode only_rule --tag NAME --steps 400000 --no-render
python train_v21i_lstm.py --mode only_rule --tag NAME --steps 400000 --no-render
python train_v21i.py --mode full_traffic --tag NAME --resume path/to/ckpt.pt --steps 300000 --no-render
python evaluate_fixed.py --mode only_rule [--lstm|--stacked] --model path/to/ckpt.pt --episodes 50 --no-render
python test_v2_steep.py && python test_reward.py
```

## Results so far (2026-12-10, training stats, last 25k steps)
Resumed from the original run's 200k checkpoints (`--lr-total 400000`), only_rule:
- MLP 380-400k: goal 90-92 %, red light 8-10 %, off-road 0 %
- LSTM 400-440k: goal 84-95 %, red light 2-3 %
(original code at the same steps: MLP 50-61 %, LSTM 60-91 %.)
Traffic (full_traffic) fine-tuning from these models and from Arnav's 500k traffic checkpoints was
still running at commit time. Deterministic evaluation of this version is still to be done.
