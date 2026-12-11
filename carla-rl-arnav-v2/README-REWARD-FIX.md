# CARLA reward fix — full updated files (v21i-fixed)

Fixed copies of `carla_env.py` and `train_v21i.py` from
[mtakefront/carla-autonomous-driving](https://github.com/mtakefront/carla-autonomous-driving)
(HEAD `137a39c`), implementing every fix from the reward evaluation
(`~/workspace/carla-reward-fix-proposal.py`).

**The read-only clone at `~/workspace/carla-autonomous-driving` was not touched.**
These files live here so you can review, test, and copy them over when ready.

## Files

| File | What it is |
|---|---|
| `carla_env.py` | Complete env with all fixes integrated (2,173 lines) |
| `train_v21i.py` | Complete training script — **hand-built PPO in pure PyTorch, no Stable Baselines, no pretrained models** (bonuses 5, reward normalization off) |
| `test_reward.py` | Reward-logic tests — run with `python3 test_reward.py`, no CARLA server needed |
| `test_ppo.py` | PPO smoke tests (synthetic rollout, no CARLA server) — run with `~/workspace/.venv/bin/python test_ppo.py` |
| `test_observations.py` | Policy + reward on a set of 8 observations (79 floats each) — run with `~/workspace/.venv/bin/python test_observations.py` |
| `train_v21i_stacked.py` | **Stacked-frame + attention model** (Dec 10): 4-frame observation window with learned attention pooling; same hand-built PPO, same fixed reward. See the section below. |
| `test_stacked.py` | Tests for the stacked model (frame window, attention, PPO update, checkpoint round-trip) — run with `~/workspace/.venv/bin/python test_stacked.py` |
| `train_v21i_lstm.py` | **LSTM model** (Dec 10): per-frame encoder → 1-layer LSTM (hidden 128) → actor/critic; sequence-based PPO update. See the section below. |
| `test_lstm.py` | Tests for the LSTM model (hidden state, sequence forward consistency, sequence splitting, PPO update, checkpoint round-trip) — run with `~/workspace/.venv/bin/python test_lstm.py` |
| `evaluate_fixed.py` | **SB3-free evaluation**: loads a `.pt` checkpoint (policy + obs normalizer), deterministic mean action, fixed-seed routes, fixed reward settings; writes one CSV row per run. Replaces `evaluate_v21i.py`, which loads SB3 `.zip` + VecNormalize `.pkl` and uses the old reward settings. Use `--stacked` for stacked checkpoints, `--lstm` for LSTM checkpoints. |
| `README.md` | This file |
| `CARLA-Reward-Fix-Proposed-Changes.pdf` | Full write-up: verdict, log evidence, before/after per fix. NOTE: its "Training config" section (VecNormalize + resume example) predates the SB3-free rewrite and is superseded by the section below. |
| `CARLA-Reward-Fix-Diff.pdf` | Color diff (green added / red removed) vs the upstream originals |

## How to use

```bash
# 1. Run the tests first (no simulator needed)
python3 test_reward.py                              # expect: ALL CHECKS PASSED
~/workspace/.venv/bin/python test_ppo.py            # expect: ALL PPO CHECKS PASSED
~/workspace/.venv/bin/python test_observations.py   # expect: ALL OBSERVATION CHECKS PASSED
~/workspace/.venv/bin/python test_stacked.py        # expect: ALL STACKED CHECKS PASSED
~/workspace/.venv/bin/python test_lstm.py           # expect: ALL LSTM CHECKS PASSED

# 2. Copy the code files over the repo's versions when ready
cp carla_env.py train_v21i.py train_v21i_stacked.py train_v21i_lstm.py test_reward.py test_ppo.py test_observations.py test_stacked.py test_lstm.py evaluate_fixed.py /path/to/carla-autonomous-driving/carla-rl/

# 3. Train with --tag fixed so outputs don't overwrite the v21i models
python train_v21i.py --mode only_rule --tag fixed --no-render ...

# 3b. Or train the stacked-frame + attention model instead (same flags)
python train_v21i_stacked.py --mode only_rule --tag fixed --no-render ...

# 3c. Or train the LSTM model instead (same flags)
python train_v21i_lstm.py --mode only_rule --tag fixed --no-render ...

# 4. Evaluate a checkpoint (no SB3): deterministic, fixed-seed routes
python evaluate_fixed.py --mode only_rule --tag fixed --no-render
python evaluate_fixed.py --mode full_traffic --tag fixed --model checkpoints/v21i_full_traffic_fixed/ppo_v21i_full_traffic_fixed_250000.pt --no-render
python evaluate_fixed.py --mode only_rule --tag fixed --stacked --no-render   # stacked checkpoint
python evaluate_fixed.py --mode only_rule --tag fixed --lstm --no-render      # LSTM checkpoint
```

## The fixes

### F1 — Stuck cliff: waiting exemption is now the whole view (the big one)
- **Where:** `carla_env.py`, `step()` waiting rule (~line 1905).
- **Before:** waiting at a red/yellow counted only within `light_wait_m` (15 m) of
  the line, before a stop sign only within `stop_free_m`. Stop 1 m too far back
  and a legal wait became a −30 "stuck" termination after 10 s.
- **After:** waiting counts whenever the next control ahead is red/yellow/stop
  within `CONTROL_VIEW_M` (50 m). `light_wait_m` / `stop_free_m` are retained
  for API compatibility but no longer gate waiting. Positioning is still enforced
  by the reward (F2 + target speed), just not by termination.
- **Evidence:** v21g log — stuck 41.2% of episodes in the final window, 95 of 170
  `[fail]` lines; red-light fails cluster at red@15.2–17.6 m, mean stop 14.9 m.

### F2 — Graded stand penalty replaces the hard `term = -1` switch
- **Where:** `carla_env.py`, `_reward_parts()` (target-speed block).
- **Before:** standing still >10 m from a red forced the target-speed term to −1
  (a 1.5/step cliff at 10 m). The `stop_stand_penalty` / `light_stand_penalty`
  flags are now superseded (kept for API compatibility).
- **After:** standing still before a red/yellow/stop costs `−0.6 · min((d−10)/20, 1)`
  per step: 0 at 10 m, −0.21 at 17 m, −0.6 at 30 m+. Queuing behind a moving
  vehicle is exempt.

### F3 — Off-lane now costs −0.80/step instead of 0
- **Where:** `carla_env.py`, `_lane_cost()` (~line 1371).
- **Before:** `_lane_offset` returns `(0, 0)` when the waypoint is `None`, so the
  lane cost was exactly 0 off the road; only the −30 termination pushed back.
- **After:** `_lane_cost(None)` returns `OFF_LANE_COST` (0.8), more than the worst
  on-lane cost. Note: off-lane also ends the episode, so in practice this is
  charged on the terminal step alongside the −30 off-road terminal.

### F4 — Terminal penalties are differentiated (was: everything −30)
- **Where:** `carla_env.py`, `_on_collision()` (~line 472), `__init__`/`reset()`,
  `_reward_parts()` terminal block; `rule_violation_penalty` default 30 → 25, then 25 → 40 on Dec 10, 2026 (see the training-stability fix below).
- **Before:** any touch set `collided`, and every failure replaced the whole
  `parts` dict with `{"terminal": -30}` — crashing, running a red, and waiting
  too long all cost the same, and the step's dense reward was discarded.
- **After:** `_on_collision` records `event.normal_impulse` (max over the episode).
  Terminals: hard crash −50, feather touch −20 (scaled by impulse / 1500 N·s),
  off-road / wrong-way −30, wrong-road −25, red/stop −40 (Dec 10: was −25), stuck −15.
  Dense terms are kept and the terminal is added.

### F5 — Time-to-collision / close-gap penalty (new)
- **Where:** `carla_env.py`, `_reward_parts()`.
- **Before:** zero signal about closing on a leader until contact, then −30.
- **After:** while closing on something ahead, TTC < 4 s costs up to −1.0/step
  (scales to 0 at TTC = 4 s; Dec 10 traffic fix, was 3 s / −0.5 — at 0.5 the
  agent still netted +0.75/step closing hard at target speed, so tailgating
  paid); a moving leader closer than 5 m costs a further −0.4/step (was −0.2).
  Uses `self._front = (distance, closing, moving, speed)`.

### F6 — Comfort terms: steering rate + jerk (new)
- **Where:** `carla_env.py`, `step()` (captures `prev_steer` / `accel`),
  `_reward_parts()`; state `self._prev_accel` added in `__init__`/`reset()`.
- **Before:** the observation already carried `prev_steer`, yaw rate and
  longitudinal accel, but the reward ignored them — bang-bang steering was free.
- **After:** `−0.10·|steer − prev_steer| − 0.02·min(|accel − prev_accel|, 5)` per
  step, at most ~0.2/step, never dominating the 1.25 speed term.

### F7 — Stop/go bonuses 10 → 5
- **Where:** `train_v21i.py` (`stop_bonus=5.0, go_bonus=5.0`); header comments updated.
- **Before:** +10 each (~8 steps of perfect driving); +20 per light rivalled the
  +100 goal on light-dense routes.
- **After:** +5 each.

### F8 — `step_scale` applied uniformly
- **Where:** `carla_env.py`, `_reward_parts()` (`lane`, `illegal_crossing`).
- **Before:** lane and illegal-crossing terms were unscaled — invisible at dt=0.1,
  a silent reweighting if dt ever changes.
- **After:** every per-step term is multiplied by `step_scale`.

### F9 — Parked cars now slow the target speed like a leader
- **Where:** `carla_env.py`, `_reward_parts()` (front slowdown).
- **Before:** the leader slowdown required `front[2]` (moving); static obstacles
  were ignored by the reward — the agent only learned about a parked car by
  touching it.
- **After:** any object on the path ahead (moving or parked) lowers `v_target`
  from 15 m to 0 at a 5 m gap. The queue rule still requires a *moving*
  leader (a parked car has to be driven around, not waited behind).

### F10 — Goal scales with route length (was: flat +100)
- **Where:** `carla_env.py`, `_reward_parts()` terminal block.
- **Before:** +100 for a 60 m route and a 600 m route alike.
- **After:** `min(100, 40 + 0.1 · route_total_m)` — 46 on a 60 m route, 80 on a
  400 m route, 100 on a 600 m route.

### Training config — hand-built PPO, no Stable Baselines, no pretrained models
- **Where:** `train_v21i.py` (rewritten; the SB3 version is gone).
- **Before:** the script used `stable_baselines3` (`PPO`, `Monitor`,
  `DummyVecEnv`, `VecNormalize` with `norm_reward=True` on fresh runs) and
  supported `--resume` from saved `.zip` / `.pkl` checkpoints, including the
  repo's `ppo_v17` / `ppo_v21*` pretrained models.
- **After:** PPO is written out in the file in pure PyTorch — separate
  actor/critic MLPs (256×256, Tanh), Gaussian policy with learned log-std,
  clipped surrogate, GAE, 4 epochs × 128-minibatches (Dec 10 overfitting fix,
  was 10), entropy bonus, value
  loss, gradient clipping, Adam (see "Hand-built PPO" below). A small
  running-mean-std observation normalizer is initialized fresh every run
  (replaces `VecNormalize`); reward normalization is OFF because the fixed
  reward is hand-scaled. **There is no `--resume` flag and no checkpoint
  loading anywhere** — training always starts from fresh random weights.
  Checkpoints are plain torch `state_dict` files (`ppo_v21i_<mode>.pt`,
  `checkpoints/v21i_<mode>/ppo_<name>_<steps>.pt`), plus a
  `train_<name>.jsonl` log (one record per rollout).

### Hand-built PPO (what replaced SB3, and how)
| SB3 feature | Replacement in `train_v21i.py` |
|---|---|
| `PPO("MlpPolicy", ...)` | `ActorCritic` class: separate actor/critic MLPs 256×256 Tanh; actor head orthogonal gain 0.01, bias `[0.0, 0.4]` (steer 0, pedal +0.4); `log_std` init `log(0.35)` both actions |
| `VecNormalize(norm_obs=True, norm_reward=...)` | `RunningMeanStd` obs normalizer, fresh every run, clip ±10; reward normalization off |
| `Monitor` / `DummyVecEnv` | Direct gymnasium loop (`reset` / `step`); episode returns tracked by hand |
| `n_steps=2048, batch_size=128` | Same: `N_STEPS=2048`, `BATCH_SIZE=128`, `N_EPOCHS=10` |
| `learning_rate=1e-4, gamma=0.998, gae_lambda=0.95` | Same values (`LEARNING_RATE`, `GAMMA`, `GAE_LAMBDA`) |
| `target_kl=0.03` | Same: epochs stop when approx KL > 1.5 × 0.03 |
| `clip_range=0.2`, `ent_coef=0.0`, `vf_coef=0.5`, `max_grad_norm=0.5` | Same values, incl. clipped value loss |
| `CheckpointCallback` (10k steps) | `save_checkpoint()` every 10k steps + final save (torch `.pt`) |
| `TerminationStatsCallback` tables | `StatsTracker` — same `episodes/` / `reward_parts/` / `diag/` / `junctions/` / `last25k/` tables, printed + appended to `train_<name>.jsonl` |
| `--resume` / `PPO.load` / `VecNormalize.load` | Deleted. Passing `--resume` is an argparse error. |
| `ppo_<name>.zip` + `vecnormalize_<name>.pkl` | `ppo_<name>.pt` (torch state dict + obs normalizer + meta) |

Run it the same way as before (same `--mode` / `--steps` / `--seed` / `--tag` /
`--no-render` / `--no-stop-signs` flags, same log style). It needs torch
(CPU is fine: `pip install torch --index-url
https://download.pytorch.org/whl/cpu`) plus the fixed `carla_env.py` in the
same directory. Verified by `test_ppo.py`: synthetic 2048-step rollout →
GAE → PPO update runs, losses finite, policy parameters change, approx KL
0.0057 (< 1.5 × 0.03), checkpoint round-trips (see Verification).

### Structural change (to make the reward testable)
- The reward computation moved out of `step()` into a `_reward_parts()` method
  on the env (same file). `step()` only stages the inputs. The math is the same
  code path training runs, and `test_reward.py` exercises it directly with the
  CARLA/gymnasium imports stubbed. No behaviour change beyond F1–F10.

## Verification

```bash
python3 -m py_compile carla_env.py train_v21i.py   # both compile
python3 test_reward.py                              # ALL CHECKS PASSED
~/workspace/.venv/bin/python test_ppo.py            # ALL PPO CHECKS PASSED
grep -rn "stable_baselines\|VecNormalize\|PPO.load" train_v21i.py carla_env.py
# -> only comments stating they were removed; no SB3 import, no torch.load
```

- `diff` against the originals touches only the intended areas (constants,
  `__init__`/`reset` state, `_on_collision`, `_lane_cost`, `step()` waiting +
  comfort staging, the new `_reward_parts()` method, train-script bonuses /
  `REWARD_PARTS`, and the SB3-free PPO rewrite of `train_v21i.py`). The
  original clone is untouched (`git status` clean).
- PPO smoke test (`test_ppo.py`, synthetic 2048-step rollout, no CARLA
  server): `log_std` init `log(0.35)` both actions, action-mean bias
  `[0.0, 0.4]`, obs normalizer converges (mean ~5, var ~4 on known data) and
  clips to ±10, GAE advantages/returns finite, update runs 4 epochs with
  policy loss −0.0200 / value loss 1.3517 / entropy 0.7354 / approx KL 0.0057 /
  clip fraction 0.096, policy parameters change (max |Δ| 1.11e-02), checkpoint
  saves and round-trips with model/optimizer/obs-RMS/meta. `--resume` is
  rejected (no such flag); no `torch.load` / `load_state_dict` anywhere in
  the training script.
- Test results (real `_reward_parts()`, 10 Hz): cruising at target **+1.25**,
  stopped at the red line **+1.25**, stopped 17 m back **−0.21** (was: stuck −30),
  stopped 30 m back **−0.60**, stopped with no reason **−1.25**, off-lane **−0.80**,
  closing on a leader **−1.70** (target-speed −1.00 + TTC −0.70), full steer swing
  **+1.05**, stop bonus **+6.25**. Terminals: goal **+80** (400 m route),
  soft collision **−21**, hard collision **−50**, off-road **−30**, red/stop **−40** (Dec 10: was −25),
  stuck **−15**, wrong-road **−25**. All match the proposal's self-test numbers.
- One documented difference: the proposal's self-test prints +0.95 for "closing
  on a leader" because it takes `v_target` as a given (8.33) and only adds the
  TTC term. The integrated method also applies the F9 leader slowdown
  (`v_target` → 0.83 m/s at a 6 m gap), so the total is −1.30. The TTC
  component (−0.30) agrees exactly.

## Things NOT changed

- The Roach-style target-speed term itself, the sqrt braking profile before reds,
  the linear profile before stop signs, the go-ramp after a stop/green, lane cost
  `0.1·(|offset|+|heading|)`, illegal-crossing −5, and `gamma 0.998` are all kept.
- `stop_stand_penalty` / `light_stand_penalty` constructor flags are retained
  for API compatibility but no longer gate anything (superseded by F2).
- `light_wait_m` / `stop_free_m` constructor args are retained but no longer gate
  waiting (superseded by F1).

## Dec 10, 2026 — training-stability fix (after the Arnav PPO eval)

Eval of the fixed reward (T2, Arnav PPO): only_rule 250k was 95% goal with reds at 4%,
but the 500k checkpoint collapsed to 50% goal with reds at 34% and stop signs at 13%;
full_traffic was flat at 46–47% goal with collisions stuck at 13%. Three changes:

- **Entropy bonus back on:** `ENT_COEF` 0.0 → 0.01 in `train_v21i.py`. With no entropy
  term nothing stopped the policy collapsing deterministic around a bad habit.
- **Linear LR decay:** learning rate decays from 1e-4 to 10% of that over the run
  (`LR_MIN_FRAC = 0.1`), logged per rollout as `ppo/lr`. The flat 1e-4 was in force
  when the 500k checkpoint collapsed.
- **Rule penalty raised:** `rule_violation_penalty` 25 → 40 in `carla_env.py`. A −25 once
  was cheaper than the progress + goal it buys by running a red. `test_reward.py`
  updated to expect the −40 terminal.
- **Not changed:** the +5 stop bonus already exists in training (`train_v21i.py`
  passes `stop_bonus=5.0, go_bonus=5.0`); the env defaults of 0.0 are not used by
  the train script. Still open, not done here: TTC strengthening, traffic
  curriculum (fine-tune the 250k only_rule checkpoint), checkpoint selection by
  rule compliance.
- **Observation test (same day):** `test_observations.py` runs the fixed code on
  a set of 8 observations (79 floats each, train config) with matching staged
  states — policy forward pass, normalizer, and the real `_reward_parts()`.
  All checks pass. One finding from it: the train script sets
  `approach_penalty=False`, so red-light slowing in training comes only from
  the target-speed braking profile (30 km/h at 8 m from a red earns +0.45, not
  +1.25); with the penalty switched on, the same state loses exactly the
  formula cost (−0.60) on top.

## Dec 10, 2026 — full-traffic accuracy fix (after the same eval)

Full traffic was flat at 46–47% goal with collisions stuck at 13% and reds at
19–23% across both checkpoints. Three changes, all aimed at traffic:

- **TTC penalty doubled and earlier:** `TTC_MAX_PENALTY` 0.5 → 1.0,
  `TTC_HORIZON_S` 3.0 → 4.0. Closing hard on a leader used to net +0.75/step
  at target speed, so tailgating paid; now it nets +0.25 at best before the
  target-speed slowdown pushes it negative.
- **Close-gap penalty doubled:** `CLOSE_GAP_PENALTY` 0.2 → 0.4/step while
  under 5 m behind a moving leader.
- **Approach penalty switched on:** `train_v21i.py` now passes
  `approach_penalty=True` (was False). Reds are the biggest rule failure in
  traffic, and the braking profile alone was not enough shaping. Watch the
  time-limit failures (11% at 500k): if the agent gets over-cautious, revert
  this one line first.
- **Not changed:** the step penalty stays off — a per-step time cost would
  punish legitimate waiting at reds and push the agent to run them. The
  time-limit issue is treated as a symptom of the 500k policy collapse, which
  the LR-decay + entropy fix already targets. Curriculum (fine-tune the 250k
  only_rule checkpoint in traffic) is still open: it needs a two-phase run,
  not checkpoint loading, because no pretrained-model loading is allowed.

## Dec 10, 2026 — overfitting fix (250k 95% goal, 500k 50%)

The 250k → 500k collapse looks like overfitting: the policy fits each rollout
batch harder the longer it trains. One change:

- **PPO epochs 10 → 4 per rollout** (`N_EPOCHS` in `train_v21i.py`). 10 epochs
  reuses the same 2048-step batch 10 times (160 gradient steps per rollout);
  4 epochs is the standard low-overfit setting (64 steps). Tune per run with
  the new `--epochs` flag instead of editing the file.
- **How to tell overfitting from collapse:** compare `last25k/goal_pct` in
  `train_<name>.jsonl` at 500k with the T2 eval (50%). Train still high +
  eval low = overfitting; train also low = instability, which the entropy
  bonus + LR decay already target.
- **Still open, not done here:** eval-based early stopping (evaluate every
  50k, keep the best checkpoint) and more varied training routes/traffic so
  there is less to memorise.

## Dec 10, 2026 — stacked-frame + attention model (our model, paper-inspired)

The plain MLP has no memory: one observation, no past. This variant answers
that with ideas from two papers, while the core stays ours.

**From Fayjie et al. (2018), "Driverless Car: Autonomous Driving Using Deep
Reinforcement Learning in Urban Environment" (UR 2018, pp. 896-901):** they
feed their DQN **4 consecutive frames** of camera/laser input, with 5
discrete actions (Keep Going, Left, Right, Accelerate, ...), in a Unity
urban simulator, and run the same algorithm in real time on a Jetson TX2
prototype. We take the 4-frame temporal window — the last 4 observations,
stacked into one 316-dim input — but keep our continuous steer/pedal
control instead of their discrete actions.

**From El Sallab et al. (2017), "Deep Reinforcement Learning framework for
Autonomous Driving" (arXiv:1704.02532):** their framework is a pipeline —
spatial aggregation (sensor fusion/CNN + attention) → recurrent temporal
aggregation → RL planning (DQN for discrete actions, DDAC for continuous).
Two ideas we take: **attention to focus on relevant information**, reducing
compute for embedded deployment; and **recurrent networks for information
integration** so the car handles **partially observable** scenarios (their
POMDP framing: the true state is not revealed by a single observation but
forms gradually over multiple observations). Their RNN is specifically an
**LSTM** (in DRQN form), and for attention they prefer **glimpse/action
networks** over a post-CNN filter, because a filter does not reduce compute
on raw images. Our input is a 79-dim feature vector, not pixels, so
attention over 4 frame embeddings is cheap by construction and serves the
same "focus on relevant information" purpose; the 4-frame window is our
information integration over time. Their TORCS results are qualitative
only: lane keeping worked with both DQN and DDAC, DDAC's continuous
actions were smoother and better than DQN's tiled/discretized actions, and
the paper gives no explicit reward formula or numeric metrics.

**Our model (`train_v21i_stacked.py`):** shared per-frame encoder (79 → 128
linear) → learned attention pooling over the 4 frames (softmax weights, so
the policy weights the frames that matter) → 128-dim context → separate
actor/critic MLPs (256×256 Tanh, as before) → Gaussian policy + value head.
`FrameStack` keeps the sliding window and zero-pads the past on reset, so
no history leaks across episodes. The PPO update, reward, entropy bonus,
LR decay and 4 epochs are the same as `train_v21i.py` (the update function
is reused unchanged), which also keeps minibatch shuffling valid — a
recurrent policy would break it without sequence handling. A full LSTM
(DRQN-style) is the next step if this variant plateaus.

**What stayed ours:** hand-built PPO, continuous actions, the fixed reward,
fresh random weights every run, SB3-free, no pretrained models.

**Verified offline (no CARLA server):** `test_stacked.py` — frame window
(zero-pad, sliding window, no cross-episode leak), attention weights sum
to 1, context 128-dim, act/value/evaluate finite, entropy 0.738, PPO
update runs 4 epochs (KL 0.0010), checkpoint round-trip gives identical
mean actions. All other test suites still pass.

Train and evaluate it with:
```bash
python train_v21i_stacked.py --mode only_rule --tag fixed --no-render
python train_v21i_stacked.py --mode full_traffic --tag fixed --no-render
python evaluate_fixed.py --mode only_rule --tag fixed --stacked --no-render
```

## Dec 10, 2026 — LSTM model (DRQN-style, from El Sallab et al.)

The stacked model remembers only 4 frames. The LSTM remembers as far back
as its hidden state carries: a red light seen 5 s ago, a car that just went
out of view. Built exactly as El Sallab et al. describe it — an **LSTM**
for information integration over time, in DRQN form, for the partially
observable driving problem.

**Our model (`train_v21i_lstm.py`):** per-frame encoder (79 → 128) → 1-layer
LSTM (hidden 128) → separate actor/critic MLPs (256×256 Tanh) → Gaussian
policy + value head. 340,741 parameters. The hidden state (h, c) is carried
across steps and reset to zeros at episode ends.

**PPO + LSTM, done correctly:** minibatch shuffling breaks temporal
continuity, so the update never shuffles individual steps. The rollout
buffer stores the hidden state at the start of every step; the update
splits the rollout into sequences (cut at episode ends, capped at 64
steps), shuffles the *order* of sequences, and replays each sequence from
its stored hidden state. Same clipped-surrogate loss, clipped value loss,
entropy bonus and KL early-stop rule as the MLP version. GAE is unchanged.

**What stayed ours:** hand-built PPO, continuous actions, the fixed reward,
fresh random weights every run, SB3-free, no pretrained models. The LSTM
checkpoint is a plain `.pt` file (policy + obs normalizer); evaluate it
with `evaluate_fixed.py --lstm`, which carries the hidden state across
steps and resets it at episode ends.

**Verified offline (no CARLA server):** `test_lstm.py` — hidden state
starts at zeros and evolves; the whole-sequence forward matches the
step-by-step forward exactly (log_probs max diff 0.00, values 4.7e-08);
sequences never span an episode end and cap at 64; the PPO update runs 4
epochs (KL 0.0030, entropy 0.738); checkpoint round-trip gives identical
deterministic actions. All other test suites still pass.

Train and evaluate it with:
```bash
python train_v21i_lstm.py --mode only_rule --tag fixed --no-render
python train_v21i_lstm.py --mode full_traffic --tag fixed --no-render
python evaluate_fixed.py --mode only_rule --tag fixed --lstm --no-render
```