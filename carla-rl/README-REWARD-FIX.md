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
| `train_v21i.py` | Complete training script (bonuses 5, `norm_reward=False` fresh runs) |
| `test_reward.py` | Reward-logic tests — run with `python3 test_reward.py`, no CARLA server needed |
| `README.md` | This file |
| `CARLA-Reward-Fix-Proposed-Changes.pdf` | Full write-up: verdict, log evidence, before/after per fix |

## How to use

```bash
# 1. Run the tests first (no simulator needed)
python3 test_reward.py        # expect: ALL CHECKS PASSED

# 2. Copy the two code files over the repo's versions when ready
cp carla_env.py train_v21i.py /path/to/carla-autonomous-driving/carla-rl/

# 3. Train with --tag fixed so outputs don't overwrite the v21i models
python train_v21i.py --mode only_rule --resume v21g_only_rule_res --tag fixed --no-render ...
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
  `_reward_parts()` terminal block; `rule_violation_penalty` default 30 → 25.
- **Before:** any touch set `collided`, and every failure replaced the whole
  `parts` dict with `{"terminal": -30}` — crashing, running a red, and waiting
  too long all cost the same, and the step's dense reward was discarded.
- **After:** `_on_collision` records `event.normal_impulse` (max over the episode).
  Terminals: hard crash −50, feather touch −20 (scaled by impulse / 1500 N·s),
  off-road / wrong-way −30, wrong-road −25, red/stop −25, stuck −15.
  Dense terms are kept and the terminal is added.

### F5 — Time-to-collision / close-gap penalty (new)
- **Where:** `carla_env.py`, `_reward_parts()`.
- **Before:** zero signal about closing on a leader until contact, then −30.
- **After:** while closing on something ahead, TTC < 3 s costs up to −0.5/step
  (scales to 0 at TTC = 3 s); a moving leader closer than 5 m costs a further
  −0.2/step. Uses `self._front = (distance, closing, moving, speed)`.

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

### Training config — `VecNormalize(norm_reward=False)` for fresh runs
- **Where:** `train_v21i.py` (fresh-run branch only).
- **Before:** `norm_reward=True` — the effective weight of the +5/−50 terms drifted
  as return variance changed over training (part of the run-to-run variation the
  README notes).
- **After:** fresh runs use `norm_reward=False` (the reward is hand-scaled now).
  Resume keeps the saved normalizer as it was. Revert with one line.

### Structural change (to make the reward testable)
- The reward computation moved out of `step()` into a `_reward_parts()` method
  on the env (same file). `step()` only stages the inputs. The math is the same
  code path training runs, and `test_reward.py` exercises it directly with the
  CARLA/gymnasium imports stubbed. No behaviour change beyond F1–F10.

## Verification

```bash
python3 -m py_compile carla_env.py train_v21i.py   # both compile
python3 test_reward.py                              # ALL CHECKS PASSED
```

- `diff` against the originals touches only the intended areas (constants,
  `__init__`/`reset` state, `_on_collision`, `_lane_cost`, `step()` waiting +
  comfort staging, the new `_reward_parts()` method, train-script bonuses /
  `REWARD_PARTS` / `VecNormalize`). The original clone is untouched
  (`git status` clean).
- Test results (real `_reward_parts()`, 10 Hz): cruising at target **+1.25**,
  stopped at the red line **+1.25**, stopped 17 m back **−0.21** (was: stuck −30),
  stopped 30 m back **−0.60**, stopped with no reason **−1.25**, off-lane **−0.80**,
  closing on a leader **−1.30** (target-speed −1.00 + TTC −0.30), full steer swing
  **+1.05**, stop bonus **+6.25**. Terminals: goal **+80** (400 m route),
  soft collision **−21**, hard collision **−50**, off-road **−30**, red/stop **−25**,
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
