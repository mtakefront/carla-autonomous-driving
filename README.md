# carla-autonomous-driving

Route navigation with reinforcement learning (PPO, Stable-Baselines3) in the CARLA 0.9.16
simulator, running headless on the Northeastern Explorer HPC cluster. The policy drives
random routes through Town10HD_Opt with turns, traffic lights, stop signs and (in the
traffic mode) autopilot cars and pedestrians. The current version is **v21**: a
target-speed reward and a route-based traffic-light/stop-sign lookup; the work in
progress is making the policy stop close to the line and start off again reliably.

## Repository layout

```
carla/                      CARLA server scripts (+ carla-0.9.16.sif, not in git)
  start_carla_cpu.sh        CARLA server on a CPU node, no rendering (-nullrhi)
  start_all_cpu.sh          start_carla_cpu.sh + vehicle spawn (used by training jobs)
  start_carla.sh            CARLA server on a GPU node (with the Explorer GPU fixes)
  start_all.sh              GPU: CARLA + vehicle spawn + live view, stops on Ctrl+C
  client_test.py            quick check that the server renders on the GPU

carla-rl/                   RL project (+ env/ virtualenv, not in git)
  carla_env.py              Gymnasium environment (observation, reward, termination);
                            every change since v17 is a constructor flag whose default
                            keeps the older behavior, so all versions run on this file
  train_v<N>.py             PPO training of version N; --mode no_rule | only_rule | full_traffic
  evaluate_v<N>.py          deterministic evaluation of version N on fixed-seed routes
  ppo_v<N>_<mode>[_<tag>].zip  trained models (+ vecnormalize_v<N>_<mode>[_<tag>].pkl)
  beta_policy.py            Beta-distribution policy (tried in v18, not used)
  agents/                   CARLA 0.9.16 PythonAPI agents (route planner), see Setup
  spawn_vehicle.py          spawns a Tesla Model 3 (role name "hero")
  live_view.py              chase camera stream on port 8080 (GPU only)
  control_vehicle.py, read_state.py, reset_vehicle.py, test_env.py   small helpers

logs/                       training logs of the published models
```

Each `train_v<N>.py` starts with a comment describing what changed in that version
(newest first, down to v17), so the scripts are also the change log.

Scripts find their paths relative to the repository, so it can be cloned anywhere.
The commands below assume the clone is at `~/carla-autonomous-driving`.

## Setup

1. CARLA server image (not in the repo, 8 GB):
   ```bash
   cd ~/carla-autonomous-driving/carla
   apptainer pull carla-0.9.16.sif docker://carlasim/carla:0.9.16
   ```
2. Python client environment:
   ```bash
   cd ~/carla-autonomous-driving/carla-rl
   module load anaconda3/2024.06      # Python 3.12 on Explorer
   python3 -m venv env
   source env/bin/activate
   pip install -r requirements.txt
   ```

`carla-rl/agents/` is CARLA's own `PythonAPI/carla/agents` package (MIT license),
copied out of the 0.9.16 image because the `carla` pip package does not include it.
The environment uses its `GlobalRoutePlanner`; it needs `networkx` (in requirements.txt).

The server and the client must run in the same Slurm job. Training needs no GPU: CARLA
runs without rendering (`-nullrhi`) on a CPU node and the policy is a small MLP. CPU nodes
need AVX2 (`--constraint=cascadelake`; CARLA crashed on some older/other nodes).
`start_carla.sh` (GPU) contains the fix for the UE4 render thread crash on Explorer GPU
nodes (the host's EGL library is injected into the container and Vulkan falls back to
the CPU).

## Training

In a CPU job, start CARLA, then train in a second shell inside the same job:

```bash
# shell 1: CARLA (no rendering) + vehicle
~/carla-autonomous-driving/carla/start_all_cpu.sh

# shell 2 (srun --jobid=<job> --overlap --pty bash)
cd ~/carla-autonomous-driving/carla-rl && source env/bin/activate
python train_v21i.py --mode only_rule --no-render 2>&1 | tee train_v21i_only_rule.log
```

| Mode | Traffic | Rules (red lights, stop signs) |
|---|---|---|
| `no_rule` | none | observed but not enforced |
| `only_rule` | none | enforced |
| `full_traffic` | 15 cars, 20 pedestrians | enforced |

| Option | Meaning | Default |
|---|---|---|
| `--mode M` | one of the modes above (required) | |
| `--steps N` | timesteps to train in this run | 200000 |
| `--no-render` | CARLA draws nothing (always with `-nullrhi`) | off |
| `--resume [NAME]` | continue this run's model, another mode's (`only_rule`), or another version's (`v21g_only_rule_res`) | none |
| `--no-stop-signs` | stop signs observed but not enforced (`_nostop` suffix) | off |
| `--tag T` | name suffix, so a run doesn't overwrite another | none |

Each run saves `ppo_v<N>_<name>.zip` + `vecnormalize_v<N>_<name>.pkl` at the end, also
when stopped with Ctrl+C or by SIGTERM (Slurm time limit); checkpoints every 10k steps go
to `checkpoints/v<N>_<name>/`. Settings are constants in each script, not options.
PPO: 256x256 MLP, n_steps 2048, batch 128, lr 1e-4, target_kl 0.03, gamma 0.998,
GAE lambda 0.95. A fresh run starts with pedal mean +0.4 (the car moves off from the
first step) and std 0.35 (steering and pedal).

**Training log:** besides the SB3 table, per rollout: `episodes/*` (how episodes ended),
`junctions/*` (pass rate per maneuver), `reward_parts/*` (reward per term), `diag/*`
(line touches, where the car stops at reds, stop/go rewards) and `last25k/*` (the same
over the last 25k steps: `<reason>_pct`, `<maneuver>_pass_pct`, `red_stop_dist_m`). Each
failed episode prints a `[fail]` line with the road/lane, speed and the light or sign
ahead (`control=red@15.0m state_for=20.5s`, `stopped_here=True`, ...).

## Evaluation

```bash
python evaluate_v21i.py --mode only_rule --no-render 2>&1 | tee eval_v21i_only_rule.log
python evaluate_v21g.py --mode only_rule --tag res --no-render ...   # a resumed run
```

Drives 50 fixed-seed random routes (the same routes for every model) with the mean
action (no exploration noise) and reports how episodes ended, the pass rate per junction
maneuver, speeds inside junctions by the next control seen there, and the last second
before every failure (speed, control and its distance, pedal).

## Environment (v21i)

- **Routes:** each episode starts at a random spawn point (not in or near a junction,
  no traffic close by) and drives to a random driving-lane point 60-600 m away along
  the shortest route. Episodes last up to 300 s (10 Hz).
- **Observation (79):** speed, longitudinal acceleration, speed limit, previous steering,
  yaw rate; next maneuver (left/right/straight) and its distance; lanes to the
  left/right; the next traffic light (red/yellow/green) or stop sign **along the route**
  (also from inside a junction), distance from the front bumper to its stop line,
  stopped-at-sign flag; front sensor (nearest car/pedestrian/parked car on the path);
  lateral offset and heading (own lane, or inside a junction the path through it);
  left/right/behind radar; side clearance; lane lines at 0-50 m ahead.
- **Action (2):** steering, and one pedal value: > 0 throttle, < 0 brake, 0 nothing
  (no built-in creep since v18h). Control at 10 Hz.
- **Reward per step:**
  - *target speed:* `1.25 * (1 - |v - v_target| / v_limit)`, with the gap counted twice
    above the target; `v` is the speed along the route. `v_target` is the limit, and
    falls before a red light or a yellow the car can still stop for (from 15 m, like a
    constant-deceleration stop, 0 at 2 m), before a stop sign not yet stopped at
    (linearly from 15 m to 2 km/h at 2 m) and behind a moving car/pedestrian. After the
    stop at a sign, or when the red turns green, it rises again from 10 km/h at
    2.5 m/s^2 (a normal start) instead of jumping to the limit.
  - *lane:* -0.1 per m off the lane center (inside junctions: off the path) and per rad
    of heading error; *illegal crossing:* -5 for crossing a line that must not be crossed.
  - *stop / go (v21i):* +10 once per light/sign for a full stop within 5 m of a red
    light's line or the legal stop at a stop sign, +10 for reaching 10 km/h within 5 s
    after that stop or after the green.
- **Rules (`only_rule`, `full_traffic`):** the front bumper crossing the line on red ends
  the episode (within 1 s of the light turning red is allowed); a stop sign needs a stop
  below 2 km/h within 15 m of the line. Red phases are capped at 20 s.
- **Termination (-30):** off-road, collision, wrong road after a junction, oncoming
  lanes, running a red light, not stopping at a stop sign, stuck (below 2 km/h for 10 s
  without a reason to wait: a red within 15 m, before a stop sign, a car close ahead).
  +100 at the goal.

## Versions and results

Numbers are from the training logs over the last 25k steps (stochastic actions, so
lower than a deterministic evaluation would give), `only_rule` mode.

| Version | Main change | Goal | Red light | Stop sign | Stuck |
|---|---|---|---|---|---|
| v17 | progress reward, built-in creep throttle | 2.1 goals / rollout | 1.8 / rollout | 1.0 / rollout | |
| v18 | longitudinal acceleration in the observation; removed step/approach/crawl penalties; no creep (v18h) | (`no_rule` only) | | | |
| v19 | v18h + windowed log | | | | |
| v20 | next light/sign looked up along the route, also inside junctions (it was seen only 9-11 m before the line on short links) | | | | |
| v21c | **target-speed reward** instead of progress + speed penalty (200k from scratch) | 56% | 12% | 4% | 10% |
| v21f | v21e + steeper target curve near the line, 15 m tolerances (resumed, ~310k) | 65% (peak) | 2-5% | 14-17% | 16-19% |
| v21g | stop signs: linear target to 2 km/h, stop counts below 2 km/h, start ramp, overspeed counted twice (resumed from v21f, ~550k) | 48-62% | 6-12% | **0-4%** | 32-39% |
| v21h | v21g with red/stop violations -20 instead of -30 | running | | | |
| v21i | v21g + one-time stop/go rewards, softer start ramp, no free wait after a stop | running (from scratch) | | | |

What we learned: tightening the free waiting zone at red lights from scratch (5-10 m)
makes the policy run reds; the target-speed reward fixed red lights (from ~12% to 2-5%);
the v21g stop-sign changes removed stop-sign violations, but the policy started to stop
at junction entries without any control (e.g. road 20 lane -1 right turn) and to wait
15-20 m before long reds, i.e. stuck replaced the violations. Run-to-run variation is large.

Published models: `ppo_v17_<mode>` (v17), `ppo_v21c_only_rule` (best from scratch),
`ppo_v21g_only_rule_res` (stop signs solved, stuck high), with their logs in `logs/`.

## v14 (earlier version)

v14 was single-route lane keeping (fixed 2000 m route, 8-value observation). Its
environment, scripts, model and report are no longer in the working tree; they are in
commit `6a1da41` and can be restored with:

```bash
git checkout 6a1da41 -- carla-rl/carla_env.py carla-rl/train_v14.py \
    carla-rl/evaluate_v14.py carla-rl/train_v14.sbatch carla-rl/find_straight.py \
    carla-rl/ppo_lane_keeping_v14.zip carla-rl/vecnormalize_v14.pkl \
    docs/ppo_lane_keeping_v14_report.pdf
```

Result: after 100k steps the deterministic policy drove the full 3000-step episode on its
training route at 40.8 km/h with a mean lateral offset of 0.09 m (episode reward 2859).
v15 (the first route-navigation version, `train_v15.py`) is in commit `83e4426`.
