# carla-autonomous-driving

Route navigation with reinforcement learning (PPO, Stable-Baselines3) in the CARLA 0.9.16
simulator, running headless on the Northeastern Explorer HPC cluster. The current
environment (v17) drives random routes through Town10HD_Opt with turns, traffic lights,
stop signs, autopilot traffic and pedestrians. v14 was single-route lane keeping.

## Repository layout

```
carla/                      CARLA server scripts (+ carla-0.9.16.sif, not in git)
  start_carla_cpu.sh        CARLA server on a CPU node, no rendering (-nullrhi)
  start_all_cpu.sh          start_carla_cpu.sh + vehicle spawn (used by training jobs)
  start_carla.sh            CARLA server on a GPU node (with the Explorer GPU fixes)
  start_all.sh              GPU: CARLA + vehicle spawn + live view, stops on Ctrl+C
  client_test.py            quick check that the server renders on the GPU

carla-rl/                   RL project (+ env/ virtualenv, not in git)
  carla_env.py              v17 Gymnasium environment (observation, reward, termination)
  train_v17.py              PPO training; --mode no_rule | only_rule | full_traffic
  evaluate_v17.py           deterministic evaluation on fixed-seed routes
  ppo_v17_<mode>.zip        trained models (+ vecnormalize_v17_<mode>.pkl)
  agents/                   CARLA 0.9.16 PythonAPI agents (route planner), see Setup
  spawn_vehicle.py          spawns a Tesla Model 3 (role name "hero")
  live_view.py              chase camera stream on port 8080 (GPU only)
  control_vehicle.py, read_state.py, reset_vehicle.py, test_env.py   small helpers

logs/                       training logs of the three v17 models
```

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

## Training (v17)

In a CPU job, start CARLA, then train in a second shell inside the same job:

```bash
# shell 1: CARLA (no rendering) + vehicle
~/carla-autonomous-driving/carla/start_all_cpu.sh

# shell 2 (srun --jobid=<job> --overlap --pty bash)
cd ~/carla-autonomous-driving/carla-rl && source env/bin/activate
python train_v17.py --mode only_rule --no-render 2>&1 | tee train_v17_only_rule.log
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
| `--resume [MODE]` | continue this mode's model, or start from another mode's | none |
| `--no-stop-signs` | stop signs observed but not enforced (`_nostop` suffix) | off |
| `--tag T` | name suffix, so a run doesn't overwrite another | none |

Each run saves `ppo_v17_<mode>.zip` + `vecnormalize_v17_<mode>.pkl` at the end, also when
stopped with Ctrl+C or by SIGTERM (Slurm time limit); checkpoints every 10k steps go to
`checkpoints/v17_<mode>/`. PPO: 256x256 MLP, n_steps 2048, batch 128, lr 1e-4,
target_kl 0.03, gamma 0.998, initial std ~0.5.

## Evaluation

```bash
python evaluate_v17.py --mode only_rule --no-render 2>&1 | tee eval_v17_only_rule.log
```

Drives 50 fixed-seed random routes (the same routes for every model) with the mean
action (no exploration noise) and reports how episodes ended and the pass rate per
junction maneuver; stuck episodes are described in detail. `--env-file` loads an older
`carla_env.py` for a model trained with it.

## Environment (v17)

- **Routes:** each episode starts at a random spawn point (not in or near a junction,
  no traffic close by) and drives to a random driving-lane point 60-600 m away along
  the shortest route. Episodes last up to 300 s (10 Hz).
- **Observation (78):** speed, speed limit, previous steering, yaw rate; next maneuver
  (left/right/straight) and its distance; lanes to the left/right; traffic light
  (red/yellow/green) or stop sign ahead, distance from the front bumper to the stop
  line, stopped-at-sign flag; front sensor (nearest car/pedestrian/parked car on the
  path: presence, distance, closing speed); lateral offset and heading (from the own
  lane, or inside a junction from the path through it); left lane / right lane / behind
  radar (nearest car: presence, distance, relative speed); side clearance to the
  nearest parked car/pole/sign on each side; lane lines at 0-50 m ahead. Ahead of and
  inside a junction the lines show the path through it from the car's own lane (or the
  nearest lane that can make the turn), marked as virtual lines.
- **Action (2):** steering, and one throttle/brake value: 0 is light throttle (0.25,
  like an automatic transmission's creep), braking starts at -1/3. Control at 10 Hz.
- **Reward:** progress along the route; penalties for speeding, crawling below 10 km/h
  (not while waiting at a red light, a stop sign, or behind a car/pedestrian), lane
  offset and heading (and, inside junctions, offset from the path through it), touching
  the double solid center line or an illegal lane change, approaching a red light faster
  than a gentle stop at the line allows, and time.
- **Rules (`only_rule`, `full_traffic`):** the front bumper crossing the line on red ends
  the episode (crossing within 1 s of the light turning red is allowed, the all-red
  interval); a stop sign needs a full stop (< 1 km/h) within 6 m of the line. Red phases
  are capped at 20 s (CARLA's default cycle gives 28-41 s).
- **Termination (-30):** off-road, collision, wrong road after a junction, oncoming
  lanes, running a red light, not stopping at a stop sign, stuck for 10 s. +100 at the goal.
- **Training log:** besides the SB3 table, `episodes/*` (how episodes ended),
  `junctions/*` (pass rate per maneuver), `reward_parts/*` (reward per term), `diag/*`
  (line touches) and a `[fail]` line per failed episode (red-light ones also say when the
  light was first seen red).

## Results (v17, 200k steps each)

From the training logs (`logs/`), last 50k steps of each run, i.e. while still
exploring (stochastic actions); per 2048-step rollout, and junctions passed in that span:

| Model | Goals / rollout | Red-light violations | Stop-sign violations | Left | Right | Straight |
|---|---|---|---|---|---|---|
| `ppo_v17_no_rule` | 4.12 | - | - | 97% | 99% | 100% |
| `ppo_v17_only_rule` | 2.08 | 1.84 | 1.00 | 82% | 58% | 85% |
| `ppo_v17_full_traffic` | 0.44 | 4.04 | 0.92 | 21% | 56% | 56% |

Without rules or traffic the policy follows random routes almost without errors. With
rules, it learns to slow down for red lights but often rolls through at low speed instead
of stopping and waiting; with traffic, left turns (oncoming traffic is not observed
inside junctions) and red lights are the main failures. Both are still improving at
200k steps and need longer training.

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
