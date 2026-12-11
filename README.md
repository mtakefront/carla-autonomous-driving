# carla-autonomous-driving

Reinforcement learning for urban driving in the CARLA 0.9.16 simulator: a policy trained with
our own PPO implementation drives random routes through Town10 — following lanes, taking turns
at junctions, stopping at red lights and stop signs, and (in the traffic mode) sharing the road
with autopilot cars and pedestrians. Three policy architectures are compared (MLP, LSTM and
frame-stacked attention), with and without realistic sensor noise in the observations.
Training runs headless on the Northeastern Explorer HPC cluster (CPU nodes, no GPU needed).

## 1. Problem overview

**Task.** Each episode starts at a random spawn point and gives the car a random goal
60-600 m away along the shortest route. The episode ends at the goal (success), on a failure
(collision, leaving the road, wrong road or wrong way, running a red light or a stop sign,
being stuck without a reason to wait) or after 300 s.

**Three training modes**, increasing in difficulty:

| Mode | Other traffic | Traffic rules (red lights, stop signs) |
|---|---|---|
| `no_rule` | none | observed, not enforced |
| `only_rule` | none | enforced |
| `full_traffic` | 15 autopilot cars, 20 pedestrians | enforced |

**Observation (79 values, 10 Hz)** — what a car's own sensors, HD map and navigation would
provide: speed, speed limit, previous steering,
yaw rate, longitudinal acceleration; the next maneuver (left / right / straight) and its
distance; lanes to the left and right; the next traffic light (red / yellow / green) or stop
sign along the route and the distance to its stop line; a front sensor (nearest car,
pedestrian or parked car on the path: distance and closing speed); lateral offset and heading
error; left / right / rear radar; side clearance to roadside obstacles; lane-line positions and
types from 0 to 50 m ahead.

**Action (2 values in [-1, 1]):** steering, and one pedal value (> 0 throttle, < 0 brake).

**Reward (per 10 Hz step).** The main term rewards driving at a *target speed*: the speed
limit, falling smoothly before a red light (or a yellow the car can still stop for) and a stop
sign, and behind a slower car or pedestrian. Speeding above the target counts double; in the
last 2 m before a red line any speed is penalised steeply, so creeping over the line does not
pay. Further terms: lane-centre and heading cost, crossing a solid line, a one-time bonus for a
correct stop and for driving off again after it, a time-to-collision and close-gap penalty
behind a leader, a comfort cost on jerky steering and acceleration, and a small cost for
standing far back from a red light. Episode ends: goal `+min(100, 40 + 0.1 * route length m)`;
collision -20 to -50 by impact strength; off road / wrong way -30; wrong road -25; red light or
stop sign violation -40; stuck -15. All constants are at the top of `carla-rl/carla_env.py`.

**Policies (our PPO, PyTorch).** All three share the PPO trainer (clipped objective, GAE,
value clipping, linear learning-rate decay, entropy bonus, KL early stop, observation
normalisation) and differ only in the network:

| Model | Network | File |
|---|---|---|
| MLP | separate 256x256 actor and critic MLPs | `train_mlp.py` |
| LSTM | per-frame encoder + LSTM (128), trained on 64-step sequences | `train_lstm.py` |
| Stacked | the last 4 observations, per-frame encoder (128) + attention over the frames | `train_stacked.py` |

**Sensor noise.** To make the observations realistic, `OBS_NOISE` adds small Gaussian errors
to every measurement (speed, gyro, IMU, radar and camera distances, lane-line positions) and
momentary misdetections of 0/1 information: a traffic light not seen for 1-3 steps (~2% of
steps), red read as yellow, a radar target missed for a step, a dashed line read as solid, a
lane count off by one. Only the observation is noisy; the reward and the rules use the true
state. Route, speed limit and the car's own previous command stay exact.

**Imperfect traffic.** In all trained runs the other road users follow the rules: the
autopilot cars stop at every red light and stop sign, drive below the speed limit and keep a
20 m gap; 10% of the pedestrians cross roads outside crossings, all at walking speed.
`IMPERFECT_TRAFFIC` (off by default, in the trainers and `evaluate.py`; files get the
`_imperfect` suffix) gives them everyday mistakes through CARLA's own Traffic Manager and
pedestrian settings: each car runs a red light with a 3% chance and a stop sign with 5%,
drives between 15% above and 30% below the limit, changes lanes without need (5%) and keeps
an 8-20 m gap; 30% of the pedestrians cross anywhere and 20% of them run (2.5 m/s). It only
matters with traffic (`full_traffic`).

## 2. Setup

The code was developed and run on Explorer (Rocky Linux, Slurm, Apptainer, Python 3.12). The
CARLA server and the Python client must run on the same machine (here: in the same Slurm job).

1. Clone the repository (the commands below assume `~/carla-autonomous-driving`).
2. CARLA server image (8 GB, not in the repository):
   ```bash
   cd ~/carla-autonomous-driving/carla
   apptainer pull carla-0.9.16.sif docker://carlasim/carla:0.9.16
   ```
3. Python environment:
   ```bash
   cd ~/carla-autonomous-driving/carla-rl
   module load anaconda3/2024.06          # Python 3.12 on Explorer
   python3 -m venv env
   source env/bin/activate
   pip install -r ../requirements.txt
   ```
   `carla-rl/agents/` is third-party code: the route planner from CARLA's own
   `PythonAPI/carla/agents` package (MIT license), copied unchanged from the 0.9.16 image
   because the `carla` pip package does not include it (see `carla-rl/agents/README.md`).
4. Check the installation (no CARLA server needed):
   ```bash
   cd ~/carla-autonomous-driving/carla-rl/tests
   python run_all.py          # one PASS/FAIL line per test file; -v shows each test's checks
   ```

CARLA runs without rendering (`-nullrhi`), so training needs only CPU nodes; they must
support AVX2 (`--constraint="haswell|broadwell|skylake_avx512|cascadelake"`). Only one CARLA
server can run per node (port 2000); the scripts below take care of that.

## 3. Reproducing the results

**Train** the three models of one mode, each in its own 4-CPU Slurm job on its own node
(CARLA is started in the job, then the trainer):

```bash
cd ~/carla-autonomous-driving/carla && mkdir -p logs
setsid nohup ./submit_runs.sh no_rule      01:00:00       > logs/submit_no_rule.out 2>&1 &
setsid nohup ./submit_runs.sh only_rule    02:00:00       > logs/submit_only_rule.out 2>&1 &
setsid nohup ./submit_runs.sh full_traffic 04:00:00       > logs/submit_traffic.out 2>&1 &
setsid nohup ./submit_runs.sh no_rule      01:00:00 noise > logs/submit_no_rule_noise.out 2>&1 &
setsid nohup ./submit_runs.sh only_rule    02:00:00 noise > logs/submit_only_rule_noise.out 2>&1 &
setsid nohup ./submit_runs.sh full_traffic 04:00:00 noise > logs/submit_traffic_noise.out 2>&1 &
```

The last three lines train with sensor noise (18 runs in total). Each run trains 500k steps
from scratch (about 0.5-2 h depending on the mode and model).
Outputs, written in `carla-rl/` while training and moved to `results/<name>/` (repository root) when the
run finishes (`<name>` = `<mode>_<model>[_noise]`, mode `full_traffic` is named `traffic`):

| File | Content |
|---|---|
| `<name>_0k-500k.pt` | final model (weights, optimizer state, observation normaliser) |
| `<name>.jsonl` | one line per 2048-step update: episode outcomes, reward terms, PPO statistics, `last25k/*` success rates |
| `<name>.log` | training log, with one `[fail]` line per failed episode (where, why, speed, light ahead; for collisions what was hit and from which side) |
| `checkpoints/` | a checkpoint every 10k steps (not in the repository) |

A single run inside an existing job, or continuing a model (`--resume`, adds `--steps` more):

```bash
cd ~/carla-autonomous-driving/carla-rl && source env/bin/activate
python -u train_mlp.py --mode only_rule --steps 500000 --no-render
python -u train_mlp.py --mode only_rule --steps 300000 --no-render \
    --resume ../results/only_rule_mlp/only_rule_mlp_0k-500k.pt
python -u ../carla/run_with_noise.py train_lstm.py --mode no_rule --steps 500000 --no-render
```

**Evaluate** a trained model deterministically (mean action, no exploration) on 50 fixed
random routes — the same routes and traffic-light phases for every model: 30 in Town10 (the
training map) and 10 each in Town01 and Town02, two maps the models have never seen:

```bash
python evaluate.py --mode only_rule --no-render              # MLP, newest ../results/only_rule_mlp/*.pt
python evaluate.py --mode only_rule --lstm --no-render       # LSTM
python evaluate.py --mode full_traffic --stacked --tag noise --no-render   # noisy stacked model
python evaluate.py --mode only_rule --towns Town10HD:50 --no-render   # only Town10
python evaluate.py --mode only_rule --towns Town10HD:3 --video      # videos (GPU job)
```

`--model <file.pt>` evaluates a given model file (for example a checkpoint of your own run)
instead of the run's final model. It prints, per town, how each episode ended, the pass rate
per junction maneuver, driving (speed, time, distance from the lane center), rule behaviour
(where it stops for a red, illegal line crossings), comfort (steering change, jerk), the last
2 s before every failure and a breakdown of collisions (vehicle / pedestrian / static object,
front / rear / side). It appends one row per town (and one for all towns) to
`results/<name>/eval_<name>.csv` and one row per episode to
`results/<name>/eval_<name>_episodes.csv`. Set `OBS_NOISE = True` at the top of `evaluate.py`
(or run it through `../carla/run_with_noise.py`) to evaluate with sensor noise. With `--video`
(in a GPU job, without `--no-render`) every episode is also recorded from a chase camera to
`results/<name>/videos/<town>_ep<k>_<ending>.mp4`, with the speed, the next light or sign and
the action on top. The other CARLA maps are not used: their map files lack most stop signs, so
the environment would not see them.

## 4. Code organization

```
README.md, requirements.txt
results/<name>/                 trained models (<name>_<start>k-<end>k.pt), .jsonl and .log of every
                                run (<name> = <mode>_<model>[_noise]; checkpoints not in git) and
                                its evaluation (eval_<name>.csv, _episodes.csv, .log)
selected_videos/                evaluation videos of the traffic MLP (see Results)
carla/                          running CARLA and the training jobs on Explorer
  start_carla_cpu.sh            CARLA server on a CPU node, no rendering
  carla_common.sh               shared by the start_* scripts: paths, CARLA readiness check,
                                hero spawn (one CARLA per node: they refuse a busy port 2000)
  start_train_cpu_keep.sh       Slurm job body: CARLA + hero car + one training run
  submit_runs.sh                submits the MLP, LSTM and stacked runs of a mode, one node each
  run_with_noise.py             starts a trainer with sensor noise on (outputs get _noise)
  move_to_results.sh            moves a finished run's files to results/<name>/
  start_all_cpu.sh              interactive CPU job: CARLA + hero car, train by hand
  start_carla.sh, start_all.sh  GPU node: CARLA with rendering + live camera view
  monitor/progress.py           training progress per 10k steps, from the .jsonl logs
  monitor/summary.py            one-line summary of every run (end, best, 100k/250k/500k)
  monitor/heroes.py             lists the hero cars in a job's CARLA world (must be exactly one)
  monitor/remove_stray.py       removes a stray parked hero car by actor id
carla-rl/                       the reinforcement-learning code
  carla_env.py                  Gymnasium environment: routes, observation, sensor noise,
                                reward, traffic rules, termination, collision logging
  train_mlp.py                  PPO trainer (rollout buffer, GAE, update, logging,
                                checkpoints) + the MLP actor-critic
  train_lstm.py                 LSTM actor-critic + sequence-based PPO update
  train_stacked.py              4-frame stack + attention actor-critic
  evaluate.py                   deterministic evaluation on fixed routes and towns: CSV
                                metrics, failure report, optional video per episode
  spawn_vehicle.py, hero.py     spawn / find the ego car ("hero")
  live_view.py                  browser camera stream (GPU mode only: a camera crashes CARLA
                                when it runs without rendering)
  agents/                       CARLA's route planner (third party, see Setup)
  tests/                        offline tests (no CARLA server): reward scenarios, observation
                                set, red-line term, sensor noise, collision logging, PPO
                                buffer, MLP / LSTM / stacked training steps and checkpoints
    helpers.py                  CARLA import stubs, fake CARLA objects, a CarlaEnv with the
                                training settings, check() / finish()
    run_all.py                  runs every test file and prints a summary
```

## Results

All 18 models were trained for 500k steps from scratch, one seed each, and then evaluated
deterministically.

### Deterministic evaluation

Each model drove the same 30 random routes in Town10 with its mean action (no exploration),
in the conditions it was trained in: sensor noise only for the models trained with it, traffic
only in `full_traffic`. Episode k starts with seed 12345 + k and with the traffic lights put back
to their initial phase, so every model meets the same routes and lights:

```bash
python evaluate.py --mode <mode> [--lstm | --stacked] [--tag noise] --towns Town10HD:30 --no-render
```

Per model, `results/<name>/eval_<name>.csv` holds the summary (endings, collision kinds,
junction pass rates, speed, lane keeping, rule behaviour, comfort),
`eval_<name>_episodes.csv` one row per episode and `eval_<name>.log` the full report with the
last 2 s before every failure. With 30 episodes a goal share of ~70% is known to about ±8
points.

Each cell: **goal / red light / stop sign / collision / off road or wrong lane** (% of episodes;
`no_rule` does not enforce lights and signs).

**Without sensor noise**

| Mode | MLP | LSTM | Stacked |
|---|---|---|---|
| no_rule | **100** / – / – / 0 / 0 | 93 / – / – / 0 / 7 | **100** / – / – / 0 / 0 |
| only_rule | **97** / 0 / 0 / 0 / 0 ¹ | 53 / 37 / 10 / 0 / 0 | 80 / 13 / 0 / 0 / 3 ¹ |
| full_traffic | **80** / 7 / 7 / 7 / 0 | 47 / 27 / 0 / 7 / 20 | 60 / 7 / 7 / 20 / 3 ² |

**With sensor noise**

| Mode | MLP | LSTM | Stacked |
|---|---|---|---|
| no_rule | **100** / – / – / 0 / 0 | 90 / – / – / 0 / 10 | **100** / – / – / 0 / 0 |
| only_rule | 73 / 0 / 20 / 0 / 0 ² | **87** / 10 / 0 / 0 / 3 | 60 / 20 / 20 / 0 / 0 |
| full_traffic | 60 / 20 / 3 / 17 / 0 | 20 / 33 / 17 / 17 / 13 | **97** / 0 / 0 / 3 / 0 |

¹ plus 3% time limit (route not finished in 300 s). ² plus 3-7% stuck.

Observations:
- Without rules every model drives its routes (90-100%); the rules and the traffic make the
  difference.
- Without noise the MLP is the best model in every mode (tied with the stacked model in
  `no_rule`; 97% in `only_rule`, 80% in traffic).
- The frame-stacked attention model trained with noise is the best traffic driver: 97% of the
  routes, one collision in 30 episodes, no red-light or stop-sign violation. Seeing the last 4
  observations probably lets it bridge momentary misdetections such as a red light missed for
  1-3 steps.
- The LSTM is the weakest model in most settings: without noise it runs many red lights in
  `only_rule` (37%), and with noise in traffic it completes only 20% of the routes. Its
  exception is `only_rule` with noise (87%, the best there).
- Most traffic collisions are frontal: the car does not stop in time behind a car or a
  pedestrian.

Videos of the traffic MLP from the evaluation (chase camera, with speed, next light or sign
and action on top) are in [`selected_videos/`](selected_videos/): a side collision with another
car ([`Town10HD_Opt_ep07_collision.mp4`](selected_videos/Town10HD_Opt_ep07_collision.mp4)) and
the four longest routes it completed
([`ep30`](selected_videos/Town10HD_Opt_ep30_goal.mp4), 502 m;
[`ep21`](selected_videos/Town10HD_Opt_ep21_goal.mp4);
[`ep10`](selected_videos/Town10HD_Opt_ep10_goal.mp4);
[`ep11`](selected_videos/Town10HD_Opt_ep11_goal.mp4)).

### Training statistics

The share of episodes over the last 25k training steps (stochastic policy, so lower than the
deterministic evaluation) at 500k, and in brackets the best goal share reached up to 500k.
Values at the end of training move by about ±10 points from one 25k window to the next.

Each cell: **goal / red light / collision / off road or wrong lane** (% of episodes).

**Without sensor noise**

| Mode | MLP | LSTM | Stacked |
|---|---|---|---|
| no_rule | 97 / – / 2 / 2 (best 100%) | 88 / – / 0 / 12 (92%) | 91 / – / 7 / 2 (97%) |
| only_rule | 88 / 8 / 0 / 5 (97%) | 63 / 18 / 2 / 14 (63%) | 70 / 15 / 4 / 11 (83%) |
| full_traffic | 70 / 18 / 9 / 0 (86%) | 43 / 8 / 16 / 24 (72%) | 50 / 7 / 23 / 18 (74%) |

**With sensor noise** (`OBS_NOISE`, see section 1)

| Mode | MLP | LSTM | Stacked |
|---|---|---|---|
| no_rule | 100 / – / 0 / 0 (best 100%) | 67 / – / 0 / 33 (84%) | 86 / – / 5 / 8 (98%) |
| only_rule | 64 / 11 / 2 / 0 (72%) ¹ | 44 / 42 / 2 / 10 (70%) | 77 / 12 / 4 / 4 (79%) |
| full_traffic | 54 / 25 / 16 / 5 (81%) | 9 / 33 / 12 / 37 (11%) | 77 / 14 / 7 / 2 (81%) |

¹ plus 21% stop-sign violations (0% without noise).

**Goal share without → with sensor noise**

| Mode | MLP | LSTM | Stacked |
|---|---|---|---|
| no_rule | 97 → 100 | 88 → 67 | 91 → 86 |
| only_rule | 88 → 64 | 63 → 44 | 70 → 77 |
| full_traffic | 70 → 54 | 43 → 9 | 50 → 77 |

Observations from training:
- Without noise the MLP is the best model in every mode.
- The frame-stacked attention model is the most robust to sensor noise: with noise it is the
  best model in `only_rule` and `full_traffic`. Seeing the last 4 observations lets it bridge
  momentary misdetections such as a red light missed for 1-3 steps.
- The MLP has no memory: it is unaffected by noise when there are no rules, but momentary
  misdetections of lights and signs hurt rule following (stop-sign violations 0% → 21%).
- The LSTM is hurt most by noise and fails in noisy traffic.

Generative AI tools were used in this project to assist with coding and debugging.
