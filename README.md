<h1 align="center">
  Safe and Adaptive Decision-Making for Autonomous Driving
</h1>

<h3 align="center">
  Deep Reinforcement Learning in CARLA
</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
  <img src="https://img.shields.io/badge/CARLA-0.9.16-2563EB?style=flat-square">
  <img src="https://img.shields.io/badge/Gymnasium-00876C?style=flat-square">
  <img src="https://img.shields.io/badge/Algorithm-Custom_PPO-7654B4?style=flat-square">
  <img src="https://img.shields.io/badge/Compute-Explorer_HPC-555555?style=flat-square">
</p>

<p align="center">
  <b>Northeastern University — Khoury College of Computer Sciences</b>
  <br>
  CS5100 · Foundations of Artificial Intelligence · Fall 2026
  <br>
  Team Members:<br>
  1. Omer Mert Sahin <br>
  2. Mehmet Onal <br>
  3. Zhenyu Xie <br>
  4. Arnav Karnik <br>
</p>

<p align="center">
  <img src="./assets/driving_demo.gif" width="85%" alt="Autonomous Driving Demonstration">
</p>


## Table of Contents

- [Project Overview](#1-project-overview)
- [Simulation Environment](#2-simulation-environment)
- [Methodology](#3-methodology)
- [Experimental Results](#4-experimental-results)
- [Driving Demonstrations](#5-driving-demonstrations)
- [Repository Structure](#6-repository-structure)
- [How to Run the Project](#7-how-to-run-the-project)
- [Future Improvements](#8-future-improvements)
- [Collaborators](#9-collaborators)



## 1. Project Overview

This project investigates Deep Reinforcement Learning (DRL) for safe
and adaptive autonomous driving in urban environments using the CARLA
simulator.

We developed a custom implementation of Proximal Policy Optimization
(PPO) in PyTorch and compared three neural network architectures:

- **Multilayer Perceptron (MLP)**
- **Long Short-Term Memory (LSTM)**
- **Frame-Stacked Attention**

The primary objective is to investigate how neural network architecture,
environmental complexity, temporal information, and sensor uncertainty
influence autonomous navigation, traffic rule compliance, and driving
performance.

### Project Highlights

| Metric | Value |
|---|---:|
| Policy Architectures | 3 |
| Driving Scenarios | 3 |
| Sensor Configurations | 2 |
| Total Trained Models | 18 |
| Training Steps per Model | 500,000 |
| Total Training Steps | 9,000,000 |
| Environment Observation Dimensions | 79 |
| Continuous Action Dimensions | 2 |
| Best Full-Traffic Route Completion | **96.7%** |

The best-performing full-traffic configuration, Frame-Stacked Attention
trained and evaluated with sensor noise, completed 29 out of 30 routes
without any red-light or stop-sign violations.



## 2. Simulation Environment

### 2.1. CARLA & Town10HD_Opt

The project uses CARLA 0.9.16 and the Town10HD_Opt urban map, featuring
multi-lane roads, intersections, traffic lights, stop signs, pedestrian
crossings, and dynamic traffic participants.

![CARLA Urban Simulation Environment](./assets/simulation_environment.webp)

<table>
  <tr>
    <td align="center" width="50%">
      <img src="./assets/Town10HD_Opt_topdown.webp" width="100%" alt="Town10HD Opt Top-Down View">
      <br>
      <b>Town10HD_Opt — Top-Down View</b>
    </td>
    <td align="center" width="50%">
      <img src="./assets/Town10HD_Opt_roadmap.webp" width="100%" alt="Town10HD Opt Road Network">
      <br>
      <b>Road Network Representation</b>
    </td>
  </tr>
</table>

| Environment Property | Configuration |
|---|---|
| Simulator | CARLA 0.9.16 |
| Primary Training Map | Town10HD_Opt |
| Agent Control Frequency | 10 Hz |
| Route Length | 60–600 m |
| Traffic Lights | 15 |
| Stop Signs | 3 |
| Maximum Episode Duration | 300 seconds |
| Navigation | Waypoint-based route following |

### 2.2. Driving Scenarios

Three driving scenarios are used to investigate autonomous driving
performance under increasing environmental complexity.

<table>
  <tr>
    <td align="center" width="33%">
      <img src="./assets/lane_navigation.webp" width="100%" alt="No Rule Scenario">
      <br>
      <b>No Rule</b>
    </td>
    <td align="center" width="33%">
      <img src="./assets/traffic_rules.webp" width="100%" alt="Only Rule Scenario">
      <br>
      <b>Only Rule</b>
    </td>
    <td align="center" width="33%">
      <img src="./assets/dynamic_traffic.webp" width="100%" alt="Full Traffic Scenario">
      <br>
      <b>Full Traffic</b>
    </td>
  </tr>
</table>

| Configuration | No Rule | Only Rule | Full Traffic |
|---|:---:|:---:|:---:|
| Route Navigation | Yes | Yes | Yes |
| Traffic Rule Observation | Yes | Yes | Yes |
| Traffic Rule Enforcement | No | Yes | Yes |
| Autopilot Vehicles | 0 | 0 | 15 |
| Pedestrians | 0 | 0 | 20 |
| Optional Sensor Noise | Yes | Yes | Yes |

- **No Rule:** Lane keeping, route following, and intersection
  navigation without traffic rule enforcement.

- **Only Rule:** Navigation with mandatory traffic light and stop
  sign compliance, without dynamic traffic.

- **Full Traffic:** Navigation with traffic regulations, vehicles,
  pedestrians, collision avoidance, and adaptive speed control.

---


## 3. Methodology

### 3.1. Reinforcement Learning & PPO

The autonomous driving agent learns through continuous interaction
with the CARLA environment using our custom implementation of
Proximal Policy Optimization (PPO) in PyTorch.

Our PPO framework includes:

- Actor-critic neural networks
- Clipped policy objective and value clipping
- Generalized Advantage Estimation (GAE)
- Running observation normalization
- Entropy regularization
- Adam optimizer and gradient clipping
- Linear learning-rate decay
- KL-based early stopping

<p align="center">
  <img src="./assets/structure.webp" width="100%" alt="PPO Model Architecture">
  <br>
  <em>Simplified architecture of the three alternative PPO-based policy models.</em>
</p>

The actor produces a Gaussian action distribution for vehicle
control, while the critic estimates the expected return.

PPO updates are performed after collecting 2,048 environment steps.
Each training run uses one of the three policy architectures.

### 3.2. Observation, Action & Reward


**Observation Space**

The environment provides 79 numerical features at 10 Hz using
map-based virtual perception and simulator-derived information.

Raw RGB camera images are not used as policy inputs.
Camera sensors are used for visualization and video recording.

| Category | Information |
|---|---|
| Vehicle State | Speed, speed limit, previous steering, yaw rate, acceleration |
| Navigation | Upcoming maneuver and distance |
| Traffic Rules | Traffic lights, stop signs, distance to stop line |
| Lane Information | Lateral offset, heading error, lane geometry |
| Surrounding Traffic | Object distance and relative closing speed |
| Radar & Clearance | Front, rear, and side information |

**Action Space**

The agent produces two continuous control values in the range [-1, 1]:

- **Steering:** Controls lateral vehicle movement.
- **Pedal:** Positive values apply throttle; negative values apply braking.

**Reward Function**

| Reward Component | Purpose |
|---|---|
| Target Speed | Adapt speed to road limits and surrounding conditions |
| Lane Position | Maintain lane center and correct heading |
| Traffic Compliance | Encourage correct stops and penalize violations |
| Collision Avoidance | Penalize unsafe gaps and low time-to-collision |
| Driving Comfort | Reduce abrupt steering and acceleration |
| Goal Completion | Reward successful route completion |

<details>
<summary><b>Episode Termination Rewards and Penalties</b></summary>

<br>

| Episode Outcome | Reward / Penalty |
|---|---:|
| Goal Completion | min(100, 40 + 0.1 × route length in meters) |
| Collision | -20 to -50 |
| Off-Road / Wrong Way | -30 |
| Wrong Road | -25 |
| Red-Light Violation | -40 |
| Stop-Sign Violation | -40 |
| Stuck | -15 |

Episodes also terminate after reaching the 300-second time limit.
Traffic rule violations terminate episodes when rule enforcement
is enabled.

Reward constants are defined in
[`carla-rl/carla_env.py`](carla-rl/carla_env.py).

</details>


### 3.3. Policy Architectures

The three models share the same PPO framework and actor-critic
design but differ in feature extraction, temporal processing,
and recurrent training requirements.

| Architecture | Policy Input | Feature Extraction | Output Features |
|---|---:|---|---:|
| MLP | 79 | Identity (current observation) | 79 |
| LSTM | 79 | Linear encoder (79 → 128) + LSTM | 128 |
| Frame-Stacked Attention | 316 (4 × 79) | Shared frame encoder + attention pooling | 128 |

All three architectures use separate actor and critic networks
with two 256-unit hidden layers and Tanh activations.

- **MLP:** Processes the current normalized observation directly.
- **LSTM:** Maintains recurrent memory across environment steps
  and uses sequence-based PPO updates with a maximum sequence
  length of 64 steps.
- **Frame-Stacked Attention:** Concatenates the last four observations
  before normalization. Each frame is independently encoded
  using a shared 79 → 128 encoder, followed by attention-based
  weighted aggregation.



### 3.4. Sensor Noise & Traffic Behavior

Optional sensor noise is applied to selected observation features
before policy input normalization to investigate robustness under
imperfect sensor measurements.

Simulated sensor errors include:

- Gaussian measurement errors
- Temporary traffic light and radar misdetections
- Incorrect lane-line classifications
- Distance and lane-count estimation errors

Navigation commands, speed limits, distance to the upcoming
maneuver, and previous steering commands remain unaffected
by simulated sensor noise.

Reward computation and traffic rule enforcement use the true
simulator state rather than noisy observations.

The environment also supports an optional `IMPERFECT_TRAFFIC`
configuration with unpredictable vehicle and pedestrian behavior.
This option was disabled during the reported training experiments.


## 4. Experimental Results

### 4.1. Experimental Setup

All 18 model configurations were trained from scratch using
Northeastern University's Explorer HPC cluster.

| Parameter | Configuration |
|---|---|
| Architectures | MLP, LSTM, Frame-Stacked Attention |
| Driving Scenarios | No Rule, Only Rule, Full Traffic |
| Sensor Noise | Enabled / Disabled |
| Training Runs | 18 |
| Training Steps per Run | 500,000 |
| Training Seeds | One per configuration |
| Training Hardware | CPU-based HPC nodes |
| Simulation Mode | Headless |
| Evaluation Policy | Deterministic |
| Reported Evaluation Routes | 30 per model in Town10 |

Models are evaluated on fixed random routes with consistent initial
traffic-light phases and their corresponding training conditions.

### 4.2. Training Performance

![Training Goal Completion Performance](./assets/training_goal_completion.webp)

*Training performance across architectures, driving scenarios, and sensor configurations.*

Goal completion rates over the final 25,000 training steps:

| Scenario | MLP | MLP + Noise | LSTM | LSTM + Noise | Stacked | Stacked + Noise |
|---|---:|---:|---:|---:|---:|---:|
| No Rule | 97% | **100%** | 88% | 67% | 91% | 86% |
| Only Rule | **88%** | 64% | 63% | 44% | 70% | 77% |
| Full Traffic | 70% | 54% | 43% | 9% | 50% | **77%** |

MLP achieves strong performance without sensor noise, while
Frame-Stacked Attention performs best among the noisy configurations
during Only Rule and Full Traffic training.

### 4.3. Deterministic Evaluation

Each trained model is evaluated on 30 fixed routes in Town10
using deterministic policy actions without stochastic exploration.

Consistent route seeds and initial traffic-light phases are
used to support comparisons across configurations.

![Evaluation Episode Outcomes](./assets/evaluation_episode_outcomes.webp)

*Evaluation outcomes across all 18 model configurations.*

**Goal Completion — Without Sensor Noise**

| Scenario | MLP | LSTM | Stacked Attention |
|---|---:|---:|---:|
| No Rule | **100%** | 93% | **100%** |
| Only Rule | **97%** | 53% | 80% |
| Full Traffic | **80%** | 47% | 60% |

**Goal Completion — With Sensor Noise**

| Scenario | MLP | LSTM | Stacked Attention |
|---|---:|---:|---:|
| No Rule | **100%** | 90% | **100%** |
| Only Rule | 73% | **87%** | 60% |
| Full Traffic | 60% | 20% | **97%** |

### Best Full-Traffic Configuration

| Metric | Result |
|---|---:|
| Architecture | Frame-Stacked Attention + Noise |
| Completed Routes | 29 / 30 |
| Goal Completion | **96.7%** |
| Red-Light Violations | **0** |
| Stop-Sign Violations | **0** |
| Collisions | 1 |
| Collision Rate | 3.3% |

### 4.4. Comparative Analysis

#### Sensor Noise Impact

![Sensor Noise Impact](./assets/sensor_noise_impact.webp)

In full-traffic evaluation, the noisy MLP and LSTM configurations
achieve lower goal completion rates than their noise-free
counterparts, while Frame-Stacked Attention improves from 60%
to 96.7% under the corresponding noisy training and evaluation
conditions.

This suggests that short-term temporal information may help
the agent handle temporary sensor misdetections.

However, since noisy and noise-free configurations were trained
separately using a single seed per configuration, these results
do not establish a causal effect of sensor noise.

<details>
<summary><b>Junction Navigation Performance</b></summary>

<br>

![Junction Maneuver Performance](./assets/junction_maneuver_performance.webp)

The best full-traffic configuration successfully completed 92 out
of 93 attempted junction maneuvers.

| Maneuver | Success Rate |
|---|---:|
| Left Turn | 100% (15/15) |
| Straight | 97.5% (39/40) |
| Right Turn | 100% (38/38) |
| Overall | **98.9% (92/93)** |

</details>

<details>
<summary><b>Training vs. Evaluation Performance</b></summary>

<br>

![Training vs Evaluation Performance](./assets/training_vs_evaluation.webp)

This figure compares goal completion during the final 25,000 training
steps with deterministic evaluation performance.

Training and evaluation use different exploration and route-sampling
conditions, so their results should not be treated as directly
equivalent.

</details>

<details>
<summary><b>Route Length Analysis</b></summary>

<br>

![Route Length Performance](./assets/route_length_performance.webp)

Longer routes are associated with lower goal completion rates in
full-traffic scenarios.

| Route Length | No Rule | Only Rule | Full Traffic |
|---|---:|---:|---:|
| Below 200 m | 98% | 85% | 74% |
| 200–350 m | 97% | 71% | 60% |
| Above 350 m | 97% | 72% | 52% |

Results are pooled across all six configurations of each driving mode.

</details>

<details>
<summary><b>Collision Analysis</b></summary>

<br>

![Collision Type Analysis](./assets/collision_type_analysis.webp)

Most observed collisions involve frontal interactions with vehicles
or pedestrians. Frame-Stacked Attention trained with sensor noise
records the fewest collisions in full-traffic evaluation.

| Model | Collisions |
|---|---:|
| MLP | 2 / 30 |
| MLP + Noise | 5 / 30 |
| LSTM | 2 / 30 |
| LSTM + Noise | 5 / 30 |
| Stacked Attention | 6 / 30 |
| Stacked Attention + Noise | **1 / 30** |

</details>

### Key Findings

- MLP performs best or ties for best across all three noise-free
  evaluation scenarios.
- Frame-Stacked Attention achieves 96.7% goal completion in noisy
  full-traffic evaluation.
- LSTM generally struggles with complex traffic and sensor uncertainty.
- Short-term temporal information may improve robustness to temporary
  sensor misdetections.
- Environmental complexity, collision avoidance, and longer routes
  remain important challenges.

These results are based on single-seed training runs and 30-route
evaluations and should not be interpreted as a general guarantee
of autonomous driving safety.




## 5. Driving Demonstrations

The following demonstrations show autonomous driving performance
and a representative failure case in the full-traffic environment.

### Representative Collision Case

![Collision and Failure Analysis](./assets/collision_demo.gif)

The successful navigation GIF is shown at the top of this README.

### Full Evaluation Videos

| Episode | Description | Video |
|---|---|:---:|
| Episode 30 | Successful 502-meter route | [Watch Video](selected_videos/Town10HD_Opt_ep30_goal.mp4) |
| Episode 21 | Successful urban navigation | [Watch Video](selected_videos/Town10HD_Opt_ep21_goal.mp4) |
| Episode 10 | Successful route completion | [Watch Video](selected_videos/Town10HD_Opt_ep10_goal.mp4) |
| Episode 11 | Successful route completion | [Watch Video](selected_videos/Town10HD_Opt_ep11_goal.mp4) |
| Episode 07 | Representative collision case | [Watch Video](selected_videos/Town10HD_Opt_ep07_collision.mp4) |

All recordings were captured during the evaluation of the
full-traffic MLP model.

---


## 6. Repository Structure

```text
carla-autonomous-driving/
│
├── assets/                     # README images and figures
├── results/                    # Trained models and evaluation results
├── selected_videos/            # Driving demonstrations
│
├── carla/                      # CARLA and HPC execution scripts
│   ├── start_carla_cpu.sh
│   ├── start_carla.sh
│   ├── start_all_cpu.sh
│   ├── start_all.sh
│   ├── carla_common.sh
│   ├── start_train_cpu_keep.sh
│   ├── submit_runs.sh
│   ├── run_with_noise.py
│   ├── move_to_results.sh
│   └── monitor/
│
├── carla-rl/                   # Reinforcement learning implementation
│   ├── carla_env.py            # Environment and reward function
│   ├── train_mlp.py            # PPO trainer and MLP policy
│   ├── train_lstm.py           # LSTM policy
│   ├── train_stacked.py        # Frame-Stacked Attention policy
│   ├── evaluate.py            # Deterministic evaluation
│   ├── spawn_vehicle.py       # Vehicle initialization
│   ├── hero.py                # Ego vehicle utilities
│   ├── live_view.py           # Live camera visualization
│   ├── agents/                # CARLA route planner
│   └── tests/                 # Offline implementation tests
│
├── requirements.txt
└── README.md
```

---

## 7. How to Run the Project

The project was developed on Northeastern University's Explorer HPC
cluster using Rocky Linux, Slurm, Apptainer, and Python 3.12.

Training runs in headless mode on CPU nodes. GPU resources are used
for rendered simulation and video recording.

### Step 1: Clone the Repository

```bash
cd ~
git clone https://github.com/mtakefront/carla-autonomous-driving.git
cd carla-autonomous-driving
```

### Step 2: Set Up CARLA

Download the CARLA 0.9.16 container using Apptainer.

```bash
cd ~/carla-autonomous-driving/carla

apptainer pull carla-0.9.16.sif \
  docker://carlasim/carla:0.9.16
```

The CARLA server and Python client must run on the same machine.
The provided HPC scripts handle server initialization and training
within the same Slurm job.

### Step 3: Install Dependencies

```bash
cd ~/carla-autonomous-driving/carla-rl

module load anaconda3/2024.06

python3 -m venv env
source env/bin/activate

pip install -r ../requirements.txt
```

Verify the installation using the offline tests:

```bash
cd ~/carla-autonomous-driving/carla-rl/tests
python run_all.py
```

### Step 4: Train the Models

The following commands assume a running CARLA server and an
initialized ego vehicle in the current job.

```bash
cd ~/carla-autonomous-driving/carla-rl
source env/bin/activate
```

**MLP**

```bash
python -u train_mlp.py \
  --mode only_rule --steps 500000 --no-render
```

**LSTM**

```bash
python -u train_lstm.py \
  --mode only_rule --steps 500000 --no-render
```

**Frame-Stacked Attention**

```bash
python -u train_stacked.py \
  --mode full_traffic --steps 500000 --no-render
```

**Training with Sensor Noise**

```bash
python -u ../carla/run_with_noise.py \
  train_lstm.py --mode no_rule --steps 500000 --no-render
```

Available driving modes:

| Argument | Scenario |
|---|---|
| `no_rule` | Navigation without rule enforcement |
| `only_rule` | Navigation with traffic regulations |
| `full_traffic` | Dynamic traffic and rule enforcement |

<details>
<summary><b>Run all 18 configurations on Explorer HPC</b></summary>

<br>

```bash
cd ~/carla-autonomous-driving/carla
mkdir -p logs

setsid nohup ./submit_runs.sh no_rule 01:00:00 \
  > logs/submit_no_rule.out 2>&1 &

setsid nohup ./submit_runs.sh only_rule 02:00:00 \
  > logs/submit_only_rule.out 2>&1 &

setsid nohup ./submit_runs.sh full_traffic 04:00:00 \
  > logs/submit_traffic.out 2>&1 &

setsid nohup ./submit_runs.sh no_rule 01:00:00 noise \
  > logs/submit_no_rule_noise.out 2>&1 &

setsid nohup ./submit_runs.sh only_rule 02:00:00 noise \
  > logs/submit_only_rule_noise.out 2>&1 &

setsid nohup ./submit_runs.sh full_traffic 04:00:00 noise \
  > logs/submit_traffic_noise.out 2>&1 &
```

Each submission trains the three architectures in separate
CPU-based Slurm jobs.

CPU nodes must support AVX2. Each CARLA server requires its own
node in the provided workflow because it uses port 2000.

</details>

<details>
<summary><b>Resume training from a saved model</b></summary>

<br>

```bash
python -u train_mlp.py \
  --mode only_rule \
  --steps 300000 \
  --no-render \
  --resume ../results/only_rule_mlp/only_rule_mlp_0k-500k.pt
```

The `--steps` argument specifies additional training steps when
resuming from a saved model.

</details>

### Step 5: Evaluate the Models

From `carla-rl/`, with the Python environment activated and the
CARLA server and ego vehicle initialized:

```bash
# MLP
python evaluate.py --mode only_rule --no-render

# LSTM
python evaluate.py --mode only_rule --lstm --no-render

# Frame-Stacked Attention
python evaluate.py --mode full_traffic --stacked --no-render
```

Reproduce the reported 30-route Town10 evaluation:

```bash
python evaluate.py \
  --mode only_rule \
  --towns Town10HD:30 \
  --no-render
```

Evaluate Frame-Stacked Attention with sensor noise:

```bash
python -u ../carla/run_with_noise.py evaluate.py \
  --mode full_traffic \
  --stacked \
  --tag noise \
  --towns Town10HD:30 \
  --no-render
```

The evaluation script also supports Town01 and Town02 for
generalization testing on unseen maps.

**Record Driving Videos**

Run the following command in a GPU job with rendering enabled:

```bash
python evaluate.py \
  --mode only_rule \
  --towns Town10HD:3 \
  --video
```

### Output Files

Training and evaluation outputs are stored in `results/<name>/`.

| File | Description |
|---|---|
| `*.pt` | Saved model weights and training state |
| `*.jsonl` | Training statistics and reward components |
| `*.log` | Training and evaluation logs |
| `eval_*.csv` | Evaluation summary |
| `eval_*_episodes.csv` | Individual episode results |
| `videos/` | Recorded evaluation episodes |

---

## 8. Future Improvements

- **Multi-Seed Experiments:** Repeat training with different random
  seeds to improve statistical reliability.
- **Generalization:** Evaluate policies on unseen maps and more
  diverse road layouts.
- **Imperfect Traffic:** Investigate robustness against unpredictable
  drivers and pedestrians.
- **Collision Avoidance:** Improve braking behavior and safe
  following distances.
- **Temporal Architectures:** Explore alternative attention mechanisms
  and observation history lengths.
- **Sensor Robustness:** Evaluate different levels and types of
  sensor uncertainty.
- **Extended Training:** Investigate whether longer training improves
  navigation in complex traffic environments.

---

## 9. Collaborators

This project was developed as part of CS5100 — Foundations of
Artificial Intelligence at Northeastern University.

| Team Member |
|---|
| Omer Mert Sahin |
| Mehmet Onal |
| Zhenyu Xie |
| Arnav Karnik |

### References & Resources

- [CARLA Simulator](https://carla.org/)
- [CARLA Documentation](https://carla.readthedocs.io/)
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- [Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)
- [Deep Reinforcement Learning for Autonomous Driving: A Survey](https://doi.org/10.1109/TITS.2021.3054625)
- [PyTorch](https://pytorch.org/)
- [Gymnasium](https://gymnasium.farama.org/)

### Acknowledgments

This project uses Northeastern University's Explorer HPC
infrastructure for model training and evaluation.

The CARLA route planner included in `carla-rl/agents/` is
third-party code from CARLA 0.9.16, distributed under the MIT license.

Generative AI tools were used in this project to assist with
coding and debugging.

---

<p align="center">
  <b>CS5100 — Foundations of Artificial Intelligence</b>
  <br>
  Northeastern University · Fall 2026
</p>
