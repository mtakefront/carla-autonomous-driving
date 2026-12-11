# agents (third-party: CARLA route planner)

Copied unchanged from CARLA 0.9.16 (`PythonAPI/carla/agents` in
https://github.com/carla-simulator/carla, also at `/workspace/PythonAPI/carla/agents` in the
`carlasim/carla:0.9.16` image), because the `carla` pip package does not include it.
Copyright (c) 2018-2020 CVC, MIT license (see the header of each file).

Only the files the environment needs are kept:

- `navigation/global_route_planner.py`: shortest route over the road graph and the
  LEFT / RIGHT / STRAIGHT maneuver at each junction (`carla_env.py` uses `trace_route`)
- `navigation/local_planner.py`: the `RoadOption` maneuver enum
- `navigation/controller.py`, `tools/misc.py`: imported by `local_planner.py`

The ready-made CARLA driving agents (basic, behavior and constant-velocity agent) are not used.
