#!/bin/bash
# Shared by start_train_cpu_keep.sh, start_all_cpu.sh and start_all.sh (sourced, not run):
# the repository paths, the CARLA readiness check and the hero-car spawn.

CARLA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$CARLA_DIR/../carla-rl" && pwd)"
PYTHON="$PROJECT_DIR/env/bin/python"
CARLA_PORT=2000

# True if a CARLA server answers on CARLA_PORT on this node (optional timeout in s).
carla_answers() {
    "$PYTHON" -c "
import carla
c = carla.Client('127.0.0.1', $CARLA_PORT); c.set_timeout(${1:-2.0}); c.get_world()" >/dev/null 2>&1
}

# Waits up to 4 min until the server started as CARLA_PID answers; fails if it exits first.
wait_for_carla() {
    echo "Waiting for CARLA to become ready..."
    for _ in {1..120}; do
        kill -0 "$CARLA_PID" 2>/dev/null || { echo "CARLA exited unexpectedly."; return 1; }
        carla_answers && return 0
        sleep 2
    done
    echo "CARLA did not become ready."
    return 1
}

# Spawns the ego car (role name "hero"); the environment finds it by that name.
spawn_hero() {
    echo "Spawning the hero car..."
    "$PYTHON" "$PROJECT_DIR/spawn_vehicle.py"
}
