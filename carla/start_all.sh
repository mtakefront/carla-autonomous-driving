#!/bin/bash
# GPU node: CARLA with rendering + the hero car + Live View (live_view.py, port 8080).
# Used by carla-view on the Mac. For CPU training jobs see start_train_cpu_keep.sh.
set -e

source "$(dirname "${BASH_SOURCE[0]}")/carla_common.sh"

CARLA_PID=""
LIVE_PID=""

cleanup() {
    echo "Stopping CARLA and Live View..."
    [[ -n "$LIVE_PID" ]] && kill "$LIVE_PID" 2>/dev/null || true
    [[ -n "$CARLA_PID" ]] && kill "$CARLA_PID" 2>/dev/null || true
    wait 2>/dev/null || true
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# One CARLA per node: another job of mine already serving port 2000 here would get a
# second hero car spawned into its world. Leave instead.
if carla_answers 3.0; then
    echo "Port $CARLA_PORT already serves a CARLA on $(hostname): not starting here."
    exit 3
fi
echo "Starting CARLA..."
"$CARLA_DIR/start_carla.sh" "$CARLA_PORT" &
CARLA_PID=$!
wait_for_carla || exit 1
spawn_hero
echo "CARLA is ready!"
echo "Starting Live View..."

"$PYTHON" -u "$PROJECT_DIR/live_view.py" &
LIVE_PID=$!

echo "Live View: port 8080"
echo "Press Ctrl+C to stop both services."

# Blocks until Ctrl+C or CARLA exits; Live View crashing does not stop CARLA
wait "$CARLA_PID"
