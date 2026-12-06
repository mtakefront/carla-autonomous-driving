#!/bin/bash
# CPU-only environment: CARLA without rendering (-nullrhi) + spawned vehicle.
# No GPU, no Live View, no training; run training yourself in this job.
set -e

CARLA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$CARLA_DIR/../carla-rl" && pwd)"
PYTHON="$PROJECT_DIR/env/bin/python"

CARLA_PID=""

cleanup() {
    echo "Stopping CARLA..."
    [[ -n "$CARLA_PID" ]] && kill "$CARLA_PID" 2>/dev/null || true
    wait 2>/dev/null || true
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Starting CARLA (CPU, no rendering)..."
"$CARLA_DIR/start_carla_cpu.sh" 2000 &
CARLA_PID=$!

echo "Waiting for CARLA to become ready..."
ready=0
for i in {1..120}; do
    if ! kill -0 "$CARLA_PID" 2>/dev/null; then
        echo "CARLA exited unexpectedly."
        exit 1
    fi
    if "$PYTHON" -c '
import carla
client = carla.Client("127.0.0.1", 2000)
client.set_timeout(2.0)
client.get_world()
' >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 2
done

if [[ "$ready" -ne 1 ]]; then
    echo "CARLA did not become ready."
    exit 1
fi

echo "Spawning vehicle..."
"$PYTHON" "$PROJECT_DIR/spawn_vehicle.py"

echo
echo "CARLA is ready (CPU, no rendering)."
echo "Job: $SLURM_JOB_ID   Node: $(hostname)   Port: 2000"
echo "Open a shell in this job from another terminal:"
echo "  srun --jobid=$SLURM_JOB_ID --overlap --pty bash"
echo "Press Ctrl+C to stop CARLA and end the job."

wait "$CARLA_PID"
