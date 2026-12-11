#!/bin/bash
# CPU-only environment: CARLA without rendering (-nullrhi) + spawned vehicle.
# No GPU, no Live View, no training; run training yourself in this job.
set -e

source "$(dirname "${BASH_SOURCE[0]}")/carla_common.sh"

CARLA_PID=""

cleanup() {
    echo "Stopping CARLA..."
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
echo "Starting CARLA (CPU, no rendering)..."
"$CARLA_DIR/start_carla_cpu.sh" "$CARLA_PORT" &
CARLA_PID=$!
wait_for_carla || exit 1
spawn_hero

echo
echo "CARLA is ready (CPU, no rendering)."
echo "Job: $SLURM_JOB_ID   Node: $(hostname)   Port: $CARLA_PORT"
echo "Open a shell in this job from another terminal:"
echo "  srun --jobid=$SLURM_JOB_ID --overlap --pty bash"
echo "Press Ctrl+C to stop CARLA and end the job."

wait "$CARLA_PID"
