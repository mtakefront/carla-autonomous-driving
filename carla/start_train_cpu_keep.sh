#!/bin/bash
# Training job: CARLA without rendering (-nullrhi) + the hero car, then the given training
# command in carla-rl/ with its output in the given log. When training ends the job stays open
# (CARLA keeps running) until the time limit or scancel, so more runs can use it with
#   srun --jobid=<job> --overlap ...
# The Slurm time limit sends SIGTERM: the trainer saves and exits. submit_runs.sh submits these:
#   sbatch ... --wrap="$HOME/carla-autonomous-driving/carla/start_train_cpu_keep.sh \
#       $HOME/carla-autonomous-driving/carla-rl/only_rule_mlp.log python -u train_mlp.py --mode only_rule --steps 500000 --no-render"
set -e

source "$(dirname "${BASH_SOURCE[0]}")/carla_common.sh"
TRAIN_LOG="$1"; shift

CARLA_PID=""
TRAIN_PID=""
cleanup() {
    [[ -n "$TRAIN_PID" ]] && kill -INT "$TRAIN_PID" 2>/dev/null && wait "$TRAIN_PID" 2>/dev/null || true
    echo "Stopping CARLA..."
    [[ -n "$CARLA_PID" ]] && kill "$CARLA_PID" 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

# Another job of mine on this node already has CARLA on port 2000: connecting to it
# would spawn a second hero car into ITS world (a parked obstacle there). Leave instead.
if carla_answers 3.0; then
    echo "Port $CARLA_PORT already serves a CARLA on $(hostname): not starting here (would clash)."
    exit 3
fi
echo "Starting CARLA (CPU, no rendering)..."
"$CARLA_DIR/start_carla_cpu.sh" "$CARLA_PORT" &
CARLA_PID=$!
wait_for_carla || exit 1
spawn_hero
echo "CARLA ready. Job $SLURM_JOB_ID on $(hostname). Training: $* -> $TRAIN_LOG"

# The training command, in carla-rl/ with its venv; its output goes to TRAIN_LOG.
cd "$PROJECT_DIR"
source "$PROJECT_DIR/env/bin/activate"
"$@" > "$TRAIN_LOG" 2>&1 &
TRAIN_PID=$!
status=0
wait "$TRAIN_PID" || status=$?
TRAIN_PID=""
echo "Training exited with status $status"
# keep the job (and CARLA) open until the Slurm time limit or scancel,
# so more runs can be started in it with: srun --jobid=<job> --overlap ...
echo "Job stays open: CARLA keeps running. scancel $SLURM_JOB_ID to release it."
wait "$CARLA_PID"
exit $status
