#!/bin/bash
# Start CARLA 0.9.16 server (Apptainer) on a CPU node, with rendering fully off.
# Usage: ./start_carla_cpu.sh [rpc_port] [extra CARLA args...]
#
# -nullrhi disables the renderer, so no GPU (and none of the NVIDIA/EGL/Vulkan
# fixes in start_carla.sh) is needed. Camera sensors and Live View do not work;
# the RL env uses no camera, so training is fine.

PORT=${1:-2000}
shift || true
CARLA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XDG_DIR="/tmp/xdg-runtime-$USER"
mkdir -p "$XDG_DIR" && chmod 700 "$XDG_DIR"

exec apptainer exec \
  --env XDG_RUNTIME_DIR="$XDG_DIR" \
  "$CARLA_DIR/carla-0.9.16.sif" \
  /workspace/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping CarlaUE4 \
  -nullrhi -nosound -carla-rpc-port="$PORT" "$@"
