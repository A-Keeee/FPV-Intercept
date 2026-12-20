#!/usr/bin/env bash
# Build the V5.2 ROS 2 workspace packages. Run on Ubuntu 22.04 + ROS 2 Humble.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
bash scripts/ensure_px4_msgs.sh
set +u
source /opt/ros/humble/setup.bash
set -u
export ONNXRUNTIME_ROOT="${ONNXRUNTIME_ROOT:-/usr/local}"
export LD_LIBRARY_PATH="$ONNXRUNTIME_ROOT/lib:${LD_LIBRARY_PATH:-}"
CUDA_EP="${V6_ENABLE_CUDA_EP:-ON}"
SYMLINK_ARGS=()
if [[ "${SYMLINK_INSTALL:-0}" == "1" ]]; then SYMLINK_ARGS+=(--symlink-install); fi
PACKAGES=(uav_rl_guidance uav_vision_svpn_ttc)
if [[ "${FULL_SITL:-0}" == "1" ]]; then
  PACKAGES+=(roc_fpv_camera uav_ard_mav uav_target_sim)
fi
colcon build --base-paths src "${SYMLINK_ARGS[@]}" \
  --packages-up-to "${PACKAGES[@]}" \
  --parallel-workers "${PARALLEL_WORKERS:-2}" \
  --cmake-args -DCMAKE_BUILD_TYPE=Release \
               -DONNXRUNTIME_ROOT="$ONNXRUNTIME_ROOT" \
               -DV6_ENABLE_CUDA_EP="$CUDA_EP"
echo "Built. Source install/setup.bash before launching."
