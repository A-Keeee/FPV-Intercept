#!/usr/bin/env bash
set -euo pipefail

WS_ROOT="${1:-$(pwd)}"
ORT_ROOT="${ONNXRUNTIME_ROOT:-/usr/local}"

if [[ ! -f "${WS_ROOT}/src/uav_rl_guidance/package.xml" && ! -f "${WS_ROOT}/uav_rl_guidance/package.xml" ]]; then
  echo "Run from the workspace root containing uav_rl_guidance, or pass that path as an argument." >&2
  exit 2
fi

source /opt/ros/humble/setup.bash
if [[ -f "${WS_ROOT}/install/setup.bash" ]]; then
  source "${WS_ROOT}/install/setup.bash"
fi
export ONNXRUNTIME_ROOT="${ORT_ROOT}"
export LD_LIBRARY_PATH="${ORT_ROOT}/lib:${LD_LIBRARY_PATH:-}"

cd "${WS_ROOT}"
colcon build --symlink-install \
  --packages-select uav_rl_guidance \
  --parallel-workers 1 \
  --cmake-args \
    -DCMAKE_BUILD_TYPE=Release \
    -DONNXRUNTIME_ROOT="${ORT_ROOT}" \
    -DV6_ENABLE_CUDA_EP=ON

echo
echo "Build completed. Next run:"
echo "  source install/setup.bash"
echo "  export LD_LIBRARY_PATH=${ORT_ROOT}/lib:\${LD_LIBRARY_PATH}"
