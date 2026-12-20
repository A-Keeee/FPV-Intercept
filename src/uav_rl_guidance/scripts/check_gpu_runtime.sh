#!/usr/bin/env bash
set -euo pipefail

ORT_ROOT="${ONNXRUNTIME_ROOT:-/usr/local}"
echo "=== NVIDIA driver ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "nvidia-smi not found"
fi

echo
echo "=== ONNX Runtime C++ files ==="
for f in \
  "${ORT_ROOT}/include/onnxruntime_cxx_api.h" \
  "${ORT_ROOT}/lib/libonnxruntime.so"; do
  if [[ -e "$f" ]]; then echo "OK  $f"; else echo "MISS $f"; fi
done

echo
echo "=== ORT shared-library dependencies ==="
if [[ -e "${ORT_ROOT}/lib/libonnxruntime.so" ]]; then
  ldd "${ORT_ROOT}/lib/libonnxruntime.so" | grep -E 'not found|cuda|cudnn|cublas|onnxruntime' || true
fi
if [[ -e "${ORT_ROOT}/lib/libonnxruntime_providers_cuda.so" ]]; then
  echo "--- CUDA provider plugin ---"
  ldd "${ORT_ROOT}/lib/libonnxruntime_providers_cuda.so" | grep -E 'not found|cuda|cudnn|cublas|onnxruntime' || true
else
  echo "CUDA provider plugin not found as a separate .so (some releases bundle it differently)."
fi

echo
echo "=== CUDA runtime libraries visible to loader ==="
ldconfig -p | grep -E 'libcudart.so|libcublas.so|libcudnn.so' | head -30 || true

echo
echo "Set if needed:"
echo "  export ONNXRUNTIME_ROOT=${ORT_ROOT}"
echo "  export LD_LIBRARY_PATH=${ORT_ROOT}/lib:\${LD_LIBRARY_PATH}"
