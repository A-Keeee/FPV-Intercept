#!/usr/bin/env bash
# Export the V5.2 GRU Actor to ONNX and write its metadata sidecar.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
CONFIG="${CONFIG:-configs/svpn_ttc_v5_2.yaml}"
CKPT="${CKPT:-checkpoints/bc_policy_v5_2.pt}"
OUT="${OUT:-src/uav_rl_guidance/models/bc_policy_v5_2.onnx}"
python -m guidance_rl.export \
  --config "$CONFIG" \
  --ckpt "$CKPT" \
  --out "$OUT"
python scripts/check_v5_2_onnx.py \
  --config "$CONFIG" \
  --ckpt "$CKPT" \
  --onnx "$OUT"

# With --symlink-install, files created after the last colcon build are not
# automatically linked into install/. Sync them so `ros2 launch` can use the
# package-relative model path immediately.
INSTALL_MODELS="install/uav_rl_guidance/share/uav_rl_guidance/models"
if [[ -d "$INSTALL_MODELS" ]]; then
  for src in "$OUT" "${OUT%.onnx}_meta.json"; do
    dst="$INSTALL_MODELS/$(basename "$src")"
    if [[ -e "$dst" && "$(readlink -f "$dst")" == "$(readlink -f "$src")" ]]; then
      continue  # --symlink-install link already points at the source artifact
    fi
    cp -f "$src" "$dst"
  done
  echo "Synced ONNX and metadata into $INSTALL_MODELS"
fi
