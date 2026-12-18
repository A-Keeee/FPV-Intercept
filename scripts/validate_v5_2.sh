#!/usr/bin/env bash
# Python/contract/data validation for V5.2. Add ONNX_PARITY=1 after exporting if desired.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest guidance_rl/tests -q
python scripts/check_v5_contract.py
python -m guidance_rl.train.validate_bc_data \
  --config configs/svpn_ttc_v5_2.yaml \
  --data data/v5_2/teacher/train/teacher_dataset.npz \
  --compare-data data/v5_2/teacher/validation/teacher_dataset.npz
python -m guidance_rl.train.validate_bc_data \
  --config configs/svpn_ttc_v5_2.yaml \
  --data data/v5_2/teacher/validation/teacher_dataset.npz
if [[ "${ONNX_PARITY:-0}" == "1" ]]; then
  python scripts/check_v5_2_onnx.py
fi
