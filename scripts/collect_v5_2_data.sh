#!/usr/bin/env bash
# Collect V5.2 schema-8 SVPN-TTC teacher demonstrations with corrected camera geometry.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
CONFIG="${CONFIG:-configs/svpn_ttc_v5_2.yaml}"
TRAIN_EPISODES="${TRAIN_EPISODES:-1800}"
VAL_EPISODES="${VAL_EPISODES:-200}"
TRAIN_SEED="${TRAIN_SEED:-120000}"
VAL_SEED="${VAL_SEED:-220000}"
python -m guidance_rl.train.collect_bc_data \
  --config "$CONFIG" --episodes "$TRAIN_EPISODES" --mode mixed \
  --seed "$TRAIN_SEED" --out data/v5_2/teacher/train
python -m guidance_rl.train.collect_bc_data \
  --config "$CONFIG" --episodes "$VAL_EPISODES" --mode mixed \
  --seed "$VAL_SEED" --out data/v5_2/teacher/validation
python -m guidance_rl.train.validate_bc_data \
  --config "$CONFIG" --data data/v5_2/teacher/train/teacher_dataset.npz \
  --compare-data data/v5_2/teacher/validation/teacher_dataset.npz
