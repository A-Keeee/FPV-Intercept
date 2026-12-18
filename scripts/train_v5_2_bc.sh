#!/usr/bin/env bash
# Train risk-aware recurrent BC on V5.2 corrected-geometry data.
# Optional env: DATA, VAL_DATA, OUT, INIT_CKPT, EPOCHS, BATCH_SIZE, SEED, DEVICE.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
CONFIG="${CONFIG:-configs/svpn_ttc_v5_2.yaml}"
DATA="${DATA:-data/v5_2/teacher/train/teacher_dataset.npz}"
VAL_DATA="${VAL_DATA:-data/v5_2/teacher/validation/teacher_dataset.npz}"
OUT="${OUT:-checkpoints/bc_policy_v5_2.pt}"
INIT_CKPT="${INIT_CKPT:-}"
DEVICE="${DEVICE:-cuda}"
EPOCHS="${EPOCHS:-}"
BATCH_SIZE="${BATCH_SIZE:-128}"
SEED="${SEED:-5202}"
ARGS=(--config "$CONFIG" --data "$DATA" --val-data "$VAL_DATA" --out "$OUT"
  --device "$DEVICE" --batch-size "$BATCH_SIZE" --seed "$SEED")
if [[ -n "$EPOCHS" ]]; then ARGS+=(--epochs "$EPOCHS"); fi
if [[ -n "$INIT_CKPT" ]]; then ARGS+=(--init-ckpt "$INIT_CKPT"); fi
python -m guidance_rl.train.train_bc "${ARGS[@]}"
