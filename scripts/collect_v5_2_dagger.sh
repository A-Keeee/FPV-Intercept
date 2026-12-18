#!/usr/bin/env bash
# Collect one V5.2 DAgger round on Student-visited states.
# Usage: ./scripts/collect_v5_2_dagger.sh [round_index 1-based] [base_dataset_or_student_ckpt]
# Env overrides: BASE_DATA, STUDENT_CKPT, EPISODES, SEED, OUT, DEVICE.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
ROUND="${1:-1}"
BASE_DATA="${BASE_DATA:-data/v5_2/teacher/train/teacher_dataset.npz}"
STUDENT_CKPT="${STUDENT_CKPT:-checkpoints/bc_policy_v5_2.pt}"
EPISODES="${EPISODES:-300}"
OUT="${OUT:-data/v5_2/dagger/round${ROUND}}"
SEED="${SEED:-$((620000 + (ROUND - 1) * EPISODES))}"
DEVICE="${DEVICE:-cuda}"
python -m guidance_rl.train.collect_dagger_data \
  --config configs/svpn_ttc_v5_2.yaml \
  --policy-ckpt "$STUDENT_CKPT" \
  --base-data "$BASE_DATA" \
  --episodes "$EPISODES" \
  --seed "$SEED" \
  --beta-start "${BETA_START:-0.65}" \
  --beta-end "${BETA_END:-0.10}" \
  --out "$OUT" \
  --device "$DEVICE"
