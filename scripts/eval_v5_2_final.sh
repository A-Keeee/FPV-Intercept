#!/usr/bin/env bash
# Final paired BC vs SVPN evaluation. Model must be frozen before running this.
# Env: SEEDS="950000 1700000", MIXED=200, PER_MODE=100, DEVICE=cuda, CKPT=...
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
SEEDS="${SEEDS:-950000 1700000}"
MIXED="${MIXED:-200}"
PER_MODE="${PER_MODE:-100}"
DEVICE="${DEVICE:-cuda}"
CKPT="${CKPT:-checkpoints/bc_policy_v5_2.pt}"
for SEED in $SEEDS; do
  SEED="$SEED" MIXED="$MIXED" PER_MODE="$PER_MODE" DEVICE="$DEVICE" \
    POLICY=svpn OUT_TAG="svpn_seed${SEED}" OUT_DIR="results/v5_2_final/svpn_seed${SEED}" \
    ./scripts/eval_v5_2_suite.sh
  SEED="$SEED" MIXED="$MIXED" PER_MODE="$PER_MODE" DEVICE="$DEVICE" \
    POLICY=bc CKPT="$CKPT" OUT_TAG="bc_seed${SEED}" OUT_DIR="results/v5_2_final/bc_seed${SEED}" \
    ./scripts/eval_v5_2_suite.sh
done
