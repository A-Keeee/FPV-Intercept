#!/usr/bin/env bash
# Small fixed-seed closed-loop smoke comparison (BC vs SVPN) in the corrected V5.2 Gym.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
SEED="${SEED:-1700000}"
MIXED="${MIXED:-50}"
PER_MODE="${PER_MODE:-20}"
DEVICE="${DEVICE:-cuda}"
CKPT="${CKPT:-checkpoints/bc_policy_v5_2.pt}"
SEED="$SEED" MIXED="$MIXED" PER_MODE="$PER_MODE" DEVICE="$DEVICE" \
  POLICY=svpn OUT_TAG="svpn_smoke_seed${SEED}" OUT_DIR="results/v5_2_smoke/svpn_seed${SEED}" \
  ./scripts/eval_v5_2_suite.sh
SEED="$SEED" MIXED="$MIXED" PER_MODE="$PER_MODE" DEVICE="$DEVICE" \
  POLICY=bc CKPT="$CKPT" OUT_TAG="bc_smoke_seed${SEED}" OUT_DIR="results/v5_2_smoke/bc_seed${SEED}" \
  ./scripts/eval_v5_2_suite.sh
