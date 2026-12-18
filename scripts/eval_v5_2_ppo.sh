#!/usr/bin/env bash
# Multi-radius evaluation for BC / PPO / SVPN on selection or final test seeds.
#
# Examples:
#   # selection (model selection, never final test):
#   POLICY=ppo CKPT=checkpoints/ppo_v5_2/A_base/best_eval.pt SEEDS="700000" \
#     RADII="0.5 0.6 0.8" MIXED=100 PER_MODE=30 SPLIT=selection \
#     OUT_ROOT=results/v5_2_ppo/selection/A_base ./scripts/eval_v5_2_ppo.sh
#
#   # frozen final test:
#   POLICY=ppo CKPT=checkpoints/ppo_policy_v5_2.pt SEEDS="950000 1700000" \
#     RADII="0.5 0.6 0.8" MIXED=200 PER_MODE=100 SPLIT=test \
#     OUT_ROOT=results/v5_2_ppo/final ./scripts/eval_v5_2_ppo.sh
#
# Env: POLICY=bc|ppo|svpn, CKPT, SEEDS, RADII, MIXED, PER_MODE, BATCH_SIZE=16,
#      DEVICE=cpu, CONFIG=configs/svpn_ttc_v5_2_ppo.yaml, SPLIT=test|selection,
#      OUT_ROOT=results/v5_2_ppo/final
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

CONFIG="${CONFIG:-configs/svpn_ttc_v5_2_ppo.yaml}"
POLICY="${POLICY:-ppo}"
SEEDS="${SEEDS:-950000 1700000}"
RADII="${RADII:-0.5 0.6 0.8}"
MIXED="${MIXED:-200}"
PER_MODE="${PER_MODE:-100}"
BATCH_SIZE="${BATCH_SIZE:-16}"
DEVICE="${DEVICE:-cpu}"
SPLIT="${SPLIT:-test}"
OUT_ROOT="${OUT_ROOT:-results/v5_2_ppo/${SPLIT}}"

case "$POLICY" in
  ppo)
    SUITE_POLICY="rl"
    CKPT="${CKPT:-checkpoints/ppo_policy_v5_2.pt}"
    TAG_PREFIX="${TAG_PREFIX:-ppo}"
    ;;
  bc)
    SUITE_POLICY="bc"
    CKPT="${CKPT:-checkpoints/bc_policy_v5_2.pt}"
    TAG_PREFIX="${TAG_PREFIX:-bc}"
    ;;
  svpn)
    SUITE_POLICY="svpn"
    CKPT=""
    TAG_PREFIX="${TAG_PREFIX:-svpn}"
    ;;
  *) echo "POLICY must be bc|ppo|svpn" >&2; exit 2 ;;
esac

for SEED in $SEEDS; do
  for R in $RADII; do
    RTAG="$(printf '%s' "$R" | tr -d '.')"
    TAG="${TAG_PREFIX}_hit${RTAG}_seed${SEED}"
    echo "=== ${TAG} (${SUITE_POLICY}, hit_radius=${R}, split=${SPLIT}) ==="
    SPLIT="$SPLIT" SEED="$SEED" MIXED="$MIXED" PER_MODE="$PER_MODE" \
      DEVICE="$DEVICE" BATCH_SIZE="$BATCH_SIZE" CONFIG="$CONFIG" \
      HIT_RADIUS="$R" POLICY="$SUITE_POLICY" CKPT="$CKPT" \
      OUT_TAG="$TAG" OUT_DIR="${OUT_ROOT}/${TAG}" \
      ./scripts/eval_v5_2_suite.sh
  done
done
