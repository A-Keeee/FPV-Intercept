#!/usr/bin/env bash
# Evaluate SVPN-TTC, BC or PPO on one fixed seed block.
# Env: SEED=950000, MIXED=200, PER_MODE=100, POLICY=bc|svpn|rl, CKPT, OUT_TAG,
#      TRACE_DIR, SPLIT=test|selection, CONFIG, HIT_RADIUS, BATCH_SIZE, DEVICE.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
CONFIG="${CONFIG:-configs/svpn_ttc_v5_2.yaml}"
SEED="${SEED:-950000}"
MIXED="${MIXED:-200}"
PER_MODE="${PER_MODE:-100}"
POLICY="${POLICY:-bc}"
SPLIT="${SPLIT:-test}"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-1}"
HIT_RADIUS="${HIT_RADIUS:-}"
CKPT="${CKPT:-checkpoints/bc_policy_v5_2.pt}"
OUT_TAG="${OUT_TAG:-${POLICY}_seed${SEED}}"
OUT_DIR="${OUT_DIR:-results/v5_2_${OUT_TAG}}"
ARGS=(--config "$CONFIG" --policy "$POLICY" --split "$SPLIT"
  --seed "$SEED" --episodes-mixed "$MIXED" --episodes-per-mode "$PER_MODE"
  --device "$DEVICE" --batch-size "$BATCH_SIZE" --out-dir "$OUT_DIR")
if [[ -n "$HIT_RADIUS" ]]; then ARGS+=(--hit-radius "$HIT_RADIUS"); fi
if [[ "$POLICY" != "svpn" ]]; then ARGS+=(--ckpt "$CKPT"); fi
if [[ -n "${TRACE_DIR:-}" ]]; then ARGS+=(--trace-dir "$TRACE_DIR"); fi
for f in data/v5_2/teacher/train/teacher_dataset.npz \
         data/v5_2/teacher/validation/teacher_dataset.npz \
         data/v5_2/dagger/round1/teacher_dataset.npz \
         data/v5_2/dagger/round2/teacher_dataset.npz \
         data/v5_2/dagger/round3/teacher_dataset.npz; do
  if [[ -f "$f" ]]; then ARGS+=(--audit-data "$f"); fi
done
python -m guidance_rl.eval.eval_suite "${ARGS[@]}"
