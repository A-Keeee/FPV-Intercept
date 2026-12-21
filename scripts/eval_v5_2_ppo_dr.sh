#!/usr/bin/env bash
# Evaluate a V5.2-PPO iteration-2 checkpoint under one or more SITL-domain
# conditions.  All runs use CPU batched evaluation with the exact per-episode
# batch=1 code path (see results/v5_2_ppo/analysis/eval_batch/benchmark.md).
#
# Condition groups:
#   clean       configs/svpn_ttc_v5_2_ppo.yaml            (delivered clean protocol)
#   dr          configs/svpn_ttc_v5_2_ppo_dr_eval.yaml   (conservative SITL impairment)
#   sitl_like   configs/svpn_ttc_v5_2_ppo_dr_sitl_like.yaml (impairment + SITL hover geometry)
#   sitl_clean  configs/svpn_ttc_v5_2_ppo_dr_sitl_like_clean.yaml (clean hover geometry)
#
# Environment overrides:
#   POLICY=ppo|bc|svpn  CKPT=...  TAG=...  EVAL_GROUPS="clean dr sitl_like"
#   SEEDS="700000"  RADII="0.5 0.6 0.8"  MIXED=200  PER_MODE=30
#   OUT_ROOT=results/v5_2_ppo_dr  DEVICE=cpu  BATCH_SIZE=16
#
# Example (new PPO candidate, selection protocol):
#   POLICY=ppo CKPT=checkpoints/ppo_policy_v5_2_dr.pt TAG=ppo_dr \
#     EVAL_GROUPS="clean dr sitl_like" SEEDS="700000 400000" ...
#
# Note: for `sitl_like`/`sitl_clean`, pass the separate seed block 400000+
# (defaults below handle this automatically if SEEDS is unset).
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

POLICY="${POLICY:-ppo}"
TAG="${TAG:-ppo_dr}"
# NOTE: do not name this variable GROUPS: bash treats GROUPS as a special
# array of group IDs (e.g. "1000"), which would shadow any default.
EVAL_GROUPS="${EVAL_GROUPS:-clean dr sitl_like}"
RADII="${RADII:-0.5 0.6 0.8}"
MIXED="${MIXED:-200}"
PER_MODE="${PER_MODE:-30}"
OUT_ROOT="${OUT_ROOT:-results/v5_2_ppo_dr}"
DEVICE="${DEVICE:-cpu}"
BATCH_SIZE="${BATCH_SIZE:-16}"

case "$POLICY" in
  ppo) SUITE_POLICY="rl"; CKPT="${CKPT:-checkpoints/ppo_policy_v5_2_dr.pt}" ;;
  bc)  SUITE_POLICY="bc"; CKPT="${CKPT:-checkpoints/bc_policy_v5_2_sitl_dr_dagger2.pt}" ;;
  svpn) SUITE_POLICY="svpn"; CKPT="" ;;
  *) echo "POLICY must be ppo|bc|svpn" >&2; exit 2 ;;
esac

run_one() {
  local group="$1" config="$2" seed="$3" radii="$4" out_dir="$5" split="$6"
  for R in $radii; do
    local rtag; rtag="$(printf '%s' "$R" | tr -d '.')"
    local tag="${TAG}_hit${rtag}_seed${seed}"
    local aud_args=()
    for f in data/v5_2/teacher/train/teacher_dataset.npz \
             data/v5_2/teacher/validation/teacher_dataset.npz \
             data/v5_2/dagger/round1/teacher_dataset.npz \
             data/v5_2_sitl_dr/teacher/train/teacher_dataset.npz \
             data/v5_2_sitl_dr/teacher/validation/teacher_dataset.npz \
             data/v5_2_sitl_dr/dagger/round1/teacher_dataset.npz \
             data/v5_2_sitl_dr/dagger/round2/teacher_dataset.npz; do
      [[ -f "$f" ]] && aud_args+=(--audit-data "$f")
    done
    echo "=== [${group}] ${tag} policy=${SUITE_POLICY} hit_radius=${R} split=${split} ==="
    python -m guidance_rl.eval.eval_suite \
      --config "$config" --policy "$SUITE_POLICY" \
      ${CKPT:+--ckpt "$CKPT"} \
      --seed "$seed" --episodes-mixed "$MIXED" --episodes-per-mode "$PER_MODE" \
      --hit-radius "$R" --split "$split" \
      --device "$DEVICE" --batch-size "$BATCH_SIZE" \
      --out-dir "${out_dir}/${tag}" \
      "${aud_args[@]}"
  done
}

for group in $EVAL_GROUPS; do
  case "$group" in
    clean)
      for seed in ${SEEDS:-700000}; do
        run_one clean configs/svpn_ttc_v5_2_ppo.yaml "$seed" "$RADII" \
          "${OUT_ROOT}/selection_clean" selection
      done
      ;;
    dr)
      for seed in ${SEEDS:-700000}; do
        run_one dr configs/svpn_ttc_v5_2_ppo_dr_eval.yaml "$seed" "$RADII" \
          "${OUT_ROOT}/selection_dr" selection
      done
      ;;
    sitl_like)
      for seed in ${SITL_SEEDS:-400000}; do
        run_one sitl_like configs/svpn_ttc_v5_2_ppo_dr_sitl_like.yaml "$seed" \
          "${RADII}" "${OUT_ROOT}/selection_sitl_like" selection
      done
      ;;
    sitl_clean)
      for seed in ${SITL_SEEDS:-400000}; do
        run_one sitl_clean configs/svpn_ttc_v5_2_ppo_dr_sitl_like_clean.yaml "$seed" \
          "${RADII}" "${OUT_ROOT}/selection_sitl_clean" selection
      done
      ;;
    *) echo "unknown group: $group" >&2; exit 2 ;;
  esac
done
