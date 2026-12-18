#!/usr/bin/env bash
# Frozen final-test matrix for the V5.2-PPO deliverable (CPU batched eval).
#
# Evaluates at hit_radius = 0.5 / 0.8 m on independent final test seeds
# (0.6 m is covered by the selection matrix):
#   * PPO (HG-teacher recipe, configs/svpn_ttc_v5_2_ppo.yaml)
#   * BC baseline (delivered 0.8 m model, configs/svpn_ttc_v5_2.yaml)
#   * BC-HG DAgger1 warm-start (Stage-A actor, configs/svpn_ttc_v5_2.yaml)
#   * SVPN-TTC delivered baseline (original navigation gains)
#   * SVPN-HG auxiliary expert used by PPO regularisation (nav gain 8/6/10)
#
# Env: SEEDS="950000 1700000", RADII="0.5 0.8", MIXED=200, PER_MODE=100,
#      BATCH_SIZE=16, DEVICE=cpu, OUT_ROOT=results/v5_2_ppo/final,
#      CKPT_PPO=checkpoints/ppo_policy_v5_2.pt,
#      EVAL_GROUPS="ppo bc bc_hg_dagger1 svpn svpn_hg" (subset for parallel runs)
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

SEEDS="${SEEDS:-950000 1700000}"
RADII="${RADII:-0.5 0.8}"
MIXED="${MIXED:-200}"
PER_MODE="${PER_MODE:-100}"
BATCH_SIZE="${BATCH_SIZE:-16}"
DEVICE="${DEVICE:-cpu}"
OUT_ROOT="${OUT_ROOT:-results/v5_2_ppo/final}"
CKPT_PPO="${CKPT_PPO:-checkpoints/ppo_policy_v5_2.pt}"
CKPT_BC="${CKPT_BC:-checkpoints/bc_policy_v5_2.pt}"
CKPT_BC_DAGGER="${CKPT_BC_DAGGER:-checkpoints/bc_policy_v5_2_hg80_dagger1.pt}"
EVAL_GROUPS="${EVAL_GROUPS:-ppo bc bc_hg_dagger1 svpn svpn_hg}"

run_group() {
  local policy="$1" config="$2" ckpt="$3" tag="$4"
  POLICY="$policy" CONFIG="$config" CKPT="$ckpt" TAG_PREFIX="$tag" \
    SEEDS="$SEEDS" RADII="$RADII" MIXED="$MIXED" PER_MODE="$PER_MODE" \
    BATCH_SIZE="$BATCH_SIZE" DEVICE="$DEVICE" SPLIT=test \
    OUT_ROOT="$OUT_ROOT" ./scripts/eval_v5_2_ppo.sh
}

for g in $EVAL_GROUPS; do
  case "$g" in
    ppo)          run_group ppo  configs/svpn_ttc_v5_2_ppo.yaml "$CKPT_PPO" ppo ;;
    bc)           run_group bc   configs/svpn_ttc_v5_2.yaml     "$CKPT_BC"  bc ;;
    bc_hg_dagger1) run_group bc  configs/svpn_ttc_v5_2.yaml     "$CKPT_BC_DAGGER" bc_hg_dagger1 ;;
    svpn)         run_group svpn configs/svpn_ttc_v5_2.yaml     ""          svpn ;;
    svpn_hg)      run_group svpn configs/svpn_ttc_v5_2_ppo.yaml ""          svpn_hg ;;
    *) echo "unknown group: $g" >&2; exit 2 ;;
  esac
done

python3 scripts/summarize_v5_2_ppo_eval.py "$OUT_ROOT" --out "$OUT_ROOT/summary_tables.md"
