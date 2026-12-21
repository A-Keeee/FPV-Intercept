#!/usr/bin/env bash
# Iteration-2 PPO arms (SITL-domain robust candidate + reward-only ablation).
#
#   main         : teacher-heavy W5-style recipe on the DR training config
#                  (pi_weight 0.2, HG80 teacher BC 2.0, anchor 0.2, GRU frozen,
#                   w_smooth 0.10, 150k steps)
#   reward_only  : no teacher BC (pi_weight 1.0, bc_reg 0.0), same anchor 0.2
#                  and same DR config/reward; isolates reward + anchor contribution
#
# Usage:
#   ./scripts/run_v5_2_ppo_dr_arms.sh main
#   ./scripts/run_v5_2_ppo_dr_arms.sh reward_only
#   ./scripts/run_v5_2_ppo_dr_arms.sh all      # both in parallel
#
# Env overrides: STEPS (150000), EVAL_WORKERS (6), SEED for main (43) /
# reward_only (44), BC_INIT, CONFIG.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
ARM="${1:-all}"
STEPS="${STEPS:-150000}"
EVAL_WORKERS="${EVAL_WORKERS:-6}"
CONFIG="${CONFIG:-configs/svpn_ttc_v5_2_ppo_dr.yaml}"
BC_INIT="${BC_INIT:-checkpoints/bc_policy_v5_2_sitl_dr_dagger2.pt}"
LOG_DIR="${LOG_DIR:-results/v5_2_ppo_dr/experiments/logs}"
mkdir -p "$LOG_DIR"

run_main() {
  CONFIG="$CONFIG" BC_INIT="$BC_INIT" \
  OUT_DIR="${MAIN_OUT:-checkpoints/ppo_v5_2_dr/main}" \
  LOGDIR="${MAIN_LOGDIR:-runs/ppo_v5_2_dr/main}" \
  STEPS="$STEPS" SEED="${MAIN_SEED:-43}" EVAL_WORKERS="$EVAL_WORKERS" \
    ./scripts/train_v5_2_ppo_dr.sh > "$LOG_DIR/ppo_main.log" 2>&1
}

run_reward() {
  CONFIG="$CONFIG" BC_INIT="$BC_INIT" \
  OUT_DIR="${REWARD_OUT:-checkpoints/ppo_v5_2_dr/reward_only}" \
  LOGDIR="${REWARD_LOGDIR:-runs/ppo_v5_2_dr/reward_only}" \
  STEPS="$STEPS" SEED="${REWARD_SEED:-44}" EVAL_WORKERS="$EVAL_WORKERS" \
  EXTRA_ARGS="--pi-weight 1.0 --bc-reg-coef 0.0 --bc-anchor-coef 0.2 --close-bc-boost 1.0 --close-anchor-scale 1.0" \
    ./scripts/train_v5_2_ppo_dr.sh > "$LOG_DIR/ppo_reward_only.log" 2>&1
}

case "$ARM" in
  main) run_main ;;
  reward_only|reward) run_reward ;;
  all)
    run_main &
    p1=$!
    run_reward &
    p2=$!
    wait "$p1"
    wait "$p2"
    ;;
  *) echo "Usage: $0 main|reward_only|all" >&2; exit 2 ;;
esac
echo "PPO arms done ($ARM). Logs: $LOG_DIR"
