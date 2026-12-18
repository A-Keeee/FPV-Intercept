#!/usr/bin/env bash
# Stage-B teacher-heavy recurrent PPO for V5.2 (0.8 m BC -> 0.5 m).
#
# Initialises from the Stage-A teacher-guided DAgger warm-start
# (checkpoints/bc_policy_v5_2_hg80_dagger1.pt, produced by
# scripts/build_v5_2_hg80_warmstart.sh from the delivered 0.8 m BC actor).
# The final recipe is encoded in configs/svpn_ttc_v5_2_ppo.yaml (HG80 teacher,
# pi_weight 0.2, teacher BC 2.0, warm anchor 0.2, GRU frozen, 32x256, 100k).
#
# Env overrides:
#   CONFIG=configs/svpn_ttc_v5_2_ppo.yaml
#   BC_INIT=checkpoints/bc_policy_v5_2_hg80_dagger1.pt
#   OUT_DIR=checkpoints/ppo_v5_2/run       LOGDIR=runs/ppo_v5_2/run
#   STEPS=100000 ENVS=32 ROLLOUT=256 SEED=43 DEVICE=cuda
#   EVAL_EVERY=2 EVAL_EPISODES=100 EVAL_WORKERS=16
#   EXTRA_ARGS="--lr 3e-5 ..." (override config fields)
# Any additional command-line arguments are forwarded to train_ppo_v52.py.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
PYTHON_BIN="${PYTHON_BIN:-python3}"

CONFIG="${CONFIG:-configs/svpn_ttc_v5_2_ppo.yaml}"
BC_INIT="${BC_INIT:-checkpoints/bc_policy_v5_2_hg80_dagger1.pt}"
OUT_DIR="${OUT_DIR:-checkpoints/ppo_v5_2/W5_repro}"
LOGDIR="${LOGDIR:-runs/ppo_v5_2/W5_repro}"
STEPS="${STEPS:-${TOTAL_STEPS:-}}"
ENVS="${ENVS:-${NUM_ENVS:-}}"
ROLLOUT="${ROLLOUT:-${ROLLOUT_STEPS:-}}"
SEED="${SEED:-}"
DEVICE="${DEVICE:-cuda}"
EVAL_EVERY="${EVAL_EVERY:-}"
EVAL_EPISODES="${EVAL_EPISODES:-}"
EVAL_WORKERS="${EVAL_WORKERS:-}"

ARGS=(--config "$CONFIG" --bc-init "$BC_INIT" --out-dir "$OUT_DIR"
  --logdir "$LOGDIR" --device "$DEVICE")
[[ -n "$STEPS" ]] && ARGS+=(--total-steps "$STEPS")
[[ -n "$ENVS" ]] && ARGS+=(--num-envs "$ENVS")
[[ -n "$ROLLOUT" ]] && ARGS+=(--rollout-steps "$ROLLOUT")
[[ -n "$SEED" ]] && ARGS+=(--seed "$SEED")
[[ -n "$EVAL_EVERY" ]] && ARGS+=(--eval-every "$EVAL_EVERY")
[[ -n "$EVAL_EPISODES" ]] && ARGS+=(--eval-episodes "$EVAL_EPISODES")
[[ -n "$EVAL_WORKERS" ]] && ARGS+=(--eval-workers "$EVAL_WORKERS")

# shellcheck disable=SC2086
exec "$PYTHON_BIN" -m guidance_rl.train.train_ppo_v52 "${ARGS[@]}" ${EXTRA_ARGS:-} "$@"
