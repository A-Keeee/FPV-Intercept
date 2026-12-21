#!/usr/bin/env bash
# Stage-B iteration 2: teacher-heavy recurrent PPO with SITL-domain perception
# impairments and circle-boosted Stage-A warm-start.
#
# Defaults to the main DR arm:
#   * config:     configs/svpn_ttc_v5_2_ppo_dr.yaml (standard target modes,
#                 episode_prob=0.7 impaired + 0.3 clean, HG80 teacher, reward v4.1)
#   * init:       checkpoints/bc_policy_v5_2_sitl_dr_dagger2.pt
#   * rollout:    32 env x 256 steps, 150k steps, W5 teacher-heavy recipe
#   * selection:  target 0.5 m mixed 100 + circle 30 vs 0.8 m baseline gate,
#                 evaluated under the same mixed impairment profile
#   * saves upd<NN>.pt at each eval for offline clean+DR Pareto selection.
#
# Env overrides: CONFIG, BC_INIT, OUT_DIR, LOGDIR, STEPS, ENVS, ROLLOUT, SEED,
#   EVAL_EVERY, EVAL_EPISODES, EVAL_WORKERS, EXTRA_ARGS (forwarded to the trainer).
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
PYTHON_BIN="${PYTHON_BIN:-python3}"

CONFIG="${CONFIG:-configs/svpn_ttc_v5_2_ppo_dr.yaml}"
BC_INIT="${BC_INIT:-checkpoints/bc_policy_v5_2_sitl_dr_dagger2.pt}"
OUT_DIR="${OUT_DIR:-checkpoints/ppo_v5_2_dr/main}"
LOGDIR="${LOGDIR:-runs/ppo_v5_2_dr/main}"
STEPS="${STEPS:-150000}"
ENVS="${ENVS:-}"
ROLLOUT="${ROLLOUT:-}"
SEED="${SEED:-}"
DEVICE="${DEVICE:-cuda}"
EVAL_EVERY="${EVAL_EVERY:-2}"
EVAL_EPISODES="${EVAL_EPISODES:-100}"
EVAL_WORKERS="${EVAL_WORKERS:-8}"

ARGS=(--config "$CONFIG" --bc-init "$BC_INIT" --out-dir "$OUT_DIR"
  --logdir "$LOGDIR" --device "$DEVICE" --total-steps "$STEPS"
  --eval-every "$EVAL_EVERY" --eval-episodes "$EVAL_EPISODES"
  --eval-workers "$EVAL_WORKERS" --keep-eval-checkpoints)
[[ -n "$ENVS" ]] && ARGS+=(--num-envs "$ENVS")
[[ -n "$ROLLOUT" ]] && ARGS+=(--rollout-steps "$ROLLOUT")
[[ -n "$SEED" ]] && ARGS+=(--seed "$SEED")
for f in data/v5_2_sitl_dr/teacher/train/teacher_dataset.npz \
         data/v5_2_sitl_dr/teacher/validation/teacher_dataset.npz \
         data/v5_2_sitl_dr/dagger/round1/teacher_dataset.npz \
         data/v5_2_sitl_dr/dagger/round2/teacher_dataset.npz; do
  [[ -f "$f" ]] && ARGS+=(--audit-data "$f")
done

# shellcheck disable=SC2086
exec "$PYTHON_BIN" -m guidance_rl.train.train_ppo_v52 "${ARGS[@]}" ${EXTRA_ARGS:-} "$@"
