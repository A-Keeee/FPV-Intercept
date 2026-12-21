#!/usr/bin/env bash
# Stage-A iteration 2 (SITL-domain robust PPO): teacher-guided warm-start + 2 DAgger rounds
# under the opt-in SITL perception impairment model (see guidance_rl/envs/impairment.py).
#
# Pipeline:
#   1. collect SVPN-HG80 0.5 m demonstrations under SITL-like impairments
#      (latency, correlated pixel jitter, miss scaling, close-range ARD-loss bursts;
#       episode_prob=0.7 mixes 70% impaired / 30% clean episodes) with a
#      circle/random-walk-boosted mode distribution;
#   2. warm-start BC from the clean Stage-A DAgger1 actor;
#   3. DAgger round 1 (student = warm BC), aggregate and retrain;
#   4. DAgger round 2 (student = DAgger1 BC), aggregate and retrain;
#   5. emit checkpoints/bc_policy_v5_2_sitl_dr_dagger2.pt as PPO init.
#
# The delivery baseline (configs/svpn_ttc_v5_2.yaml, checkpoints/bc_policy_v5_2.pt),
# the frozen W5 PPO candidate and data/checkpoints from iteration 1 are untouched.
#
# Env overrides: CONFIG, OUT_ROOT, BC_INIT, WORK_DIR, LOG_DIR,
#   TRAIN_EPISODES, VAL_EPISODES, DAGGER_EPISODES, WARM_EPOCHS, DAGGER_EPOCHS, DEVICE.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
PYTHON_BIN="${PYTHON_BIN:-python3}"

CONFIG="${CONFIG:-configs/svpn_ttc_v5_2_ppo_dr_circle.yaml}"
OUT_ROOT="${OUT_ROOT:-data/v5_2_sitl_dr}"
BC_INIT="${BC_INIT:-checkpoints/bc_policy_v5_2_hg80_dagger1.pt}"
WORK_DIR="${WORK_DIR:-checkpoints/ppo_v5_2_dr}"
LOG_DIR="${LOG_DIR:-results/v5_2_ppo_dr/experiments/logs}"
TRAIN_EPISODES="${TRAIN_EPISODES:-900}"
VAL_EPISODES="${VAL_EPISODES:-150}"
DAGGER_EPISODES="${DAGGER_EPISODES:-300}"
WARM_EPOCHS="${WARM_EPOCHS:-18}"
DAGGER_EPOCHS="${DAGGER_EPOCHS:-12}"
DEVICE="${DEVICE:-cuda}"
mkdir -p "$OUT_ROOT/teacher/train" "$OUT_ROOT/teacher/validation" \
  "$OUT_ROOT/dagger" "$WORK_DIR" "$LOG_DIR"

echo "== [1/6] collect DR teacher demonstrations at hit_radius=0.5 m (seeds 820000/830000)"
"$PYTHON_BIN" -m guidance_rl.train.collect_bc_data --config "$CONFIG" \
  --episodes "$TRAIN_EPISODES" --mode mixed --seed 820000 \
  --out "$OUT_ROOT/teacher/train" > "$LOG_DIR/collect_dr_train.log" 2>&1
"$PYTHON_BIN" -m guidance_rl.train.collect_bc_data --config "$CONFIG" \
  --episodes "$VAL_EPISODES" --mode mixed --seed 830000 \
  --out "$OUT_ROOT/teacher/validation" > "$LOG_DIR/collect_dr_val.log" 2>&1
"$PYTHON_BIN" -m guidance_rl.train.validate_bc_data --config "$CONFIG" \
  --data "$OUT_ROOT/teacher/train/teacher_dataset.npz" \
  --compare-data "$OUT_ROOT/teacher/validation/teacher_dataset.npz" \
  > "$LOG_DIR/validate_dr_teacher.log" 2>&1

echo "== [2/6] train DR teacher-guided BC warm-start (init = clean Stage-A DAgger1)"
"$PYTHON_BIN" -m guidance_rl.train.train_bc --config "$CONFIG" \
  --data "$OUT_ROOT/teacher/train/teacher_dataset.npz" \
  --val-data "$OUT_ROOT/teacher/validation/teacher_dataset.npz" \
  --init-ckpt "$BC_INIT" --out "$WORK_DIR/hg_bc_warm.pt" \
  --device "$DEVICE" --epochs "$WARM_EPOCHS" --batch-size 128 --seed 6202 \
  > "$LOG_DIR/bc_dr_warm.log" 2>&1

echo "== [3/6] DAgger round 1 (student = DR warm BC, seeds 840000-840299)"
"$PYTHON_BIN" -m guidance_rl.train.collect_dagger_data --config "$CONFIG" \
  --policy-ckpt "$WORK_DIR/hg_bc_warm.pt" \
  --base-data "$OUT_ROOT/teacher/train/teacher_dataset.npz" \
  --episodes "$DAGGER_EPISODES" --mode mixed --seed 840000 --round-index 0 \
  --beta-start 0.65 --beta-end 0.10 --out "$OUT_ROOT/dagger/round1" \
  --device "$DEVICE" > "$LOG_DIR/collect_dr_dagger1.log" 2>&1

echo "== [4/6] train DR DAgger round 1 BC"
"$PYTHON_BIN" -m guidance_rl.train.train_bc --config "$CONFIG" \
  --data "$OUT_ROOT/dagger/round1/teacher_dataset.npz" \
  --val-data "$OUT_ROOT/teacher/validation/teacher_dataset.npz" \
  --init-ckpt "$WORK_DIR/hg_bc_warm.pt" --out "$WORK_DIR/hg_bc_dagger1.pt" \
  --device "$DEVICE" --epochs "$DAGGER_EPOCHS" --batch-size 128 --seed 6203 \
  > "$LOG_DIR/bc_dr_dagger1.log" 2>&1

echo "== [5/6] DAgger round 2 (student = DAgger1 BC, seeds 840300-840599)"
"$PYTHON_BIN" -m guidance_rl.train.collect_dagger_data --config "$CONFIG" \
  --policy-ckpt "$WORK_DIR/hg_bc_dagger1.pt" \
  --base-data "$OUT_ROOT/dagger/round1/teacher_dataset.npz" \
  --episodes "$DAGGER_EPISODES" --mode mixed --seed 840300 --round-index 1 \
  --beta-start 0.55 --beta-end 0.10 --out "$OUT_ROOT/dagger/round2" \
  --device "$DEVICE" > "$LOG_DIR/collect_dr_dagger2.log" 2>&1

echo "== [6/6] train DR DAgger round 2 BC (PPO initialization)"
"$PYTHON_BIN" -m guidance_rl.train.train_bc --config "$CONFIG" \
  --data "$OUT_ROOT/dagger/round2/teacher_dataset.npz" \
  --val-data "$OUT_ROOT/teacher/validation/teacher_dataset.npz" \
  --init-ckpt "$WORK_DIR/hg_bc_dagger1.pt" --out "$WORK_DIR/hg_bc_dagger2.pt" \
  --device "$DEVICE" --epochs "$DAGGER_EPOCHS" --batch-size 128 --seed 6204 \
  > "$LOG_DIR/bc_dr_dagger2.log" 2>&1

cp "$WORK_DIR/hg_bc_dagger2.pt" checkpoints/bc_policy_v5_2_sitl_dr_dagger2.pt
cp "$WORK_DIR/hg_bc_dagger2.metrics.csv" checkpoints/bc_policy_v5_2_sitl_dr_dagger2.metrics.csv
echo "Stage-A DR READY: checkpoints/bc_policy_v5_2_sitl_dr_dagger2.pt"
echo "Next: ./scripts/train_v5_2_ppo_dr.sh"
