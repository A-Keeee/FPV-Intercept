#!/usr/bin/env bash
# Stage-A of the V5.2-PPO pipeline: teacher-guided warm-start + DAgger R1.
#
# Collects SVPN-HG80 demonstrations at hit_radius=0.5 m, trains a BC warm-start
# initialised from the delivered 0.8 m BC actor, then runs one DAgger round on
# student-visited states and trains the DAgger warm-start.  The final PPO stage
# (scripts/train_v5_2_ppo.sh) initialises from the DAgger checkpoint.
#
# Config: env.hit_radius=0.5, svpn_ttc navigation gains 8.0/6.0/10.0 (HG80),
# reward v4.1.  Only feature/camera/action contracts affect the dataset; the
# PPO hyper-parameters in the config do not affect data collection or BC.
#
# Env overrides:
#   CONFIG=configs/svpn_ttc_v5_2_ppo.yaml
#   OUT_ROOT=data/v5_2_hg80_05
#   BC_INIT=checkpoints/bc_policy_v5_2.pt
#   WORK_DIR=checkpoints/ppo_v5_2
#   TRAIN_EPISODES=900 VAL_EPISODES=150 DAGGER_EPISODES=300
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
PYTHON_BIN="${PYTHON_BIN:-python3}"

CONFIG="${CONFIG:-configs/svpn_ttc_v5_2_ppo.yaml}"
OUT_ROOT="${OUT_ROOT:-data/v5_2_hg80_05}"
BC_INIT="${BC_INIT:-checkpoints/bc_policy_v5_2.pt}"
WORK_DIR="${WORK_DIR:-checkpoints/ppo_v5_2}"
LOG_DIR="${LOG_DIR:-results/v5_2_ppo/experiments/logs}"
TRAIN_EPISODES="${TRAIN_EPISODES:-900}"
VAL_EPISODES="${VAL_EPISODES:-150}"
DAGGER_EPISODES="${DAGGER_EPISODES:-300}"
DEVICE="${DEVICE:-cuda}"
mkdir -p "$OUT_ROOT/teacher/train" "$OUT_ROOT/teacher/validation" \
  "$OUT_ROOT/dagger" "$WORK_DIR" "$LOG_DIR"

echo "== [1/4] collect HG80 teacher demonstrations at hit_radius=0.5 m"
"$PYTHON_BIN" -m guidance_rl.train.collect_bc_data --config "$CONFIG" \
  --episodes "$TRAIN_EPISODES" --mode mixed --seed 320000 \
  --out "$OUT_ROOT/teacher/train" > "$LOG_DIR/collect_hg80_05_train.log" 2>&1
"$PYTHON_BIN" -m guidance_rl.train.collect_bc_data --config "$CONFIG" \
  --episodes "$VAL_EPISODES" --mode mixed --seed 420000 \
  --out "$OUT_ROOT/teacher/validation" > "$LOG_DIR/collect_hg80_05_val.log" 2>&1

echo "== [2/4] train teacher-guided BC warm-start (init = delivered 0.8 m BC)"
"$PYTHON_BIN" -m guidance_rl.train.train_bc --config "$CONFIG" \
  --data "$OUT_ROOT/teacher/train/teacher_dataset.npz" \
  --val-data "$OUT_ROOT/teacher/validation/teacher_dataset.npz" \
  --init-ckpt "$BC_INIT" --out "$WORK_DIR/hg_bc_warm.pt" \
  --device "$DEVICE" --epochs 18 --batch-size 128 --seed 5202 \
  > "$LOG_DIR/bc_hg80_warm.log" 2>&1

echo "== [3/4] collect DAgger round 1 (student = warm BC, teacher = HG80)"
"$PYTHON_BIN" -m guidance_rl.train.collect_dagger_data --config "$CONFIG" \
  --policy-ckpt "$WORK_DIR/hg_bc_warm.pt" \
  --base-data "$OUT_ROOT/teacher/train/teacher_dataset.npz" \
  --episodes "$DAGGER_EPISODES" --mode mixed --seed 520000 --round-index 1 \
  --beta-start 0.65 --beta-end 0.10 --out "$OUT_ROOT/dagger/round1" \
  --device "$DEVICE" > "$LOG_DIR/collect_hg80_dagger1.log" 2>&1

echo "== [4/4] train DAgger warm-start"
"$PYTHON_BIN" -m guidance_rl.train.train_bc --config "$CONFIG" \
  --data "$OUT_ROOT/dagger/round1/teacher_dataset.npz" \
  --val-data "$OUT_ROOT/teacher/validation/teacher_dataset.npz" \
  --init-ckpt "$WORK_DIR/hg_bc_warm.pt" --out "$WORK_DIR/hg_bc_dagger1.pt" \
  --device "$DEVICE" --epochs 12 --batch-size 128 --seed 5203 \
  > "$LOG_DIR/bc_hg80_dagger1.log" 2>&1

cp "$WORK_DIR/hg_bc_dagger1.pt" checkpoints/bc_policy_v5_2_hg80_dagger1.pt
cp "$WORK_DIR/hg_bc_dagger1.metrics.csv" checkpoints/bc_policy_v5_2_hg80_dagger1.metrics.csv
echo "Stage-A READY: checkpoints/bc_policy_v5_2_hg80_dagger1.pt"
echo "Next: ./scripts/train_v5_2_ppo.sh (PPO from the DAgger warm-start)."
