#!/usr/bin/env bash
# Baseline evaluation matrix for V5.2-PPO SITL-domain (DR) iteration 2.
#
# Evaluates the existing reference policies under the four SITL-domain eval
# conditions and writes runs to:
#   results/v5_2_ppo_dr/baselines/<condition>/<model>_hit<XX>_seed<seed>/
# so that scripts/analyze_v5_2_ppo_dr.py can aggregate them.
#
# Models:
#   w5          policy rl   checkpoints/ppo_policy_v5_2.pt              (W5 PPO candidate)
#   bc08        policy bc   checkpoints/bc_policy_v5_2.pt               (delivered 0.8 m BC)
#   dag1        policy bc   checkpoints/bc_policy_v5_2_hg80_dagger1.pt  (HG80 DAgger1 warm-start)
#   svpn_hg     policy svpn (no checkpoint; HG80 teacher from the config)
#   bc_dr_dag2  policy bc   checkpoints/bc_policy_v5_2_sitl_dr_dagger2.pt or
#                           checkpoints/ppo_v5_2_dr/hg_bc_dagger2.pt (only if present)
#
# Conditions (all --split selection, CPU, batch-size 8):
#   selection_clean      configs/svpn_ttc_v5_2_ppo.yaml                  seed 700000, radii 0.5 0.8
#   selection_dr         configs/svpn_ttc_v5_2_ppo_dr_eval.yaml          seed 700000, radii 0.5 0.8
#   selection_sitl_like  configs/svpn_ttc_v5_2_ppo_dr_sitl_like.yaml     seed 400000, radius 0.5
#   selection_sitl_clean configs/svpn_ttc_v5_2_ppo_dr_sitl_like_clean.yaml seed 400000, radius 0.5
#
# Total concurrent episode workers = JOBS * BATCH_SIZE (kept <= 8).
#
# Usage:
#   bash scripts/run_baseline_evals.sh
#   MODELS="w5 bc08 dag1 svpn_hg" JOBS=2 BATCH_SIZE=4 bash scripts/run_baseline_evals.sh
#   MODELS="bc_dr_dag2" SKIP_EXISTING=1 bash scripts/run_baseline_evals.sh
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

OUT_ROOT="${OUT_ROOT:-results/v5_2_ppo_dr/baselines}"
BATCH_SIZE="${BATCH_SIZE:-8}"
JOBS="${JOBS:-1}"
MIXED="${MIXED:-200}"
PER_MODE="${PER_MODE:-30}"
DEVICE="${DEVICE:-cpu}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
MODELS="${MODELS:-w5 bc08 dag1 svpn_hg}"
if [[ -z "${MODELS// /}" ]]; then MODELS="w5 bc08 dag1 svpn_hg"; fi
# Optional filters, e.g. for a late checkpoint:
#   MODELS=bc_dr_dag2 CONDITIONS_FILTER="selection_sitl_like selection_dr" RADII_FILTER="0.5"
CONDITIONS_FILTER="${CONDITIONS_FILTER:-}"
RADII_FILTER="${RADII_FILTER:-}"

if (( JOBS * BATCH_SIZE > 8 )); then
  echo "JOBS * BATCH_SIZE = $((JOBS * BATCH_SIZE)) exceeds the 8-worker budget" >&2
  exit 2
fi

# Datasets whose episode seeds must be excluded from evaluation.  Only files
# that exist at launch time are audited (DR collection may still be running).
AUDIT=()
for f in data/v5_2/teacher/train/teacher_dataset.npz \
         data/v5_2/teacher/validation/teacher_dataset.npz \
         data/v5_2/dagger/round1/teacher_dataset.npz \
         data/v5_2_sitl_dr/teacher/train/teacher_dataset.npz \
         data/v5_2_sitl_dr/teacher/validation/teacher_dataset.npz \
         data/v5_2_sitl_dr/dagger/round1/teacher_dataset.npz \
         data/v5_2_sitl_dr/dagger/round2/teacher_dataset.npz; do
  if [[ -f "$f" ]]; then
    AUDIT+=(--audit-data "$f")
  fi
done

model_spec() {
  case "$1" in
    w5)         echo "rl|checkpoints/ppo_policy_v5_2.pt" ;;
    bc08)       echo "bc|checkpoints/bc_policy_v5_2.pt" ;;
    dag1)       echo "bc|checkpoints/bc_policy_v5_2_hg80_dagger1.pt" ;;
    svpn_hg)    echo "svpn|" ;;
    bc_dr_dag2)
      if [[ -f checkpoints/bc_policy_v5_2_sitl_dr_dagger2.pt ]]; then
        echo "bc|checkpoints/bc_policy_v5_2_sitl_dr_dagger2.pt"
      elif [[ -f checkpoints/ppo_v5_2_dr/hg_bc_dagger2.pt ]]; then
        echo "bc|checkpoints/ppo_v5_2_dr/hg_bc_dagger2.pt"
      else
        return 1
      fi
      ;;
    *) echo "unknown model: $1" >&2; return 2 ;;
  esac
}

# Resolve models (skip bc_dr_dag2 silently when its checkpoint is absent).
RESOLVED_MODELS=()
for model in $MODELS; do
  if spec="$(model_spec "$model")"; then
    RESOLVED_MODELS+=("$model|$spec")
  elif [[ "$model" == "bc_dr_dag2" ]]; then
    echo "[skip] model bc_dr_dag2: checkpoint not present yet"
  else
    exit 2
  fi
done

# condition|config|seed|radii
CONDITIONS=(
  "selection_clean|configs/svpn_ttc_v5_2_ppo.yaml|700000|0.5 0.8"
  "selection_dr|configs/svpn_ttc_v5_2_ppo_dr_eval.yaml|700000|0.5 0.8"
  "selection_sitl_like|configs/svpn_ttc_v5_2_ppo_dr_sitl_like.yaml|400000|0.5"
  "selection_sitl_clean|configs/svpn_ttc_v5_2_ppo_dr_sitl_like_clean.yaml|400000|0.5"
)

mkdir -p "$OUT_ROOT/logs"

run_job() {
  local model="$1" policy="$2" ckpt="$3" condition="$4" config="$5" seed="$6" radius="$7"
  local rtag tag out_dir log
  rtag="$(printf '%s' "$radius" | tr -d '.')"
  tag="${model}_hit${rtag}_seed${seed}"
  out_dir="${OUT_ROOT}/${condition}/${tag}"
  log="${OUT_ROOT}/logs/${condition}_${tag}.log"
  if [[ "$SKIP_EXISTING" == "1" && -f "${out_dir}/summary.json" && -f "${out_dir}/episodes.csv" ]]; then
    echo "[skip] ${condition}/${tag}: existing summary.json + episodes.csv"
    return 0
  fi
  echo "=== [${condition}] ${tag} policy=${policy} ckpt=${ckpt:-<none>} radius=${radius} ==="
  python -m guidance_rl.eval.eval_suite \
    --config "$config" --policy "$policy" \
    ${ckpt:+--ckpt "$ckpt"} \
    --seed "$seed" --episodes-mixed "$MIXED" --episodes-per-mode "$PER_MODE" \
    --hit-radius "$radius" --split selection \
    --device "$DEVICE" --batch-size "$BATCH_SIZE" \
    --out-dir "$out_dir" \
    "${AUDIT[@]}" >"$log" 2>&1
  local rc=$?
  if (( rc != 0 )); then
    echo "[FAIL] ${condition}/${tag} (see ${log})" >&2
    tail -5 "$log" >&2 || true
    return "$rc"
  fi
  tail -3 "$log"
}

JOBS_LIST=()
for m in "${RESOLVED_MODELS[@]}"; do
  IFS='|' read -r model spec <<< "$m"
  IFS='|' read -r policy ckpt <<< "$spec"
  for c in "${CONDITIONS[@]}"; do
    IFS='|' read -r condition config seed radii <<< "$c"
    if [[ -n "$CONDITIONS_FILTER" && " $CONDITIONS_FILTER " != *" $condition "* ]]; then
      continue
    fi
    if [[ -n "$RADII_FILTER" ]]; then radii="$RADII_FILTER"; fi
    for radius in $radii; do
      JOBS_LIST+=("${model}|${policy}|${ckpt}|${condition}|${config}|${seed}|${radius}")
    done
  done
done

echo "Running ${#JOBS_LIST[@]} eval jobs: MODELS='${MODELS}' JOBS=${JOBS} BATCH_SIZE=${BATCH_SIZE}"
echo "Audit datasets:"; printf '  %s\n' "${AUDIT[@]}"

declare -a PIDS=()
FAIL=0
wait_one() {
  local pid="${PIDS[0]}"
  PIDS=("${PIDS[@]:1}")
  if ! wait "$pid"; then FAIL=1; fi
}

for job in "${JOBS_LIST[@]}"; do
  IFS='|' read -r model policy ckpt condition config seed radius <<< "$job"
  run_job "$model" "$policy" "$ckpt" "$condition" "$config" "$seed" "$radius" &
  PIDS+=("$!")
  if (( ${#PIDS[@]} >= JOBS )); then wait_one; fi
done
while (( ${#PIDS[@]} > 0 )); do wait_one; done

if (( FAIL != 0 )); then
  echo "One or more evaluation jobs failed." >&2
  exit 1
fi
echo "All evaluation jobs finished. Analyze with:"
echo "  python3 scripts/analyze_v5_2_ppo_dr.py --root ${OUT_ROOT} --out ${OUT_ROOT}/analysis.md"
