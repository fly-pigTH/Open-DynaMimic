#!/usr/bin/env bash
# Sequential single-GPU queue (override CUDA_VISIBLE_DEVICES as needed):
#   1) Evaluate completed exp_lafan_sm_links (all 6 milestones + 902 10s segments)
#   2) Train & evaluate exp_terrain_supermimic (SuperMimic w/ Terrain, 15k steps)
#   3) Train & evaluate exp_terrain_blind (SuperMimic blind on Terrain, 15k steps)
#   4) Train & evaluate exp_lafan_dyn_nofd (DynaMimic w/o forward dynamics, 30k steps)
# Safe by default: refuses to overwrite existing run directories unless OVERWRITE=1 or TIMESTAMP_RUN=1.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/remote_env.sh"
cd "${DYNAMIMIC_REPO}"

LAFAN_DIR="${LAFAN_DIR:-$DYNAMIMIC_WS/data/lafan1_g1/packed}"
TERRAIN_DIR="${TERRAIN_DIR:-$DYNAMIMIC_WS/data/terrain_course_g1}"
RUN_ROOT="${RUN_ROOT:-$DYNAMIMIC_WS/runs}"
LOG_ROOT="${RUN_ROOT}/logs"
mkdir -p "${RUN_ROOT}" "${LOG_ROOT}"
RUN_ROOT_REAL="$(realpath -m "${RUN_ROOT}")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
OVERWRITE="${OVERWRITE:-0}"
TIMESTAMP_RUN="${TIMESTAMP_RUN:-0}"

resolve_safe_run_dir() {
  local name="$1"
  if [[ ! "${name}" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "[ERROR] Invalid run name '${name}' (must match ^[A-Za-z0-9._-]+$)." >&2
    return 1
  fi
  local target_real
  target_real="$(realpath -m "${RUN_ROOT_REAL}/${name}")"
  if [[ "${target_real}" != "${RUN_ROOT_REAL}/"* ]]; then
    echo "[ERROR] Refusing path outside RUN_ROOT (${RUN_ROOT_REAL}): ${target_real}" >&2
    return 1
  fi
  if [ -e "${target_real}" ]; then
    if [ "${TIMESTAMP_RUN}" = "1" ]; then
      target_real="${RUN_ROOT_REAL}/${name}_$(date '+%Y%m%d_%H%M%S')"
    elif [ "${OVERWRITE}" = "1" ]; then
      echo "[WARN] OVERWRITE=1: removing existing run directory ${target_real}" >&2
      rm -rf "${target_real}"
    else
      echo "[ERROR] Run directory already exists: ${target_real}" >&2
      echo "        Refusing to delete existing checkpoints. Set OVERWRITE=1 to replace or TIMESTAMP_RUN=1 for a new timestamped directory." >&2
      return 1
    fi
  fi
  printf '%s' "${target_real}"
}

# Pre-flight check all training target directories before starting the queue
if [ "${OVERWRITE}" != "1" ] && [ "${TIMESTAMP_RUN}" != "1" ]; then
  for exp_name in exp_terrain_supermimic exp_terrain_blind exp_lafan_dyn_nofd; do
    if [ -e "${RUN_ROOT_REAL}/${exp_name}" ]; then
      echo "[ERROR] Existing run directory found: ${RUN_ROOT_REAL}/${exp_name}" >&2
      echo "        Refusing to overwrite existing checkpoints. Set OVERWRITE=1 or TIMESTAMP_RUN=1." >&2
      exit 1
    fi
  done
fi

if [ ! -f "${RUN_ROOT_REAL}/exp_lafan_sm_links/milestone_eval.json" ] && [ -d "${RUN_ROOT_REAL}/exp_lafan_sm_links" ]; then
  echo "=== [1/4] Evaluating exp_lafan_sm_links ==="
  uv run --no-sync python scripts/eval_run_milestones.py \
    --run-dir "${RUN_ROOT_REAL}/exp_lafan_sm_links" \
    --motion-dir "${LAFAN_DIR}" \
    --num-envs 256 > "${LOG_ROOT}/eval_sm_links.log" 2>&1
  echo "[QUEUE] Done eval exp_lafan_sm_links"
fi

run_step() {
  local idx="$1"
  local name="$2"
  local task="$3"
  local motion_dir="$4"
  local iters="$5"
  shift 5
  local run_dir
  run_dir="$(resolve_safe_run_dir "${name}")"
  local run_name
  run_name="$(basename "${run_dir}")"
  echo "=== [${idx}/4] Training ${run_name} (${iters} steps) ==="
  uv run --no-sync python src/dynamimic/scripts/train.py "${task}" \
    --motion-file "${motion_dir}" \
    --num-envs 4096 --runner.seed 42 \
    "$@" \
    --runner.actor-obs proprio --runner.history-length 10 \
    --runner.max-iterations "${iters}" --runner.log-interval 250 --runner.save-interval 2500 --runner.milestone-interval 5000 \
    --runner.run-name "${run_name}" --runner.log-dir "${run_dir}" \
    > "${LOG_ROOT}/${run_name}.log" 2>&1
  uv run --no-sync python scripts/eval_run_milestones.py \
    --run-dir "${run_dir}" \
    --motion-dir "${motion_dir}" \
    --num-envs 256 > "${LOG_ROOT}/eval_${run_name}.log" 2>&1
  echo "[QUEUE] Done ${run_name}"
}

run_step 2 exp_terrain_supermimic SuperMimic-Terrain-G1 "${TERRAIN_DIR}" 15000 \
  --runner.world-model-type supermimic --runner.use-terrain True
run_step 3 exp_terrain_blind SuperMimic-Terrain-G1 "${TERRAIN_DIR}" 15000 \
  --runner.world-model-type supermimic --runner.use-terrain False
run_step 4 exp_lafan_dyn_nofd DynaMimic-G1 "${LAFAN_DIR}" 30000 \
  --runner.world-model-type dynamimic_no_fd

echo "[QUEUE] ALL QUEUE JOBS COMPLETE!"
