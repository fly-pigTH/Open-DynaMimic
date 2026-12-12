#!/usr/bin/env bash
# Launch individual Phase 2 jobs (Terrain benchmark + DynaMimic w/o forward dynamics).
# Usage: bash scripts/launch_phase2.sh <job_name> <gpu_id>
# Safe by default: validates job name before touching paths and refuses to overwrite
# existing run directories unless OVERWRITE=1 or TIMESTAMP_RUN=1.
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

JOB="${1:?Usage: launch_phase2.sh <job_name> <gpu_id>}"
GPU="${2:?Usage: launch_phase2.sh <job_name> <gpu_id>}"
OVERWRITE="${OVERWRITE:-0}"
TIMESTAMP_RUN="${TIMESTAMP_RUN:-0}"

# 1. Validate job name & resolve task configuration BEFORE touching any run directory
TASK=""
MOTION_FILE=""
MAX_ITERS=""
EXTRA_ARGS=()
case "${JOB}" in
  exp_lafan_dyn_nofd)
    TASK="DynaMimic-G1"
    MOTION_FILE="${LAFAN_DIR}"
    MAX_ITERS="30000"
    EXTRA_ARGS=(--runner.world-model-type dynamimic_no_fd)
    ;;
  exp_terrain_blind)
    TASK="SuperMimic-Terrain-G1"
    MOTION_FILE="${TERRAIN_DIR}"
    MAX_ITERS="15000"
    EXTRA_ARGS=(--runner.world-model-type supermimic --runner.use-terrain False)
    ;;
  exp_terrain_supermimic)
    TASK="SuperMimic-Terrain-G1"
    MOTION_FILE="${TERRAIN_DIR}"
    MAX_ITERS="15000"
    EXTRA_ARGS=(--runner.world-model-type supermimic --runner.use-terrain True)
    ;;
  exp_terrain_dynamimic)
    TASK="DynaMimic-Terrain-G1"
    MOTION_FILE="${TERRAIN_DIR}"
    MAX_ITERS="15000"
    EXTRA_ARGS=(--runner.world-model-type dynamimic --runner.use-terrain True)
    ;;
  *)
    echo "[ERROR] Unknown job: '${JOB}'. Valid jobs: exp_lafan_dyn_nofd, exp_terrain_blind, exp_terrain_supermimic, exp_terrain_dynamimic" >&2
    exit 1
    ;;
esac

# 2. Enforce RUN_ROOT containment and preserve existing runs by default
run_dir="$(realpath -m "${RUN_ROOT_REAL}/${JOB}")"
if [[ "${run_dir}" != "${RUN_ROOT_REAL}/"* ]]; then
  echo "[ERROR] Refusing path outside RUN_ROOT (${RUN_ROOT_REAL}): ${run_dir}" >&2
  exit 1
fi
if [ -e "${run_dir}" ]; then
  if [ "${TIMESTAMP_RUN}" = "1" ]; then
    run_dir="${RUN_ROOT_REAL}/${JOB}_$(date '+%Y%m%d_%H%M%S')"
  elif [ "${OVERWRITE}" = "1" ]; then
    echo "[WARN] OVERWRITE=1: removing existing run directory ${run_dir}" >&2
    rm -rf "${run_dir}"
  else
    echo "[ERROR] Run directory already exists: ${run_dir}" >&2
    echo "        Refusing to delete existing checkpoints. Set OVERWRITE=1 to replace or TIMESTAMP_RUN=1 for a new timestamped directory." >&2
    exit 1
  fi
fi

run_name="$(basename "${run_dir}")"
log_file="${LOG_ROOT}/${run_name}.log"

CUDA_VISIBLE_DEVICES="${GPU}" nohup uv run --no-sync python src/dynamimic/scripts/train.py "${TASK}" \
  --motion-file "${MOTION_FILE}" \
  --num-envs 4096 --runner.seed 42 \
  "${EXTRA_ARGS[@]}" \
  --runner.actor-obs proprio --runner.history-length 10 \
  --runner.max-iterations "${MAX_ITERS}" --runner.log-interval 250 --runner.save-interval 2500 --runner.milestone-interval 5000 \
  --runner.run-name "${run_name}" --runner.log-dir "${run_dir}" \
  </dev/null >"${log_file}" 2>&1 &

echo "[LAUNCH] GPU ${GPU} | ${run_name} | PID=$! | dir=${run_dir} | log=${log_file}"
