#!/usr/bin/env bash
# Launch individual Phase 2 jobs (Terrain benchmark + DynaMimic w/o forward dynamics).
# Usage: bash scripts/launch_phase2.sh <job_name> <gpu_id>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/remote_env.sh"
cd "${DYNAMIMIC_REPO}"

LAFAN_DIR="${LAFAN_DIR:-$DYNAMIMIC_WS/data/lafan1_g1/packed}"
TERRAIN_DIR="${TERRAIN_DIR:-$DYNAMIMIC_WS/data/terrain_course_g1}"
RUN_ROOT="${RUN_ROOT:-$DYNAMIMIC_WS/runs}"
LOG_ROOT="${RUN_ROOT}/logs"
mkdir -p "${LOG_ROOT}"

JOB="${1:?Usage: launch_phase2.sh <job_name> <gpu_id>}"
GPU="${2:?Usage: launch_phase2.sh <job_name> <gpu_id>}"

run_dir="${RUN_ROOT}/${JOB}"
log_file="${LOG_ROOT}/${JOB}.log"
rm -rf "${run_dir}"

case "${JOB}" in
  exp_lafan_dyn_nofd)
    CUDA_VISIBLE_DEVICES="${GPU}" nohup uv run --no-sync python src/dynamimic/scripts/train.py DynaMimic-G1 \
      --motion-file "${LAFAN_DIR}" \
      --num-envs 4096 --runner.seed 42 \
      --runner.world-model-type dynamimic_no_fd \
      --runner.actor-obs proprio --runner.history-length 10 \
      --runner.max-iterations 30000 --runner.log-interval 250 --runner.save-interval 2500 --runner.milestone-interval 5000 \
      --runner.run-name "${JOB}" --runner.log-dir "${run_dir}" \
      </dev/null >"${log_file}" 2>&1 &
    ;;
  exp_terrain_blind)
    CUDA_VISIBLE_DEVICES="${GPU}" nohup uv run --no-sync python src/dynamimic/scripts/train.py SuperMimic-Terrain-G1 \
      --motion-file "${TERRAIN_DIR}" \
      --num-envs 4096 --runner.seed 42 \
      --runner.world-model-type supermimic --runner.use-terrain False \
      --runner.actor-obs proprio --runner.history-length 10 \
      --runner.max-iterations 15000 --runner.log-interval 250 --runner.save-interval 2500 --runner.milestone-interval 5000 \
      --runner.run-name "${JOB}" --runner.log-dir "${run_dir}" \
      </dev/null >"${log_file}" 2>&1 &
    ;;
  exp_terrain_supermimic)
    CUDA_VISIBLE_DEVICES="${GPU}" nohup uv run --no-sync python src/dynamimic/scripts/train.py SuperMimic-Terrain-G1 \
      --motion-file "${TERRAIN_DIR}" \
      --num-envs 4096 --runner.seed 42 \
      --runner.world-model-type supermimic --runner.use-terrain True \
      --runner.actor-obs proprio --runner.history-length 10 \
      --runner.max-iterations 15000 --runner.log-interval 250 --runner.save-interval 2500 --runner.milestone-interval 5000 \
      --runner.run-name "${JOB}" --runner.log-dir "${run_dir}" \
      </dev/null >"${log_file}" 2>&1 &
    ;;
  exp_terrain_dynamimic)
    CUDA_VISIBLE_DEVICES="${GPU}" nohup uv run --no-sync python src/dynamimic/scripts/train.py DynaMimic-Terrain-G1 \
      --motion-file "${TERRAIN_DIR}" \
      --num-envs 4096 --runner.seed 42 \
      --runner.world-model-type dynamimic --runner.use-terrain True \
      --runner.actor-obs proprio --runner.history-length 10 \
      --runner.max-iterations 15000 --runner.log-interval 250 --runner.save-interval 2500 --runner.milestone-interval 5000 \
      --runner.run-name "${JOB}" --runner.log-dir "${run_dir}" \
      </dev/null >"${log_file}" 2>&1 &
    ;;
  *)
    echo "Unknown job: ${JOB}" >&2
    exit 1
    ;;
esac

echo "[LAUNCH] GPU ${GPU} | ${JOB} | PID=$! | log=${log_file}"
