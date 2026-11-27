#!/usr/bin/env bash
# Launch individual Phase 2 jobs (Terrain benchmark + DynaMimic w/o forward dynamics)
# onto specified GPUs (strictly within 4 GPUs) as Phase 1 slots free up.
set -euo pipefail

source ~/dynamimic_ws/dynamimic/scripts/remote_env.sh
cd ~/dynamimic_ws/dynamimic

LAFAN_DIR=~/dynamimic_ws/data/lafan1_g1/packed
TERRAIN_DIR=~/dynamimic_ws/data/terrain_course_g1
RUN_ROOT=~/dynamimic_ws/runs
LOG_ROOT="${RUN_ROOT}/logs"
mkdir -p "${LOG_ROOT}"

JOB="${1:?Usage: launch_phase2.sh <job_name> <gpu_id>}"
GPU="${2:?Usage: launch_phase2.sh <job_name> <gpu_id>}"

if [[ "${GPU}" != "4" && "${GPU}" != "5" && "${GPU}" != "6" && "${GPU}" != "7" ]]; then
  echo "ERROR: GPU must be in {4, 5, 6, 7}, got ${GPU}" >&2
  exit 1
fi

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
