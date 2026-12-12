#!/usr/bin/env bash
# Launch Phase 3 extended benchmarks across 4 GPUs (override GPU0..GPU3 as needed):
#   GPU0 queue: exp_parkour_blind (15k)       -> exp_extreme_supermimic (20k)
#   GPU1 queue: exp_parkour_supermimic (15k)  -> exp_grail_supermimic (15k)
#   GPU2 queue: exp_parkour_dynamimic (15k)   -> exp_grail_dynamimic (15k)
#   GPU3 queue: exp_extreme_dynamimic (20k)   -> exp_grail_blind (15k)
# Safe by default: refuses to overwrite existing run directories unless OVERWRITE=1 or TIMESTAMP_RUN=1.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/remote_env.sh"
cd "${DYNAMIMIC_REPO}"

PARKOUR_DIR="${PARKOUR_DIR:-$DYNAMIMIC_WS/data/omniretarget_parkour_g1}"
EXTREME_DIR="${EXTREME_DIR:-$DYNAMIMIC_WS/data/extreme_acrobatics_g1}"
GRAIL_DIR="${GRAIL_DIR:-$DYNAMIMIC_WS/data/grail_terrain_g1}"
RUN_ROOT="${RUN_ROOT:-$DYNAMIMIC_WS/runs}"
LOG_ROOT="${RUN_ROOT}/logs"
mkdir -p "${RUN_ROOT}" "${LOG_ROOT}"
RUN_ROOT_REAL="$(realpath -m "${RUN_ROOT}")"

GPU0="${GPU0:-0}"
GPU1="${GPU1:-1}"
GPU2="${GPU2:-2}"
GPU3="${GPU3:-3}"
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

# Pre-flight check all 8 target directories before spawning background queues
if [ "${OVERWRITE}" != "1" ] && [ "${TIMESTAMP_RUN}" != "1" ]; then
  for exp_name in exp_parkour_blind exp_extreme_supermimic exp_parkour_supermimic exp_grail_supermimic exp_parkour_dynamimic exp_grail_dynamimic exp_extreme_dynamimic exp_grail_blind; do
    if [ -e "${RUN_ROOT_REAL}/${exp_name}" ]; then
      echo "[ERROR] Existing run directory found: ${RUN_ROOT_REAL}/${exp_name}" >&2
      echo "        Refusing to overwrite existing experiments. Set OVERWRITE=1 or TIMESTAMP_RUN=1." >&2
      exit 1
    fi
  done
fi

run_and_eval() {
  local gpu="$1"
  local name="$2"
  local task="$3"
  local motion_dir="$4"
  local iters="$5"
  shift 5
  local run_dir
  run_dir="$(resolve_safe_run_dir "${name}")"
  local run_name
  run_name="$(basename "${run_dir}")"
  local log_file="${LOG_ROOT}/${run_name}.log"
  local eval_log="${LOG_ROOT}/eval_${run_name}.log"

  echo "[$(date '+%H:%M:%S')] [GPU ${gpu}] START train ${run_name} (${task}, ${iters} steps)"
  CUDA_VISIBLE_DEVICES="${gpu}" uv run --no-sync python src/dynamimic/scripts/train.py "${task}" \
    --motion-file "${motion_dir}" \
    --num-envs 4096 --runner.seed 42 \
    --runner.actor-obs proprio --runner.history-length 10 \
    --runner.max-iterations "${iters}" \
    --runner.log-interval 250 \
    --runner.save-interval 2500 \
    --runner.milestone-interval 5000 \
    --runner.run-name "${run_name}" --runner.log-dir "${run_dir}" \
    "$@" > "${log_file}" 2>&1

  echo "[$(date '+%H:%M:%S')] [GPU ${gpu}] START eval ${run_name}"
  CUDA_VISIBLE_DEVICES="${gpu}" uv run --no-sync python scripts/eval_run_milestones.py \
    --run-dir "${run_dir}" \
    --motion-dir "${motion_dir}" \
    --num-envs 256 > "${eval_log}" 2>&1
  echo "[$(date '+%H:%M:%S')] [GPU ${gpu}] DONE ${run_name}"
}

queue_gpu0() {
  run_and_eval "${GPU0}" exp_parkour_blind SuperMimic-Parkour-G1 "${PARKOUR_DIR}" 15000 \
    --runner.world-model-type supermimic --runner.use-terrain False
  run_and_eval "${GPU0}" exp_extreme_supermimic SuperMimic-GenCoord-G1 "${EXTREME_DIR}" 20000 \
    --runner.world-model-type supermimic
}

queue_gpu1() {
  run_and_eval "${GPU1}" exp_parkour_supermimic SuperMimic-Parkour-G1 "${PARKOUR_DIR}" 15000 \
    --runner.world-model-type supermimic --runner.use-terrain True
  run_and_eval "${GPU1}" exp_grail_supermimic SuperMimic-GRAIL-G1 "${GRAIL_DIR}" 15000 \
    --runner.world-model-type supermimic --runner.use-terrain True
}

queue_gpu2() {
  run_and_eval "${GPU2}" exp_parkour_dynamimic DynaMimic-Parkour-G1 "${PARKOUR_DIR}" 15000 \
    --runner.world-model-type dynamimic --runner.use-terrain True
  run_and_eval "${GPU2}" exp_grail_dynamimic DynaMimic-GRAIL-G1 "${GRAIL_DIR}" 15000 \
    --runner.world-model-type dynamimic --runner.use-terrain True
}

queue_gpu3() {
  run_and_eval "${GPU3}" exp_extreme_dynamimic DynaMimic-G1 "${EXTREME_DIR}" 20000 \
    --runner.world-model-type dynamimic
  run_and_eval "${GPU3}" exp_grail_blind SuperMimic-GRAIL-G1 "${GRAIL_DIR}" 15000 \
    --runner.world-model-type supermimic --runner.use-terrain False
}

COMMON_EXPORTS="export DYNAMIMIC_HOME='${DYNAMIMIC_HOME}' DYNAMIMIC_WS='${DYNAMIMIC_WS}' DYNAMIMIC_REPO='${DYNAMIMIC_REPO}' PARKOUR_DIR='${PARKOUR_DIR}' EXTREME_DIR='${EXTREME_DIR}' GRAIL_DIR='${GRAIL_DIR}' RUN_ROOT='${RUN_ROOT}' RUN_ROOT_REAL='${RUN_ROOT_REAL}' LOG_ROOT='${LOG_ROOT}' OVERWRITE='${OVERWRITE}' TIMESTAMP_RUN='${TIMESTAMP_RUN}'"

nohup bash -c "$(declare -f resolve_safe_run_dir run_and_eval queue_gpu0); ${COMMON_EXPORTS} GPU0='${GPU0}'; source '${SCRIPT_DIR}/remote_env.sh'; cd '${DYNAMIMIC_REPO}'; queue_gpu0" </dev/null >"${LOG_ROOT}/phase3_gpu${GPU0}.log" 2>&1 &
echo "[PHASE3] GPU ${GPU0} queue PID=$! (exp_parkour_blind -> exp_extreme_supermimic)"

nohup bash -c "$(declare -f resolve_safe_run_dir run_and_eval queue_gpu1); ${COMMON_EXPORTS} GPU1='${GPU1}'; source '${SCRIPT_DIR}/remote_env.sh'; cd '${DYNAMIMIC_REPO}'; queue_gpu1" </dev/null >"${LOG_ROOT}/phase3_gpu${GPU1}.log" 2>&1 &
echo "[PHASE3] GPU ${GPU1} queue PID=$! (exp_parkour_supermimic -> exp_grail_supermimic)"

nohup bash -c "$(declare -f resolve_safe_run_dir run_and_eval queue_gpu2); ${COMMON_EXPORTS} GPU2='${GPU2}'; source '${SCRIPT_DIR}/remote_env.sh'; cd '${DYNAMIMIC_REPO}'; queue_gpu2" </dev/null >"${LOG_ROOT}/phase3_gpu${GPU2}.log" 2>&1 &
echo "[PHASE3] GPU ${GPU2} queue PID=$! (exp_parkour_dynamimic -> exp_grail_dynamimic)"

nohup bash -c "$(declare -f resolve_safe_run_dir run_and_eval queue_gpu3); ${COMMON_EXPORTS} GPU3='${GPU3}'; source '${SCRIPT_DIR}/remote_env.sh'; cd '${DYNAMIMIC_REPO}'; queue_gpu3" </dev/null >"${LOG_ROOT}/phase3_gpu${GPU3}.log" 2>&1 &
echo "[PHASE3] GPU ${GPU3} queue PID=$! (exp_extreme_dynamimic -> exp_grail_blind)"

sleep 12
echo "=== ACTIVE PHASE 3 JOBS ==="
ps aux | grep -E "exp_(parkour|extreme|grail)_" | grep -v grep || true
echo "=== SELECTED GPUs (${GPU0},${GPU1},${GPU2},${GPU3}) ==="
nvidia-smi --id="${GPU0},${GPU1},${GPU2},${GPU3}" --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader
