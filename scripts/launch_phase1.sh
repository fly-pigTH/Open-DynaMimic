#!/usr/bin/env bash
# Launch Phase 1 controlled LAFAN1 G1 experiments across 4 GPUs (override GPU0..GPU3 as needed).
# Safe by default: refuses to overwrite an existing run directory unless OVERWRITE=1 or TIMESTAMP_RUN=1.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/remote_env.sh"
cd "${DYNAMIMIC_REPO}"

MOTION_DIR="${MOTION_DIR:-$DYNAMIMIC_WS/data/lafan1_g1/packed}"
RUN_ROOT="${RUN_ROOT:-$DYNAMIMIC_WS/runs}"
LOG_ROOT="${RUN_ROOT}/logs"
mkdir -p "${RUN_ROOT}" "${LOG_ROOT}"
RUN_ROOT_REAL="$(realpath -m "${RUN_ROOT}")"

GPU0="${GPU0:-0}"
GPU1="${GPU1:-1}"
GPU2="${GPU2:-2}"
GPU3="${GPU3:-3}"

MAX_ITERS="${MAX_ITERS:-30000}"
LOG_INT="${LOG_INT:-250}"
SAVE_INT="${SAVE_INT:-2500}"
MILE_INT="${MILE_INT:-5000}"
OVERWRITE="${OVERWRITE:-0}"
TIMESTAMP_RUN="${TIMESTAMP_RUN:-0}"

resolve_safe_run_dir() {
  local name="$1"
  if [[ ! "${name}" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "[ERROR] Invalid run name '${name}' (must match ^[A-Za-z0-9._-]+$)." >&2
    return 1
  fi
  local target="${RUN_ROOT_REAL}/${name}"
  local target_real
  target_real="$(realpath -m "${target}")"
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

# Pre-flight check all 4 target directories before spawning background jobs
if [ "${OVERWRITE}" != "1" ] && [ "${TIMESTAMP_RUN}" != "1" ]; then
  for exp_name in exp_lafan_supermimic exp_lafan_dynamimic exp_lafan_dyn_nowrench exp_lafan_sm_links; do
    if [ -e "${RUN_ROOT_REAL}/${exp_name}" ]; then
      echo "[ERROR] Existing run directory found: ${RUN_ROOT_REAL}/${exp_name}" >&2
      echo "        Refusing to overwrite existing checkpoints. Set OVERWRITE=1 or TIMESTAMP_RUN=1." >&2
      exit 1
    fi
  done
fi

launch_job() {
  local gpu="$1"
  local name="$2"
  local task="$3"
  shift 3
  local run_dir
  run_dir="$(resolve_safe_run_dir "${name}")"
  local run_name
  run_name="$(basename "${run_dir}")"
  local log_file="${LOG_ROOT}/${run_name}.log"
  CUDA_VISIBLE_DEVICES="${gpu}" nohup uv run --no-sync python src/dynamimic/scripts/train.py "${task}" \
    --motion-file "${MOTION_DIR}" \
    --num-envs 4096 --runner.seed 42 \
    --runner.actor-obs proprio --runner.history-length 10 \
    --runner.max-iterations "${MAX_ITERS}" \
    --runner.log-interval "${LOG_INT}" \
    --runner.save-interval "${SAVE_INT}" \
    --runner.milestone-interval "${MILE_INT}" \
    --runner.run-name "${run_name}" --runner.log-dir "${run_dir}" \
    "$@" \
    </dev/null >"${log_file}" 2>&1 &
  echo "[LAUNCH] GPU ${gpu} | ${run_name} | PID=$! | dir=${run_dir} | log=${log_file}"
}

# GPU0: SuperMimic baseline
launch_job "${GPU0}" exp_lafan_supermimic SuperMimic-GenCoord-G1 \
  --runner.world-model-type supermimic

# GPU1: DynaMimic (full physics-informed world model)
launch_job "${GPU1}" exp_lafan_dynamimic DynaMimic-G1 \
  --runner.world-model-type dynamimic

# GPU2: DynaMimic w/o contact supervision (Table 5 ablation)
launch_job "${GPU2}" exp_lafan_dyn_nowrench DynaMimic-G1 \
  --runner.world-model-type dynamimic \
  --runner.wm.wrench-loss-weight 0.0

# GPU3: SuperMimic w/ link inputs (Table 5 ablation)
launch_job "${GPU3}" exp_lafan_sm_links SuperMimic-GenCoord-G1 \
  --runner.world-model-type supermimic_links

sleep 15
echo "=== ACTIVE PHASE 1 PROCESSES ==="
ps aux | grep "exp_lafan_" | grep -v grep || true
echo "=== SELECTED GPUs (${GPU0},${GPU1},${GPU2},${GPU3}) ==="
nvidia-smi --id="${GPU0},${GPU1},${GPU2},${GPU3}" --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader
