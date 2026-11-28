#!/usr/bin/env bash
# Launch Phase 3 extended benchmarks across 4 GPUs (strictly 4 GPUs by default):
#   GPU4 queue: exp_parkour_blind (15k)       -> exp_extreme_supermimic (20k)
#   GPU5 queue: exp_parkour_supermimic (15k)  -> exp_grail_supermimic (15k)
#   GPU6 queue: exp_parkour_dynamimic (15k)   -> exp_grail_dynamimic (15k)
#   GPU7 queue: exp_extreme_dynamimic (20k)   -> exp_grail_blind (15k)
# Every job automatically runs milestone + per-category evaluation upon completion.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DYNAMIMIC_HOME="${DYNAMIMIC_HOME:-$DYNAMIMIC_HOME}"
source "${SCRIPT_DIR}/remote_env.sh"
cd "${DYNAMIMIC_REPO}"

PARKOUR_DIR="${PARKOUR_DIR:-$DYNAMIMIC_WS/data/omniretarget_parkour_g1}"
EXTREME_DIR="${EXTREME_DIR:-$DYNAMIMIC_WS/data/extreme_acrobatics_g1}"
GRAIL_DIR="${GRAIL_DIR:-$DYNAMIMIC_WS/data/grail_terrain_g1}"
RUN_ROOT="${RUN_ROOT:-$DYNAMIMIC_WS/runs}"
LOG_ROOT="${RUN_ROOT}/logs"
mkdir -p "${LOG_ROOT}"

GPU0="${GPU0:-4}"
GPU1="${GPU1:-5}"
GPU2="${GPU2:-6}"
GPU3="${GPU3:-7}"

run_and_eval() {
  local gpu="$1"
  local name="$2"
  local task="$3"
  local motion_dir="$4"
  local iters="$5"
  shift 5
  local run_dir="${RUN_ROOT}/${name}"
  local log_file="${LOG_ROOT}/${name}.log"
  local eval_log="${LOG_ROOT}/eval_${name}.log"

  echo "[$(date '+%H:%M:%S')] [GPU ${gpu}] START train ${name} (${task}, ${iters} steps)"
  rm -rf "${run_dir}"
  CUDA_VISIBLE_DEVICES="${gpu}" uv run --no-sync python src/dynamimic/scripts/train.py "${task}" \
    --motion-file "${motion_dir}" \
    --num-envs 4096 --runner.seed 42 \
    --runner.actor-obs proprio --runner.history-length 10 \
    --runner.max-iterations "${iters}" \
    --runner.log-interval 250 \
    --runner.save-interval 2500 \
    --runner.milestone-interval 5000 \
    --runner.run-name "${name}" --runner.log-dir "${run_dir}" \
    "$@" > "${log_file}" 2>&1

  echo "[$(date '+%H:%M:%S')] [GPU ${gpu}] START eval ${name}"
  CUDA_VISIBLE_DEVICES="${gpu}" uv run --no-sync python scripts/eval_run_milestones.py \
    --run-dir "${run_dir}" \
    --motion-dir "${motion_dir}" \
    --num-envs 256 > "${eval_log}" 2>&1
  echo "[$(date '+%H:%M:%S')] [GPU ${gpu}] DONE ${name}"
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

nohup bash -c "$(declare -f run_and_eval queue_gpu0); export DYNAMIMIC_HOME='${DYNAMIMIC_HOME}' DYNAMIMIC_WS='${DYNAMIMIC_WS}' DYNAMIMIC_REPO='${DYNAMIMIC_REPO}' PARKOUR_DIR='${PARKOUR_DIR}' EXTREME_DIR='${EXTREME_DIR}' GRAIL_DIR='${GRAIL_DIR}' RUN_ROOT='${RUN_ROOT}' LOG_ROOT='${LOG_ROOT}' GPU0='${GPU0}'; source '${SCRIPT_DIR}/remote_env.sh'; cd '${DYNAMIMIC_REPO}'; queue_gpu0" </dev/null >"${LOG_ROOT}/phase3_gpu${GPU0}.log" 2>&1 &
echo "[PHASE3] GPU ${GPU0} queue PID=$! (exp_parkour_blind -> exp_extreme_supermimic)"

nohup bash -c "$(declare -f run_and_eval queue_gpu1); export DYNAMIMIC_HOME='${DYNAMIMIC_HOME}' DYNAMIMIC_WS='${DYNAMIMIC_WS}' DYNAMIMIC_REPO='${DYNAMIMIC_REPO}' PARKOUR_DIR='${PARKOUR_DIR}' EXTREME_DIR='${EXTREME_DIR}' GRAIL_DIR='${GRAIL_DIR}' RUN_ROOT='${RUN_ROOT}' LOG_ROOT='${LOG_ROOT}' GPU1='${GPU1}'; source '${SCRIPT_DIR}/remote_env.sh'; cd '${DYNAMIMIC_REPO}'; queue_gpu1" </dev/null >"${LOG_ROOT}/phase3_gpu${GPU1}.log" 2>&1 &
echo "[PHASE3] GPU ${GPU1} queue PID=$! (exp_parkour_supermimic -> exp_grail_supermimic)"

nohup bash -c "$(declare -f run_and_eval queue_gpu2); export DYNAMIMIC_HOME='${DYNAMIMIC_HOME}' DYNAMIMIC_WS='${DYNAMIMIC_WS}' DYNAMIMIC_REPO='${DYNAMIMIC_REPO}' PARKOUR_DIR='${PARKOUR_DIR}' EXTREME_DIR='${EXTREME_DIR}' GRAIL_DIR='${GRAIL_DIR}' RUN_ROOT='${RUN_ROOT}' LOG_ROOT='${LOG_ROOT}' GPU2='${GPU2}'; source '${SCRIPT_DIR}/remote_env.sh'; cd '${DYNAMIMIC_REPO}'; queue_gpu2" </dev/null >"${LOG_ROOT}/phase3_gpu${GPU2}.log" 2>&1 &
echo "[PHASE3] GPU ${GPU2} queue PID=$! (exp_parkour_dynamimic -> exp_grail_dynamimic)"

nohup bash -c "$(declare -f run_and_eval queue_gpu3); export DYNAMIMIC_HOME='${DYNAMIMIC_HOME}' DYNAMIMIC_WS='${DYNAMIMIC_WS}' DYNAMIMIC_REPO='${DYNAMIMIC_REPO}' PARKOUR_DIR='${PARKOUR_DIR}' EXTREME_DIR='${EXTREME_DIR}' GRAIL_DIR='${GRAIL_DIR}' RUN_ROOT='${RUN_ROOT}' LOG_ROOT='${LOG_ROOT}' GPU3='${GPU3}'; source '${SCRIPT_DIR}/remote_env.sh'; cd '${DYNAMIMIC_REPO}'; queue_gpu3" </dev/null >"${LOG_ROOT}/phase3_gpu${GPU3}.log" 2>&1 &
echo "[PHASE3] GPU ${GPU3} queue PID=$! (exp_extreme_dynamimic -> exp_grail_blind)"

sleep 12
echo "=== ACTIVE PHASE 3 JOBS ==="
ps aux | grep -E "exp_(parkour|extreme|grail)_" | grep -v grep || true
echo "=== 4 GPUs ==="
nvidia-smi --id=4,5,6,7 --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader
