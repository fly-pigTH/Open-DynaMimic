#!/usr/bin/env bash
# Launch Phase 1 controlled LAFAN1 G1 experiments across 4 GPUs (override GPU0..GPU3 as needed).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/remote_env.sh"
cd "${DYNAMIMIC_REPO}"

MOTION_DIR="${MOTION_DIR:-$DYNAMIMIC_WS/data/lafan1_g1/packed}"
RUN_ROOT="${RUN_ROOT:-$DYNAMIMIC_WS/runs}"
LOG_ROOT="${RUN_ROOT}/logs"
mkdir -p "${LOG_ROOT}"

GPU0="${GPU0:-4}"
GPU1="${GPU1:-5}"
GPU2="${GPU2:-6}"
GPU3="${GPU3:-7}"

MAX_ITERS="${MAX_ITERS:-30000}"
LOG_INT="${LOG_INT:-250}"
SAVE_INT="${SAVE_INT:-2500}"
MILE_INT="${MILE_INT:-5000}"

launch_job() {
  local gpu="$1"
  local name="$2"
  local task="$3"
  shift 3
  local run_dir="${RUN_ROOT}/${name}"
  local log_file="${LOG_ROOT}/${name}.log"
  rm -rf "${run_dir}"
  CUDA_VISIBLE_DEVICES="${gpu}" nohup uv run --no-sync python src/dynamimic/scripts/train.py "${task}" \
    --motion-file "${MOTION_DIR}" \
    --num-envs 4096 --runner.seed 42 \
    --runner.actor-obs proprio --runner.history-length 10 \
    --runner.max-iterations "${MAX_ITERS}" \
    --runner.log-interval "${LOG_INT}" \
    --runner.save-interval "${SAVE_INT}" \
    --runner.milestone-interval "${MILE_INT}" \
    --runner.run-name "${name}" --runner.log-dir "${run_dir}" \
    "$@" \
    </dev/null >"${log_file}" 2>&1 &
  echo "[LAUNCH] GPU ${gpu} | ${name} | PID=$! | log=${log_file}"
}

# GPU0: SuperMimic baseline
launch_job "${GPU0}" exp_lafan_supermimic SuperMimic-GenCoord-G1 \
  --runner.world-model-type supermimic

# GPU1: DynaMimic (full physics-informed world model)
launch_job "${GPU1}" exp_lafan_dynamimic DynaMimic-G1 \
  --runner.world-model-type dynamimic

# GPU2: DynaMimic w/o contact loss (Table 5 ablation)
launch_job "${GPU2}" exp_lafan_dyn_nowrench DynaMimic-G1 \
  --runner.world-model-type dynamimic \
  --runner.wm.wrench-loss-weight 0.0

# GPU3: SuperMimic w/ link inputs (Table 5 ablation)
launch_job "${GPU3}" exp_lafan_sm_links SuperMimic-GenCoord-G1 \
  --runner.world-model-type supermimic_links

sleep 15
echo "=== ACTIVE PHASE 1 PROCESSES ==="
ps aux | grep "exp_lafan_" | grep -v grep || true
echo "=== 4 GPUs ==="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader | tail -n 4
