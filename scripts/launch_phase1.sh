#!/usr/bin/env bash
# Launch Phase 1 controlled LAFAN1 G1 experiments across 4 GPUs on gpu-node.
set -euo pipefail

source ~/dynamimic_ws/dynamimic/scripts/remote_env.sh
cd ~/dynamimic_ws/dynamimic

MOTION_DIR=~/dynamimic_ws/data/lafan1_g1/packed
RUN_ROOT=~/dynamimic_ws/runs
LOG_ROOT="${RUN_ROOT}/logs"
mkdir -p "${LOG_ROOT}"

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

# GPU 4: SuperMimic baseline
launch_job 4 exp_lafan_supermimic SuperMimic-GenCoord-G1 \
  --runner.world-model-type supermimic

# GPU 5: DynaMimic (full physics-informed world model)
launch_job 5 exp_lafan_dynamimic DynaMimic-G1 \
  --runner.world-model-type dynamimic

# GPU 6: DynaMimic w/o contact loss (Table 5 ablation)
launch_job 6 exp_lafan_dyn_nowrench DynaMimic-G1 \
  --runner.world-model-type dynamimic \
  --runner.wm.wrench-loss-weight 0.0

# GPU 7: SuperMimic w/ link inputs (Table 5 ablation)
launch_job 7 exp_lafan_sm_links SuperMimic-GenCoord-G1 \
  --runner.world-model-type supermimic_links

sleep 15
echo "=== ACTIVE PHASE 1 PROCESSES ==="
ps aux | grep "exp_lafan_" | grep -v grep || true
echo "=== 4 GPUs ==="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader | tail -n 4
