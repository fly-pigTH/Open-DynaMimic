#!/usr/bin/env bash
# Sequential GPU 7 queue:
#   1) Evaluate completed exp_lafan_sm_links (all 6 milestones + 902 10s segments)
#   2) Train & evaluate exp_terrain_supermimic (SuperMimic w/ Terrain, 15k steps)
#   3) Train & evaluate exp_terrain_blind (SuperMimic blind on Terrain, 15k steps)
#   4) Train & evaluate exp_lafan_dyn_nofd (DynaMimic w/o forward dynamics, 30k steps)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/remote_env.sh"
cd "${DYNAMIMIC_REPO}"

LAFAN_DIR="${LAFAN_DIR:-$DYNAMIMIC_WS/data/lafan1_g1/packed}"
TERRAIN_DIR="${TERRAIN_DIR:-$DYNAMIMIC_WS/data/terrain_course_g1}"
RUN_ROOT="${RUN_ROOT:-$DYNAMIMIC_WS/runs}"
LOG_ROOT="${RUN_ROOT}/logs"
mkdir -p "${LOG_ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"

if [ ! -f "${RUN_ROOT}/exp_lafan_sm_links/milestone_eval.json" ]; then
  echo "=== [1/4] Evaluating exp_lafan_sm_links ==="
  uv run --no-sync python scripts/eval_run_milestones.py \
    --run-dir "${RUN_ROOT}/exp_lafan_sm_links" \
    --motion-dir "${LAFAN_DIR}" \
    --num-envs 256 > "${LOG_ROOT}/eval_sm_links.log" 2>&1
  echo "[QUEUE] Done eval exp_lafan_sm_links"
fi

echo "=== [2/4] Training exp_terrain_supermimic (15k steps) ==="
rm -rf "${RUN_ROOT}/exp_terrain_supermimic"
uv run --no-sync python src/dynamimic/scripts/train.py SuperMimic-Terrain-G1 \
  --motion-file "${TERRAIN_DIR}" \
  --num-envs 4096 --runner.seed 42 \
  --runner.world-model-type supermimic --runner.use-terrain True \
  --runner.actor-obs proprio --runner.history-length 10 \
  --runner.max-iterations 15000 --runner.log-interval 250 --runner.save-interval 2500 --runner.milestone-interval 5000 \
  --runner.run-name exp_terrain_supermimic --runner.log-dir "${RUN_ROOT}/exp_terrain_supermimic" \
  > "${LOG_ROOT}/exp_terrain_supermimic.log" 2>&1
uv run --no-sync python scripts/eval_run_milestones.py \
  --run-dir "${RUN_ROOT}/exp_terrain_supermimic" \
  --motion-dir "${TERRAIN_DIR}" \
  --num-envs 256 > "${LOG_ROOT}/eval_terrain_supermimic.log" 2>&1
echo "[QUEUE] Done exp_terrain_supermimic"

echo "=== [3/4] Training exp_terrain_blind (15k steps) ==="
rm -rf "${RUN_ROOT}/exp_terrain_blind"
uv run --no-sync python src/dynamimic/scripts/train.py SuperMimic-Terrain-G1 \
  --motion-file "${TERRAIN_DIR}" \
  --num-envs 4096 --runner.seed 42 \
  --runner.world-model-type supermimic --runner.use-terrain False \
  --runner.actor-obs proprio --runner.history-length 10 \
  --runner.max-iterations 15000 --runner.log-interval 250 --runner.save-interval 2500 --runner.milestone-interval 5000 \
  --runner.run-name exp_terrain_blind --runner.log-dir "${RUN_ROOT}/exp_terrain_blind" \
  > "${LOG_ROOT}/exp_terrain_blind.log" 2>&1
uv run --no-sync python scripts/eval_run_milestones.py \
  --run-dir "${RUN_ROOT}/exp_terrain_blind" \
  --motion-dir "${TERRAIN_DIR}" \
  --num-envs 256 > "${LOG_ROOT}/eval_terrain_blind.log" 2>&1
echo "[QUEUE] Done exp_terrain_blind"

echo "=== [4/4] Training exp_lafan_dyn_nofd (30k steps) ==="
rm -rf "${RUN_ROOT}/exp_lafan_dyn_nofd"
uv run --no-sync python src/dynamimic/scripts/train.py DynaMimic-G1 \
  --motion-file "${LAFAN_DIR}" \
  --num-envs 4096 --runner.seed 42 \
  --runner.world-model-type dynamimic_no_fd \
  --runner.actor-obs proprio --runner.history-length 10 \
  --runner.max-iterations 30000 --runner.log-interval 250 --runner.save-interval 2500 --runner.milestone-interval 5000 \
  --runner.run-name exp_lafan_dyn_nofd --runner.log-dir "${RUN_ROOT}/exp_lafan_dyn_nofd" \
  > "${LOG_ROOT}/exp_lafan_dyn_nofd.log" 2>&1
uv run --no-sync python scripts/eval_run_milestones.py \
  --run-dir "${RUN_ROOT}/exp_lafan_dyn_nofd" \
  --motion-dir "${LAFAN_DIR}" \
  --num-envs 256 > "${LOG_ROOT}/eval_lafan_dyn_nofd.log" 2>&1
echo "[QUEUE] ALL GPU 7 QUEUE JOBS COMPLETE!"
