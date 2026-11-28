#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
rsync -avz --delete \
  --exclude '.git' \
  --exclude '.venv' \
  --exclude 'uv.lock' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude 'refs/' \
  --exclude 'logs/' \
  --exclude 'runs/' \
  --exclude 'data/' \
  --exclude 'wandb/' \
  --exclude 'results/videos/' \
  --exclude '.pytest_cache/' \
  --exclude '.ruff_cache/' \
  "$REPO_DIR/" "gpu-node:~/dynamimic_ws/dynamimic/"
