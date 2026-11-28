#!/usr/bin/env bash
# Sync local repo to a remote GPU host. Override REMOTE_HOST / REMOTE_REPO as needed:
#   REMOTE_HOST=my-gpu-server REMOTE_REPO=~/dynamimic_ws/dynamimic bash scripts/sync_remote.sh
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_HOST="${REMOTE_HOST:?Set REMOTE_HOST (e.g. REMOTE_HOST=my-gpu-server bash scripts/sync_remote.sh)}"
REMOTE_REPO="${REMOTE_REPO:-~/dynamimic_ws/dynamimic}"
rsync -avz --delete \
  --exclude '.git' \
  --exclude '.venv' \
  --exclude '.vscode' \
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
  "$REPO_DIR/" "${REMOTE_HOST}:${REMOTE_REPO}/"
