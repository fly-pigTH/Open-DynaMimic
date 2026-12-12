#!/usr/bin/env bash
# Sync local repo to a remote GPU host safely (preserves remote-only files by default).
# Usage:
#   REMOTE_HOST=my-gpu-server REMOTE_REPO=~/dynamimic_ws/dynamimic bash scripts/sync_remote.sh
# Options:
#   DRY_RUN=1        Preview changes without modifying the remote host
#   DELETE_REMOTE=1  Explicitly opt in to deleting remote-only files (off by default)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_HOST="${REMOTE_HOST:?Set REMOTE_HOST (e.g. REMOTE_HOST=my-gpu-server bash scripts/sync_remote.sh)}"
REMOTE_REPO="${REMOTE_REPO:-~/dynamimic_ws/dynamimic}"

RSYNC_ARGS=(-avz)
if [ "${DRY_RUN:-0}" = "1" ]; then
  RSYNC_ARGS+=(--dry-run --itemize-changes)
  echo "[SYNC] Dry-run preview mode (no remote files will be modified)."
fi
if [ "${DELETE_REMOTE:-0}" = "1" ]; then
  RSYNC_ARGS+=(--delete)
  echo "[SYNC] WARNING: DELETE_REMOTE=1 enabled; remote-only files not excluded will be removed."
fi

rsync "${RSYNC_ARGS[@]}" \
  --exclude '.git' \
  --exclude '.venv' \
  --exclude '.vscode' \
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
