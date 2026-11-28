# Source to configure workspace, cache, and headless MuJoCo EGL paths cleanly.
# Override DYNAMIMIC_HOME (e.g., to a fast data disk) before sourcing if desired:
#   export DYNAMIMIC_HOME="/path/to/fast-disk/workspace/$USER"
#   source scripts/remote_env.sh
export DYNAMIMIC_HOME="${DYNAMIMIC_HOME:-$HOME}"
export DYNAMIMIC_WS="${DYNAMIMIC_WS:-$DYNAMIMIC_HOME/dynamimic_ws}"
export DYNAMIMIC_REPO="${DYNAMIMIC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$DYNAMIMIC_REPO/.venv}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$DYNAMIMIC_HOME/.cache/uv}"
# Optional: uncomment to accelerate standard PyPI packages via a domestic mirror
# while keeping official PyTorch / NVIDIA CUDA wheel indexes intact.
# export UV_DEFAULT_INDEX="https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-2}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$DYNAMIMIC_HOME/.local/share/uv/python}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$DYNAMIMIC_HOME/.cache}"
export XDG_DATA_HOME="${XDG_DATA_HOME:-$DYNAMIMIC_HOME/.local/share}"
export XDG_CONFIG_HOME="${XDG_CONFIG_HOME:-$DYNAMIMIC_HOME/.config}"
export XDG_STATE_HOME="${XDG_STATE_HOME:-$DYNAMIMIC_HOME/.local/state}"
export TMPDIR="${TMPDIR:-$DYNAMIMIC_HOME/tmp}"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-$XDG_CACHE_HOME/warp}"
export WARP_CACHE_DIR="$WARP_CACHE_PATH"
export WP_CACHE_DIR="$WARP_CACHE_PATH"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$XDG_CACHE_HOME/nv}"
export TORCH_HOME="${TORCH_HOME:-$XDG_CACHE_HOME/torch}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$XDG_CACHE_HOME/torch_extensions}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$XDG_CACHE_HOME/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$XDG_CACHE_HOME/inductor}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$XDG_CACHE_HOME/pip}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$XDG_CACHE_HOME/matplotlib}"
export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/hf}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="${WANDB_DIR:-$DYNAMIMIC_WS/runs/wandb}"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

# Headless hardware-accelerated MuJoCo EGL rendering (generates NVIDIA ICD if absent)
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-$DYNAMIMIC_WS/10_nvidia.json}"

mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$TMPDIR" "$WARP_CACHE_DIR" "$WANDB_DIR" "$DYNAMIMIC_WS/runs" "$DYNAMIMIC_WS/data"
if [ ! -f "$__EGL_VENDOR_LIBRARY_FILENAMES" ]; then
  printf '{\n    "file_format_version" : "1.0.0",\n    "ICD" : {\n        "library_path" : "libEGL_nvidia.so.0"\n    }\n}\n' > "$__EGL_VENDOR_LIBRARY_FILENAMES"
fi
