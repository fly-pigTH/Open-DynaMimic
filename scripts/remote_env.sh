# Source on gpu-node to keep all caches, temp files, and runs on /path/to/fast-disk.
export DYNAMIMIC_HOME="$DYNAMIMIC_HOME"
export DYNAMIMIC_WS="$DYNAMIMIC_HOME/dynamimic_ws"
export DYNAMIMIC_REPO="$DYNAMIMIC_WS/dynamimic"
export UV_PROJECT_ENVIRONMENT="$DYNAMIMIC_REPO/.venv"
export UV_CACHE_DIR="$DYNAMIMIC_HOME/.cache/uv"
export UV_DEFAULT_INDEX="https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"
export UV_CONCURRENT_DOWNLOADS=2
export UV_PYTHON_INSTALL_DIR="$DYNAMIMIC_HOME/.local/share/uv/python"
export XDG_CACHE_HOME="$DYNAMIMIC_HOME/.cache"
export XDG_DATA_HOME="$DYNAMIMIC_HOME/.local/share"
export XDG_CONFIG_HOME="$DYNAMIMIC_HOME/.config"
export XDG_STATE_HOME="$DYNAMIMIC_HOME/.local/state"
export TMPDIR="$DYNAMIMIC_HOME/tmp"
export TMP="$DYNAMIMIC_HOME/tmp"
export TEMP="$DYNAMIMIC_HOME/tmp"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp"
export WARP_CACHE_DIR="$XDG_CACHE_HOME/warp"
export WP_CACHE_DIR="$XDG_CACHE_HOME/warp"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/nv"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export HF_HOME="$XDG_CACHE_HOME/hf"
export HF_ENDPOINT="https://hf-mirror.com"
export WANDB_MODE="offline"
export WANDB_DIR="$DYNAMIMIC_WS/runs/wandb"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export MUJOCO_GL=egl
export __EGL_VENDOR_LIBRARY_FILENAMES="$DYNAMIMIC_WS/10_nvidia.json"
mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$TMPDIR" "$WARP_CACHE_DIR" "$WANDB_DIR" "$DYNAMIMIC_WS/runs" "$DYNAMIMIC_WS/data"
if [ ! -f "$__EGL_VENDOR_LIBRARY_FILENAMES" ]; then
  printf '{\n    "file_format_version" : "1.0.0",\n    "ICD" : {\n        "library_path" : "libEGL_nvidia.so.0"\n    }\n}\n' > "$__EGL_VENDOR_LIBRARY_FILENAMES"
fi
