# Open-DynaMimic (Unofficial Reproduction)

> [!IMPORTANT]
> **Disclaimer — Unofficial Independent Reproduction**
>
> An independent, unofficial implementation of **DynaMimic**’s physics-informed world model ([*DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking*](https://arxiv.org/abs/2611.32944)) for the 29-DoF **Unitree G1**, built on [**SuperMimic**](https://github.com/HybridRobotics/supermimic) (`HybridRobotics/supermimic`) and [**mjlab**](https://github.com/HybridRobotics/mjlab_research) (`HybridRobotics/mjlab_research`). This repository is **not affiliated with, endorsed by, or officially connected to** the original authors or their institutions. All original ideas, formulations, and core methodological contributions belong solely to the authors of DynaMimic; any implementation differences, benchmark discrepancies, or bugs in this repository are entirely our own.
>
> We extend our **highest respect and deepest salute** to the original authors of DynaMimic (**[Chaoyue Xing (`@xccyue`)](https://github.com/xccyue)** *et al.*) for their remarkably elegant and inspiring work. If and when the original authors release their official implementation, we strongly encourage the community to use the official codebase as the authoritative reference.

**Open-DynaMimic** replaces implicit neural next-state prediction with a **hybrid physics-informed differentiable transition**: a neural contact-wrench & residual force predictor coupled to a **fused NVIDIA Warp GPU floating-base Featherstone Articulated Body Algorithm (ABA)** with reverse-mode automatic differentiation inside PyTorch CUDA Graphs.

- **Detailed Paper Breakdown & Equations**: [`docs/paper_analysis.md`](docs/paper_analysis.md)
- **Chronological Engineering & Experiment Trajectory**: [`TRAJECTORY.md`](TRAJECTORY.md)
- **Full Quantitative Benchmark Tables (16 Models across 5 Benchmarks)**: [`results/SUMMARY_TABLES.md`](results/SUMMARY_TABLES.md)
- **MuJoCo Rendered Comparison Videos (`v0.1.0` & `v0.2.0` Releases)**: [`results/videos/README.md`](results/videos/README.md)

---

## Featured Qualitative Rollouts (Unitree G1 in MuJoCo)

Synchronized 3-panel `[Reference Motion | SuperMimic | DynaMimic (Repro)]` renders (`1920 × 600`, `50 fps` 1.0× real-time H.264 MP4) with live `MPJPE` / `Rel-MPJPE` HUD, studio skybox, 3D boxes, and 2K anti-aliased topographic terrain contours.

![Phase 3 MuJoCo Rendered Comparison Preview — Cartwheel, Box Vault & GRAIL](results/phase3_video_preview_sheet.png)
![Phase 1–2 MuJoCo Rendered Side-by-Side Comparison Preview — LAFAN1 & Terrain Course](results/video_preview_sheet.png)

| Video | Duration | Release Asset | Featured Comparison |
|---|---:|---|---|
| `dynamimic_phase3_showcase.mp4` | 88.1 s | [Download MP4 (`v0.2.0`)](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.2.0/dynamimic_phase3_showcase.mp4) | Phase 3 showcase reel (Cartwheel + OmniRetarget Parkour + NVIDIA GRAIL) |
| `04_cartwheel_extreme.mp4` | 24.8 s | [Download MP4 (`v0.2.0`)](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.2.0/04_cartwheel_extreme.mp4) | 4 full 180° inverted hand-on-floor cartwheels (`DY` 100% comp, `-49.9%` MPJPE vs `SM`) |
| `05_parkour_box_vault.mp4` | 28.9 s | [Download MP4 (`v0.2.0`)](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.2.0/05_parkour_box_vault.mp4) | OmniRetarget 3D Box Vault & Multi-Box Climb (`DY` 93.3% vault comp vs `SM w/ Terrain` 53.3%) |
| `06_grail_terrain.mp4` | 29.9 s | [Download MP4 (`v0.2.0`)](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.2.0/06_grail_terrain.mp4) | NVIDIA GRAIL real OpenUSD `Curb`, `Slope` (×2), and `1.10 m Staircase` |
| `dynamimic_showcase.mp4` | 72.4 s | [Download MP4 (`v0.1.0`)](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.1.0/dynamimic_showcase.mp4) | Phase 1–2 showcase reel (LAFAN1 + Synthetic Terrain Course) |
| `01_lafan1_floor_recovery.mp4` | 14.0 s | [Download MP4 (`v0.1.0`)](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.1.0/01_lafan1_floor_recovery.mp4) | LAFAN1 `fallAndGetUp2_subject2` (`SM` terminates at `8.00 s`; `DY` completes 100%) |
| `02_lafan1_dynamic_agility.mp4` | 24.0 s | [Download MP4 (`v0.1.0`)](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.1.0/02_lafan1_dynamic_agility.mp4) | LAFAN1 `fightAndSports1_subject4` & `jumps1_subject2` |
| `03_terrain_course.mp4` | 29.9 s | [Download MP4 (`v0.1.0`)](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.1.0/03_terrain_course.mp4) | 3D heightfield curbs/slopes/terraces (`sprint1_tseg06`, `jumps1_tseg17`, `run2_tseg15`) |

> **Versioning Policy**: Package `version = "0.2.0"` in [`pyproject.toml`](pyproject.toml) tracks the repository release tags (`v0.1.0`: Phase 1–2 LAFAN1 & Terrain Course code/videos; `v0.2.0`: Phase 3 Extended Public G1 Benchmarks & videos).

---

## Table of Contents

1. [Quick Start & End-to-End Reproduction](#1-quick-start--end-to-end-reproduction)
2. [Experimental Results, Ablations & Limitations](#2-experimental-results-ablations--limitations)
3. [Architecture & Repository Map](#3-architecture--repository-map)
4. [References, Citation & Acknowledgments](#4-references-citation--acknowledgments)
5. [Contributors](#5-contributors)

---

## 1. Quick Start & End-to-End Reproduction

### 1.1 Hardware & Software Prerequisites
- **OS / Arch**: Linux `x86_64`
- **GPU**: NVIDIA GPU with CUDA 12.8+ / 13.0 driver (24 GB+ VRAM recommended for `num_envs=4096`; reference runs were trained on NVIDIA RTX PRO 5000 72GB GPUs, ~12–16 GB VRAM per run)
- **Tools**: [`uv`](https://docs.astral.sh/uv/) (Python 3.12), `git`, `ffmpeg` (for video rendering)
- **Tested Stack**: `Python 3.12.3`, `torch 2.14.1+cu130`, `mujoco-core 4.0.1`, `mujoco-warp 4.0.1`, `warp-lang 1.19.0`, `mjlab 1.6.0` (`HybridRobotics/mjlab_research@379c55e`)

### 1.2 Step 1 — Clone & Install Environment

`pyproject.toml` pins `mjlab` directly to `HybridRobotics/mjlab_research@379c55e` (for local editable development against a sibling clone, see the commented override in [`pyproject.toml`](pyproject.toml)).

```bash
export DYNAMIMIC_HOME="$HOME"          # Or point to a fast data disk
mkdir -p "$DYNAMIMIC_HOME/dynamimic_ws" && cd "$DYNAMIMIC_HOME/dynamimic_ws"

# 1. Clone via HTTPS (or SSH: git@github.com:fly-pigTH/Open-DynaMimic.git)
git clone https://github.com/fly-pigTH/Open-DynaMimic.git dynamimic
cd dynamimic

# 2. Configure workspace caches, temp dirs, and headless MuJoCo EGL variables
source scripts/remote_env.sh

# 3. (Optional) Mirror for mainland China users while keeping official PyTorch/NVIDIA indexes
# export UV_DEFAULT_INDEX="https://mirrors.aliyun.com/pypi/simple/"
# export HF_ENDPOINT="https://hf-mirror.com"

# 4. Create isolated Python 3.12 .venv (add `--extra datasets` if preparing Extreme G1 / GRAIL)
uv sync --python 3.12 --extra datasets
```

### 1.3 Step 2 — Prepare Public Unitree G1 Datasets

All dataset downloaders default to official **`https://huggingface.co`** (opt-in mirror via `HF_ENDPOINT`), pin immutable Hugging Face Git commit SHAs in [`scripts/dataset_manifest.json`](scripts/dataset_manifest.json), and verify SHA256 checksums on both newly downloaded and cached `.pkl` files before invoking `joblib.load`.

> [!WARNING]
> **Pickle Trust Notice**: Upstream `openhe/g1-retargeted-motions` and `nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL` distribute `.pkl` files deserialized via `joblib.load` (Python pickle). Loading untrusted pickle files can execute arbitrary code. Our SHA256 manifest verifies byte identity against our audited snapshot, **not** execution sandboxing—only load files from upstream sources you trust.

```bash
# Phase 1–2: LAFAN1 (note: prepare_lafan1.py takes --data-dir) & Synthetic Terrain Course
uv run --no-sync python scripts/prepare_lafan1.py \
  --data-dir "$DYNAMIMIC_WS/data/lafan1_g1"

uv run --no-sync python scripts/prepare_terrain_benchmark.py \
  --src-dir "$DYNAMIMIC_WS/data/lafan1_g1/packed" \
  --dst-dir "$DYNAMIMIC_WS/data/terrain_course_g1"

# Phase 3: OmniRetarget Parkour (145 clips x 270 boxes), Extreme Acrobatics (79 clips),
#          and NVIDIA GRAIL Real OpenUSD Terrains (116 clips x 36 terrains)
uv run --no-sync python scripts/prepare_omniretarget.py \
  --out-dir "$DYNAMIMIC_WS/data/omniretarget_parkour_g1"

uv run --no-sync python scripts/prepare_extreme_g1.py \
  --out-dir "$DYNAMIMIC_WS/data/extreme_acrobatics_g1"

uv run --no-sync python scripts/prepare_grail_terrain.py \
  --hfield-res 0.08 --out-dir "$DYNAMIMIC_WS/data/grail_terrain_g1"
```

### 1.4 Step 3 — Verify Physics, Security & GPU Parity

- **CPU-only quick check (CI-compatible, no GPU or datasets required)**:
  ```bash
  pytest --noconftest tests/test_dataset_security.py tests/test_repo_consistency.py -v
  ```
- **Core physics & CUDA check (before Phase 3 datasets are downloaded)**: `tests/test_new_benchmarks.py` skips the 3 dataset-dependent GPU tests (`test_parkour_gpu_wrench_capture_hands_and_feet`, `test_grail_gpu_wrench_capture_curb_slope_stair`, `test_extreme_cartwheel_dataset_integrity_and_wrenches`) when those datasets are absent.
- **Full GPU verification suite (Linux CUDA + prepared datasets)**:
  ```bash
  CUDA_VISIBLE_DEVICES=0 uv run --no-sync pytest tests/ -q
  # Verified on clean Linux CUDA (.venv via `uv sync --frozen --python 3.12 --extra datasets`, all datasets prepared): 235 passed (0 skipped)
  ```

### 1.5 Step 4 — Train Models (Single-GPU or 4-GPU Batch Scripts)

All reference runs share controlled hyperparameters (`--num-envs 4096`, `seed=42`, `actor_obs=proprio`, `history_length=10`, `replay_ratio=16`, `H_wm=7`, `H_bptt=32`, Muon/Adam optimizers, milestone checkpoints every `5,000` steps).

```bash
# Single-GPU example: Full DynaMimic on LAFAN1 (30k steps; use --runner.max-iterations 200 for a quick smoke test)
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python src/dynamimic/scripts/train.py DynaMimic-G1 \
  --motion-file "$DYNAMIMIC_WS/data/lafan1_g1/packed" \
  --num-envs 4096 --runner.seed 42 \
  --runner.world-model-type dynamimic \
  --runner.actor-obs proprio --runner.history-length 10 \
  --runner.max-iterations 30000 --runner.log-interval 250 \
  --runner.save-interval 2500 --runner.milestone-interval 5000 \
  --runner.run-name exp_lafan_dynamimic \
  --runner.log-dir "$DYNAMIMIC_WS/runs/exp_lafan_dynamimic"

# Single-GPU example: DynaMimic w/ Terrain on Terrain Course (15k steps)
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python src/dynamimic/scripts/train.py DynaMimic-Terrain-G1 \
  --motion-file "$DYNAMIMIC_WS/data/terrain_course_g1" \
  --num-envs 4096 --runner.seed 42 \
  --runner.world-model-type dynamimic --runner.use-terrain True \
  --runner.actor-obs proprio --runner.history-length 10 \
  --runner.max-iterations 15000 --runner.log-interval 250 \
  --runner.save-interval 2500 --runner.milestone-interval 5000 \
  --runner.run-name exp_terrain_dynamimic \
  --runner.log-dir "$DYNAMIMIC_WS/runs/exp_terrain_dynamimic"
```

**Batch launch scripts** (`launch_phase1.sh`, `launch_phase2.sh`, `launch_phase3.sh`, `gpu7_queue.sh`) **preserve existing run directories by default** (exiting non-zero if a target directory already exists; pass `TIMESTAMP_RUN=1` to create a timestamped run or `OVERWRITE=1` to explicitly replace):
```bash
GPU0=0 GPU1=1 GPU2=2 GPU3=3 bash scripts/launch_phase1.sh
bash scripts/launch_phase2.sh exp_terrain_dynamimic 0
GPU0=0 GPU1=1 GPU2=2 GPU3=3 bash scripts/launch_phase3.sh
```
*(Similarly, `scripts/sync_remote.sh` preserves remote-only files by default; pass `DRY_RUN=1` to preview or `DELETE_REMOTE=1` to opt into deletion.)*

### 1.6 Step 5 — Deterministic Evaluation, Plotting & Video Rendering

```bash
# Evaluate all saved milestones (5k..30k) + final checkpoint deterministically
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python scripts/eval_run_milestones.py \
  --run-dir "$DYNAMIMIC_WS/runs/exp_lafan_dynamimic" \
  --motion-dir "$DYNAMIMIC_WS/data/lafan1_g1/packed" \
  --num-envs 256

# Plot Phase 1–2 results into a separate output directory (avoids overwriting committed tables)
uv run --no-sync python scripts/plot_results.py \
  --runs "DynaMimic=$DYNAMIMIC_WS/runs/exp_lafan_dynamimic" \
  --terrain-runs "DynaMimic w/ Terrain=$DYNAMIMIC_WS/runs/exp_terrain_dynamimic" \
  --out-dir "$DYNAMIMIC_WS/reproduced/phase12"

# Plot Phase 3 results (works directly on committed results/raw or your own runs directory)
uv run --no-sync python scripts/plot_phase3_results.py \
  --runs-root results/raw \
  --out-dir "$DYNAMIMIC_WS/reproduced/phase3"

# Headless NVIDIA EGL 3-panel video rendering (scripts/remote_env.sh configures MUJOCO_GL=egl)
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 uv run --no-sync python scripts/render_videos.py \
  --runs-root "$DYNAMIMIC_WS/runs" --data-root "$DYNAMIMIC_WS/data" --out-dir "$DYNAMIMIC_WS/reproduced/videos"
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 uv run --no-sync python scripts/render_phase3_videos.py \
  --runs-root "$DYNAMIMIC_WS/runs" --data-root "$DYNAMIMIC_WS/data" --out-dir "$DYNAMIMIC_WS/reproduced/videos_phase3"
```

---

## 2. Experimental Results, Ablations & Limitations

> [!NOTE]
> **Scope, Evidence Boundaries & Differences from the Original Paper**
>
> All **16 production models** across 5 public Unitree G1 benchmarks (8 in Phase 1–2 + 8 in Phase 3) were trained under a single random seed (**`seed=42`**, `B=4096`) and evaluated deterministically (no DR, zero obs noise, `foot_friction=1.0`). Please note:
> 1. **Not directly comparable to Paper Tables 1–5**: The original DynaMimic paper evaluates primarily on **AgiBot A3** (29 DoF, 15 candidate support links, proprietary URDF & A3 Parkour motions) and includes deformable terrain and real-world sim-to-real deployment. This reproduction adapts the method to the public **Unitree G1** (29 DoF, 18 candidate support links) on rigid-body flat & terrain benchmarks (`15k–30k` steps) without deformable terrain or hardware transfer. Our numbers **do not represent the upper bound of the original authors' method**.
> 2. **Training-library tracking evaluation (100% clip overlap)**: Both `train.py` and `evaluate.py` point to the **same motion library directory**. Metrics measure closed-loop tracking quality over the target motion bank—not held-out unseen-motion generalization.
> 3. **Single-seed reporting (`seed=42`)**: Small differences between close ablations should be interpreted cautiously until multi-seed (`>= 3` seeds) mean ± std runs are added.
> 4. **Column bolding**: In every table below, **bold** strictly marks the best value in each column.

Full per-category tables are in [`results/SUMMARY_TABLES.md`](results/SUMMARY_TABLES.md).

### 2.1 LAFAN1 Full Sequences & Ablations (40 Clips, 2.45 h, 30k Steps, `seed=42`)

| Method | Ret. ↑ | Comp. ↑ | World MPJPE ↓ | Rel. MPJPE ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SuperMimic` | 0.8464 | 97.5% | 1128.07 mm | 25.97 mm | 4.305 | 1.598 | 0.006667 |
| `SuperMimic w/ links` | 0.8548 | 97.5% | 924.69 mm | 25.05 mm | 4.273 | 1.608 | 0.004963 |
| `DynaMimic w/o FD` | **0.8642** | 97.5% | **858.49 mm** | 24.23 mm | 4.122 | 1.569 | 0.004549 |
| `DynaMimic w/o contact supervision` | 0.8640 | **100.0%** | 985.10 mm | **23.39 mm** | **4.098** | **1.562** | **0.003726** |
| `DynaMimic` (Full) | 0.8610 | **100.0%** | 919.65 mm | 23.74 mm | 4.110 | 1.563 | 0.004124 |

- On LAFAN1, `DynaMimic` achieved lower 7-step open-loop world-model MSE than `SuperMimic` at all six evaluation milestones (`5k`: 31.8%, `10k`: 41.5%, `15k`: 37.1%, `20k`: 31.8%, `25k`: 26.5%), with a **38.1% reduction at 30k steps** (`0.004124` vs `0.006667`), alongside `100.0%` vs `97.5%` completion and `-18.5%` lower World MPJPE (`919.65 mm` vs `1128.07 mm`).
- **Ablation trade-offs (30k, `seed=42`)**: Note that `DynaMimic w/o contact supervision` (which sets `wrench_loss_weight=0.0` while retaining the contact-wrench predictor and ABA physics layer) achieves slightly lower Rel-MPJPE (`23.39 mm`) and state WM MSE (`0.003726`), and `DynaMimic w/o FD` achieves slightly higher Return (`0.8642`) and lower World MPJPE (`858.49 mm`) though lower completion (`97.5%`). Full `DynaMimic` trades a small margin in unconstrained kinematic MSE for **~60× lower physical contact-wrench error** (`0.0030` vs `0.1792` for `w/o contact supervision`) and `100.0%` clip completion, reflecting the trade-off between physically grounded contact-force prediction and pure kinematic state fitting.

![LAFAN1 Checkpoint Evaluation](results/fig3_lafan1_milestones.png)
![LAFAN1 10s Segment Contact x Intensity Analysis](results/table2_contact_intensity.png)

### 2.2 Synthetic Terrain Course (672 Clips, 1.85 h, 15k Steps, `seed=42`)

| Method | Ret. ↑ | Comp. ↑ | World MPJPE ↓ | Rel. MPJPE ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SuperMimic` (blind) | 0.8247 | 99.6% | 292.61 mm | 38.73 mm | 6.112 | 2.073 | 0.039784 |
| `SuperMimic w/ Terrain` | 0.8118 | 98.5% | 361.98 mm | 38.29 mm | 6.522 | 2.184 | 0.052195 |
| `DynaMimic w/ Terrain` | **0.8575** | **99.9%** | **238.59 mm** | **32.92 mm** | **5.652** | **1.990** | **0.036275** |

![Terrain Course Checkpoint Evaluation](results/terrain_milestones.png)

### 2.3 Phase 3 — Extreme Acrobatics & Cartwheel (79 Clips, 17 Full Cartwheels, 20k Steps, `seed=42`)

| Scope (Clips) | Method | Ret. ↑ | Comp. ↑ | World MPJPE ↓ | Rel. MPJPE ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall (79)** | `SuperMimic` | 0.8300 | 98.7% | 258.93 mm | 47.86 mm | 5.332 | 1.933 | 0.034275 |
| | `DynaMimic` | **0.8897** | **100.0%** | **129.72 mm** | **36.00 mm** | **3.979** | **1.609** | **0.006560** |
| **Cartwheel / Inv. (17)** | `SuperMimic` | 0.6437 | 94.1% | 428.61 mm | 80.63 mm | 11.079 | 4.056 | 0.105111 |
| | `DynaMimic` | **0.7875** | **100.0%** | **225.95 mm** | **47.47 mm** | **7.619** | **3.224** | **0.017937** |

![Extreme Acrobatics & Cartwheel Benchmark](results/phase3_extreme_cartwheel.png)

### 2.4 Phase 3 — OmniRetarget Box Vault & Parkour Climbing (145 Clips × 270 Paired 3D Boxes, 15k Steps, `seed=42`)

| Scope (Clips) | Method | Ret. ↑ | Comp. ↑ | World MPJPE ↓ | Rel. MPJPE ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall (145)** | `SuperMimic` (blind) | **0.3167** | **14.5%** | 220.31 mm | 76.74 mm | **9.001** | **3.062** | **0.090822** |
| | `SuperMimic w/ Terrain` | 0.2742 | 9.0% | 242.09 mm | **76.34 mm** | 9.422 | 3.112 | 0.188758 |
| | `DynaMimic w/ Terrain` | 0.3147 | 13.8% | **210.08 mm** | 78.61 mm | 9.538 | 3.159 | 0.156357 |
| **Box Vault (15)** | `SuperMimic` (blind) | 0.5591 | 60.0% | **291.19 mm** | **87.50 mm** | **7.422** | 2.407 | **0.050287** |
| | `SuperMimic w/ Terrain` | 0.4865 | 53.3% | 405.15 mm | 98.56 mm | 8.731 | 2.891 | 0.186637 |
| | `DynaMimic w/ Terrain` | **0.6338** | **93.3%** | 424.65 mm | 102.87 mm | 7.567 | **2.404** | 0.095317 |

- **Comparison across baselines**: On the full 145-clip Parkour set at 15k steps, `SuperMimic (blind)` attains slightly higher overall Return (`0.3167` vs `0.3147`) and overall completion (`14.5%` vs `13.8%`, primarily on `Box Jump`). Compared directly against terrain-conditioned `SuperMimic w/ Terrain`, `DynaMimic w/ Terrain` improves overall Return (`0.3147` vs `0.2742`), completion (`13.8%` vs `9.0%`), World MPJPE (`210.08` vs `242.09 mm`), and WM MSE (`0.1564` vs `0.1888`), while leading **both** baselines on overall World MPJPE and the core **Box Vault** category (`93.3%` completion, `0.6338` Return). Overall multi-box climb completion remains low at 15k steps (`5.4%`), indicating longer budgets or curriculum scheduling are needed for tall `z_scale=1.1–1.2` climbs.

![OmniRetarget Box-Vault & Parkour Benchmark](results/phase3_parkour_benchmark.png)

### 2.5 Phase 3 — NVIDIA GRAIL Real OpenUSD Terrains (116 Clips × 36 Terrains, 15k Steps, `seed=42`)

| Scope (Clips) | Method | Ret. ↑ | Comp. ↑ | World MPJPE ↓ | Rel. MPJPE ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall (116)** | `SuperMimic` (blind) | 0.3744 | 28.4% | 245.25 mm | **53.25 mm** | **8.852** | **2.950** | **0.168733** |
| | `SuperMimic w/ Terrain` | 0.0095 | 0.0% | **207.35 mm** *(early term.)* | 132.34 mm | 26.173 | 10.297 | 0.779835 |
| | `DynaMimic w/ Terrain` | **0.4179** *(10k: 0.4542)* | **29.3%** *(10k: 31.9%)* | 217.15 mm | 56.00 mm *(10k: 50.7)* | 9.605 | 3.349 | 0.258500 *(10k: 0.2094)* |
| **Slope (48)** | `SuperMimic` (blind) | 0.6816 | 68.8% | 384.51 mm | 39.21 mm | 6.535 | 1.935 | **0.054444** |
| | `SuperMimic w/ Terrain` | 0.0136 | 0.0% | **210.29 mm** *(early term.)* | 126.17 mm | 24.956 | 9.285 | 0.395427 |
| | `DynaMimic w/ Terrain` | **0.7716** *(10k: 0.8084)* | **70.8%** *(10k: 75.0%)* | 274.15 mm *(10k: 202.8)* | **34.39 mm** *(10k: 31.4)* | **5.557** | **1.619** | 0.065484 |

- **Observed baseline behavior & hypothesis**: Under our uniform 15k-step default configuration (without baseline-specific terrain regularization or hyperparameter retuning), `SuperMimic w/ Terrain` dropped from `Ret=0.3339` (`Comp=21.6%`) at 5k steps to `Ret=0.0095` (`Comp=0.0%`, `stair WM MSE = 2.373`) at 15k steps while logging high imagined returns (`~10.56`). A plausible **working hypothesis** (not yet isolated via dedicated terrain-regularization ablations) is world-model dreaming exploitation on discontinuous heightfield transitions. Under the identical setup, `DynaMimic w/ Terrain` remained stable through 15k steps and outperformed both baselines on overall return and slope tracking; full curb and 1.48 m staircase completion (`0%` at 15k across all three methods) remains an open challenge at this budget.

![NVIDIA GRAIL Real Terrain Benchmark](results/phase3_grail_terrain.png)

---

## 3. Architecture & Repository Map

Full mathematical derivations (Eq. 2–9), contact-wrench constraints, and implementation details are documented in [`docs/paper_analysis.md`](docs/paper_analysis.md) and [`TRAJECTORY.md`](TRAJECTORY.md).

```mermaid
flowchart LR
    subgraph Sim["Real Simulation (mjlab / MuJoCo Warp 4.0)"]
        ENV["Unitree G1 Env\n(Flat, 3D Boxes, or Heightfield)"]
        WS["4x5 ms LinkWrenchSensor\n(18 collision bodies, world frame)"]
        ENV --> WS
    end

    subgraph WM["DynaMimic Hybrid World Model f_phi = (F_phi, I_phys)"]
        KIN["Heading-Invariant Link FK\n(18 links + proprio + sim_ctx)"]
        TER["21x21 @ 0.1m HeightMapField\n+ 64-dim Terrain CNN (optional)"]
        FNET["Force Predictor F_phi\n(3x2048 MLP + Eq. 3 Wrench Layer)"]
        ABA["Fused Warp GPU ABA I_phys\n(2x10 ms implicitfast PD + Armature)"]
        KIN --> FNET
        TER --> FNET
        FNET -->|"4x18x6 wrenches + tau_res"| ABA
    end

    subgraph RL["32-Step Imagined BPTT Actor-Critic"]
        ACT["Proprioceptive Actor pi_theta"]
        CRT["Value Critic V_psi"]
        ACT -->|"a_t"| ABA
        ABA -->|"s_{t+1}, analytic grad"| ACT
        ABA -->|"imagined rollout"| CRT
    end

    ENV -->|"Replay Buffer"| WM
    WS -->|"Eq. 6-7 Wrench Supervision"| FNET
    ACT -->|"Rollout Actions"| ENV
```

| Component | File(s) | Summary & Verified Tolerances |
|---|---|---|
| **Reference PyTorch ABA** | [`src/dynamimic/physics/rigid_body.py`](src/dynamimic/physics/rigid_body.py) | 2×10 ms floating-base Featherstone ABA + `implicitfast` PD/armature + CoM DR (`pos_err = 7.44e-09 m` vs C MuJoCo `mj_step` in `tests/test_rigid_body_dynamics.py`). |
| **Fused Warp GPU ABA** | [`src/dynamimic/physics/warp_aba.py`](src/dynamimic/physics/warp_aba.py) | Single-launch SSA Warp forward & `adjoint=True` backward kernels (`< 2e-5` forward/backward parity vs PyTorch ABA in `tests/test_warp_aba.py`; `2.62 ms/substep` at `B=4096` in CUDA Graphs; velocity safety envelope `|v_w| <= 50 m/s` stays inactive on nominal physical trajectories). |
| **4-Substep Wrench Sensor** | [`src/dynamimic/physics/contact_wrench.py`](src/dynamimic/physics/contact_wrench.py) | Captures `(B, 4, 18, 6)` world forces & link-origin moments across all 18 collision bodies (both `geom` and welded multi-box `body` matching; `0.10 mm` 2×10 ms replay error in `tests/test_contact_wrench.py`). |
| **World Model & Ablations** | [`src/dynamimic/physics/dynamimic_model.py`](src/dynamimic/physics/dynamimic_model.py) | `PhysicsInformedDynamics` (`dynamimic`, `dynamimic_no_fd`, `wrench_loss_weight=0.0`) & `LinkAugmentedDynamics` (`supermimic_links`), Eq. (3) wrench layer. |
| **Terrain & Obstacle Scenes** | [`src/dynamimic/physics/terrain.py`](src/dynamimic/physics/terrain.py), [`terrain_env_cfgs.py`](src/dynamimic/tasks/terrain_env_cfgs.py), [`scene_env_cfgs.py`](src/dynamimic/tasks/scene_env_cfgs.py) | Synthetic `course_hfield`, OmniRetarget 270 oriented 3D `mjGEOM_BOX` obstacles (`< 1 mm` box-to-heightfield parity), NVIDIA GRAIL 36 real OpenUSD terrains (`0.08 m` hfield, `< 0.1 mm` parity vs `HeightMapField`), 64-dim CNN encoders. |
| **Learners & Runner** | [`src/dynamimic/learners/`](src/dynamimic/learners/), [`src/dynamimic/runners/`](src/dynamimic/runners/) | Adapted from SuperMimic (Apache-2.0): 7-step WM rollout supervision (Eq. 6–7), 32-step imagined BPTT policy/critic learning with CUDA Graphs. |
| **Data, Eval, Viz & Security** | [`scripts/`](scripts/) | Pinned-revision dataset builders + SHA256 pickle manifest ([`dataset_manifest.json`](scripts/dataset_manifest.json)), deterministic milestone evaluator, plotting scripts, and 3-panel MuJoCo EGL renderers. |
| **Verification & CI** | [`tests/`](tests/), [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | CPU CI (Python 3.12 syntax, Ruff, 10 security/script/table tests) + 225-test Linux CUDA verification suite. |

---

## 4. References, Citation & Acknowledgments

If you use the DynaMimic method, the SuperMimic framework, or any upstream datasets in your research, please **cite the original papers** and comply with their respective licenses:

- **DynaMimic (Original Paper)**: [Chaoyue Xing (`@xccyue`)](https://github.com/xccyue), Linyi Huang, Yiting He, Yixuan Yin, Siqi Hou, Yi Zhang, Liyuan Pan, Miaomiao Liu, Daqi Liu. *DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking*, [arXiv:2611.32944](https://arxiv.org/abs/2611.32944).
- **SuperMimic (Foundation Framework & Baseline)**: Qiayuan Liao, Yiyang Shao, Junfeng Long, Kevin Zakka, Roberto Horowitz, Pieter Abbeel, Koushil Sreenath. *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model*, [arXiv:2610.28480](https://arxiv.org/abs/2610.28480), [`HybridRobotics/supermimic`](https://github.com/HybridRobotics/supermimic) (Apache 2.0).
- **mjlab**: [`HybridRobotics/mjlab_research`](https://github.com/HybridRobotics/mjlab_research) (Apache 2.0).
- **Public Unitree G1 Motion & Scene Datasets** *(downloaded separately by users; code is Apache-2.0, while rendered comparison videos & preview figures are strictly for non-commercial academic research demonstration—see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for the full per-dataset license matrix)*:
  - [`lvhaidong/LAFAN1_Retargeting_Dataset`](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) *(upstream Ubisoft LAFAN1: CC BY-NC-ND 4.0)*
  - [`omniretarget/OmniRetarget_Dataset`](https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset) *(MIT; `robot-terrain/` in-house MoCap)*
  - [`ember-lab-berkeley/AMASS_Retargeted_for_G1`](https://huggingface.co/datasets/ember-lab-berkeley/AMASS_Retargeted_for_G1), [`elijahgalahad/any4hdmi-g1-amass-hard`](https://huggingface.co/datasets/elijahgalahad/any4hdmi-g1-amass-hard), & [`openhe/g1-retargeted-motions`](https://huggingface.co/datasets/openhe/g1-retargeted-motions) *(upstream AMASS Non-Commercial Scientific Research License; CMU MoCap `mocap.cs.cmu.edu` & ACCAD)*
  - [`nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL`](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL) *(CC BY-NC 4.0; attribution to NVIDIA & GRAIL required)*

### BibTeX

```bibtex
@article{xing2026dynamimic,
  title={DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking},
  author={Xing, Chaoyue and Huang, Linyi and He, Yiting and Yin, Yixuan and Hou, Siqi and Zhang, Yi and Pan, Liyuan and Liu, Miaomiao and Liu, Daqi},
  journal={arXiv preprint arXiv:2611.32944},
  year={2026}
}

@article{liao2026supermimic,
  title={SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
  author={Liao, Qiayuan and Shao, Yiyang and Long, Junfeng and Zakka, Kevin and Horowitz, Roberto and Abbeel, Pieter and Sreenath, Koushil},
  journal={arXiv preprint arXiv:2610.28480},
  year={2026}
}
```

### Acknowledgments
- Our deepest respect and salute to the original authors of **DynaMimic** (**[Chaoyue Xing (`@xccyue`)](https://github.com/xccyue)** *et al.*) and **SuperMimic** for their brilliant, inspiring research and open scientific contributions.
- Sincere thanks to **Google Gemini 4 Neon (`xhigh`)** (via **Google Antigravity**) for its valuable AI engineering assistance across physics kernel implementation, verification, experimentation, and visualization.
- Released under the [Apache License 2.0](LICENSE); see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for upstream copyright, modification, and dataset license details.

---

## 5. Contributors

| Avatar | Contributor | Role |
| :---: | --- | --- |
| <a href="https://github.com/fly-pigTH"><img src="https://avatars.githubusercontent.com/u/102341239?v=4" width="48" alt="fly-pigTH"/></a> | **[fly-pigTH](https://github.com/fly-pigTH)** | Maintainer & Reproduction Lead |
| <a href="https://github.com/woodater-thu"><img src="https://avatars.githubusercontent.com/u/122737770?v=4" width="48" alt="Wang Bozhao"/></a> | **[Wang Bozhao (`woodater-thu`)](https://github.com/woodater-thu)** | Collaborator |
| <a href="https://github.com/apps/gemini-code-assist"><img src="https://avatars.githubusercontent.com/in/956858?v=4" width="48" alt="Google Gemini"/></a> | **Google Gemini 4 Neon (`xhigh`)** | AI Research & Engineering Assistant (via Google Antigravity) |
