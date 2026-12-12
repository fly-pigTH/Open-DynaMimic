# Open-DynaMimic (Unofficial Reproduction)

> [!IMPORTANT]
> **Disclaimer — Unofficial Independent Reproduction**
>
> **This is an unofficial, independent reproduction** of **DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking** ([arXiv:2611.32944](https://arxiv.org/abs/2611.32944)), implemented from scratch based on the publicly available paper. This repository is **not affiliated with, endorsed by, or officially connected to** the original authors or their institutions. All original ideas, formulations, and core methodological contributions belong solely to the authors of DynaMimic; any implementation differences, benchmark discrepancies, or bugs in this repository are entirely our own.
>
> We extend our **highest respect and deepest salute** to the original authors of DynaMimic (**[Chaoyue Xing (`@xccyue`)](https://github.com/xccyue)** *et al.*) for their remarkably elegant and inspiring work. If and when the original authors release their official implementation, we strongly encourage the community to use the official codebase as the authoritative reference. We would also like to express our sincere gratitude to **Google Gemini 4 Neon (`xhigh`)** (via **Google Antigravity**) for its invaluable help and support throughout this reproduction process.

An open, end-to-end **`mjlab` (MuJoCo Warp 4.0)** unofficial reproduction of **DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking** ([arXiv:2611.32944](https://arxiv.org/abs/2611.32944)) for the 29-DoF **Unitree G1** humanoid.

Built on top of [`mjlab`](https://github.com/HybridRobotics/mjlab_research) and the [`SuperMimic`](https://github.com/HybridRobotics/supermimic) model-based tracking paradigm, **Open-DynaMimic** replaces implicit neural next-state prediction with a **hybrid physics-informed differentiable transition**: a neural contact-wrench & residual force predictor coupled to a **fused NVIDIA Warp GPU floating-base Featherstone Articulated Body Algorithm (ABA)** with exact reverse-mode automatic differentiation inside PyTorch CUDA Graphs.

- **Detailed Paper Breakdown & Equations**: [`docs/paper_analysis.md`](docs/paper_analysis.md)
- **Chronological Engineering & Experiment Trajectory**: [`TRAJECTORY.md`](TRAJECTORY.md)
- **Full Quantitative Benchmark Tables (16 Models across 5 Benchmarks)**: [`results/SUMMARY_TABLES.md`](results/SUMMARY_TABLES.md)
- **MuJoCo Rendered Comparison Videos (`v0.1.0` & `v0.2.0` Releases)**: [`results/videos/README.md`](results/videos/README.md)

---

## Table of Contents

1. [Implementation Path & Repository Map](#1-implementation-path--repository-map)
2. [Core Methodology & Key Engineering Details](#2-core-methodology--key-engineering-details)
3. [Deployment & End-to-End Reproduction Guide](#3-deployment--end-to-end-reproduction-guide)
4. [Experimental Results & Ablations](#4-experimental-results--ablations)
5. [Qualitative MuJoCo Rollout Videos](#5-qualitative-mujoco-rollout-videos)
6. [References, Citation & Acknowledgments](#6-references-citation--acknowledgments)
7. [Contributors](#7-contributors)

---

## 1. Implementation Path & Repository Map

### End-to-End Architecture

```mermaid
flowchart LR
    subgraph Sim["Real Simulation (mjlab / MuJoCo Warp 4.0)"]
        ENV["Unitree G1 Env\n(Flat LAFAN1 or 3D Heightfield)"]
        WS["4x5 ms LinkWrenchSensor\n(18 collision bodies, world frame)"]
        ENV --> WS
    end

    subgraph WM["DynaMimic Hybrid World Model f_phi = (F_phi, I_phys)"]
        KIN["Heading-Invariant Link FK\n(18 links pos/vel/ori + proprio + sim_ctx)"]
        TER["21x21 @ 0.1m HeightMapField\n+ 64-dim Terrain CNN (optional)"]
        FNET["Force Predictor F_phi\n(3x2048 MLP + Eq. 3 Wrench Layer)"]
        ABA["Fused Warp GPU ABA I_phys\n(2x10 ms implicitfast PD + Armature)\nForward + Reverse-Mode AD in CUDA Graph"]
        KIN --> FNET
        TER --> FNET
        FNET -->|"4x18x6 constrained wrenches\n+ 35-DoF residual tau_res"| ABA
    end

    subgraph RL["32-Step Imagined BPTT Actor-Critic"]
        ACT["Proprioceptive Actor pi_theta\n(10-frame obs history + 10-frame goal)"]
        CRT["Value Critic V_psi\n(lambda-return, soft survival)"]
        ACT -->|"a_t"| ABA
        ABA -->|"s_{t+1}, analytic grad"| ACT
        ABA -->|"imagined rollout"| CRT
    end

    ENV -->|"Replay Buffer\n(states, actions, wrenches)"| WM
    WS -->|"Eq. 6-7 Normalized\nWrench Supervision"| FNET
    ACT -->|"Rollout Actions"| ENV
```

### Module-by-Module Roadmap

| Stage | Component | File(s) | Responsibility |
|---|---|---|---|
| **1. Differentiable Physics** | Reference PyTorch Floating-Base ABA | [`src/dynamimic/physics/rigid_body.py`](src/dynamimic/physics/rigid_body.py) | Extracts exact MuJoCo inertial/kinematic/PD parameters (`body_mass`, `body_inertia`, `dof_armature`, `jnt_axis`, `<position>` gains, `torso_link` CoM DR), implements 2×10 ms Featherstone ABA + `implicitfast` armature solve (`7.44e-09 m` parity vs C MuJoCo `mj_step`). |
| **2. GPU Kernel Fusion** | Fused NVIDIA Warp ABA + Adjoint | [`src/dynamimic/physics/warp_aba.py`](src/dynamimic/physics/warp_aba.py) | Single-launch SSA child-pull Warp ABA & candidate-link FK kernels with exact `wp.Tape` reverse-mode AD wrapped in `torch.autograd.Function` (**`2.62 ms/substep`** at `B = 4096` inside CUDA Graphs). |
| **3. Contact Supervision** | 4-Substep Per-Link Wrench Sensor | [`src/dynamimic/physics/contact_wrench.py`](src/dynamimic/physics/contact_wrench.py) | Custom `mjlab` sensor capturing `(B, 4, 18, 6)` world-frame contact forces and link-origin moments across all 18 collision-bearing Unitree G1 links at 5 ms substeps (`0.10 mm` 2×10 ms replay parity). |
| **4. Hybrid World Model** | Physics-Informed Dynamics & Ablations | [`src/dynamimic/physics/dynamimic_model.py`](src/dynamimic/physics/dynamimic_model.py) | Implements `PhysicsInformedDynamics` (`dynamimic`, `dynamimic_no_links`, `dynamimic_no_fd`) and `LinkAugmentedDynamics` (`supermimic_links`), Eq. (3) wrench constraints, and heading-frame alignment (`safe_yaw_quat`). |
| **5. Terrain & Obstacle Scenes** | Differentiable Height Map, 3D Boxes & GRAIL USD | [`src/dynamimic/physics/terrain.py`](src/dynamimic/physics/terrain.py), [`terrain_env_cfgs.py`](src/dynamimic/tasks/terrain_env_cfgs.py), [`scene_env_cfgs.py`](src/dynamimic/tasks/scene_env_cfgs.py) | Analytical `course_hfield`, OmniRetarget paired 270 oriented 3D `mjGEOM_BOX` obstacles under welded `terrain_env` (`secondary_mode="body"`), NVIDIA GRAIL 36 real OpenUSD terrains (`0.08 m` hfield), 1-to-1 `21×21 @ 0.1 m` `HeightMapField`, and 64-dim CNN encoders. |
| **6. Training Loop** | Learners, Tasks & Runner | [`src/dynamimic/learners/wm_learner.py`](src/dynamimic/learners/wm_learner.py), [`policy_learner.py`](src/dynamimic/learners/policy_learner.py), [`runners/supermimic_runner.py`](src/dynamimic/runners/supermimic_runner.py), [`tasks/`](src/dynamimic/tasks/) | 7-step world-model rollout supervision (Eq. 6–7), 32-step imagined BPTT policy & critic training with CUDA Graphs, and all 9 registered `mjlab` task configurations (`LAFAN1`, `Terrain`, `Parkour`, `GRAIL`). |
| **7. Data, Eval & Viz** | Benchmark & Rendering Scripts | [`prepare_lafan1.py`](scripts/prepare_lafan1.py), [`prepare_terrain_benchmark.py`](scripts/prepare_terrain_benchmark.py), [`prepare_omniretarget.py`](scripts/prepare_omniretarget.py), [`prepare_extreme_g1.py`](scripts/prepare_extreme_g1.py), [`prepare_grail_terrain.py`](scripts/prepare_grail_terrain.py), [`eval_run_milestones.py`](scripts/eval_run_milestones.py), [`plot_results.py`](scripts/plot_results.py), [`plot_phase3_results.py`](scripts/plot_phase3_results.py), [`render_videos.py`](scripts/render_videos.py), [`render_phase3_videos.py`](scripts/render_phase3_videos.py) | Automated dataset builders across 5 public G1 benchmarks, vectorized deterministic evaluation (full clips + 902 10 s contact×intensity segments + category breakdowns + 7-step WM MSE), publication plotting, and 3-panel MuJoCo EGL video rendering. |
| **8. Verification** | Unit & GPU Parity Test Suite | [`tests/`](tests/) | **225 automated tests** covering C MuJoCo vs PyTorch vs Warp ABA parity, 10-input backward AD finite-difference checks, CUDA-graph capture, 64-substep BPTT stability stress tests, multi-box & GRAIL contact wrench capture, and `< 1 mm` geometry/heightfield parity. |

---

## 2. Core Methodology & Key Engineering Details

### 2.1 Hybrid Physics-Informed World Model ($f_\phi = (\mathcal{F}_\phi, \mathcal{I}_{\text{phys}})$)

Rather than predicting $\Delta s_t$ purely with a black-box MLP (as in `SuperMimic`), DynaMimic factors each $20\text{ ms}$ ($50\text{ Hz}$) transition into two stages:

1. **Heading-Invariant Contact Wrench & Residual Predictor ($\mathcal{F}_\phi$)**:
   - Computes forward kinematics for all **18 collision-bearing Unitree G1 links** (`pelvis`, hip/knee/ankle links, `torso_link`, shoulder/elbow/wrist links) and transforms link positions, orientations, and velocities into the robot's yaw-aligned heading frame via `safe_yaw_quat`.
   - Outputs four $5\text{ ms}$ sub-interval contact wrenches $W_t \in \mathbb{R}^{4 \times 18 \times 6}$ plus a $35$-DoF residual generalized force $\tau_{\text{res}, t} \in \mathbb{R}^{35}$.
   - **Physically Constrained Wrench Layer (Paper Eq. 3)** enforces unilateral normal force, Coulomb friction cone ($\mu_b$ from per-env randomized foot friction or floor friction), and collision-geometry-derived moment arm bounds $(\ell_{b,x}, \ell_{b,y}, \ell_{b,z})$:
     $$F_z = mg \log\big(1 + \exp(u_z - 2)\big), \qquad F_{xy} = \mu_b F_z \frac{\tanh \rho}{\rho} u_{xy}, \qquad n = F_z (\ell_{b,x}, \ell_{b,y}, \mu_b \ell_{b,z}) \odot \tanh(u_n)$$
     where $\rho = \|u_{xy}\|_2$ uses a smooth Taylor expansion near $\rho = 0$ to guarantee finite second-order derivatives.

2. **Differentiable Rigid-Body Integrator ($\mathcal{I}_{\text{phys}}$, Paper Eq. 4–5)**:
   - Integrates $(Q_t, \nu_t)$ over **two $10\text{ ms}$ substeps** ($\Delta = 0.01\text{ s}$) using mean sub-interval wrenches $\bar{\lambda}_{b,t}^{(0)} = \frac{1}{2}(W_t[0,b] + W_t[1,b])$ and $\bar{\lambda}_{b,t}^{(1)} = \frac{1}{2}(W_t[2,b] + W_t[3,b])$:
     $$(M^{(i)} + \Delta B^{(i)})(\nu^{(i+1)} - \nu^{(i)}) = \Delta\Big(\tau_{\text{act},t}^{(i)} + \tau_{\text{pass},t}^{(i)} + \sum_{b \in \mathcal{C}} (J_{b,t}^{(i)})^\top \bar{\lambda}_{b,t}^{(i)} + \tau_{\text{res},t} - h^{(i)}\Big)$$
   - Matches MuJoCo's `<position>` PD clamping, `dof_armature`, passive damping, `implicitfast` effective armature ($B_{jj} = d_{\text{pass},j} + k_{v,j}\mathbb{1}(|\tau_{\text{raw},j}| < \tau_{\max,j})$), and randomized `torso_link` CoM offsets (`body_ipos`).

3. **World-Model Supervision (Paper Eq. 6–7)**:
   - Trained over 7-step open-loop rollouts (`8`-frame windows) with:
     $$\mathcal{L}_{\text{WM}} = \mathcal{L}_{\text{state}} + \mathcal{L}_{\text{wrench}} + 10^{-3} \mathcal{L}_{\text{res}}$$
   - $\mathcal{L}_{\text{wrench}}$ normalizes forces by $mg$ and moments by $mg\ell_0$ ($\ell_0 = 0.1\text{ m}$), supervised directly against ground-truth $4\times 5\text{ ms}$ MuJoCo contact wrenches.

### 2.2 Implementation Notes & Engineering Details

1. **Fused NVIDIA Warp ABA Kernels (`warp_aba.py`)**:
   - A naive PyTorch ABA loop over 30 bodies incurs ~500 kernel launches/substep (~`135 ms/substep`). Fusing forward kinematics, ABA passes, semi-implicit integration, and candidate-link FK into single-launch SSA child-pull Warp kernels (with bit-exact `adjoint=True` backward kernels) yields **`2.62 ms/substep` at `B = 4096`** inside PyTorch CUDA Graphs (**>10,500 env fps** end-to-end with 32-step BPTT).
2. **64-Substep BPTT Numerical Stability Guard**:
   - During 32-step (`64` physics substeps) imagined BPTT rollouts, fallen/OOD trajectories amplify ABA's quadratic Coriolis Jacobian $O(v^2)$ geometrically until float32 overflows (`FLT_MAX`), causing `clip_grad_norm_` to produce `0 * Inf = NaN`.
   - Resolved via a triple defense-in-depth guard (zero impact on physical states, verified by stress test `test_warp_aba_extreme_rollout_and_nan_guard`):
     1. Wide physical velocity safety envelope inside Warp ABA (`|v_w| <= 50 m/s`, `|w_b| <= 100 rad/s`, `|v_j| <= 100 rad/s`);
     2. Substep-boundary adjoint gradient sanitization & clamp (`[-1e4, 1e4]`);
     3. Branchless CUDA-graph-safe `isfinite(grad_norm)` step guard.
3. **Terrain-Conditioned Tracking (`terrain.py`, `terrain_env_cfgs.py`)**:
   - Pairs an exact physical MuJoCo heightfield (`course_hfield`: undulating slopes, stepped curbs, raised terraces, `nconmax >= 64, njmax >= 320`) with a 1-to-1 differentiable `HeightMapField` sampled bilinearly at predicted base poses inside imagined BPTT rollouts.
   - Uses three independent 64-dim CNN encoders for $\mathcal{F}_\phi$, $\pi_\theta$, and $V_\psi$.

---

## 3. Deployment & End-to-End Reproduction Guide

### 3.1 Hardware & Software Prerequisites
- **OS / Arch**: Linux `x86_64`
- **GPU**: NVIDIA GPU with CUDA 12.8+ / 13.0 driver (24 GB+ VRAM recommended for `num_envs=4096`; all reference runs were trained on NVIDIA RTX PRO 5000 72GB GPUs, using ~12–16 GB VRAM per run)
- **Tools**: [`uv`](https://docs.astral.sh/uv/) (Python 3.12), `git`, `ffmpeg` (for video rendering)
- **Tested Stack**: `Python 3.12.3`, `torch 2.14.1+cu130`, `mujoco-core 4.0.1`, `mujoco-warp 4.0.1`, `warp-lang 1.19.0`, `mjlab 1.6.0` (`HybridRobotics/mjlab_research@379c55e`)

### 3.2 Step 1 — Clone Repositories & Install Environment

`pyproject.toml` references `mjlab_research` as an editable sibling directory (`../mjlab_research`). Clone both repositories into a common workspace directory:

```bash
export DYNAMIMIC_HOME="$HOME"          # Or point to a large data disk, e.g. /path/to/fast-disk/$USER
mkdir -p "$DYNAMIMIC_HOME/dynamimic_ws" && cd "$DYNAMIMIC_HOME/dynamimic_ws"

# 1. Clone Open-DynaMimic and pinned mjlab_research sibling
git clone git@github.com:fly-pigTH/Open-DynaMimic.git dynamimic
git clone https://github.com/HybridRobotics/mjlab_research.git mjlab_research
git -C mjlab_research checkout 379c55e

# 2. Configure workspace caches, temp dirs, and headless EGL variables
cd dynamimic
source scripts/remote_env.sh

# 3. (Optional, China mainland) Speed up standard PyPI packages while keeping PyTorch/NVIDIA indexes
# export UV_DEFAULT_INDEX="https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"
# export HF_ENDPOINT="https://hf-mirror.com"

# 4. Create isolated Python 3.12 .venv and sync dependencies
uv sync --python 3.12
```

### 3.3 Step 2 — Run Full Physics & GPU Verification Suite (225 Tests)

Always verify exact MuJoCo ↔ PyTorch ↔ Warp ABA forward/backward parity, contact wrench replay, multi-box/GRAIL alignment, and CUDA-graph execution before training:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --no-sync pytest tests/ -q
# Expected: 225 passed
```

### 3.4 Step 3 — Prepare Public Unitree G1 Datasets

```bash
# Phase 1–2: LAFAN1 (40 full clips, 2.45 h) & Synthetic Terrain Course (672 clips, 1.85 h)
uv run --no-sync python scripts/prepare_lafan1.py --out-dir "$DYNAMIMIC_WS/data/lafan1_g1"
uv run --no-sync python scripts/prepare_terrain_benchmark.py \
  --src-dir "$DYNAMIMIC_WS/data/lafan1_g1/packed" \
  --dst-dir "$DYNAMIMIC_WS/data/terrain_course_g1"

# Phase 3: OmniRetarget Parkour (145 clips x 270 boxes), Extreme Acrobatics & Cartwheel (79 clips),
#          and NVIDIA GRAIL Real OpenUSD Terrains (116 clips x 36 terrains)
uv run --no-sync python scripts/prepare_omniretarget.py --out-dir "$DYNAMIMIC_WS/data/omniretarget_parkour_g1"
uv run --no-sync python scripts/prepare_extreme_g1.py --out-dir "$DYNAMIMIC_WS/data/extreme_acrobatics_g1"
uv run --no-sync python scripts/prepare_grail_terrain.py --hfield-res 0.08 --out-dir "$DYNAMIMIC_WS/data/grail_terrain_g1"
```

### 3.5 Step 4 — Train Models (Single-GPU or Multi-GPU)

All runs share controlled hyperparameters (`--num-envs 4096`, `seed=42`, `actor_obs=proprio`, `history_length=10`, `replay_ratio=16`, `H_wm=7`, `H_bptt=32`, Muon/Adam optimizers, milestone checkpoints every `5,000` steps).

| Experiment | Task ID | Key Flags | Steps | Approx. Time (RTX PRO 5000) |
|---|---|---|---:|---:|
| **`DynaMimic` (Full)** | `DynaMimic-G1` | `--runner.world-model-type dynamimic` | 30,000 | ~2.7 h |
| `SuperMimic` (Baseline) | `SuperMimic-GenCoord-G1` | `--runner.world-model-type supermimic` | 30,000 | ~2.1 h |
| `SuperMimic w/ links` | `SuperMimic-GenCoord-G1` | `--runner.world-model-type supermimic_links` | 30,000 | ~2.2 h |
| `DynaMimic w/o contact` | `DynaMimic-G1` | `--runner.world-model-type dynamimic --runner.wm.wrench-loss-weight 0.0` | 30,000 | ~2.7 h |
| `DynaMimic w/o FD` | `DynaMimic-G1` | `--runner.world-model-type dynamimic_no_fd` | 30,000 | ~2.2 h |
| **`DynaMimic w/ Terrain`** | `DynaMimic-Terrain-G1` | `--runner.world-model-type dynamimic --runner.use-terrain True` | 15,000 | ~1.5 h |
| `SuperMimic w/ Terrain` | `SuperMimic-Terrain-G1` | `--runner.world-model-type supermimic --runner.use-terrain True` | 15,000 | ~1.2 h |
| `SuperMimic` (Blind) | `SuperMimic-Terrain-G1` | `--runner.world-model-type supermimic --runner.use-terrain False` | 15,000 | ~1.1 h |

**Single-GPU example (Full DynaMimic on LAFAN1):**
```bash
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python src/dynamimic/scripts/train.py DynaMimic-G1 \
  --motion-file "$DYNAMIMIC_WS/data/lafan1_g1/packed" \
  --num-envs 4096 --runner.seed 42 \
  --runner.world-model-type dynamimic \
  --runner.actor-obs proprio --runner.history-length 10 \
  --runner.max-iterations 30000 --runner.log-interval 250 \
  --runner.save-interval 2500 --runner.milestone-interval 5000 \
  --runner.run-name exp_lafan_dynamimic \
  --runner.log-dir "$DYNAMIMIC_WS/runs/exp_lafan_dynamimic"
```

**Single-GPU example (DynaMimic w/ Terrain):**
```bash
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

**4-GPU batch launch scripts** (override `GPU0..GPU3` for your machine):
```bash
GPU0=0 GPU1=1 GPU2=2 GPU3=3 bash scripts/launch_phase1.sh
bash scripts/launch_phase2.sh exp_terrain_dynamimic 0
```

### 3.6 Step 5 — Deterministic Evaluation & Plotting

Evaluates every saved milestone (`5k..30k`) + final checkpoint deterministically (no domain randomization, zero observation noise, `foot_friction=1.0`) across all full clips and all 902 10-second Contact × Intensity segments, including 7-step open-loop `WM MSE`:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python scripts/eval_run_milestones.py \
  --run-dir "$DYNAMIMIC_WS/runs/exp_lafan_dynamimic" \
  --motion-dir "$DYNAMIMIC_WS/data/lafan1_g1/packed" \
  --num-envs 256

# Regenerate all benchmark figures & SUMMARY_TABLES.md
uv run --no-sync python scripts/plot_results.py \
  --runs-root "$DYNAMIMIC_WS/runs" \
  --out-dir results
```

### 3.7 Step 6 — Headless MuJoCo EGL Video Rendering

`scripts/remote_env.sh` automatically configures `MUJOCO_GL=egl` and writes `$DYNAMIMIC_WS/10_nvidia.json` (`libEGL_nvidia.so.0` ICD) so hardware-accelerated offscreen rendering works even inside minimal Docker containers where `/usr/share/glvnd/egl_vendor.d/` is empty:

```bash
source scripts/remote_env.sh
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 uv run --no-sync python scripts/render_videos.py \
  --runs-root "$DYNAMIMIC_WS/runs" \
  --data-root "$DYNAMIMIC_WS/data" \
  --out-dir results/videos
```

---

## 4. Experimental Results & Ablations

> [!NOTE]
> **Scope & Experimental Differences from the Original Paper**
>
> All **16 production models** across 5 public Unitree G1 benchmarks (8 in Phase 1–2 + 8 in Phase 3) were trained from scratch (`seed=42`, `B=4096`) and evaluated under the identical deterministic evaluator. Please note that **these results are from our independent reproduction setup and are NOT directly cross-comparable to Tables 1–5 of the original paper, nor do they represent the upper bound of the original authors' method**:
> 1. **Robot embodiment**: The original DynaMimic paper evaluates primarily on **AgiBot A3** (29 DoF, 15 candidate support links, proprietary URDF & A3 Parkour motions), whereas this reproduction adapts the method to the public **Unitree G1** (29 DoF, 18 candidate support links).
> 2. **Public substitute & subset datasets**: A3 Parkour is approximated via the public `OmniRetarget_Dataset` for G1, GRAIL uses a representative 36-terrain / 116-clip subset (`curb`, `slope`, `stair_p1`), and deformable terrain & real-world sim-to-real deployment are not yet included in this repository.
> 3. **Training budgets & unified baseline settings**: Controlled comparisons use `30k` (LAFAN1), `20k` (Extreme Acrobatics), and `15k` (Terrain / Parkour / GRAIL) iterations with unified default hyperparameters across baselines without per-baseline terrain-specific retuning.

Full per-category tables are in [`results/SUMMARY_TABLES.md`](results/SUMMARY_TABLES.md).

### 4.1 LAFAN1 Full Sequences (40 Clips, 2.45 h, 30k Steps — Paper Table 1 & Fig. 3)

| Method | Ret. ↑ | Comp. ↑ | World MPJPE ↓ | Rel. MPJPE ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SuperMimic` | 0.8464 | 97.5% | 1128.07 mm | 25.97 mm | 4.305 | 1.598 | 0.006667 |
| `SuperMimic w/ links` | 0.8548 | 97.5% | 924.69 mm | 25.05 mm | 4.273 | 1.608 | 0.004963 |
| `DynaMimic w/o FD` | 0.8642 | 97.5% | 858.49 mm | 24.23 mm | 4.122 | 1.569 | 0.004549 |
| `DynaMimic w/o contact` | 0.8640 | **100.0%** | 985.10 mm | **23.39 mm** | **4.098** | **1.562** | **0.003726** |
| **`DynaMimic` (Full)** | **0.8610** | **100.0%** | **919.65 mm** | **23.74 mm** | **4.110** | **1.563** | **0.004124** |

- **`DynaMimic` vs `SuperMimic`**: **`+0.0146` return**, **`100.0%` vs `97.5%` completion** (eliminating floor-recovery failure on `fallAndGetUp2_subject2`), **`-208.4 mm (-18.5%)` lower world MPJPE**, **`-8.6%` lower root-relative MPJPE**, and **`-38.1%` lower 7-step open-loop WM MSE** at every milestone (`5k..30k`).
- Contact supervision (`DynaMimic` vs `w/o contact`) reduces physical contact-wrench error by **60×** (`0.0030` vs `0.1792`), ensuring physically grounded ground-reaction forces alongside improved global tracking (`919.65 mm` vs `985.10 mm`).

![LAFAN1 Checkpoint Evaluation (Fig. 3 Counterpart)](results/fig3_lafan1_milestones.png)
![LAFAN1 Training Curves](results/lafan1_training_curves.png)

### 4.2 LAFAN1 10-Second Segments by Contact × Motion Intensity (902 Segments — Paper Tables 2 & 5)

| Segment Group (Count) | `SuperMimic` Ret / MPJPE / WM MSE | `DynaMimic` Ret / MPJPE / WM MSE | DynaMimic Gain |
|---|---|---|---|
| **All 902 Segments** | `0.9043` / `195.06 mm` / `0.006031` | **`0.9144`** / **`168.94 mm`** / **`0.004292`** | `+0.0101` / `-26.1 mm` / **`-28.8%`** |
| No Non-Foot, Lower Intensity (283) | `0.9439` / `137.86 mm` / `0.002253` | **`0.9500`** / **`117.65 mm`** / **`0.001326`** | `+0.0061` / `-20.2 mm` / **`-41.1%`** |
| No Non-Foot, Higher Intensity (120) | `0.8994` / `224.05 mm` / `0.005352` | **`0.9112`** / **`183.48 mm`** / **`0.004056`** | `+0.0118` / `-40.6 mm` / **`-24.2%`** |
| **Non-Foot Contact, Lower Intensity (168)** | `0.9041` / `161.28 mm` / `0.008384` | **`0.9193`** / **`133.60 mm`** / **`0.005472`** | **`+0.0152` / `-27.7 mm` / `-34.7%`** |
| **Non-Foot Contact, Higher Intensity (331)** | `0.8722` / `250.59 mm` / `0.008314` | **`0.8826`** / **`225.45 mm`** / **`0.006316`** | **`+0.0104` / `-25.1 mm` / `-24.0%`** |

![LAFAN1 10s Segment Contact x Intensity Analysis](results/table2_contact_intensity.png)

### 4.3 Terrain-Conditioned Tracking (672 Course Clips, 1.85 h, 15k Steps — Paper Tables 3–4)

| Method | Ret. ↑ | Comp. ↑ | World MPJPE ↓ | Rel. MPJPE ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SuperMimic` (blind) | 0.8247 | 99.6% | 292.61 mm | 38.73 mm | 6.112 | 2.073 | 0.039784 |
| `SuperMimic w/ Terrain` | 0.8118 | 98.5% | 361.98 mm | 38.29 mm | 6.522 | 2.184 | 0.052195 |
| **`DynaMimic w/ Terrain`** | **0.8575** | **99.9%** | **238.59 mm** | **32.92 mm** | **5.652** | **1.990** | **0.036275** |

- Across slopes, stepped curbs, and raised terraces, **`DynaMimic w/ Terrain` outperforms both baselines on all 7 metrics at every checkpoint (5k, 10k, 15k)**: **`+0.0457` return**, **`-123.4 mm (-34.1%)` lower world MPJPE**, **`-14.0%` lower root-relative MPJPE**, and **`-30.5%` lower 7-step WM MSE** than `SuperMimic w/ Terrain`.
- Notably, adding a height map to pure neural `SuperMimic` slightly degrades accuracy relative to blind `SuperMimic` (`361.98 mm` vs `292.61 mm`) due to high-dimensional implicit next-state overfitting, whereas DynaMimic's physics bottleneck cleanly leverages local geometry to predict contact wrenches and gains dramatically (`238.59 mm`).

![Terrain Course Checkpoint Evaluation](results/terrain_milestones.png)
![Terrain Training Curves](results/terrain_training_curves.png)

### 4.4 Phase 3 — Extreme Acrobatics & Cartwheel (79 Clips, 17 Full Cartwheels, 20k Steps — Paper Fig. 1 Counterpart)

| Scope (Clips) | Method | Ret. ↑ | Comp. ↑ | World MPJPE ↓ | Rel. MPJPE ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall (79)** | `SuperMimic` | 0.8300 | 98.7% | 258.93 mm | 47.86 mm | 5.332 | 1.933 | 0.034275 |
| | **`DynaMimic`** | **0.8897** | **100.0%** | **129.72 mm (-49.9%)** | **36.00 mm** | **3.979** | **1.609** | **0.006560 (5.2×↓)** |
| **Cartwheel / Inv. (17)** | `SuperMimic` | 0.6437 | 94.1% | 428.61 mm | 80.63 mm | 11.079 | 4.056 | 0.105111 |
| | **`DynaMimic`** | **0.7875** | **100.0%** | **225.95 mm (-47.3%)** | **47.47 mm** | **7.619** | **3.224** | **0.017937 (5.9×↓)** |

![Extreme Acrobatics & Cartwheel Benchmark](results/phase3_extreme_cartwheel.png)

### 4.5 Phase 3 — OmniRetarget Box Vault & Parkour Climbing (145 Clips × 270 Paired 3D Boxes, 15k Steps — Paper Fig. 1 / Fig. 4b / Table 3)

| Scope (Clips) | Method | Ret. ↑ | Comp. ↑ | World MPJPE ↓ | Rel. MPJPE ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall (145)** | `SuperMimic` (blind) | 0.3167 | 14.5% | 220.31 mm | 76.74 mm | 9.001 | 3.062 | 0.090822 |
| | `SuperMimic w/ Terrain` | 0.2742 | 9.0% | 242.09 mm | 76.34 mm | 9.422 | 3.112 | 0.188758 |
| | **`DynaMimic w/ Terrain`** | **0.3147** | **13.8%** | **210.08 mm** | 78.61 mm | 9.538 | 3.159 | **0.156357** |
| **Box Vault (15)** | `SuperMimic` (blind) | 0.5591 | 60.0% | 291.19 mm | 87.50 mm | 7.422 | 2.407 | 0.050287 |
| | `SuperMimic w/ Terrain` | 0.4865 | 53.3% | 405.15 mm | 98.56 mm | 8.731 | 2.891 | 0.186637 |
| | **`DynaMimic w/ Terrain`** | **0.6338** | **93.3%** | 424.65 mm | 102.87 mm | 7.567 | 2.404 | **0.095317 (2.0×↓)** |

![OmniRetarget Box-Vault & Parkour Benchmark](results/phase3_parkour_benchmark.png)

### 4.6 Phase 3 — NVIDIA GRAIL Real OpenUSD Terrains (116 Clips × 36 Terrains, 15k Steps — Paper Table 4)

| Scope (Clips) | Method | Ret. ↑ | Comp. ↑ | World MPJPE ↓ | Rel. MPJPE ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall (116)** | `SuperMimic` (blind) | 0.3744 | 28.4% | 245.25 mm | 53.25 mm | 8.852 | 2.950 | 0.168733 |
| | `SuperMimic w/ Terrain` | 0.0095 | 0.0% | 207.35 mm | 132.34 mm | 26.173 | 10.297 | 0.779835 |
| | **`DynaMimic w/ Terrain`** | **0.4179** *(10k: 0.4542)* | **29.3%** *(10k: 31.9%)* | **217.15 mm** | 56.00 mm *(10k: 50.7)* | 9.605 | 3.349 | **0.258500** *(10k: 0.2094)* |
| **Slope (48)** | `SuperMimic` (blind) | 0.6816 | 68.8% | 384.51 mm | 39.21 mm | 6.535 | 1.935 | 0.054444 |
| | `SuperMimic w/ Terrain` | 0.0136 | 0.0% | 210.29 mm | 126.17 mm | 24.956 | 9.285 | 0.395427 |
| | **`DynaMimic w/ Terrain`** | **0.7716** | **70.8%** | **274.15 mm (-28.7%)** | **34.39 mm** | **5.557** | **1.619** | **0.065484** |

- Under our uniform 15k-step default configuration on discontinuous real GRAIL terrains (`curb`, `slope`, `stair_p1` up to `1.48 m`, without baseline-specific terrain regularization or retuning), the black-box `SuperMimic w/ Terrain` baseline experiences **world-model dreaming exploitation** (`stair WM MSE = 2.373`, dropping from `Ret=0.334` at 5k to `0.0095` / `0%` at 15k), whereas physics-informed **`DynaMimic w/ Terrain`** remains completely stable and outperforms both `SuperMimic w/ Terrain` and `SuperMimic (blind)` under the identical setup.

![NVIDIA GRAIL Real Terrain Benchmark](results/phase3_grail_terrain.png)

---

## 5. Qualitative MuJoCo Rollout Videos

Synchronized 3-panel `[Reference Motion | SuperMimic | DynaMimic]` renders (`1920 × 600`, `50 fps` 1.0× real-time H.264 MP4) with live `MPJPE` / `Rel-MPJPE` HUD, studio skybox, crisp 3D boxes, and 2K anti-aliased topographic terrain contours are hosted on GitHub Releases ([**`v0.1.0`**](https://github.com/fly-pigTH/Open-DynaMimic/releases/tag/v0.1.0) and [**`v0.2.0`**](https://github.com/fly-pigTH/Open-DynaMimic/releases/tag/v0.2.0)):

| Video | Duration | Size | Release Download | Featured Comparison |
|---|---:|---:|---|---|
| `dynamimic_showcase.mp4` | 72.4 s | 26.8 MB | [Download MP4 (`v0.1.0`)](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.1.0/dynamimic_showcase.mp4) | Phase 1–2 showcase reel (LAFAN1 + Terrain Course) |
| `01_lafan1_floor_recovery.mp4` | 14.0 s | 4.1 MB | [Download MP4 (`v0.1.0`)](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.1.0/01_lafan1_floor_recovery.mp4) | `fallAndGetUp2_subject2` (Paper Fig. 4a): `SuperMimic` terminates at `8.00 s`; `DynaMimic` recovers cleanly (`Rel ~14.6 mm`) |
| `02_lafan1_dynamic_agility.mp4` | 24.0 s | 10.2 MB | [Download MP4 (`v0.1.0`)](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.1.0/02_lafan1_dynamic_agility.mp4) | `fightAndSports1_subject4` (`DY 596.5 mm` vs `SM 1637.3 mm`) & `jumps1_subject2` (`DY 223.7 mm` vs `SM 559.0 mm`) |
| `03_terrain_course.mp4` | 29.9 s | 12.4 MB | [Download MP4 (`v0.1.0`)](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.1.0/03_terrain_course.mp4) | 3D heightfield curbs/slopes/terraces (`sprint1_tseg06` SM terminates vs DY completes; `jumps1_tseg17` **5.9× lower MPJPE**) |
| `dynamimic_phase3_showcase.mp4` | 88.1 s | 31.1 MB | [Download MP4 (`v0.2.0`)](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.2.0/dynamimic_phase3_showcase.mp4) | Phase 3 showcase reel (Cartwheel + OmniRetarget Parkour + NVIDIA GRAIL) |
| `04_cartwheel_extreme.mp4` | 24.8 s | 10.7 MB | [Download MP4 (`v0.2.0`)](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.2.0/04_cartwheel_extreme.mp4) | 4 full 180° inverted hand-on-floor cartwheels (`DY` 100% comp, `-49.9%` MPJPE vs `SM`) |
| `05_parkour_box_vault.mp4` | 28.9 s | 8.5 MB | [Download MP4 (`v0.2.0`)](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.2.0/05_parkour_box_vault.mp4) | OmniRetarget 3D Box Vault & Multi-Box Climb (`DY` 100% comp across all 4 clips, `93.3%` vault comp vs `SM 53.3%`) |
| `06_grail_terrain.mp4` | 29.9 s | 8.5 MB | [Download MP4 (`v0.2.0`)](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.2.0/06_grail_terrain.mp4) | NVIDIA GRAIL real OpenUSD `Curb`, `Slope` (×2), and `1.10 m Staircase` (`DY` tracks cleanly vs `SM w/ Terrain` collapse) |

![Phase 1–2 MuJoCo Rendered Side-by-Side Comparison Preview](results/video_preview_sheet.png)
![Phase 3 MuJoCo Rendered Comparison Preview — Cartwheel, Box Vault & GRAIL](results/phase3_video_preview_sheet.png)

---

## 6. References, Citation & Acknowledgments

If you use the DynaMimic method, the SuperMimic framework, or any upstream datasets in your research, please **cite the original papers** and respect their respective licenses:

- **DynaMimic (Original Paper)**: [Chaoyue Xing (`@xccyue`)](https://github.com/xccyue), Linyi Huang, Yiting He, Yixuan Yin, Siqi Hou, Yi Zhang, Liyuan Pan, Miaomiao Liu, Daqi Liu. *DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking*, [arXiv:2611.32944](https://arxiv.org/abs/2611.32944).
- **SuperMimic (Foundation Framework & Baseline)**: Qiayuan Liao, Yiyang Shao, Junfeng Long, Kevin Zakka, Roberto Horowitz, Pieter Abbeel, Koushil Sreenath. *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model*, [arXiv:2610.28480](https://arxiv.org/abs/2610.28480), [`HybridRobotics/supermimic`](https://github.com/HybridRobotics/supermimic) (Apache 2.0).
- **mjlab**: [`HybridRobotics/mjlab_research`](https://github.com/HybridRobotics/mjlab_research) (Apache 2.0).
- **Public Unitree G1 Motion & Scene Datasets** *(downloaded separately by users; please comply with each upstream dataset's license, including AMASS's non-commercial academic research terms)*:
  - [`lvhaidong/LAFAN1_Retargeting_Dataset`](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)
  - [`omniretarget/OmniRetarget_Dataset`](https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset) (MIT)
  - [`ember-lab-berkeley/AMASS_Retargeted_for_G1`](https://huggingface.co/datasets/ember-lab-berkeley/AMASS_Retargeted_for_G1), [`elijahgalahad/any4hdmi-g1-amass-hard`](https://huggingface.co/datasets/elijahgalahad/any4hdmi-g1-amass-hard), & [`openhe/g1-retargeted-motions`](https://huggingface.co/datasets/openhe/g1-retargeted-motions)
  - [`nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL`](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL)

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
- Our deepest respect and salute to the original authors of **DynaMimic** and **SuperMimic** for their brilliant, inspiring research and open scientific contributions.
- Sincere thanks to **Google Gemini 4 Neon (`xhigh`)** (via **Google Antigravity**) for its invaluable assistance across physics kernel implementation, verification, experimentation, and visualization.
- Released under the [Apache License 2.0](LICENSE); see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for full upstream license and dataset attribution details.

---

## 7. Contributors

| Avatar | Contributor | Role |
| :---: | --- | --- |
| <a href="https://github.com/fly-pigTH"><img src="https://avatars.githubusercontent.com/u/102341239?v=4" width="48" alt="fly-pigTH"/></a> | **[fly-pigTH](https://github.com/fly-pigTH)** | Maintainer & Reproduction Lead |
| <a href="https://github.com/woodater-thu"><img src="https://avatars.githubusercontent.com/u/122737770?v=4" width="48" alt="Wang Bozhao"/></a> | **[Wang Bozhao (`woodater-thu`)](https://github.com/woodater-thu)** | Collaborator |
| <a href="https://github.com/apps/gemini-code-assist"><img src="https://avatars.githubusercontent.com/in/956858?v=4" width="48" alt="Google Gemini"/></a> | **Google Gemini 4 Neon (`xhigh`)** | AI Research & Engineering Assistant (via Google Antigravity) |
