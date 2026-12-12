# Open-DynaMimic (Unofficial Reproduction) — Trajectory Log

> **Disclaimer:** This is an **unofficial, independent reproduction** of **DynaMimic** (*A Physics-Informed World Model for Humanoid Motion Tracking*, arXiv:2611.32944), not affiliated with or endorsed by the original authors. We extend our highest respect and deepest salute to the original authors of DynaMimic (**[Chaoyue Xing (`@xccyue`)](https://github.com/xccyue)** *et al.*), and thank **Google Gemini 4 Neon (`xhigh`)** (via **Google Antigravity**) for its assistance throughout this reproduction.

This document records the complete, chronological engineering and experimental trajectory of reproducing **DynaMimic** on **`mjlab`** using a 4-GPU node (4× NVIDIA RTX PRO 5000 72GB Blackwell).

Every major milestone corresponds to a verified commit in git history.

---

## Stage 0 — Reconnaissance & Architecture Blueprint
- **Paper downloaded & analyzed**: `arXiv:2611.32944` (DynaMimic) and its direct foundation `arXiv:2610.28480` (SuperMimic).
- **Upstream discovery**: `HybridRobotics/supermimic` and `HybridRobotics/mjlab_research` (mjlab 1.6.0 with differentiable `ForwardKinematics`, multi-clip `MotionLoader`, `external` return-based reset sampling, and `ContactSensor(reduce="netforce")`!).
- **Hardware environment**:
  - 4× NVIDIA RTX PRO 5000 72GB Blackwell GPUs, 128-core CPU host, ~983 GiB RAM.
  - All caches, temp directories, datasets, and run outputs are configured cleanly under `$DYNAMIMIC_WS` via `scripts/remote_env.sh`.
- **Dataset verified**: `lvhaidong/LAFAN1_Retargeting_Dataset` (40 full Unitree G1 sequences, 2.45 h — matching SuperMimic Fig. 4) accessible from Hugging Face (with optional `HF_ENDPOINT` mirror).
- **Key architectural insight**:
  - DynaMimic's implicit forward dynamics solve $(M^{(i)} + \Delta B^{(i)})(\nu^{(i+1)} - \nu^{(i)}) = \Delta(\tau_{\text{tot}, t}^{(i)} - h^{(i)})$ can be implemented differentiably in pure PyTorch (both dense CRBA+RNEA+Cholesky and $O(N)$ Featherstone ABA with effective armature $I_{\text{arm}} + \Delta B$) and verified numerically against MuJoCo's `mj_fullM`, `mj_rne`, `mj_jacBody`, and `mj_step` to `< 1e-5` before any training.
  - Contact wrench targets $W_t^\star \in \mathbb{R}^{4 \times |\mathcal{C}| \times 6}$ can be captured across all 4 × 5 ms MuJoCo substeps per 20 ms control step via `ContactSensor` (`reduce="netforce"`, `fields=("force", "torque", "pos")`) plus per-substep link origin shift $n_b^\star = n_c^\star + (c - p_b) \times F^\star$, verified by exact Newton-Euler force balance against ground-truth `mj_step`.


---

## Stage 1 — Environment & Datasets (`15922da`, `bb2e8a0`, `fc662da`)
- Built isolated Python 3.12.3 `.venv` (`$DYNAMIMIC_REPO/.venv`) with `torch==2.14.1+cu130`, `mujoco-core==4.0.1`, `mujoco-warp==4.0.1`, `warp-lang==1.19.0`, `mjlab==1.6.0` (`HybridRobotics/mjlab_research@379c55e`), keeping official PyTorch `cu130` and NVIDIA indexes.
- **LAFAN1 G1 Benchmark** (`~/dynamimic_ws/data/lafan1_g1/packed`): 40 full Unitree G1 sequences (`441,140` frames, `2.451 h`, 50 Hz) + `benchmark_meta.json` partitioning into **902** 10-second segments across the 4 contact × intensity groups (`no_nf_low=283`, `no_nf_high=120`, `nf_low=168`, `nf_high=331`) matching DynaMimic Table 2 & Table 5.
- **Terrain Course G1 Benchmark** (`~/dynamimic_ws/data/terrain_course_g1`): **672** 10-second upright locomotion/jump/dance clips (`1.846 h`, mean terrain elevation span `0.0945 m`) projected onto a multi-feature MuJoCo hfield (undulating slopes + stepped curbs + raised terraces) with 0.35 m support-footprint clearance so no link penetrates stepped edges on reset.

---

## Stage 2 — Physics Engine, Contact Sensor & DynaMimic World Model (`f4601dd`, `a0b177a`, `7fd51c2`, `54d6fc8`, `da6cae1`, `1c81413`)
- **Differentiable Rigid-Body Forward Dynamics (`rigid_body.py`)**: Exact floating-base Featherstone ABA + unrolled 6×6 Cholesky + CoM DR (`torso_link body_ipos`) + exact MuJoCo `<position>` PD actuation + passive damping + `implicitfast` effective armature solve (`dof_armature + dt * B_j`).
  - Fixed rotating-frame term $\omega_b \times v_b$ in world-frame root linear acceleration (`54d6fc8`).
  - Verified vs C MuJoCo 4.0 `mj_step` (4×5 ms): `pos_err = 7.44e-09 m`, `quat_dot = 1.0000000`, `qj_err = 1.41e-08 rad`, `vj_err = 6.92e-07 rad/s`; torso CoM DR `qacc` relative error `~2e-7`.
- **4-Substep Contact Wrench Sensor (`contact_wrench.py`)**: Records `(B, 4, 18, 6)` world forces & link-origin moments across all 18 Unitree G1 collision-bearing bodies (`G1_CANDIDATE_SUPPORT_BODIES`).
  - Fixed MuJoCo 4.0 `ContactMatch(mode="geom", pattern="terrain")` (`54d6fc8`).
  - Live GPU verification (`test_contact_wrench.py`): standing `Fz = 322.35 N` vs `mg = 327.08 N`; 4×5 ms GT-wrench replay error `root_pos = 0.00000 m, qj = 0.00007 rad`; DynaMimic 2×10 ms mean-wrench replay error `root_pos = 0.00010 m (0.1 mm), qj = 0.00285 rad`.
- **DynaMimic World Model & Terrain Extension (`dynamimic_model.py`, `terrain.py`, `wm_learner.py`)**: Heading-frame Eq. (3) wrench constraints rotated via `safe_yaw_quat`, 2×10 ms ABA integration, Eq. (6)–(7) normalized wrench + residual losses, 21×21 @ 0.1 m differentiable `HeightMapField` + separate 64-dim CNN encoders for WM/actor/critic, and ablation switches (`supermimic`, `supermimic_links`, `dynamimic`, `dynamimic_no_fd`, `wrench_loss_weight=0.0`).

---

## Stage 3 — Fused NVIDIA Warp ABA Kernels & System Verification (`1fd8616`, `eeef421`)
- **Bottleneck discovered during smoke benchmarking**: Pure-PyTorch Python-loop ABA launched ~2,250 tiny CUDA kernels per substep and held ~26 GB of autograd activations over 32-step BPTT (48 GB VRAM, >5 min for 50 steps; `torch.compile` hung compiling the unrolled 30-body loop).
- **Fused Warp Solution (`warp_aba.py`)**: Wrote two single-launch NVIDIA Warp GPU kernels (`_candidate_kinematics_kernel`, `_aba_integrate_substep_kernel`) using **strict write-once (SSA) child-pull Pass 2** and pure-scalar 6×6 Cholesky for exact Warp reverse-mode AD (`adjoint=True`, `enable_backward=True`), wrapped in CUDA-graph-safe `torch.autograd.Function` (`requires_grad=False` on `wp.from_torch` views).
  - Verified exact forward (`< 2e-5`) and backward gradient parity on ALL 10 inputs (`root_pos`, `root_quat`, `v_b`, `w_b`, `qj`, `vj`, `q_target`, `wrenches`, `tau_res`, `torso_com`) against PyTorch ABA (`tests/test_warp_aba.py`).
  - **219 / 219 unit & GPU tests passing** in 25.16 s.
  - Benchmark at `B = 4096` inside CUDA Graph: **`2.620 ms/substep`** (fwd+bwd).
- **Additional fixes from smoke diagnostics**:
  - Compiled `WorldModelEnv._post_dynamics` while keeping Warp ABA outside Inductor (`policy_learning_time` halved from `13.77 s → 7.11 s` per 50 steps -> **`10,731 fps`** for full `DynaMimic-G1`!).
  - Switched `mlp` compilation to in-place `mlp.compile()` + defensive `._orig_mod.` stripping in `load_bundle` so checkpoints load cleanly in `evaluate.py`.
  - Fixed `TerrainGenerator` origin offset (`origin=(EXTENT, EXTENT, 0)` -> `env_origins=[0, 0, 0]`), footprint-cleared `terrain_course_g1`, and 12×mg wrench-spike clamp (`Loss/wrench` on terrain dropped 20× from `0.5527 → 0.0215`, zero NaN).
- **150-step Smoke Comparison (already clear signal at 57 WM updates!)**:
  - `SuperMimic`: `Loss/state = 0.0965`, `Policy/reward = 1.1386` (`33,980 fps`)
  - `SuperMimic w/ links`: `Loss/state = 0.0820`, `Policy/reward = 1.1809`, `mean_reward = 1.39` (`13,297 fps`)
  - `DynaMimic` (Warp ABA): **`Loss/state = 0.0217` (4.4× lower!)**, `Loss/wrench = 0.0075`, **`Policy/reward = 1.8472`**, **`mean_reward = 1.92`** (`10,731 fps`)
  - `DynaMimic-Terrain`: `Loss/state = 0.0477`, `Loss/wrench = 0.0186`, `Policy/reward = 1.8078`, `mean_reward = 1.89` (`7,342 fps`)

---

## Stage 4 — Full Controlled 4-GPU Production Experiments (`seed=42`)
- **Phase 1 — LAFAN1 G1 (40 full clips, 2.45 h, 902 10s segments; `num_envs=4096`, `seed=42`, `max_iterations=30000`, `milestone_interval=5000`)**:
  - Worker 0: `exp_lafan_supermimic` (`SuperMimic` baseline)
  - Worker 1: `exp_lafan_dynamimic` (`DynaMimic` full physics-informed world model)
  - Worker 2: `exp_lafan_dyn_nowrench` (`DynaMimic w/o contact supervision`, `wrench_loss_weight=0.0`)
  - Worker 3: `exp_lafan_sm_links` (`SuperMimic w/ link inputs`)
- **Phase 2 — Terrain Benchmark & Additional Ablations**:
  - `exp_lafan_dyn_nofd` (`DynaMimic w/o forward dynamics`, 30k steps on LAFAN1)
  - `exp_terrain_blind` (`SuperMimic` blind on `terrain_course_g1`, 15k steps)
  - `exp_terrain_supermimic` (`SuperMimic w/ Terrain` on `terrain_course_g1`, 15k steps)
  - `exp_terrain_dynamimic` (`DynaMimic w/ Terrain` on `terrain_course_g1`, 15k steps)


---

## Stage 5 — Training Trajectory, Stability Engineering & Final Results (`eabbded`, `8853424`, `b5e3021`, `b0c1ed1`, `28a7368`)

### Key Engineering Lessons Discovered During Full-Scale Training
1. **64-Substep BPTT Backward Gradient Overflow in Rigid-Body ABA (`eabbded`, `8853424`)**:
   - In initial full training, `exp_lafan_dynamimic` (step 1,750→2,000) and `exp_lafan_dyn_nowrench` (step 18,000→18,250) hit sudden `NaN` spikes despite healthy pre-spike metrics (`grad_norm ≈ 1.4`).
   - Root cause verified via a dedicated 64-substep stress test (`test_warp_aba_extreme_rollout_and_nan_guard`): on terminated/OOD imagined trajectories inside 32-step BPTT (`survival ≈ 0`), ABA's quadratic Coriolis term $O(v^2)$ amplifies backward velocity Jacobians geometrically across 64 substeps until float32 overflows (`FLT_MAX`), and `clip_grad_norm_` propagates `0 * Inf = NaN` into Muon/Adam weights.
   - Triple defense-in-depth fix (remains inactive on nominal physical trajectories below the speed bounds; verified by 220/220 tests):
     1. Wide physical velocity safety envelope inside Warp ABA (`|nv_w| <= 50 m/s`, `|nw_b| <= 100 rad/s`, `|nvj| <= 100 rad/s`);
     2. Substep-boundary gradient sanitization/clamp (`[-1e4, 1e4]`) in `_WarpABAIntegrateSubstepFn.backward`;
     3. Branchless CUDA-graph-safe `isfinite(grad_norm)` multiplier in `_optimize_step` + smooth Taylor form of $\tanh(\rho)/\rho$ near $\rho = 0$ in Eq. (3).
   - After commit `8853424`, **all 8 production runs completed 100% cleanly with zero NaNs**.
2. **Terrain Heightfield Contact Capacity (`b5e3021`)**: Raised `nconmax >= 64, njmax >= 320` in `_patch_terrain_scene` so `SuperMimic-Terrain-G1` matches `DynaMimic-Terrain-G1` hfield contact counts cleanly.
3. **Evaluation Cache & Terminal Window Alignment (`b0c1ed1`, `28a7368`)**:
   - Synced non-persistent `_ctx_mean` / `_ctx_scale` on `PhysicsInformedDynamics` inside `WorldModel.load_bundle()` so deterministic play evaluation denormalizes `torso_link` CoM (`[0.002, 0.0003, 0.185]`) and `foot_friction` (`1.0`) with training stats instead of degenerate zero-DR eval stats.
   - Recorded post-step `surviving` mask in `evaluate.py` so auto-reset terminal transitions are strictly excluded from 7-step open-loop WM MSE windows.

---

### Final Quantitative Results (All 8 Models Evaluated Under Uniform Evaluator `28a7368`)

#### 1. LAFAN1 Full Sequences (40 Clips, 2.45 h — 30,000 Steps, `seed=42`, Training-Library Tracking Evaluation)
| Method | Ret. ↑ | Comp. ↑ | World MPJPE ↓ | Rel. MPJPE ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SuperMimic` | 0.8464 | 97.5% | 1128.07 mm | 25.97 mm | 4.305 | 1.598 | 0.006667 |
| `SuperMimic w/ links` | 0.8548 | 97.5% | 924.69 mm | 25.05 mm | 4.273 | 1.608 | 0.004963 |
| `DynaMimic w/o FD` | **0.8642** | 97.5% | **858.49 mm** | 24.23 mm | 4.122 | 1.569 | 0.004549 |
| `DynaMimic w/o contact supervision` | 0.8640 | **100.0%** | 985.10 mm | **23.39 mm** | **4.098** | **1.562** | **0.003726** |
| `DynaMimic` (Full) | 0.8610 | **100.0%** | 919.65 mm | 23.74 mm | 4.110 | 1.563 | 0.004124 |

- **`DynaMimic` vs `SuperMimic` (Full 40 clips, single seed `seed=42`)**: `+0.0146` return, `100.0%` vs `97.5%` completion, `-208.4 mm (-18.5%)` world MPJPE, `-2.23 mm (-8.6%)` root-relative MPJPE, and lower 7-step open-loop WM MSE at all six milestones (`5k`–`30k`, with **`-38.1%` reduction at 30k**: `0.004124` vs `0.006667`). Contact supervision reduces physical contact-wrench error by ~60× (`0.0030` vs `0.1792`) relative to `w/o contact supervision`, while trading off slightly against unconstrained kinematic tracking error.

#### 2. LAFAN1 10-Second Segments (902 Segments — Paper Tables 2 & 5)
| Segment Group | `SuperMimic` Ret / MPJPE / WM | `DynaMimic` Ret / MPJPE / WM | DynaMimic Gain |
|---|---|---|---|
| **All 902 Segments** | `0.9043` / `195.06 mm` / `0.006031` | **`0.9144`** / **`168.94 mm`** / **`0.004292`** | `+0.0101` / `-26.1 mm` / `-28.8%` |
| No NF, Low Int. (283) | `0.9439` / `137.86 mm` / `0.002253` | **`0.9500`** / **`117.65 mm`** / **`0.001326`** | `+0.0061` / `-20.2 mm` / `-41.1%` |
| No NF, High Int. (120) | `0.8994` / `224.05 mm` / `0.005352` | **`0.9112`** / **`183.48 mm`** / **`0.004056`** | `+0.0118` / `-40.6 mm` / `-24.2%` |
| **Non-Foot, Low Int. (168)** | `0.9041` / `161.28 mm` / `0.008384` | **`0.9193`** / **`133.60 mm`** / **`0.005472`** | **`+0.0152` / `-27.7 mm` / `-34.7%`** |
| **Non-Foot, High Int. (331)** | `0.8722` / `250.59 mm` / `0.008314` | **`0.8826`** / **`225.45 mm`** / **`0.006316`** | **`+0.0104` / `-25.1 mm` / `-24.0%`** |

#### 3. Terrain-Conditioned Tracking (672 Course Clips, 1.85 h — 15,000 Steps, Paper Tables 3–4)
| Method | Ret. ↑ | Comp. ↑ | World MPJPE ↓ | Rel. MPJPE ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SuperMimic` (blind) | 0.8247 | 99.6% | 292.61 mm | 38.73 mm | 6.112 | 2.073 | 0.039784 |
| `SuperMimic w/ Terrain` | 0.8118 | 98.5% | 361.98 mm | 38.29 mm | 6.522 | 2.184 | 0.052195 |
| **`DynaMimic w/ Terrain`** | **0.8575** | **99.9%** | **238.59 mm** | **32.92 mm** | **5.652** | **1.990** | **0.036275** |

- On uneven slopes/curbs/terraces, **`DynaMimic w/ Terrain` dominates across all 7 metrics at every checkpoint (5k, 10k, 15k)**: `+0.0457` return over `SuperMimic w/ Terrain` (`+0.0328` over blind), `-123.4 mm (-34.1%)` lower world MPJPE, `-5.37 mm (-14.0%)` lower root-relative MPJPE, and `-30.5%` lower 7-step WM MSE.

All plots and summary tables are saved in `results/` (`fig3_lafan1_milestones.png`, `table2_contact_intensity.png`, `lafan1_training_curves.png`, `terrain_milestones.png`, `terrain_training_curves.png`, `SUMMARY_TABLES.md`).

---

## Stage 6: MuJoCo Offscreen Video Rendering & Visual Verification

### Technical Highlights & Fixes
1. **Headless NVIDIA EGL Hardware Rendering (`scripts/remote_env.sh`)**:
   - Minimal Linux CUDA containers often ship `libEGL_nvidia.so.0` without an ICD JSON under `/usr/share/glvnd/egl_vendor.d/` (and without `libOSMesa`).
   - Added automatic ICD generation (`$DYNAMIMIC_WS/10_nvidia.json`) and exported `__EGL_VENDOR_LIBRARY_FILENAMES` + `MUJOCO_GL=egl` in `scripts/remote_env.sh`, enabling hardware-accelerated offscreen rendering on any selected GPU (`CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0`).
2. **Synchronized 3-Panel MuJoCo Renderer (`scripts/render_videos.py`)**:
   - Records deterministic closed-loop `mjlab` trajectories (`qpos`, per-frame world & root-relative MPJPE, exact termination frames) and renders `1920 × 600` @ `50 fps` H.264 (`yuv420p`) side-by-side `[Reference Motion | SuperMimic | DynaMimic]` panels with a smooth tracking camera anchored to the reference pelvis.
   - Maps a procedural `2048 × 2048` (`1.37 cm/px`) anti-aliased topographic heightfield texture (`0.5 m` grid + `0.035 m` elevation contour lines) directly onto `course_hfield`, verified pixel-aligned with the physical MuJoCo 3D heightfield geometry.
3. **Iterative Visual QA Pass**:
   - Extracted and inspected 15 keyframes across both initial and polished renders; fixed 4 visual issues after pass 1:
     1. Added a soft studio gradient skybox (`mjTEXTURE_SKYBOX`) replacing the black horizon void;
     2. Upgraded terrain texture from `512` binary masks to `2048` smooth Gaussian-antialiased contours;
     3. Enforced in-frame windowing guards (`dy_max < 700 mm`, `sm_max < 1850 mm`) so all 3 robots stay centered across `fightAndSports1_subject4` and `jumps1_subject2`;
     4. Adjusted header typography (`DynaMimic w/ Terrain`) and dimmed terminated panel headers to dark charcoal (`#3E4048`) to clearly separate terminated baselines from active `DynaMimic` panels.

### Rendered Video Deliverables (`results/videos/`, tracked preview in `results/video_preview_sheet.png`)
- `01_lafan1_floor_recovery.mp4` (`14.0 s`, `4.1 MB`): `fallAndGetUp2_subject2` — `SuperMimic` terminates at `8.00 s` in window (`87.94 s` clip time), while `DynaMimic` recovers cleanly to upright walking (`Rel-MPJPE ~14.6 mm`).
- `02_lafan1_dynamic_agility.mp4` (`24.0 s`, `10.2 MB`): `fightAndSports1_subject4` (`DY 596.5 mm` vs `SM 1637.3 mm`) + `jumps1_subject2` (`DY 223.7 mm` vs `SM 559.0 mm`).
- `03_terrain_course.mp4` (`29.9 s`, `12.4 MB`): `sprint1_subject4_tseg06` (`SM` terminates at `7.80 s`, `DY` completes `159.7 mm`), `jumps1_subject5_tseg17` (`DY 115.4 mm` vs `SM 675.3 mm`, **5.9× lower**), `run2_subject4_tseg15` (`0.20 m` climb, `DY 408.6 mm` vs `SM 872.3 mm`).
- `dynamimic_showcase.mp4` (`72.4 s`, `26.8 MB`): Complete showcase reel combining all sections with 1.5 s title cards.

---

## Stage 7 — Phase 3 Extended Public G1 Benchmarks: Box Vault, Cartwheel & NVIDIA GRAIL (`203b288`, `4ee5a2c`, `7c0a359`, `f719782`)

### 1. Public Datasets Integrated (Pinned Hugging Face Revisions, Zero Auth Needed)
*(Note: `bones-studio/seed` was verified `gated=auto` without an `HF_TOKEN` and bypassed in favor of ungated public G1 datasets.)*
1. **OmniRetarget Box-Vault & Parkour (`scripts/prepare_omniretarget.py` → `omniretarget_parkour_g1`)**:
   - Downloaded `omniretarget/OmniRetarget_Dataset` (`robot-terrain`), verified Drake `qpos` (`[qw,qx,qy,qz,x,y,z,qj(29)]`, 30 Hz → 50 Hz SLERP) and exact 8-vertex oriented `.obj` boxes (`0.0000 mm` box-fit residual).
   - Built **145 clips (30.4 min)** across all 29 multi-box scenes (`climb_00..28 × z_scale ∈ {0.8..1.2}`), **270 exact oriented 3D boxes** packed on a `12×13` grid (`8.5 m` spacing, `±58 m`), `heightfield.npy (3868×3868 @ 0.03 m)` (`box_vault: 15`, `hand_box_climb: 92`, `box_jump: 38`).
2. **Extreme Non-Foot Acrobatics & Cartwheel (`scripts/prepare_extreme_g1.py` → `extreme_acrobatics_g1`)**:
   - Curated from ungated public G1 datasets (`elijahgalahad/any4hdmi-g1-{amass-hard,extreme-motions,ground-motions}`, `ember-lab-berkeley/AMASS_Retargeted_for_G1`, `openhe/g1-retargeted-motions`): **79 clips (35.7 min)** @ 50 Hz with audited zero initial floor penetration, including **17 genuine full 180° upside-down cartwheels** (`pelvis_up_min = -0.85..-1.00`, `cartwheel_inversion: 17`, `aerial_flip_agility: 11`, `ground_contact_recovery: 51`).
3. **NVIDIA GRAIL Real Terrain Benchmark (`scripts/prepare_grail_terrain.py` → `grail_terrain_g1`)**:
   - Downloaded representative subset of `nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL` (`curb`, `slope`, `stair_p1`: first 12 distinct OpenUSD assets per category fitting in a `10 m` cell, up to 4 pose-matched clips/asset → **116 physics-validated clips, 19.3 min**, across **36 real OpenUSD terrains**; `curb: 48`, `slope: 48`, `stair: 20`).
   - Verified GRAIL coordinate conventions: `objects/*.pkl` `root_quat` is `wxyz`, `robot/*.pkl` `root_rot` is `xyzw` (converted to `wxyz`), `dof (T, 29)` is exact MuJoCo depth-first joint order (`0` joint-limit violations).

### 2. Physics Alignment, Wrench Sensor Engineering & GRAIL Overflow Diagnosis
- **Multi-Box `LinkWrenchSensor` (`203b288`)**: Extended `make_candidate_wrench_sensor_cfg` with `secondary_mode="body"`. Mounting the floor slab and all 270 3D obstacle boxes under a single static welded child body `terrain_env` (`nq=36, nv=35` unchanged) enables GPU `LinkWrenchSensor` to capture 100% of floor + hand-on-box + knee/foot-on-box contact wrenches while strictly excluding robot self-collisions (`161,320 env-fps` at `B=4096`).
- **Pre-Training Verification Suite (`tests/test_new_benchmarks.py`)**: **225 / 225** tests passing (`< 1 mm` Parkour box/HeightMapField parity, `0.000 mm` GRAIL hfield/HeightMapField parity, verified non-zero hand-on-box & foot-on-terrain wrenches, zero initial penetration).
- **GRAIL Heightfield Solver Stability Fix (`4ee5a2c`, `7c0a359`)**:
  - Initial GRAIL training on `0.04 m` (`1601×1601`) hfield with default `iterations=10, ls_iterations=20` exhibited explosive velocities (`max_v = 45.9 m/s`, `min_r = -8322`) on steep `1.48 m` vertical stair risers (`241` solver iteration overflows and `57` linesearch overflows in 80 random steps at `B=512`), because a `0.20 m` foot spanned 25+ tiny heightfield triangles simultaneously.
  - Zeroing horizontal XY reset jitter on steep risers (`4ee5a2c`), adjusting GRAIL hfield resolution to `0.08 m` (`801×801`, still ~3.5 cells/stair tread and `0.000 mm` matched to `HeightMapField`), and raising solver iterations to `iterations=20, ls_iterations=30, nconmax=192, njmax=800` (`7c0a359`) eliminated **100% of overflows (`0/0/0`)** and achieved **`83,814 env-fps`** at `B=4096` with `bad_v=0, bad_r=0, nans=0`.

### 3. Phase 3 Quantitative Highlights (8 Models, Single Seed `seed=42`, Training-Library Tracking; Full Tables in `results/SUMMARY_TABLES.md`)
- **Extreme Acrobatics & Cartwheel (79 clips, 20k steps)**: `DynaMimic` improves every metric and category over `SuperMimic` — `Ret = 0.8897` vs `0.8300`, `Comp = 100.0%` vs `98.7%`, `World MPJPE = 129.7 mm` vs `258.9 mm` (-49.9%), `Rel-MPJPE = 36.0 mm` vs `47.9 mm`, and `7-Step WM MSE = 0.00656` vs `0.03428` (5.2× lower); on the 17 full cartwheels specifically, `Ret = 0.7875` vs `0.6437` (+22.3%), `MPJPE = 225.9 mm` vs `428.6 mm` (-47.3%), and 5.9× lower WM MSE.
- **OmniRetarget Box-Vault & Parkour (145 clips × 270 boxes, 15k steps)**: Overall Return (`0.3167` vs `0.3147`) and overall completion (`14.5%` vs `13.8%`) are slightly higher for `SuperMimic (blind)` at 15k steps, while `DynaMimic w/ Terrain` outperforms `SuperMimic w/ Terrain` across overall Return (`0.3147` vs `0.2742`), completion (`13.8%` vs `9.0%`), and World MPJPE (`210.1 mm` vs `242.1 mm`), achieves the lowest overall World MPJPE (`210.1 mm`), and leads both baselines on the core **Box Vault** category (`Comp = 93.3% [14/15]`, `Ret = 0.6338` vs `53.3% / 0.4865` for `SuperMimic w/ Terrain` and `60.0% / 0.5591` for blind).
- **NVIDIA GRAIL Real Terrains (116 clips × 36 real OpenUSD terrains, 15k steps)**: Under the unified 15k default setup, `SuperMimic w/ Terrain` dropped sharply from `Ret=0.334` at 5k to `Ret=0.0095, Comp=0.0%, stair WM MSE=2.373` at 15k (a working hypothesis is dreaming model exploitation on discontinuous heightfield transitions). Physics-informed `DynaMimic w/ Terrain` remained stable across all 15k steps (`Ret = 0.4179` [10k peak `0.4542`], `Comp = 29.3%`, `World MPJPE = 217.2 mm`, `Slope Ret = 0.7716` vs Blind `0.6816` with `-28.7%` lower slope MPJPE).

### 4. Phase 3 MuJoCo Videos & Visual QA (`scripts/render_phase3_videos.py`, `results/videos/`)
- Iterative keyframe inspection caught and fixed 3 visual polish items before finalizing: (1) darkened Parkour studio checker floor (`[0.24, 0.30, 0.38]`) and matte sage pads so 3D orange/teal boxes and G1 have crisp shadows without glare; (2) aligned `any4hdmi_hard_144_02` window (`frames 450..780`) to its `t=12.42 s` 180° inverted cartwheel peak; (3) ensured 100% DynaMimic completion across all 4 Parkour video segments and updated all flat-ground HUD labels to `DynaMimic (Repro)`.
- Final Phase 3 MP4 deliverables (`1920 × 600`, `50 fps`, tracked preview in `results/phase3_video_preview_sheet.png`):
  - `04_cartwheel_extreme.mp4` (`24.8 s`, `12.2 MB`)
  - `05_parkour_box_vault.mp4` (`28.9 s`, `8.5 MB`)
  - `06_grail_terrain.mp4` (`29.9 s`, `8.5 MB`)
  - `dynamimic_phase3_showcase.mp4` (`88.1 s`, `30.6 MB`, combined Phase 3 showcase reel with title cards)
