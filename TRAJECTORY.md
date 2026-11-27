# DynaMimic Reproduction Trajectory Log

This document records the complete, chronological engineering and experimental trajectory of reproducing **DynaMimic** (*A Physics-Informed World Model for Humanoid Motion Tracking*, arXiv:2611.32944) on **`mjlab`** using 4 GPUs of `gpu-node` (4× NVIDIA RTX PRO 5000 72GB Blackwell).

Every major milestone corresponds to a verified commit in git history.

---

## Stage 0 — Reconnaissance & Architecture Blueprint
- **Paper downloaded & analyzed**: `arXiv:2611.32944` (DynaMimic) and its direct foundation `arXiv:2610.28480` (SuperMimic).
- **Upstream discovery**: `HybridRobotics/supermimic` and `HybridRobotics/mjlab_research` (mjlab 1.6.0 with differentiable `ForwardKinematics`, multi-clip `MotionLoader`, `external` return-based reset sampling, and `ContactSensor(reduce="netforce")`!).
- **Hardware verified (`gpu-node`)**:
  - 4 GPUs free: 4× RTX PRO 5000 72GB Blackwell (~185 MiB baseline).
  - 128 CPU cores, 983 GiB RAM, 3.0 TB free on `/path/to/fast-disk`.
  - All caches/tmp/runs anchored to `$DYNAMIMIC_HOME` via `scripts/remote_env.sh`.
- **Dataset verified**: `lvhaidong/LAFAN1_Retargeting_Dataset` (40 full Unitree G1 sequences, 2.45 h — matching SuperMimic Fig. 4) accessible via `hf-mirror.com`.
- **Key architectural insight**:
  - DynaMimic's implicit forward dynamics solve $(M^{(i)} + \Delta B^{(i)})(\nu^{(i+1)} - \nu^{(i)}) = \Delta(\tau_{\text{tot}, t}^{(i)} - h^{(i)})$ can be implemented differentiably in pure PyTorch (both dense CRBA+RNEA+Cholesky and $O(N)$ Featherstone ABA with effective armature $I_{\text{arm}} + \Delta B$) and verified numerically against MuJoCo's `mj_fullM`, `mj_rne`, `mj_jacBody`, and `mj_step` to `< 1e-5` before any training.
  - Contact wrench targets $W_t^\star \in \mathbb{R}^{4 \times |\mathcal{C}| \times 6}$ can be captured across all 4 × 5 ms MuJoCo substeps per 20 ms control step via `ContactSensor` (`reduce="netforce"`, `fields=("force", "torque", "pos")`) plus per-substep link origin shift $n_b^\star = n_c^\star + (c - p_b) \times F^\star$, verified by exact Newton-Euler force balance against ground-truth `mj_step`.


---

## Stage 1 — Environment & Datasets (`15922da`, `bb2e8a0`, `fc662da`)
- Built isolated Python 3.12.3 `.venv` on `gpu-node` (`$DYNAMIMIC_REPO/.venv`) with `torch==2.14.1+cu130`, `mujoco-core==4.0.1`, `mujoco-warp==4.0.1`, `warp-lang==1.19.0`, `mjlab==1.6.0` (editable from `HybridRobotics/mjlab_research`), using domestic PyPI mirror (Aliyun fallback after Tsinghua TUNA 403 rate-limit on concurrent `uv` wheel fetches) while keeping official PyTorch `cu130` and NVIDIA indexes.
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
- **Fused Warp Solution (`warp_aba.py`)**: Wrote two single-launch NVIDIA Warp GPU kernels (`_candidate_kinematics_kernel`, `_aba_integrate_substep_kernel`) using **strict write-once (SSA) child-pull Pass 2** and pure-scalar 6×6 Cholesky for bit-exact Warp reverse-mode AD (`adjoint=True`, `enable_backward=True`), wrapped in CUDA-graph-safe `torch.autograd.Function` (`requires_grad=False` on `wp.from_torch` views).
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

## Stage 4 — Full Controlled 4-GPU Production Experiments (4 GPUs)
- **Phase 1 — LAFAN1 G1 (40 full clips, 2.45 h, 902 10s segments; `num_envs=4096`, `seed=42`, `max_iterations=30000`, `milestone_interval=5000`)**:
  - GPU 4: `exp_lafan_supermimic` (`SuperMimic` baseline)
  - GPU 5: `exp_lafan_dynamimic` (`DynaMimic` full physics-informed world model)
  - GPU 6: `exp_lafan_dyn_nowrench` (`DynaMimic w/o contact loss`, `wrench_loss_weight=0.0`)
  - GPU 7: `exp_lafan_sm_links` (`SuperMimic w/ link inputs`)
- **Phase 2 — Terrain Benchmark & Additional Ablations (launched as GPUs 4 & 7 finish Phase 1)**:
  - `exp_lafan_dyn_nofd` (`DynaMimic w/o forward dynamics`, 30k steps on LAFAN1)
  - `exp_terrain_blind` (`SuperMimic` blind on `terrain_course_g1`, 15k steps)
  - `exp_terrain_supermimic` (`SuperMimic w/ Terrain` on `terrain_course_g1`, 15k steps)
  - `exp_terrain_dynamimic` (`DynaMimic w/ Terrain` on `terrain_course_g1`, 15k steps)
