# DynaMimic (`mjlab` Reproduction)

Full end-to-end reproduction of **DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking** ([arXiv:2611.32944](https://arxiv.org/abs/2611.32944)) built on [`mjlab`](https://github.com/mujocolab/mjlab) (MuJoCo Warp 4.0) for the 29-DoF **Unitree G1** humanoid.

- **Detailed Paper Analysis**: [docs/paper_analysis.md](docs/paper_analysis.md)
- **Full Engineering & Experimental Trajectory**: [TRAJECTORY.md](TRAJECTORY.md)
- **Complete Quantitative Benchmark Tables**: [results/SUMMARY_TABLES.md](results/SUMMARY_TABLES.md)

---

## Key Components Implemented

1. **Exact Differentiable Rigid-Body Dynamics (`src/dynamimic/physics/rigid_body.py` & `warp_aba.py`)**:
   - Floating-base Featherstone Articulated Body Algorithm (ABA) with MuJoCo `<position>` PD actuation, passive damping, `implicitfast` effective armature solve (`dof_armature + dt * B_j`, Eq. 4–5), and randomized torso CoM (`body_ipos`).
   - Verified against C MuJoCo 4.0 `mj_step` (4×5 ms) to `pos_err = 7.44e-09 m`, `qj_err = 1.41e-08 rad`.
   - **Fused NVIDIA Warp GPU Kernels (`warp_aba.py`)**: Single-launch SSA child-pull ABA + candidate-link FK kernels with bit-exact Warp reverse-mode AD (`adjoint=True`), running **`2.62 ms/substep`** at `B = 4096` inside PyTorch CUDA Graphs (**>10,500 env fps** end-to-end training with 32-step BPTT).
2. **4-Substep Per-Link Contact Wrench Sensor (`src/dynamimic/physics/contact_wrench.py`)**:
   - Captures `(B, 4, 18, 6)` world-frame contact forces and link-origin moments across all 18 collision-bearing bodies of Unitree G1 at 5 ms substeps (2×10 ms mean-wrench replay parity `0.10 mm` against live MuJoCo Warp GPU simulation).
3. **DynaMimic World Model & Ablations (`src/dynamimic/physics/dynamimic_model.py`, `terrain.py`)**:
   - Heading-invariant link kinematic inputs, Eq. (3) unilateral/friction-cone/normal-bounded wrench constraints rotated via `safe_yaw_quat`, Eq. (6)–(7) normalized wrench supervision and residual regularization.
   - Terrain-conditioned extension with differentiable 21×21 @ 0.1 m height-map queries (`HeightMapField`) and separate 64-dim CNN encoders for world model, actor, and critic.

---

## Headline Results (Unitree G1, 4 GPUs on 8× RTX PRO 5000 72GB)

### 1. LAFAN1 Full Sequences (40 Clips, 2.45 h, 30k Steps) & 902 10-Second Segments
| Method | Full Ret. ↑ | Comp. ↑ | Full MPJPE ↓ | Rel. MPJPE ↓ | 7-Step WM MSE ↓ | 902-Seg Ret. ↑ | 902-Seg MPJPE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SuperMimic` | 0.8464 | 97.5% | 1128.07 mm | 25.97 mm | 0.006667 | 0.9043 | 195.06 mm |
| `SuperMimic w/ links` | 0.8548 | 97.5% | 924.69 mm | 25.05 mm | 0.004963 | 0.9078 | 180.43 mm |
| `DynaMimic w/o FD` | 0.8642 | 97.5% | 858.49 mm | 24.23 mm | 0.004549 | 0.9113 | 176.97 mm |
| `DynaMimic w/o contact` | 0.8640 | **100.0%** | 985.10 mm | **23.39 mm** | **0.003726** | **0.9149** | 169.73 mm |
| **`DynaMimic` (Full)** | **0.8610** | **100.0%** | **919.65 mm** | **23.74 mm** | **0.004124** | **0.9144** | **168.94 mm** |

![LAFAN1 Checkpoint Evaluation (Fig. 3 Counterpart)](results/fig3_lafan1_milestones.png)
![LAFAN1 10s Segment Contact x Intensity Analysis](results/table2_contact_intensity.png)

### 2. Terrain-Conditioned Tracking (672 Course Clips, 1.85 h, 15k Steps)
| Method | Ret. ↑ | Comp. ↑ | World MPJPE ↓ | Rel. MPJPE ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SuperMimic` (blind) | 0.8247 | 99.6% | 292.61 mm | 38.73 mm | 6.112 | 2.073 | 0.039784 |
| `SuperMimic w/ Terrain` | 0.8118 | 98.5% | 361.98 mm | 38.29 mm | 6.522 | 2.184 | 0.052195 |
| **`DynaMimic w/ Terrain`** | **0.8575** | **99.9%** | **238.59 mm** | **32.92 mm** | **5.652** | **1.990** | **0.036275** |

![Terrain Course Checkpoint Evaluation](results/terrain_milestones.png)

---

## Qualitative MuJoCo Rollout Videos (`results/videos/`)

Hardware-accelerated MuJoCo EGL side-by-side `[Reference Motion | SuperMimic | DynaMimic]` renders (`1920 × 600`, `50 fps` 1.0× real-time H.264 MP4) with live per-frame `MPJPE` / `Rel-MPJPE` HUD, synchronized reference-pelvis camera, studio gradient skybox, and 2K anti-aliased topographic heightfield contours:

| Video | Duration | Size | Clips & Highlights |
|---|---:|---:|---|
| `results/videos/dynamimic_showcase.mp4` | 72.4 s | 26.8 MB | Complete combined showcase reel with section title cards |
| `results/videos/01_lafan1_floor_recovery.mp4` | 14.0 s | 4.1 MB | `fallAndGetUp2_subject2` (Paper Fig. 4a): `SuperMimic` terminates at `8.00 s`; `DynaMimic` completes 100% |
| `results/videos/02_lafan1_dynamic_agility.mp4` | 24.0 s | 10.2 MB | `fightAndSports1_subject4` & `jumps1_subject2`: crisp dynamic tracking (`175–596 mm` vs `432–1637 mm`) |
| `results/videos/03_terrain_course.mp4` | 29.9 s | 12.4 MB | 3D heightfield curbs/slopes/terraces (`sprint1_tseg06` SM terminates vs DY completes; `jumps1_tseg17` 5.9× lower MPJPE; `run2_tseg15` 0.20 m climb) |

![MuJoCo Rendered Side-by-Side Comparison Preview](results/video_preview_sheet.png)

---

## Reproducing From Scratch

```bash
# 1. Run full unit & GPU physics parity test suite (220 tests)
CUDA_VISIBLE_DEVICES=4 uv run --no-sync pytest tests/ -q

# 2. Prepare datasets
uv run --no-sync python scripts/prepare_lafan1.py
uv run --no-sync python scripts/prepare_terrain_benchmark.py

# 3. Launch Phase 1 (4-GPU LAFAN1 benchmark) & Phase 2 (Terrain + ablations)
bash scripts/launch_phase1.sh
bash scripts/launch_phase2.sh exp_terrain_dynamimic 4
bash scripts/gpu7_queue.sh

# 4. Render 3-panel MuJoCo EGL comparison videos (GPU 4)
source scripts/remote_env.sh
CUDA_VISIBLE_DEVICES=4 MUJOCO_EGL_DEVICE_ID=4 uv run --no-sync python scripts/render_videos.py --out-dir results/videos
```
