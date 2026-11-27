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
