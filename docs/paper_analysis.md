# DynaMimic (arXiv:2611.32944) Technical Analysis & Reproduction Blueprint

## 1. Paper Summary
**Title:** DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking  
**Authors:** Chaoyue Xing, Linyi Huang, Yiting He, Yixuan Yin, Siqi Hou, Yi Zhang, Liyuan Pan, Miaomiao Liu, Daqi Liu  
**Baseline:** Built directly on **SuperMimic** (Liao et al., arXiv:2610.28480; `HybridRobotics/supermimic` on `mjlab`).

Core idea: Replace SuperMimic's implicit neural next-state predictor with a **hybrid physics-informed differentiable transition** $f_\phi = (\mathcal{F}_\phi, \mathcal{I}_{\text{phys}})$:
1. A force predictor network $\mathcal{F}_\phi(x_t)$ predicts:
   - Contact wrench sequence $W_t \in \mathbb{R}^{4 \times |\mathcal{C}| \times 6}$ (four 5 ms sub-intervals per 20 ms control step, force $F_{b,t}^{(k)} \in \mathbb{R}^3$ in world frame and moment $n_{b,t}^{(k)} \in \mathbb{R}^3$ about link origin $p_b$, for each candidate support link $b \in \mathcal{C}$).
   - Residual generalized force $\tau_{\text{res}, t} \in \mathbb{R}^{n_v}$ ($n_v = 6 + N_j = 35$).
2. A structured output layer (Eq. 3) constrains every predicted wrench to unilateral normal force, friction cone, and normal-force-bounded moments:
   - $F_z = mg \log(1 + \exp(u_z - 2))$
   - $F_{xy} = \mu F_z \frac{\tanh \rho}{\rho} u_{xy}$, where $\rho = \max(\|u_{xy}\|_2, 10^{-6})$
   - $n = F_z (\ell_{b,x}, \ell_{b,y}, \mu \ell_{b,z}) \odot \tanh(u_n)$
3. A differentiable rigid-body integrator $\mathcal{I}_{\text{phys}}$ advances $(Q_t, \nu_t)$ over **two 10 ms substeps** ($i \in \{0, 1\}$, $\Delta = 0.01\text{ s}$) using mean sub-step wrenches $\bar{\lambda}_{b,t}^{(0)} = \frac{1}{2}(W_t[0,b] + W_t[1,b])$ and $\bar{\lambda}_{b,t}^{(1)} = \frac{1}{2}(W_t[2,b] + W_t[3,b])$ (Eq. 4–5):
   - $\tau_{\text{tot}, t}^{(i)} = \tau_{\text{act}, t}^{(i)} + \tau_{\text{pass}, t}^{(i)} + \sum_{b \in \mathcal{C}} (J_{b,t}^{(i)})^\top \bar{\lambda}_{b,t}^{(i)} + \tau_{\text{res}, t}$
   - $(M^{(i)} + \Delta B^{(i)})(\nu^{(i+1)} - \nu^{(i)}) = \Delta (\tau_{\text{tot}, t}^{(i)} - h^{(i)})$
   - $Q^{(i+1)} = Q^{(i)} \oplus (\Delta \nu^{(i+1)})$
   - Here $M$ includes joint armature (`dof_armature`) and randomized torso CoM offset from $\xi$; $B$ is diagonal over joints with $B_{jj} = d_{\text{pass}, j} + k_{v,j} \mathbb{1}(|\tau_{\text{raw}, j}| < \tau_{\max, j})$.
4. World-model loss (Eq. 6–7) over 7 predicted steps (windows of 8 consecutive states):
   - $\mathcal{L}_{\text{WM}} = \mathcal{L}_{\text{state}} + \mathcal{L}_{\text{wrench}} + 10^{-3} \mathcal{L}_{\text{res}}$
   - $\mathcal{L}_{\text{state}}$: Bryson-weighted MSE on `root_pos` ($\sigma=0.01$), `root_ori` ($\frac{1}{2}\|\hat{R}-R^\star\|_F^2$, $\sigma=0.02$), `joint_pos` ($\sigma=0.1$), `joint_vel` ($\sigma=3.14$).
   - $\mathcal{L}_{\text{wrench}} = \left\langle \frac{\|\hat{F} - F^\star\|_2^2}{(mg)^2} + \frac{\|\hat{n}_b - n_b^\star\|_2^2}{(mg\ell_0)^2} \right\rangle$ with $\ell_0 = 0.1\text{ m}$, target $n_b^\star = n_c^\star + (c - p_b) \times F^\star$ in world coordinates.
   - $\mathcal{L}_{\text{res}} = \langle (\tau_{\text{res}, t} / 5)^2 \rangle$.
5. Policy & Critic learning (Sec. 3.3, Eq. 8–9):
   - Identical to SuperMimic: $H=32$ imagined control steps, $\gamma=0.99$, $\lambda=0.95$, soft survival weight $c_{j+1} = c_j(1 - d_{j+1})$, capped terminal bootstrap $\bar{V}_H = \min(V_H, V_{\max})$, reference encoder $\mathcal{E}$ (10 future frames) + action decoder $\mathcal{D}$ (10 proprioceptive obs frames), BPTT gradients flow analytically through both predicted wrenches and rigid-body dynamics.
6. Terrain-conditioned extension (Sec. 3.2):
   - Local $21 \times 21$ height map $P_t$ at $0.1\text{ m}$ spacing in base heading frame, heights relative to base $z$.
   - Separate CNN encoders (64-dim output) for world model $\mathcal{F}_\phi$, actor $\pi_\theta$, and critic $V_\psi$.
   - During imagined rollouts, bilinear interpolation on the terrain heightfield at the predicted base pose updates $P_t$ differentiably at every step.

## 2. Platform & Adaptation to Unitree G1 in `mjlab`
- Original paper hardware/sim: AgiBot A3 (29 DoF, 14 tracked links, 15 candidate support links; URDF/A3 Parkour proprietary).
- Our `mjlab` platform: **Unitree G1** (29 actuated joints, $n_q=36, n_v=35$, 14 tracked links — identical DoF and tracking formulation to SuperMimic & DynaMimic!).
- Candidate support links $\mathcal{C}$ on Unitree G1: All **18** bodies with collision geoms in `g1.xml` (so zero ground/terrain contact forces are ever omitted):
  `pelvis`, `left_hip_roll_link`, `left_hip_yaw_link`, `left_knee_link`, `left_ankle_roll_link`,
  `right_hip_roll_link`, `right_hip_yaw_link`, `right_knee_link`, `right_ankle_roll_link`,
  `torso_link`, `left_shoulder_yaw_link`, `left_elbow_link`, `left_wrist_pitch_link`, `left_wrist_yaw_link`,
  `right_shoulder_yaw_link`, `right_elbow_link`, `right_wrist_pitch_link`, `right_wrist_yaw_link`.
- Link-specific moment arm bounds $(\ell_{b,x}, \ell_{b,y}, \ell_{b,z})$: Derived directly from each link's collision geom bounding boxes in `g1.xml` (with safety margin so simulator moments always lie inside the representable range!).
- Link-specific friction coefficient $\mu_b$: Foot links (`left/right_ankle_roll_link`) use the per-env randomized foot friction $\mu \in [0.3, 1.2]$ from $\xi$; non-foot links use the floor/geom friction from the MuJoCo model (typically $1.0$).

## 3. Experimental Matrix (4× NVIDIA RTX PRO 5000 72GB)
1. **LAFAN1 (40 full G1 sequences, 2.45 h) — Core Comparison & Ablations (Tables 1, 2, 5):**
   - Worker 0: `SuperMimic` (baseline GenCoord neural world model)
   - Worker 1: `DynaMimic` (full physics-informed world model)
   - Worker 2: `DynaMimic w/o contact supervision` (ablation: $\mathcal{L}_{\text{wrench}}$ disabled, `wrench_loss_weight=0.0`)
   - Worker 3: `SuperMimic w/ link inputs` (ablation: isolates physics dynamics from link-kinematic features)
2. **Terrain-Conditioned Tracking — Height-Map Extension (Tables 3, 4):**
   - Synthetic / GRAIL-style terrain benchmark (box step/platform/slope/curb heightfield with paired G1 motions):
   - Compare `SuperMimic` vs `SuperMimic w/ Terrain` vs `DynaMimic w/ Terrain`!
3. **Evaluation Metrics (Sec. 4.1):**
   - Normalized return (`Ret. ↑`), World MPJPE (`mm ↓`), Root-relative MPJPE (`mm ↓`), Velocity error (`mm/frame ↓`), Acceleration error (`mm/frame² ↓`), 7-step open-loop `WM MSE ↓`, Completion rate, plus 10-second segment breakdown by non-foot contact × motion intensity (Table 2).
