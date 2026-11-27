"""DynaMimic physics-informed differentiable world model and ablation variants.

Implements Sec. 3.2 (Eq. 2–7) of DynaMimic (arXiv:2611.32944):
  1. `PhysicsInformedDynamics`:
     - Builds heading-invariant input x_t = [rep_state, action_proc, sim_ctx,
       optional link kinematics (z, rel_pos_b, lin_vel_b), optional terrain CNN].
     - Force predictor F_phi(x_t) outputs raw wrench parameters for 4 x 5 ms intervals
       across all candidate support links C plus one 35-dim residual generalized force.
     - Structured wrench constraint layer (Eq. 3): unilateral normal force F_z >= 0,
       friction cone ||F_xy||_2 <= mu_b * F_z, and normal-force-bounded moments in the
       base heading frame, rotated to world coordinates via safe yaw quaternion.
     - Differentiable rigid-body integrator I_phys (Eq. 4–5): 2 substeps of 10 ms using
       mean sub-step wrenches and implicit PD/passive damping solve via ABA.
     - Supports ablation flags:
         * `use_link_inputs=False` -> "DynaMimic w/o link inputs"
         * `use_forward_dynamics=False` -> "DynaMimic w/o forward dynamics"
         * `wrench_loss_weight=0.0` (in learner) -> "DynaMimic w/o contact loss"
  2. `LinkAugmentedDynamics`:
     - SuperMimic's implicit velocity-delta world model augmented with the same
       candidate link features and/or terrain CNN encoder ("SuperMimic w/ link inputs",
       "SuperMimic w/ Terrain").
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from dynamimic.models import _CudaGraphNormalization, build_mlp
from dynamimic.physics.rigid_body import DifferentiableRigidBodyDynamics
from dynamimic.physics.terrain import (
  TerrainGridCfg,
  TerrainHeightMapEncoder,
  safe_yaw_quat,
)
from dynamimic.utils.gencoord_helpers import decompose_rep_state

if TYPE_CHECKING:
  from dynamimic.representations import StateRepresentation
  from dynamimic.sim_context import SimContext


def extract_link_features(
  rbd: DifferentiableRigidBodyDynamics,
  aux_state: torch.Tensor,
  rep_state: torch.Tensor,
) -> torch.Tensor:
  """Heading-invariant candidate link features: [z_w(1), rel_pos_b(3), lin_vel_b(3)] x C."""
  _, _, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
  root_pos = aux_state[..., :3]
  root_quat = aux_state[..., 3:7]
  kin = rbd.candidate_kinematics(root_pos, root_quat, v_b, w_b, qj, vj)
  # Broadcast root_quat across C candidate links
  q_exp = root_quat.unsqueeze(-2).expand(*root_quat.shape[:-1], rbd.num_candidates, 4)
  z_w = kin.pos_w[..., 2:3]
  rel_pos_b = quat_apply_inverse(q_exp, kin.pos_w - root_pos.unsqueeze(-2))
  lin_vel_b = quat_apply_inverse(q_exp, kin.lin_vel_w)
  return torch.cat([z_w, rel_pos_b, lin_vel_b], dim=-1).flatten(-2, -1)


def constrain_wrenches_eq3(
  raw_u: torch.Tensor,
  root_quat: torch.Tensor,
  weight_mg: float,
  mu_per_link: torch.Tensor,
  moment_scales: torch.Tensor,
) -> torch.Tensor:
  """Apply DynaMimic Eq. (3) wrench constraints in heading frame, then rotate to world.

  Args:
    raw_u: (..., K, C, 6) raw network outputs [u_z(1), u_xy(2), u_n(3)].
    root_quat: (..., 4) wxyz root quaternion.
    weight_mg: scalar robot weight mg (N).
    mu_per_link: (..., 1, C, 1) per-link friction coefficient mu_b.
    moment_scales: (C, 3) link-specific length scales (l_x, l_y, l_z).

  Returns:
    wrenches_w: (..., K, C, 6) constrained world-frame wrenches [F_w(3), n_b_w(3)].
  """
  # Clamp u_z for numerical safety during early wild rollouts (max ~10 mg)
  u_z = raw_u[..., 0:1].clamp(-15.0, 12.0)
  u_xy = raw_u[..., 1:3]
  u_n = raw_u[..., 3:6]

  # Eq. (3a): F_z = mg * log(1 + exp(u_z - 2)) >= 0
  F_z = weight_mg * F.softplus(u_z - 2.0)

  # Eq. (3b): F_xy = mu * F_z * (tanh(rho) / rho) * u_xy, smooth near rho=0 in float32
  rho_sq = (u_xy * u_xy).sum(dim=-1, keepdim=True)
  rho = torch.sqrt(rho_sq + 1e-8)
  # Use Taylor form 1 - rho^2 / 3 for small rho to avoid float32 0/0 cancellation in bwd
  scale_xy = torch.where(rho < 1e-2, 1.0 - rho_sq / 3.0, torch.tanh(rho) / rho)
  F_xy = mu_per_link * F_z * scale_xy * u_xy
  F_h = torch.cat([F_xy, F_z], dim=-1)  # (..., K, C, 3) in heading frame

  # Eq. (3c): n = F_z * (l_x, l_y, mu * l_z) * tanh(u_n)
  lx = moment_scales[:, 0].view(*([1] * (raw_u.ndim - 2)), -1, 1)
  ly = moment_scales[:, 1].view(*([1] * (raw_u.ndim - 2)), -1, 1)
  lz = moment_scales[:, 2].view(*([1] * (raw_u.ndim - 2)), -1, 1)
  n_scale = torch.cat([lx.expand_as(mu_per_link), ly.expand_as(mu_per_link), mu_per_link * lz], dim=-1)
  n_h = F_z * n_scale * torch.tanh(u_n)

  # Rotate heading-frame (F_h, n_h) into world frame using yaw-only quaternion
  yaw_q = safe_yaw_quat(root_quat)
  yaw_exp = yaw_q[..., None, None, :].expand(*raw_u.shape[:-1], 4)
  F_w = quat_apply(yaw_exp, F_h)
  n_w = quat_apply(yaw_exp, n_h)
  return torch.cat([F_w, n_w], dim=-1)


class PhysicsInformedDynamics(nn.Module):
  """DynaMimic physics-informed world model f_phi = (F_phi, I_phys).

  Drop-in replacement for SuperMimic's `Dynamics`:
    - `forward(rep_state, action, aux_state, sim_ctx, height_map=None)` returns
      `(next_aux, next_rep)` for imagined rollouts & BPTT policy training.
    - `forward_with_forces(...)` additionally returns `(pred_wrenches_w, tau_res)`
      for wrench supervision L_wrench and residual regularization L_res.
  """

  def __init__(
    self,
    representation: StateRepresentation,
    rbd: DifferentiableRigidBodyDynamics,
    sim_context: SimContext,
    num_actions: int,
    action_scale: torch.Tensor,
    action_offset: torch.Tensor,
    hidden_dims: tuple[int, ...] = (2048, 2048, 2048),
    num_wrench_intervals: int = 4,
    num_int_substeps: int = 2,
    use_link_inputs: bool = True,
    use_forward_dynamics: bool = True,
    terrain_cfg: TerrainGridCfg | None = None,
  ) -> None:
    super().__init__()
    assert num_wrench_intervals % num_int_substeps == 0, (
      f"num_wrench_intervals ({num_wrench_intervals}) must be divisible by "
      f"num_int_substeps ({num_int_substeps})"
    )

    self.rbd = rbd
    self.num_rep_state = representation.rep_state_dim
    self.num_actions = num_actions
    self.num_joints = rbd.num_joints
    self.num_candidates = rbd.num_candidates
    self.num_wrench_intervals = num_wrench_intervals
    self.num_int_substeps = num_int_substeps
    self.dt = representation.dt
    self.substep_dt = self.dt / num_int_substeps
    self.use_link_inputs = use_link_inputs
    self.use_forward_dynamics = use_forward_dynamics
    self._apply_prediction = representation.apply_prediction

    self.register_buffer("action_scale", action_scale.clone())
    self.register_buffer("action_offset", action_offset.clone())

    # Cache sim_context slices & affine denormalization constants as buffers
    self._sim_ctx_dim = sim_context.output_dim
    self._friction_slice = sim_context.find("foot_friction")
    self._com_slice = sim_context.find("base_com")
    self.register_buffer("_ctx_mean", sim_context.mean.clone(), persistent=False)
    self.register_buffer("_ctx_scale", sim_context.scale.clone(), persistent=False)

    self.state_normalizer = _CudaGraphNormalization(self.num_rep_state)
    self.action_normalizer = _CudaGraphNormalization(num_actions)

    input_dim = self.num_rep_state + num_actions + self._sim_ctx_dim
    if use_link_inputs:
      self.link_feat_dim = self.num_candidates * 7
      self.link_normalizer = _CudaGraphNormalization(self.link_feat_dim)
      input_dim += self.link_feat_dim
    else:
      self.link_feat_dim = 0
      self.link_normalizer = None

    self.terrain_encoder: TerrainHeightMapEncoder | None = None
    if terrain_cfg is not None:
      self.terrain_encoder = TerrainHeightMapEncoder(
        grid_size=terrain_cfg.grid_size, embed_dim=terrain_cfg.embed_dim
      )
      input_dim += terrain_cfg.embed_dim

    self.wrench_out_dim = num_wrench_intervals * self.num_candidates * 6
    self.res_out_dim = 6 + self.num_joints
    out_dim = self.wrench_out_dim + self.res_out_dim
    if not use_forward_dynamics:
      # Ablation: also predict velocity deltas directly (no rigid-body integrator)
      out_dim += representation.prediction_dim
    self.mlp = build_mlp(input_dim, hidden_dims, output_dim=out_dim)

    # Small final-layer init so initial tau_res ≈ 0 and u_z ≈ 0 (gentle softplus(-2))
    last_linear = self.mlp[-1]
    assert isinstance(last_linear, nn.Linear)
    nn.init.uniform_(last_linear.weight, -1e-3, 1e-3)
    nn.init.zeros_(last_linear.bias)

  def proc(self, action: torch.Tensor) -> torch.Tensor:
    return action * self.action_scale + self.action_offset

  def _extract_physics_ctx(
    self, sim_ctx: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Denormalize per-link friction mu_b (..., 1, C, 1) and torso CoM (..., 3)."""
    lead = sim_ctx.shape[:-1]
    if self._friction_slice is not None:
      mu_foot = (
        sim_ctx[..., self._friction_slice] * self._ctx_scale[self._friction_slice]
        + self._ctx_mean[self._friction_slice]
      ).clamp(0.1, 2.5)  # (..., 1)
    else:
      mu_foot = sim_ctx.new_full((*lead, 1), 0.6)

    mu_default = sim_ctx.new_full((*lead, 1), self.rbd.default_non_foot_friction)
    is_foot = self.rbd.candidate_is_foot_mask.view(*([1] * len(lead)), -1)
    mu_links = torch.where(is_foot, mu_foot, mu_default)  # (..., C)
    mu_per_link = mu_links.unsqueeze(-2).unsqueeze(-1)  # (..., 1, C, 1)

    torso_com = None
    if self._com_slice is not None:
      torso_com = (
        sim_ctx[..., self._com_slice] * self._ctx_scale[self._com_slice]
        + self._ctx_mean[self._com_slice]
      )
    return mu_per_link, torso_com

  def _build_features(
    self,
    rep_state: torch.Tensor,
    action: torch.Tensor,
    aux_state: torch.Tensor,
    sim_ctx: torch.Tensor,
    height_map: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    q_target = self.proc(action)
    parts = [
      self.state_normalizer(rep_state),
      self.action_normalizer(q_target),
      sim_ctx,
    ]
    if self.use_link_inputs and self.link_normalizer is not None:
      link_feats = extract_link_features(self.rbd, aux_state, rep_state)
      parts.append(self.link_normalizer(link_feats))
    if self.terrain_encoder is not None:
      if height_map is None:
        raise ValueError("height_map is required when terrain_encoder is enabled")
      parts.append(self.terrain_encoder(height_map))
    return torch.cat(parts, dim=-1), q_target

  def forward_with_forces(
    self,
    rep_state: torch.Tensor,
    action: torch.Tensor,
    aux_state: torch.Tensor,
    sim_ctx: torch.Tensor,
    height_map: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Predict next state plus contact wrenches W_t and residual force tau_res."""
    x, q_target = self._build_features(rep_state, action, aux_state, sim_ctx, height_map)
    with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda):
      raw = self.mlp(x).float()

    raw_w = raw[..., : self.wrench_out_dim].unflatten(
      -1, (self.num_wrench_intervals, self.num_candidates, 6)
    )
    tau_res = raw[
      ..., self.wrench_out_dim : self.wrench_out_dim + self.res_out_dim
    ].clamp(-200.0, 200.0)

    mu_per_link, torso_com = self._extract_physics_ctx(sim_ctx)
    root_quat = aux_state[..., 3:7]
    pred_wrenches_w = constrain_wrenches_eq3(
      raw_u=raw_w,
      root_quat=root_quat,
      weight_mg=self.rbd.weight,
      mu_per_link=mu_per_link,
      moment_scales=self.rbd.moment_scales,
    )

    if not self.use_forward_dynamics:
      # Ablation: bypass rigid-body integrator and apply direct velocity-delta head
      delta_pred = raw[..., self.wrench_out_dim + self.res_out_dim :]
      next_aux, next_rep = self._apply_prediction(aux_state, rep_state, delta_pred, self.dt)
      return next_aux, next_rep, pred_wrenches_w, tau_res

    # Integrate 2 substeps of 10 ms via differentiable ABA (Eq. 4–5)
    _, _, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
    p = aux_state[..., :3]
    q = root_quat
    group = self.num_wrench_intervals // self.num_int_substeps
    for i in range(self.num_int_substeps):
      w_bar = pred_wrenches_w[..., i * group : (i + 1) * group, :, :].mean(dim=-3)
      p, q, v_b, w_b, qj, vj = self.rbd.integrate_substep(
        root_pos=p,
        root_quat=q,
        v_b=v_b,
        w_b=w_b,
        qj=qj,
        vj=vj,
        q_target=q_target,
        cand_wrenches_w=w_bar,
        tau_res=tau_res,
        dt=self.substep_dt,
        torso_com=torso_com,
      )

    world_down = torch.zeros_like(p)
    world_down[..., 2] = -1.0
    next_g_b = quat_apply_inverse(q, world_down)
    next_aux = torch.cat([p, q], dim=-1)
    next_rep = torch.cat([p[..., 2:3], next_g_b, v_b, w_b, qj, vj], dim=-1)
    return next_aux, next_rep, pred_wrenches_w, tau_res

  def forward(
    self,
    rep_state: torch.Tensor,
    action: torch.Tensor,
    aux_state: torch.Tensor,
    sim_ctx: torch.Tensor,
    height_map: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    next_aux, next_rep, _, _ = self.forward_with_forces(
      rep_state, action, aux_state, sim_ctx, height_map=height_map
    )
    return next_aux, next_rep

  def normalizers(self) -> list[_CudaGraphNormalization]:
    norms = [self.state_normalizer, self.action_normalizer]
    if self.link_normalizer is not None:
      norms.append(self.link_normalizer)
    return norms

  def update_extra_normalizers(
    self, aux_states: torch.Tensor, rep_states: torch.Tensor
  ) -> None:
    if self.link_normalizer is not None:
      with torch.no_grad():
        feats = extract_link_features(self.rbd, aux_states, rep_states)
      self.link_normalizer.train()
      self.link_normalizer.update(feats.reshape(-1, feats.shape[-1]))
      self.link_normalizer.eval()


class LinkAugmentedDynamics(nn.Module):
  """SuperMimic baseline MLP with optional link kinematic inputs and/or terrain CNN.

  Serves both as:
  - Plain `SuperMimic` (`use_link_inputs=False, terrain_cfg=None`)
  - `SuperMimic w/ link inputs` (`use_link_inputs=True, terrain_cfg=None`, Table 5)
  - `SuperMimic w/ Terrain` (`use_link_inputs=False, terrain_cfg=...`, Tables 3–4)
  """

  def __init__(
    self,
    representation: StateRepresentation,
    num_actions: int,
    sim_ctx_dim: int,
    action_scale: torch.Tensor,
    action_offset: torch.Tensor,
    hidden_dims: tuple[int, ...] = (2048, 2048, 2048),
    rbd: DifferentiableRigidBodyDynamics | None = None,
    use_link_inputs: bool = False,
    terrain_cfg: TerrainGridCfg | None = None,
  ) -> None:
    super().__init__()
    self.num_rep_state = representation.rep_state_dim
    self.num_actions = num_actions
    self.dt = representation.dt
    self._apply_prediction = representation.apply_prediction
    self.rbd = rbd
    self.use_link_inputs = use_link_inputs

    self.register_buffer("action_scale", action_scale.clone())
    self.register_buffer("action_offset", action_offset.clone())

    self.state_normalizer = _CudaGraphNormalization(self.num_rep_state)
    self.action_normalizer = _CudaGraphNormalization(num_actions)

    input_dim = self.num_rep_state + num_actions + sim_ctx_dim
    if use_link_inputs:
      assert rbd is not None, "rbd is required when use_link_inputs=True"
      self.link_normalizer = _CudaGraphNormalization(rbd.num_candidates * 7)
      input_dim += rbd.num_candidates * 7
    else:
      self.link_normalizer = None

    self.terrain_encoder: TerrainHeightMapEncoder | None = None
    if terrain_cfg is not None:
      self.terrain_encoder = TerrainHeightMapEncoder(
        grid_size=terrain_cfg.grid_size, embed_dim=terrain_cfg.embed_dim
      )
      input_dim += terrain_cfg.embed_dim

    self.mlp = build_mlp(
      input_dim, hidden_dims, output_dim=representation.prediction_dim
    )

  def proc(self, action: torch.Tensor) -> torch.Tensor:
    return action * self.action_scale + self.action_offset

  def forward(
    self,
    rep_state: torch.Tensor,
    action: torch.Tensor,
    aux_state: torch.Tensor,
    sim_ctx: torch.Tensor,
    height_map: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    parts = [
      self.state_normalizer(rep_state),
      self.action_normalizer(self.proc(action)),
      sim_ctx,
    ]
    if self.use_link_inputs and self.link_normalizer is not None and self.rbd is not None:
      parts.append(self.link_normalizer(extract_link_features(self.rbd, aux_state, rep_state)))
    if self.terrain_encoder is not None:
      if height_map is None:
        raise ValueError("height_map is required when terrain_encoder is enabled")
      parts.append(self.terrain_encoder(height_map))
    x = torch.cat(parts, dim=-1)
    with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda):
      prediction = self.mlp(x).float()
    return self._apply_prediction(aux_state, rep_state, prediction, self.dt)

  def normalizers(self) -> list[_CudaGraphNormalization]:
    norms = [self.state_normalizer, self.action_normalizer]
    if self.link_normalizer is not None:
      norms.append(self.link_normalizer)
    return norms

  def update_extra_normalizers(
    self, aux_states: torch.Tensor, rep_states: torch.Tensor
  ) -> None:
    if self.use_link_inputs and self.link_normalizer is not None and self.rbd is not None:
      with torch.no_grad():
        feats = extract_link_features(self.rbd, aux_states, rep_states)
      self.link_normalizer.train()
      self.link_normalizer.update(feats.reshape(-1, feats.shape[-1]))
      self.link_normalizer.eval()
