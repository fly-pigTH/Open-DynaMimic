"""Differentiable Lagrangian rigid-body forward dynamics for floating-base humanoids.

Implements exact Featherstone Articulated Body Algorithm (ABA) in pure PyTorch with:
- Arbitrary MuJoCo floating-base + 1-DoF hinge kinematic trees (extracted from MjModel)
- Per-environment randomized CoM offset (e.g. torso_link body_ipos from sim_ctx)
- Exact MuJoCo <position> PD actuation with torque saturation + passive joint damping
- Implicit damping solve (M + dt * B) * (v_next - v) = dt * (tau_tot - h) via effective
  joint armature (armature + dt * B), mathematically identical to DynaMimic Eq. (4)-(5)
  and MuJoCo's `implicitfast` integrator!
- Unrolled 6x6 Cholesky for the floating-base solve (fully `torch.compile`- and
  CUDA-graph-compatible, zero cuSOLVER host/kernel overhead).
- Differentiable world-frame link kinematics (positions & linear velocities of candidate
  support links) for force-predictor inputs x_t.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import torch
import torch.nn as nn
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply, quat_apply_inverse

from dynamimic.utils.helpers import quat_integrate


@dataclass(frozen=True)
class RigidBodyKinematics:
  """World-frame positions and linear velocities of selected candidate links."""

  pos_w: torch.Tensor  # (..., C, 3)
  lin_vel_w: torch.Tensor  # (..., C, 3)
  rot_w: torch.Tensor  # (..., C, 3, 3)


def _skew(v: torch.Tensor) -> torch.Tensor:
  """Batch skew-symmetric cross-product matrix [v]_x, shape (..., 3, 3)."""
  vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
  z = torch.zeros_like(vx)
  row0 = torch.stack([z, -vz, vy], dim=-1)
  row1 = torch.stack([vz, z, -vx], dim=-1)
  row2 = torch.stack([-vy, vx, z], dim=-1)
  return torch.stack([row0, row1, row2], dim=-2)


def _rodrigues_matrix(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
  """Batch 3x3 rotation matrix about unit `axis` (3,) by `angle` (...)."""
  c = torch.cos(angle)
  s = torch.sin(angle)
  omc = 1.0 - c
  ux, uy, uz = axis[0], axis[1], axis[2]
  r00 = c + ux * ux * omc
  r01 = ux * uy * omc - uz * s
  r02 = ux * uz * omc + uy * s
  r10 = uy * ux * omc + uz * s
  r11 = c + uy * uy * omc
  r12 = uy * uz * omc - ux * s
  r20 = uz * ux * omc - uy * s
  r21 = uz * uy * omc + ux * s
  r22 = c + uz * uz * omc
  return torch.stack(
    [
      torch.stack([r00, r01, r02], dim=-1),
      torch.stack([r10, r11, r12], dim=-1),
      torch.stack([r20, r21, r22], dim=-1),
    ],
    dim=-2,
  )


def _spatial_motion_apply(
  E: torch.Tensor, r: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
  """Apply Plucker motion transform ^k X_p to spatial vector v = [w; lin].

  E = R_{k <- p} (..., 3, 3), r = r_{p->k}^{(p)} (..., 3), v (..., 6).
  w_k = E @ w_p
  v_k = E @ (v_p + w_p x r)
  """
  w_p = v[..., :3]
  lin_p = v[..., 3:]
  w_k = torch.einsum("...ij,...j->...i", E, w_p)
  lin_shift = lin_p + torch.linalg.cross(w_p, r, dim=-1)
  lin_k = torch.einsum("...ij,...j->...i", E, lin_shift)
  return torch.cat([w_k, lin_k], dim=-1)


def _spatial_force_apply(
  E: torch.Tensor, r: torch.Tensor, f: torch.Tensor
) -> torch.Tensor:
  """Apply Plucker force transform ^p X_k^* to spatial wrench f = [n; force].

  E = R_{k <- p} (..., 3, 3), r = r_{p->k}^{(p)} (..., 3), f (..., 6).
  force_p = E^T @ force_k
  n_p = E^T @ n_k + r x force_p
  """
  n_k = f[..., :3]
  f_k = f[..., 3:]
  f_p = torch.einsum("...ji,...j->...i", E, f_k)
  n_p = torch.einsum("...ji,...j->...i", E, n_k) + torch.linalg.cross(r, f_p, dim=-1)
  return torch.cat([n_p, f_p], dim=-1)


def _spatial_inertia_transform(
  E: torch.Tensor, r: torch.Tensor, I_k: torch.Tensor
) -> torch.Tensor:
  """Transform 6x6 articulated inertia: ^p X_k^* @ I_k @ ^k X_p."""
  # Build 6x6 motion transform X = [[E, 0], [-E [r]_x, E]] and compute X^T I_k X.
  # Blockwise form avoids multiplying zero blocks and stays clean & fusable.
  Et = E.transpose(-1, -2)
  rx = _skew(r)
  # First compute M = I_k @ X
  I00 = I_k[..., :3, :3]
  I01 = I_k[..., :3, 3:]
  I10 = I_k[..., 3:, :3]
  I11 = I_k[..., 3:, 3:]
  # E_rx = -E @ [r]_x
  Erx = -torch.matmul(E, rx)
  M00 = torch.matmul(I00, E) + torch.matmul(I01, Erx)
  M01 = torch.matmul(I01, E)
  M10 = torch.matmul(I10, E) + torch.matmul(I11, Erx)
  M11 = torch.matmul(I11, E)
  # Now compute X^T @ M where X^T = [[E^T, [r]_x E^T], [0, E^T]]
  rx_Et = torch.matmul(rx, Et)
  P00 = torch.matmul(Et, M00) + torch.matmul(rx_Et, M10)
  P01 = torch.matmul(Et, M01) + torch.matmul(rx_Et, M11)
  P10 = torch.matmul(Et, M10)
  P11 = torch.matmul(Et, M11)
  top = torch.cat([P00, P01], dim=-1)
  bot = torch.cat([P10, P11], dim=-1)
  return torch.cat([top, bot], dim=-2)


def _spatial_cross_motion(v: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
  """Spatial motion cross product v x_m u for v=[w; lin], u=[alpha; a]."""
  w, lin = v[..., :3], v[..., 3:]
  alpha, a = u[..., :3], u[..., 3:]
  return torch.cat(
    [
      torch.linalg.cross(w, alpha, dim=-1),
      torch.linalg.cross(w, a, dim=-1) + torch.linalg.cross(lin, alpha, dim=-1),
    ],
    dim=-1,
  )


def _spatial_cross_force(v: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
  """Spatial force cross product v x_f f for v=[w; lin], f=[n; force]."""
  w, lin = v[..., :3], v[..., 3:]
  n, force = f[..., :3], f[..., 3:]
  return torch.cat(
    [
      torch.linalg.cross(w, n, dim=-1) + torch.linalg.cross(lin, force, dim=-1),
      torch.linalg.cross(w, force, dim=-1),
    ],
    dim=-1,
  )


def _solve_spd_6x6(A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  """Solve A x = b for symmetric positive-definite A (..., 6, 6) via unrolled Cholesky.

  Pure elementwise PyTorch ops — fully fusable by torch.compile and safe inside CUDA
  graphs without cuSOLVER dispatch overhead.
  """
  # Symmetrize & tiny diagonal floor for numerical robustness during extreme rollouts
  a = [[A[..., i, j] for j in range(6)] for i in range(6)]
  L: list[list[torch.Tensor | None]] = [[None] * 6 for _ in range(6)]
  for i in range(6):
    for j in range(i):
      s = a[i][j]
      for k in range(j):
        s = s - L[i][k] * L[j][k]  # type: ignore[operator]
      L[i][j] = s / L[j][j]  # type: ignore[operator]
    s = a[i][i]
    for k in range(i):
      s = s - L[i][k] * L[i][k]  # type: ignore[operator]
    L[i][i] = torch.sqrt(s.clamp_min(1e-10))

  # Forward substitution: L y = b
  y: list[torch.Tensor] = []
  for i in range(6):
    s = b[..., i]
    for k in range(i):
      s = s - L[i][k] * y[k]  # type: ignore[operator]
    y.append(s / L[i][i])  # type: ignore[operator]

  # Backward substitution: L^T x = y
  x: list[torch.Tensor | None] = [None] * 6
  for i in range(5, -1, -1):
    s = y[i]
    for k in range(i + 1, 6):
      s = s - L[k][i] * x[k]  # type: ignore[operator]
    x[i] = s / L[i][i]  # type: ignore[operator]
  return torch.stack(x, dim=-1)  # type: ignore[arg-type]


def _spatial_inertia_from_com(
  mass: torch.Tensor, I_com: torch.Tensor, com: torch.Tensor
) -> torch.Tensor:
  """Build 6x6 spatial inertia at body origin from mass, I_com (3,3), com (3,)."""
  cx = _skew(com)
  m = mass[..., None, None]
  I_o = I_com + m * torch.matmul(cx, cx.transpose(-1, -2))
  m_cx = m * cx
  m_cx_t = m_cx.transpose(-1, -2)
  eye3 = torch.eye(3, device=com.device, dtype=com.dtype).expand_as(I_o)
  m_eye = m * eye3
  top = torch.cat([I_o, m_cx], dim=-1)
  bot = torch.cat([m_cx_t, m_eye], dim=-1)
  return torch.cat([top, bot], dim=-2)


def discover_collision_bodies(
  mj_model: mujoco.MjModel, entity_body_ids: list[int], entity_body_names: list[str]
) -> list[str]:
  """Return all entity bodies that carry at least one active collision geom."""
  body_id_to_name = dict(zip(entity_body_ids, entity_body_names, strict=True))
  found: set[str] = set()
  for g in range(mj_model.ngeom):
    bid = int(mj_model.geom_bodyid[g])
    if bid in body_id_to_name and (
      mj_model.geom_contype[g] != 0 or mj_model.geom_conaffinity[g] != 0
    ):
      found.add(body_id_to_name[bid])
  return [n for n in entity_body_names if n in found]


def compute_link_moment_scales(
  mj_model: mujoco.MjModel,
  body_ids: list[int],
  min_scale: float = 0.08,
  margin: float = 1.25,
) -> np.ndarray:
  """Estimate link-specific moment-arm bounds (l_x, l_y, l_z) in meters from collision geoms.

  Computes the bounding extent of each body's collision geoms relative to its link
  origin, inflated by `margin` and floored at `min_scale` so physical contact moments
  (c - p_b) x F always remain comfortably inside the representable range of Eq. (3).
  """
  scales = np.full((len(body_ids), 3), min_scale, dtype=np.float32)
  for idx, bid in enumerate(body_ids):
    max_extent = np.zeros(3, dtype=np.float64)
    for g in range(mj_model.ngeom):
      if int(mj_model.geom_bodyid[g]) != bid:
        continue
      if mj_model.geom_contype[g] == 0 and mj_model.geom_conaffinity[g] == 0:
        continue
      gpos = np.abs(mj_model.geom_pos[g])
      rbound = float(mj_model.geom_rbound[g])
      # Worst-case reach along each axis from body origin to geom surface
      reach = gpos + rbound
      max_extent = np.maximum(max_extent, reach)
    if np.any(max_extent > 0):
      # Lever arm for moment_x depends on y,z reach; use conservative isotropic-aware
      # per-axis envelope bounded below by min_scale.
      r_norm = float(np.linalg.norm(max_extent))
      lx = max(min_scale, margin * max(max_extent[1], max_extent[2], 0.5 * r_norm))
      ly = max(min_scale, margin * max(max_extent[0], max_extent[2], 0.5 * r_norm))
      lz = max(min_scale, margin * max(max_extent[0], max_extent[1], 0.5 * r_norm))
      scales[idx] = [lx, ly, lz]
  return scales


class DifferentiableRigidBodyDynamics(nn.Module):
  """Exact differentiable ABA forward dynamics extracted from a MuJoCo MjModel.

  Matches MuJoCo's floating-base rigid-body equations of motion (CRBA + RNEA +
  armature + passive damping + position PD actuation + `implicitfast` velocity solve)
  to float32 precision while remaining 100% differentiable for BPTT policy training.
  """

  def __init__(
    self,
    mj_model: mujoco.MjModel,
    entity_body_ids: list[int],
    entity_body_names: list[str],
    joint_q_adr: list[int],
    candidate_body_names: list[str] | None = None,
    com_body_name: str | None = "torso_link",
    foot_body_names: tuple[str, ...] = ("left_ankle_roll_link", "right_ankle_roll_link"),
    default_non_foot_friction: float = 1.0,
    gravity: tuple[float, float, float] | None = None,
  ) -> None:
    super().__init__()
    # Map MuJoCo global body ids -> local indices 0..N_B-1 (parent-before-child order)
    sorted_pairs = sorted(
      zip(entity_body_ids, entity_body_names, strict=True), key=lambda x: x[0]
    )
    self.global_body_ids = [p[0] for p in sorted_pairs]
    self.body_names = [p[1] for p in sorted_pairs]
    self.num_bodies = len(self.global_body_ids)
    gid_to_local = {gid: i for i, gid in enumerate(self.global_body_ids)}

    # Root must be local index 0 with a free joint
    root_gid = self.global_body_ids[0]
    assert int(mj_model.body_jntnum[root_gid]) == 1
    root_jnt = int(mj_model.body_jntadr[root_gid])
    assert mj_model.jnt_type[root_jnt] == mujoco.mjtJoint.mjJNT_FREE

    # Map qpos address -> joint column index 0..N_J-1
    qadr_to_col = {int(adr): col for col, adr in enumerate(joint_q_adr)}
    self.num_joints = len(joint_q_adr)

    # Extract per-body parent, hinge joint index, fixed offset, hinge axis/anchor/qpos0
    self.parent_idx: list[int] = [-1]
    self.body_joint_col: list[int] = [-1]  # -1 means fixed body or root
    body_pos = np.zeros((self.num_bodies, 3), dtype=np.float32)
    body_rot_off = np.zeros((self.num_bodies, 3, 3), dtype=np.float32)
    jnt_axis = np.zeros((self.num_bodies, 3), dtype=np.float32)
    jnt_anchor = np.zeros((self.num_bodies, 3), dtype=np.float32)
    jnt_qpos0 = np.zeros((self.num_bodies,), dtype=np.float32)
    motion_subspace = np.zeros((self.num_bodies, 6), dtype=np.float32)

    body_mass = np.zeros((self.num_bodies,), dtype=np.float32)
    body_com = np.zeros((self.num_bodies, 3), dtype=np.float32)
    body_I_com = np.zeros((self.num_bodies, 3, 3), dtype=np.float32)
    body_I_spatial = np.zeros((self.num_bodies, 6, 6), dtype=np.float32)

    dof_armature = np.zeros((self.num_joints,), dtype=np.float32)
    dof_damping = np.zeros((self.num_joints,), dtype=np.float32)
    jnt_stiffness = np.zeros((self.num_joints,), dtype=np.float32)
    jnt_springref = np.zeros((self.num_joints,), dtype=np.float32)

    # Map MuJoCo joint id -> joint column index for actuator lookup
    mj_jnt_to_col: dict[int, int] = {}

    for loc, gid in enumerate(self.global_body_ids):
      # Inertia properties
      m = float(mj_model.body_mass[gid])
      com = mj_model.body_ipos[gid].astype(np.float64)
      iner_diag = mj_model.body_inertia[gid].astype(np.float64)
      iquat = mj_model.body_iquat[gid].astype(np.float64)
      R_inert = np.zeros(9, dtype=np.float64)
      mujoco.mju_quat2Mat(R_inert, iquat)
      R_inert = R_inert.reshape(3, 3)
      I_c = R_inert @ np.diag(iner_diag) @ R_inert.T
      body_mass[loc] = m
      body_com[loc] = com
      body_I_com[loc] = I_c
      # Build 6x6 spatial inertia at origin
      cx = np.array(
        [[0.0, -com[2], com[1]], [com[2], 0.0, -com[0]], [-com[1], com[0], 0.0]]
      )
      I_o = I_c + m * (cx @ cx.T)
      body_I_spatial[loc, :3, :3] = I_o
      body_I_spatial[loc, :3, 3:] = m * cx
      body_I_spatial[loc, 3:, :3] = m * cx.T
      body_I_spatial[loc, 3:, 3:] = m * np.eye(3)

      if loc == 0:
        body_rot_off[0] = np.eye(3)
        continue

      parent_gid = int(mj_model.body_parentid[gid])
      assert parent_gid in gid_to_local, (
        f"Parent {parent_gid} of body {self.body_names[loc]} not in entity"
      )
      p_loc = gid_to_local[parent_gid]
      assert p_loc < loc, "Bodies must be topologically ordered parent-before-child"
      self.parent_idx.append(p_loc)

      body_pos[loc] = mj_model.body_pos[gid]
      R_off = np.zeros(9, dtype=np.float64)
      mujoco.mju_quat2Mat(R_off, mj_model.body_quat[gid])
      body_rot_off[loc] = R_off.reshape(3, 3)

      jnum = int(mj_model.body_jntnum[gid])
      if jnum == 0:
        self.body_joint_col.append(-1)
      elif jnum == 1:
        jid = int(mj_model.body_jntadr[gid])
        assert mj_model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE, (
          f"Body {self.body_names[loc]} joint must be hinge"
        )
        qadr = int(mj_model.jnt_qposadr[jid])
        dadr = int(mj_model.jnt_dofadr[jid])
        col = qadr_to_col[qadr]
        self.body_joint_col.append(col)
        mj_jnt_to_col[jid] = col
        axis = mj_model.jnt_axis[jid].astype(np.float64)
        axis = axis / np.linalg.norm(axis)
        anchor = mj_model.jnt_pos[jid].astype(np.float64)
        jnt_axis[loc] = axis
        jnt_anchor[loc] = anchor
        jnt_qpos0[loc] = float(mj_model.qpos0[qadr])
        motion_subspace[loc, :3] = axis
        motion_subspace[loc, 3:] = np.cross(anchor, axis)

        dof_armature[col] = float(mj_model.dof_armature[dadr])
        dof_damping[col] = float(mj_model.dof_damping[dadr])
        jnt_stiffness[col] = float(mj_model.jnt_stiffness[jid])
        jnt_springref[col] = float(mj_model.qpos_spring[qadr])
      else:
        raise ValueError(
          f"Body {self.body_names[loc]} has {jnum} joints; expected 0 or 1 hinge"
        )

    # Extract actuator PD parameters (kp, kv, forcerange) mapped to joint column order
    act_kp = np.zeros((self.num_joints,), dtype=np.float32)
    act_kv = np.zeros((self.num_joints,), dtype=np.float32)
    act_fmin = np.full((self.num_joints,), -1e9, dtype=np.float32)
    act_fmax = np.full((self.num_joints,), 1e9, dtype=np.float32)
    act_gear = np.ones((self.num_joints,), dtype=np.float32)
    for aid in range(mj_model.nu):
      if mj_model.actuator_trntype[aid] != mujoco.mjtTrn.mjTRN_JOINT:
        continue
      jid = int(mj_model.actuator_trnid[aid, 0])
      if jid not in mj_jnt_to_col:
        continue
      col = mj_jnt_to_col[jid]
      gear = float(mj_model.actuator_gear[aid, 0])
      act_gear[col] = gear
      # MuJoCo general/position actuator: force = gainprm[0]*ctrl + biasprm[0]
      # + biasprm[1]*q + biasprm[2]*qvel
      # For <position kp kv>, gainprm[0]=kp, biasprm[1]=-kp, biasprm[2]=-kv
      act_kp[col] = float(mj_model.actuator_gainprm[aid, 0])
      act_kv[col] = float(-mj_model.actuator_biasprm[aid, 2])
      if mj_model.actuator_forcelimited[aid]:
        act_fmin[col] = float(mj_model.actuator_forcerange[aid, 0])
        act_fmax[col] = float(mj_model.actuator_forcerange[aid, 1])

    # Candidate support links
    if candidate_body_names is None:
      candidate_body_names = discover_collision_bodies(
        mj_model, self.global_body_ids, self.body_names
      )
    self.candidate_body_names = list(candidate_body_names)
    self.candidate_local_ids = [
      self.body_names.index(n) for n in self.candidate_body_names
    ]
    self.candidate_global_ids = [
      self.global_body_ids[loc] for loc in self.candidate_local_ids
    ]
    self.num_candidates = len(self.candidate_body_names)
    self.candidate_is_foot = [
      n in set(foot_body_names) for n in self.candidate_body_names
    ]
    self.default_non_foot_friction = float(default_non_foot_friction)

    # Link-specific moment arm bounds (C, 3)
    moment_scales = compute_link_moment_scales(mj_model, self.candidate_global_ids)

    # CoM-randomized body (torso_link)
    self.com_body_local_idx = (
      self.body_names.index(com_body_name)
      if com_body_name is not None and com_body_name in self.body_names
      else -1
    )

    # Gravity & total robot weight mg
    g_vec = (
      np.array(gravity, dtype=np.float32)
      if gravity is not None
      else mj_model.opt.gravity.astype(np.float32)
    )
    self.total_mass = float(body_mass.sum())
    self.weight = self.total_mass * float(np.linalg.norm(g_vec))

    # Precompute parent-frame anchor offset: body_pos[k] + R_off[k] @ anchor[k]
    anchor_in_parent = body_pos + np.einsum("nij,nj->ni", body_rot_off, jnt_anchor)

    # Register all constants as non-persistent buffers (rebuilt from mj_model)
    self.register_buffer("gravity_w", torch.from_numpy(g_vec), persistent=False)
    self.register_buffer("body_pos", torch.from_numpy(body_pos), persistent=False)
    self.register_buffer("body_rot_off", torch.from_numpy(body_rot_off), persistent=False)
    self.register_buffer("jnt_axis", torch.from_numpy(jnt_axis), persistent=False)
    self.register_buffer("jnt_anchor", torch.from_numpy(jnt_anchor), persistent=False)
    self.register_buffer(
      "anchor_in_parent",
      torch.from_numpy(anchor_in_parent.astype(np.float32)),
      persistent=False,
    )
    self.register_buffer("jnt_qpos0", torch.from_numpy(jnt_qpos0), persistent=False)
    self.register_buffer(
      "motion_subspace", torch.from_numpy(motion_subspace), persistent=False
    )
    self.register_buffer("body_mass", torch.from_numpy(body_mass), persistent=False)
    self.register_buffer("body_com", torch.from_numpy(body_com), persistent=False)
    self.register_buffer("body_I_com", torch.from_numpy(body_I_com), persistent=False)
    self.register_buffer(
      "body_I_spatial", torch.from_numpy(body_I_spatial), persistent=False
    )
    self.register_buffer("dof_armature", torch.from_numpy(dof_armature), persistent=False)
    self.register_buffer("dof_damping", torch.from_numpy(dof_damping), persistent=False)
    self.register_buffer(
      "jnt_stiffness", torch.from_numpy(jnt_stiffness), persistent=False
    )
    self.register_buffer(
      "jnt_springref", torch.from_numpy(jnt_springref), persistent=False
    )
    self.register_buffer("act_kp", torch.from_numpy(act_kp), persistent=False)
    self.register_buffer("act_kv", torch.from_numpy(act_kv), persistent=False)
    self.register_buffer("act_fmin", torch.from_numpy(act_fmin), persistent=False)
    self.register_buffer("act_fmax", torch.from_numpy(act_fmax), persistent=False)
    self.register_buffer("act_gear", torch.from_numpy(act_gear), persistent=False)
    self.register_buffer("moment_scales", torch.from_numpy(moment_scales), persistent=False)
    self.register_buffer(
      "candidate_is_foot_mask",
      torch.tensor(self.candidate_is_foot, dtype=torch.bool),
      persistent=False,
    )
    # Precompute map from local body index -> candidate index (-1 if not candidate)
    self._body_to_cand: list[int] = [-1] * self.num_bodies
    for c_idx, b_loc in enumerate(self.candidate_local_ids):
      self._body_to_cand[b_loc] = c_idx
    self.use_warp: bool = True
    self._warp_cache: object | None = None

  def _get_warp_cache(self, device: torch.device):
    if self._warp_cache is None or getattr(self._warp_cache, "device", None) != str(device):
      from dynamimic.physics.warp_aba import WarpRBDCache

      self._warp_cache = WarpRBDCache.from_rbd(self, device)
    return self._warp_cache

  @classmethod
  def from_env(
    cls,
    env: object,
    candidate_body_names: list[str] | None = None,
    com_body_name: str | None = "torso_link",
  ) -> DifferentiableRigidBodyDynamics:
    """Build from a mjlab ManagerBasedRlEnv (uses its compiled MjModel and robot entity)."""
    robot = env.scene["robot"]
    mj_model = env.sim.mj_model
    entity_body_ids = [int(x) for x in robot.indexing.body_ids.tolist()]
    entity_body_names = list(robot.body_names)
    joint_q_adr = [int(x) for x in robot.indexing.joint_q_adr.tolist()]
    return cls(
      mj_model=mj_model,
      entity_body_ids=entity_body_ids,
      entity_body_names=entity_body_names,
      joint_q_adr=joint_q_adr,
      candidate_body_names=candidate_body_names,
      com_body_name=com_body_name,
    ).to(env.device)

  def candidate_kinematics(
    self,
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    v_b: torch.Tensor,
    w_b: torch.Tensor,
    qj: torch.Tensor,
    vj: torch.Tensor,
  ) -> RigidBodyKinematics:
    """Compute world-frame pos, lin_vel, and rot of all candidate support links.

    Inputs have arbitrary leading batch shape ``(...,)``:
      root_pos (..., 3), root_quat (..., 4) wxyz,
      v_b (..., 3) root linear vel in root frame, w_b (..., 3) root angular vel in root frame,
      qj (..., J), vj (..., J).
    """
    if self.use_warp and qj.is_cuda and qj.dtype == torch.float32:
      from dynamimic.physics.warp_aba import warp_candidate_kinematics

      pos_w, lin_vel_w, rot_w = warp_candidate_kinematics(
        self._get_warp_cache(qj.device), root_pos, root_quat, v_b, w_b, qj, vj
      )
      return RigidBodyKinematics(pos_w=pos_w, lin_vel_w=lin_vel_w, rot_w=rot_w)

    R_list: list[torch.Tensor] = [matrix_from_quat(root_quat)]
    p_list: list[torch.Tensor] = [root_pos]
    v_list: list[torch.Tensor] = [torch.cat([w_b, v_b], dim=-1)]

    for k in range(1, self.num_bodies):
      p = self.parent_idx[k]
      jcol = self.body_joint_col[k]
      if jcol >= 0:
        theta = qj[..., jcol] - self.jnt_qpos0[k]
        R_rot = _rodrigues_matrix(self.jnt_axis[k], theta)
        R_p_k = torch.matmul(self.body_rot_off[k], R_rot)
        E_k = R_p_k.transpose(-1, -2)
        r_k = self.anchor_in_parent[k] - torch.einsum(
          "...ij,j->...i", R_p_k, self.jnt_anchor[k]
        )
        v_j = self.motion_subspace[k] * vj[..., jcol : jcol + 1]
      else:
        R_p_k = self.body_rot_off[k].expand_as(R_list[p])
        E_k = R_p_k.transpose(-1, -2)
        r_k = self.body_pos[k].expand_as(p_list[p])
        v_j = torch.zeros_like(v_list[p])

      R_k = torch.matmul(R_list[p], R_p_k)
      p_k = p_list[p] + torch.einsum("...ij,...j->...i", R_list[p], r_k)
      v_k = _spatial_motion_apply(E_k, r_k, v_list[p]) + v_j

      R_list.append(R_k)
      p_list.append(p_k)
      v_list.append(v_k)

    cand_pos = torch.stack([p_list[loc] for loc in self.candidate_local_ids], dim=-2)
    cand_rot = torch.stack([R_list[loc] for loc in self.candidate_local_ids], dim=-3)
    cand_vel = torch.stack(
      [
        torch.einsum("...ij,...j->...i", R_list[loc], v_list[loc][..., 3:])
        for loc in self.candidate_local_ids
      ],
      dim=-2,
    )
    return RigidBodyKinematics(pos_w=cand_pos, lin_vel_w=cand_vel, rot_w=cand_rot)

  def compute_actuator_and_passive(
    self,
    qj: torch.Tensor,
    vj: torch.Tensor,
    q_target: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute actuator torque, passive torque, and implicit damping diagonal B_j.

    Matches MuJoCo <position> actuator + dof_damping + `implicitfast` derivative:
      tau_raw = kp * (q_target - qj) - kv * vj
      tau_act = clamp(tau_raw, fmin, fmax)
      tau_pass = -dof_damping * vj - jnt_stiffness * (qj - jnt_springref)
      B_j = dof_damping + kv * 1(|tau_raw| within limits)
    """
    tau_raw = self.act_kp * (q_target - qj) - self.act_kv * vj
    tau_act = torch.clamp(tau_raw, self.act_fmin, self.act_fmax) * self.act_gear
    unsat = ((tau_raw > self.act_fmin) & (tau_raw < self.act_fmax)).to(qj.dtype)
    tau_pass = -self.dof_damping * vj - self.jnt_stiffness * (qj - self.jnt_springref)
    B_j = self.dof_damping + self.act_kv * (self.act_gear**2) * unsat
    return tau_act, tau_pass, B_j

  def forward_dynamics(
    self,
    root_quat: torch.Tensor,
    v_b: torch.Tensor,
    w_b: torch.Tensor,
    qj: torch.Tensor,
    vj: torch.Tensor,
    tau_joint: torch.Tensor,
    cand_wrenches_w: torch.Tensor | None = None,
    root_res_wrench_b: torch.Tensor | None = None,
    implicit_damping: torch.Tensor | None = None,
    dt_implicit: float = 0.0,
    torso_com: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact floating-base ABA computing (a_root_spatial_b, alpha_root_b, qdd).

    Args:
      root_quat: (..., 4) wxyz unit quaternion of root link.
      v_b: (..., 3) root linear velocity in root body frame.
      w_b: (..., 3) root angular velocity in root body frame.
      qj: (..., J) joint positions.
      vj: (..., J) joint velocities.
      tau_joint: (..., J) total generalized joint torque (act + pass + res_joint).
      cand_wrenches_w: (..., C, 6) external wrenches [F_w(3), n_b_w(3)] in world frame
        about each candidate link origin, or None for zero contact wrenches.
      root_res_wrench_b: (..., 6) residual spatial wrench [F_b(3), n_b(3)] on root
        expressed in root body frame (NOTE: force-first ordering matching wrench layout),
        or None.
      implicit_damping: (..., J) diagonal damping B_j for implicit solve, or None.
      dt_implicit: timestep Delta for (M + Delta * B) solve (0.0 for explicit M).
      torso_com: (..., 3) per-env body_ipos of `com_body_name` (torso_link), or None
        to use nominal MJCF body_ipos.

    Returns:
      a_root_spatial_b: (..., 3) root spatial linear accel in root body frame
        (= R_0^T @ dv_world/dt = dv_b/dt + w_b x v_b).
      alpha_root_b: (..., 3) root angular acceleration in root body frame.
      qdd: (..., J) joint accelerations.
    """
    batch_shape = qj.shape[:-1]
    R0 = matrix_from_quat(root_quat)

    # Effective armature = dof_armature + dt_implicit * B_j
    arm_eff = self.dof_armature
    if implicit_damping is not None and dt_implicit > 0.0:
      arm_eff = arm_eff + dt_implicit * implicit_damping

    # --- Pass 1: Forward kinematics, spatial velocities, bias forces ---
    R_list: list[torch.Tensor] = [R0]
    E_list: list[torch.Tensor | None] = [None]
    r_list: list[torch.Tensor | None] = [None]
    v_list: list[torch.Tensor] = [torch.cat([w_b, v_b], dim=-1)]
    c_list: list[torch.Tensor] = [torch.zeros_like(v_list[0])]

    IA_list: list[torch.Tensor] = []
    pA_list: list[torch.Tensor] = []

    # Helper to fetch spatial inertia for body k (with optional randomized torso CoM)
    def _body_inertia(k: int) -> torch.Tensor:
      if torso_com is not None and k == self.com_body_local_idx:
        return _spatial_inertia_from_com(
          self.body_mass[k].expand(batch_shape),
          self.body_I_com[k].expand(*batch_shape, 3, 3),
          torso_com,
        )
      return self.body_I_spatial[k].expand(*batch_shape, 6, 6)

    # External wrench on root (body 0) in Featherstone [moment; force] body frame
    f_ext_0 = torch.zeros(*batch_shape, 6, device=qj.device, dtype=qj.dtype)
    if cand_wrenches_w is not None and self._body_to_cand[0] >= 0:
      c0 = self._body_to_cand[0]
      F0_b = torch.einsum("...ji,...j->...i", R0, cand_wrenches_w[..., c0, :3])
      n0_b = torch.einsum("...ji,...j->...i", R0, cand_wrenches_w[..., c0, 3:6])
      f_ext_0 = f_ext_0 + torch.cat([n0_b, F0_b], dim=-1)
    if root_res_wrench_b is not None:
      # root_res_wrench_b is [F_b(3), n_b(3)] -> convert to Featherstone [n_b(3), F_b(3)]
      f_ext_0 = f_ext_0 + torch.cat(
        [root_res_wrench_b[..., 3:6], root_res_wrench_b[..., :3]], dim=-1
      )

    I0 = _body_inertia(0)
    IA_list.append(I0)
    h0 = torch.einsum("...ij,...j->...i", I0, v_list[0])
    pA_list.append(_spatial_cross_force(v_list[0], h0) - f_ext_0)

    for k in range(1, self.num_bodies):
      p = self.parent_idx[k]
      jcol = self.body_joint_col[k]
      if jcol >= 0:
        theta = qj[..., jcol] - self.jnt_qpos0[k]
        R_rot = _rodrigues_matrix(self.jnt_axis[k], theta)
        R_p_k = torch.matmul(self.body_rot_off[k], R_rot)
        E_k = R_p_k.transpose(-1, -2)
        r_k = self.anchor_in_parent[k] - torch.einsum(
          "...ij,j->...i", R_p_k, self.jnt_anchor[k]
        )
        v_j = self.motion_subspace[k] * vj[..., jcol : jcol + 1]
      else:
        R_p_k = self.body_rot_off[k].expand_as(R_list[p])
        E_k = R_p_k.transpose(-1, -2)
        r_k = self.body_pos[k].expand(*batch_shape, 3)
        v_j = torch.zeros_like(v_list[p])

      R_k = torch.matmul(R_list[p], R_p_k)
      v_k = _spatial_motion_apply(E_k, r_k, v_list[p]) + v_j
      c_k = _spatial_cross_motion(v_k, v_j) if jcol >= 0 else torch.zeros_like(v_k)

      Ik = _body_inertia(k)
      hk = torch.einsum("...ij,...j->...i", Ik, v_k)
      pA_k = _spatial_cross_force(v_k, hk)

      c_idx = self._body_to_cand[k]
      if cand_wrenches_w is not None and c_idx >= 0:
        Fk_b = torch.einsum("...ji,...j->...i", R_k, cand_wrenches_w[..., c_idx, :3])
        nk_b = torch.einsum("...ji,...j->...i", R_k, cand_wrenches_w[..., c_idx, 3:6])
        pA_k = pA_k - torch.cat([nk_b, Fk_b], dim=-1)

      R_list.append(R_k)
      E_list.append(E_k)
      r_list.append(r_k)
      v_list.append(v_k)
      c_list.append(c_k)
      IA_list.append(Ik)
      pA_list.append(pA_k)

    # --- Pass 2: Backward articulated-body inertia & bias force elimination ---
    U_list: list[torch.Tensor | None] = [None] * self.num_bodies
    D_list: list[torch.Tensor | None] = [None] * self.num_bodies
    u_list: list[torch.Tensor | None] = [None] * self.num_bodies

    for k in range(self.num_bodies - 1, 0, -1):
      p = self.parent_idx[k]
      jcol = self.body_joint_col[k]
      E_k = E_list[k]
      r_k = r_list[k]
      assert E_k is not None and r_k is not None
      IA_k = IA_list[k]
      pA_k = pA_list[k]

      if jcol >= 0:
        S_k = self.motion_subspace[k]
        U_k = torch.einsum("...ij,j->...i", IA_k, S_k)
        D_k = (U_k * S_k).sum(dim=-1) + arm_eff[..., jcol]
        u_k = tau_joint[..., jcol] - (pA_k * S_k).sum(dim=-1)

        inv_D = 1.0 / D_k.clamp_min(1e-8)
        Ia = IA_k - (U_k.unsqueeze(-1) * U_k.unsqueeze(-2)) * inv_D[..., None, None]
        pa = (
          pA_k
          + torch.einsum("...ij,...j->...i", Ia, c_list[k])
          + U_k * (u_k * inv_D).unsqueeze(-1)
        )
        U_list[k] = U_k
        D_list[k] = inv_D
        u_list[k] = u_k
      else:
        Ia = IA_k
        pa = pA_k

      IA_list[p] = IA_list[p] + _spatial_inertia_transform(E_k, r_k, Ia)
      pA_list[p] = pA_list[p] + _spatial_force_apply(E_k, r_k, pa)

    # --- Root 6x6 solve (relative to free fall) ---
    a_prime_0 = _solve_spd_6x6(IA_list[0], -pA_list[0])

    # True root spatial acceleration adds gravity [0; R0^T g_w].
    # In Featherstone ABA, a_prime_0[3:] + R0^T g_w is dv_b/dt (body-frame derivative).
    # Classical acceleration R0^T (dv_w/dt) adds the rotating-frame term w_b x v_b.
    g_root = torch.einsum("...ji,j->...i", R0, self.gravity_w)
    alpha_root_b = a_prime_0[..., :3]
    a_root_classical_b = a_prime_0[..., 3:] + g_root + torch.linalg.cross(w_b, v_b, dim=-1)

    # --- Pass 3: Forward joint accelerations ---
    a_prime_list: list[torch.Tensor] = [a_prime_0]
    qdd_cols: list[torch.Tensor | None] = [None] * self.num_joints

    for k in range(1, self.num_bodies):
      p = self.parent_idx[k]
      jcol = self.body_joint_col[k]
      E_k = E_list[k]
      r_k = r_list[k]
      assert E_k is not None and r_k is not None
      a_p = _spatial_motion_apply(E_k, r_k, a_prime_list[p]) + c_list[k]
      if jcol >= 0:
        U_k = U_list[k]
        inv_D = D_list[k]
        u_k = u_list[k]
        assert U_k is not None and inv_D is not None and u_k is not None
        qdd_j = (u_k - (U_k * a_p).sum(dim=-1)) * inv_D
        qdd_cols[jcol] = qdd_j
        a_k = a_p + self.motion_subspace[k] * qdd_j.unsqueeze(-1)
      else:
        a_k = a_p
      a_prime_list.append(a_k)

    qdd = torch.stack(qdd_cols, dim=-1)  # type: ignore[arg-type]
    return a_root_classical_b, alpha_root_b, qdd

  def integrate_substep(
    self,
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    v_b: torch.Tensor,
    w_b: torch.Tensor,
    qj: torch.Tensor,
    vj: torch.Tensor,
    q_target: torch.Tensor,
    cand_wrenches_w: torch.Tensor | None,
    tau_res: torch.Tensor | None,
    dt: float,
    torso_com: torch.Tensor | None = None,
  ) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
  ]:
    """One semi-implicit Euler substep matching DynaMimic Eq. (4)-(5) & MuJoCo implicitfast.

    Args:
      root_pos (..., 3), root_quat (..., 4) wxyz,
      v_b (..., 3), w_b (..., 3) in current root body frame,
      qj (..., J), vj (..., J),
      q_target (..., J): PD setpoint (proc action),
      cand_wrenches_w (..., C, 6): mean contact wrenches [F_w(3), n_b_w(3)],
      tau_res (..., 6 + J): generalized residual [F_root_b(3), n_root_b(3), tau_res_j(J)],
      dt: integration substep (e.g. 0.01 s in DynaMimic, 0.005 s for MuJoCo parity),
      torso_com (..., 3): per-env torso CoM body_ipos, or None.

    Returns:
      (next_root_pos, next_root_quat, next_v_b, next_w_b, next_qj, next_vj)
    """
    if self.use_warp and qj.is_cuda and qj.dtype == torch.float32:
      from dynamimic.physics.warp_aba import warp_aba_integrate_substep

      return warp_aba_integrate_substep(
        self._get_warp_cache(qj.device),
        root_pos=root_pos,
        root_quat=root_quat,
        v_b=v_b,
        w_b=w_b,
        qj=qj,
        vj=vj,
        q_target=q_target,
        cand_wrenches_w=cand_wrenches_w,
        tau_res=tau_res,
        dt=dt,
        torso_com=torso_com,
      )

    tau_act, tau_pass, B_j = self.compute_actuator_and_passive(qj, vj, q_target)
    tau_joint = tau_act + tau_pass
    root_res = None
    if tau_res is not None:
      root_res = tau_res[..., :6]
      tau_joint = tau_joint + tau_res[..., 6:]

    a_root_spatial_b, alpha_root_b, qdd = self.forward_dynamics(
      root_quat=root_quat,
      v_b=v_b,
      w_b=w_b,
      qj=qj,
      vj=vj,
      tau_joint=tau_joint,
      cand_wrenches_w=cand_wrenches_w,
      root_res_wrench_b=root_res,
      implicit_damping=B_j,
      dt_implicit=dt,
      torso_com=torso_com,
    )

    # Advance velocities (world linear vel, body angular vel, joint vel)
    v_w = quat_apply(root_quat, v_b)
    a_w = quat_apply(root_quat, a_root_spatial_b)
    next_v_w = v_w + dt * a_w
    next_w_b = w_b + dt * alpha_root_b
    next_vj = vj + dt * qdd

    # Semi-implicit configuration update Q^(i+1) = Q^(i) (+) (dt * v^(i+1))
    next_root_pos = root_pos + dt * next_v_w
    next_w_w = quat_apply(root_quat, next_w_b)
    next_root_quat = quat_integrate(root_quat, next_w_w, dt)
    next_qj = qj + dt * next_vj

    # Express next root linear velocity in the NEW root body frame
    # (note: next_w_b rotated by exp(next_w_b * dt)^T equals next_w_b identically)
    next_v_b = quat_apply_inverse(next_root_quat, next_v_w)

    return next_root_pos, next_root_quat, next_v_b, next_w_b, next_qj, next_vj
