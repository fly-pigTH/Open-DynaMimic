"""Unit tests for DynaMimic wrench constraints, PhysicsInformedDynamics, and terrain CNN."""

from __future__ import annotations

import torch
from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.entity import Entity

from dynamimic.physics.dynamimic_model import (
  PhysicsInformedDynamics,
  constrain_wrenches_eq3,
)
from dynamimic.physics.rigid_body import DifferentiableRigidBodyDynamics
from dynamimic.physics.terrain import (
  HeightMapField,
  TerrainGridCfg,
  TerrainHeightMapEncoder,
)
from dynamimic.representations import GenCoordRepresentation
from dynamimic.sim_context import SimContext


class _DummySpec:
  def __init__(self, name: str, dim: int):
    self.name = name
    self.dim = dim


def _make_dummy_sim_context() -> SimContext:
  specs = [_DummySpec("foot_friction", 1), _DummySpec("base_com", 3), _DummySpec("encoder_bias", 29)]
  ranges = [(0.3, 1.2)] + [(-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05)] + [(-0.01, 0.01)] * 29
  return SimContext(specs, ranges)  # type: ignore[arg-type]


def test_wrench_constraints_eq3_invariants() -> None:
  torch.manual_seed(0)
  B, K, C = 16, 4, 18
  raw_u = torch.randn(B, K, C, 6) * 5.0
  q = torch.randn(B, 4)
  q = q / q.norm(dim=-1, keepdim=True)
  mu = torch.empty(B, 1, C, 1).uniform_(0.3, 1.2)
  scales = torch.full((C, 3), 0.15)
  mg = 340.0

  w = constrain_wrenches_eq3(raw_u, q, mg, mu, scales)
  assert w.shape == (B, K, C, 6)
  F_z = w[..., 2]
  F_xy_norm = torch.linalg.norm(w[..., :2], dim=-1)
  # 1. Unilateral normal force F_z >= 0
  assert (F_z >= 0.0).all()
  # 2. Friction cone ||F_xy||_2 <= mu * F_z (with float32 relative tol)
  assert (F_xy_norm <= mu.squeeze(-1) * F_z * (1.0 + 1e-5) + 1e-4).all()
  # 3. Moments bounded by F_z * max_scale
  n_z_abs = w[..., 5].abs()
  assert (n_z_abs <= mu.squeeze(-1) * F_z * 0.15 * (1.0 + 1e-5) + 1e-4).all()


def test_wrench_heading_equivariance() -> None:
  """Rotating root yaw by +theta must rotate predicted world wrenches by +theta."""
  torch.manual_seed(1)
  B, K, C = 4, 4, 5
  raw_u = torch.randn(B, K, C, 6)
  q0 = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(B, 1)
  theta = torch.tensor(0.7)
  q_yaw = torch.tensor([[torch.cos(theta / 2), 0.0, 0.0, torch.sin(theta / 2)]]).repeat(B, 1)
  mu = torch.full((B, 1, C, 1), 0.8)
  scales = torch.full((C, 3), 0.12)

  w0 = constrain_wrenches_eq3(raw_u, q0, 340.0, mu, scales)
  w1 = constrain_wrenches_eq3(raw_u, q_yaw, 340.0, mu, scales)

  # F_z and n_z invariant under yaw rotation
  assert torch.allclose(w0[..., 2], w1[..., 2], atol=1e-5)
  assert torch.allclose(w0[..., 5], w1[..., 5], atol=1e-5)
  # Horizontal force norm invariant
  assert torch.allclose(
    w0[..., :2].norm(dim=-1), w1[..., :2].norm(dim=-1), atol=1e-4
  )
  # Check exact 2D rotation of F_xy
  c, s = torch.cos(theta), torch.sin(theta)
  fx_rot = c * w0[..., 0] - s * w0[..., 1]
  fy_rot = s * w0[..., 0] + c * w0[..., 1]
  assert torch.allclose(w1[..., 0], fx_rot, atol=1e-4)
  assert torch.allclose(w1[..., 1], fy_rot, atol=1e-4)


def test_physics_informed_dynamics_forward_and_backward() -> None:
  robot = Entity(get_g1_robot_cfg())
  mj_model = robot.spec.compile()
  rbd = DifferentiableRigidBodyDynamics(
    mj_model=mj_model,
    entity_body_ids=[mj_model.body(n).id for n in robot.body_names],
    entity_body_names=list(robot.body_names),
    joint_q_adr=[int(mj_model.joint(n).qposadr[0]) for n in robot.joint_names],
  )
  default_q = torch.zeros(rbd.num_joints)
  rep = GenCoordRepresentation(rbd.num_joints, default_q)
  rep.dt = 0.02
  sim_ctx_mod = _make_dummy_sim_context()

  for use_fd in (True, False):
    model = PhysicsInformedDynamics(
      representation=rep,
      rbd=rbd,
      sim_context=sim_ctx_mod,
      num_actions=rbd.num_joints,
      action_scale=torch.full((rbd.num_joints,), 0.25),
      action_offset=default_q,
      hidden_dims=(128, 128),
      use_link_inputs=True,
      use_forward_dynamics=use_fd,
      terrain_cfg=TerrainGridCfg(),
    )
    B = 4
    aux = torch.zeros(B, 7)
    aux[:, 2] = 0.78
    aux[:, 3] = 1.0
    rep_s = torch.zeros(B, rep.rep_state_dim)
    rep_s[:, 0] = 0.78
    rep_s[:, 3] = -1.0
    action = torch.randn(B, rbd.num_joints, requires_grad=True)
    sim_ctx = torch.zeros(B, sim_ctx_mod.output_dim)
    hfield = HeightMapField.from_box_obstacle((0.5, 0.0), (0.6, 0.8), 0.4)
    hmap = hfield.sample(aux[:, :3], aux[:, 3:7])

    next_aux, next_rep, pred_w, tau_res = model.forward_with_forces(
      rep_s, action, aux, sim_ctx, height_map=hmap
    )
    assert next_aux.shape == (B, 7)
    assert next_rep.shape == (B, rep.rep_state_dim)
    assert pred_w.shape == (B, 4, rbd.num_candidates, 6)
    assert tau_res.shape == (B, 6 + rbd.num_joints)

    loss = next_aux.pow(2).sum() + next_rep.pow(2).sum() + pred_w.pow(2).sum() + tau_res.pow(2).sum()
    loss.backward()
    assert action.grad is not None and torch.isfinite(action.grad).all()
    assert action.grad.abs().sum() > 0


def test_terrain_heightmap_differentiability() -> None:
  hfield = HeightMapField.from_terrain_profile(
    lambda x, y: 0.3 * x + 0.1 * y, extent=5.0, resolution=0.1
  )
  enc = TerrainHeightMapEncoder(grid_size=21, embed_dim=64)
  pos = torch.tensor([[0.5, 0.2, 0.8]], requires_grad=True)
  quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], requires_grad=True)
  pmap = hfield.sample(pos, quat)
  assert pmap.shape == (1, 1, 21, 21)
  # Center cell (10, 10) should be h(0.5, 0.2) - 0.8 = 0.17 - 0.8 = -0.63
  assert abs(float(pmap[0, 0, 10, 10]) - (0.3 * 0.5 + 0.1 * 0.2 - 0.8)) < 1e-4
  feat = enc(pmap)
  assert feat.shape == (1, 64)
  feat.sum().backward()
  assert pos.grad is not None and pos.grad.abs().sum() > 0
