"""Parity, exact reverse-mode AD gradient, CUDA-graph, and benchmark tests for Warp ABA."""

from __future__ import annotations

import os
import time

import pytest
import torch
from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.entity import Entity

from dynamimic.physics.rigid_body import DifferentiableRigidBodyDynamics
from dynamimic.physics.warp_aba import (
  WarpRBDCache,
  warp_aba_integrate_substep,
  warp_candidate_kinematics,
)


def _build_g1_rbd(device: str) -> DifferentiableRigidBodyDynamics:
  robot = Entity(get_g1_robot_cfg())
  mj_model = robot.spec.compile()
  rbd = DifferentiableRigidBodyDynamics(
    mj_model=mj_model,
    entity_body_ids=[mj_model.body(name).id for name in robot.body_names],
    entity_body_names=list(robot.body_names),
    joint_q_adr=[int(mj_model.joint(name).qposadr[0]) for name in robot.joint_names],
  ).to(device)
  return rbd


def _random_inputs(B: int, nj: int, nc: int, device: str, seed: int = 0):
  g = torch.Generator(device="cpu").manual_seed(seed)
  root_pos = torch.randn((B, 3), generator=g).to(device)
  root_pos[:, 2] = 0.8 + 0.1 * root_pos[:, 2]
  q_raw = torch.randn((B, 4), generator=g).to(device)
  root_quat = q_raw / q_raw.norm(dim=-1, keepdim=True)
  v_b = 0.5 * torch.randn((B, 3), generator=g).to(device)
  w_b = 0.5 * torch.randn((B, 3), generator=g).to(device)
  qj = 0.3 * torch.randn((B, nj), generator=g).to(device)
  vj = 0.5 * torch.randn((B, nj), generator=g).to(device)
  q_target = 0.3 * torch.randn((B, nj), generator=g).to(device)
  wrenches = torch.cat(
    [
      50.0 * torch.randn((B, nc, 3), generator=g),
      2.0 * torch.randn((B, nc, 3), generator=g),
    ],
    dim=-1,
  ).to(device)
  tau_res = 2.0 * torch.randn((B, 6 + nj), generator=g).to(device)
  torso_com = 0.02 * torch.randn((B, 3), generator=g).to(device)
  return root_pos, root_quat, v_b, w_b, qj, vj, q_target, wrenches, tau_res, torso_com


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Warp GPU kernels")
def test_warp_candidate_kinematics_forward_and_backward_parity():
  device = "cuda:0"
  rbd = _build_g1_rbd(device)
  cache = WarpRBDCache.from_rbd(rbd, torch.device(device))
  rp, rq, vb, wb, qj, vj, _, _, _, _ = _random_inputs(16, rbd.num_joints, rbd.num_candidates, device)

  # Reference PyTorch
  rbd.use_warp = False
  ref_in = [x.detach().clone().requires_grad_(True) for x in (rp, rq, vb, wb, qj, vj)]
  kin_ref = rbd.candidate_kinematics(*ref_in)
  g_pos = torch.randn_like(kin_ref.pos_w)
  g_vel = torch.randn_like(kin_ref.lin_vel_w)
  g_rot = torch.randn_like(kin_ref.rot_w)
  loss_ref = (kin_ref.pos_w * g_pos).sum() + (kin_ref.lin_vel_w * g_vel).sum() + (kin_ref.rot_w * g_rot).sum()
  loss_ref.backward()

  # Warp GPU kernel
  wp_in = [x.detach().clone().requires_grad_(True) for x in (rp, rq, vb, wb, qj, vj)]
  w_pos, w_vel, w_rot = warp_candidate_kinematics(cache, *wp_in)
  loss_wp = (w_pos * g_pos).sum() + (w_vel * g_vel).sum() + (w_rot * g_rot).sum()
  loss_wp.backward()

  assert torch.allclose(w_pos, kin_ref.pos_w, atol=1e-5, rtol=1e-5)
  assert torch.allclose(w_vel, kin_ref.lin_vel_w, atol=1e-5, rtol=1e-5)
  assert torch.allclose(w_rot, kin_ref.rot_w, atol=1e-5, rtol=1e-5)

  names = ["root_pos", "root_quat", "v_b", "w_b", "qj", "vj"]
  for name, r, w in zip(names, ref_in, wp_in, strict=True):
    max_err = (w.grad - r.grad).abs().max().item()
    assert torch.allclose(w.grad, r.grad, atol=2e-4, rtol=1e-4), (
      f"cand_kin grad mismatch for {name}: max_err={max_err}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Warp GPU kernels")
def test_warp_aba_substep_forward_and_backward_parity():
  device = "cuda:0"
  rbd = _build_g1_rbd(device)
  cache = WarpRBDCache.from_rbd(rbd, torch.device(device))
  inputs = _random_inputs(16, rbd.num_joints, rbd.num_candidates, device, seed=7)
  dt = 0.01

  # Reference PyTorch
  rbd.use_warp = False
  ref_in = [x.detach().clone().requires_grad_(True) for x in inputs]
  ref_out = rbd.integrate_substep(
    root_pos=ref_in[0],
    root_quat=ref_in[1],
    v_b=ref_in[2],
    w_b=ref_in[3],
    qj=ref_in[4],
    vj=ref_in[5],
    q_target=ref_in[6],
    cand_wrenches_w=ref_in[7],
    tau_res=ref_in[8],
    dt=dt,
    torso_com=ref_in[9],
  )
  weights = [torch.randn_like(o) for o in ref_out]
  loss_ref = sum((o * w).sum() for o, w in zip(ref_out, weights, strict=True))
  loss_ref.backward()

  # Warp GPU kernel
  wp_in = [x.detach().clone().requires_grad_(True) for x in inputs]
  wp_out = warp_aba_integrate_substep(
    cache,
    root_pos=wp_in[0],
    root_quat=wp_in[1],
    v_b=wp_in[2],
    w_b=wp_in[3],
    qj=wp_in[4],
    vj=wp_in[5],
    q_target=wp_in[6],
    cand_wrenches_w=wp_in[7],
    tau_res=wp_in[8],
    dt=dt,
    torso_com=wp_in[9],
  )
  loss_wp = sum((o * w).sum() for o, w in zip(wp_out, weights, strict=True))
  loss_wp.backward()

  out_names = ["next_p", "next_q", "next_vb", "next_wb", "next_qj", "next_vj"]
  for name, ro, wo in zip(out_names, ref_out, wp_out, strict=True):
    err = (wo - ro).abs().max().item()
    assert torch.allclose(wo, ro, atol=2e-5, rtol=2e-4), (
      f"ABA fwd mismatch for {name}: max_err={err}"
    )

  in_names = [
    "root_pos", "root_quat", "v_b", "w_b", "qj", "vj",
    "q_target", "wrenches", "tau_res", "torso_com",
  ]
  for name, ri, wi in zip(in_names, ref_in, wp_in, strict=True):
    err = (wi.grad - ri.grad).abs().max().item()
    assert torch.allclose(wi.grad, ri.grad, atol=5e-3, rtol=2e-3), (
      f"ABA grad mismatch for {name}: max_err={err}, ref_max={ri.grad.abs().max().item()}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Warp GPU kernels")
def test_warp_aba_cuda_graph_and_speed():
  device = "cuda:0"
  rbd = _build_g1_rbd(device)
  cache = WarpRBDCache.from_rbd(rbd, torch.device(device))
  B = 4096
  inputs = [
    x.detach().clone().requires_grad_(True)
    for x in _random_inputs(B, rbd.num_joints, rbd.num_candidates, device, seed=11)
  ]

  def _step():
    for x in inputs:
      x.grad = None
    out = warp_aba_integrate_substep(
      cache, *inputs[:7], inputs[7], inputs[8], 0.01, inputs[9]
    )
    loss = sum(o.pow(2).mean() for o in out)
    loss.backward()
    return loss

  # Warmup on capture stream
  stream = torch.cuda.Stream(device)
  stream.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(stream):
    for _ in range(3):
      _step()
  torch.cuda.current_stream().wait_stream(stream)

  # Capture into PyTorch CUDA Graph
  g = torch.cuda.CUDAGraph()
  with torch.cuda.graph(g, stream=stream):
    loss_buf = _step()

  torch.cuda.synchronize()
  t0 = time.perf_counter()
  for _ in range(50):
    g.replay()
  torch.cuda.synchronize()
  ms_per_step = (time.perf_counter() - t0) * 1000.0 / 50.0
  print(f"\n[BENCH] Warp ABA fwd+bwd at B={B} inside CUDA Graph: {ms_per_step:.3f} ms/substep")
  assert torch.isfinite(loss_buf)
  assert all(torch.isfinite(x.grad).all() for x in inputs)
  # Guard against catastrophic kernel regressions while tolerating shared or slower GPUs
  max_ms = float(os.environ.get("WARP_ABA_MAX_MS", "25.0"))
  assert ms_per_step < max_ms


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Warp GPU kernels")
def test_warp_aba_extreme_rollout_and_nan_guard():
  """64-substep extreme velocity rollout stays finite and _optimize_step guards NaN grads."""
  from dynamimic.learners.learner_utils import _optimize_step, build_optimizers

  device = "cuda:0"
  rbd = _build_g1_rbd(device)
  cache = WarpRBDCache.from_rbd(rbd, torch.device(device))
  rp, rq, vb, wb, qj, vj, qt, wr, tr, tc = _random_inputs(
    64, rbd.num_joints, rbd.num_candidates, device, seed=99
  )
  # Inject wild OOD velocities & huge forces simulating a dead post-termination BPTT rollout
  vb = (vb * 40.0).detach().requires_grad_(True)
  wb = (wb * 60.0).detach().requires_grad_(True)
  vj = (vj * 80.0).detach().requires_grad_(True)
  wr = (wr * 50.0).detach().requires_grad_(True)
  p, q, v, w, qj_cur, vj_cur = rp, rq, vb, wb, qj, vj
  for _ in range(64):
    p, q, v, w, qj_cur, vj_cur = warp_aba_integrate_substep(
      cache, p, q, v, w, qj_cur, vj_cur, qt, wr, tr, 0.01, tc
    )
  loss = p.pow(2).mean() + v.pow(2).mean() + vj_cur.pow(2).mean()
  loss.backward()
  assert torch.isfinite(loss)
  assert torch.isfinite(vb.grad).all() and torch.isfinite(vj.grad).all() and torch.isfinite(wr.grad).all()

  # Verify branchless NaN guard protects Adam + Muon weights
  net = torch.nn.Sequential(
    torch.nn.Linear(16, 32), torch.nn.SiLU(),
    torch.nn.Linear(32, 32), torch.nn.SiLU(),
    torch.nn.Linear(32, 8),
  ).to(device)
  opts = build_optimizers([net], lr=1e-3, device=device)
  x = torch.randn((8, 16), device=device)
  bad_loss = (net(x) * float("nan")).sum()
  _optimize_step(opts, bad_loss, list(net.parameters()), max_norm=1.0, clip_value=0.1)
  assert all(torch.isfinite(p).all() for p in net.parameters())
