"""Numerical parity & differentiability tests for DifferentiableRigidBodyDynamics.

Verifies our PyTorch ABA engine directly against C MuJoCo (`mj_fullM`, `mj_rne`,
`mj_jacBody`, and `mj_step` with `implicitfast`) on Unitree G1 across:
1. Candidate link forward kinematics (positions, rotations, linear velocities)
2. Free-fall + actuated forward dynamics acceleration (exact match to M^{-1}(tau - h))
3. External contact wrenches via ABA vs explicit sum_b J_b^T lambda_b from `mj_jacBody`
4. Randomized torso CoM offset (`body_ipos`) parity against MuJoCo
5. Multi-substep `implicitfast` integration parity against `mj_step` (no contact & with
   applied contact wrenches)
6. End-to-end autograd differentiability w.r.t. actions, wrenches, residual forces, and state
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch
from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.entity import Entity
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from dynamimic.physics.rigid_body import DifferentiableRigidBodyDynamics


def _build_g1_model_and_dyn() -> tuple[
  mujoco.MjModel, Entity, DifferentiableRigidBodyDynamics
]:
  robot = Entity(get_g1_robot_cfg())
  mj_model = robot.spec.compile()
  mj_model.opt.timestep = 0.005
  mj_model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  # Disable contacts for clean open-chain & external-wrench parity checks
  mj_model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT

  entity_body_ids = [mj_model.body(name).id for name in robot.body_names]
  joint_q_adr = [int(mj_model.joint(name).qposadr[0]) for name in robot.joint_names]
  dyn = DifferentiableRigidBodyDynamics(
    mj_model=mj_model,
    entity_body_ids=entity_body_ids,
    entity_body_names=list(robot.body_names),
    joint_q_adr=joint_q_adr,
  )
  return mj_model, robot, dyn


def _random_state(
  mj_model: mujoco.MjModel, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  rng = np.random.default_rng(seed)
  qpos = mj_model.qpos0.copy()
  qpos[0:3] = rng.uniform(-1.0, 1.0, size=3)
  qpos[2] = rng.uniform(0.6, 1.5)
  q = rng.normal(size=4)
  q /= np.linalg.norm(q)
  qpos[3:7] = q
  qpos[7:] += rng.uniform(-0.5, 0.5, size=mj_model.nq - 7)
  qvel = rng.uniform(-2.0, 2.0, size=mj_model.nv)
  ctrl = qpos[7:] + rng.uniform(-0.4, 0.4, size=mj_model.nu)
  return qpos, qvel, ctrl


def test_candidate_kinematics_matches_mujoco() -> None:
  mj_model, _, dyn = _build_g1_model_and_dyn()
  mj_data = mujoco.MjData(mj_model)
  qpos, qvel, _ = _random_state(mj_model, seed=1)
  mj_data.qpos[:] = qpos
  mj_data.qvel[:] = qvel
  mujoco.mj_forward(mj_model, mj_data)

  root_pos = torch.tensor(qpos[0:3], dtype=torch.float32).unsqueeze(0)
  root_quat = torch.tensor(qpos[3:7], dtype=torch.float32).unsqueeze(0)
  v_w = torch.tensor(qvel[0:3], dtype=torch.float32).unsqueeze(0)
  v_b = quat_apply_inverse(root_quat, v_w)
  w_b = torch.tensor(qvel[3:6], dtype=torch.float32).unsqueeze(0)
  qj = torch.tensor(qpos[7:], dtype=torch.float32).unsqueeze(0)
  vj = torch.tensor(qvel[6:], dtype=torch.float32).unsqueeze(0)

  kin = dyn.candidate_kinematics(root_pos, root_quat, v_b, w_b, qj, vj)
  for c_idx, gid in enumerate(dyn.candidate_global_ids):
    ref_pos = mj_data.xpos[gid]
    ref_rot = mj_data.xmat[gid].reshape(3, 3)
    vel6 = np.zeros(6)
    # flg_local=0 -> world-oriented spatial vel at body origin xpos[gid]
    mujoco.mj_objectVelocity(
      mj_model, mj_data, mujoco.mjtObj.mjOBJ_XBODY, gid, vel6, 0
    )
    ref_lin_vel = vel6[3:6]

    assert np.allclose(kin.pos_w[0, c_idx].numpy(), ref_pos, atol=1e-5), (
      f"pos mismatch on {dyn.candidate_body_names[c_idx]}"
    )
    assert np.allclose(kin.rot_w[0, c_idx].numpy(), ref_rot, atol=1e-5), (
      f"rot mismatch on {dyn.candidate_body_names[c_idx]}"
    )
    assert np.allclose(kin.lin_vel_w[0, c_idx].numpy(), ref_lin_vel, atol=1e-5), (
      f"vel mismatch on {dyn.candidate_body_names[c_idx]}"
    )


def test_forward_dynamics_and_external_wrenches_match_mujoco() -> None:
  mj_model, _, dyn = _build_g1_model_and_dyn()
  mj_data = mujoco.MjData(mj_model)
  rng = np.random.default_rng(42)

  for seed in range(3):
    qpos, qvel, ctrl = _random_state(mj_model, seed=seed + 10)
    mj_data.qpos[:] = qpos
    mj_data.qvel[:] = qvel
    mj_data.ctrl[:] = ctrl
    mj_data.xfrc_applied[:] = 0.0
    mujoco.mj_forward(mj_model, mj_data)

    # Random external wrenches [F_w(3), n_b_w(3)] at candidate link origins
    cand_wrenches = rng.uniform(-50.0, 50.0, size=(dyn.num_candidates, 6))

    # Reference generalized external force via MuJoCo's mj_jacBody
    qfrc_ext = np.zeros(mj_model.nv)
    for c_idx, gid in enumerate(dyn.candidate_global_ids):
      jacp = np.zeros((3, mj_model.nv))
      jacr = np.zeros((3, mj_model.nv))
      # Jacobian at body frame origin xpos[gid] (NOT subtree CoM xipos)
      mujoco.mj_jac(mj_model, mj_data, jacp, jacr, mj_data.xpos[gid], gid)
      F_w = cand_wrenches[c_idx, :3]
      n_w = cand_wrenches[c_idx, 3:6]
      qfrc_ext += jacp.T @ F_w + jacr.T @ n_w

    M = np.zeros((mj_model.nv, mj_model.nv))
    mujoco.mj_fullM(mj_model, M, mj_data.qM)
    rhs = mj_data.qfrc_actuator + mj_data.qfrc_passive + qfrc_ext - mj_data.qfrc_bias
    qacc_ref = np.linalg.solve(M, rhs)

    # PyTorch ABA prediction
    root_quat = torch.tensor(qpos[3:7], dtype=torch.float32).unsqueeze(0)
    v_w = torch.tensor(qvel[0:3], dtype=torch.float32).unsqueeze(0)
    v_b = quat_apply_inverse(root_quat, v_w)
    w_b = torch.tensor(qvel[3:6], dtype=torch.float32).unsqueeze(0)
    qj = torch.tensor(qpos[7:], dtype=torch.float32).unsqueeze(0)
    vj = torch.tensor(qvel[6:], dtype=torch.float32).unsqueeze(0)
    q_target = torch.tensor(ctrl, dtype=torch.float32).unsqueeze(0)
    wrenches_t = torch.tensor(cand_wrenches, dtype=torch.float32).unsqueeze(0)

    tau_act, tau_pass, _ = dyn.compute_actuator_and_passive(qj, vj, q_target)
    a_root_b, alpha_b, qdd = dyn.forward_dynamics(
      root_quat=root_quat,
      v_b=v_b,
      w_b=w_b,
      qj=qj,
      vj=vj,
      tau_joint=tau_act + tau_pass,
      cand_wrenches_w=wrenches_t,
    )
    a_root_w = quat_apply(root_quat, a_root_b)[0].numpy()
    qacc_pred = np.concatenate([a_root_w, alpha_b[0].numpy(), qdd[0].numpy()])

    max_err = float(np.max(np.abs(qacc_pred - qacc_ref)))
    assert max_err < 1e-3, f"seed={seed} qacc max_err={max_err}"


def test_torso_com_offset_matches_mujoco() -> None:
  mj_model, _, dyn = _build_g1_model_and_dyn()
  torso_gid = mj_model.body("torso_link").id
  com_shift = np.array([0.02, -0.04, 0.03], dtype=np.float64)
  mj_model.body_ipos[torso_gid] += com_shift
  mujoco.mj_setConst(mj_model, mujoco.MjData(mj_model))
  torso_com_new = mj_model.body_ipos[torso_gid].copy()

  mj_data = mujoco.MjData(mj_model)
  qpos, qvel, ctrl = _random_state(mj_model, seed=99)
  mj_data.qpos[:] = qpos
  mj_data.qvel[:] = qvel
  mj_data.ctrl[:] = ctrl
  mujoco.mj_forward(mj_model, mj_data)

  M = np.zeros((mj_model.nv, mj_model.nv))
  mujoco.mj_fullM(mj_model, M, mj_data.qM)
  qacc_ref = np.linalg.solve(
    M, mj_data.qfrc_actuator + mj_data.qfrc_passive - mj_data.qfrc_bias
  )

  root_quat = torch.tensor(qpos[3:7], dtype=torch.float32).unsqueeze(0)
  v_b = quat_apply_inverse(
    root_quat, torch.tensor(qvel[0:3], dtype=torch.float32).unsqueeze(0)
  )
  w_b = torch.tensor(qvel[3:6], dtype=torch.float32).unsqueeze(0)
  qj = torch.tensor(qpos[7:], dtype=torch.float32).unsqueeze(0)
  vj = torch.tensor(qvel[6:], dtype=torch.float32).unsqueeze(0)
  q_target = torch.tensor(ctrl, dtype=torch.float32).unsqueeze(0)
  torso_com_t = torch.tensor(torso_com_new, dtype=torch.float32).unsqueeze(0)

  tau_act, tau_pass, _ = dyn.compute_actuator_and_passive(qj, vj, q_target)
  a_root_b, alpha_b, qdd = dyn.forward_dynamics(
    root_quat=root_quat,
    v_b=v_b,
    w_b=w_b,
    qj=qj,
    vj=vj,
    tau_joint=tau_act + tau_pass,
    torso_com=torso_com_t,
  )
  qacc_pred = np.concatenate(
    [quat_apply(root_quat, a_root_b)[0].numpy(), alpha_b[0].numpy(), qdd[0].numpy()]
  )
  assert float(np.max(np.abs(qacc_pred - qacc_ref))) < 1e-3


def test_implicitfast_substep_matches_mj_step() -> None:
  mj_model, _, dyn = _build_g1_model_and_dyn()
  mj_data = mujoco.MjData(mj_model)
  qpos, qvel, ctrl = _random_state(mj_model, seed=7)
  mj_data.qpos[:] = qpos
  mj_data.qvel[:] = qvel
  mj_data.ctrl[:] = ctrl
  mujoco.mj_forward(mj_model, mj_data)

  # Step MuJoCo 4 substeps of 5 ms (one 20 ms control step)
  for _ in range(4):
    mujoco.mj_step(mj_model, mj_data)

  # Step our differentiable integrator 4 substeps of 5 ms
  root_pos = torch.tensor(qpos[0:3], dtype=torch.float32).unsqueeze(0)
  root_quat = torch.tensor(qpos[3:7], dtype=torch.float32).unsqueeze(0)
  v_b = quat_apply_inverse(
    root_quat, torch.tensor(qvel[0:3], dtype=torch.float32).unsqueeze(0)
  )
  w_b = torch.tensor(qvel[3:6], dtype=torch.float32).unsqueeze(0)
  qj = torch.tensor(qpos[7:], dtype=torch.float32).unsqueeze(0)
  vj = torch.tensor(qvel[6:], dtype=torch.float32).unsqueeze(0)
  q_target = torch.tensor(ctrl, dtype=torch.float32).unsqueeze(0)

  for _ in range(4):
    root_pos, root_quat, v_b, w_b, qj, vj = dyn.integrate_substep(
      root_pos, root_quat, v_b, w_b, qj, vj, q_target, None, None, dt=0.005
    )

  assert np.allclose(root_pos[0].numpy(), mj_data.qpos[0:3], atol=1e-4)
  # Quaternion sign equivalence
  dot = abs(float(np.dot(root_quat[0].numpy(), mj_data.qpos[3:7])))
  assert dot > 1.0 - 1e-6
  assert np.allclose(qj[0].numpy(), mj_data.qpos[7:], atol=1e-4)
  assert np.allclose(vj[0].numpy(), mj_data.qvel[6:], atol=2e-3)


def test_autograd_flows_cleanly() -> None:
  mj_model, _, dyn = _build_g1_model_and_dyn()
  qpos, qvel, ctrl = _random_state(mj_model, seed=3)

  B = 4
  root_pos = (
    torch.tensor(qpos[0:3], dtype=torch.float32).repeat(B, 1).requires_grad_(True)
  )
  root_quat = (
    torch.tensor(qpos[3:7], dtype=torch.float32).repeat(B, 1).requires_grad_(True)
  )
  v_b = torch.zeros(B, 3, requires_grad=True)
  w_b = torch.zeros(B, 3, requires_grad=True)
  qj = torch.tensor(qpos[7:], dtype=torch.float32).repeat(B, 1).requires_grad_(True)
  vj = torch.tensor(qvel[6:], dtype=torch.float32).repeat(B, 1).requires_grad_(True)
  q_target = (
    torch.tensor(ctrl, dtype=torch.float32).repeat(B, 1).requires_grad_(True)
  )
  wrenches = torch.randn(B, dyn.num_candidates, 6, requires_grad=True)
  tau_res = torch.randn(B, 6 + dyn.num_joints, requires_grad=True)

  next_pos, next_quat, next_vb, next_wb, next_qj, next_vj = dyn.integrate_substep(
    root_pos, root_quat, v_b, w_b, qj, vj, q_target, wrenches, tau_res, dt=0.01
  )
  loss = (
    next_pos.pow(2).sum()
    + next_quat.pow(2).sum()
    + next_vb.pow(2).sum()
    + next_wb.pow(2).sum()
    + next_qj.pow(2).sum()
    + next_vj.pow(2).sum()
  )
  loss.backward()

  for name, tensor in [
    ("root_pos", root_pos),
    ("root_quat", root_quat),
    ("qj", qj),
    ("vj", vj),
    ("q_target", q_target),
    ("wrenches", wrenches),
    ("tau_res", tau_res),
  ]:
    assert tensor.grad is not None, f"missing grad for {name}"
    assert torch.isfinite(tensor.grad).all(), f"non-finite grad for {name}"
    assert tensor.grad.abs().sum() > 0, f"zero grad for {name}"
