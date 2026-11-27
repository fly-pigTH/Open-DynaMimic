"""Verify LinkWrenchSensor sign convention, gravity balance, and ground-truth replay.

Tests on a real mjlab Unitree G1 flat-ground simulation (GPU or CPU):
1. Static/standing gravity balance: sum_b F_{b,z}^* approx +mg (proves force sign!)
2. Ground-truth contact replay: feeding simulator-measured 4-substep wrenches W_t^*
   into DifferentiableRigidBodyDynamics (with tau_res = 0) reproduces MuJoCo's
   contact-rich next state s_{t+1} accurately across both 4x5ms and 2x10ms substeps!
"""

from __future__ import annotations

import torch
from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from dynamimic.physics.contact_wrench import (
  LinkWrenchSensor,
  make_candidate_wrench_sensor_cfg,
)
from dynamimic.physics.rigid_body import (
  DifferentiableRigidBodyDynamics,
  discover_collision_bodies,
)


def _make_contact_test_env(device: str) -> tuple[ManagerBasedRlEnv, list[str]]:
  robot_cfg = get_g1_robot_cfg()
  # Discover all collision bodies on G1 cleanly
  from mjlab.entity import Entity

  tmp = Entity(robot_cfg)
  tmp_model = tmp.spec.compile()
  cand_names = discover_collision_bodies(
    tmp_model,
    [tmp_model.body(n).id for n in tmp.body_names],
    list(tmp.body_names),
  )

  sensor_cfg = make_candidate_wrench_sensor_cfg(
    candidate_body_names=tuple(cand_names), decimation=4
  )
  env_cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": robot_cfg},
      sensors=(sensor_cfg,),
      num_envs=4,
    ),
    observations={
      "actor": ObservationGroupCfg(
        terms={"dummy": ObservationTermCfg(func=lambda e: e.scene["robot"].data.joint_pos)},
        concatenate_terms=True,
      )
    },
    actions={
      "joint_pos": JointPositionActionCfg(
        entity_name="robot",
        actuator_names=(".*",),
        scale=0.25,
        use_default_offset=True,
      )
    },
    sim=SimulationCfg(
      nconmax=45,
      njmax=250,
      mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20),
    ),
    decimation=4,
    episode_length_s=5.0,
  )
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  return env, cand_names


def test_standing_gravity_balance_and_gt_wrench_replay() -> None:
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env, cand_names = _make_contact_test_env(device)
  try:
    dyn = DifferentiableRigidBodyDynamics.from_env(env, candidate_body_names=cand_names)
    sensor: LinkWrenchSensor = env.scene["candidate_wrenches"]
    assert sensor.primary_names == dyn.candidate_body_names

    env.reset()
    robot = env.scene["robot"]
    zero_action = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=device)

    # Settle robot onto the floor for 25 steps (0.5 s)
    for _ in range(25):
      env.step(zero_action)

    # Check vertical force sum equals +mg within reasonable dynamic settle margin
    wrenches = sensor.last_step_wrenches  # (B, 4, C, 6)
    total_fz = wrenches[:, :, :, 2].sum(dim=-1).mean().item()
    expected_mg = dyn.weight
    print(f"[INFO] Measured total Fz={total_fz:.2f} N vs mg={expected_mg:.2f} N")
    assert total_fz > 0.7 * expected_mg and total_fz < 1.3 * expected_mg, (
      f"Unexpected Fz={total_fz:.2f} vs mg={expected_mg:.2f} (check force_sign!)"
    )

    # Now test 1-step forward-dynamics replay using ground-truth wrenches W_t^*!
    # Apply a nontrivial random action so joints and feet actively push the ground.
    torch.manual_seed(0)
    action = 0.4 * torch.randn_like(zero_action)
    q_target = (
      action * env.action_manager.get_term("joint_pos").scale
      + env.action_manager.get_term("joint_pos")._offset
    )

    # Snapshot state s_t BEFORE env.step(action)
    p0 = (robot.data.root_link_pos_w - env.scene.env_origins).clone()
    q0 = robot.data.root_link_quat_w.clone()
    v_b0 = quat_apply_inverse(q0, robot.data.root_link_lin_vel_w.clone())
    w_b0 = quat_apply_inverse(q0, robot.data.root_link_ang_vel_w.clone())
    qj0 = robot.data.joint_pos.clone()
    vj0 = robot.data.joint_vel.clone()

    env.step(action)
    W_gt = sensor.last_step_wrenches.clone()  # (B, 4, C, 6)

    # Ground-truth state s_{t+1}
    p1_gt = (robot.data.root_link_pos_w - env.scene.env_origins).clone()
    qj1_gt = robot.data.joint_pos.clone()
    vj1_gt = robot.data.joint_vel.clone()

    # Replay with exact 4 x 5 ms substeps using W_gt[:, k]
    p, q, vb, wb, qj, vj = p0, q0, v_b0, w_b0, qj0, vj0
    for k in range(4):
      p, q, vb, wb, qj, vj = dyn.integrate_substep(
        p, q, vb, wb, qj, vj, q_target, W_gt[:, k], None, dt=0.005
      )
    pos_err_4x5 = (p - p1_gt).abs().max().item()
    qj_err_4x5 = (qj - qj1_gt).abs().max().item()
    vj_err_4x5 = (vj - vj1_gt).abs().max().item()
    print(
      f"[INFO] 4x5ms GT-wrench replay max err: "
      f"root_pos={pos_err_4x5:.5f}m, qj={qj_err_4x5:.5f}rad, vj={vj_err_4x5:.4f}rad/s"
    )
    assert pos_err_4x5 < 2e-3, f"4x5ms root_pos error too high: {pos_err_4x5}"
    assert qj_err_4x5 < 5e-3, f"4x5ms qj error too high: {qj_err_4x5}"

    # Replay with DynaMimic's 2 x 10 ms substeps using mean wrenches
    p, q, vb, wb, qj, vj = p0, q0, v_b0, w_b0, qj0, vj0
    w_mean_0 = 0.5 * (W_gt[:, 0] + W_gt[:, 1])
    w_mean_1 = 0.5 * (W_gt[:, 2] + W_gt[:, 3])
    for w_bar in (w_mean_0, w_mean_1):
      p, q, vb, wb, qj, vj = dyn.integrate_substep(
        p, q, vb, wb, qj, vj, q_target, w_bar, None, dt=0.01
      )
    pos_err_2x10 = (p - p1_gt).abs().max().item()
    qj_err_2x10 = (qj - qj1_gt).abs().max().item()
    print(
      f"[INFO] 2x10ms GT-wrench replay max err: "
      f"root_pos={pos_err_2x10:.5f}m, qj={qj_err_2x10:.5f}rad"
    )
    assert pos_err_2x10 < 5e-3, f"2x10ms root_pos error too high: {pos_err_2x10}"
    assert qj_err_2x10 < 1e-2, f"2x10ms qj error too high: {qj_err_2x10}"
  finally:
    env.close()
