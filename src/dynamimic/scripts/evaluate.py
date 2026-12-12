"""DynaMimic benchmark evaluation suite (Sec. 4.1–4.3, Tables 1, 2, 5).

Evaluates a trained checkpoint directory (containing `config.json`, `world_model.pt`,
`actor.pt`) deterministically in `mjlab` (no DR, no obs noise, foot friction 1.0) on:
  1. Full LAFAN1 sequences (40 full clips):
     - Normalized return (Ret. ↑): sum_{t=1}^T r_t / (N * r_max)
     - Completion rate (Comp. ↑)
     - World-frame MPJPE (mm ↓) over B = 14 tracked links (Eq. 10)
     - Root-relative MPJPE (mm ↓)
     - Velocity error (Vel., mm/frame ↓) with dt = 0.02 s
     - Acceleration error (Acc., mm/frame^2 ↓)
     - 7-step open-loop world model prediction error (WM MSE ↓) on policy trajectories
  2. 10-second LAFAN1 segments grouped by non-foot contact x motion intensity
     (reproducing DynaMimic Table 2 & Table 5 ablation protocol!)

Runs vectorized across parallel `mjlab` environments on GPU so evaluating all 40 full
sequences + all ~800 10-second segments takes < 30 seconds!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mjlab.tasks  # noqa: F401
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends

import dynamimic.tasks  # noqa: F401
from dynamimic.physics.terrain import HeightMapField
from dynamimic.representations import extract_actor_goal
from dynamimic.runners.run_config import load_runner_cfg
from dynamimic.runners.supermimic_runner import (
  SuperMimicRunnerCfg,
  build_actor,
  build_world_model,
)
from dynamimic.tasks.task_spec import build_actor_obs_td


def _eval_segments_batched(
  env: RslRlVecEnvWrapper,
  wm,
  actor,
  cfg: SuperMimicRunnerCfg,
  segments: list[dict],
  device: str,
  height_field: HeightMapField | None = None,
  wm_eval_stride: int = 10,
  wm_horizon: int = 7,
) -> list[dict]:
  """Roll out arbitrary `(start, end)` clip segments in parallel batches on GPU."""
  base_env: ManagerBasedRlEnv = env.unwrapped
  motion_cmd = base_env.command_manager.get_term("motion")
  rep = wm.representation
  dynamics = wm.dynamics
  sim_ctx_all = wm.sim_context.read(base_env)
  max_step_reward = base_env.step_dt * sum(
    term.weight for term in base_env.cfg.rewards.values() if term.weight > 0.0
  )
  dt = base_env.step_dt  # 0.02 s

  # Loss group weights matching WorldModelLearner (for 7-step open-loop WM MSE)
  loss_group_weights = {
    name: 1.0 / getattr(cfg.wm, attr) ** 2
    for name, attr in rep.LOSS_WEIGHT_CONFIG.items()
  }

  B_env = env.num_envs
  results: list[dict] = []

  for batch_start in range(0, len(segments), B_env):
    batch_segs = segments[batch_start : batch_start + B_env]
    n_active = len(batch_segs)
    max_len = max(s["end"] - s["start"] for s in batch_segs)

    # Reset all envs deterministically to segment start frames
    env.reset()
    env_ids = torch.arange(n_active, device=device, dtype=torch.long)
    start_frames = torch.tensor(
      [s["start"] for s in batch_segs], device=device, dtype=torch.long
    )
    end_frames = torch.tensor(
      [s["end"] for s in batch_segs], device=device, dtype=torch.long
    )

    motion_cmd.set_time_steps(env_ids, start_frames)
    motion_cmd._write_reference_state_to_sim(
      env_ids,
      motion_cmd.body_pos_w[env_ids, 0],
      motion_cmd.body_quat_w[env_ids, 0],
      motion_cmd.body_lin_vel_w[env_ids, 0],
      motion_cmd.body_ang_vel_w[env_ids, 0],
      motion_cmd.joint_pos[env_ids],
      motion_cmd.joint_vel[env_ids],
    )
    base_env.sim.forward()
    motion_cmd.update_relative_body_poses()
    obs = base_env.observation_manager.compute(update_history=True)

    # Initialize deterministic history ring
    hist_len = cfg.history_length
    proprio = cfg.actor_obs == "proprio"

    def _get_sensor(cur_obs, use_proprio: bool = proprio):
      rs = rep.represent(cur_obs["full_state"])
      return rep.compute_actor_sensor(
        rs,
        sim_ctx_all,
        aux_state=rep.extract_aux_state(cur_obs["full_state"]),
        sim_actor_obs=cur_obs["actor"] if use_proprio else None,
        noisy=False,
      )

    init_sensor = _get_sensor(obs)
    history = init_sensor.unsqueeze(1).repeat(1, hist_len, 1)

    alive = torch.ones(n_active, dtype=torch.bool, device=device)
    failed = torch.zeros(n_active, dtype=torch.bool, device=device)
    exec_steps = torch.zeros(n_active, dtype=torch.long, device=device)
    rew_sum = torch.zeros(n_active, dtype=torch.float64, device=device)
    mpjpe_sum = torch.zeros(n_active, dtype=torch.float64, device=device)
    rel_mpjpe_sum = torch.zeros(n_active, dtype=torch.float64, device=device)
    vel_sum = torch.zeros(n_active, dtype=torch.float64, device=device)
    acc_sum = torch.zeros(n_active, dtype=torch.float64, device=device)
    acc_steps = torch.zeros(n_active, dtype=torch.long, device=device)

    prev_sim_vel: torch.Tensor | None = None
    prev_ref_vel: torch.Tensor | None = None
    prev_surviving: torch.Tensor | None = None

    # Record trajectory states & actions for 7-step open-loop WM MSE evaluation
    traj_states: list[torch.Tensor] = [obs["full_state"][:n_active].clone()]
    traj_actions: list[torch.Tensor] = []
    traj_alive: list[torch.Tensor] = []

    with torch.no_grad():
      for t in range(max_len - 1):
        # Stop segment naturally at end_frames - 1
        within_seg = (start_frames + t) < (end_frames - 1)
        active_now = alive & within_seg
        if not active_now.any():
          break

        actor_goal = extract_actor_goal(obs["goal"])
        actor_td = build_actor_obs_td({"motion": actor_goal}, history)
        if cfg.use_terrain and height_field is not None:
          aux_s = rep.extract_aux_state(obs["full_state"])
          actor_td.set("height_map", height_field.sample(aux_s[:, :3], aux_s[:, 3:7]))

        actions = actor(actor_td)
        traj_actions.append(actions[:n_active].clone())

        # Step simulator manually WITHOUT auto-reset corrupting state measurements!
        # Since play env has auto_reset=True, we read pre-reset reward/term from
        # step(), and note that for still-alive envs no reset happens!
        obs, rewards, dones, extras = env.step(actions)
        terminated = base_env.termination_manager.terminated[:n_active]
        time_outs = base_env.termination_manager.time_outs[:n_active]
        step_fail = terminated & ~time_outs

        # Update alive mask for envs that failed on this step
        # Note: if an env failed, mjlab auto-reset it inside env.step(), so we
        # mark failed BEFORE reading body positions and only accumulate for
        # surviving steps (or count reward up to termination).
        newly_failed = active_now & step_fail
        failed |= newly_failed
        surviving = active_now & ~step_fail
        # Record surviving (post-step) so auto-reset discontinuities are excluded from WM MSE
        traj_alive.append(surviving.clone())

        # Accumulate return on active steps (including final step's reward if surviving)
        rew_sum += torch.where(surviving, rewards[:n_active].double(), 0.0)
        exec_steps += surviving.long()

        # Tracking errors on surviving envs (exact Eq. 10 in mm)
        # Note: motion_cmd advanced by +1 inside env.step(); compare robot bodies
        # against reference bodies at the same post-step frame.
        sim_pos = motion_cmd.robot_body_pos_w[:n_active] - base_env.scene.env_origins[:n_active, None, :]
        ref_pos = motion_cmd.body_pos_w[:n_active] - base_env.scene.env_origins[:n_active, None, :]
        sim_vel = motion_cmd.robot_body_lin_vel_w[:n_active]
        ref_vel = motion_cmd.body_lin_vel_w[:n_active]

        pos_err_mm = 1000.0 * torch.linalg.norm(sim_pos - ref_pos, dim=-1).mean(dim=-1)
        # Root-relative MPJPE: subtract pelvis (body index 0) position
        rel_sim = sim_pos - sim_pos[:, 0:1, :]
        rel_ref = ref_pos - ref_pos[:, 0:1, :]
        rel_pos_err_mm = 1000.0 * torch.linalg.norm(rel_sim - rel_ref, dim=-1).mean(dim=-1)
        vel_err_mm = 1000.0 * dt * torch.linalg.norm(sim_vel - ref_vel, dim=-1).mean(dim=-1)

        mpjpe_sum += torch.where(surviving, pos_err_mm.double(), 0.0)
        rel_mpjpe_sum += torch.where(surviving, rel_pos_err_mm.double(), 0.0)
        vel_sum += torch.where(surviving, vel_err_mm.double(), 0.0)

        if (
          prev_sim_vel is not None
          and prev_ref_vel is not None
          and prev_surviving is not None
        ):
          sim_acc = dt * (sim_vel - prev_sim_vel)
          ref_acc = dt * (ref_vel - prev_ref_vel)
          acc_err_mm = 1000.0 * torch.linalg.norm(sim_acc - ref_acc, dim=-1).mean(dim=-1)
          acc_mask = surviving & prev_surviving
          acc_sum += torch.where(acc_mask, acc_err_mm.double(), 0.0)
          acc_steps += acc_mask.long()

        prev_sim_vel = sim_vel.clone()
        prev_ref_vel = ref_vel.clone()
        prev_surviving = surviving.clone()

        alive = surviving
        traj_states.append(obs["full_state"][:n_active].clone())

        # Advance deterministic sensor history
        next_sensor = _get_sensor(obs)
        if hist_len > 1:
          history = torch.cat([history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
        else:
          history = next_sensor.unsqueeze(1)

    # Compute 7-step open-loop World Model MSE on surviving windows (Sec. 4.1)
    T_rec = len(traj_actions)
    wm_mse_sum = torch.zeros(n_active, dtype=torch.float64, device=device)
    wm_mse_cnt = torch.zeros(n_active, dtype=torch.long, device=device)

    if T_rec >= wm_horizon:
      states_t = torch.stack(traj_states, dim=0)  # (T+1, n_active, state_dim)
      actions_t = torch.stack(traj_actions, dim=0)  # (T, n_active, act_dim)
      alive_t = torch.stack(traj_alive, dim=0)  # (T, n_active)
      sim_ctx_sub = sim_ctx_all[:n_active]

      with torch.no_grad():
        for t0 in range(0, T_rec - wm_horizon + 1, wm_eval_stride):
          # Window valid only if all 7 steps survived (no auto-reset discontinuity)
          valid_win = alive_t[t0 : t0 + wm_horizon].all(dim=0)
          if not valid_win.any():
            continue
          aux = rep.extract_aux_state(states_t[t0])
          rs = rep.represent(states_t[t0])
          pred_rs_list = []
          pred_aux_list = []
          for k in range(wm_horizon):
            hmap = (
              height_field.sample(aux[:, :3], aux[:, 3:7])
              if (cfg.use_terrain and height_field is not None)
              else None
            )
            aux, rs = dynamics(rs, actions_t[t0 + k], aux, sim_ctx_sub, height_map=hmap)
            pred_rs_list.append(rs)
            pred_aux_list.append(aux)
          pred_rs = torch.stack(pred_rs_list, dim=1)  # (n_active, H, rep_dim)
          pred_aux = torch.stack(pred_aux_list, dim=1)
          gt_states = states_t[t0 + 1 : t0 + 1 + wm_horizon].transpose(0, 1)
          gt_rs = rep.represent(gt_states)
          gt_aux = rep.extract_aux_state(gt_states)

          pred_b = rep.loss_blocks(pred_rs, pred_aux)
          gt_b = rep.loss_blocks(gt_rs, gt_aux)
          # Per-env normalized weighted MSE matching WorldModelLearner._compute_losses
          num = torch.zeros(n_active, dtype=torch.float64, device=device)
          den = 0.0
          for name, p_val in pred_b.items():
            sq = (p_val - gt_b[name]).pow(2).double()  # (n_active, H, D)
            d = sq.shape[-1]
            w = loss_group_weights[name]
            num += sq.mean(dim=(1, 2)) * (w * d)
            den += d
          win_mse = num / den
          wm_mse_sum += torch.where(valid_win, win_mse, 0.0)
          wm_mse_cnt += valid_win.long()

    for i, seg in enumerate(batch_segs):
      n_ref = max(1, (seg["end"] - seg["start"]) - 1)
      t_exec = max(1, int(exec_steps[i].item()))
      a_steps = max(1, int(acc_steps[i].item()))
      w_cnt = int(wm_mse_cnt[i].item())
      results.append(
        {
          **seg,
          "completed": not bool(failed[i].item()),
          "exec_steps": int(exec_steps[i].item()),
          "ref_steps": n_ref,
          "ret": float(rew_sum[i].item() / (n_ref * max_step_reward)),
          "mpjpe_mm": float(mpjpe_sum[i].item() / t_exec),
          "rel_mpjpe_mm": float(rel_mpjpe_sum[i].item() / t_exec),
          "vel_mm_frame": float(vel_sum[i].item() / t_exec),
          "acc_mm_frame2": float(acc_sum[i].item() / a_steps),
          "wm_mse": float(wm_mse_sum[i].item() / w_cnt) if w_cnt > 0 else math.nan,
        }
      )

  return results


def _summarize(rows: list[dict]) -> dict[str, float]:
  if not rows:
    return {}
  wm_vals = [r["wm_mse"] for r in rows if not math.isnan(r["wm_mse"])]
  return {
    "count": len(rows),
    "completion_rate": float(np.mean([1.0 if r["completed"] else 0.0 for r in rows])),
    "ret": float(np.mean([r["ret"] for r in rows])),
    "mpjpe_mm": float(np.mean([r["mpjpe_mm"] for r in rows])),
    "rel_mpjpe_mm": float(np.mean([r["rel_mpjpe_mm"] for r in rows])),
    "vel_mm_frame": float(np.mean([r["vel_mm_frame"] for r in rows])),
    "acc_mm_frame2": float(np.mean([r["acc_mm_frame2"] for r in rows])),
    "wm_mse": float(np.mean(wm_vals)) if wm_vals else math.nan,
  }


def evaluate_checkpoint(
  run_dir: Path,
  ckpt_dir: Path,
  motion_dir: Path,
  device: str = "cuda:0",
  num_envs: int = 128,
  eval_segments: bool = True,
  height_field_type: str | None = None,
) -> dict:
  configure_torch_backends()
  cfg_raw = json.loads((run_dir / "config.json").read_text())
  task_id = cfg_raw["task_id"]
  runner_cfg = load_runner_cfg(cfg_raw)

  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = num_envs
  env_cfg.commands["motion"].motion_file = str(motion_dir)
  # Deterministic evaluation: foot friction = 1.0, zero CoM offset, zero encoder bias
  if "foot_friction" in env_cfg.events:
    env_cfg.events["foot_friction"].params["ranges"] = (1.0, 1.0)
  if "base_com" in env_cfg.events:
    env_cfg.events["base_com"].params["ranges"] = {0: (0.0, 0.0), 1: (0.0, 0.0), 2: (0.0, 0.0)}
  if "encoder_bias" in env_cfg.events:
    env_cfg.events["encoder_bias"].params["bias_range"] = (0.0, 0.0)
  env_cfg.commands["motion"].pose_range = {}
  env_cfg.commands["motion"].velocity_range = {}
  env_cfg.commands["motion"].joint_position_range = (0.0, 0.0)

  base_env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  wp_opt = getattr(getattr(base_env.sim, "wp_model", None), "opt", None)
  if wp_opt is not None and hasattr(wp_opt, "warn_overflow"):
    wp_opt.warn_overflow = 0
    if getattr(base_env.sim, "use_cuda_graph", False):
      base_env.sim.create_graph()
  env = RslRlVecEnvWrapper(base_env)
  try:
    wm = build_world_model(runner_cfg, env, device)
    wm.load_bundle(torch.load(ckpt_dir / "world_model.pt", map_location=device))
    wm.dynamics.eval()

    actor = build_actor(runner_cfg, wm, device)
    actor.set_slot_mix({"motion": 1.0})
    actor.load_state_dict(torch.load(ckpt_dir / "actor.pt", map_location=device))
    actor.eval()

    height_field = None
    if runner_cfg.use_terrain:
      hf_fn = getattr(env_cfg, "_height_field_builder", None)
      height_field = (
        hf_fn(device=device) if callable(hf_fn) else HeightMapField.flat(device=device)
      ).to(device)

    meta_path = motion_dir / "benchmark_meta.json"
    meta = json.loads(meta_path.read_text())

    print(f"[EVAL] {ckpt_dir} -> full clips ({len(meta['clips'])})...")
    full_rows = _eval_segments_batched(
      env, wm, actor, runner_cfg, meta["clips"], device, height_field=height_field, wm_eval_stride=25
    )
    out = {
      "run_dir": str(run_dir),
      "ckpt_dir": str(ckpt_dir),
      "task_id": task_id,
      "world_model_type": runner_cfg.world_model_type,
      "full_clips_summary": _summarize(full_rows),
      "full_clips": full_rows,
    }

    if eval_segments and meta.get("segments"):
      print(f"[EVAL] {ckpt_dir} -> 10s segments ({len(meta['segments'])})...")
      seg_rows = _eval_segments_batched(
        env, wm, actor, runner_cfg, meta["segments"], device, height_field=height_field, wm_eval_stride=10
      )
      out["segments_overall"] = _summarize(seg_rows)
      out["segments_by_group"] = {
        "no_nf_low": _summarize(
          [r for r in seg_rows if not r["non_foot_contact"] and not r["high_intensity"]]
        ),
        "no_nf_high": _summarize(
          [r for r in seg_rows if not r["non_foot_contact"] and r["high_intensity"]]
        ),
        "nf_low": _summarize(
          [r for r in seg_rows if r["non_foot_contact"] and not r["high_intensity"]]
        ),
        "nf_high": _summarize(
          [r for r in seg_rows if r["non_foot_contact"] and r["high_intensity"]]
        ),
      }
      # Highlight challenging floor-recovery / fall-and-getup clips
      recovery_rows = [
        r for r in seg_rows if "fallAndGetUp" in r["clip_name"] or "fight" in r["clip_name"] or "dance" in r["clip_name"]
      ]
      out["segments_challenging_subset"] = _summarize(recovery_rows)
    return out
  finally:
    env.close()


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--run-dir", type=Path, required=True)
  parser.add_argument("--ckpt-dir", type=Path, default=None)
  parser.add_argument("--motion-dir", type=Path, required=True)
  parser.add_argument("--output", type=Path, default=None)
  parser.add_argument("--num-envs", type=int, default=128)
  parser.add_argument("--no-segments", action="store_true")
  parser.add_argument("--device", type=str, default="cuda:0")
  args = parser.parse_args()

  ckpt_dir = args.ckpt_dir or args.run_dir
  res = evaluate_checkpoint(
    run_dir=args.run_dir,
    ckpt_dir=ckpt_dir,
    motion_dir=args.motion_dir,
    device=args.device,
    num_envs=args.num_envs,
    eval_segments=not args.no_segments,
  )
  out_path = args.output or (ckpt_dir / "eval_results.json")
  out_path.write_text(json.dumps(res, indent=2))
  print(f"[EVAL] Saved {out_path}")
  print("[FULL CLIPS]:", json.dumps(res["full_clips_summary"], indent=2))
  if "segments_overall" in res:
    print("[10s SEGMENTS OVERALL]:", json.dumps(res["segments_overall"], indent=2))
    print("[10s SEGMENTS BY GROUP]:", json.dumps(res["segments_by_group"], indent=2))


if __name__ == "__main__":
  main()
