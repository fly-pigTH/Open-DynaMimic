"""Evaluate a training run's milestone checkpoints + final checkpoint in one GPU env session.

Loads the deterministic `mjlab` play environment ONCE, then iterates over each milestone
directory (`checkpoints/step_*`) plus the final checkpoint, computing:
  - Full-clip metrics (Table 1 / Terrain benchmark)
  - 10-second segment metrics grouped by non-foot contact x motion intensity (Tables 2 & 5)
  - 7-step open-loop world model MSE & normalized return across steps (Fig. 3)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mjlab.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends

import dynamimic.tasks  # noqa: F401
from dynamimic.physics.terrain import HeightMapField
from dynamimic.runners.run_config import load_runner_cfg
from dynamimic.runners.supermimic_runner import build_actor, build_world_model
from dynamimic.scripts.evaluate import _eval_segments_batched, _summarize


def evaluate_run_milestones(
  run_dir: Path,
  motion_dir: Path,
  device: str = "cuda:0",
  num_envs: int = 256,
  eval_milestones_segments: bool = False,
) -> dict:
  configure_torch_backends()
  cfg_raw = json.loads((run_dir / "config.json").read_text())
  task_id = cfg_raw["task_id"]
  runner_cfg = load_runner_cfg(cfg_raw)

  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = num_envs
  env_cfg.commands["motion"].motion_file = str(motion_dir)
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
    actor = build_actor(runner_cfg, wm, device)
    actor.set_slot_mix({"motion": 1.0})

    height_field = None
    if runner_cfg.use_terrain:
      hf_fn = getattr(env_cfg, "_height_field_builder", None)
      height_field = (
        hf_fn(device=device) if callable(hf_fn) else HeightMapField.flat(device=device)
      ).to(device)

    meta = json.loads((motion_dir / "benchmark_meta.json").read_text())
    clips = meta["clips"]
    segments = meta.get("segments", [])

    # Discover milestone checkpoints sorted by step
    ckpt_root = run_dir / "checkpoints"
    ckpts: list[tuple[int, Path]] = []
    if ckpt_root.exists():
      for d in sorted(ckpt_root.glob("step_*")):
        if (d / "world_model.pt").exists() and (d / "actor.pt").exists():
          step = int(d.name.split("_")[-1])
          ckpts.append((step, d))

    # Also include final run_dir if its step isn't already the last milestone
    if (run_dir / "world_model.pt").exists() and (run_dir / "actor.pt").exists():
      final_step = -1
      if (run_dir / "meta.json").exists():
        final_step = int(json.loads((run_dir / "meta.json").read_text()).get("step", -1))
      if not ckpts or ckpts[-1][0] != final_step:
        ckpts.append((final_step, run_dir))

    milestone_summaries: list[dict] = []
    final_full_result: dict = {}

    for idx, (step, ckpt_dir) in enumerate(ckpts):
      is_final = idx == len(ckpts) - 1
      print(f"[EVAL] {run_dir.name} | step={step} ({ckpt_dir.name}) | clips={len(clips)}")
      wm.load_bundle(torch.load(ckpt_dir / "world_model.pt", map_location=device))
      wm.dynamics.eval()
      actor.load_state_dict(torch.load(ckpt_dir / "actor.pt", map_location=device))
      actor.eval()

      full_rows = _eval_segments_batched(
        env, wm, actor, runner_cfg, clips, device, height_field=height_field, wm_eval_stride=25
      )
      full_sum = _summarize(full_rows)
      entry: dict = {"step": step, "ckpt_dir": str(ckpt_dir), "full_clips": full_sum}
      cats = sorted({r["category"] for r in full_rows if "category" in r})
      if cats:
        entry["clips_by_category"] = {
          cat: _summarize([r for r in full_rows if r.get("category") == cat]) for cat in cats
        }

      run_segs = bool(segments) and (is_final or eval_milestones_segments)
      if run_segs:
        print(f"[EVAL] {run_dir.name} | step={step} | 10s segments={len(segments)}")
        seg_rows = _eval_segments_batched(
          env, wm, actor, runner_cfg, segments, device, height_field=height_field, wm_eval_stride=10
        )
        entry["segments_overall"] = _summarize(seg_rows)
        entry["segments_by_group"] = {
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
        challenging = [
          r
          for r in seg_rows
          if "fallAndGetUp" in r["clip_name"]
          or "fight" in r["clip_name"]
          or "dance" in r["clip_name"]
        ]
        entry["segments_challenging_subset"] = _summarize(challenging)

      milestone_summaries.append(entry)
      print(
        f"  -> Ret={full_sum['ret']:.4f} Comp={full_sum['completion_rate']:.3f} "
        f"MPJPE={full_sum['mpjpe_mm']:.1f}mm RelMPJPE={full_sum['rel_mpjpe_mm']:.1f}mm "
        f"WM_MSE={full_sum['wm_mse']:.6f}"
      )
      if is_final:
        final_full_result = {
          **entry,
          "full_clips_rows": full_rows,
        }

    out = {
      "run_name": run_dir.name,
      "run_dir": str(run_dir),
      "task_id": task_id,
      "world_model_type": runner_cfg.world_model_type,
      "use_terrain": runner_cfg.use_terrain,
      "wrench_loss_weight": runner_cfg.wm.wrench_loss_weight,
      "milestones": milestone_summaries,
      "final": final_full_result,
    }
    return out
  finally:
    env.close()


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--run-dir", type=Path, required=True)
  parser.add_argument("--motion-dir", type=Path, required=True)
  parser.add_argument("--output", type=Path, default=None)
  parser.add_argument("--num-envs", type=int, default=256)
  parser.add_argument("--eval-milestones-segments", action="store_true")
  parser.add_argument("--device", type=str, default="cuda:0")
  args = parser.parse_args()

  res = evaluate_run_milestones(
    run_dir=args.run_dir,
    motion_dir=args.motion_dir,
    device=args.device,
    num_envs=args.num_envs,
    eval_milestones_segments=args.eval_milestones_segments,
  )
  out_path = args.output or (args.run_dir / "milestone_eval.json")
  out_path.write_text(json.dumps(res, indent=2))
  print(f"[EVAL] Saved {out_path}")


if __name__ == "__main__":
  main()
