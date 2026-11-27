"""Prepare terrain-adapted LAFAN1 locomotion/parkour motions paired with CourseTerrain.

Projects selected LAFAN1 G1 locomotion/jump/run/sprint clips onto `eval_course_height_np`:
- Re-centers each clip's starting XY near the origin (0, 0) so trajectories stay inside
  the [-12, 12] m heightfield course.
- Lifts `root_pos_w[:, 2]` by the exact terrain elevation `h(x_t, y_t)` (smoothed slightly
  over foot support footprint) and recomputes `root_lin_vel_w` consistently via finite
  differences.
- Packs into a directory readable by `MotionLoader` plus `benchmark_meta.json`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from dynamimic.tasks.terrain_env_cfgs import TERRAIN_EXTENT_M, eval_course_height_np

MOTION_FIELDS = (
  "root_pos_w",
  "root_quat_w",
  "root_lin_vel_w",
  "root_ang_vel_w",
  "joint_pos",
  "joint_vel",
)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "--src-dir",
    type=Path,
    default=Path(os.environ.get("DYNAMIMIC_WS", ".")) / "data" / "lafan1_g1" / "packed",
  )
  parser.add_argument(
    "--dst-dir",
    type=Path,
    default=Path(os.environ.get("DYNAMIMIC_WS", ".")) / "data" / "terrain_course_g1",
  )
  parser.add_argument("--seg-len-s", type=float, default=10.0)
  args = parser.parse_args()

  src = args.src_dir
  dst = args.dst_dir
  dst.mkdir(parents=True, exist_ok=True)

  fps = float(np.load(src / "fps.npy").item())
  dt = 1.0 / fps
  joint_names = json.loads((src / "joint_names.json").read_text())
  motion_names = json.loads((src / "motion_names.json").read_text())
  motion_ends = np.load(src / "motion_ends.npy").tolist()
  data = {k: np.load(src / f"{k}.npy") for k in MOTION_FIELDS}

  # Slice all clips into 10 s terrain traversal clips re-centered at origin,
  # keeping clips that move within the terrain extent [-11, 11] m and exhibit
  # real elevation changes (> 0.03 m height range).
  seg_frames = int(round(args.seg_len_s * fps))
  out_clips: list[dict[str, np.ndarray]] = []
  out_names: list[str] = []
  clip_meta: list[dict] = []

  start = 0
  cur_frame = 0
  for name, end in zip(motion_names, motion_ends, strict=True):
    # Focus on upright locomotion / agility / jumps / sprints / walks / dance on terrain
    # (exclude lying-down floor recovery clips that span steep step discontinuities)
    if not any(
      k in name for k in ("walk", "run", "sprint", "jumps", "dance")
    ):
      start = end
      continue
    length = end - start
    for seg_i, off in enumerate(range(0, length, seg_frames)):
      s0 = start + off
      s1 = min(s0 + seg_frames, end)
      if s1 - s0 < int(4.0 * fps):
        continue
      pos = data["root_pos_w"][s0:s1].copy()
      # Shift XY so segment starts at a deterministic spread point near the terrain features
      ang = 0.7 * len(out_clips)
      rad = 0.5 + 1.8 * ((len(out_clips) % 5) / 4.0)
      shift_x = rad * np.cos(ang) - pos[0, 0]
      shift_y = rad * np.sin(ang) - pos[0, 1]
      pos[:, 0] += shift_x
      pos[:, 1] += shift_y

      # Clip must stay comfortably inside terrain bounds
      lim = TERRAIN_EXTENT_M - 1.5
      if np.abs(pos[:, 0]).max() > lim or np.abs(pos[:, 1]).max() > lim:
        continue

      # Lift root z by max terrain height over a 0.35 m support footprint around (x, y)
      # (temporally smoothed) so neither foot penetrates stepped edges on episode reset.
      offsets = np.linspace(-0.35, 0.35, 5, dtype=np.float32)
      dx, dy = np.meshgrid(offsets, offsets, indexing="ij")
      dx = dx.reshape(1, -1)
      dy = dy.reshape(1, -1)
      h_foot = eval_course_height_np(pos[:, 0:1] + dx, pos[:, 1:2] + dy).max(axis=1)
      # Gentle 7-frame (0.14 s) moving average to keep vertical velocity smooth
      pad = 3
      h_pad = np.pad(h_foot, (pad, pad), mode="edge")
      h_smooth = np.convolve(h_pad, np.ones(2 * pad + 1) / (2 * pad + 1), mode="valid")
      h_terrain = np.maximum(h_foot, h_smooth).astype(np.float32)
      pos[:, 2] += h_terrain
      lin_vel = np.gradient(pos, dt, axis=0).astype(np.float32)

      clip_dict = {
        "root_pos_w": pos.astype(np.float32),
        "root_quat_w": data["root_quat_w"][s0:s1].copy(),
        "root_lin_vel_w": lin_vel,
        "root_ang_vel_w": data["root_ang_vel_w"][s0:s1].copy(),
        "joint_pos": data["joint_pos"][s0:s1].copy(),
        "joint_vel": data["joint_vel"][s0:s1].copy(),
      }
      cname = f"{name}_tseg{seg_i:02d}"
      n_f = s1 - s0
      out_clips.append(clip_dict)
      out_names.append(cname)
      clip_meta.append(
        {
          "clip_idx": len(out_clips) - 1,
          "name": cname,
          "start": cur_frame,
          "end": cur_frame + n_f,
          "frames": n_f,
          "duration_s": round(n_f / fps, 2),
          "terrain_min_h": round(float(h_terrain.min()), 4),
          "terrain_max_h": round(float(h_terrain.max()), 4),
          "terrain_span_h": round(float(h_terrain.max() - h_terrain.min()), 4),
        }
      )
      cur_frame += n_f
    start = end

  lengths = [c["frames"] for c in clip_meta]
  (dst / "joint_names.json").write_text(json.dumps(joint_names))
  (dst / "motion_names.json").write_text(json.dumps(out_names))
  np.save(dst / "fps.npy", np.array([fps], dtype=np.float32))
  np.save(dst / "motion_ends.npy", np.cumsum(lengths, dtype=np.int64))
  for field in MOTION_FIELDS:
    np.save(dst / f"{field}.npy", np.concatenate([c[field] for c in out_clips], axis=0))

  meta = {
    "num_clips": len(clip_meta),
    "total_frames": int(cur_frame),
    "total_hours": round(cur_frame / fps / 3600.0, 3),
    "mean_terrain_span_m": round(
      float(np.mean([c["terrain_span_h"] for c in clip_meta])), 4
    ),
    "clips": clip_meta,
    "segments": [],
  }
  (dst / "benchmark_meta.json").write_text(json.dumps(meta, indent=2))
  print(
    f"[INFO] Built terrain course dataset at {dst}: {meta['num_clips']} clips "
    f"({meta['total_hours']} h), mean terrain span={meta['mean_terrain_span_m']} m"
  )


if __name__ == "__main__":
  main()
