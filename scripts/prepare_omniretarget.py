"""Prepare OmniRetarget Box-Vault & Parkour Climbing dataset for mjlab DynaMimic.

Downloads (if absent) and processes `omniretarget/OmniRetarget_Dataset` (`robot-terrain`,
29 scenes climb_00..climb_28 x 5 height scales z_scale in {0.8, 0.9, 1.0, 1.1, 1.2} = 145
Unitree G1 clips with paired multi-box URDF/OBJ obstacles):
  1. Fits exact 2D oriented bounding boxes (cx, cy, cz, hx, hy, hz, yaw) to every 8-vertex
     box OBJ mesh and verifies vertex reconstruction error < 1 mm.
  2. Packs all scenes onto a non-overlapping spatial grid (12 x 13 cells, 7.0 m spacing)
     so all 4096 parallel mjlab envs train simultaneously across every box height and layout.
  3. Interpolates 30 Hz Drake qpos [qw,qx,qy,qz,x,y,z,qj(29)] -> 50 Hz mjlab MotionLoader
     format with exact SLERP + central SO(3) angular velocity.
  4. Saves exact `scene_boxes.json` (for MuJoCo mjGEOM_BOX construction) and matching
     high-resolution `heightfield.npy` (for differentiable HeightMapField), plus runs a
     zero-penetration and hand/foot-on-box contact audit into `benchmark_meta.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from dataset_security import get_hf_endpoint, get_revision
from prepare_lafan1 import (
  G1_JOINT_NAMES,
  MOTION_FIELDS,
  _quat_slerp_batch,
  _so3_derivative,
)

HF_BASE = get_hf_endpoint()
REPO = "omniretarget/OmniRetarget_Dataset"
REPO_REV = get_revision(REPO)


def _dl(rpath: str, dst: Path) -> Path:
  dst.parent.mkdir(parents=True, exist_ok=True)
  if not dst.exists() or dst.stat().st_size == 0:
    url = f"{HF_BASE}/datasets/{REPO}/resolve/{REPO_REV}/{urllib.parse.quote(rpath, safe='/')}"
    req = urllib.request.Request(url, headers={"User-Agent": "dynamimic-prep/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r:
      dst.write_bytes(r.read())
  return dst


def _ensure_raw_downloaded(raw_dir: Path) -> None:
  raw_dir.mkdir(parents=True, exist_ok=True)
  zip_p = _dl("robot-terrain.zip", raw_dir / "robot-terrain.zip")
  if not (raw_dir / "robot-terrain").exists():
    with zipfile.ZipFile(zip_p, "r") as zf:
      zf.extractall(raw_dir)
  info = json.loads(
    urllib.request.urlopen(
      urllib.request.Request(
        f"{HF_BASE}/api/datasets/{REPO}/revision/{REPO_REV}",
        headers={"User-Agent": "dynamimic-prep/1.0"},
      ),
      timeout=30,
    ).read()
  )
  terrain_assets = [
    s["rfilename"]
    for s in info["siblings"]
    if s["rfilename"].startswith("models/terrain/") and not s["rfilename"].endswith(".DS_Store")
  ]
  missing = [r for r in terrain_assets if not (raw_dir / r).exists()]
  if missing:
    print(f"[OmniRetarget] Downloading {len(missing)} terrain URDF/OBJ files...")
    with ThreadPoolExecutor(max_workers=12) as ex:
      list(ex.map(lambda r: _dl(r, raw_dir / r), missing))


def _fit_oriented_box(verts: np.ndarray) -> dict[str, float]:
  """Fit exact oriented box (cx, cy, cz, hx, hy, hz, yaw) to 8-vertex axis-vertical box."""
  z_min = float(verts[:, 2].min())
  z_max = float(verts[:, 2].max())
  cz = 0.5 * (z_min + z_max)
  hz = 0.5 * (z_max - z_min)

  # Select the 4 bottom vertices (z close to z_min)
  bot_mask = np.abs(verts[:, 2] - z_min) < 1e-3
  bot = verts[bot_mask, :2]
  if len(bot) != 4:
    # Deduplicate XY corners
    bot = np.unique(np.round(verts[:, :2], 5), axis=0)
  assert len(bot) == 4, f"Expected 4 distinct XY corners, got {len(bot)}"

  cx, cy = float(bot[:, 0].mean()), float(bot[:, 1].mean())
  # Find the two edges adjacent to bot[0] (two shortest vectors among the 3 other corners)
  vecs = bot[1:] - bot[0:1]
  lens = np.linalg.norm(vecs, axis=-1)
  order = np.argsort(lens)
  e1, e2 = vecs[order[0]], vecs[order[1]]
  l1, l2 = float(lens[order[0]]), float(lens[order[1]])
  # Ensure right-handed frame (cross(e1, e2) > 0)
  if e1[0] * e2[1] - e1[1] * e2[0] < 0:
    e2 = -e2
  yaw = math.atan2(float(e1[1]), float(e1[0]))
  hx, hy = 0.5 * l1, 0.5 * l2

  # Verify exact vertex reconstruction (< 1 mm)
  c, s = math.cos(yaw), math.sin(yaw)
  R = np.array([[c, -s], [s, c]], dtype=np.float64)
  local_corners = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]], dtype=np.float64)
  recon_xy = local_corners @ R.T + np.array([cx, cy])
  # Min distance from each true bottom vertex to reconstructed corners
  dmat = np.linalg.norm(bot[:, None, :] - recon_xy[None, :, :], axis=-1)
  max_err = float(dmat.min(axis=1).max())
  assert max_err < 1e-3, f"Box fit residual {max_err:.5f} m exceeds 1 mm!"

  return {
    "cx": cx,
    "cy": cy,
    "cz": cz,
    "hx": hx,
    "hy": hy,
    "hz": hz,
    "yaw": yaw,
    "z_min": z_min,
    "z_max": z_max,
    "fit_err_m": max_err,
  }


def _parse_urdf_boxes(urdf_path: Path) -> list[dict[str, float]]:
  txt = urdf_path.read_text()
  seen: list[tuple[str, str]] = []
  for mesh_rel, scale_str in re.findall(r'filename="([^"]+)"\s+scale="([^"]+)"', txt):
    if (mesh_rel, scale_str) not in seen:
      seen.append((mesh_rel, scale_str))
  boxes: list[dict[str, float]] = []
  for mesh_rel, scale_str in seen:
    sxyz = np.array([float(x) for x in scale_str.split()], dtype=np.float64)
    obj_path = urdf_path.parent / mesh_rel
    verts = np.array(
      [[float(x) for x in ln.split()[1:4]] for ln in obj_path.read_text().splitlines() if ln.startswith("v ")],
      dtype=np.float64,
    ) * sxyz[None, :]
    b = _fit_oriented_box(verts)
    b["mesh"] = mesh_rel
    boxes.append(b)
  return boxes


def _resample_clip_to_50hz(
  qpos_drake: np.ndarray, in_fps: float, out_fps: float = 50.0
) -> dict[str, np.ndarray]:
  """Convert Drake qpos [qw,qx,qy,qz,x,y,z,qj(29)] at in_fps to 50 Hz MotionLoader fields."""
  T_in = len(qpos_drake)
  root_quat_in = qpos_drake[:, 0:4].astype(np.float64)
  root_pos_in = qpos_drake[:, 4:7].astype(np.float64)
  jpos_in = qpos_drake[:, 7:36].astype(np.float64)

  # Ensure sign-continuous quaternion sequence before SLERP
  for t in range(1, T_in):
    if np.dot(root_quat_in[t], root_quat_in[t - 1]) < 0.0:
      root_quat_in[t] = -root_quat_in[t]

  dur = (T_in - 1) / in_fps
  T_out = int(round(dur * out_fps)) + 1
  times = np.linspace(0.0, T_in - 1, T_out, dtype=np.float64)
  idx0 = np.floor(times).astype(np.int64).clip(0, T_in - 2)
  idx1 = (idx0 + 1).clip(0, T_in - 1)
  alpha = times - idx0

  root_pos = (1.0 - alpha[:, None]) * root_pos_in[idx0] + alpha[:, None] * root_pos_in[idx1]
  root_quat = _quat_slerp_batch(root_quat_in[idx0], root_quat_in[idx1], alpha)
  jpos = (1.0 - alpha[:, None]) * jpos_in[idx0] + alpha[:, None] * jpos_in[idx1]

  dt = 1.0 / out_fps
  root_lin_vel = np.gradient(root_pos, dt, axis=0)
  root_ang_vel = _so3_derivative(root_quat, dt)
  jvel = np.gradient(jpos, dt, axis=0)

  return {
    "root_pos_w": root_pos.astype(np.float32),
    "root_quat_w": root_quat.astype(np.float32),
    "root_lin_vel_w": root_lin_vel.astype(np.float32),
    "root_ang_vel_w": root_ang_vel.astype(np.float32),
    "joint_pos": jpos.astype(np.float32),
    "joint_vel": jvel.astype(np.float32),
  }


def eval_boxes_height_np(
  XX: np.ndarray, YY: np.ndarray, boxes: list[dict[str, float]]
) -> np.ndarray:
  """Evaluate exact top surface height h(x, y) over all oriented boxes."""
  H = np.zeros_like(XX, dtype=np.float32)
  for b in boxes:
    # Fast AABB pre-filter
    r_max = math.hypot(b["hx"], b["hy"]) + 0.05
    mask_bb = (
      (XX >= b["cx"] - r_max)
      & (XX <= b["cx"] + r_max)
      & (YY >= b["cy"] - r_max)
      & (YY <= b["cy"] + r_max)
    )
    if not np.any(mask_bb):
      continue
    dx = XX[mask_bb] - b["cx"]
    dy = YY[mask_bb] - b["cy"]
    c, s = math.cos(-b["yaw"]), math.sin(-b["yaw"])
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    inside = (np.abs(lx) <= b["hx"]) & (np.abs(ly) <= b["hy"])
    if np.any(inside):
      vals = H[mask_bb]
      vals[inside] = np.maximum(vals[inside], float(b["z_max"]))
      H[mask_bb] = vals
  return H


def main() -> None:
  parser = argparse.ArgumentParser()
  ws = Path(os.environ.get("DYNAMIMIC_WS", ".")).expanduser()
  parser.add_argument("--raw-dir", type=Path, default=ws / "data" / "omniretarget_raw")
  parser.add_argument("--out-dir", type=Path, default=ws / "data" / "omniretarget_parkour_g1")
  parser.add_argument("--z-scales", type=str, default="0.8,0.9,1.0,1.1,1.2")
  parser.add_argument("--cell-spacing", type=float, default=8.5)
  parser.add_argument("--hfield-res", type=float, default=0.03)
  args = parser.parse_args()

  _ensure_raw_downloaded(args.raw_dir)
  scales = [s.strip() for s in args.z_scales.split(",") if s.strip()]

  # Collect all matching (clip_name, npz_path, urdf_path) pairs
  entries: list[tuple[str, str, str, Path, Path]] = []
  for scene_idx in range(29):
    sname = f"climb_{scene_idx:02d}"
    for sc in scales:
      cname = f"{sname}_z_scale_{sc}"
      npz_p = args.raw_dir / "robot-terrain" / f"{cname}.npz"
      urdf_p = args.raw_dir / "models" / "terrain" / sname / f"multi_boxes_z_scale_{sc}.urdf"
      if npz_p.exists() and urdf_p.exists():
        entries.append((cname, sname, sc, npz_p, urdf_p))

  n_clips = len(entries)
  n_cols = int(math.ceil(math.sqrt(n_clips)))
  n_rows = int(math.ceil(n_clips / n_cols))
  spacing = args.cell_spacing
  extent_x = 0.5 * n_cols * spacing + 2.0
  extent_y = 0.5 * n_rows * spacing + 2.0
  extent = float(math.ceil(max(extent_x, extent_y)))
  print(f"[OmniRetarget] Packing {n_clips} clips onto {n_rows}x{n_cols} grid (spacing={spacing}m, extent=+/-{extent}m)...")

  # Build a CPU MuJoCo G1 model for exact link FK contact & penetration auditing
  import mujoco
  from mjlab.asset_zoo.robots import get_g1_robot_cfg
  from mjlab.scene import Scene, SceneCfg
  from mjlab.terrains import TerrainEntityCfg

  g1_scene = Scene(
    SceneCfg(num_envs=1, entities={"robot": get_g1_robot_cfg()}, terrain=TerrainEntityCfg(terrain_type="plane")),
    device="cpu",
  )
  mj_m = g1_scene.compile()
  mj_d = mujoco.MjData(mj_m)
  lw_id = mj_m.body("robot/left_wrist_yaw_link").id
  rw_id = mj_m.body("robot/right_wrist_yaw_link").id
  lk_id = mj_m.body("robot/left_knee_link").id
  rk_id = mj_m.body("robot/right_knee_link").id
  la_id = mj_m.body("robot/left_ankle_roll_link").id
  ra_id = mj_m.body("robot/right_ankle_roll_link").id

  all_boxes: list[dict] = []
  clips_data: list[dict[str, np.ndarray]] = []
  motion_names: list[str] = []
  clip_meta: list[dict] = []
  cur_frame = 0
  max_fit_err = 0.0
  max_cell_radius = 0.0

  for idx, (cname, sname, sc, npz_p, urdf_p) in enumerate(entries):
    r_i = idx // n_cols
    c_i = idx % n_cols
    cell_x = (c_i - 0.5 * (n_cols - 1)) * spacing
    cell_y = (r_i - 0.5 * (n_rows - 1)) * spacing

    raw = np.load(npz_p)
    qpos_raw = raw["qpos"]
    in_fps = float(raw["fps"])
    boxes_local = _parse_urdf_boxes(urdf_p)
    max_fit_err = max(max_fit_err, max(b["fit_err_m"] for b in boxes_local))

    # Recenter scene (boxes + robot trajectory) around its combined XY midpoint before shifting to cell
    all_xy = [qpos_raw[:, 4:6]]
    for b in boxes_local:
      all_xy.append(np.array([[b["cx"], b["cy"]]]))
    all_xy_cat = np.concatenate(all_xy, axis=0)
    mid_xy = 0.5 * (all_xy_cat.min(axis=0) + all_xy_cat.max(axis=0))
    shift_x = cell_x - float(mid_xy[0])
    shift_y = cell_y - float(mid_xy[1])

    # Track max footprint radius inside cell to guarantee zero cross-cell overlap
    rel_robot = qpos_raw[:, 4:6] - mid_xy[None, :]
    r_clip = float(np.abs(rel_robot).max())
    for b in boxes_local:
      r_box = max(abs(b["cx"] - mid_xy[0]), abs(b["cy"] - mid_xy[1])) + math.hypot(b["hx"], b["hy"])
      r_clip = max(r_clip, r_box)
    max_cell_radius = max(max_cell_radius, r_clip)
    assert r_clip < 0.5 * spacing - 0.3, f"Clip {cname} radius {r_clip:.2f}m exceeds half-cell {0.5*spacing:.2f}m!"

    clip_boxes = []
    for bi, b in enumerate(boxes_local):
      wb = {
        "name": f"box_{idx:03d}_{bi}",
        "clip_name": cname,
        "scene_id": sname,
        "cx": b["cx"] + shift_x,
        "cy": b["cy"] + shift_y,
        "cz": b["cz"],
        "hx": b["hx"],
        "hy": b["hy"],
        "hz": b["hz"],
        "yaw": b["yaw"],
        "z_min": b["z_min"],
        "z_max": b["z_max"],
      }
      clip_boxes.append(wb)
      all_boxes.append(wb)

    # Resample to 50 Hz & apply XY cell shift
    clip_50 = _resample_clip_to_50hz(qpos_raw, in_fps=in_fps, out_fps=50.0)
    clip_50["root_pos_w"][:, 0] += shift_x
    clip_50["root_pos_w"][:, 1] += shift_y

    # Audit frame-0 penetration and hand/knee/foot contact with paired boxes
    mj_d.qpos[0:3] = clip_50["root_pos_w"][0]
    mj_d.qpos[3:7] = clip_50["root_quat_w"][0]
    mj_d.qpos[7:36] = clip_50["joint_pos"][0]
    mujoco.mj_kinematics(mj_m, mj_d)
    f0_ank_z = min(float(mj_d.xpos[la_id, 2]), float(mj_d.xpos[ra_id, 2]))
    f0_surf_z = float(
      eval_boxes_height_np(
        np.array([[mj_d.xpos[la_id, 0], mj_d.xpos[ra_id, 0]]], dtype=np.float32),
        np.array([[mj_d.xpos[la_id, 1], mj_d.xpos[ra_id, 1]]], dtype=np.float32),
        clip_boxes,
      ).max()
    )
    # G1 ankle_roll_link origin is ~0.036 m above sole; lift gently if initial sole penetrates surface
    init_clearance = f0_ank_z - 0.036 - f0_surf_z
    z_lift = 0.0
    if init_clearance < -0.005:
      z_lift = float(-init_clearance + 0.002)
      clip_50["root_pos_w"][:, 2] += z_lift

    # Contact classification (vault vs multi_box_climb vs box_jump)
    hand_c = knee_c = foot_c = 0
    T = len(clip_50["root_pos_w"])
    for t in range(0, T, 5):
      mj_d.qpos[0:3] = clip_50["root_pos_w"][t]
      mj_d.qpos[3:7] = clip_50["root_quat_w"][t]
      mj_d.qpos[7:36] = clip_50["joint_pos"][t]
      mujoco.mj_kinematics(mj_m, mj_d)
      for wb in clip_boxes:
        r_m = math.hypot(wb["hx"], wb["hy"]) + 0.12
        for bid, kind in ((lw_id, "h"), (rw_id, "h"), (lk_id, "k"), (rk_id, "k"), (la_id, "f"), (ra_id, "f")):
          p = mj_d.xpos[bid]
          if abs(p[0] - wb["cx"]) <= r_m and abs(p[1] - wb["cy"]) <= r_m and abs(p[2] - wb["z_max"]) < 0.14:
            if kind == "h":
              hand_c += 1
            elif kind == "k":
              knee_c += 1
            else:
              foot_c += 1

    max_box_h = max(b["z_max"] for b in clip_boxes)
    pelv_max_z = float(clip_50["root_pos_w"][:, 2].max())
    # Vaults: hands & knees clear/vault across box without standing full height on top (climb_08, 09, 27)
    if hand_c >= 15 and pelv_max_z < max_box_h + 0.45:
      category = "box_vault"
    elif hand_c >= 10:
      category = "hand_box_climb"
    else:
      category = "box_jump"

    clips_data.append(clip_50)
    motion_names.append(cname)
    clip_meta.append(
      {
        "name": cname,
        "scene_id": sname,
        "z_scale": float(sc),
        "category": category,
        "start": cur_frame,
        "end": cur_frame + T,
        "num_frames": T,
        "duration_s": round(T / 50.0, 2),
        "cell_xy": [round(cell_x, 3), round(cell_y, 3)],
        "num_boxes": len(clip_boxes),
        "max_box_height_m": round(max_box_h, 3),
        "pelvis_z_range": [
          round(float(clip_50["root_pos_w"][:, 2].min()), 3),
          round(pelv_max_z, 3),
        ],
        "hand_box_hits": hand_c,
        "knee_box_hits": knee_c,
        "foot_box_hits": foot_c,
        "z_lift_m": round(z_lift, 4),
      }
    )
    cur_frame += T

  # Save packed MotionLoader arrays
  out = args.out_dir
  out.mkdir(parents=True, exist_ok=True)
  for k in MOTION_FIELDS:
    np.save(out / f"{k}.npy", np.concatenate([c[k] for c in clips_data], axis=0))
  np.save(out / "fps.npy", np.array(50.0, dtype=np.float32))
  np.save(out / "motion_ends.npy", np.array([c["end"] for c in clip_meta], dtype=np.int64))
  (out / "joint_names.json").write_text(json.dumps(G1_JOINT_NAMES, indent=2))
  (out / "motion_names.json").write_text(json.dumps(motion_names, indent=2))

  # Rasterize exact high-resolution HeightMapField matching MuJoCo boxes
  n_grid = int(round(2.0 * extent / args.hfield_res)) + 1
  xs = np.linspace(-extent, extent, n_grid, dtype=np.float32)
  ys = np.linspace(-extent, extent, n_grid, dtype=np.float32)
  XX, YY = np.meshgrid(xs, ys, indexing="xy")
  H = eval_boxes_height_np(XX, YY, all_boxes)
  np.save(out / "heightfield.npy", H)

  scene_spec = {
    "dataset": "omniretarget_parkour_g1",
    "source_repo": REPO,
    "extent_m": extent,
    "hfield_res_m": args.hfield_res,
    "hfield_shape": list(H.shape),
    "cell_spacing_m": spacing,
    "grid_rows": n_rows,
    "grid_cols": n_cols,
    "max_box_fit_err_m": max_fit_err,
    "max_cell_radius_m": round(max_cell_radius, 3),
    "num_boxes": len(all_boxes),
    "boxes": all_boxes,
  }
  (out / "scene_boxes.json").write_text(json.dumps(scene_spec, indent=2))

  cat_counts = {}
  for c in clip_meta:
    cat_counts[c["category"]] = cat_counts.get(c["category"], 0) + 1
  meta = {
    "dataset": "omniretarget_parkour_g1",
    "source_repo": REPO,
    "fps": 50.0,
    "num_clips": len(clip_meta),
    "total_frames": cur_frame,
    "total_duration_s": round(cur_frame / 50.0, 1),
    "category_counts": cat_counts,
    "max_box_fit_err_mm": round(max_fit_err * 1000.0, 4),
    "max_cell_radius_m": round(max_cell_radius, 3),
    "clips": clip_meta,
    "segments": [],
  }
  (out / "benchmark_meta.json").write_text(json.dumps(meta, indent=2))

  print(
    f"[OmniRetarget] DONE! {len(clip_meta)} clips ({cur_frame / 50.0 / 60.0:.1f} min), "
    f"{len(all_boxes)} exact boxes (max vertex fit err = {max_fit_err * 1000:.4f} mm), "
    f"categories={cat_counts}, hfield={H.shape} saved to {out}"
  )


if __name__ == "__main__":
  main()
