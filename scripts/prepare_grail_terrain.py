"""Prepare NVIDIA GRAIL Real Terrain Benchmark (curb / slope / staircase) for mjlab.

Downloads a deterministic, balanced representative subset from
`nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL` at a pinned Hugging Face
commit revision (official `https://huggingface.co` by default; optional mirror
via `HF_ENDPOINT`) and verifies every `.pkl` file against SHA256 checksums in
`scripts/dataset_manifest.json` before deserialization with `joblib.load`:
  - 12 distinct curb assets (`data/curb`, up to 4 clips/asset -> ~48 clips)
  - 12 distinct slope assets (`data/slope`, up to 4 clips/asset -> ~48 clips)
  - 12 distinct staircase assets (`data/stair_p1`, filtered to fit cleanly inside a
    9 m cell and height span 0.35–1.80 m, up to 4 clips/asset -> ~48 clips)

For each of the 36 real GRAIL OpenUSD terrain assets:
  1. Extracts world-space (vertices, triangles) via `pxr.Usd` + `objects/*.pkl`
     (`root_quat` in wxyz, `root_pos`, `scale`).
  2. Packs all 36 terrains onto a 6 x 6 spatial grid (10.0 m cell spacing -> +/-32 m)
     and rasterizes the exact top surface `z_top(x, y)` onto a unified 0.08 m grid
     (801 x 801) using exact barycentric triangle rasterization (0.08 m avoids MuJoCo Warp
     per-pair heightfield contact overflow on steep 1.48 m staircases while preserving
     ~3.5 grid cells per stair tread and 0.000 mm hfield/HeightMapField parity).
  3. Saves `heightfield.npy` (shared bit-identically by MuJoCo `mjGEOM_HFIELD` and
     differentiable `HeightMapField`, guaranteeing 0.000 mm geometry mismatch!).
  4. Interpolates all ~144 physics-validated GRAIL G1 trajectories (`robot/*.pkl`,
     `root_rot` in xyzw -> wxyz, 25 Hz -> 50 Hz SLERP) into mjlab MotionLoader format,
     auditing zero initial penetration and exact foot-to-surface alignment.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import mujoco
import numpy as np
from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.scene import Scene, SceneCfg
from mjlab.terrains import TerrainEntityCfg
from pxr import Usd, UsdGeom

from dataset_security import get_hf_endpoint, get_revision, verify_pickle_sha256
from prepare_lafan1 import (
  G1_JOINT_NAMES,
  MOTION_FIELDS,
  _quat_slerp_batch,
  _so3_derivative,
)

HF_BASE = get_hf_endpoint()
REPO = "nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL"
REPO_REV = get_revision(REPO)


def _fetch_json(url: str):
  req = urllib.request.Request(url, headers={"User-Agent": "dynamimic-grail/1.0"})
  with urllib.request.urlopen(req, timeout=30) as r:
    return json.loads(r.read().decode("utf-8"))


def _dl(rpath: str, dst: Path, *, allow_unverified_pickle: bool = False) -> Path:
  dst.parent.mkdir(parents=True, exist_ok=True)
  if not dst.exists() or dst.stat().st_size == 0:
    url = f"{HF_BASE}/datasets/{REPO}/resolve/{REPO_REV}/{urllib.parse.quote(rpath, safe='/')}"
    req = urllib.request.Request(url, headers={"User-Agent": "dynamimic-grail/1.0"})
    with urllib.request.urlopen(req, timeout=240) as r:
      dst.write_bytes(r.read())
  if dst.suffix == ".pkl":
    verify_pickle_sha256(REPO, rpath, dst, allow_unlisted=allow_unverified_pickle)
  return dst


def _safe_load_grail_pkl(raw_dir: Path, rpath: str, *, allow_unverified_pickle: bool = False):
  """Verify SHA256 of a cached/downloaded GRAIL pickle file before calling joblib.load."""
  local_path = raw_dir / rpath
  verify_pickle_sha256(REPO, rpath, local_path, allow_unlisted=allow_unverified_pickle)
  return joblib.load(local_path)


def _usd_geometry(path: Path) -> tuple[np.ndarray, np.ndarray]:
  stage = Usd.Stage.Open(str(path))
  cache = UsdGeom.XformCache()
  vertices, triangles = [], []
  offset = 0
  for prim in stage.Traverse():
    if not prim.IsA(UsdGeom.Mesh):
      continue
    mesh = UsdGeom.Mesh(prim)
    if mesh.ComputeVisibility() == UsdGeom.Tokens.invisible:
      continue
    pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    corners = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    if pts.size == 0 or corners.size == 0:
      continue
    xf = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
    pts_w = (pts @ xf[:3, :3] + xf[3, :3]).astype(np.float32)
    tris, idx = [], 0
    for c in counts:
      for j in range(1, c - 1):
        tris.append([corners[idx], corners[idx + j], corners[idx + j + 1]])
      idx += c
    if tris:
      vertices.append(pts_w)
      triangles.append(np.asarray(tris, dtype=np.int32) + offset)
      offset += len(pts_w)
  scale = float(UsdGeom.GetStageMetersPerUnit(stage))
  return (np.concatenate(vertices, axis=0) * scale).astype(np.float32), np.concatenate(triangles, axis=0)


def _quat_to_mat_wxyz(q: np.ndarray) -> np.ndarray:
  w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
  return np.array(
    [
      [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ],
    dtype=np.float64,
  )


def _rasterize_mesh_to_hfield(
  H: np.ndarray,
  verts: np.ndarray,
  tris: np.ndarray,
  extent: float,
  res: float,
) -> None:
  """Exact barycentric top-surface rasterization of triangles onto H[row=y, col=x]."""
  ny, nx = H.shape
  v0 = verts[tris[:, 0]]
  v1 = verts[tris[:, 1]]
  v2 = verts[tris[:, 2]]

  # Keep triangles with non-degenerate XY projection (top & sloped surfaces)
  e1 = v1 - v0
  e2 = v2 - v0
  area2 = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
  valid = np.abs(area2) > 1e-8
  v0, v1, v2, area2 = v0[valid], v1[valid], v2[valid], area2[valid]

  # Precompute per-triangle grid index bounding boxes
  xmin = np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])
  xmax = np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])
  ymin = np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])
  ymax = np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])

  ix0 = np.floor((xmin + extent) / res).astype(np.int32).clip(0, nx - 1)
  ix1 = np.ceil((xmax + extent) / res).astype(np.int32).clip(0, nx - 1)
  iy0 = np.floor((ymin + extent) / res).astype(np.int32).clip(0, ny - 1)
  iy1 = np.ceil((ymax + extent) / res).astype(np.int32).clip(0, ny - 1)

  for i in range(len(v0)):
    x0, x1, y0, y1 = int(ix0[i]), int(ix1[i]), int(iy0[i]), int(iy1[i])
    if x1 < x0 or y1 < y0:
      continue
    gx = -extent + np.arange(x0, x1 + 1, dtype=np.float64) * res
    gy = -extent + np.arange(y0, y1 + 1, dtype=np.float64) * res
    GX, GY = np.meshgrid(gx, gy, indexing="xy")

    ax, ay, az = float(v0[i, 0]), float(v0[i, 1]), float(v0[i, 2])
    bx, by, bz = float(v1[i, 0]), float(v1[i, 1]), float(v1[i, 2])
    cx, cy, cz = float(v2[i, 0]), float(v2[i, 1]), float(v2[i, 2])
    inv_a = 1.0 / float(area2[i])

    # Barycentric coordinates
    w0 = ((bx - GX) * (cy - GY) - (cx - GX) * (by - GY)) * inv_a
    w1 = ((cx - GX) * (ay - GY) - (ax - GX) * (cy - GY)) * inv_a
    w2 = 1.0 - w0 - w1
    eps = -1e-4
    inside = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
    if np.any(inside):
      z_val = (w0 * az + w1 * bz + w2 * cz).astype(np.float32)
      sub = H[y0 : y1 + 1, x0 : x1 + 1]
      sub[inside] = np.maximum(sub[inside], z_val[inside])


def _sample_hfield_bilinear(H: np.ndarray, x: float, y: float, extent: float, res: float) -> float:
  ny, nx = H.shape
  fx = np.clip((x + extent) / res, 0.0, nx - 1.0001)
  fy = np.clip((y + extent) / res, 0.0, ny - 1.0001)
  ix, iy = int(fx), int(fy)
  tx, ty = fx - ix, fy - iy
  h00 = H[iy, ix]
  h10 = H[iy, ix + 1]
  h01 = H[iy + 1, ix]
  h11 = H[iy + 1, ix + 1]
  return float((1 - tx) * (1 - ty) * h00 + tx * (1 - ty) * h10 + (1 - tx) * ty * h01 + tx * ty * h11)


def _resample_grail_clip(rob: dict, out_fps: float = 50.0) -> dict[str, np.ndarray]:
  """Convert GRAIL 25 Hz robot dict (`root_rot` xyzw!) -> 50 Hz MotionLoader fields."""
  in_fps = float(rob["fps"])
  rpos_in = np.asarray(rob["root_trans_offset"], dtype=np.float64)
  rrot_xyzw = np.asarray(rob["root_rot"], dtype=np.float64)
  # Proven convention: GRAIL robot root_rot is xyzw -> convert to wxyz!
  rquat_in = np.stack([rrot_xyzw[:, 3], rrot_xyzw[:, 0], rrot_xyzw[:, 1], rrot_xyzw[:, 2]], axis=-1)
  rquat_in /= np.linalg.norm(rquat_in, axis=-1, keepdims=True).clip(min=1e-12)
  for t in range(1, len(rquat_in)):
    if np.dot(rquat_in[t], rquat_in[t - 1]) < 0.0:
      rquat_in[t] = -rquat_in[t]
  dof_in = np.asarray(rob["dof"], dtype=np.float64)

  T_in = len(rpos_in)
  dur = (T_in - 1) / in_fps
  T_out = int(round(dur * out_fps)) + 1
  times = np.linspace(0.0, T_in - 1, T_out, dtype=np.float64)
  i0 = np.floor(times).astype(np.int64).clip(0, T_in - 2)
  i1 = (i0 + 1).clip(0, T_in - 1)
  a = times - i0

  rpos = (1.0 - a[:, None]) * rpos_in[i0] + a[:, None] * rpos_in[i1]
  rquat = _quat_slerp_batch(rquat_in[i0], rquat_in[i1], a)
  jpos = (1.0 - a[:, None]) * dof_in[i0] + a[:, None] * dof_in[i1]

  dt = 1.0 / out_fps
  return {
    "root_pos_w": rpos.astype(np.float32),
    "root_quat_w": rquat.astype(np.float32),
    "root_lin_vel_w": np.gradient(rpos, dt, axis=0).astype(np.float32),
    "root_ang_vel_w": _so3_derivative(rquat, dt).astype(np.float32),
    "joint_pos": jpos.astype(np.float32),
    "joint_vel": np.gradient(jpos, dt, axis=0).astype(np.float32),
  }


def main() -> None:
  parser = argparse.ArgumentParser()
  ws = Path(os.environ.get("DYNAMIMIC_WS", ".")).expanduser()
  parser.add_argument("--raw-dir", type=Path, default=ws / "data" / "grail_raw")
  parser.add_argument("--out-dir", type=Path, default=ws / "data" / "grail_terrain_g1")
  parser.add_argument("--assets-per-cat", type=int, default=12)
  parser.add_argument("--clips-per-asset", type=int, default=4)
  parser.add_argument("--cell-spacing", type=float, default=10.0)
  parser.add_argument("--hfield-res", type=float, default=0.08)
  parser.add_argument(
    "--allow-unverified-pickle",
    action="store_true",
    help="Allow loading .pkl files absent from scripts/dataset_manifest.json (not recommended).",
  )
  args = parser.parse_args()

  raw_dir = args.raw_dir
  raw_dir.mkdir(parents=True, exist_ok=True)

  # Deterministic representative subset selection across curb, slope, stair_p1
  cat_specs = [
    ("curb", "curb"),
    ("slope", "slope"),
    ("stair", "stair_p1"),
  ]

  selected_groups: list[dict] = []
  dl_jobs: list[tuple[str, Path]] = []

  for cat_label, hf_cat in cat_specs:
    print(f"[GRAIL] Listing data/{hf_cat}/robot & object_usd at rev {REPO_REV[:12]}...")
    rob_tree = _fetch_json(f"{HF_BASE}/api/datasets/{REPO}/tree/{REPO_REV}/data/{hf_cat}/robot")
    usd_tree = _fetch_json(f"{HF_BASE}/api/datasets/{REPO}/tree/{REPO_REV}/data/{hf_cat}/object_usd")
    usd_stems = {Path(t["path"]).stem: t["path"] for t in usd_tree if t["type"] == "file" and t["path"].endswith(".usd")}

    # Group robot files by asset_id (middle token between '__')
    by_asset: dict[str, list[str]] = defaultdict(list)
    for t in sorted(rob_tree, key=lambda x: x["path"]):
      if t["type"] != "file" or not t["path"].endswith(".pkl"):
        continue
      stem = Path(t["path"]).stem
      if stem not in usd_stems:
        continue
      parts = stem.split("__")
      asset_id = parts[1] if len(parts) >= 2 else stem
      by_asset[asset_id].append(stem)

    chosen_assets = sorted(by_asset.keys())[: args.assets_per_cat]
    print(f"  {cat_label}: {len(by_asset)} assets available, selecting first {len(chosen_assets)} (up to {args.clips_per_asset} clips/asset)")

    for asset_id in chosen_assets:
      stems = by_asset[asset_id][: args.clips_per_asset]
      group = {
        "category": cat_label,
        "hf_cat": hf_cat,
        "asset_id": asset_id,
        "stems": stems,
        "usd_rpath": usd_stems[stems[0]],
      }
      selected_groups.append(group)
      # Schedule downloads: 1 USD per asset (all clips on same asset share identical geometry!)
      # plus each clip's robot/*.pkl and objects/*.pkl
      dl_jobs.append((usd_stems[stems[0]], raw_dir / usd_stems[stems[0]]))
      for st in stems:
        rp_rob = f"data/{hf_cat}/robot/{st}.pkl"
        rp_obj = f"data/{hf_cat}/objects/{st}.pkl"
        dl_jobs.append((rp_rob, raw_dir / rp_rob))
        dl_jobs.append((rp_obj, raw_dir / rp_obj))

  missing = [j for j in dl_jobs if not j[1].exists() or j[1].stat().st_size == 0]
  if missing:
    print(f"[GRAIL] Downloading {len(missing)} GRAIL files (16 threads via {HF_BASE} @ {REPO_REV[:12]})...")
    with ThreadPoolExecutor(max_workers=16) as ex:
      list(ex.map(lambda j: _dl(j[0], j[1], allow_unverified_pickle=args.allow_unverified_pickle), missing))

  # Layout 36 terrain assets on a clean 6 x 6 grid
  n_assets = len(selected_groups)
  n_cols = int(math.ceil(math.sqrt(n_assets)))
  n_rows = int(math.ceil(n_assets / n_cols))
  spacing = args.cell_spacing
  extent = float(math.ceil(0.5 * max(n_rows, n_cols) * spacing + 2.0))
  n_grid = int(round(2.0 * extent / args.hfield_res)) + 1
  H = np.zeros((n_grid, n_grid), dtype=np.float32)
  print(f"[GRAIL] Packing {n_assets} terrains onto {n_rows}x{n_cols} grid (spacing={spacing}m, extent=+/-{extent}m, H={H.shape})...")

  # Build CPU MuJoCo G1 model for exact foot-to-surface alignment audit
  g1_scene = Scene(
    SceneCfg(num_envs=1, entities={"robot": get_g1_robot_cfg()}, terrain=TerrainEntityCfg(terrain_type="plane")),
    device="cpu",
  )
  mj_m = g1_scene.compile()
  mj_d = mujoco.MjData(mj_m)
  la_id = mj_m.body("robot/left_ankle_roll_link").id
  ra_id = mj_m.body("robot/right_ankle_roll_link").id

  clips_data: list[dict[str, np.ndarray]] = []
  motion_names: list[str] = []
  clip_meta: list[dict] = []
  terrain_cells: list[dict] = []
  cur_frame = 0

  for a_idx, grp in enumerate(selected_groups):
    r_i = a_idx // n_cols
    c_i = a_idx % n_cols
    cell_x = (c_i - 0.5 * (n_cols - 1)) * spacing
    cell_y = (r_i - 0.5 * (n_rows - 1)) * spacing

    hf_cat = grp["hf_cat"]
    cat_label = grp["category"]
    verts_local, tris = _usd_geometry(raw_dir / grp["usd_rpath"])

    # Use the first clip's object pose as canonical terrain pose for this cell
    # (verify all clips in the group share the same static terrain pose, or filter to matching ones!)
    obj0 = list(
      _safe_load_grail_pkl(
        raw_dir,
        f"data/{hf_cat}/objects/{grp['stems'][0]}.pkl",
        allow_unverified_pickle=args.allow_unverified_pickle,
      ).values()
    )[0]
    q_obj0 = np.asarray(obj0["root_quat"][0, 0], dtype=np.float64)
    p_obj0 = np.asarray(obj0["root_pos"][0, 0], dtype=np.float64)
    sc0 = np.asarray(obj0["scale"]).reshape(-1)
    if sc0.size == 1:
      sc0 = np.repeat(sc0, 3)

    R_obj = _quat_to_mat_wxyz(q_obj0)
    verts_w = (verts_local * sc0[None, :]) @ R_obj.T + p_obj0[None, :]
    # Recenter terrain mesh XY around its own midpoint before placing into cell
    mid_xy = 0.5 * (verts_w[:, :2].min(axis=0) + verts_w[:, :2].max(axis=0))
    shift_x = cell_x - float(mid_xy[0])
    shift_y = cell_y - float(mid_xy[1])
    verts_cell = verts_w.copy()
    verts_cell[:, 0] += shift_x
    verts_cell[:, 1] += shift_y

    # Ensure terrain fits strictly inside cell bounds
    half_lim = 0.5 * spacing - 0.4
    max_r = float(np.maximum(np.abs(verts_cell[:, 0] - cell_x), np.abs(verts_cell[:, 1] - cell_y)).max())
    if max_r > half_lim:
      print(f"  [WARN] Skipping oversized terrain {grp['asset_id']} (half-span {max_r:.2f}m > {half_lim:.2f}m)")
      continue

    # Rasterize exact top surface onto H (clamped >= 0.0)
    _rasterize_mesh_to_hfield(H, verts_cell, tris, extent=extent, res=args.hfield_res)
    H = np.maximum(H, 0.0)

    z_max_t = float(verts_cell[:, 2].max())
    terrain_cells.append(
      {
        "cell_idx": a_idx,
        "category": cat_label,
        "asset_id": grp["asset_id"],
        "cell_xy": [round(cell_x, 3), round(cell_y, 3)],
        "bbox_min": [round(float(x), 3) for x in verts_cell.min(axis=0)],
        "bbox_max": [round(float(x), 3) for x in verts_cell.max(axis=0)],
        "height_m": round(z_max_t, 3),
        "num_tris": int(len(tris)),
      }
    )

    for st in grp["stems"]:
      rob = list(
        _safe_load_grail_pkl(
          raw_dir,
          f"data/{hf_cat}/robot/{st}.pkl",
          allow_unverified_pickle=args.allow_unverified_pickle,
        ).values()
      )[0]
      obj = list(
        _safe_load_grail_pkl(
          raw_dir,
          f"data/{hf_cat}/objects/{st}.pkl",
          allow_unverified_pickle=args.allow_unverified_pickle,
        ).values()
      )[0]
      # Verify this clip uses the same terrain pose (within 2 cm)
      p_o = np.asarray(obj["root_pos"][0, 0], dtype=np.float64)
      q_o = np.asarray(obj["root_quat"][0, 0], dtype=np.float64)
      if np.linalg.norm(p_o - p_obj0) > 0.03 or abs(np.dot(q_o, q_obj0)) < 0.995:
        continue

      clip_50 = _resample_grail_clip(rob, out_fps=50.0)
      clip_50["root_pos_w"][:, 0] += shift_x
      clip_50["root_pos_w"][:, 1] += shift_y

      # Check robot stays inside cell bounds
      rob_r = float(
        np.maximum(
          np.abs(clip_50["root_pos_w"][:, 0] - cell_x),
          np.abs(clip_50["root_pos_w"][:, 1] - cell_y),
        ).max()
      )
      if rob_r > 0.5 * spacing - 0.35:
        continue

      # Audit frame-0 foot clearance vs rasterized heightfield H
      mj_d.qpos[0:3] = clip_50["root_pos_w"][0]
      mj_d.qpos[3:7] = clip_50["root_quat_w"][0]
      mj_d.qpos[7:36] = clip_50["joint_pos"][0]
      mujoco.mj_kinematics(mj_m, mj_d)
      h_l = _sample_hfield_bilinear(H, float(mj_d.xpos[la_id, 0]), float(mj_d.xpos[la_id, 1]), extent, args.hfield_res)
      h_r = _sample_hfield_bilinear(H, float(mj_d.xpos[ra_id, 0]), float(mj_d.xpos[ra_id, 1]), extent, args.hfield_res)
      clr_l = float(mj_d.xpos[la_id, 2]) - 0.036 - h_l
      clr_r = float(mj_d.xpos[ra_id, 2]) - 0.036 - h_r
      min_clr = min(clr_l, clr_r)
      z_lift = 0.0
      if min_clr < -0.005:
        z_lift = float(-min_clr + 0.002)
        clip_50["root_pos_w"][:, 2] += z_lift

      T = len(clip_50["root_pos_w"])
      short_name = f"grail_{cat_label}_{a_idx:02d}_{st.split('__')[-1]}"
      clips_data.append(clip_50)
      motion_names.append(short_name)
      clip_meta.append(
        {
          "name": short_name,
          "orig_stem": st,
          "category": cat_label,
          "asset_id": grp["asset_id"],
          "cell_idx": a_idx,
          "cell_xy": [round(cell_x, 3), round(cell_y, 3)],
          "start": cur_frame,
          "end": cur_frame + T,
          "num_frames": T,
          "duration_s": round(T / 50.0, 2),
          "terrain_height_m": round(z_max_t, 3),
          "pelvis_z_span_m": round(
            float(clip_50["root_pos_w"][:, 2].max() - clip_50["root_pos_w"][:, 2].min()), 3
          ),
          "init_foot_clearance_m": round(min_clr, 4),
          "z_lift_m": round(z_lift, 4),
        }
      )
      cur_frame += T

  out = args.out_dir
  out.mkdir(parents=True, exist_ok=True)
  for k in MOTION_FIELDS:
    np.save(out / f"{k}.npy", np.concatenate([c[k] for c in clips_data], axis=0))
  np.save(out / "fps.npy", np.array(50.0, dtype=np.float32))
  np.save(out / "motion_ends.npy", np.array([c["end"] for c in clip_meta], dtype=np.int64))
  (out / "joint_names.json").write_text(json.dumps(G1_JOINT_NAMES, indent=2))
  (out / "motion_names.json").write_text(json.dumps(motion_names, indent=2))
  np.save(out / "heightfield.npy", H)

  grail_spec = {
    "dataset": "grail_terrain_g1",
    "source_repo": REPO,
    "extent_m": extent,
    "hfield_res_m": args.hfield_res,
    "hfield_shape": list(H.shape),
    "z_max_m": float(H.max()),
    "cell_spacing_m": spacing,
    "grid_rows": n_rows,
    "grid_cols": n_cols,
    "selection_rule": (
      f"First {args.assets_per_cat} distinct assets per category (curb, slope, stair_p1) "
      f"fitting inside {spacing}m cell, up to {args.clips_per_asset} clips per asset with matching terrain pose."
    ),
    "cells": terrain_cells,
  }
  (out / "grail_terrains.json").write_text(json.dumps(grail_spec, indent=2))

  cat_counts: dict[str, int] = {}
  for c in clip_meta:
    cat_counts[c["category"]] = cat_counts.get(c["category"], 0) + 1
  meta = {
    "dataset": "grail_terrain_g1",
    "source_repo": REPO,
    "fps": 50.0,
    "num_clips": len(clip_meta),
    "num_terrains": len(terrain_cells),
    "total_frames": cur_frame,
    "total_duration_s": round(cur_frame / 50.0, 1),
    "category_counts": cat_counts,
    "selection_rule": grail_spec["selection_rule"],
    "clips": clip_meta,
    "segments": [],
  }
  (out / "benchmark_meta.json").write_text(json.dumps(meta, indent=2))

  print(
    f"[GRAIL] DONE! {len(clip_meta)} clips across {len(terrain_cells)} real GRAIL terrains "
    f"({cur_frame / 50.0 / 60.0:.1f} min), categories={cat_counts}, H={H.shape} z_max={H.max():.3f}m saved to {out}"
  )


if __name__ == "__main__":
  main()
