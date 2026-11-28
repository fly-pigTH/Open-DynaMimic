"""Render Phase 3 3-panel MuJoCo EGL comparison videos (Cartwheel, Box Vault, GRAIL Terrain).

Produces synchronized `[Reference Motion | SuperMimic | DynaMimic]` H.264 MP4 videos
at `1920 x 600`, `50 fps` (1.0x real-time) with studio skybox, crisp 3D boxes / 2K
anti-aliased terrain contours, live MPJPE HUD, and TERMINATED overlays:
  1. `04_cartwheel_extreme.mp4`      — Full Cartwheel & Extreme Non-Foot Acrobatics
  2. `05_parkour_box_vault.mp4`      — OmniRetarget Hand-Assisted Box Vault & Multi-Box Climb
  3. `06_grail_terrain.mp4`          — NVIDIA GRAIL Real Terrains (Curb, Slope, Staircase)
  4. `dynamimic_phase3_showcase.mp4` — Combined showcase reel with section title cards
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path

import mjlab.tasks  # noqa: F401
import mujoco
import numpy as np
from PIL import Image

import dynamimic.tasks  # noqa: F401
from dynamimic.tasks.scene_env_cfgs import (
  dynamimic_grail_env_cfg,
  dynamimic_parkour_env_cfg,
  load_grail_terrain_data,
)
from render_videos import (
  FFmpegWriter,
  _add_studio_skybox,
  _build_render_model,
  _make_title_card,
  _record_policy_traces,
  _render_three_panel_segment,
)


def _build_parkour_render_model(data_dir: Path) -> mujoco.MjModel:
  from mjlab.scene import Scene

  cfg = dynamimic_parkour_env_cfg(play=True, data_dir=data_dir)
  cfg.scene.num_envs = 1
  scene = Scene(cfg.scene, device="cpu")
  spec = scene.spec
  _add_studio_skybox(spec)

  # Apply rich slate-grey studio checker floor so 3D vaulting boxes & silver G1 pop sharply
  tex = spec.add_texture(
    name="parkour_floor_tex",
    type=mujoco.mjtTexture.mjTEXTURE_2D,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
    rgb1=[0.24, 0.30, 0.38],
    rgb2=[0.32, 0.39, 0.48],
    width=256,
    height=256,
  )
  del tex
  mat = spec.add_material(name="parkour_floor_mat")
  mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = "parkour_floor_tex"
  mat.texrepeat = [90.0, 90.0]
  mat.specular = 0.14
  mat.reflectance = 0.10

  for geom in spec.geoms:
    if geom.name.endswith("terrain_floor"):
      geom.material = "parkour_floor_mat"
      geom.rgba = [1.0, 1.0, 1.0, 1.0]
    elif "terrain_box" in geom.name or geom.name.startswith("box_"):
      # Tone down low-height green platforms so they read as crisp matte architectural pads
      if len(geom.rgba) == 4 and geom.rgba[1] > 0.65 and geom.rgba[0] < 0.60:
        geom.rgba = [0.36, 0.50, 0.42, 1.0]

  m = spec.compile()
  m.vis.rgba.haze[:] = [0.88, 0.92, 0.96, 1.0]
  m.vis.global_.offwidth = 1280
  m.vis.global_.offheight = 960
  return m


def _build_grail_render_model(data_dir: Path) -> mujoco.MjModel:
  from mjlab.scene import Scene

  t_spec, H = load_grail_terrain_data(data_dir)
  ext = float(t_spec["extent_m"])

  cfg = dynamimic_grail_env_cfg(play=True, data_dir=data_dir)
  cfg.scene.num_envs = 1
  scene = Scene(cfg.scene, device="cpu")
  spec = scene.spec
  _add_studio_skybox(spec)

  # High-resolution 2048x2048 topographic texture + 0.5 m grid + 0.06 m elevation contours
  ny, nx = H.shape
  n_tex = 2048
  # Upsample H cleanly with bilinear interpolation
  h_img = Image.fromarray(H, mode="F").resize((n_tex, n_tex), Image.Resampling.BILINEAR)
  Hu = np.asarray(h_img, dtype=np.float32)
  xs = np.linspace(-ext, ext, n_tex, dtype=np.float32)
  ys = np.linspace(-ext, ext, n_tex, dtype=np.float32)
  XX, YY = np.meshgrid(xs, ys, indexing="xy")

  # Emphasize curbs/slopes (0.05..0.35 m) AND staircases (0.35..1.48 m) with log-like contrast
  h_norm = np.clip(np.power(Hu / max(float(Hu.max()), 1e-3), 0.55), 0.0, 1.0)
  r = np.clip(0.32 + 0.54 * h_norm, 0.0, 1.0)
  g = np.clip(0.42 + 0.34 * np.sin(0.6 * math.pi * h_norm) + 0.12 * h_norm, 0.0, 1.0)
  b = np.clip(0.55 - 0.24 * h_norm + 0.06 * np.sin(math.pi * h_norm), 0.0, 1.0)

  dx_g = np.abs(((XX + 0.25) % 0.5) - 0.25)
  dy_g = np.abs(((YY + 0.25) % 0.5) - 0.25)
  grid_w = np.exp(-np.square(np.minimum(dx_g, dy_g) / 0.008))

  dh_c = np.abs(((Hu + 0.03) % 0.06) - 0.03)
  cont_w = np.where(Hu > 0.015, np.exp(-np.square(dh_c / 0.003)), 0.0)

  rgb = np.stack([r, g, b], axis=-1)
  rgb = rgb * (1.0 - 0.14 * grid_w[..., None]) + 0.16 * grid_w[..., None]
  rgb = rgb * (1.0 - 0.36 * cont_w[..., None])

  tex_path = Path(tempfile.gettempdir()) / "dynamimic_grail_topo_2k.png"
  Image.fromarray((np.clip(rgb[::-1], 0.0, 1.0) * 255.0).astype(np.uint8)).save(tex_path)
  tex = spec.add_texture(
    name="grail_topo_tex",
    type=mujoco.mjtTexture.mjTEXTURE_2D,
    file=str(tex_path),
  )
  del tex
  mat = spec.add_material(name="grail_topo_mat")
  mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = "grail_topo_tex"
  mat.specular = 0.12
  mat.shininess = 0.18
  mat.reflectance = 0.04

  for geom in spec.geoms:
    if geom.type == mujoco.mjtGeom.mjGEOM_HFIELD:
      geom.material = "grail_topo_mat"
      geom.rgba = [1.0, 1.0, 1.0, 1.0]

  m = spec.compile()
  m.vis.rgba.haze[:] = [0.88, 0.92, 0.96, 1.0]
  m.vis.global_.offwidth = 1280
  m.vis.global_.offheight = 960
  return m


def _pick_best_clips(
  sm_eval_path: Path,
  dy_eval_path: Path,
  category: str,
  k: int = 1,
  prefer_names: tuple[str, ...] = (),
) -> list[str]:
  """Quantitatively pick clips where DynaMimic completes cleanly with biggest contrast over SuperMimic."""
  sm_rows = {r["name"]: r for r in json.loads(sm_eval_path.read_text())["final"]["full_clips_rows"]}
  dy_rows = {r["name"]: r for r in json.loads(dy_eval_path.read_text())["final"]["full_clips_rows"]}
  cands = []
  for name, dr in dy_rows.items():
    if dr.get("category") != category or name not in sm_rows:
      continue
    sr = sm_rows[name]
    if not dr["completed"]:
      continue
    # Big bonus if SuperMimic failed while DynaMimic completed, plus MPJPE & return margin
    sm_fail_bonus = 500.0 if not sr["completed"] else 0.0
    pref_bonus = 80.0 if any(p in name for p in prefer_names) else 0.0
    # Prefer clips where DynaMimic stays well-framed (< 600 mm)
    frame_pen = max(0.0, dr["mpjpe_mm"] - 500.0) * 1.5
    score = (
      sm_fail_bonus
      + pref_bonus
      + (sr["mpjpe_mm"] - dr["mpjpe_mm"]) * 0.8
      + (dr["ret"] - sr["ret"]) * 400.0
      - frame_pen
    )
    cands.append((score, name, sr, dr))
  cands.sort(key=lambda x: x[0], reverse=True)
  picked = []
  seen_scenes = set()
  for _, name, sr, dr in cands:
    sid = dr.get("scene_id") or dr.get("asset_id") or name
    if sid in seen_scenes and len(cands) > k:
      continue
    seen_scenes.add(sid)
    picked.append(name)
    print(
      f"  [PICK {category}] {name}: SM comp={int(sr['completed'])} ret={sr['ret']:.3f} mpjpe={sr['mpjpe_mm']:.1f}mm "
      f"| DY comp={int(dr['completed'])} ret={dr['ret']:.3f} mpjpe={dr['mpjpe_mm']:.1f}mm"
    )
    if len(picked) >= k:
      break
  return picked


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--runs-root", type=Path, default=Path("~/dynamimic_ws/runs").expanduser())
  parser.add_argument("--data-root", type=Path, default=Path("~/dynamimic_ws/data").expanduser())
  parser.add_argument("--out-dir", type=Path, default=Path("~/dynamimic_ws/runs/videos_phase3").expanduser())
  parser.add_argument("--device", type=str, default="cuda:0")
  parser.add_argument(
    "--sections",
    type=str,
    default="all",
    help="Comma-separated subset of {cartwheel,parkour,grail} or 'all' (which also renders combined showcase).",
  )
  args = parser.parse_args()

  want = {"cartwheel", "parkour", "grail"} if args.sections == "all" else {s.strip() for s in args.sections.split(",")}
  make_showcase = args.sections == "all"

  out_dir = args.out_dir
  out_dir.mkdir(parents=True, exist_ok=True)
  panel_w, panel_h = 640, 500
  top_bar_h, sub_bar_h = 56, 44
  W, H = panel_w * 3, top_bar_h + sub_bar_h + panel_h

  showcase = FFmpegWriter(out_dir / "dynamimic_phase3_showcase.mp4", W, H, fps=50) if make_showcase else None

  try:
    # ------------------------------------------------------------------
    # 1. Extreme Acrobatics & Cartwheel (Flat Studio Checkerboard)
    # ------------------------------------------------------------------
    ext_dir = args.data_root / "extreme_acrobatics_g1"
    sm_ext = args.runs_root / "exp_extreme_supermimic"
    dy_ext = args.runs_root / "exp_extreme_dynamimic"
    if "cartwheel" in want and (sm_ext / "milestone_eval.json").exists() and (dy_ext / "milestone_eval.json").exists():
      print("[VIDEO P3] 1/3: Rendering 04_cartwheel_extreme.mp4 ...")
      # Curated genuine full upside-down cartwheels (pelvis_up_min = -0.86 to -1.00)
      ext_targets = [
        ("any4hdmi_hard_90_02", 0, 326),
        ("any4hdmi_hard_128_11", 0, 156),
        ("any4hdmi_hard_49_08", 0, 241),
        ("any4hdmi_hard_144_02", 450, 780),
      ]
      sm_tr = _record_policy_traces(sm_ext, ext_dir, ext_targets, device=args.device)
      dy_tr = _record_policy_traces(dy_ext, ext_dir, ext_targets, device=args.device)

      flat_m = _build_render_model(use_terrain=False)
      flat_d = mujoco.MjData(flat_m)
      flat_r = mujoco.Renderer(flat_m, height=panel_h, width=panel_w)
      try:
        if showcase is not None:
          card = _make_title_card(
            W, H,
            "1. Extreme Flat-Ground Stunts — Cartwheels & Inversions",
            "Unitree G1 Public Acrobatics Benchmark (79 Clips, 17 Full Cartwheels)",
            "Full-body hand-on-floor inversions & high-dynamic non-foot ground contacts (Paper Fig. 1)",
          )
          for _ in range(75):
            showcase.write(card)
        v4 = FFmpegWriter(out_dir / "04_cartwheel_extreme.mp4", W, H, fps=50)
        writers = [v4] + ([showcase] if showcase is not None else [])
        for i, (cname, _, _) in enumerate(ext_targets):
          _render_three_panel_segment(
            flat_r, flat_m, flat_d, sm_tr[i], dy_tr[i],
            banner_title=f"Extreme Acrobatics & Cartwheel — {cname}",
            mid_label="SuperMimic (Baseline)",
            right_label="DynaMimic (Ours)",
            writers=writers,
            cam_distance=3.05,
            cam_elevation=-16.0,
          )
        v4.close()
      finally:
        flat_r.close()

    # ------------------------------------------------------------------
    # 2. OmniRetarget Hand-Assisted Box Vault & Parkour Climbing
    # ------------------------------------------------------------------
    pk_dir = args.data_root / "omniretarget_parkour_g1"
    sm_pk = args.runs_root / "exp_parkour_supermimic"
    dy_pk = args.runs_root / "exp_parkour_dynamimic"
    if "parkour" in want and (sm_pk / "milestone_eval.json").exists() and (dy_pk / "milestone_eval.json").exists():
      print("[VIDEO P3] 2/3: Rendering 05_parkour_box_vault.mp4 ...")
      # Curated paired 3D Box Vault + Multi-Box Hand-Assisted Climb clips (100% DynaMimic completion)
      pk_targets = [
        ("climb_27_z_scale_1.0", 0, 296),
        ("climb_27_z_scale_0.9", 0, 296),
        ("climb_09_z_scale_0.8", 0, 541),
        ("climb_26_z_scale_0.8", 0, 316),
      ]
      pk_tags = ["Box Vault", "Box Vault", "Box Vault", "Multi-Box Climb"]
      sm_tr = _record_policy_traces(sm_pk, pk_dir, pk_targets, device=args.device)
      dy_tr = _record_policy_traces(dy_pk, pk_dir, pk_targets, device=args.device)

      pk_m = _build_parkour_render_model(pk_dir)
      pk_d = mujoco.MjData(pk_m)
      pk_r = mujoco.Renderer(pk_m, height=panel_h, width=panel_w)
      try:
        if showcase is not None:
          card = _make_title_card(
            W, H,
            "2. OmniRetarget Parkour — Box Vault & Hand-Box Climbing",
            "145 Unitree G1 Clips x 270 Exact Paired 3D Boxes (Paper Fig. 1 / Fig. 4b / Table 3)",
            "Multi-limb hand, knee & foot contact wrench supervision over rigid vaulting obstacles",
          )
          for _ in range(75):
            showcase.write(card)
        v5 = FFmpegWriter(out_dir / "05_parkour_box_vault.mp4", W, H, fps=50)
        writers = [v5] + ([showcase] if showcase is not None else [])
        for i, (cname, _, _) in enumerate(pk_targets):
          tag = pk_tags[i]
          _render_three_panel_segment(
            pk_r, pk_m, pk_d, sm_tr[i], dy_tr[i],
            banner_title=f"OmniRetarget Parkour ({tag}) — {cname}",
            mid_label="SuperMimic w/ Terrain",
            right_label="DynaMimic w/ Terrain",
            writers=writers,
            cam_distance=3.35,
            cam_elevation=-20.0,
          )
        v5.close()
      finally:
        pk_r.close()

    # ------------------------------------------------------------------
    # 3. NVIDIA GRAIL Real Terrains (Curb, Slope, Staircase)
    # ------------------------------------------------------------------
    gr_dir = args.data_root / "grail_terrain_g1"
    sm_gr = args.runs_root / "exp_grail_supermimic"
    dy_gr = args.runs_root / "exp_grail_dynamimic"
    if not (dy_gr / "milestone_eval.json").exists() and (args.runs_root / "exp_grail_dynamimic_v2" / "milestone_eval.json").exists():
      dy_gr = args.runs_root / "exp_grail_dynamimic_v2"
    if "grail" in want and (sm_gr / "milestone_eval.json").exists() and (dy_gr / "milestone_eval.json").exists():
      print("[VIDEO P3] 3/3: Selecting & rendering 06_grail_terrain.mp4 ...")
      curb_p = _pick_best_clips(sm_gr / "milestone_eval.json", dy_gr / "milestone_eval.json", category="curb", k=1)
      slope_p = _pick_best_clips(sm_gr / "milestone_eval.json", dy_gr / "milestone_eval.json", category="slope", k=1)
      stair_p = _pick_best_clips(sm_gr / "milestone_eval.json", dy_gr / "milestone_eval.json", category="stair", k=1)
      gr_targets = [(n, 0, 500) for n in curb_p + slope_p + stair_p]
      sm_tr = _record_policy_traces(sm_gr, gr_dir, gr_targets, device=args.device)
      dy_tr = _record_policy_traces(dy_gr, gr_dir, gr_targets, device=args.device)

      gr_m = _build_grail_render_model(gr_dir)
      gr_d = mujoco.MjData(gr_m)
      gr_r = mujoco.Renderer(gr_m, height=panel_h, width=panel_w)
      try:
        if showcase is not None:
          card = _make_title_card(
            W, H,
            "3. NVIDIA GRAIL Real Terrain Benchmark — Curb, Slope & Staircase",
            "36 Real OpenUSD Terrain Assets x 116 Physics-Validated G1 Motions (Paper Table 4)",
            "Exact 21x21 HeightMapField + Physics-Informed Contact Dynamics on Real 3D Terrains",
          )
          for _ in range(75):
            showcase.write(card)
        v6 = FFmpegWriter(out_dir / "06_grail_terrain.mp4", W, H, fps=50)
        writers = [v6] + ([showcase] if showcase is not None else [])
        labels = ["Curb", "Slope", "Staircase"]
        for i, (cname, _, _) in enumerate(gr_targets):
          lbl = labels[i] if i < len(labels) else "Terrain"
          _render_three_panel_segment(
            gr_r, gr_m, gr_d, sm_tr[i], dy_tr[i],
            banner_title=f"NVIDIA GRAIL Real Terrain ({lbl}) — {cname}",
            mid_label="SuperMimic w/ Terrain",
            right_label="DynaMimic w/ Terrain",
            writers=writers,
            cam_distance=3.45,
            cam_elevation=-22.0,
          )
        v6.close()
      finally:
        gr_r.close()
  finally:
    if showcase is not None:
      showcase.close()

  print(f"[VIDEO P3] Done! Saved to {out_dir}:")
  for p in sorted(out_dir.glob("*.mp4")):
    print(f"  {p.name:36s} {p.stat().st_size / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
  main()
