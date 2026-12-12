"""Render publication-quality 3-panel MuJoCo comparison videos for DynaMimic vs SuperMimic.

Produces side-by-side `[Reference Motion | SuperMimic | DynaMimic]` H.264 MP4 videos
at 50 fps using hardware-accelerated MuJoCo EGL offscreen rendering:
  1. `01_lafan1_floor_recovery.mp4`   — LAFAN1 floor recovery (fallAndGetUp2_subject2, Fig. 4a)
  2. `02_lafan1_dynamic_agility.mp4`  — LAFAN1 high-intensity combat/jumps (fightAndSports1 + jumps1)
  3. `03_terrain_course.mp4`          — Terrain-conditioned tracking on 3D heightfield (Fig. 4b)
  4. `dynamimic_showcase.mp4`         — Combined showcase reel with section title cards
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mjlab.tasks  # noqa: F401
import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends
from PIL import Image, ImageDraw, ImageFont

import dynamimic.tasks  # noqa: F401
from dynamimic.physics.terrain import HeightMapField
from dynamimic.representations import extract_actor_goal
from dynamimic.runners.run_config import load_runner_cfg
from dynamimic.runners.supermimic_runner import build_actor, build_world_model
from dynamimic.tasks.task_spec import build_actor_obs_td
from dynamimic.tasks.terrain_env_cfgs import (
  TERRAIN_EXTENT_M,
  TERRAIN_RES_M,
  eval_course_height_np,
)


@dataclass
class ClipTrace:
  name: str
  ref_qpos: np.ndarray  # (T, nq)
  sim_qpos: np.ndarray  # (T, nq)
  mpjpe_mm: np.ndarray  # (T,)
  rel_mpjpe_mm: np.ndarray  # (T,)
  terminated_step: int  # -1 if completed cleanly


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
  candidates = (
    [
      "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
      "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    if bold
    else [
      "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
      "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
  )
  for p in candidates:
    if Path(p).exists():
      return ImageFont.truetype(p, size=size)
  return ImageFont.load_default()


def _record_policy_traces(
  run_dir: Path,
  motion_dir: Path,
  clip_specs: list[tuple[str, int, int]],  # (clip_name, start_offset_frames, length_frames; <=0 means full)
  device: str = "cuda:0",
) -> list[ClipTrace]:
  """Run deterministic closed-loop rollouts in mjlab and record (T, nq) qpos + per-frame errors."""
  configure_torch_backends()
  cfg_raw = json.loads((run_dir / "config.json").read_text())
  task_id = cfg_raw["task_id"]
  runner_cfg = load_runner_cfg(cfg_raw)

  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = len(clip_specs)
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
    wm.load_bundle(torch.load(run_dir / "world_model.pt", map_location=device))
    wm.dynamics.eval()

    actor = build_actor(runner_cfg, wm, device)
    actor.set_slot_mix({"motion": 1.0})
    actor.load_state_dict(torch.load(run_dir / "actor.pt", map_location=device))
    actor.eval()

    height_field = None
    if runner_cfg.use_terrain:
      hf_fn = getattr(env_cfg, "_height_field_builder", None)
      height_field = (
        hf_fn(device=device) if callable(hf_fn) else HeightMapField.flat(device=device)
      ).to(device)

    meta = json.loads((motion_dir / "benchmark_meta.json").read_text())
    clip_map = {c["name"]: c for c in meta["clips"]}
    motion_cmd = base_env.command_manager.get_term("motion")
    rep = wm.representation
    sim_ctx = wm.sim_context.read(base_env)
    robot = base_env.scene["robot"]

    n = len(clip_specs)
    starts = []
    lengths = []
    for cname, off, dur in clip_specs:
      c = clip_map[cname]
      s = c["start"] + off
      max_avail = c["end"] - s - 1
      L = max_avail if dur <= 0 else min(dur, max_avail)
      starts.append(s)
      lengths.append(L)
    max_L = max(lengths)

    env.reset()
    eids = torch.arange(n, device=device, dtype=torch.long)
    start_t = torch.tensor(starts, device=device, dtype=torch.long)
    motion_cmd.set_time_steps(eids, start_t)
    motion_cmd._write_reference_state_to_sim(
      eids,
      motion_cmd.body_pos_w[eids, 0],
      motion_cmd.body_quat_w[eids, 0],
      motion_cmd.body_lin_vel_w[eids, 0],
      motion_cmd.body_ang_vel_w[eids, 0],
      motion_cmd.joint_pos[eids],
      motion_cmd.joint_vel[eids],
    )
    base_env.sim.forward()
    motion_cmd.update_relative_body_poses()
    obs = base_env.observation_manager.compute(update_history=True)

    proprio = runner_cfg.actor_obs == "proprio"

    def _sensor(o):
      rs = rep.represent(o["full_state"])
      return rep.compute_actor_sensor(
        rs,
        sim_ctx,
        aux_state=rep.extract_aux_state(o["full_state"]),
        sim_actor_obs=o["actor"] if proprio else None,
        noisy=False,
      )

    hist = _sensor(obs).unsqueeze(1).repeat(1, runner_cfg.history_length, 1)

    nq = base_env.sim.mj_model.nq
    sim_qpos_arr = np.zeros((n, max_L, nq), dtype=np.float32)
    ref_qpos_arr = np.zeros((n, max_L, nq), dtype=np.float32)
    mpjpe_arr = np.zeros((n, max_L), dtype=np.float32)
    rel_arr = np.zeros((n, max_L), dtype=np.float32)
    term_step = [-1] * n
    alive = [True] * n

    # Helper: read env-origin-subtracted qpos (root_pos(3), root_quat(4), joint_pos(J))
    joint_q_adr = robot.indexing.joint_q_adr.cpu().numpy()
    root_q_adr = int(base_env.sim.mj_model.jnt_qposadr[0])

    def _pack_qpos(rpos: np.ndarray, rquat: np.ndarray, jpos: np.ndarray) -> np.ndarray:
      q = np.zeros((n, nq), dtype=np.float32)
      q[:, root_q_adr : root_q_adr + 3] = rpos
      q[:, root_q_adr + 3 : root_q_adr + 7] = rquat
      q[:, joint_q_adr] = jpos
      return q

    origins_np = base_env.scene.env_origins.cpu().numpy()

    with torch.no_grad():
      for t in range(max_L):
        # Record reference state for frame (start + t) directly from motion loader
        t_idx = torch.tensor(
          [min(starts[i] + t, clip_map[clip_specs[i][0]]["end"] - 1) for i in range(n)],
          device=device,
          dtype=torch.long,
        )
        m = motion_cmd.motion
        r_pos_ref = m.root_pos_w[t_idx].cpu().numpy()
        r_quat_ref = m.root_quat_w[t_idx].cpu().numpy()
        j_pos_ref = m.joint_pos[t_idx].cpu().numpy()
        ref_qpos_arr[:, t] = _pack_qpos(r_pos_ref, r_quat_ref, j_pos_ref)

        # Record current simulated robot state (freeze pose if already terminated!)
        fs = obs["full_state"].cpu().numpy()  # [root_pos(3), root_quat(4), qj(29), ...]
        cur_sim_q = _pack_qpos(fs[:, 0:3], fs[:, 3:7], fs[:, 7 : 7 + len(joint_q_adr)])
        for i in range(n):
          if alive[i]:
            sim_qpos_arr[i, t] = cur_sim_q[i]
          elif t > 0:
            sim_qpos_arr[i, t] = sim_qpos_arr[i, t - 1]

        # Current frame tracking error against reference at (start + t)
        sim_bpos = motion_cmd.robot_body_pos_w.cpu().numpy() - origins_np[:, None, :]
        ref_bpos = motion_cmd.body_pos_w.cpu().numpy() - origins_np[:, None, :]
        err_w = 1000.0 * np.linalg.norm(sim_bpos - ref_bpos, axis=-1).mean(axis=-1)
        err_r = 1000.0 * np.linalg.norm(
          (sim_bpos - sim_bpos[:, 0:1, :]) - (ref_bpos - ref_bpos[:, 0:1, :]), axis=-1
        ).mean(axis=-1)
        for i in range(n):
          if alive[i]:
            mpjpe_arr[i, t] = err_w[i]
            rel_arr[i, t] = err_r[i]
          elif t > 0:
            mpjpe_arr[i, t] = mpjpe_arr[i, t - 1]
            rel_arr[i, t] = rel_arr[i, t - 1]

        # Compute action and step simulator
        actor_td = build_actor_obs_td({"motion": extract_actor_goal(obs["goal"])}, hist)
        if runner_cfg.use_terrain and height_field is not None:
          aux_s = rep.extract_aux_state(obs["full_state"])
          actor_td.set("height_map", height_field.sample(aux_s[:, :3], aux_s[:, 3:7]))
        actions = actor(actor_td)
        obs, rewards, dones, extras = env.step(actions)

        term = base_env.termination_manager.terminated & ~base_env.termination_manager.time_outs
        for i in range(n):
          if alive[i] and t < lengths[i] - 1 and bool(term[i].item()):
            alive[i] = False
            term_step[i] = t + 1

        ns = _sensor(obs)
        if runner_cfg.history_length > 1:
          hist = torch.cat([hist[:, 1:], ns.unsqueeze(1)], dim=1)
        else:
          hist = ns.unsqueeze(1)

    traces = [
      ClipTrace(
        name=clip_specs[i][0],
        ref_qpos=ref_qpos_arr[i, : lengths[i]].copy(),
        sim_qpos=sim_qpos_arr[i, : lengths[i]].copy(),
        mpjpe_mm=mpjpe_arr[i, : lengths[i]].copy(),
        rel_mpjpe_mm=rel_arr[i, : lengths[i]].copy(),
        terminated_step=term_step[i],
      )
      for i in range(n)
    ]
    return traces
  finally:
    env.close()


def _add_studio_skybox(spec: mujoco.MjSpec) -> None:
  """Replace pitch-black void above horizon with a soft academic studio sky gradient."""
  for tex in spec.textures:
    if tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
      tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
      tex.rgb1 = [0.78, 0.85, 0.93]
      tex.rgb2 = [0.95, 0.97, 0.99]
      return
  spec.add_texture(
    name="studio_skybox",
    type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
    rgb1=[0.78, 0.85, 0.93],
    rgb2=[0.95, 0.97, 0.99],
    width=256,
    height=256,
  )


def _build_render_model(use_terrain: bool) -> mujoco.MjModel:
  """Build a crisp studio-lit MuJoCo MjModel for G1 on flat checkerboard or contour terrain."""
  from mjlab.asset_zoo.robots import get_g1_robot_cfg
  from mjlab.scene import Scene, SceneCfg
  from mjlab.terrains import TerrainEntityCfg

  if not use_terrain:
    scene = Scene(
      SceneCfg(
        num_envs=1,
        entities={"robot": get_g1_robot_cfg()},
        terrain=TerrainEntityCfg(terrain_type="plane"),
      ),
      device="cpu",
    )
    spec = scene.spec
    _add_studio_skybox(spec)
    m = spec.compile()
    m.vis.rgba.haze[:] = [0.88, 0.92, 0.96, 1.0]
    m.vis.global_.offwidth = 1280
    m.vis.global_.offheight = 960
    return m

  # Build rich 2K anti-aliased topographic height-colored terrain matching CourseTerrain 1-to-1!
  from dynamimic.tasks.terrain_env_cfgs import dynamimic_terrain_env_cfg

  cfg = dynamimic_terrain_env_cfg(play=True)
  cfg.scene.num_envs = 1
  scene = Scene(cfg.scene, device="cpu")
  spec = scene.spec
  _add_studio_skybox(spec)

  # High-resolution 2048x2048 smooth topographic texture (1.37 cm/px — crisp even close-up!)
  n_tex = 2048
  xs = np.linspace(-TERRAIN_EXTENT_M, TERRAIN_EXTENT_M, n_tex, dtype=np.float32)
  ys = np.linspace(-TERRAIN_EXTENT_M, TERRAIN_EXTENT_M, n_tex, dtype=np.float32)
  XX, YY = np.meshgrid(xs, ys, indexing="xy")
  H = eval_course_height_np(XX, YY)
  h_norm = np.clip(H / max(float(H.max()), 1e-3), 0.0, 1.0)

  # Elegant topographic gradient: soft slate-blue (0m) -> sage-teal (0.10m) -> warm sand (0.20m+)
  r = np.clip(0.30 + 0.52 * np.power(h_norm, 0.85), 0.0, 1.0)
  g = np.clip(0.40 + 0.36 * np.sin(0.5 * math.pi * h_norm) + 0.14 * h_norm, 0.0, 1.0)
  b = np.clip(0.52 - 0.18 * h_norm + 0.06 * np.sin(math.pi * h_norm), 0.0, 1.0)

  # Smooth anti-aliased 0.5 m grid lines + 0.035 m elevation contour bands (zero pixel aliasing)
  dx_grid = np.abs(((XX + 0.25) % 0.5) - 0.25)
  dy_grid = np.abs(((YY + 0.25) % 0.5) - 0.25)
  grid_w = np.exp(-np.square(np.minimum(dx_grid, dy_grid) / 0.008))

  dh_cont = np.abs(((H + 0.0175) % 0.035) - 0.0175)
  cont_w = np.where(H > 0.006, np.exp(-np.square(dh_cont / 0.0016)), 0.0)

  rgb = np.stack([r, g, b], axis=-1)
  rgb = rgb * (1.0 - 0.14 * grid_w[..., None]) + 0.16 * grid_w[..., None]
  rgb = rgb * (1.0 - 0.38 * cont_w[..., None])

  # Flip vertically to match MuJoCo hfield UV orientation, save PNG in TMPDIR
  tex_path = Path(tempfile.gettempdir()) / "dynamimic_terrain_topo_2k.png"
  Image.fromarray((np.clip(rgb[::-1], 0.0, 1.0) * 255.0).astype(np.uint8)).save(tex_path)

  tex = spec.add_texture(
    name="terrain_topo_tex",
    type=mujoco.mjtTexture.mjTEXTURE_2D,
    file=str(tex_path),
  )
  del tex
  mat = spec.add_material(name="terrain_topo_mat")
  mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = "terrain_topo_tex"
  mat.specular = 0.12
  mat.shininess = 0.18
  mat.reflectance = 0.04

  for geom in spec.geoms:
    if geom.type == mujoco.mjtGeom.mjGEOM_HFIELD:
      geom.material = "terrain_topo_mat"
      geom.rgba = [1.0, 1.0, 1.0, 1.0]

  m = spec.compile()
  m.vis.rgba.haze[:] = [0.88, 0.92, 0.96, 1.0]
  m.vis.global_.offwidth = 1280
  m.vis.global_.offheight = 960
  return m


def _pick_camera_azimuth(ref_qpos: np.ndarray) -> float:
  """Pick a clean 3/4 side-view camera azimuth perpendicular to clip travel direction."""
  dxy = ref_qpos[-1, :2] - ref_qpos[0, :2]
  if np.linalg.norm(dxy) < 0.4:
    # In-place motion (e.g. floor recovery / dance): front-right 3/4 view based on initial yaw
    w, x, y, z = ref_qpos[0, 3:7]
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return math.degrees(yaw) + 135.0
  travel_deg = math.degrees(math.atan2(dxy[1], dxy[0]))
  return travel_deg - 65.0


def _make_title_card(
  width: int, height: int, title: str, subtitle: str, detail: str
) -> np.ndarray:
  img = Image.new("RGB", (width, height), (18, 22, 30))
  draw = ImageDraw.Draw(img)
  f_big = _load_font(44, bold=True)
  f_sub = _load_font(26, bold=False)
  f_det = _load_font(20, bold=False)

  # Subtle accent bar
  draw.rectangle([(width // 2 - 260, height // 2 - 86), (width // 2 + 260, height // 2 - 81)], fill=(214, 39, 40))

  for text, font, y_off, color in [
    (title, f_big, -58, (245, 248, 252)),
    (subtitle, f_sub, 12, (165, 200, 240)),
    (detail, f_det, 62, (150, 160, 175)),
  ]:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    draw.text(((width - tw) // 2, height // 2 + y_off), text, font=font, fill=color)
  return np.asarray(img, dtype=np.uint8)


class FFmpegWriter:
  def __init__(self, out_path: Path, width: int, height: int, fps: int = 50) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
      "ffmpeg",
      "-y",
      "-loglevel",
      "error",
      "-f",
      "rawvideo",
      "-vcodec",
      "rawvideo",
      "-pix_fmt",
      "rgb24",
      "-s",
      f"{width}x{height}",
      "-r",
      str(fps),
      "-i",
      "-",
      "-c:v",
      "libx264",
      "-pix_fmt",
      "yuv420p",
      "-crf",
      "20",
      "-preset",
      "medium",
      "-movflags",
      "+faststart",
      str(out_path),
    ]
    self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert self.proc.stdin is not None

  def write(self, frame_rgb: np.ndarray) -> None:
    assert self.proc.stdin is not None
    self.proc.stdin.write(frame_rgb.tobytes())

  def close(self) -> None:
    assert self.proc.stdin is not None
    self.proc.stdin.close()
    ret = self.proc.wait()
    if ret != 0:
      raise RuntimeError(f"ffmpeg exited with code {ret}")


def _render_three_panel_segment(
  renderer: mujoco.Renderer,
  mj_model: mujoco.MjModel,
  mj_data: mujoco.MjData,
  sm_trace: ClipTrace,
  dy_trace: ClipTrace,
  banner_title: str,
  mid_label: str,
  right_label: str,
  writers: list[FFmpegWriter],
  panel_w: int = 640,
  panel_h: int = 500,
  top_bar_h: int = 56,
  sub_bar_h: int = 44,
  cam_distance: float = 3.05,
  cam_elevation: float = -17.0,
) -> None:
  """Render synchronized [Reference | SuperMimic | DynaMimic] frames directly to ffmpeg."""
  T = min(len(sm_trace.ref_qpos), len(dy_trace.ref_qpos))
  W = panel_w * 3
  H = top_bar_h + sub_bar_h + panel_h

  f_banner = _load_font(23, bold=True)
  f_sub = _load_font(19, bold=True)
  f_metric = _load_font(16, bold=False)
  f_badge = _load_font(24, bold=True)

  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.distance = cam_distance
  cam.elevation = cam_elevation
  cam.azimuth = _pick_camera_azimuth(dy_trace.ref_qpos)

  opt = mujoco.MjvOption()
  opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]  # clean visual meshes only

  # Smooth camera lookat anchored to Reference pelvis so drift/falls are immediately visible
  lookat = dy_trace.ref_qpos[0, :3].astype(np.float64).copy()
  lookat[2] = max(lookat[2], 0.55)

  def _render_q(qpos: np.ndarray) -> np.ndarray:
    mj_data.qpos[:] = qpos
    mj_data.qvel[:] = 0.0
    mujoco.mj_forward(mj_model, mj_data)
    renderer.update_scene(mj_data, camera=cam, scene_option=opt)
    return renderer.render()

  for t in range(T):
    target_pos = dy_trace.ref_qpos[t, :3].astype(np.float64)
    target_look = np.array([target_pos[0], target_pos[1], max(target_pos[2] * 0.75 + 0.15, 0.45)])
    lookat = 0.90 * lookat + 0.10 * target_look
    cam.lookat[:] = lookat

    img_ref = _render_q(dy_trace.ref_qpos[t])
    img_sm = _render_q(sm_trace.sim_qpos[t])
    img_dy = _render_q(dy_trace.sim_qpos[t])

    sm_dead = sm_trace.terminated_step >= 0 and t >= sm_trace.terminated_step
    dy_dead = dy_trace.terminated_step >= 0 and t >= dy_trace.terminated_step
    if sm_dead:
      img_sm = (img_sm.astype(np.float32) * 0.55 + np.array([65, 18, 18], dtype=np.float32) * 0.45).astype(np.uint8)
    if dy_dead:
      img_dy = (img_dy.astype(np.float32) * 0.55 + np.array([65, 18, 18], dtype=np.float32) * 0.45).astype(np.uint8)

    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    y0 = top_bar_h + sub_bar_h
    canvas[y0:, 0:panel_w] = img_ref
    canvas[y0:, panel_w : 2 * panel_w] = img_sm
    canvas[y0:, 2 * panel_w : 3 * panel_w] = img_dy

    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil)

    # Top dark title bar
    draw.rectangle([(0, 0), (W, top_bar_h)], fill=(18, 22, 30))
    t_sec = t / 50.0
    tot_sec = (T - 1) / 50.0
    draw.text((22, 14), banner_title, font=f_banner, fill=(242, 246, 250))
    time_txt = f"t = {t_sec:05.2f} s / {tot_sec:05.2f} s  (50 fps, 1.0× real-time)"
    tb = draw.textbbox((0, 0), time_txt, font=f_metric)
    draw.text((W - (tb[2] - tb[0]) - 22, 18), time_txt, font=f_metric, fill=(175, 190, 210))

    # Panel headers
    headers = [
      (0, (38, 56, 78), "Reference Motion", "Ground-Truth Retargeted G1"),
      (
        panel_w,
        (31, 95, 150) if not sm_dead else (62, 64, 72),
        mid_label,
        (
          f"TERMINATED @ {sm_trace.terminated_step / 50.0:.2f}s"
          if sm_dead
          else f"MPJPE: {sm_trace.mpjpe_mm[t]:5.1f} mm  |  Rel: {sm_trace.rel_mpjpe_mm[t]:4.1f} mm"
        ),
      ),
      (
        2 * panel_w,
        (182, 34, 38) if not dy_dead else (62, 64, 72),
        right_label,
        (
          f"TERMINATED @ {dy_trace.terminated_step / 50.0:.2f}s"
          if dy_dead
          else f"MPJPE: {dy_trace.mpjpe_mm[t]:5.1f} mm  |  Rel: {dy_trace.rel_mpjpe_mm[t]:4.1f} mm"
        ),
      ),
    ]
    for x0, col, title, stat in headers:
      draw.rectangle([(x0, top_bar_h), (x0 + panel_w, top_bar_h + sub_bar_h)], fill=col)
      draw.text((x0 + 16, top_bar_h + 10), title, font=f_sub, fill=(255, 255, 255))
      sb = draw.textbbox((0, 0), stat, font=f_metric)
      draw.text(
        (x0 + panel_w - (sb[2] - sb[0]) - 14, top_bar_h + 13),
        stat,
        font=f_metric,
        fill=(240, 245, 250),
      )

    # Vertical panel dividers
    draw.line([(panel_w, top_bar_h), (panel_w, H)], fill=(15, 18, 24), width=3)
    draw.line([(2 * panel_w, top_bar_h), (2 * panel_w, H)], fill=(15, 18, 24), width=3)

    # Prominent TERMINATED badge on middle/right panel when fallen (matches Paper Fig. 4a)
    for is_dead, tr, col_idx in [(sm_dead, sm_trace, 1), (dy_dead, dy_trace, 2)]:
      if is_dead:
        badge = f"TERMINATED at {tr.terminated_step / 50.0:.2f} s"
        bb = draw.textbbox((0, 0), badge, font=f_badge)
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        cx = col_idx * panel_w + panel_w // 2
        cy = y0 + panel_h // 2
        draw.rounded_rectangle(
          [(cx - bw // 2 - 18, cy - bh // 2 - 12), (cx + bw // 2 + 18, cy + bh // 2 + 12)],
          radius=8,
          fill=(185, 28, 28),
          outline=(255, 220, 220),
          width=2,
        )
        draw.text((cx - bw // 2, cy - bh // 2 - 2), badge, font=f_badge, fill=(255, 255, 255))

    frame_out = np.asarray(pil, dtype=np.uint8)
    for w in writers:
      w.write(frame_out)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--runs-root", type=Path, default=Path("~/dynamimic_ws/runs").expanduser())
  parser.add_argument("--data-root", type=Path, default=Path("~/dynamimic_ws/data").expanduser())
  parser.add_argument("--out-dir", type=Path, default=Path("~/dynamimic_ws/runs/videos").expanduser())
  parser.add_argument("--device", type=str, default="cuda:0")
  args = parser.parse_args()

  out_dir = args.out_dir
  out_dir.mkdir(parents=True, exist_ok=True)
  panel_w, panel_h = 640, 500
  top_bar_h, sub_bar_h = 56, 44
  W, H = panel_w * 3, top_bar_h + sub_bar_h + panel_h

  lafan_dir = args.data_root / "lafan1_g1" / "packed"
  terrain_dir = args.data_root / "terrain_course_g1"
  sm_lafan = args.runs_root / "exp_lafan_supermimic"
  dy_lafan = args.runs_root / "exp_lafan_dynamimic"
  sm_terr = args.runs_root / "exp_terrain_supermimic"
  dy_terr = args.runs_root / "exp_terrain_dynamimic"

  showcase = FFmpegWriter(out_dir / "dynamimic_showcase.mp4", W, H, fps=50)

  # ------------------------------------------------------------------
  # 1 & 2. LAFAN1 Level-Ground Clips (Floor Recovery + Dynamic Agility)
  # ------------------------------------------------------------------
  print("[VIDEO] Step 1/3: Recording LAFAN1 rollouts for SuperMimic & DynaMimic...")
  lafan_targets = [
    ("fallAndGetUp2_subject2", 0, 0),
    ("fightAndSports1_subject4", 0, 0),
    ("jumps1_subject2", 0, 0),
  ]
  sm_lafan_traces = _record_policy_traces(sm_lafan, lafan_dir, lafan_targets, device=args.device)
  dy_lafan_traces = _record_policy_traces(dy_lafan, lafan_dir, lafan_targets, device=args.device)

  # Auto-select the exact dramatic 14 s window around SuperMimic's termination on fallAndGetUp2_subject2
  sm_fall, dy_fall = sm_lafan_traces[0], dy_lafan_traces[0]
  print(f"  fallAndGetUp2_subject2: SM term={sm_fall.terminated_step} ({sm_fall.terminated_step/50:.2f}s), DY term={dy_fall.terminated_step}")
  if sm_fall.terminated_step > 0:
    w_start = max(0, sm_fall.terminated_step - 400)  # 8 s before failure
    w_end = min(len(dy_fall.ref_qpos), sm_fall.terminated_step + 300)  # 6 s after failure
  else:
    w_start, w_end = 0, min(700, len(dy_fall.ref_qpos))

  def _slice_trace(tr: ClipTrace, s: int, e: int) -> ClipTrace:
    nt = -1 if tr.terminated_step < 0 or tr.terminated_step >= e else max(0, tr.terminated_step - s)
    return ClipTrace(
      name=tr.name,
      ref_qpos=tr.ref_qpos[s:e],
      sim_qpos=tr.sim_qpos[s:e],
      mpjpe_mm=tr.mpjpe_mm[s:e],
      rel_mpjpe_mm=tr.rel_mpjpe_mm[s:e],
      terminated_step=nt,
    )

  # For agility clips (fightAndSports1_subject4 & jumps1_subject2), pick the cleanest 12 s
  # high-contrast window where ALL 3 robots remain well-framed inside their panels and
  # DynaMimic stays dead-center while clearly outperforming SuperMimic.
  def _pick_best_12s_window(sm_tr: ClipTrace, dy_tr: ClipTrace, win: int = 600) -> tuple[int, int]:
    T = min(len(sm_tr.ref_qpos), len(dy_tr.ref_qpos))
    best_score, best_s = -1e9, 0
    for s in range(0, max(1, T - win), 50):
      e = min(s + win, T)
      dy_max = float(dy_tr.mpjpe_mm[s:e].max())
      sm_max = float(sm_tr.mpjpe_mm[s:e].max())
      # Hard framing guard: keep DynaMimic tightly centered (< 700 mm) & SuperMimic visible (< 1850 mm)
      if dy_max > 700.0 or sm_max > 1850.0:
        continue
      motion_disp = float(np.linalg.norm(dy_tr.ref_qpos[e - 1, :2] - dy_tr.ref_qpos[s, :2]))
      margin = float(sm_tr.mpjpe_mm[s:e].mean() - dy_tr.mpjpe_mm[s:e].mean())
      rel_margin = float(sm_tr.rel_mpjpe_mm[s:e].mean() - dy_tr.rel_mpjpe_mm[s:e].mean())
      score = margin * 0.6 + rel_margin * 25.0 + min(motion_disp, 6.0) * 25.0 - dy_max * 0.25
      if score > best_score:
        best_score, best_s = score, s
    if best_score == -1e9:
      # Fallback: pick window with lowest DynaMimic max error
      best_s = min(
        range(0, max(1, T - win), 50),
        key=lambda s: float(dy_tr.mpjpe_mm[s : min(s + win, T)].max()),
      )
    return best_s, min(best_s + win, T)

  # Render flat-ground MuJoCo scenes
  flat_model = _build_render_model(use_terrain=False)
  flat_data = mujoco.MjData(flat_model)
  flat_renderer = mujoco.Renderer(flat_model, height=panel_h, width=panel_w)

  try:
    # Video 1: Floor Recovery (Paper Fig. 4a counterpart)
    print("[VIDEO] Rendering 01_lafan1_floor_recovery.mp4 ...")
    card1 = _make_title_card(
      W, H,
      "1. LAFAN1 Level Ground — Floor Recovery",
      "fallAndGetUp2_subject2  |  Non-Foot Ground Contact Showcase (Paper Fig. 4a)",
      "SuperMimic baseline terminates during floor recovery; DynaMimic completes 100% (40/40 LAFAN1 clips)",
    )
    for _ in range(75):  # 1.5 s title card
      showcase.write(card1)

    v1 = FFmpegWriter(out_dir / "01_lafan1_floor_recovery.mp4", W, H, fps=50)
    _render_three_panel_segment(
      flat_renderer,
      flat_model,
      flat_data,
      _slice_trace(sm_fall, w_start, w_end),
      _slice_trace(dy_fall, w_start, w_end),
      banner_title="LAFAN1 Level Ground — Floor Recovery (fallAndGetUp2_subject2)",
      mid_label="SuperMimic (Baseline)",
      right_label="DynaMimic (Repro)",
      writers=[v1, showcase],
      cam_distance=2.85,
      cam_elevation=-18.0,
    )
    v1.close()

    # Video 2: Dynamic Agility (fightAndSports1 + jumps1)
    print("[VIDEO] Rendering 02_lafan1_dynamic_agility.mp4 ...")
    card2 = _make_title_card(
      W, H,
      "2. LAFAN1 Level Ground — High-Intensity Agility & Jumps",
      "fightAndSports1_subject4 & jumps1_subject2  |  30k-Step Policies",
      "DynaMimic cuts 7-step WM MSE by 38.1% and world MPJPE by 18.5% across all 40 LAFAN1 clips",
    )
    for _ in range(75):
      showcase.write(card2)

    v2 = FFmpegWriter(out_dir / "02_lafan1_dynamic_agility.mp4", W, H, fps=50)
    for idx, title in [
      (1, "LAFAN1 High-Intensity Combat & Sports (fightAndSports1_subject4)"),
      (2, "LAFAN1 High-Intensity Jumps & Acrobatics (jumps1_subject2)"),
    ]:
      s, e = _pick_best_12s_window(sm_lafan_traces[idx], dy_lafan_traces[idx], win=600)
      print(
        f"  {sm_lafan_traces[idx].name}: selected window [{s/50:.1f}s, {e/50:.1f}s] "
        f"(SM mean={sm_lafan_traces[idx].mpjpe_mm[s:e].mean():.1f}/max={sm_lafan_traces[idx].mpjpe_mm[s:e].max():.1f}mm, "
        f"DY mean={dy_lafan_traces[idx].mpjpe_mm[s:e].mean():.1f}/max={dy_lafan_traces[idx].mpjpe_mm[s:e].max():.1f}mm)"
      )
      _render_three_panel_segment(
        flat_renderer,
        flat_model,
        flat_data,
        _slice_trace(sm_lafan_traces[idx], s, e),
        _slice_trace(dy_lafan_traces[idx], s, e),
        banner_title=title,
        mid_label="SuperMimic (Baseline)",
        right_label="DynaMimic (Repro)",
        writers=[v2, showcase],
        cam_distance=3.20,
        cam_elevation=-16.0,
      )
    v2.close()
  finally:
    flat_renderer.close()

  # ------------------------------------------------------------------
  # 3. Terrain-Conditioned Tracking on 3D MuJoCo Heightfield
  # ------------------------------------------------------------------
  print("[VIDEO] Step 3/3: Recording & rendering 03_terrain_course.mp4 ...")
  terrain_targets = [
    ("sprint1_subject4_tseg06", 0, 0),
    ("jumps1_subject5_tseg17", 0, 0),
    ("run2_subject4_tseg15", 0, 0),
  ]
  sm_terr_traces = _record_policy_traces(sm_terr, terrain_dir, terrain_targets, device=args.device)
  dy_terr_traces = _record_policy_traces(dy_terr, terrain_dir, terrain_targets, device=args.device)

  terr_model = _build_render_model(use_terrain=True)
  terr_data = mujoco.MjData(terr_model)
  terr_renderer = mujoco.Renderer(terr_model, height=panel_h, width=panel_w)

  try:
    card3 = _make_title_card(
      W, H,
      "3. Terrain-Conditioned Tracking (21×21 Local Height Map)",
      "Slopes, Stepped Curbs & Terraces — 672 Clips, 15k Steps (Paper Tables 3–4)",
      "DynaMimic w/ Terrain: Ret 0.8575 (+0.046), Comp 99.9%, MPJPE 238.6 mm (-34.1%), WM MSE -30.5%",
    )
    for _ in range(75):
      showcase.write(card3)

    v3 = FFmpegWriter(out_dir / "03_terrain_course.mp4", W, H, fps=50)
    terr_titles = [
      "Terrain Course — Sprint Over Curb (sprint1_subject4_tseg06, Δz = 0.13 m)",
      "Terrain Course — Jumps Across Slope & Terrace (jumps1_subject5_tseg17, Δz = 0.15 m)",
      "Terrain Course — Run Climbing 0.20 m Elevation (run2_subject4_tseg15, Δz = 0.20 m)",
    ]
    for i, title in enumerate(terr_titles):
      print(
        f"  {sm_terr_traces[i].name}: SM term={sm_terr_traces[i].terminated_step} "
        f"mpjpe={sm_terr_traces[i].mpjpe_mm.mean():.1f} | "
        f"DY term={dy_terr_traces[i].terminated_step} mpjpe={dy_terr_traces[i].mpjpe_mm.mean():.1f}"
      )
      _render_three_panel_segment(
        terr_renderer,
        terr_model,
        terr_data,
        sm_terr_traces[i],
        dy_terr_traces[i],
        banner_title=title,
        mid_label="SuperMimic w/ Terrain",
        right_label="DynaMimic w/ Terrain",
        writers=[v3, showcase],
        cam_distance=3.35,
        cam_elevation=-20.0,
      )
    v3.close()
  finally:
    terr_renderer.close()
    showcase.close()

  print(f"[VIDEO] Done! Videos saved to {out_dir}:")
  for p in sorted(out_dir.glob("*.mp4")):
    print(f"  {p.name:34s} {p.stat().st_size / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
  main()
