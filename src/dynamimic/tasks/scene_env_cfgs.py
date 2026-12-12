"""Paired 3D Box-Vault (OmniRetarget) and Real Terrain (NVIDIA GRAIL) env configs.

Provides exact paired MuJoCo Warp scenes and 1-to-1 differentiable HeightMapFields for:
  1. `SuperMimic-Parkour-G1` / `DynaMimic-Parkour-G1`:
     - Loads `scene_boxes.json` & `heightfield.npy` prepared by `scripts/prepare_omniretarget.py`.
     - Attaches the floor slab and every exact oriented `mjGEOM_BOX` obstacle under a single
       static child body `terrain_env` (welded to world, zero extra DoFs) so
       `LinkWrenchSensor(secondary=body("terrain_env"))` captures 100% of floor + box
       contact wrenches across hands, knees, torso, and feet while excluding self-collisions.
  2. `SuperMimic-GRAIL-G1` / `DynaMimic-GRAIL-G1`:
     - Loads `grail_terrains.json` & `heightfield.npy` prepared by `scripts/prepare_grail_terrain.py`.
     - Builds a single MuJoCo `mjGEOM_HFIELD` (`grail_hfield`) and `HeightMapField` from
       the exact same elevation array (`0.000 mm` vertical discrepancy).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeneratorCfg,
  TerrainOutput,
)

from dynamimic.physics.contact_wrench import make_candidate_wrench_sensor_cfg
from dynamimic.physics.terrain import HeightMapField, TerrainGridCfg
from dynamimic.tasks.env_cfgs import (
  G1_CANDIDATE_SUPPORT_BODIES,
  dynamimic_env_cfg,
  gencoord_env_cfg,
)


def _default_data_dir(env_var: str, subdir: str) -> Path:
  override = os.environ.get(env_var)
  if override:
    return Path(override).expanduser()
  ws = os.environ.get("DYNAMIMIC_WS")
  if ws:
    p = Path(ws).expanduser() / "data" / subdir
    if p.exists():
      return p
  return Path("~/dynamimic_ws/data").expanduser() / subdir


def _fallback_parkour_spec() -> tuple[dict, np.ndarray]:
  """Lightweight synthetic 2-box vault scene used when prepared dataset is absent (unit tests)."""
  extent = 10.0
  res = 0.05
  boxes = [
    {
      "name": "box_demo_0",
      "clip_name": "demo_vault",
      "scene_id": "demo",
      "cx": 2.0,
      "cy": 0.0,
      "cz": 0.35,
      "hx": 0.45,
      "hy": 0.75,
      "hz": 0.35,
      "yaw": 0.0,
      "z_min": 0.0,
      "z_max": 0.70,
    },
    {
      "name": "box_demo_1",
      "clip_name": "demo_climb",
      "scene_id": "demo",
      "cx": -2.0,
      "cy": 1.0,
      "cz": 0.25,
      "hx": 0.6,
      "hy": 0.6,
      "hz": 0.25,
      "yaw": 0.35,
      "z_min": 0.0,
      "z_max": 0.50,
    },
  ]
  n = int(round(2.0 * extent / res)) + 1
  xs = np.linspace(-extent, extent, n, dtype=np.float32)
  ys = np.linspace(-extent, extent, n, dtype=np.float32)
  XX, YY = np.meshgrid(xs, ys, indexing="xy")
  H = np.zeros_like(XX, dtype=np.float32)
  for b in boxes:
    dx, dy = XX - b["cx"], YY - b["cy"]
    c, s = math.cos(-b["yaw"]), math.sin(-b["yaw"])
    lx, ly = c * dx - s * dy, s * dx + c * dy
    inside = (np.abs(lx) <= b["hx"]) & (np.abs(ly) <= b["hy"])
    H = np.where(inside, np.maximum(H, b["z_max"]), H)
  spec = {"extent_m": extent, "hfield_res_m": res, "boxes": boxes}
  return spec, H


def load_parkour_scene_data(data_dir: Path | None = None) -> tuple[dict, np.ndarray]:
  d = data_dir or _default_data_dir("DYNAMIMIC_PARKOUR_DIR", "omniretarget_parkour_g1")
  spec_p = d / "scene_boxes.json"
  hf_p = d / "heightfield.npy"
  if spec_p.exists() and hf_p.exists():
    return json.loads(spec_p.read_text()), np.load(hf_p).astype(np.float32)
  return _fallback_parkour_spec()


def build_parkour_height_field(
  grid_cfg: TerrainGridCfg | None = None,
  device: str = "cpu",
  data_dir: Path | None = None,
) -> HeightMapField:
  grid_cfg = grid_cfg or TerrainGridCfg()
  spec, H = load_parkour_scene_data(data_dir)
  ext = float(spec["extent_m"])
  return HeightMapField(
    heights=torch.from_numpy(H),
    x_bounds=(-ext, ext),
    y_bounds=(-ext, ext),
    grid_cfg=grid_cfg,
  ).to(device)


def _patch_parkour_scene(
  cfg: ManagerBasedRlEnvCfg,
  *,
  use_wrench_sensor: bool,
  data_dir: Path | None = None,
) -> ManagerBasedRlEnvCfg:
  class _ParkourBoxSubTerrainCfg(SubTerrainCfg):
    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator):
      del difficulty, rng
      scene_spec, _ = load_parkour_scene_data(data_dir)
      ext = float(scene_spec["extent_m"])
      boxes = scene_spec["boxes"]

      # Single static child body welded to world -> LinkWrenchSensor matches floor + ALL boxes!
      tb = spec.worldbody.add_body(name="terrain_env", pos=[0.0, 0.0, 0.0])
      g_floor = tb.add_geom(
        name="terrain_floor",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[ext + 4.0, ext + 4.0, 0.25],
        pos=[0.0, 0.0, -0.25],
        rgba=[0.78, 0.82, 0.88, 1.0],
      )
      g_floor.friction = [1.0, 0.005, 0.0001]
      g_floor.condim = 3

      # Color boxes distinctly by height for crisp visual clarity in MuJoCo
      for idx, b in enumerate(boxes):
        yaw = float(b["yaw"])
        z_max = float(b["z_max"])
        if z_max >= 0.65:
          rgba = [0.76, 0.45, 0.24, 1.0]  # warm vaulting-box wood/terracotta
        elif z_max >= 0.30:
          rgba = [0.36, 0.62, 0.72, 1.0]  # mid-step slate teal
        else:
          rgba = [0.52, 0.68, 0.48, 1.0]  # low step sage
        g = tb.add_geom(
          name=b.get("name", f"terrain_box_{idx:03d}"),
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=[float(b["hx"]), float(b["hy"]), float(b["hz"])],
          pos=[float(b["cx"]), float(b["cy"]), float(b["cz"])],
          quat=[math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)],
          rgba=rgba,
        )
        g.friction = [1.0, 0.005, 0.0001]
        g.condim = 3

      return TerrainOutput(origin=np.array([10.0, 10.0, 0.0], dtype=np.float64), geometries=[])

  cfg.sim.nconmax = max(cfg.sim.nconmax or 35, 128)
  cfg.sim.njmax = max(cfg.sim.njmax or 250, 600)
  # On steep multi-box parkour setups, horizontal XY reset jitter embeds feet inside boxes;
  # keep orientation/vel/joint DR while zeroing XY.
  if cfg.commands["motion"].pose_range:
    pr = dict(cfg.commands["motion"].pose_range)
    pr["x"] = (0.0, 0.0)
    pr["y"] = (0.0, 0.0)
    pr["z"] = (0.0, 0.02)
    cfg.commands["motion"].pose_range = pr
  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
      size=(20.0, 20.0),
      border_width=0.0,
      num_rows=1,
      num_cols=1,
      sub_terrains={"parkour_boxes": _ParkourBoxSubTerrainCfg(proportion=1.0)},
    ),
  )
  if use_wrench_sensor:
    new_sensors = []
    for s in cfg.scene.sensors:
      if s.name == "candidate_wrenches":
        new_sensors.append(
          make_candidate_wrench_sensor_cfg(
            candidate_body_names=G1_CANDIDATE_SUPPORT_BODIES,
            decimation=cfg.decimation,
            name="candidate_wrenches",
            terrain_geom_name="terrain_env",
            secondary_mode="body",
          )
        )
      else:
        new_sensors.append(s)
    cfg.scene.sensors = tuple(new_sensors)

  cfg._height_field_builder = lambda device="cpu": build_parkour_height_field(  # type: ignore[attr-defined]
    device=device, data_dir=data_dir
  )
  return cfg


def dynamimic_parkour_env_cfg(
  play: bool = False, data_dir: Path | None = None
) -> ManagerBasedRlEnvCfg:
  return _patch_parkour_scene(
    dynamimic_env_cfg(play=play), use_wrench_sensor=True, data_dir=data_dir
  )


def supermimic_parkour_env_cfg(
  play: bool = False, data_dir: Path | None = None
) -> ManagerBasedRlEnvCfg:
  return _patch_parkour_scene(
    gencoord_env_cfg(play=play), use_wrench_sensor=False, data_dir=data_dir
  )


# ---------------------------------------------------------------------------
# NVIDIA GRAIL Real Terrain Benchmark (curb / slope / staircase hfield)
# ---------------------------------------------------------------------------


def _fallback_grail_spec() -> tuple[dict, np.ndarray]:
  extent = 10.0
  res = 0.05
  n = int(round(2.0 * extent / res)) + 1
  xs = np.linspace(-extent, extent, n, dtype=np.float32)
  ys = np.linspace(-extent, extent, n, dtype=np.float32)
  XX, YY = np.meshgrid(xs, ys, indexing="xy")
  # Simple synthetic curb + slope fallback for offline unit tests
  curb = np.where((XX > 1.0) & (XX < 3.0) & (np.abs(YY) < 1.0), 0.18, 0.0)
  slope = np.where((XX < -1.0) & (XX > -4.0) & (np.abs(YY) < 1.0), 0.12 * (-1.0 - XX) / 3.0, 0.0)
  H = np.maximum(curb, slope).astype(np.float32)
  spec = {"extent_m": extent, "hfield_res_m": res, "z_max_m": float(H.max()), "cells": []}
  return spec, H


def load_grail_terrain_data(data_dir: Path | None = None) -> tuple[dict, np.ndarray]:
  d = data_dir or _default_data_dir("DYNAMIMIC_GRAIL_DIR", "grail_terrain_g1")
  spec_p = d / "grail_terrains.json"
  hf_p = d / "heightfield.npy"
  if spec_p.exists() and hf_p.exists():
    return json.loads(spec_p.read_text()), np.load(hf_p).astype(np.float32)
  return _fallback_grail_spec()


def build_grail_height_field(
  grid_cfg: TerrainGridCfg | None = None,
  device: str = "cpu",
  data_dir: Path | None = None,
) -> HeightMapField:
  grid_cfg = grid_cfg or TerrainGridCfg()
  spec, H = load_grail_terrain_data(data_dir)
  ext = float(spec["extent_m"])
  return HeightMapField(
    heights=torch.from_numpy(H),
    x_bounds=(-ext, ext),
    y_bounds=(-ext, ext),
    grid_cfg=grid_cfg,
  ).to(device)


def _patch_grail_scene(
  cfg: ManagerBasedRlEnvCfg, data_dir: Path | None = None
) -> ManagerBasedRlEnvCfg:
  class _GrailSubTerrainCfg(SubTerrainCfg):
    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator):
      del difficulty, rng
      t_spec, H = load_grail_terrain_data(data_dir)
      ext = float(t_spec["extent_m"])
      nrow, ncol = H.shape
      z_max = max(float(H.max()), 1e-3)
      norm_data = (H / z_max).reshape(-1).astype(np.float32)

      hf = spec.add_hfield(
        name="grail_hfield",
        nrow=nrow,
        ncol=ncol,
        size=[ext, ext, z_max, 0.25],
      )
      hf.userdata = norm_data.tolist()

      geom = spec.worldbody.add_geom(
        name="terrain",
        type=mujoco.mjtGeom.mjGEOM_HFIELD,
        hfieldname="grail_hfield",
        pos=[0.0, 0.0, 0.0],
        rgba=[0.35, 0.45, 0.55, 1.0],
      )
      geom.friction = [1.0, 0.005, 0.0001]
      geom.condim = 3
      return TerrainOutput(origin=np.array([10.0, 10.0, 0.0], dtype=np.float64), geometries=[])

  cfg.sim.nconmax = max(cfg.sim.nconmax or 35, 192)
  cfg.sim.njmax = max(cfg.sim.njmax or 250, 800)
  # Real GRAIL staircases (up to 1.48 m) + curbs require deeper solver convergence than flat ground
  cfg.sim.mujoco.iterations = max(cfg.sim.mujoco.iterations, 20)
  cfg.sim.mujoco.ls_iterations = max(cfg.sim.mujoco.ls_iterations, 30)
  # On steep real GRAIL staircases (18 cm risers) and curbs (29 cm edges), horizontal XY reset
  # jitter embeds feet inside solid vertical risers; keep orientation/vel/joint DR while zeroing XY.
  if cfg.commands["motion"].pose_range:
    pr = dict(cfg.commands["motion"].pose_range)
    pr["x"] = (0.0, 0.0)
    pr["y"] = (0.0, 0.0)
    pr["z"] = (0.0, 0.02)
    cfg.commands["motion"].pose_range = pr
  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
      size=(20.0, 20.0),
      border_width=0.0,
      num_rows=1,
      num_cols=1,
      sub_terrains={"grail": _GrailSubTerrainCfg(proportion=1.0)},
    ),
  )
  cfg._height_field_builder = lambda device="cpu": build_grail_height_field(  # type: ignore[attr-defined]
    device=device, data_dir=data_dir
  )
  return cfg


def dynamimic_grail_env_cfg(
  play: bool = False, data_dir: Path | None = None
) -> ManagerBasedRlEnvCfg:
  return _patch_grail_scene(dynamimic_env_cfg(play=play), data_dir=data_dir)


def supermimic_grail_env_cfg(
  play: bool = False, data_dir: Path | None = None
) -> ManagerBasedRlEnvCfg:
  return _patch_grail_scene(gencoord_env_cfg(play=play), data_dir=data_dir)
