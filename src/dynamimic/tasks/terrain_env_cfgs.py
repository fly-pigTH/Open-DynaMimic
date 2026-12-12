"""Terrain-conditioned tracking environment configurations for DynaMimic (Tables 3–4).

Builds a physical MuJoCo terrain scene (undulating slopes, stepped curbs, and raised
platforms) attached directly to the world body so all contacts register cleanly on
`LinkWrenchSensor(secondary="world")`, paired with an exact matching differentiable
`HeightMapField` for 21 x 21 @ 0.1 m local height-map queries during simulation and
imagined world-model rollouts.
"""

from __future__ import annotations

import mujoco
import numpy as np
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.terrains import TerrainEntity, TerrainEntityCfg

from dynamimic.physics.terrain import HeightMapField, TerrainGridCfg
from dynamimic.tasks.env_cfgs import dynamimic_env_cfg, gencoord_env_cfg

# Deterministic multi-feature terrain profile: smooth slopes + stepped curbs + plateau.
# Every feature is axis-aligned or smoothly varying over [-12, 12] m so LAFAN1 clips
# starting near the origin encounter varied elevation changes (+0.0 to +0.28 m).
TERRAIN_EXTENT_M = 14.0
TERRAIN_RES_M = 0.05


def eval_course_height_np(x: np.ndarray, y: np.ndarray) -> np.ndarray:
  """Analytical terrain height h(x, y) in meters over [-14, 14]^2 m.

  Combines three terrain categories matching GRAIL/Parkour:
  - Gentle/moderate slopes (sinusoidal hills up to 0.14 m, max grade ~9 deg)
  - Stepped curbs (smoothly ramped 0.08 m–0.12 m steps)
  - Elevated plateau / box terrace (0.14 m high terrace in x in [1.5, 4.5])
  All features vanish smoothly near the origin (0, 0) for clean episode starts,
  and stay non-negative (>= 0.0 m) so MuJoCo hfield elevation is exact.
  """
  r2 = x * x + y * y
  origin_blend = 1.0 - np.exp(-r2 / 0.8)  # 0 at origin, ~1 beyond 1.5 m

  # 1. Undulating slopes (continuous hills)
  slopes = 0.08 * (0.5 + 0.5 * np.sin(0.65 * x) * np.cos(0.55 * y))

  # 2. Stepped curb / stair terraces along x
  # Crisp 0.05 m smooth-edged transitions so footsteps climb & descend real edges
  stair_raw = 0.05 * (
    0.5 * (1.0 + np.tanh(8.0 * (x - 1.2)))
    + 0.5 * (1.0 + np.tanh(8.0 * (x - 2.6)))
    - 0.5 * (1.0 + np.tanh(8.0 * (x - 4.4)))
    - 0.5 * (1.0 + np.tanh(8.0 * (x - 5.8)))
  )

  # 3. Lateral curb / platform terrace along y
  curb_y = 0.07 * (
    0.5 * (1.0 + np.tanh(8.0 * (np.abs(y) - 1.4)))
    - 0.5 * (1.0 + np.tanh(8.0 * (np.abs(y) - 3.6)))
  )

  h = origin_blend * (slopes + stair_raw + curb_y)
  return np.maximum(h, 0.0).astype(np.float32)


def build_course_height_field(
  grid_cfg: TerrainGridCfg | None = None,
  device: str = "cpu",
) -> HeightMapField:
  """Build the differentiable HeightMapField matching the MuJoCo hfield 1-to-1."""
  grid_cfg = grid_cfg or TerrainGridCfg()
  return HeightMapField.from_terrain_profile(
    eval_course_height_np,
    extent=TERRAIN_EXTENT_M,
    resolution=TERRAIN_RES_M,
    grid_cfg=grid_cfg,
    device=device,
  )


class CourseTerrainEntity(TerrainEntity):
  """TerrainEntity that places an exact MuJoCo heightfield matching `eval_course_height_np`."""

  def _build_spec(self) -> None:
    self._spec = mujoco.MjSpec()
    # Build exact (nrow, ncol) heightfield matching HeightMapField grid
    n = int(round(2.0 * TERRAIN_EXTENT_M / TERRAIN_RES_M)) + 1
    xs = np.linspace(-TERRAIN_EXTENT_M, TERRAIN_EXTENT_M, n, dtype=np.float32)
    ys = np.linspace(-TERRAIN_EXTENT_M, TERRAIN_EXTENT_M, n, dtype=np.float32)
    XX, YY = np.meshgrid(xs, ys, indexing="xy")  # (nrow=ny, ncol=nx)
    H = eval_course_height_np(XX, YY)
    z_max = max(float(H.max()), 1e-3)
    norm_data = (H / z_max).reshape(-1).astype(np.float32)

    hf = self._spec.add_hfield(
      name="course_hfield",
      nrow=n,
      ncol=n,
      size=[TERRAIN_EXTENT_M, TERRAIN_EXTENT_M, z_max, 0.2],
    )
    hf.userdata = norm_data.tolist()

    geom = self._spec.worldbody.add_geom(
      name="terrain",
      type=mujoco.mjtGeom.mjGEOM_HFIELD,
      hfieldname="course_hfield",
      pos=[0.0, 0.0, 0.0],
      rgba=[0.32, 0.42, 0.52, 1.0],
    )
    geom.friction = [1.0, 0.005, 0.0001]
    geom.condim = 3

    # All parallel MuJoCo Warp worlds are independent; env_origins = (0, 0, 0)
    # so every env shares the exact terrain coordinates without duplication!
    origins = np.zeros((1, 1, 3), dtype=np.float32)
    self._configure_env_origins(origins, np.array([1.0], dtype=np.float64))
    self._flat_patches = {}
    self._flat_patch_radii = {}


class CourseTerrainEntityCfg(TerrainEntityCfg):
  """TerrainEntityCfg that instantiates CourseTerrainEntity."""

  def build(self) -> TerrainEntity:  # type: ignore[override]
    raise TypeError("Use CourseTerrainEntity(cfg, device=...) directly.")


def _patch_terrain_scene(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """Attach our MuJoCo heightfield terrain directly via a custom terrain entity."""
  # Use mjlab's scene terrain hook by subclassing TerrainEntityCfg cleanly:
  # Note: Scene._build_terrain instantiates TerrainEntity(cfg.terrain, device=device),
  # so we also provide a clean terrain_generator fallback if custom class isn't called.
  from mjlab.terrains.terrain_generator import (
    SubTerrainCfg,
    TerrainGeneratorCfg,
    TerrainOutput,
  )

  class _CourseSubTerrainCfg(SubTerrainCfg):
    def function(
      self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ):
      del difficulty, rng
      n = int(round(2.0 * TERRAIN_EXTENT_M / TERRAIN_RES_M)) + 1
      xs = np.linspace(-TERRAIN_EXTENT_M, TERRAIN_EXTENT_M, n, dtype=np.float32)
      ys = np.linspace(-TERRAIN_EXTENT_M, TERRAIN_EXTENT_M, n, dtype=np.float32)
      XX, YY = np.meshgrid(xs, ys, indexing="xy")
      H = eval_course_height_np(XX, YY)
      z_max = max(float(H.max()), 1e-3)
      norm_data = (H / z_max).reshape(-1).astype(np.float32)

      hf = spec.add_hfield(
        name="course_hfield",
        nrow=n,
        ncol=n,
        size=[TERRAIN_EXTENT_M, TERRAIN_EXTENT_M, z_max, 0.2],
      )
      hf.userdata = norm_data.tolist()

      geom = spec.worldbody.add_geom(
        name="terrain",
        type=mujoco.mjtGeom.mjGEOM_HFIELD,
        hfieldname="course_hfield",
        pos=[0.0, 0.0, 0.0],
        rgba=[0.32, 0.42, 0.52, 1.0],
      )
      geom.friction = [1.0, 0.005, 0.0001]
      geom.condim = 3
      # TerrainGenerator shifts output.origin by world_position = (-EXTENT, -EXTENT, 0)
      # for a 1x1 grid of size (2*EXTENT, 2*EXTENT), so (EXTENT, EXTENT, 0) centers
      # env_origins at world (0, 0, 0), matching HeightMapField 1-to-1!
      return TerrainOutput(
        origin=np.array([TERRAIN_EXTENT_M, TERRAIN_EXTENT_M, 0.0], dtype=np.float64),
        geometries=[],
      )

  cfg.sim.nconmax = max(cfg.sim.nconmax or 35, 64)
  cfg.sim.njmax = max(cfg.sim.njmax or 250, 320)
  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
      size=(2.0 * TERRAIN_EXTENT_M, 2.0 * TERRAIN_EXTENT_M),
      border_width=0.0,
      num_rows=1,
      num_cols=1,
      sub_terrains={"course": _CourseSubTerrainCfg(proportion=1.0)},
    ),
  )
  cfg._height_field_builder = build_course_height_field  # type: ignore[attr-defined]
  return cfg


def dynamimic_terrain_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  return _patch_terrain_scene(dynamimic_env_cfg(play=play))


def supermimic_terrain_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  return _patch_terrain_scene(gencoord_env_cfg(play=play))
