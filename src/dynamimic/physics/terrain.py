"""Local terrain height-map sampling and CNN encoding for terrain-conditioned DynaMimic.

Implements Sec. 3.2 & Fig. 2 of DynaMimic (arXiv:2611.32944):
- Local 21 x 21 height grid at 0.1 m spacing (covering [-1.0 m, +1.0 m] in X and Y)
  centered on the robot base and aligned with its heading (yaw-only frame).
- Heights expressed relative to the robot base z: P_t[i, j] = h(x_ij, y_ij) - p_{0,z}.
- Differentiable bilinear interpolation on a 2D heightfield tensor so imagined rollouts
  update P_t smoothly as the predicted base pose (x, y, z, yaw) evolves.
- Separate 64-dimensional CNN encoders for world model, actor, and critic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def safe_yaw_cos_sin(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Extract (cos(yaw), sin(yaw)) smoothly from wxyz quaternion without singularities."""
  w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
  # Heading vector = body x-axis projected to world XY plane:
  # R[:, 0] = [1 - 2(y^2 + z^2), 2(xy + wz), 2(xz - wy)]
  hx = 1.0 - 2.0 * (y * y + z * z)
  hy = 2.0 * (x * y + w * z)
  norm = torch.sqrt(hx * hx + hy * hy + 1e-8)
  return hx / norm, hy / norm


def safe_yaw_quat(quat: torch.Tensor) -> torch.Tensor:
  """Extract smooth yaw-only wxyz quaternion from arbitrary 3D orientation."""
  cos_y, sin_y = safe_yaw_cos_sin(quat)
  # Half-angle via atan2 is smooth everywhere except exact pi wrap, which has
  # identical quaternion q and -q; compute half-angle directly via atan2.
  yaw = torch.atan2(sin_y, cos_y)
  half = 0.5 * yaw
  zeros = torch.zeros_like(half)
  return torch.stack([torch.cos(half), zeros, zeros, torch.sin(half)], dim=-1)


@dataclass(frozen=True)
class TerrainGridCfg:
  """Local height-map grid specification matching DynaMimic Sec. 3.2."""

  grid_size: int = 21
  spacing: float = 0.1  # meters -> spans [-1.0, +1.0] m
  embed_dim: int = 64


class HeightMapField(nn.Module):
  """Differentiable 2D terrain heightfield supporting per-env or shared height grids.

  Stores a 2D elevation grid `heights` of shape ``(H, W)`` covering
  ``x in [x_min, x_max]`` (width axis W, indexed by col) and
  ``y in [y_min, y_max]`` (height axis H, indexed by row), and samples the local
  21 x 21 heading-aligned height map around any predicted base pose via
  differentiable `F.grid_sample` bilinear interpolation.
  """

  def __init__(
    self,
    heights: torch.Tensor,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    grid_cfg: TerrainGridCfg = TerrainGridCfg(),
  ) -> None:
    super().__init__()
    assert heights.ndim == 2, f"Expected 2D heightfield (H, W), got {heights.shape}"
    self.grid_cfg = grid_cfg
    self.x_min, self.x_max = float(x_bounds[0]), float(x_bounds[1])
    self.y_min, self.y_max = float(y_bounds[0]), float(y_bounds[1])
    # Store as (1, 1, H, W) for F.grid_sample
    self.register_buffer(
      "heights", heights.to(torch.float32).unsqueeze(0).unsqueeze(0), persistent=False
    )

    # Precompute local (G, G) offsets in robot heading frame
    G = grid_cfg.grid_size
    half = 0.5 * (G - 1) * grid_cfg.spacing
    coords = torch.linspace(-half, half, G, dtype=torch.float32)
    # local_x varies along rows (forward), local_y varies along cols (left)
    gx, gy = torch.meshgrid(coords, coords, indexing="ij")
    self.register_buffer("local_x", gx.reshape(-1), persistent=False)  # (G*G,)
    self.register_buffer("local_y", gy.reshape(-1), persistent=False)  # (G*G,)

  @classmethod
  def flat(
    cls,
    extent: float = 20.0,
    grid_cfg: TerrainGridCfg = TerrainGridCfg(),
    device: str = "cpu",
  ) -> HeightMapField:
    return cls(
      heights=torch.zeros((4, 4), dtype=torch.float32, device=device),
      x_bounds=(-extent, extent),
      y_bounds=(-extent, extent),
      grid_cfg=grid_cfg,
    )

  @classmethod
  def from_box_obstacle(
    cls,
    box_center_xy: tuple[float, float],
    box_size_xy: tuple[float, float],
    box_height: float,
    extent: float = 10.0,
    resolution: float = 0.05,
    grid_cfg: TerrainGridCfg = TerrainGridCfg(),
    device: str = "cpu",
  ) -> HeightMapField:
    """Create a heightfield representing a flat floor with a rectangular box obstacle."""
    n = int(round(2.0 * extent / resolution)) + 1
    xs = np.linspace(-extent, extent, n, dtype=np.float32)
    ys = np.linspace(-extent, extent, n, dtype=np.float32)
    XX, YY = np.meshgrid(xs, ys, indexing="xy")  # shape (H=ny, W=nx)
    cx, cy = box_center_xy
    sx, sy = box_size_xy
    inside = (np.abs(XX - cx) <= 0.5 * sx) & (np.abs(YY - cy) <= 0.5 * sy)
    h = np.where(inside, box_height, 0.0).astype(np.float32)
    return cls(
      heights=torch.from_numpy(h).to(device),
      x_bounds=(-extent, extent),
      y_bounds=(-extent, extent),
      grid_cfg=grid_cfg,
    )

  @classmethod
  def from_terrain_profile(
    cls,
    fn,
    extent: float = 12.0,
    resolution: float = 0.05,
    grid_cfg: TerrainGridCfg = TerrainGridCfg(),
    device: str = "cpu",
  ) -> HeightMapField:
    """Create a heightfield by evaluating `fn(XX, YY) -> H` on a regular 2D grid."""
    n = int(round(2.0 * extent / resolution)) + 1
    xs = np.linspace(-extent, extent, n, dtype=np.float32)
    ys = np.linspace(-extent, extent, n, dtype=np.float32)
    XX, YY = np.meshgrid(xs, ys, indexing="xy")
    h = np.asarray(fn(XX, YY), dtype=np.float32)
    return cls(
      heights=torch.from_numpy(h).to(device),
      x_bounds=(-extent, extent),
      y_bounds=(-extent, extent),
      grid_cfg=grid_cfg,
    )

  def sample(
    self, root_pos: torch.Tensor, root_quat: torch.Tensor
  ) -> torch.Tensor:
    """Sample local (..., 1, G, G) relative height map at `(root_pos, root_quat)`.

    `root_pos`: (..., 3) in env-local world coordinates (env_origin subtracted).
    `root_quat`: (..., 4) wxyz orientation.
    Returns: (..., 1, G, G) heights relative to `root_pos[..., 2]`.
    """
    orig_shape = root_pos.shape[:-1]
    G = self.grid_cfg.grid_size
    pos = root_pos.reshape(-1, 3)
    quat = root_quat.reshape(-1, 4)
    B = pos.shape[0]

    cos_y, sin_y = safe_yaw_cos_sin(quat)  # (B,)
    lx = self.local_x.unsqueeze(0)  # (1, G*G)
    ly = self.local_y.unsqueeze(0)  # (1, G*G)

    wx = pos[:, 0:1] + cos_y[:, None] * lx - sin_y[:, None] * ly
    wy = pos[:, 1:2] + sin_y[:, None] * lx + cos_y[:, None] * ly

    # Normalize world (wx, wy) to [-1, 1] for F.grid_sample (x -> width, y -> height)
    nx = 2.0 * (wx - self.x_min) / (self.x_max - self.x_min) - 1.0
    ny = 2.0 * (wy - self.y_min) / (self.y_max - self.y_min) - 1.0
    # grid_sample with batch=1, grid=(1, B, G*G, 2) avoids expanding the heightfield B times!
    grid = torch.stack([nx, ny], dim=-1).unsqueeze(0)  # (1, B, G*G, 2)
    sampled = F.grid_sample(
      self.heights,
      grid,
      mode="bilinear",
      padding_mode="border",
      align_corners=True,
    )  # (1, 1, B, G*G)
    sampled = sampled.squeeze(0).squeeze(0)  # (B, G*G)
    rel_h = sampled - pos[:, 2:3]
    return rel_h.reshape(*orig_shape, 1, G, G)


class TerrainHeightMapEncoder(nn.Module):
  """Compact CNN mapping a (..., 1, 21, 21) local height map to a 64-dim embedding."""

  def __init__(self, grid_size: int = 21, embed_dim: int = 64) -> None:
    super().__init__()
    self.grid_size = grid_size
    self.embed_dim = embed_dim
    # 21 -> 11 -> 6 -> 3 via stride-2 3x3 convs with padding=1
    self.conv = nn.Sequential(
      nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
      nn.GELU(),
      nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
      nn.GELU(),
      nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
      nn.GELU(),
    )
    out_hw = math.ceil(math.ceil(math.ceil(grid_size / 2) / 2) / 2)
    self.head = nn.Sequential(
      nn.Flatten(start_dim=1),
      nn.Linear(64 * out_hw * out_hw, embed_dim),
      nn.LayerNorm(embed_dim),
      nn.GELU(),
    )

  def forward(self, height_map: torch.Tensor) -> torch.Tensor:
    lead = height_map.shape[:-3]
    x = height_map.reshape(-1, 1, self.grid_size, self.grid_size)
    feat = self.head(self.conv(x))
    return feat.reshape(*lead, self.embed_dim)
