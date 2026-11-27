"""Verify terrain course heightfield MuJoCo scene & HeightMapField alignment."""

from __future__ import annotations

import numpy as np
import torch

from dynamimic.tasks.terrain_env_cfgs import (
  build_course_height_field,
  eval_course_height_np,
)


def test_course_heightfield_matches_analytic_profile() -> None:
  hf = build_course_height_field(device="cpu")
  # Check origin is flat (0.0)
  pos0 = torch.tensor([[0.0, 0.0, 0.8]])
  quat0 = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
  pmap0 = hf.sample(pos0, quat0)
  assert pmap0.shape == (1, 1, 21, 21)
  # Center cell (10, 10) at (0, 0) should be 0.0 - 0.8 = -0.8
  assert abs(float(pmap0[0, 0, 10, 10]) - (-0.8)) < 1e-4

  # Check an elevated point on the terrain plateau matches analytic height
  tx, ty = 3.0, 2.0
  expected_h = float(eval_course_height_np(np.array([tx]), np.array([ty]))[0])
  assert expected_h > 0.05, f"Expected non-trivial terrain height, got {expected_h}"
  pos1 = torch.tensor([[tx, ty, 0.8 + expected_h]])
  pmap1 = hf.sample(pos1, quat0)
  assert abs(float(pmap1[0, 0, 10, 10]) - (-0.8)) < 2e-3
