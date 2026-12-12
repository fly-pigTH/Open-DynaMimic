# Copyright 2026 The SuperMimic Authors. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and THIRD_PARTY_NOTICES.md).
# Modified by Open-DynaMimic Contributors for the unofficial DynaMimic reproduction.

"""Register SuperMimic and DynaMimic tasks in mjlab."""

from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task

from .env_cfgs import dynamimic_env_cfg, gencoord_env_cfg, maxcoord_env_cfg
from .scene_env_cfgs import (
  dynamimic_grail_env_cfg,
  dynamimic_parkour_env_cfg,
  supermimic_grail_env_cfg,
  supermimic_parkour_env_cfg,
)
from .terrain_env_cfgs import dynamimic_terrain_env_cfg, supermimic_terrain_env_cfg

BASE_TASK_ID = "Mjlab-Tracking-Flat-Unitree-G1"

for _task_id, _fn in (
  ("SuperMimic-GenCoord-G1", gencoord_env_cfg),
  ("SuperMimic-MaxCoord-G1", maxcoord_env_cfg),
  ("DynaMimic-G1", dynamimic_env_cfg),
  ("SuperMimic-Terrain-G1", supermimic_terrain_env_cfg),
  ("DynaMimic-Terrain-G1", dynamimic_terrain_env_cfg),
  ("SuperMimic-Parkour-G1", supermimic_parkour_env_cfg),
  ("DynaMimic-Parkour-G1", dynamimic_parkour_env_cfg),
  ("SuperMimic-GRAIL-G1", supermimic_grail_env_cfg),
  ("DynaMimic-GRAIL-G1", dynamimic_grail_env_cfg),
):
  try:
    register_mjlab_task(
      task_id=_task_id,
      env_cfg=_fn(play=False),
      play_env_cfg=_fn(play=True),
      rl_cfg=load_rl_cfg(BASE_TASK_ID),
    )
  except ValueError:
    pass
