# Copyright 2026 The SuperMimic Authors. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and THIRD_PARTY_NOTICES.md).
# Modified by Open-DynaMimic Contributors for the unofficial DynaMimic reproduction.

"""Unified training script for SuperMimic, DynaMimic, ablations, and terrain tasks."""

from __future__ import annotations

import os
from dataclasses import dataclass

import mjlab
import mjlab.tasks  # noqa: F401
import tyro
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.registry import list_tasks, load_env_cfg

import dynamimic.tasks  # noqa: F401
from dynamimic.physics.terrain import HeightMapField
from dynamimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from dynamimic.scripts.train_utils import (
  create_env,
  download_registry_motions,
  setup_device,
)


@dataclass
class TrainConfig:
  env: ManagerBasedRlEnvCfg
  runner: SuperMimicRunnerCfg

  # Experiment & Environment
  num_envs: int = 4096
  device: str | None = None
  registry_name: str | None = None
  motion_file: str | None = None

  @staticmethod
  def from_task(task_id: str) -> "TrainConfig":
    env_cfg = load_env_cfg(task_id, play=False)
    runner_cfg = SuperMimicRunnerCfg()
    if task_id.startswith("SuperMimic"):
      runner_cfg.world_model_type = "supermimic"
    if any(k in task_id for k in ("Terrain", "Parkour", "GRAIL")):
      runner_cfg.use_terrain = True
    return TrainConfig(env=env_cfg, runner=runner_cfg)


def main() -> None:
  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task),
    config=mjlab.TYRO_FLAGS,
  )

  device = setup_device(args.device)
  print(f"[INFO] Loading environment: {chosen_task} on {device}")

  if args.motion_file:
    if "," in args.motion_file:
      args.env.commands["motion"].motion_file = [
        os.path.expanduser(p.strip()) for p in args.motion_file.split(",")
      ]
    else:
      args.env.commands["motion"].motion_file = os.path.expanduser(args.motion_file)
    args.registry_name = None
    print(f"[INFO] Using local motion file: {args.motion_file}")
  elif args.registry_name:
    motion_file = download_registry_motions(args.registry_name)
    if motion_file is not None:
      args.env.commands["motion"].motion_file = motion_file

  if "MaxCoord" in chosen_task and args.runner.representation == "gencoord":
    args.runner.representation = "maxcoord"
    print("[INFO] Auto-detected maxcoord representation from task_id")

  args.env.commands["motion"].sampling_mode = (
    "external" if args.runner.sampling_mode == "return" else args.runner.sampling_mode
  )

  env = create_env(args.env, args.num_envs, device)

  height_field: HeightMapField | None = None
  if args.runner.use_terrain:
    # Build matching differentiable heightfield from env metadata or flat default
    hf_fn = getattr(args.env, "_height_field_builder", None)
    if callable(hf_fn):
      height_field = hf_fn(device=device)
    else:
      height_field = HeightMapField.flat(device=device)

  runner = SuperMimicRunner(
    env=env,
    cfg=args.runner,
    task_id=chosen_task,
    registry_name=args.registry_name,
    device=device,
    height_field=height_field,
  )
  runner.run()


if __name__ == "__main__":
  main()
