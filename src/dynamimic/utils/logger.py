# Copyright 2026 The SuperMimic Authors. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and THIRD_PARTY_NOTICES.md).
# Modified by Open-DynaMimic Contributors for the unofficial DynaMimic reproduction.

from __future__ import annotations

import json
import statistics
from collections import deque
from pathlib import Path

import torch


class Logger:
  """Episode & training statistics logger: console + JSONL file + optional W&B."""

  def __init__(
    self,
    run_name: str | None,
    num_envs: int,
    max_episode_length: int,
    device: str,
    log_dir: Path | None = None,
    use_wandb: bool = False,
  ) -> None:
    self.run_name = run_name
    self.num_envs = num_envs
    self.max_episode_length = max_episode_length
    self.device = device
    self.use_wandb = use_wandb
    self._jsonl_path = (log_dir / "metrics.jsonl") if log_dir is not None else None

    self.tot_timesteps = 0
    self.tot_time = 0.0

    self.ep_extras: list[dict] = []
    self.rewbuffer: deque[float] = deque(maxlen=100)
    self.lenbuffer: deque[float] = deque(maxlen=100)
    self.cur_reward_sum = torch.zeros(
      self.num_envs, dtype=torch.float, device=self.device
    )
    self.cur_episode_length = torch.zeros(
      self.num_envs, dtype=torch.float, device=self.device
    )

  def process_env_step(
    self,
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    extras: dict,
  ) -> None:
    if "episode" in extras:
      self.ep_extras.append(extras["episode"])
    elif "log" in extras:
      self.ep_extras.append(extras["log"])

    self.cur_reward_sum += rewards
    self.cur_episode_length += 1

    flush_mask = terminated | (self.cur_episode_length >= self.max_episode_length)
    new_ids = flush_mask.nonzero(as_tuple=False)
    if len(new_ids) > 0:
      self.rewbuffer.extend(self.cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
      self.lenbuffer.extend(
        self.cur_episode_length[new_ids][:, 0].cpu().numpy().tolist()
      )
      self.cur_reward_sum[new_ids] = 0
      self.cur_episode_length[new_ids] = 0

  def _episode_extras(self) -> dict[str, float]:
    means = {}
    all_keys = dict.fromkeys(k for extra in self.ep_extras for k in extra)
    for key in all_keys:
      infotensor = torch.tensor([], device=self.device)
      for ep_info in self.ep_extras:
        if key not in ep_info:
          continue
        val = ep_info[key]
        if not isinstance(val, torch.Tensor):
          val = torch.tensor([val], device=self.device)
        else:
          val = val.to(self.device).reshape(-1)
        if val.ndim == 0:
          val = val.unsqueeze(0)
        infotensor = torch.cat((infotensor, val))
      if len(infotensor) > 0:
        means[key] = torch.mean(infotensor).item()
    return means

  def log(
    self,
    it: int,
    total_it: int,
    collect_time: float,
    wm_learn_time: float,
    policy_learn_time: float,
    loss_dict: dict[str, float | torch.Tensor],
    num_collected_steps: int,
    env_step: int | None = None,
    wm_updates: int | None = None,
    width: int = 80,
    pad: int = 40,
  ) -> None:
    iteration_time = collect_time + wm_learn_time + policy_learn_time
    self.tot_timesteps += num_collected_steps
    self.tot_time += iteration_time
    fps = int(num_collected_steps / (iteration_time + 1e-6))

    extras = self._episode_extras()
    on_device = [k for k, v in loss_dict.items() if isinstance(v, torch.Tensor)]
    values = (
      torch.stack([loss_dict[k] for k in on_device]).tolist() if on_device else []
    )
    losses = {**loss_dict, **dict(zip(on_device, values, strict=True))}
    row: dict[str, float | int] = {
      "it": it,
      "env_step": env_step if env_step is not None else it,
      "wm_updates": wm_updates if wm_updates is not None else 0,
      "total_timesteps": self.tot_timesteps,
      "wall_time_s": round(self.tot_time, 2),
      "Perf/total_fps": fps,
      "Perf/collection_time": collect_time,
      "Perf/wm_learning_time": wm_learn_time,
      "Perf/policy_learning_time": policy_learn_time,
      **{k: float(v) for k, v in losses.items()},
    }
    if len(self.rewbuffer) > 0:
      row["Train/mean_reward"] = statistics.mean(self.rewbuffer)
      row["Train/mean_episode_length"] = statistics.mean(self.lenbuffer)
    row |= {k if "/" in k else f"Episode/{k}": v for k, v in extras.items()}

    if self._jsonl_path is not None:
      with open(self._jsonl_path, "a") as fh:
        fh.write(json.dumps(row) + "\n")

    if self.use_wandb:
      import wandb

      if wandb.run is not None:
        wandb.log(row, step=it)

    # Compact console progress line
    parts = [
      f"[{self.run_name}] step={row['env_step']} upd={row['wm_updates']} "
      f"fps={fps} t={self.tot_time:.0f}s "
      f"(col={collect_time:.2f}s wm={wm_learn_time:.2f}s pol={policy_learn_time:.2f}s)"
    ]
    for key in (
      "Loss/state",
      "Loss/wrench",
      "Loss/res",
      "Policy/reward",
      "Train/mean_reward",
      "Train/mean_episode_length",
    ):
      if key in row:
        short = key.split("/")[-1]
        parts.append(f"{short}={row[key]:.4f}")
    print(" | ".join(parts), flush=True)
    self.ep_extras.clear()
