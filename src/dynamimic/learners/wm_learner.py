# Copyright 2026 The SuperMimic Authors. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and THIRD_PARTY_NOTICES.md).
# Modified by Open-DynaMimic Contributors for the unofficial DynaMimic reproduction.

"""World model learner (supervised state + DynaMimic contact wrench & residual losses)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from dynamimic.learners.learner_utils import (
  CapturedUpdate,
  _optimize_step,
  build_optimizers,
  graph_state,
)

if TYPE_CHECKING:
  from dynamimic.models import Dynamics
  from dynamimic.physics.terrain import HeightMapField
  from dynamimic.representations import StateRepresentation


@dataclass
class WorldModelLearnerCfg:
  lr: float = 2e-4
  num_batches: int = 10
  batch_size: int = 2048
  horizon: int = 8

  # Loss Weights (Bryson's Rule) — integrated root pose, both representations
  nominal_error_root_pose_pos: float = 0.01
  nominal_error_root_pose_ori: float = 0.02

  # Loss Weights — gencoord representation
  nominal_error_joint_pos: float = 0.1
  nominal_error_joint_vel: float = 3.14

  # Loss Weights — maxcoord representation
  nominal_error_body_pos: float = 0.05
  nominal_error_body_rot: float = 0.1
  nominal_error_body_vel: float = 1.0
  nominal_error_body_avel: float = 3.14

  # DynaMimic Eq. (6)-(7) physics-informed wrench & residual losses
  wrench_loss_weight: float = 1.0
  res_loss_weight: float = 1e-3
  moment_length_scale: float = 0.1  # l_0 = 0.1 m
  res_scale: float = 5.0  # generalized-force residual scale = 5

  # Execution controls
  use_compile: bool = True
  use_cuda_graph: bool = True


class WorldModelLearner:
  """Trainer for SuperMimic and DynaMimic world models."""

  def __init__(
    self,
    dynamics: Dynamics,
    representation: StateRepresentation,
    cfg: WorldModelLearnerCfg,
    device: str = "cpu",
    height_field: HeightMapField | None = None,
  ) -> None:
    self.dynamics = dynamics
    self.representation = representation
    self.cfg = cfg
    self.device = device
    self.height_field = height_field
    self._has_forces = hasattr(dynamics, "forward_with_forces")

    self._all_params = list(dynamics.parameters())
    self.optimizers = build_optimizers([dynamics], self.cfg.lr, device=self.device)

    self.loss_group_weights = {
      name: 1.0 / getattr(cfg, attr) ** 2
      for name, attr in representation.LOSS_WEIGHT_CONFIG.items()
    }

    uses_warp = getattr(dynamics, "rbd", None) is not None
    if cfg.use_compile and torch.device(device).type == "cuda":
      if uses_warp:
        # Compile the MLP backbone in-place (preserving state_dict keys); Warp ABA &
        # kinematics run as fused GPU kernels captured natively inside the CUDA Graph.
        if hasattr(self.dynamics, "mlp"):
          self.dynamics.mlp.compile()
        self._step_fn = (
          self.dynamics.forward_with_forces if self._has_forces else self.dynamics
        )
        self._compiled_rollout = self._rollout
        self._compiled_rollout_forces = self._rollout_with_forces
      else:
        self._step_fn = self.dynamics
        self._compiled_rollout = torch.compile(self._rollout)
        self._compiled_rollout_forces = self._rollout_with_forces
      self._compiled_compute_losses = torch.compile(self._compute_losses)
      self._compiled_represent = torch.compile(self.representation.represent)
    else:
      self._step_fn = (
        self.dynamics.forward_with_forces if self._has_forces else self.dynamics
      )
      self._compiled_rollout = self._rollout
      self._compiled_rollout_forces = self._rollout_with_forces
      self._compiled_compute_losses = self._compute_losses
      self._compiled_represent = self.representation.represent

    extra_mods = [dynamics, representation]
    if height_field is not None:
      extra_mods.append(height_field)
    self._captured_update = (
      CapturedUpdate(
        self._update_from,
        lambda: graph_state(extra_mods, self.optimizers),
      )
      if cfg.use_cuda_graph
      else None
    )

  def update_normalization(self, states: torch.Tensor, actions: torch.Tensor) -> None:
    rep_states = self.representation.represent(states)
    aux_states = self.representation.extract_aux_state(states)
    rep_states_flat = rep_states.reshape(-1, rep_states.shape[-1])
    actions_flat = actions.reshape(-1, actions.shape[-1])

    normalizers = self.dynamics.normalizers()
    for n in normalizers:
      n.train()

    self.dynamics.state_normalizer.update(rep_states_flat)
    self.dynamics.action_normalizer.update(self.dynamics.proc(actions_flat))

    for n in normalizers:
      n.eval()

    if hasattr(self.dynamics, "update_extra_normalizers"):
      self.dynamics.update_extra_normalizers(aux_states, rep_states)

  def update(self, data: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
    self.dynamics.train()
    for p in self._all_params:
      p.requires_grad_(True)
    keys = ["state", "action", "sim_ctx"]
    if self._has_forces:
      keys.append("wrenches")
    batches = torch.stack([td.select(*keys) for td in data])
    if self._captured_update is not None:
      return self._captured_update(batches)
    return self._update_from(batches)

  def _update_from(self, batches: TensorDict) -> dict[str, torch.Tensor]:
    stats = []

    for td in batches.unbind(0):
      full_states = td["state"]
      actions = td["action"]

      all_rep_states = self._compiled_represent(full_states)
      all_aux_states = self.representation.extract_aux_state(full_states)
      init_rep_state = all_rep_states[:, 0, :]
      init_aux = all_aux_states[:, 0, :]
      sim_ctx = td["sim_ctx"][:, 0]

      if self._has_forces:
        pred_rep_states, pred_aux_states, pred_wrenches, pred_res = (
          self._compiled_rollout_forces(init_rep_state, actions, init_aux, sim_ctx)
        )
      else:
        pred_rep_states, pred_aux_states = self._compiled_rollout(
          init_rep_state, actions, init_aux, sim_ctx
        )
        pred_wrenches, pred_res = None, None

      loss_state, group_mse = self._compiled_compute_losses(
        pred_rep_states,
        pred_aux_states,
        all_rep_states[:, 1:],
        all_aux_states[:, 1:],
      )

      if self._has_forces:
        assert pred_wrenches is not None and pred_res is not None
        gt_wrenches = torch.nan_to_num(
          td["wrenches"][:, :-1], nan=0.0, posinf=0.0, neginf=0.0
        )  # (B, H-1, 4, C, 6)
        mg = self.dynamics.rbd.weight
        mg_l0 = mg * self.cfg.moment_length_scale
        # Guard against rare MuJoCo reset-ejection impulse spikes (>12 mg)
        f_lim = 12.0 * mg
        n_lim = 12.0 * mg_l0
        gt_f = gt_wrenches[..., :3].clamp(-f_lim, f_lim)
        gt_n = gt_wrenches[..., 3:6].clamp(-n_lim, n_lim)
        f_err = ((pred_wrenches[..., :3] - gt_f) ** 2).sum(dim=-1) / (mg * mg)
        n_err = ((pred_wrenches[..., 3:6] - gt_n) ** 2).sum(dim=-1) / (mg_l0 * mg_l0)
        loss_wrench = (f_err + n_err).mean()
        loss_res = (pred_res / self.cfg.res_scale).pow(2).mean()
        total_loss = (
          loss_state
          + self.cfg.wrench_loss_weight * loss_wrench
          + self.cfg.res_loss_weight * loss_res
        )
        _optimize_step(self.optimizers, total_loss, self._all_params, max_norm=1.0)
        stats.append(
          torch.cat(
            [
              loss_state.unsqueeze(0),
              group_mse,
              loss_wrench.unsqueeze(0),
              loss_res.unsqueeze(0),
              total_loss.unsqueeze(0),
            ]
          ).detach()
        )
      else:
        _optimize_step(self.optimizers, loss_state, self._all_params, max_norm=1.0)
        stats.append(torch.cat([loss_state.unsqueeze(0), group_mse]).detach())

    names = ["state", *self.loss_group_weights]
    if self._has_forces:
      names += ["wrench", "res", "total"]
    means = torch.stack(stats).mean(0)
    return {f"Loss/{name}": m for name, m in zip(names, means, strict=True)}

  def _rollout(
    self,
    init_rep_state: torch.Tensor,
    actions: torch.Tensor,
    init_aux: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    rep_state, aux = init_rep_state, init_aux
    pred_rep_states: list[torch.Tensor] = []
    pred_aux_states: list[torch.Tensor] = []
    for k in range(actions.shape[1] - 1):
      if self.height_field is not None:
        hmap = self.height_field.sample(aux[:, :3], aux[:, 3:7])
        aux, rep_state = self._step_fn(
          rep_state, actions[:, k], aux, sim_ctx, height_map=hmap
        )
      else:
        aux, rep_state = self._step_fn(rep_state, actions[:, k], aux, sim_ctx)
      pred_rep_states.append(rep_state)
      pred_aux_states.append(aux)
    return torch.stack(pred_rep_states, dim=1), torch.stack(pred_aux_states, dim=1)

  def _rollout_with_forces(
    self,
    init_rep_state: torch.Tensor,
    actions: torch.Tensor,
    init_aux: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rep_state, aux = init_rep_state, init_aux
    pred_rep_states: list[torch.Tensor] = []
    pred_aux_states: list[torch.Tensor] = []
    pred_wrenches: list[torch.Tensor] = []
    pred_res: list[torch.Tensor] = []

    for k in range(actions.shape[1] - 1):
      hmap = (
        self.height_field.sample(aux[:, :3], aux[:, 3:7])
        if self.height_field is not None
        else None
      )
      aux, rep_state, w_k, res_k = self._step_fn(
        rep_state, actions[:, k], aux, sim_ctx, height_map=hmap
      )
      pred_wrenches.append(w_k)
      pred_res.append(res_k)
      pred_rep_states.append(rep_state)
      pred_aux_states.append(aux)

    return (
      torch.stack(pred_rep_states, dim=1),
      torch.stack(pred_aux_states, dim=1),
      torch.stack(pred_wrenches, dim=1),
      torch.stack(pred_res, dim=1),
    )

  def _compute_losses(
    self,
    pred_rep_states: torch.Tensor,
    pred_aux_states: torch.Tensor,
    gt_rep_states: torch.Tensor,
    gt_aux_states: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    loss_blocks = self.representation.loss_blocks
    pred_blocks = loss_blocks(pred_rep_states, pred_aux_states)
    gt_blocks = loss_blocks(gt_rep_states, gt_aux_states)
    sq_errs = {name: (pred_blocks[name] - gt_blocks[name]) ** 2 for name in pred_blocks}
    group_mse = torch.stack([sq.mean() for sq in sq_errs.values()])
    widths = torch.stack(
      [group_mse.new_full((), sq.shape[-1]) for sq in sq_errs.values()]
    )
    weights = torch.stack(
      [group_mse.new_full((), self.loss_group_weights[name]) for name in sq_errs]
    )
    loss_state = (group_mse * weights * widths).sum() / widths.sum()
    return loss_state, group_mse
