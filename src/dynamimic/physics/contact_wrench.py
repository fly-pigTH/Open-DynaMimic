"""4-substep (5 ms) per-link contact wrench sensor for DynaMimic wrench supervision.

Records simulator contact wrenches W_t^* in R^{B x decimation x C x 6} for every
candidate support link b in C across all substeps of a 20 ms control step:
  - World-frame net contact force F_b^* acting ON link b from terrain/world
  - World-frame net contact moment n_b^* = n_c^* + (c - p_b) x F_b^* about link origin p_b

Uses MuJoCo's native `mjSENS_CONTACT` sensor with `reduce="netforce"` and
`fields=("force", "torque", "pos")` inside mjlab's `ContactSensor`, updated at
every physics substep inside `ManagerBasedRlEnv.step()`.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import mujoco_warp as mjwarp
import torch
from mjlab.sensor.contact_sensor import ContactMatch, ContactSensor, ContactSensorCfg


@dataclass
class LinkWrenchSensorCfg(ContactSensorCfg):
  """Configuration for a per-substep link-origin contact wrench recorder."""

  decimation: int = 4
  """Number of physics substeps per control step (4 x 5 ms = 20 ms)."""
  force_sign: float = -1.0
  """Sign multiplier turning MuJoCo contact-sensor force/torque into force ON primary.

  In MuJoCo `mjSENS_CONTACT` with `reduce="netforce"`, force is reported along the
  contact normal pointing from primary (robot link) to secondary (world), i.e. the
  force exerted BY primary ON secondary. Negating (-1.0) yields the upward reaction
  force exerted BY world ON the robot link. Verified numerically in
  `tests/test_contact_wrench.py` against gravity weight +mg and `mj_step`.
  """

  def build(self) -> LinkWrenchSensor:
    return LinkWrenchSensor(self)


class LinkWrenchSensor(ContactSensor):
  """Records chronological (B, decimation, C, 6) link-origin world wrenches per step."""

  cfg: LinkWrenchSensorCfg

  def __init__(self, cfg: LinkWrenchSensorCfg) -> None:
    if cfg.reduce != "netforce":
      raise ValueError("LinkWrenchSensor requires reduce='netforce'")
    for req in ("force", "torque", "pos"):
      if req not in cfg.fields:
        raise ValueError(f"LinkWrenchSensor requires '{req}' in fields")
    super().__init__(cfg)
    self._body_ids: torch.Tensor | None = None
    self._wrench_history: torch.Tensor | None = None
    self._substep_idx: int = 0
    self._step_written: bool = False

  def initialize(
    self, mj_model: mujoco.MjModel, model: mjwarp.Model, data: mjwarp.Data, device: str
  ) -> None:
    super().initialize(mj_model, model, data, device)
    prefix = f"{self.cfg.primary.entity}/" if self.cfg.primary.entity else ""
    body_ids = [mj_model.body(f"{prefix}{name}").id for name in self.primary_names]
    self._body_ids = torch.tensor(body_ids, dtype=torch.long, device=device)
    n_envs = data.time.shape[0]
    n_cand = len(self.primary_names)
    self._wrench_history = torch.zeros(
      (n_envs, self.cfg.decimation, n_cand, 6), dtype=torch.float32, device=device
    )
    self._substep_idx = 0

  @property
  def last_step_wrenches(self) -> torch.Tensor:
    """Chronological wrenches (B, decimation, C, 6) from the most recent env.step().

    Layout per entry: [F_w(3), n_b_w(3)] in world coordinates about link origin p_b.
    """
    assert self._wrench_history is not None
    return self._wrench_history

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    # Intentionally do NOT wipe `_wrench_history[env_ids]` here: ManagerBasedRlEnv.step()
    # auto-resets terminated envs before returning, and the replay buffer reads
    # `last_step_wrenches` immediately after `env.step()`. Full reset (`env_ids is None`)
    # resets the substep pointer and zeroes the buffer.
    super().reset(env_ids)
    if env_ids is None and self._wrench_history is not None:
      self._wrench_history.zero_()
      self._substep_idx = 0

  def update(self, dt: float) -> None:
    super().update(dt)
    assert self._data is not None
    assert self._body_ids is not None
    assert self._wrench_history is not None

    contact_data = self._extract_sensor_data()
    assert contact_data.force is not None
    assert contact_data.torque is not None
    assert contact_data.pos is not None

    sign = self.cfg.force_sign
    force_w = sign * contact_data.force  # (B, C, 3)
    torque_c_w = sign * contact_data.torque  # (B, C, 3) about contact point c
    pos_c_w = contact_data.pos  # (B, C, 3) in global sim world frame
    # Body link origin p_b in the same global sim world frame (env_origins cancels in c - p_b)
    link_pos_w = self._data.xpos[:, self._body_ids]  # (B, C, 3)
    # Shift moment from c to link origin p_b: n_b = n_c + (c - p_b) x F
    moment_b_w = torque_c_w + torch.linalg.cross(pos_c_w - link_pos_w, force_w, dim=-1)
    wrench = torch.cat([force_w, moment_b_w], dim=-1)  # (B, C, 6)

    self._wrench_history[:, self._substep_idx] = wrench
    self._substep_idx = (self._substep_idx + 1) % self.cfg.decimation


def make_candidate_wrench_sensor_cfg(
  candidate_body_names: tuple[str, ...],
  decimation: int = 4,
  name: str = "candidate_wrenches",
  force_sign: float = -1.0,
  terrain_geom_name: str = "terrain",
  secondary_mode: str = "geom",
) -> LinkWrenchSensorCfg:
  """Create a LinkWrenchSensorCfg measuring robot-to-terrain/obstacle contact wrenches.

  Uses ``secondary=ContactMatch(mode="geom", pattern=terrain_geom_name)`` for single-geom
  planes/heightfields, or ``secondary=ContactMatch(mode="body", pattern="terrain_env")``
  when floor + static obstacle boxes share a single static child body welded to world.
  Both avoid MuJoCo 4.0's ``refname="world"`` quirk while strictly excluding robot
  self-collisions.
  """
  return LinkWrenchSensorCfg(
    name=name,
    primary=ContactMatch(
      mode="body",
      pattern=candidate_body_names,
      entity="robot",
    ),
    secondary=ContactMatch(mode=secondary_mode, pattern=terrain_geom_name),
    fields=("force", "torque", "pos"),
    reduce="netforce",
    num_slots=1,
    history_length=0,
    decimation=decimation,
    force_sign=force_sign,
  )
