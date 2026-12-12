# Copyright 2026 The SuperMimic Authors. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and THIRD_PARTY_NOTICES.md).
# Modified by Open-DynaMimic Contributors for the unofficial DynaMimic reproduction.

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

import numpy as np
import torch
import torch.nn as nn
import tyro
from tensordict import TensorDict

from dynamimic.envs.world_model_env import WorldModelEnv, sample_start
from dynamimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearner,
  BpttPolicyLearnerCfg,
)
from dynamimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from dynamimic.models import Dynamics, MultiEncoderAE, TerrainCritic, build_mlp
from dynamimic.physics.dynamimic_model import (
  LinkAugmentedDynamics,
  PhysicsInformedDynamics,
)
from dynamimic.physics.rigid_body import DifferentiableRigidBodyDynamics
from dynamimic.physics.terrain import HeightMapField, TerrainGridCfg
from dynamimic.replay_buffer import FieldSpec, ReplayBuffer
from dynamimic.representations import StateRepresentation, create_representation
from dynamimic.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg
from dynamimic.sim_context import SimContext
from dynamimic.tasks.env_cfgs import G1_CANDIDATE_SUPPORT_BODIES
from dynamimic.tasks.task_spec import (
  TasksCfg,
  build_actor_obs_td,
  resolve_task_specs,
)
from dynamimic.utils.helpers import (
  extract_action_scale_offset,
  unpack_obs_dims,
)
from dynamimic.utils.logger import Logger

if TYPE_CHECKING:
  from mjlab.rl import RslRlVecEnvWrapper

BpttCfg = Annotated[BpttPolicyLearnerCfg, tyro.conf.subcommand(name="bptt")]
ActorCriticCfg = Annotated[
  ActorCriticPolicyLearnerCfg, tyro.conf.subcommand(name="actor-critic")
]

WorldModelType = Literal[
  "supermimic",
  "supermimic_links",
  "dynamimic",
  "dynamimic_no_links",
  "dynamimic_no_fd",
]


def seed_everything(seed: int) -> None:
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)


@dataclass
class SuperMimicRunnerCfg:
  wandb_project: str = "dynamimic"
  run_name: str | None = None
  log_dir: str | None = None
  use_wandb: bool = False
  wandb_run_path: str | None = None
  headless: bool = True
  seed: int = 42
  buffer_size: int = 1000
  representation: str = "gencoord"  # "gencoord" or "maxcoord"
  world_model_type: WorldModelType = "dynamimic"
  """World model variant:
    - 'supermimic': SuperMimic baseline implicit neural dynamics
    - 'supermimic_links': SuperMimic baseline + candidate link kinematic inputs
    - 'dynamimic': Full DynaMimic physics-informed world model
    - 'dynamimic_no_links': DynaMimic ablation without link kinematic inputs
    - 'dynamimic_no_fd': DynaMimic ablation without rigid-body forward dynamics
  (Set wm.wrench_loss_weight=0.0 with 'dynamimic' for 'DynaMimic w/o contact loss'.)
  """
  actor_obs: str = "proprio"  # "rep_state" or "proprio" (paper uses proprio + H=10)
  log_interval: int = 100
  save_interval: int = 2000
  milestone_interval: int = 10000
  history_length: int = 10
  termination_softness: float = 0.05
  action_noise_std: float = 0.0
  dynamics_hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
  wm: WorldModelLearnerCfg = field(default_factory=WorldModelLearnerCfg)
  max_iterations: int = 100000
  replay_ratio: int = 16
  latent_dim: int = 32
  actor_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
  critic_hidden_dims: tuple[int, ...] = (256, 128)
  latent_bc_weight: float = 1e-1
  use_terrain: bool = False
  terrain_grid_size: int = 21
  terrain_spacing: float = 0.1
  terrain_embed_dim: int = 64
  tasks: TasksCfg = field(default_factory=TasksCfg)
  slot_mix: dict[str, float] = field(
    default_factory=lambda: {"motion": 1.0, "velocity": 0.0}
  )
  policy: BpttCfg | ActorCriticCfg = field(default_factory=ActorCriticCfg)
  sampling_mode: Literal["uniform", "adaptive", "start", "return"] = "return"
  return_sampler: ReturnSamplerCfg = field(default_factory=ReturnSamplerCfg)


@dataclass
class WorldModel:
  """The world model plus the env dimensions that sized it."""

  representation: StateRepresentation
  dynamics: nn.Module
  sim_context: SimContext
  num_goals: int
  num_actions: int
  rbd: DifferentiableRigidBodyDynamics | None = None
  terrain_cfg: TerrainGridCfg | None = None

  def bundle(self) -> dict:
    return {
      "dynamics": self.dynamics.state_dict(),
      "sim_context": self.sim_context.state_dict(),
    }

  def load_bundle(self, bundle: dict) -> None:
    dyn_sd = {k.replace("._orig_mod.", "."): v for k, v in bundle["dynamics"].items()}
    self.dynamics.load_state_dict(dyn_sd)
    self.sim_context.load_state_dict(bundle["sim_context"])
    # Keep non-persistent denormalization caches in sync with loaded sim_context!
    if hasattr(self.dynamics, "_ctx_mean"):
      self.dynamics._ctx_mean.copy_(self.sim_context.mean)
    if hasattr(self.dynamics, "_ctx_scale"):
      self.dynamics._ctx_scale.copy_(self.sim_context.scale)


def build_world_model(
  cfg: SuperMimicRunnerCfg, env: RslRlVecEnvWrapper, device: str
) -> WorldModel:
  if cfg.history_length > 1 and cfg.actor_obs != "proprio":
    raise RuntimeError(
      "history_length > 1 requires actor_obs='proprio' (--runner.actor-obs proprio)"
    )

  obs, _ = env.reset()
  num_full_state, num_goals = unpack_obs_dims(obs)
  num_actions = env.num_actions
  print(f"[INFO] State Dim: {num_full_state}, Goal Dim: {num_goals}")

  sim_context = SimContext.from_env(env.unwrapped)
  sim_ctx_dim = sim_context.output_dim
  print(f"[INFO] Sim Context: {sim_ctx_dim} dim ({[s.name for s in sim_context.specs]})")

  default_joint_pos = env.unwrapped.scene["robot"].data.default_joint_pos[0].to(device)
  representation = create_representation(
    cfg.representation,
    num_full_state,
    num_actions,
    env.unwrapped.step_dt,
    env.unwrapped.cfg.decimation,
    default_joint_pos,
    actor_obs_mode=cfg.actor_obs,
  ).to(device)
  representation.bind(env.unwrapped, sim_context)

  print(
    f"[INFO] Representation: {cfg.representation} "
    f"(full={representation.full_state_dim}, rep={representation.rep_state_dim}, "
    f"pred={representation.prediction_dim})"
  )

  terrain_cfg = (
    TerrainGridCfg(
      grid_size=cfg.terrain_grid_size,
      spacing=cfg.terrain_spacing,
      embed_dim=cfg.terrain_embed_dim,
    )
    if cfg.use_terrain
    else None
  )

  action_scale, action_offset = extract_action_scale_offset(env)
  rbd: DifferentiableRigidBodyDynamics | None = None
  wm_type = cfg.world_model_type

  if wm_type in ("dynamimic", "dynamimic_no_links", "dynamimic_no_fd", "supermimic_links"):
    # Align candidate links with LinkWrenchSensor if present on the env
    cand_names = list(G1_CANDIDATE_SUPPORT_BODIES)
    if "candidate_wrenches" in env.unwrapped.scene.sensors:
      cand_names = list(env.unwrapped.scene["candidate_wrenches"].primary_names)
    rbd = DifferentiableRigidBodyDynamics.from_env(
      env.unwrapped, candidate_body_names=cand_names
    )
    print(
      f"[INFO] RigidBodyDynamics: {rbd.num_bodies} bodies, {rbd.num_joints} joints, "
      f"{rbd.num_candidates} candidate support links, mass={rbd.total_mass:.2f} kg"
    )

  if wm_type == "supermimic" and terrain_cfg is None:
    dynamics: nn.Module = Dynamics(
      representation,
      num_actions,
      sim_ctx_dim,
      action_scale,
      action_offset,
      hidden_dims=cfg.dynamics_hidden_dims,
    ).to(device)
  elif wm_type in ("supermimic", "supermimic_links"):
    dynamics = LinkAugmentedDynamics(
      representation=representation,
      num_actions=num_actions,
      sim_ctx_dim=sim_ctx_dim,
      action_scale=action_scale,
      action_offset=action_offset,
      hidden_dims=cfg.dynamics_hidden_dims,
      rbd=rbd,
      use_link_inputs=(wm_type == "supermimic_links"),
      terrain_cfg=terrain_cfg,
    ).to(device)
  elif wm_type in ("dynamimic", "dynamimic_no_links", "dynamimic_no_fd"):
    assert rbd is not None
    dynamics = PhysicsInformedDynamics(
      representation=representation,
      rbd=rbd,
      sim_context=sim_context,
      num_actions=num_actions,
      action_scale=action_scale,
      action_offset=action_offset,
      hidden_dims=cfg.dynamics_hidden_dims,
      num_wrench_intervals=env.unwrapped.cfg.decimation,
      num_int_substeps=2,
      use_link_inputs=(wm_type != "dynamimic_no_links"),
      use_forward_dynamics=(wm_type != "dynamimic_no_fd"),
      terrain_cfg=terrain_cfg,
    ).to(device)
  else:
    raise ValueError(f"Unknown world_model_type: {wm_type}")

  print(
    f"[INFO] WorldModel: type={wm_type}, terrain={cfg.use_terrain}, "
    f"params={sum(p.numel() for p in dynamics.parameters()):,}"
  )
  return WorldModel(
    representation=representation,
    dynamics=dynamics,
    sim_context=sim_context,
    num_goals=num_goals,
    num_actions=num_actions,
    rbd=rbd,
    terrain_cfg=terrain_cfg,
  )


def build_actor(
  cfg: SuperMimicRunnerCfg, wm: WorldModel, device: str
) -> MultiEncoderAE:
  representation = wm.representation
  obs_dim = (
    representation.rep_state_dim
    if cfg.actor_obs == "rep_state"
    else representation.proprio_obs_dim(wm.num_actions)
  )
  return MultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=wm.num_actions,
    task_specs=resolve_task_specs(cfg.tasks, representation, wm.num_goals, device),
    slot_mix=cfg.slot_mix,
    latent_dim=cfg.latent_dim,
    hidden_dims=cfg.actor_hidden_dims,
    latent_bc_weight=cfg.latent_bc_weight,
    history_length=cfg.history_length,
    terrain_cfg=wm.terrain_cfg,
  ).to(device)


class Ratio:
  def __init__(self, ratio: float) -> None:
    self._ratio = ratio
    self._prev: int | None = None

  def __call__(self, step: int) -> int:
    step = int(step)
    if self._ratio == 0:
      return 0
    if self._ratio < 0:
      return 1
    if self._prev is None:
      self._prev = step
      return 1
    repeats = int((step - self._prev) * self._ratio)
    self._prev += repeats / self._ratio
    return repeats


class SuperMimicRunner:
  """Unified training loop for SuperMimic, DynaMimic, and terrain-conditioned variants."""

  cfg: SuperMimicRunnerCfg

  def __init__(
    self,
    env: RslRlVecEnvWrapper,
    cfg: SuperMimicRunnerCfg,
    task_id: str,
    registry_name: str | None = None,
    device: str = "cuda:0",
    height_field: HeightMapField | None = None,
  ):
    seed_everything(cfg.seed)
    self.env = env
    self.cfg = cfg
    self.task_id = task_id
    self.registry_name = registry_name
    self.device = device
    self.height_field = height_field.to(device) if height_field is not None else None

    self._log_dir = self._create_log_dir()
    self._init_common()
    self._init_policy()

    self.logger = Logger(
      run_name=cfg.run_name or self._log_dir.name,
      num_envs=env.num_envs,
      max_episode_length=env.max_episode_length,
      device=device,
      log_dir=self._log_dir,
      use_wandb=cfg.use_wandb,
    )

  def _init_common(self) -> None:
    wm = build_world_model(self.cfg, self.env, self.device)
    self._wm = wm
    self._representation = wm.representation
    self._dynamics = wm.dynamics
    self._sim_context = wm.sim_context
    self._num_goals = wm.num_goals
    self._num_actions = wm.num_actions
    self._uses_wrenches = hasattr(self._dynamics, "forward_with_forces")

    if self._uses_wrenches and "candidate_wrenches" not in self.env.unwrapped.scene.sensors:
      raise RuntimeError(
        f"world_model_type='{self.cfg.world_model_type}' requires a 'candidate_wrenches' "
        "LinkWrenchSensor in the env (use task_id='DynaMimic-G1' or terrain equivalent)."
      )
    self._wrench_sensor = (
      self.env.unwrapped.scene["candidate_wrenches"]
      if self._uses_wrenches
      else None
    )

    self.action_manager = self.env.unwrapped.action_manager
    self.motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
    self.motion = self.motion_cmd.motion

    self.replay_buffer = ReplayBuffer(
      schema=self._buffer_schema(),
      buffer_size=self.cfg.buffer_size,
      num_envs=self.env.num_envs,
      device=self.device,
    )
    self.world_model_learner = WorldModelLearner(
      self._dynamics,
      self._representation,
      self.cfg.wm,
      device=self.device,
      height_field=self.height_field if self.cfg.use_terrain else None,
    )

    self._pending_norm_updates: list[tuple] = []
    self._sim_history: torch.Tensor | None = None

  def _seed_sim_history(self) -> None:
    if self.cfg.history_length == 1:
      return
    seed = self._representation.add_proprio_noise(
      self.env.get_observations()["actor"].to(self.device)
    )
    self._sim_history = seed.unsqueeze(1).repeat(1, self.cfg.history_length, 1)

  def _collection_history(self, sensor: torch.Tensor) -> torch.Tensor:
    if self.cfg.history_length == 1:
      return sensor.unsqueeze(1)
    assert self._sim_history is not None
    return self._sim_history

  def _advance_sim_history(self, next_actor: torch.Tensor, dones: torch.Tensor) -> None:
    if self.cfg.history_length == 1:
      return
    assert self._sim_history is not None
    next_sensor = self._representation.add_proprio_noise(next_actor)
    shifted = torch.cat([self._sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
    reset = dones.bool().view(-1, 1, 1)
    self._sim_history = torch.where(reset, next_sensor.unsqueeze(1), shifted)

  @property
  def _stores_actor_obs(self) -> bool:
    return (
      self._representation.actor_obs_mode == "proprio" and self.cfg.history_length > 1
    )

  def _buffer_schema(self) -> dict[str, FieldSpec]:
    schema = {
      "state": FieldSpec(self._representation.full_state_dim),
      "action": FieldSpec(self._num_actions),
      "prev_action": FieldSpec(self._num_actions),
      "motion_time": FieldSpec(dtype=torch.long),
      "terminated": FieldSpec(dtype=torch.bool),
      "truncated": FieldSpec(dtype=torch.bool),
      "sim_ctx": FieldSpec(self._sim_context.output_dim),
    }
    if self._stores_actor_obs:
      schema["actor_obs"] = FieldSpec(
        self._representation.proprio_obs_dim(self._num_actions)
      )
    if getattr(self, "_uses_wrenches", False):
      assert self._wm.rbd is not None
      dec = self.env.unwrapped.cfg.decimation
      schema["wrenches"] = FieldSpec(
        (dec, self._wm.rbd.num_candidates, 6)  # type: ignore[arg-type]
      )
    return schema

  def _step_and_store(
    self,
    actions: torch.Tensor,
    curr_states: torch.Tensor,
    actor_td: TensorDict,
    extra_fields: dict[str, torch.Tensor],
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, object]]:
    motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
    motion_times = motion_cmd.time_steps.clone()

    exec_actions = actions.detach().clone()
    if self.cfg.action_noise_std > 0.0:
      exec_actions = exec_actions + self.cfg.action_noise_std * torch.randn_like(
        exec_actions
      )
    prev_action = self.action_manager.action.clone()

    next_obs, rewards, dones, extras = self.env.step(exec_actions)

    truncated = extras.get(
      "time_outs",
      torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device),
    )
    terminated = dones.bool() & ~truncated

    fields: dict[str, torch.Tensor] = {
      "state": curr_states,
      "action": exec_actions,
      "prev_action": prev_action,
      "motion_time": motion_times,
      "terminated": terminated,
      "truncated": truncated,
      **extra_fields,
    }
    if self._uses_wrenches and self._wrench_sensor is not None:
      fields["wrenches"] = self._wrench_sensor.last_step_wrenches.detach().clone()

    self.replay_buffer.insert(TensorDict(fields, batch_size=[self.env.num_envs]))

    self._pending_norm_updates.append(
      (curr_states.clone(), exec_actions.clone(), actor_td.detach().clone())
    )
    return next_obs, rewards, dones, extras

  def _flush_normalization(self) -> None:
    if not self._pending_norm_updates:
      return
    states, actions, actor_inputs = zip(*self._pending_norm_updates, strict=True)
    self.world_model_learner.update_normalization(torch.cat(states), torch.cat(actions))
    self._update_actor_normalization(actor_inputs)
    self._pending_norm_updates.clear()

  def _create_log_dir(self) -> Path:
    if self.cfg.log_dir is not None:
      log_dir = Path(self.cfg.log_dir)
    else:
      timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
      name = self.cfg.run_name or timestamp
      log_dir = Path("logs", self.task_id, name)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.json").write_text(
      json.dumps(
        {"task_id": self.task_id, "runner_cfg": asdict(self.cfg)},
        indent=2,
        default=str,
      )
    )
    print(f"[INFO] Logging to {log_dir}")
    return log_dir

  def _init_wandb(self, log_dir: Path) -> None:
    if not self.cfg.use_wandb:
      return
    import wandb

    wandb_config = {
      "env_cfg": asdict(self.env.cfg),
      "runner_cfg": asdict(self.cfg),
    }
    default_name = f"{self.task_id}-{log_dir.name}"
    wandb.init(
      project=self.cfg.wandb_project,
      name=self.cfg.run_name or default_name,
      config=wandb_config,
    )

  def _cleanup(self) -> None:
    env_close_fn = getattr(self.env, "close", None)
    if env_close_fn:
      env_close_fn()
    if self.cfg.use_wandb:
      import wandb

      if wandb.run is not None:
        wandb.finish()

  def _init_policy(self) -> None:
    actor = build_actor(self.cfg, self._wm, self.device)
    self._active_task_specs = [
      ts for ts in actor.task_specs if self.cfg.slot_mix.get(ts.name, 0.0) > 0.0
    ]

    critic_base_dim = (
      self._representation.rep_state_dim
      + self._num_goals
      + self._sim_context.output_dim
    )
    if self._wm.terrain_cfg is not None:
      critic: nn.Module = TerrainCritic(
        base_input_dim=critic_base_dim,
        hidden_dims=self.cfg.critic_hidden_dims,
        terrain_cfg=self._wm.terrain_cfg,
      ).to(self.device)
    else:
      critic = build_mlp(
        critic_base_dim,
        self.cfg.critic_hidden_dims,
        output_dim=1,
      ).to(self.device)

    policy_cfg = self.cfg.policy
    self.wm_env = WorldModelEnv(
      dynamics=self._dynamics,
      representation=self._representation,
      env=self.env,
      task_specs=self._active_task_specs,
      history_length=self.cfg.history_length,
      termination_softness=self.cfg.termination_softness,
      height_field=self.height_field if self.cfg.use_terrain else None,
    )
    if torch.cuda.is_available() and self.cfg.wm.use_compile:
      if getattr(self._dynamics, "rbd", None) is None:
        self.wm_env.step = torch.compile(self.wm_env.step)
      else:
        self.wm_env._post_dynamics = torch.compile(self.wm_env._post_dynamics)
      self.wm_env.reset = torch.compile(self.wm_env.reset)

    self._configure_reset_sampling()

    if isinstance(policy_cfg, ActorCriticPolicyLearnerCfg):
      self.policy_learner = ActorCriticPolicyLearner(
        actor, critic, self.wm_env, policy_cfg, device=self.device
      )
    else:
      self.policy_learner = BpttPolicyLearner(
        actor, self.wm_env, policy_cfg, device=self.device
      )

  def _build_sim_obs_td(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    sim_actor_obs: torch.Tensor,
    motion_times: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> TensorDict:
    proprio = self.cfg.actor_obs == "proprio"
    sensor = self._representation.compute_actor_sensor(
      rep_state,
      sim_ctx,
      aux_state=aux_state,
      sim_actor_obs=sim_actor_obs if proprio else None,
      noisy=proprio,
    )
    goals = {
      ts.name: ts.extract_training_goal(self.motion, motion_times, aux_state)
      for ts in self._active_task_specs
    }
    td = build_actor_obs_td(goals, self._collection_history(sensor))
    if self.cfg.use_terrain and self.height_field is not None:
      td.set("height_map", self.height_field.sample(aux_state[:, :3], aux_state[:, 3:7]))
    return td

  def _configure_reset_sampling(self) -> None:
    self._sampler: ReturnSampler | None = None
    env_mode = self.motion_cmd.cfg.sampling_mode
    expected = (
      "external" if self.cfg.sampling_mode == "return" else self.cfg.sampling_mode
    )
    if env_mode != expected:
      raise RuntimeError(
        f"runner sampling_mode='{self.cfg.sampling_mode}' needs the motion command "
        f"in '{expected}' mode but the env was built with '{env_mode}'."
      )
    if self.cfg.sampling_mode != "return":
      return
    self._sampler = ReturnSampler(
      cfg=self.cfg.return_sampler,
      bin_count=self.motion_cmd.bin_count,
      frame_count=self.motion.time_step_total,
      num_envs=self.env.num_envs,
      max_step_reward=self.wm_env.max_step_reward,
      device=self.device,
    )

  def step(self) -> int:
    with torch.inference_mode():
      obs = self.env.get_observations()
      curr_states = obs["full_state"].to(self.device)
      sim_actor_obs = obs["actor"].to(self.device)
      motion_times = self.motion_cmd.time_steps.to(self.device).clone()

      rep_state = self._representation.represent(curr_states)
      aux_state = self._representation.extract_aux_state(curr_states)
      sim_ctx = self._sim_context.read(self.env.unwrapped)
      actor_td = self._build_sim_obs_td(
        rep_state, aux_state, sim_actor_obs, motion_times, sim_ctx
      )

      actions = self.policy_learner.actor(actor_td)

      extra_fields = {"sim_ctx": sim_ctx}
      if self._stores_actor_obs:
        extra_fields["actor_obs"] = sim_actor_obs

      next_obs, rewards, dones, extras = self._step_and_store(
        actions,
        curr_states,
        actor_td=actor_td,
        extra_fields=extra_fields,
      )
      self._advance_sim_history(next_obs["actor"].to(self.device), dones)
      terminated = self.env.unwrapped.termination_manager.terminated
      self.logger.process_env_step(rewards, terminated, extras)

      if self._sampler is not None:
        manager = self.env.unwrapped.termination_manager
        truncated = manager.time_outs.to(self.device, torch.bool)
        clip_end = manager.get_term("motion_end").to(self.device, torch.bool)
        weights = self._sampler.record(
          motion_times,
          rewards,
          terminated.to(self.device, torch.bool) & ~truncated,
          clip_end,
          truncated & ~clip_end,
        )
        if weights is not None:
          self.motion_cmd.set_sampling_distribution(weights)

    self._flush_normalization()
    return self.env.num_envs

  def _update_actor_normalization(self, actor_inputs: tuple[TensorDict, ...]) -> None:
    self.policy_learner.actor.train()
    for actor_td in actor_inputs:
      self.policy_learner.actor.update_normalization(actor_td)

  def _save_checkpoint(self, out_dir: Path, step: int, wm_updates: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(self._wm.bundle(), out_dir / "world_model.pt")
    torch.save(self.policy_learner.actor.state_dict(), out_dir / "actor.pt")
    critic = getattr(self.policy_learner, "critic", None)
    if critic is not None:
      torch.save(critic.state_dict(), out_dir / "critic.pt")
    (out_dir / "meta.json").write_text(
      json.dumps({"step": step, "wm_updates": wm_updates, "wall_time_s": round(self.logger.tot_time, 2)})
    )

  def run(self) -> None:
    log_dir = self._log_dir
    self._init_wandb(log_dir)

    self.env.reset()
    self._seed_sim_history()

    print(f"[INFO] Starting training loop for {self.cfg.max_iterations} iterations...")

    should_train = Ratio(
      self.env.num_envs
      / self.cfg.wm.num_batches
      / self.cfg.wm.batch_size
      / self.cfg.wm.horizon
      * self.cfg.replay_ratio
    )

    num_collected_steps = 0
    start_time = time.time()
    wm_learn_time = 0.0
    policy_learn_time = 0.0
    loss_dict: dict[str, torch.Tensor] = {}
    log_count = 0
    wm_updates = 0

    for step in range(1, self.cfg.max_iterations + 1):
      num_collected_steps += self.step()

      for _ in range(should_train(step - 1)):
        if self.replay_buffer.num_transitions < self.cfg.wm.horizon:
          continue

        data = (
          self.replay_buffer.sample(self.cfg.wm.horizon, self.cfg.wm.batch_size)
          for _ in range(self.cfg.wm.num_batches)
        )
        starts = (
          sample_start(
            self.replay_buffer, self.cfg.history_length, self.cfg.policy.batch_size
          )
          for _ in range(self.cfg.policy.num_batches)
        )

        t0 = time.time()
        wm_logs = self.world_model_learner.update(data)
        wm_learn_time += time.time() - t0

        t1 = time.time()
        policy_logs = self.policy_learner.update(starts)
        policy_learn_time += time.time() - t1

        loss_dict.update(wm_logs)
        loss_dict.update(policy_logs)
        wm_updates += 1

      if step % self.cfg.log_interval == 0 or step == self.cfg.max_iterations:
        elapsed_time = time.time() - start_time
        total_train_time = wm_learn_time + policy_learn_time
        collect_time = max(0.0, elapsed_time - total_train_time)

        self.logger.log(
          it=log_count,
          total_it=self.cfg.max_iterations // self.cfg.log_interval,
          collect_time=collect_time,
          wm_learn_time=wm_learn_time,
          policy_learn_time=policy_learn_time,
          loss_dict=loss_dict,
          num_collected_steps=num_collected_steps,
          env_step=step,
          wm_updates=wm_updates,
        )

        log_count += 1
        start_time = time.time()
        wm_learn_time = 0.0
        policy_learn_time = 0.0
        num_collected_steps = 0

      if step % self.cfg.save_interval == 0 or step == self.cfg.max_iterations:
        self._save_checkpoint(log_dir, step, wm_updates)

      if self.cfg.milestone_interval > 0 and (
        step % self.cfg.milestone_interval == 0 or step == self.cfg.max_iterations
      ):
        self._save_checkpoint(
          log_dir / "checkpoints" / f"step_{step:06d}", step, wm_updates
        )

    self._cleanup()
