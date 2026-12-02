# Copyright (c) 2026, Filip Skubacz
# SPDX-License-Identifier: BSD-3-Clause

"""Custom reward terms for Go2 fall recovery."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _upright_gate(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """Smooth upright gating factor in ``[0, 1]`` based on ``projected_gravity_b[:, 2]``."""
    asset: Articulation = env.scene[asset_cfg.name]
    g_z = asset.data.projected_gravity_b.torch[:, 2]
    return torch.clamp((-g_z - threshold) / max(1.0 - threshold, 1e-6), 0.0, 1.0)


def _height_gate(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    min_height: float = 0.22,
    full_height: float = 0.3,
) -> torch.Tensor:
    """Smooth height gate in ``[0, 1]``: 0 below ``min_height``, ramping to 1 at ``full_height``."""
    asset: Articulation = env.scene[asset_cfg.name]
    rel_z = asset.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    return torch.clamp(
        (rel_z - min_height) / max(full_height - min_height, 1e-6), 0.0, 1.0
    )


def upright_orientation(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Dense angular uprightness reward ``1 - acos(-g_z) / pi`` in ``[0, 1]``."""
    asset: Articulation = env.scene[asset_cfg.name]
    g_z = asset.data.projected_gravity_b.torch[:, 2]
    theta = torch.acos(torch.clamp(-g_z, -1.0 + 1e-6, 1.0 - 1e-6))  # 0 = upright, pi = belly-up
    return 1.0 - theta / math.pi


def roll_off_back(
    env: ManagerBasedRLEnv,
    inverted_threshold: float = 0.3,
    max_ang_vel: float = 2.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Symmetry-breaking roll-rate reward active only while upside-down (``g_z > inverted_threshold``).

    Encourages rolling in the direction of existing lean (or ``+omega_x`` when dead-flat on the back)
    so the policy does not get trapped in symmetric leg flailing.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    g_b = asset.data.projected_gravity_b.torch
    g_y = g_b[:, 1]
    g_z = g_b[:, 2]
    omega_x = asset.data.root_ang_vel_b.torch[:, 0]

    inverted = (g_z > inverted_threshold).float()
    dir_sign = torch.where(torch.abs(g_y) < 0.05, torch.ones_like(g_y), torch.sign(g_y))
    return inverted * (
        torch.clamp(dir_sign * omega_x, 0.0, max_ang_vel) / max(max_ang_vel, 1e-6)
    )


def base_height_gated(
    env: ManagerBasedRLEnv,
    target_height: float = 0.34,
    std: float = 0.10,
    upright_threshold: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Upright-gated Gaussian reward for reaching the nominal standing base height."""
    asset: Articulation = env.scene[asset_cfg.name]
    rel_z = asset.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    height_rew = torch.exp(-torch.square(rel_z - target_height) / (std**2))
    return _upright_gate(env, asset_cfg, upright_threshold) * height_rew


def standing_pose_gated(
    env: ManagerBasedRLEnv,
    std: float = 0.5,
    upright_threshold: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Upright-gated Gaussian reward for matching the default standing joint configuration."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_err = (
        asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    )
    pose_rew = torch.exp(-torch.mean(torch.square(joint_err), dim=1) / (std**2))
    return _upright_gate(env, asset_cfg, upright_threshold) * pose_rew


def four_feet_contact_gated(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
    threshold: float = 1.0,
    upright_threshold: float = 0.6,
    min_height: float = 0.22,
    full_height: float = 0.30,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Upright-gated reward for the squared fraction of feet in contact with the ground."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :]
    in_contact = (torch.linalg.norm(forces, dim=-1) > threshold).float()

    gate = _upright_gate(env, asset_cfg, upright_threshold) * _height_gate(
        env, asset_cfg, min_height, full_height
    )
    return gate * torch.square(torch.mean(in_contact, dim=1))


def base_stillness_gated(
    env: ManagerBasedRLEnv,
    lin_std: float = 0.25,
    ang_std: float = 0.5,
    upright_threshold: float = 0.7,
    min_height: float = 0.22,
    full_height: float = 0.30,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Upright-gated reward encouraging zero base linear and angular velocity once upright."""
    asset: Articulation = env.scene[asset_cfg.name]
    lin_sq = torch.sum(torch.square(asset.data.root_lin_vel_b.torch), dim=1)
    ang_sq = torch.sum(torch.square(asset.data.root_ang_vel_b.torch), dim=1)
    still_rew = torch.exp(-lin_sq / (lin_std**2) - ang_sq / (ang_std**2))
    gate = _upright_gate(env, asset_cfg, upright_threshold) * _height_gate(
        env, asset_cfg, min_height, full_height
    )
    return gate * still_rew


def stay_close_to_origin_gated(
    env: ManagerBasedRLEnv,
    std: float = 1.0,
    upright_threshold: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Upright-gated Gaussian reward for staying near the environment XY origin."""
    asset: Articulation = env.scene[asset_cfg.name]
    rel_xy = asset.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
    dist_sq = torch.sum(torch.square(rel_xy), dim=1)
    origin_rew = torch.exp(-dist_sq / (std**2))
    return _upright_gate(env, asset_cfg, upright_threshold) * origin_rew


def feet_stumble_gated(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
    ratio: float = 4.0,
    force_threshold: float = 1.0,
    upright_threshold: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Upright-gated penalty when any foot experiences lateral contact force exceeding ``ratio * |F_z|``."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :]
    f_xy = torch.linalg.norm(forces[:, :, :2], dim=-1)
    f_z = torch.abs(forces[:, :, 2])
    stumble = torch.any((f_xy > ratio * f_z) & (f_xy > force_threshold), dim=1).float()
    return _upright_gate(env, asset_cfg, upright_threshold) * stumble


def not_standing_penalty(
    env: ManagerBasedRLEnv,
    upright_threshold: float = 0.7,
    min_height: float = 0.25,
    full_height: float = 0.32,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Time penalty in ``[0, 1]`` active while the robot is not yet upright at standing height."""
    standing = _upright_gate(env, asset_cfg, upright_threshold) * _height_gate(
        env, asset_cfg, min_height, full_height
    )
    return 1.0 - standing


def standing_base_vel_l2_gated(
    env: ManagerBasedRLEnv,
    ang_vel_scale: float = 0.25,
    upright_threshold: float = 0.7,
    min_height: float = 0.25,
    full_height: float = 0.32,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Upright- and height-gated L2 penalty on base linear and angular velocity."""
    asset: Articulation = env.scene[asset_cfg.name]
    lin_sq = torch.sum(torch.square(asset.data.root_lin_vel_b.torch), dim=1)
    ang_sq = torch.sum(torch.square(asset.data.root_ang_vel_b.torch), dim=1)
    gate = _upright_gate(env, asset_cfg, upright_threshold) * _height_gate(
        env, asset_cfg, min_height, full_height
    )
    return gate * (lin_sq + ang_vel_scale * ang_sq)


def standing_joint_vel_l2_gated(
    env: ManagerBasedRLEnv,
    upright_threshold: float = 0.7,
    min_height: float = 0.25,
    full_height: float = 0.32,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Upright- and height-gated mean squared joint velocity penalty to stop foot shuffling."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_vel = asset.data.joint_vel.torch[:, asset_cfg.joint_ids]
    gate = _upright_gate(env, asset_cfg, upright_threshold) * _height_gate(
        env, asset_cfg, min_height, full_height
    )
    return gate * torch.mean(torch.square(joint_vel), dim=1)


def undesired_contacts_gated(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
    upright_threshold: float = 0.7,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Upright-gated count of non-foot bodies experiencing contact force above ``threshold``."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :]
    force_norm = torch.linalg.norm(forces, dim=-1)
    # Binary contact indicator + smooth normalized weight load (1.0 per ~50 N)
    is_contact = (force_norm > threshold).float()
    load = torch.clamp(force_norm - threshold, min=0.0) / 50.0
    return _upright_gate(env, asset_cfg, upright_threshold) * torch.sum(
        is_contact + load, dim=1
    )


def joint_power_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Sum of absolute mechanical power ``sum(|applied_effort * joint_vel|)`` across joints."""
    asset: Articulation = env.scene[asset_cfg.name]
    applied_effort = asset.actuators.applied_effort.torch[:, asset_cfg.joint_ids]
    joint_vel = asset.data.joint_vel.torch[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(applied_effort * joint_vel), dim=1)


def joint_vel_soft_limit(
    env: ManagerBasedRLEnv,
    limit: float = 8.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Squared soft-limit penalty for joint velocities exceeding ``limit`` [rad/s]."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_vel = asset.data.joint_vel.torch[:, asset_cfg.joint_ids]
    excess = torch.clamp(torch.abs(joint_vel) - limit, min=0.0)
    return torch.sum(torch.square(excess), dim=1)


def applied_torque_soft_limit(
    env: ManagerBasedRLEnv,
    ratio: float = 0.75,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """L1 soft-limit penalty for computed actuator effort exceeding ``ratio * joint_effort_limits``."""
    asset: Articulation = env.scene[asset_cfg.name]
    computed_effort = asset.actuators.computed_effort.torch[:, asset_cfg.joint_ids]
    effort_limit = asset.data.joint_effort_limits.torch[:, asset_cfg.joint_ids]
    excess = torch.clamp(torch.abs(computed_effort) - ratio * effort_limit, min=0.0)
    return torch.sum(excess, dim=1)


def contact_impact_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    force_threshold: float = 60.0,
) -> torch.Tensor:
    """Normalized L1 penalty for contact forces exceeding ``force_threshold`` [N]."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :]
    force_norm = torch.linalg.norm(forces, dim=-1)
    return torch.sum(
        torch.clamp(force_norm - force_threshold, min=0.0) / force_threshold, dim=1
    )


class ActionAccL2(ManagerTermBase):
    """Second-order action smoothness penalty ``sum((a_t - 2*a_{t-1} + a_{t-2})^2)``."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        action_dim = env.action_manager.total_action_dim
        self._prev_action = torch.zeros((env.num_envs, action_dim), device=env.device)
        self._prev_prev_action = torch.zeros(
            (env.num_envs, action_dim), device=env.device
        )
        self._step_count = torch.zeros(
            (env.num_envs,), device=env.device, dtype=torch.long
        )

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._prev_action.zero_()
            self._prev_prev_action.zero_()
            self._step_count.zero_()
        else:
            self._prev_action[env_ids] = 0.0
            self._prev_prev_action[env_ids] = 0.0
            self._step_count[env_ids] = 0

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        action = env.action_manager.action
        acc = action - 2.0 * self._prev_action + self._prev_prev_action
        valid = (self._step_count >= 2).float()
        penalty = torch.sum(torch.square(acc), dim=1) * valid
        self._prev_prev_action.copy_(self._prev_action)
        self._prev_action.copy_(action)
        self._step_count += 1
        return penalty
