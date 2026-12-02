# Copyright (c) 2026, Filip Skubacz
# SPDX-License-Identifier: BSD-3-Clause

"""Custom observation terms for Go2 fall recovery."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def base_height_rel_origin(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Base height relative to each environment's origin Z coordinate. Shape: ``(N, 1)``."""
    asset: Articulation = env.scene[asset_cfg.name]
    rel_z = asset.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    return rel_z.unsqueeze(-1)


def base_pos_xy_rel_origin(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Base XY displacement relative to each environment's origin. Shape: ``(N, 2)``."""
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]


def body_contact_forces_norm(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*"),
    scale: float = 0.01,
    clip: float = 5.0,
) -> torch.Tensor:
    """Scaled and clipped L2 norm of net world-frame contact forces per body. Shape: ``(N, num_bodies)``."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :]
    force_norm = torch.linalg.norm(forces, dim=-1) * scale
    return torch.clamp(force_norm, min=0.0, max=clip)


def feet_contact_state(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
    threshold: float = 1.0,
) -> torch.Tensor:
    """Binary foot contact indicators (1.0 if ``||F_w|| > threshold`` else 0.0). Shape: ``(N, 4)``."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :]
    return (torch.linalg.norm(forces, dim=-1) > threshold).float()
