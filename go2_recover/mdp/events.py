# Copyright (c) 2026, Filip Skubacz
# SPDX-License-Identifier: BSD-3-Clause

"""Reset event terms for Go2 fall recovery."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

FALL_MODES: tuple[str, ...] = ("standing", "prone", "side_left", "side_right", "back", "falling")
_MODE_PROBS_EASY: tuple[float, ...] = (0.15, 0.35, 0.25, 0.25, 0.0, 0.0)
_MODE_PROBS_HARD: tuple[float, ...] = (0.05, 0.10, 0.15, 0.15, 0.35, 0.20)


def reset_fallen_robot(
    env: ManagerBasedEnv,
    env_ids: Sequence[int] | torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    difficulty: float = 1.0,
    forced_mode: str | None = None,
) -> None:
    """Reset robots into physically valid fallen, standing, or mid-air tumbling configurations.

    Modes:
        - ``"standing"``: Near-nominal standing pose (``z=0.34``, small roll/pitch/joint noise, zero vel).
        - ``"prone"``: Collapsed belly-down pose (``z in [0.16, 0.22]``, roll/pitch ``+-0.35`` rad).
        - ``"side_left"``: Lying on left side (roll ``+pi/2 +- 0.30``, pitch ``+-0.35``, ``z in [0.22, 0.28]``).
        - ``"side_right"``: Lying on right side (roll ``-pi/2 +- 0.30``, pitch ``+-0.35``, ``z in [0.22, 0.28]``).
        - ``"back"``: Upside-down supine pose (roll ``+-pi +- 0.35``, pitch ``+-0.35``, ``z in [0.24, 0.30]``).
        - ``"falling"``: Active mid-air drop/tumble with difficulty-scaled height and linear/angular velocities.
    """
    device = env.device
    if env_ids is None:
        env_ids_t = torch.arange(env.num_envs, device=device, dtype=torch.long)
    elif isinstance(env_ids, slice):
        env_ids_t = torch.arange(env.num_envs, device=device, dtype=torch.long)[env_ids]
    elif isinstance(env_ids, torch.Tensor):
        env_ids_t = env_ids.to(device=device, dtype=torch.long)
    else:
        env_ids_t = torch.tensor(env_ids, device=device, dtype=torch.long)

    num_resets = int(env_ids_t.numel())
    if num_resets == 0:
        return

    asset: Articulation = env.scene[asset_cfg.name]
    alpha = float(max(0.0, min(1.0, difficulty)))

    if forced_mode is not None:
        if forced_mode not in FALL_MODES:
            raise ValueError(f"Invalid forced_mode '{forced_mode}'. Expected one of {FALL_MODES}.")
        mode_ids = torch.full((num_resets,), FALL_MODES.index(forced_mode), device=device, dtype=torch.long)
    else:
        p0 = torch.tensor(_MODE_PROBS_EASY, device=device, dtype=torch.float32)
        p1 = torch.tensor(_MODE_PROBS_HARD, device=device, dtype=torch.float32)
        probs = (1.0 - alpha) * p0 + alpha * p1
        mode_ids = torch.multinomial(probs, num_resets, replacement=True)

    # Root pose & velocity buffers
    origins = env.scene.env_origins[env_ids_t]
    xy_offset = torch.empty((num_resets, 2), device=device).uniform_(-0.2, 0.2)
    z = torch.empty((num_resets,), device=device)
    roll = torch.empty((num_resets,), device=device)
    pitch = torch.empty((num_resets,), device=device)
    yaw = torch.empty((num_resets,), device=device).uniform_(-math.pi, math.pi)
    root_vel = torch.zeros((num_resets, 6), device=device)

    # Joint buffers: random within 80% of soft joint limit range by default
    default_joint_pos = asset.data.default_joint_pos.torch[env_ids_t]
    soft_limits = asset.data.soft_joint_pos_limits.torch[env_ids_t]
    lim_mid = 0.5 * (soft_limits[:, :, 0] + soft_limits[:, :, 1])
    lim_half = 0.5 * (soft_limits[:, :, 1] - soft_limits[:, :, 0])
    low_80 = lim_mid - 0.8 * lim_half
    high_80 = lim_mid + 0.8 * lim_half

    joint_pos = low_80 + torch.rand_like(default_joint_pos) * (high_80 - low_80)
    joint_vel = torch.zeros_like(joint_pos)

    # 0: standing
    mask = mode_ids == 0
    if mask.any():
        n = int(mask.sum().item())
        z[mask] = 0.34
        roll[mask] = torch.empty((n,), device=device).uniform_(-0.15, 0.15)
        pitch[mask] = torch.empty((n,), device=device).uniform_(-0.15, 0.15)
        noise = torch.empty((n, joint_pos.shape[1]), device=device).uniform_(-0.15, 0.15)
        joint_pos[mask] = torch.clamp(
            default_joint_pos[mask] + noise,
            min=soft_limits[mask, :, 0],
            max=soft_limits[mask, :, 1],
        )

    # 1: prone
    mask = mode_ids == 1
    if mask.any():
        n = int(mask.sum().item())
        z[mask] = torch.empty((n,), device=device).uniform_(0.16, 0.22)
        roll[mask] = torch.empty((n,), device=device).uniform_(-0.35, 0.35)
        pitch[mask] = torch.empty((n,), device=device).uniform_(-0.35, 0.35)

    # 2: side_left
    mask = mode_ids == 2
    if mask.any():
        n = int(mask.sum().item())
        z[mask] = torch.empty((n,), device=device).uniform_(0.22, 0.28)
        roll[mask] = (0.5 * math.pi) + torch.empty((n,), device=device).uniform_(-0.30, 0.30)
        pitch[mask] = torch.empty((n,), device=device).uniform_(-0.35, 0.35)

    # 3: side_right
    mask = mode_ids == 3
    if mask.any():
        n = int(mask.sum().item())
        z[mask] = torch.empty((n,), device=device).uniform_(0.22, 0.28)
        roll[mask] = (-0.5 * math.pi) + torch.empty((n,), device=device).uniform_(-0.30, 0.30)
        pitch[mask] = torch.empty((n,), device=device).uniform_(-0.35, 0.35)

    # 4: back
    mask = mode_ids == 4
    if mask.any():
        n = int(mask.sum().item())
        z[mask] = torch.empty((n,), device=device).uniform_(0.24, 0.30)
        sign = torch.where(torch.rand((n,), device=device) < 0.5, -1.0, 1.0)
        roll[mask] = sign * math.pi + torch.empty((n,), device=device).uniform_(-0.35, 0.35)
        pitch[mask] = torch.empty((n,), device=device).uniform_(-0.35, 0.35)

    # 5: falling
    mask = mode_ids == 5
    if mask.any():
        n = int(mask.sum().item())
        d = max(float(difficulty), 0.25)
        z[mask] = torch.empty((n,), device=device).uniform_(0.40, 0.40 + 0.35 * alpha)
        roll[mask] = torch.empty((n,), device=device).uniform_(-math.pi, math.pi)
        pitch[mask] = torch.empty((n,), device=device).uniform_(-0.5 * math.pi, 0.5 * math.pi)
        root_vel[mask, :2] = torch.empty((n, 2), device=device).uniform_(-1.5 * d, 1.5 * d)
        root_vel[mask, 2] = torch.empty((n,), device=device).uniform_(-0.5 * d, 0.5 * d)
        root_vel[mask, 3:6] = torch.empty((n, 3), device=device).uniform_(-3.0 * d, 3.0 * d)

    root_pos = torch.empty((num_resets, 3), device=device)
    root_pos[:, :2] = origins[:, :2] + xy_offset
    root_pos[:, 2] = origins[:, 2] + z
    root_quat = math_utils.quat_from_euler_xyz(roll, pitch, yaw)  # XYZW in IsaacLab v3.1+
    root_pose = torch.cat([root_pos, root_quat], dim=-1)

    asset.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids_t)
    asset.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=env_ids_t)
    asset.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids_t)
    asset.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids_t)
