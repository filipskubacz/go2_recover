from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, SceneEntityCfg, TerminationTermCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class StableStandingTermination(ManagerTermBase):
    """Terminate (truncate) once the robot holds an upright, motionless standing pose for ``duration_s``."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._stable_time = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._stable_time.zero_()
        else:
            self._stable_time[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        duration_s: float = 0.5,
        upright_z: float = -0.92,
        min_height: float = 0.28,
        max_height: float = 0.40,
        max_lin_vel: float = 0.50,
        max_ang_vel: float = 1.00,
        max_joint_vel: float = 2.50,
        foot_force_threshold: float = 1.0,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        sensor_cfg: SceneEntityCfg = SceneEntityCfg(
            "contact_forces", body_names=".*_foot"
        ),
    ) -> torch.Tensor:
        asset: Articulation = env.scene[asset_cfg.name]
        sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

        g_z = asset.data.projected_gravity_b.torch[:, 2]
        rel_z = asset.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
        lin_speed = torch.linalg.norm(asset.data.root_lin_vel_b.torch, dim=1)
        ang_speed = torch.linalg.norm(asset.data.root_ang_vel_b.torch, dim=1)
        joint_rms_speed = torch.sqrt(
            torch.mean(torch.square(asset.data.joint_vel.torch), dim=1)
        )

        # Use max force over contact history (if available) to avoid single-step MJWarp contact flickers.
        forces_hist = getattr(sensor.data, "net_forces_w_history", None)
        if forces_hist is not None:
            foot_force_norm = torch.linalg.norm(
                forces_hist.torch[:, :, sensor_cfg.body_ids, :], dim=-1
            ).max(dim=1).values
        else:
            foot_force_norm = torch.linalg.norm(
                sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :], dim=-1
            )
        all_four_feet = torch.all(foot_force_norm > foot_force_threshold, dim=1)

        is_upright_standing = (
            (g_z < upright_z) & (rel_z >= min_height) & (rel_z <= max_height)
        )
        is_stable = (
            is_upright_standing
            & (lin_speed < max_lin_vel)
            & (ang_speed < max_ang_vel)
            & (joint_rms_speed < max_joint_vel)
            & all_four_feet
        )

        # Hard-reset timer if tilted/crouched; decay on minor velocity/contact blips while upright.
        decayed = torch.where(
            is_upright_standing,
            torch.clamp(self._stable_time - 2.0 * env.step_dt, min=0.0),
            torch.zeros_like(self._stable_time),
        )
        self._stable_time = torch.where(
            is_stable, self._stable_time + env.step_dt, decayed
        )
        return self._stable_time >= duration_s
