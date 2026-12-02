# Copyright (c) 2026, Filip Skubacz
# SPDX-License-Identifier: BSD-3-Clause

"""Delayed DC motor actuator model for IsaacLab v3.1+."""

from __future__ import annotations

import torch

from isaaclab.actuators.actuator_pd import DCMotor, _DelayedActuator
from isaaclab.actuators.actuator_pd_cfg import DCMotorCfg
from isaaclab.utils import configclass


class DelayedDCMotor(_DelayedActuator, DCMotor):
    """DC motor actuator with per-environment randomized command delay and configurable saturation factor."""

    cfg: DelayedDCMotorCfg

    def _clip_effort(
        self, effort: torch.Tensor, joint_vel: torch.Tensor
    ) -> torch.Tensor:
        if self.cfg.clip_effort_factor is None:
            return effort
        factor = float(self.cfg.clip_effort_factor)
        sat = factor * self._saturation_effort
        vel_at_lim = self.actuator_velocity_limit * (
            1.0 + self.actuator_effort_limit / sat
        )
        joint_vel_c = torch.clip(joint_vel, min=-vel_at_lim, max=vel_at_lim)
        torque_speed_top = sat * (1.0 - joint_vel_c / self.actuator_velocity_limit)
        torque_speed_bottom = sat * (-1.0 - joint_vel_c / self.actuator_velocity_limit)
        max_effort = torch.clip(torque_speed_top, max=self.actuator_effort_limit)
        min_effort = torch.clip(torque_speed_bottom, min=-self.actuator_effort_limit)
        return torch.clip(effort, min=min_effort, max=max_effort)


@configclass
class DelayedDCMotorCfg(DCMotorCfg):
    """Configuration for :class:`DelayedDCMotor`."""

    class_type: type = DelayedDCMotor

    min_delay: int = 0
    """Minimum command delay in physics steps (sampled per env on reset)."""

    max_delay: int | None = 4
    """Maximum command delay in physics steps (inclusive)."""

    clip_effort_factor: float | None = 2.0
    """Multiplier applied to ``saturation_effort`` in the torque-speed curve; ``None`` disables clipping."""
