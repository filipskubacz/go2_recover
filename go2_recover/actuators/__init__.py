# Copyright (c) 2026, Filip Skubacz
# SPDX-License-Identifier: BSD-3-Clause

"""Custom actuators for Unitree Go2 fall recovery."""

from .delayed_dc_motor import DelayedDCMotor, DelayedDCMotorCfg

__all__ = ["DelayedDCMotor", "DelayedDCMotorCfg"]
