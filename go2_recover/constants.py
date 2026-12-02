# Copyright (c) 2026, Filip Skubacz
# SPDX-License-Identifier: BSD-3-Clause

"""Shared Unitree Go2 constants for fall recovery."""

from __future__ import annotations

# IsaacLab PhysX breadth-first joint order (pinned across Newton and PhysX backends).
ISAACLAB_PHYSX_JOINT_NAMES: tuple[str, ...] = (
    "FL_hip_joint",
    "FR_hip_joint",
    "RL_hip_joint",
    "RR_hip_joint",
    "FL_thigh_joint",
    "FR_thigh_joint",
    "RL_thigh_joint",
    "RR_thigh_joint",
    "FL_calf_joint",
    "FR_calf_joint",
    "RL_calf_joint",
    "RR_calf_joint",
)

ISAACLAB_PHYSX_FOOT_NAMES: tuple[str, ...] = (
    "FL_foot",
    "FR_foot",
    "RL_foot",
    "RR_foot",
)

# Nominal standing joint positions (rad).
DEFAULT_JOINT_POS_PHYSX: dict[str, float] = {
    ".*L_hip_joint": 0.1,
    ".*R_hip_joint": -0.1,
    "F[L,R]_thigh_joint": 0.8,
    "R[L,R]_thigh_joint": 1.0,
    ".*_calf_joint": -1.5,
}

# Nominal standing base height above terrain (m).
NOMINAL_STANDING_HEIGHT: float = 0.34
