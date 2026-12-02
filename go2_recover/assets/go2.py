# Copyright (c) 2026, Filip Skubacz
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree Go2 ArticulationCfg tailored for physically plausible fall recovery."""

from __future__ import annotations

from isaaclab.actuators import DCMotorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import clone

from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG
from isaaclab_isaacsim.sim.schemas import PhysxArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

from go2_recover.actuators import DelayedDCMotorCfg
from go2_recover.constants import DEFAULT_JOINT_POS_PHYSX, NOMINAL_STANDING_HEIGHT


def make_unitree_go2_recovery_cfg(
    use_delayed_dc_motor: bool = True,
    min_delay: int = 0,
    max_delay: int = 4,
    clip_effort_factor: float | None = 2.0,
    enable_self_collisions: bool = True,
    init_height: float = NOMINAL_STANDING_HEIGHT,
) -> ArticulationCfg:
    """Create a backend-consistent Unitree Go2 ``ArticulationCfg`` for fall recovery.

    Key design choices:
    - Pins ``joint_ordering = "physx"`` and ``body_ordering = "physx"`` for identical tensor
      layouts across ``newton_mjwarp`` and ``isaacsim_physx``.
    - Keeps full USD body colliders (does NOT switch to ``minimal``) so the torso, hips, thighs,
      and calves interact realistically with the ground during rollovers.
    - Enables self-collisions on both PhysX and Newton backends so legs cannot pass through the
      torso or each other.
    - Uses Go2 hardware actuator limits (23.7 N·m hip/thigh, 45.43 N·m calf due to 1.92:1 knee
      reduction; 30.1 rad/s hip/thigh, 15.70 rad/s calf).
    """
    cfg = clone(UNITREE_GO2_CFG)
    cfg.prim_path = "{ENV_REGEX_NS}/Robot"
    cfg.joint_ordering = "physx"
    cfg.body_ordering = "physx"

    # Enable self-collisions on both PhysX and Newton so legs cannot tunnel through the torso.
    cfg.spawn.articulation_props = [
        PhysxArticulationCfg(
            enabled_self_collisions=enable_self_collisions,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
        NewtonArticulationCfg(self_collision_enabled=enable_self_collisions),
    ]

    cfg.init_state.pos = (0.0, 0.0, float(init_height))
    cfg.init_state.rot = (0.0, 0.0, 0.0, 1.0)  # XYZW identity
    cfg.init_state.joint_pos = dict(DEFAULT_JOINT_POS_PHYSX)
    cfg.soft_joint_pos_limit_factor = 0.9

    effort_limits = {
        ".*_hip_joint": 23.7,
        ".*_thigh_joint": 23.7,
        ".*_calf_joint": 45.43,
    }
    velocity_limits = {
        ".*_hip_joint": 30.1,
        ".*_thigh_joint": 30.1,
        ".*_calf_joint": 15.70,
    }

    if use_delayed_dc_motor:
        cfg.actuators = {
            "base_legs": DelayedDCMotorCfg(
                joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
                actuator_effort_limit=effort_limits,
                saturation_effort=effort_limits,
                clip_effort_factor=clip_effort_factor,
                actuator_velocity_limit=velocity_limits,
                joint_effort_limit=effort_limits,
                joint_velocity_limit=velocity_limits,
                stiffness=25.0,
                damping=0.5,
                friction=0.0,
                min_delay=min_delay,
                max_delay=max_delay,
            )
        }
    else:
        cfg.actuators = {
            "base_legs": DCMotorCfg(
                joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
                actuator_effort_limit=effort_limits,
                saturation_effort=effort_limits,
                actuator_velocity_limit=velocity_limits,
                joint_effort_limit=effort_limits,
                joint_velocity_limit=velocity_limits,
                stiffness=25.0,
                damping=0.5,
                friction=0.0,
            )
        }
    return cfg
