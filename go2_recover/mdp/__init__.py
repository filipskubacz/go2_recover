# Copyright (c) 2026, Filip Skubacz
# SPDX-License-Identifier: BSD-3-Clause

"""Custom MDP terms for Go2 fall recovery."""

from isaaclab.envs.mdp import *  # noqa: F401, F403

from .curriculums import RecoveryDifficultyCurriculum
from .events import FALL_MODES, reset_fallen_robot
from .observations import (
    base_height_rel_origin,
    base_pos_xy_rel_origin,
    body_contact_forces_norm,
    feet_contact_state,
)
from .rewards import (
    ActionAccL2,
    applied_torque_soft_limit,
    base_height_gated,
    base_stillness_gated,
    contact_impact_penalty,
    feet_stumble_gated,
    four_feet_contact_gated,
    joint_power_l1,
    joint_vel_soft_limit,
    not_standing_penalty,
    roll_off_back,
    standing_base_vel_l2_gated,
    standing_joint_vel_l2_gated,
    standing_pose_gated,
    stay_close_to_origin_gated,
    undesired_contacts_gated,
    upright_orientation,
)
from .terminiations import StableStandingTermination
