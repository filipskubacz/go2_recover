# Copyright (c) 2026, Filip Skubacz
# SPDX-License-Identifier: BSD-3-Clause

"""IsaacLab v3.1+ environment configurations for Unitree Go2 fall recovery."""

from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import (
    HfInvertedPyramidSlopedTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
    TerrainGeneratorCfg,
    TerrainImporterCfg,
)
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from isaaclab_tasks.core.velocity.velocity_env_cfg import RoughPhysicsCfg

from go2_recover import mdp
from go2_recover.assets import make_unitree_go2_recovery_cfg

##
# Physics backend presets
##


@configclass
class Go2RecoverPhysicsCfg(RoughPhysicsCfg):
    """Physics presets for Go2 fall recovery with a compact narrow-phase triangle buffer."""

    def __post_init__(self):
        super().__post_init__()
        self.newton_mjwarp.collision_cfg.max_triangle_pairs = 500_000
        self.default = self.newton_mjwarp


##
# Rough recovery terrain configuration
##


RECOVERY_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=10,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=False,
    sub_terrains={
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.4,
            noise_range=(0.01, 0.06),
            noise_step=0.01,
            border_width=0.25,
        ),
        "hf_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.3,
            slope_range=(0.0, 0.25),
            platform_width=2.0,
            border_width=0.25,
        ),
        "hf_pyramid_slope_inv": HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.3,
            slope_range=(0.0, 0.25),
            platform_width=2.0,
            border_width=0.25,
        ),
    },
)
"""Gentle uneven and sloped terrains suited for quadruped fall recovery."""


##
# Scene definition
##


@configclass
class Go2RecoverSceneCfg(InteractiveSceneCfg):
    """Scene with terrain, Unitree Go2 articulation, contact sensor, and sky light."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        terrain_generator=None,
        collision_group=-1,
        physics_material=sim_utils.PhysxRigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )

    robot: ArticulationCfg = MISSING

    # Use [^/]* so Newton matches direct body prims cleanly.
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/[^/]*",
        history_length=3,
        track_air_time=False,
        update_period=0.005,
    )

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


##
# MDP settings
##


@configclass
class Go2RecoverCommandsCfg:
    """Empty command configuration (pure fall recovery requires no velocity commands)."""


@configclass
class Go2RecoverActionsCfg:
    """Joint position actions with 0.5 rad scale around the default standing pose."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=0.5,
        use_default_offset=True,
    )


@configclass
class Go2RecoverObservationsCfg:
    """Asymmetric actor-critic observations for blind proprioceptive fall recovery."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Blind proprioceptive observations with 5-step history for the actor."""

        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2)
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 5
            self.flatten_history_dim = True

    @configclass
    class CriticCfg(ObsGroup):
        """Noise-free privileged observations with 5-step history for the critic."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)
        base_height = ObsTerm(func=mdp.base_height_rel_origin)
        base_pos_xy = ObsTerm(func=mdp.base_pos_xy_rel_origin)
        body_contact_forces = ObsTerm(
            func=mdp.body_contact_forces_norm,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*")},
        )
        feet_contact = ObsTerm(
            func=mdp.feet_contact_state,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 5
            self.flatten_history_dim = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class Go2RecoverEventsCfg:
    """Startup domain randomization, fallen-pose resets, and gentle interval pushes."""

    # -- startup DR
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.5),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.15),
            "num_buckets": 64,
        },
    )

    randomize_link_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.85, 1.15),
            "operation": "scale",
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-2.0, 2.0),
            "operation": "add",
        },
    )

    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {"x": (-0.04, 0.04), "y": (-0.04, 0.04), "z": (-0.02, 0.02)},
        },
    )

    # -- reset
    reset_fallen = EventTerm(
        func=mdp.reset_fallen_robot,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "difficulty": 0.35,
            "forced_mode": None,
        },
    )

    # -- interval
    push_robot: EventTerm | None = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 6.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


@configclass
class Go2RecoverRewardsCfg:
    """Stage-gated recovery rewards and always-active hardware/contact safety penalties."""

    # -- positive stage-gated recovery rewards
    upright_orientation = RewTerm(
        func=mdp.upright_orientation,
        weight=4.0,
    )
    roll_off_back = RewTerm(
        func=mdp.roll_off_back,
        weight=1.0,
        params={"inverted_threshold": 0.3, "max_ang_vel": 2.5},
    )
    base_height_gated = RewTerm(
        func=mdp.base_height_gated,
        weight=2.5,
        params={"target_height": 0.34, "std": 0.10, "upright_threshold": 0.5},
    )
    standing_pose_gated = RewTerm(
        func=mdp.standing_pose_gated,
        weight=1.5,
        params={"std": 0.5, "upright_threshold": 0.5},
    )
    four_feet_contact_gated = RewTerm(
        func=mdp.four_feet_contact_gated,
        weight=2.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "upright_threshold": 0.6,
        },
    )
    base_stillness_gated = RewTerm(
        func=mdp.base_stillness_gated,
        weight=2.0,
        params={
            "lin_std": 0.5,
            "ang_std": 1.0,
            "upright_threshold": 0.85,
            "min_height": 0.28,
            "full_height": 0.32,
        },
    )
    stay_close_to_origin = RewTerm(
        func=mdp.stay_close_to_origin_gated,
        weight=0.4,
        params={"std": 1.0, "upright_threshold": 0.5},
    )

    # -- always-active hardware & environment safety penalties
    joint_power = RewTerm(func=mdp.joint_power_l1, weight=-2.5e-4)
    joint_vel_limit = RewTerm(
        func=mdp.joint_vel_soft_limit, weight=-0.005, params={"limit": 8.0}
    )
    torque_soft_limit = RewTerm(
        func=mdp.applied_torque_soft_limit, weight=-0.025, params={"ratio": 0.75}
    )
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-4)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-8)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.008)
    action_acc_l2 = RewTerm(func=mdp.ActionAccL2, weight=-0.0025)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-2.0)
    base_impact = RewTerm(
        func=mdp.contact_impact_penalty,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"),
            "force_threshold": 60.0,
        },
    )
    limb_impact = RewTerm(
        func=mdp.contact_impact_penalty,
        weight=-0.2,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=".*_hip|.*_thigh|.*_calf"
            ),
            "force_threshold": 60.0,
        },
    )
    feet_impact = RewTerm(
        func=mdp.contact_impact_penalty,
        weight=-0.2,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "force_threshold": 120.0,
        },
    )

    # -- gated undesired body contact & foot stumble penalties (active once upright)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts_gated,
        weight=-3.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names="base|.*_hip|.*_thigh|.*_calf"
            ),
            "threshold": 1.0,
            "upright_threshold": 0.4,
        },
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble_gated,
        weight=-0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "ratio": 4.0,
            "force_threshold": 1.0,
            "upright_threshold": 0.5,
        },
    )
    standing_base_vel_l2 = RewTerm(
        func=mdp.standing_base_vel_l2_gated,
        weight=-0.5,
        params={
            "ang_vel_scale": 0.25,
            "upright_threshold": 0.85,
            "min_height": 0.28,
            "full_height": 0.32,
        },
    )
    standing_joint_vel_l2 = RewTerm(
        func=mdp.standing_joint_vel_l2_gated,
        weight=-0.05,
        params={"upright_threshold": 0.85, "min_height": 0.28, "full_height": 0.32},
    )

    # -- speed pressure: time penalty while not yet upright at standing height (weight=0.0 initially;
    #    set e.g. -1.0 to -1.5 in stage-2 fine-tuning to push faster recovery)
    not_standing = RewTerm(
        func=mdp.not_standing_penalty,
        weight=-0.1,
        params={"upright_threshold": 0.7, "min_height": 0.25, "full_height": 0.32},
    )


@configclass
class Go2RecoverTerminationsCfg:
    """Termination terms: timeout only (fallen states must not terminate the episode)."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    recovered_stable = DoneTerm(
        func=mdp.StableStandingTermination,
        time_out=True,
        params={
            "duration_s": 0.5,
            "max_lin_vel": 0.50,
            "max_ang_vel": 1.00,
            "max_joint_vel": 2.50,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
        },
    )


@configclass
class Go2RecoverCurriculumCfg:
    """Curriculum over initial fallen-pose difficulty."""

    reset_difficulty: CurrTerm | None = CurrTerm(
        func=mdp.RecoveryDifficultyCurriculum,
        params={
            "event_term_name": "reset_fallen",
            "up_threshold": 0.70,
            "down_threshold": 0.40,
            "step_up": 0.03,
            "step_down": 0.015,
        },
    )


##
# Environment configurations
##


GO2_RECOVER_SIM_CFG = SimulationCfg(
    dt=0.005,
    render_interval=4,
    physics=Go2RecoverPhysicsCfg(),
    # Run Python DelayedDCMotor consistently across Newton and PhysX backends.
    use_newton_actuators=False,
)


@configclass
class Go2RecoverFlatEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for Unitree Go2 fall recovery on flat terrain."""

    sim: SimulationCfg = GO2_RECOVER_SIM_CFG
    decimation: int = 4
    episode_length_s: float = 7.0

    scene: Go2RecoverSceneCfg = Go2RecoverSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: Go2RecoverObservationsCfg = Go2RecoverObservationsCfg()
    actions: Go2RecoverActionsCfg = Go2RecoverActionsCfg()
    commands: Go2RecoverCommandsCfg = Go2RecoverCommandsCfg()
    rewards: Go2RecoverRewardsCfg = Go2RecoverRewardsCfg()
    terminations: Go2RecoverTerminationsCfg = Go2RecoverTerminationsCfg()
    events: Go2RecoverEventsCfg = Go2RecoverEventsCfg()
    curriculum: Go2RecoverCurriculumCfg = Go2RecoverCurriculumCfg()

    def __post_init__(self):
        self.scene.robot = make_unitree_go2_recovery_cfg()
        if (
            self.scene.terrain is not None
            and self.scene.terrain.physics_material is not None
        ):
            self.sim.physics_material = self.scene.terrain.physics_material

    def play_mode(self):
        """Evaluation overrides: full difficulty, no observation noise, no random pushes."""
        super().play_mode()
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.reset_fallen.params["difficulty"] = 1.0
        self.curriculum.reset_difficulty = None


@configclass
class Go2RecoverFlatFastEnvCfg(Go2RecoverFlatEnvCfg):
    """Stage-2 fine-tuning config for fast, physically plausible recovery on flat terrain."""

    episode_length_s: float = 3.5

    def __post_init__(self):
        super().__post_init__()
        self.rewards.not_standing.weight = -5.0
        self.rewards.joint_vel_limit.params["limit"] = 12.0
        self.events.reset_fallen.params["difficulty"] = 1.0
        self.curriculum.reset_difficulty = None


@configclass
class Go2RecoverRoughEnvCfg(Go2RecoverFlatEnvCfg):
    """Configuration for Unitree Go2 fall recovery on uneven and sloped terrain."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = RECOVERY_ROUGH_TERRAINS_CFG
        self.scene.terrain.max_init_terrain_level = None

    def play_mode(self):
        """Reduce rough terrain grid size in play mode to save memory."""
        super().play_mode()
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False
