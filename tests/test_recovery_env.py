# Copyright (c) 2026, Filip Skubacz
# SPDX-License-Identifier: BSD-3-Clause

"""Pure-Python / PyTorch unit tests for go2_recover tasks, MDP terms, and configs."""

from __future__ import annotations

import math
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch

from isaaclab.managers import CurriculumTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab_isaacsim.sim.schemas import PhysxArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

import go2_recover.tasks  # noqa: F401
from go2_recover.mdp.curriculums import RecoveryDifficultyCurriculum
from go2_recover.mdp.events import FALL_MODES, reset_fallen_robot
from go2_recover.mdp.observations import base_pos_xy_rel_origin
from go2_recover.mdp.terminiations import StableStandingTermination
from go2_recover.mdp.rewards import (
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
from go2_recover.tasks.go2_recover_env_cfg import (
    Go2RecoverFlatEnvCfg,
    Go2RecoverFlatFastEnvCfg,
    Go2RecoverRoughEnvCfg,
)


class _Proxy:
    """Lightweight stand-in for IsaacLab v3 ProxyArray exposing ``.torch``."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self.torch = tensor


class _MockAsset:
    """Minimal articulation mock for pure-PyTorch MDP unit tests."""

    def __init__(
        self, num_envs: int, num_joints: int = 12, device: str = "cpu"
    ) -> None:
        self.device = torch.device(device)
        default_q = torch.zeros(num_envs, num_joints, device=self.device)
        soft_limits = torch.stack(
            [
                torch.full((num_envs, num_joints), -2.0, device=self.device),
                torch.full((num_envs, num_joints), 2.0, device=self.device),
            ],
            dim=-1,
        )
        self.data = SimpleNamespace(
            projected_gravity_b=_Proxy(
                torch.tensor([[0.0, 0.0, -1.0]] * num_envs, device=self.device)
            ),
            root_pos_w=_Proxy(
                torch.tensor([[0.0, 0.0, 0.34]] * num_envs, device=self.device)
            ),
            root_lin_vel_b=_Proxy(torch.zeros(num_envs, 3, device=self.device)),
            root_ang_vel_b=_Proxy(torch.zeros(num_envs, 3, device=self.device)),
            joint_pos=_Proxy(default_q.clone()),
            default_joint_pos=_Proxy(default_q.clone()),
            joint_vel=_Proxy(torch.zeros(num_envs, num_joints, device=self.device)),
            soft_joint_pos_limits=_Proxy(soft_limits),
            joint_effort_limits=_Proxy(
                torch.full((num_envs, num_joints), 23.7, device=self.device)
            ),
        )
        self.actuators = SimpleNamespace(
            applied_effort=_Proxy(
                torch.zeros(num_envs, num_joints, device=self.device)
            ),
            computed_effort=_Proxy(
                torch.zeros(num_envs, num_joints, device=self.device)
            ),
        )
        self.written_root_pose: torch.Tensor | None = None
        self.written_root_vel: torch.Tensor | None = None
        self.written_joint_pos: torch.Tensor | None = None
        self.written_joint_vel: torch.Tensor | None = None

    def write_root_pose_to_sim_index(
        self, root_pose: torch.Tensor, env_ids: torch.Tensor
    ) -> None:
        self.written_root_pose = root_pose.clone()

    def write_root_velocity_to_sim_index(
        self, root_velocity: torch.Tensor, env_ids: torch.Tensor
    ) -> None:
        self.written_root_vel = root_velocity.clone()

    def write_joint_position_to_sim_index(
        self, position: torch.Tensor, env_ids: torch.Tensor
    ) -> None:
        self.written_joint_pos = position.clone()

    def write_joint_velocity_to_sim_index(
        self, velocity: torch.Tensor, env_ids: torch.Tensor
    ) -> None:
        self.written_joint_vel = velocity.clone()


class _MockContactSensor:
    """Minimal ContactSensor mock exposing ``data.net_forces_w.torch``."""

    def __init__(self, num_envs: int, num_bodies: int = 8, device: str = "cpu") -> None:
        self.data = SimpleNamespace(
            net_forces_w=_Proxy(torch.zeros(num_envs, num_bodies, 3, device=device))
        )


class _MockScene:
    def __init__(
        self,
        asset: _MockAsset,
        contact_sensor: _MockContactSensor,
        env_origins: torch.Tensor,
    ) -> None:
        self._entities = {"robot": asset}
        self.sensors = {"contact_forces": contact_sensor}
        self.env_origins = env_origins

    def __getitem__(self, name: str):
        return self._entities[name]


class _MockEventManager:
    def __init__(self, difficulty: float = 0.5) -> None:
        self._terms = {
            "reset_fallen": SimpleNamespace(
                params={"difficulty": difficulty, "forced_mode": None}
            )
        }

    def get_term_cfg(self, name: str):
        return self._terms[name]


def _make_mock_env(num_envs: int = 4, num_bodies: int = 8, difficulty: float = 0.5):
    device = torch.device("cpu")
    asset = _MockAsset(num_envs=num_envs, device="cpu")
    sensor = _MockContactSensor(num_envs=num_envs, num_bodies=num_bodies, device="cpu")
    origins = torch.zeros(num_envs, 3, device=device)
    scene = _MockScene(asset=asset, contact_sensor=sensor, env_origins=origins)
    event_manager = _MockEventManager(difficulty=difficulty)
    env = SimpleNamespace(
        num_envs=num_envs,
        device=device,
        scene=scene,
        event_manager=event_manager,
    )
    return env, asset, sensor


def _resolved_asset_cfg(num_joints: int = 12) -> SceneEntityCfg:
    cfg = SceneEntityCfg("robot")
    cfg.joint_ids = slice(None)
    return cfg


def _resolved_sensor_cfg(body_ids: list[int]) -> SceneEntityCfg:
    cfg = SceneEntityCfg("contact_forces")
    cfg.body_ids = body_ids
    return cfg


##
# 1. Task registration & environment configuration tests
##


def test_task_registration():
    """All recovery tasks are registered in gymnasium."""
    assert "Isaac-Recovery-Flat-UnitreeGo2" in gym.registry
    assert "Isaac-Recovery-Flat-Fast-UnitreeGo2" in gym.registry
    assert "Isaac-Recovery-Rough-UnitreeGo2" in gym.registry


@pytest.mark.parametrize(
    "cfg_cls", [Go2RecoverFlatEnvCfg, Go2RecoverFlatFastEnvCfg, Go2RecoverRoughEnvCfg]
)
def test_env_cfg_structure_and_safety(cfg_cls):
    """Verify self-collisions, no fallen terminations, and asymmetric actor/critic observations."""
    cfg = cfg_cls()

    # Self-collisions enabled on both PhysX and Newton
    articulation_props = cfg.scene.robot.spawn.articulation_props
    physx_props = [p for p in articulation_props if isinstance(p, PhysxArticulationCfg)]
    newton_props = [
        p for p in articulation_props if isinstance(p, NewtonArticulationCfg)
    ]
    assert len(physx_props) == 1 and physx_props[0].enabled_self_collisions is True
    assert len(newton_props) == 1 and newton_props[0].self_collision_enabled is True

    # No base_contact or bad_orientation terminations (only time_out)
    term_fields = {k: v for k, v in vars(cfg.terminations).items() if v is not None}
    assert "base_contact" not in term_fields
    assert "bad_orientation" not in term_fields
    assert "time_out" in term_fields

    # Asymmetric actor-critic observations
    policy_terms = vars(cfg.observations.policy)
    critic_terms = vars(cfg.observations.critic)
    assert "base_lin_vel" not in policy_terms
    assert "base_pos_xy" not in policy_terms
    for privileged_term in (
        "base_lin_vel",
        "base_height",
        "base_pos_xy",
        "body_contact_forces",
        "feet_contact",
    ):
        assert privileged_term in critic_terms


##
# 2. Reward tests
##


def test_upright_orientation_values():
    """upright_orientation returns 0.0 upside-down, 0.5 on side, and 1.0 upright."""
    env, asset, _ = _make_mock_env(num_envs=3)
    asset.data.projected_gravity_b.torch = torch.tensor(
        [
            [0.0, 0.0, 1.0],  # upside-down -> 0.0
            [1.0, 0.0, 0.0],  # on side -> 0.5
            [0.0, 0.0, -1.0],  # upright -> 1.0
        ]
    )
    rew = upright_orientation(env, asset_cfg=_resolved_asset_cfg())
    assert torch.allclose(rew, torch.tensor([0.0, 0.5, 1.0]), atol=1e-3)


def test_roll_off_back_symmetry_breaking():
    """roll_off_back rewards rolling off the back when inverted and is 0 when upright/on-side."""
    env, asset, _ = _make_mock_env(num_envs=4)
    asset.data.projected_gravity_b.torch = torch.tensor(
        [
            [0.0, 0.0, 1.0],   # dead-flat on back -> prefers +omega_x
            [0.0, -0.3, 0.95], # leaning negative y -> prefers -omega_x
            [0.0, 0.0, 0.0],   # on side (g_z <= 0.3) -> 0.0
            [0.0, 0.0, -1.0],  # upright -> 0.0
        ]
    )
    asset.data.root_ang_vel_b.torch = torch.tensor(
        [
            [1.25, 0.0, 0.0],  # +omega_x -> 0.5
            [-2.5, 0.0, 0.0],  # -omega_x -> 1.0
            [2.0, 0.0, 0.0],   # inactive -> 0.0
            [2.0, 0.0, 0.0],   # inactive -> 0.0
        ]
    )
    rew = roll_off_back(env, inverted_threshold=0.3, max_ang_vel=2.5, asset_cfg=_resolved_asset_cfg())
    assert torch.allclose(rew, torch.tensor([0.5, 1.0, 0.0, 0.0]), atol=1e-5)


def test_gated_rewards_zero_when_fallen_and_positive_when_upright():
    """All gated recovery rewards are 0.0 when upside-down or on side, and > 0 when upright."""
    env, asset, sensor = _make_mock_env(num_envs=3, num_bodies=8)
    # Env 0: upside-down, Env 1: on side, Env 2: upright
    asset.data.projected_gravity_b.torch = torch.tensor(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ]
    )
    asset.data.root_pos_w.torch[:, 2] = 0.34
    asset.data.joint_pos.torch.copy_(asset.data.default_joint_pos.torch)
    asset.data.root_lin_vel_b.torch.zero_()
    asset.data.root_ang_vel_b.torch.zero_()

    # Put all 4 feet (indices 0..3) and 2 undesired bodies (indices 4..5) in contact (> 1 N)
    sensor.data.net_forces_w.torch[:, :6, 2] = 20.0

    asset_cfg = _resolved_asset_cfg()
    feet_cfg = _resolved_sensor_cfg([0, 1, 2, 3])
    body_cfg = _resolved_sensor_cfg([4, 5, 6, 7])

    for rew in (
        base_height_gated(env, asset_cfg=asset_cfg),
        standing_pose_gated(env, asset_cfg=asset_cfg),
        four_feet_contact_gated(env, sensor_cfg=feet_cfg, asset_cfg=asset_cfg),
        base_stillness_gated(env, asset_cfg=asset_cfg),
        stay_close_to_origin_gated(env, asset_cfg=asset_cfg),
        undesired_contacts_gated(env, sensor_cfg=body_cfg, asset_cfg=asset_cfg),
    ):
        assert rew[0].item() == pytest.approx(0.0, abs=1e-6), (
            "Must be 0.0 when upside-down"
        )
        assert rew[1].item() == pytest.approx(0.0, abs=1e-6), "Must be 0.0 when on side"
        assert rew[2].item() > 0.0, "Must be strictly positive when upright"


def test_feet_stumble_and_stay_close_to_origin():
    """feet_stumble triggers on high lateral/vertical force ratio when upright; origin reward decays with XY distance."""
    env, asset, sensor = _make_mock_env(num_envs=4, num_bodies=4)
    env.scene.env_origins[:, :2] = torch.tensor([[1.0, 2.0]] * 4)
    asset_cfg = _resolved_asset_cfg()
    feet_cfg = _resolved_sensor_cfg([0, 1, 2, 3])

    # Env 0: upright at origin, vertical foot load (no stumble)
    # Env 1: upright 1m away, lateral stumble on foot 0 (f_xy=20 > 4*2, f_xy > 1)
    # Env 2: upright 2m away, tiny numerical noise (f_xy=0.1 <= force_threshold=1.0 -> no stumble)
    # Env 3: on side at origin with large lateral foot force -> gated off (0.0)
    asset.data.projected_gravity_b.torch = torch.tensor(
        [
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
        ]
    )
    asset.data.root_pos_w.torch[:, :2] = torch.tensor(
        [
            [1.0, 2.0],
            [2.0, 2.0],
            [3.0, 2.0],
            [1.0, 2.0],
        ]
    )

    sensor.data.net_forces_w.torch[0, 0] = torch.tensor([5.0, 0.0, 40.0])
    sensor.data.net_forces_w.torch[1, 0] = torch.tensor([20.0, 0.0, 2.0])
    sensor.data.net_forces_w.torch[2, 0] = torch.tensor([0.1, 0.0, 0.0])
    sensor.data.net_forces_w.torch[3, 0] = torch.tensor([20.0, 0.0, 2.0])

    stumble = feet_stumble_gated(
        env, sensor_cfg=feet_cfg, ratio=4.0, force_threshold=1.0, asset_cfg=asset_cfg
    )
    assert torch.allclose(stumble, torch.tensor([0.0, 1.0, 0.0, 0.0]), atol=1e-6)

    origin_rew = stay_close_to_origin_gated(env, std=1.0, asset_cfg=asset_cfg)
    assert origin_rew[0].item() == pytest.approx(1.0, abs=1e-6)
    assert origin_rew[1].item() == pytest.approx(math.exp(-1.0), abs=1e-5)
    assert origin_rew[2].item() == pytest.approx(math.exp(-4.0), abs=1e-5)
    assert origin_rew[3].item() == pytest.approx(0.0, abs=1e-6)

    rel_xy = base_pos_xy_rel_origin(env, asset_cfg=asset_cfg)
    assert rel_xy.shape == (4, 2)
    assert torch.allclose(
        rel_xy,
        torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 0.0]]),
        atol=1e-6,
    )

    # not_standing_penalty: 0.0 when upright & tall, 1.0 when on side or too low
    asset.data.root_pos_w.torch[:, 2] = torch.tensor([0.34, 0.34, 0.20, 0.34])
    not_stand = not_standing_penalty(env, asset_cfg=asset_cfg)
    assert torch.allclose(not_stand, torch.tensor([0.0, 0.0, 1.0, 1.0]), atol=1e-6)

    # standing_base_vel_l2_gated & standing_joint_vel_l2_gated: active only when upright & tall
    asset.data.root_lin_vel_b.torch[:] = torch.tensor([1.0, 0.0, 0.0])
    asset.data.root_ang_vel_b.torch[:] = torch.tensor([0.0, 0.0, 2.0])
    asset.data.joint_vel.torch[:] = 2.0
    base_vel_pen = standing_base_vel_l2_gated(env, ang_vel_scale=0.25, asset_cfg=asset_cfg)
    jvel_pen = standing_joint_vel_l2_gated(env, asset_cfg=asset_cfg)
    assert torch.allclose(base_vel_pen, torch.tensor([2.0, 2.0, 0.0, 0.0]), atol=1e-6)
    assert torch.allclose(jvel_pen, torch.tensor([4.0, 4.0, 0.0, 0.0]), atol=1e-6)


def test_safety_penalties_threshold_behavior():
    """Safety penalties are 0.0 below threshold and strictly positive above threshold."""
    env, asset, sensor = _make_mock_env(num_envs=2, num_bodies=4)
    asset_cfg = _resolved_asset_cfg()
    sensor_cfg = _resolved_sensor_cfg([0, 1])

    # joint_power_l1: env 0 zero torque/vel, env 1 nonzero
    asset.actuators.applied_effort.torch[0] = 0.0
    asset.data.joint_vel.torch[0] = 0.0
    asset.actuators.applied_effort.torch[1] = 10.0
    asset.data.joint_vel.torch[1] = 2.0
    power = joint_power_l1(env, asset_cfg=asset_cfg)
    assert power[0].item() == pytest.approx(0.0, abs=1e-6)
    assert power[1].item() == pytest.approx(240.0, abs=1e-5)

    # joint_vel_soft_limit: env 0 below limit (5.0 < 8.0), env 1 above limit (10.0 > 8.0)
    asset.data.joint_vel.torch[0] = 5.0
    asset.data.joint_vel.torch[1] = 10.0
    jvel_pen = joint_vel_soft_limit(env, limit=8.0, asset_cfg=asset_cfg)
    assert jvel_pen[0].item() == pytest.approx(0.0, abs=1e-6)
    assert jvel_pen[1].item() > 0.0

    # contact_impact_penalty: env 0 below 60 N (40 N), env 1 above 60 N (120 N)
    sensor.data.net_forces_w.torch[0, :2, 2] = 40.0
    sensor.data.net_forces_w.torch[1, :2, 2] = 120.0
    impact_pen = contact_impact_penalty(
        env, sensor_cfg=sensor_cfg, force_threshold=60.0
    )
    assert impact_pen[0].item() == pytest.approx(0.0, abs=1e-6)
    assert impact_pen[1].item() == pytest.approx(2.0, abs=1e-5)


##
# 3. Reset event tests
##


@pytest.mark.parametrize("mode", FALL_MODES)
def test_reset_fallen_robot_all_modes(mode: str):
    """All 6 reset modes produce valid normalized XYZW quaternions and non-negative heights."""
    torch.manual_seed(0)
    num_envs = 64
    env, asset, _ = _make_mock_env(num_envs=num_envs)
    env.scene.env_origins[:, 2] = 0.5  # non-zero ground elevation

    env_ids = torch.arange(num_envs)
    reset_fallen_robot(
        env,
        env_ids,
        asset_cfg=SceneEntityCfg("robot"),
        difficulty=1.0,
        forced_mode=mode,
    )

    assert asset.written_root_pose is not None
    assert asset.written_root_vel is not None
    assert asset.written_joint_pos is not None
    assert asset.written_joint_vel is not None

    pos = asset.written_root_pose[:, :3]
    quat = asset.written_root_pose[:, 3:7]  # XYZW in IsaacLab v3.1+

    # Unit-norm quaternions and finite values
    norms = torch.linalg.norm(quat, dim=-1)
    assert torch.all(torch.isfinite(asset.written_root_pose))
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # Non-negative height above local ground origin
    rel_z = pos[:, 2] - env.scene.env_origins[:, 2]
    assert torch.all(rel_z > 0.0)

    # Mode-specific orientation/velocity sanity checks (verifies XYZW ordering and forced_mode)
    # In XYZW, the z-component of the local up vector in world frame is 1 - 2*(qx^2 + qy^2)
    up_z = 1.0 - 2.0 * (quat[:, 0] ** 2 + quat[:, 1] ** 2)
    if mode == "standing":
        assert torch.all(up_z > 0.90)
        assert torch.allclose(rel_z, torch.full_like(rel_z, 0.34), atol=1e-5)
    elif mode == "prone":
        assert torch.all((rel_z >= 0.16 - 1e-5) & (rel_z <= 0.22 + 1e-5))
        assert torch.all(up_z > 0.75)
    elif mode in ("side_left", "side_right"):
        assert torch.all(torch.abs(up_z) < 0.55)
    elif mode == "back":
        assert torch.all(up_z < -0.75)
    elif mode == "falling":
        assert torch.all((rel_z >= 0.40 - 1e-5) & (rel_z <= 0.75 + 1e-5))
        assert float(asset.written_root_vel.abs().max().item()) > 0.0


def test_reset_fallen_robot_difficulty_and_invalid_mode():
    """Verify difficulty controls sampling distribution / falling drop height and invalid mode raises."""
    torch.manual_seed(123)
    env, asset, _ = _make_mock_env(num_envs=256)
    env_ids = torch.arange(256)

    # At difficulty=0.0, back & falling have 0 probability -> no env should be upside-down or moving
    reset_fallen_robot(
        env,
        env_ids,
        asset_cfg=SceneEntityCfg("robot"),
        difficulty=0.0,
        forced_mode=None,
    )
    quat = asset.written_root_pose[:, 3:7]
    up_z = 1.0 - 2.0 * (quat[:, 0] ** 2 + quat[:, 1] ** 2)
    assert torch.all(up_z > -0.60), (
        "difficulty=0.0 must not sample upside-down 'back' poses"
    )
    assert torch.allclose(
        asset.written_root_vel, torch.zeros_like(asset.written_root_vel)
    )

    # At difficulty=1.0, back/falling are sampled -> some envs have non-zero root velocity
    reset_fallen_robot(
        env,
        env_ids,
        asset_cfg=SceneEntityCfg("robot"),
        difficulty=1.0,
        forced_mode=None,
    )
    assert float(asset.written_root_vel.abs().max().item()) > 0.0

    # Invalid forced_mode raises ValueError
    with pytest.raises(ValueError, match="Invalid forced_mode"):
        reset_fallen_robot(
            env,
            env_ids[:4],
            asset_cfg=SceneEntityCfg("robot"),
            forced_mode="nonexistent_mode",
        )


##
# 4. Curriculum tests
##


def test_recovery_difficulty_curriculum():
    """Windowed curriculum averages early successes + late failures, logs success_rate, and clamps to [min, max]."""
    env, asset, _ = _make_mock_env(num_envs=10, difficulty=0.5)
    curr = RecoveryDifficultyCurriculum(
        CurriculumTermCfg(func=RecoveryDifficultyCurriculum), env
    )
    env_ids = torch.arange(10)

    # Partial batch of 5 early successes (100% of subset, but < window_size=10) must NOT jump yet
    asset.data.projected_gravity_b.torch[:5, 2] = -0.95
    asset.data.root_pos_w.torch[:5, 2] = 0.34
    out = curr(env, env_ids[:5], step_up=0.03, step_down=0.015)
    assert math.isclose(out["difficulty"].item(), 0.50, abs_tol=1e-6)
    curr.reset(env_ids[:5])  # partial reset must not clear accumulator

    # Remaining 5 envs time out as failures -> combined window is 5/10 = 50% (in deadband [40%, 70%])
    asset.data.projected_gravity_b.torch[5:, 2] = 0.5
    out = curr(env, env_ids[5:], step_up=0.03, step_down=0.015)
    assert math.isclose(out["difficulty"].item(), 0.50, abs_tol=1e-6)
    assert math.isclose(out["success_rate"].item(), 0.50, abs_tol=1e-6)

    # Full window high success (80% > 70%) -> increase by step_up (0.03)
    asset.data.projected_gravity_b.torch[:, 2] = -0.95
    asset.data.root_pos_w.torch[:, 2] = 0.34
    asset.data.projected_gravity_b.torch[:2, 2] = 0.5  # 2 failures -> 80%
    out = curr(
        env,
        env_ids,
        step_up=0.03,
        step_down=0.015,
        min_difficulty=0.25,
        max_difficulty=1.0,
    )
    assert math.isclose(out["difficulty"].item(), 0.53, abs_tol=1e-6)
    assert math.isclose(out["success_rate"].item(), 0.80, abs_tol=1e-6)
    assert math.isclose(
        env.event_manager.get_term_cfg("reset_fallen").params["difficulty"],
        0.53,
        abs_tol=1e-6,
    )

    # Low success (20% < 40%) -> decrease by step_down (0.015)
    asset.data.projected_gravity_b.torch[:8, 2] = 0.5
    asset.data.projected_gravity_b.torch[8:, 2] = -0.95
    out = curr(
        env,
        env_ids,
        step_up=0.03,
        step_down=0.015,
        min_difficulty=0.25,
        max_difficulty=1.0,
    )
    assert math.isclose(out["difficulty"].item(), 0.515, abs_tol=1e-6)
    assert math.isclose(out["success_rate"].item(), 0.20, abs_tol=1e-6)

    # Clamping at max_difficulty
    env.event_manager.get_term_cfg("reset_fallen").params["difficulty"] = 0.99
    asset.data.projected_gravity_b.torch[:, 2] = -0.95
    out = curr(
        env,
        env_ids,
        step_up=0.03,
        step_down=0.015,
        min_difficulty=0.25,
        max_difficulty=1.0,
    )
    assert math.isclose(out["difficulty"].item(), 1.0, abs_tol=1e-6)

    # Clamping at min_difficulty
    env.event_manager.get_term_cfg("reset_fallen").params["difficulty"] = 0.255
    asset.data.projected_gravity_b.torch[:, 2] = 0.8
    out = curr(
        env,
        env_ids,
        step_up=0.03,
        step_down=0.015,
        min_difficulty=0.25,
        max_difficulty=1.0,
    )
    assert math.isclose(out["difficulty"].item(), 0.25, abs_tol=1e-6)

    # Initial reset passes slice(None) (and common_step_counter=0 should not mutate difficulty)
    env.common_step_counter = 0
    env.event_manager.get_term_cfg("reset_fallen").params["difficulty"] = 0.35
    out = curr(env, slice(None))
    assert math.isclose(out["difficulty"].item(), 0.35, abs_tol=1e-6)
    reset_fallen_robot(env, slice(None), asset_cfg=SceneEntityCfg("robot"), difficulty=0.35)


def test_stable_standing_termination_rms_joint_vel_and_fast_cfg():
    """StableStandingTermination uses RMS joint speed and Fast cfg applies Stage-2 overrides."""
    env, asset, sensor = _make_mock_env(num_envs=2, num_bodies=4)
    env.step_dt = 0.25
    feet_cfg = _resolved_sensor_cfg([0, 1, 2, 3])
    term = StableStandingTermination(
        TerminationTermCfg(func=StableStandingTermination), env
    )

    asset.data.projected_gravity_b.torch[:] = torch.tensor([0.0, 0.0, -1.0])
    asset.data.root_pos_w.torch[:, 2] = 0.34
    sensor.data.net_forces_w.torch[:, :4, 2] = 25.0

    # Env 0: single-joint jitter blip (1.0 rad/s on 1 joint -> RMS ~0.29 < 2.5) -> should pass
    # Env 1: all joints moving at 3.0 rad/s (RMS 3.0 >= 2.5) -> should not pass
    asset.data.joint_vel.torch[0, 0] = 1.0
    asset.data.joint_vel.torch[1, :] = 3.0

    done1 = term(env, duration_s=0.5, sensor_cfg=feet_cfg)
    assert done1.tolist() == [False, False]
    done2 = term(env, duration_s=0.5, sensor_cfg=feet_cfg)
    assert done2.tolist() == [True, False]

    # Stage-2 fast config keeps Stage-1 untouched while overriding speed settings
    base_cfg = Go2RecoverFlatEnvCfg()
    fast_cfg = Go2RecoverFlatFastEnvCfg()
    assert base_cfg.episode_length_s == 7.0
    assert fast_cfg.episode_length_s == 3.5
    assert fast_cfg.rewards.not_standing.weight == -1.5
    assert fast_cfg.rewards.joint_vel_limit.params["limit"] == 12.0
    assert fast_cfg.events.reset_fallen.params["difficulty"] == 1.0
    assert fast_cfg.curriculum.reset_difficulty is None
