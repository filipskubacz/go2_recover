# Copyright (c) 2026, Filip Skubacz
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL v6 PPO runner configurations for Unitree Go2 fall recovery."""

from __future__ import annotations

import os

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


def _mlflow_enabled() -> bool:
    """Return True when MLflow logging is enabled via ``GO2_USE_MLFLOW``."""
    return os.getenv("GO2_USE_MLFLOW", "").strip().lower() in {"1", "true", "yes", "on"}


@configclass
class Go2RecoverFlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Asymmetric actor-critic PPO runner configuration for flat-terrain fall recovery."""

    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 500
    experiment_name = "unitree_go2_recover_flat"
    clip_actions = 5.0
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


    def __post_init__(self):
        self._configure_logger()

    def _configure_logger(self) -> None:
        self.logger = "mlflow" if _mlflow_enabled() else "tensorboard"


@configclass
class Go2RecoverFlatFastPPORunnerCfg(Go2RecoverFlatPPORunnerCfg):
    """Stage-2 PPO runner configuration for fast flat-terrain fall recovery."""

    def __post_init__(self):
        self.experiment_name = "unitree_go2_recover_flat_fast"
        self.max_iterations = 2000
        super().__post_init__()


@configclass
class Go2RecoverRoughPPORunnerCfg(Go2RecoverFlatPPORunnerCfg):
    """Asymmetric actor-critic PPO runner configuration for rough/sloped-terrain fall recovery."""

    def __post_init__(self):
        self.experiment_name = "unitree_go2_recover_rough"
        self.max_iterations = 5000
        super().__post_init__()
