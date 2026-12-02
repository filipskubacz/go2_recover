# Copyright (c) 2026, Filip Skubacz
# SPDX-License-Identifier: BSD-3-Clause

"""Gymnasium task registrations for Unitree Go2 fall recovery."""

import gymnasium as gym

from . import go2_recover_env_cfg, rsl_rl_cfg  # noqa: F401

gym.register(
    id="Isaac-Recovery-Flat-UnitreeGo2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_recover_env_cfg:Go2RecoverFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.rsl_rl_cfg:Go2RecoverFlatPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Isaac-Recovery-Flat-Fast-UnitreeGo2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_recover_env_cfg:Go2RecoverFlatFastEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.rsl_rl_cfg:Go2RecoverFlatFastPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Isaac-Recovery-Rough-UnitreeGo2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_recover_env_cfg:Go2RecoverRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.rsl_rl_cfg:Go2RecoverRoughPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
