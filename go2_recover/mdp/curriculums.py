# Copyright (c) 2026, Filip Skubacz
# SPDX-License-Identifier: BSD-3-Clause

"""Curriculum terms for Go2 fall recovery."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import CurriculumTermCfg, ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class RecoveryDifficultyCurriculum(ManagerTermBase):
    """Windowed curriculum adjusting reset fall difficulty from unbiased episode outcomes.

    Accumulates recovery outcomes across resetting environments until at least ``window_size``
    completed episodes (defaulting to ``env.num_envs``) have been observed. This avoids selection
    bias between early ``StableStandingTermination`` successes and late ``time_out`` failures.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._recovered_count: int = 0
        self._reset_count: int = 0
        self._last_success_rate: float = 0.0

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        # Keep accumulating across per-step partial resets until a full window completes.
        pass

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int] | torch.Tensor | slice | None,
        event_term_name: str = "reset_fallen",
        success_upright_z: float = -0.85,
        min_height: float = 0.26,
        up_threshold: float = 0.70,
        down_threshold: float = 0.40,
        step_up: float = 0.03,
        step_down: float = 0.015,
        min_difficulty: float = 0.25,
        max_difficulty: float = 1.0,
        window_size: int | None = None,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> dict[str, torch.Tensor]:
        event_cfg = env.event_manager.get_term_cfg(event_term_name)
        difficulty = float(event_cfg.params.get("difficulty", min_difficulty))

        if env_ids is None:
            env_ids_t = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        elif isinstance(env_ids, slice):
            env_ids_t = torch.arange(env.num_envs, device=env.device, dtype=torch.long)[
                env_ids
            ]
        elif isinstance(env_ids, torch.Tensor):
            env_ids_t = env_ids.to(device=env.device, dtype=torch.long)
        else:
            env_ids_t = torch.tensor(env_ids, device=env.device, dtype=torch.long)

        if env_ids_t.numel() > 0 and getattr(env, "common_step_counter", 1) > 0:
            asset: Articulation = env.scene[asset_cfg.name]
            g_z = asset.data.projected_gravity_b.torch[env_ids_t, 2]
            rel_z = (
                asset.data.root_pos_w.torch[env_ids_t, 2]
                - env.scene.env_origins[env_ids_t, 2]
            )
            recovered = (g_z < success_upright_z) & (rel_z > min_height)

            self._recovered_count += int(recovered.sum().item())
            self._reset_count += int(env_ids_t.numel())

            target_window = env.num_envs if window_size is None else window_size
            if self._reset_count >= target_window:
                self._last_success_rate = self._recovered_count / self._reset_count
                if self._last_success_rate > up_threshold:
                    difficulty = min(max_difficulty, difficulty + step_up)
                elif self._last_success_rate < down_threshold:
                    difficulty = max(min_difficulty, difficulty - step_down)
                event_cfg.params["difficulty"] = difficulty
                self._recovered_count = 0
                self._reset_count = 0

        return {
            "difficulty": torch.tensor(difficulty, device=env.device),
            "success_rate": torch.tensor(self._last_success_rate, device=env.device),
        }
