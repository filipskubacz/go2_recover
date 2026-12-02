# Copyright (c) 2026, Filip Skubacz
# SPDX-License-Identifier: BSD-3-Clause

"""Record deterministic Unitree Go2 fall-recovery rollouts as animated USD files for Blender.

Usage (from /home/filip/IsaacLab):
    uv run python /home/filip/go2_recover/scripts/record_usd.py \
        --task Isaac-Recovery-Flat-UnitreeGo2 \
        --checkpoint /path/to/model.pt \
        --output_dir /home/filip/go2_recover/recordings \
        --headless
"""

from __future__ import annotations

import argparse
import contextlib
from pathlib import Path

import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import (  # noqa: E402
    configure_rsl_rl_env_cfg,
    create_rsl_rl_runner,
    wrap_rsl_rl_env,
)
from isaaclab_rl.entrypoints.common import close_env, set_hydra_args  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli  # noqa: E402

import go2_recover.tasks  # noqa: E402, F401
from go2_recover.utils.usd_recorder import (  # noqa: E402
    UsdRolloutRecorder,
    export_local_robot_usd,
)

DEFAULT_MODES: tuple[str, ...] = ("prone", "side_left", "side_right", "back", "falling")


def _as_torch(tensor_or_proxy) -> torch.Tensor:
    """Return a ``torch.Tensor`` from either a raw tensor or an IsaacLab v3 ``ProxyArray``."""
    return (
        tensor_or_proxy.torch if hasattr(tensor_or_proxy, "torch") else tensor_or_proxy
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record Unitree Go2 fall-recovery rollouts to animated USD for Blender."
    )
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Recovery-Flat-UnitreeGo2",
        help="Registered Gym task ID.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to RSL-RL v6 checkpoint (.pt).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="recordings",
        help="Directory where go2_asset.usdc and <mode>.usda files will be saved.",
    )
    parser.add_argument(
        "--num_envs",
        type=int,
        default=1,
        help="Number of parallel environments (env_index is recorded).",
    )
    parser.add_argument(
        "--env_index",
        type=int,
        default=0,
        help="Index of the environment to record.",
    )
    parser.add_argument(
        "--episode_s",
        type=float,
        default=7.0,
        help="Rollout duration per mode in seconds.",
    )
    parser.add_argument(
        "--modes",
        type=str,
        nargs="+",
        default=None,
        help="Modes to record (defaults to all 5 fallen modes).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    add_launcher_args(parser)
    args, remaining_args = setup_preset_cli(parser)
    set_hydra_args(remaining_args)
    return args


def _maybe_export_terrain(recorder: UsdRolloutRecorder, unwrapped) -> None:
    """Export static terrain mesh from the simulation USD stage (skipping flat planes)."""
    terrain = getattr(unwrapped.scene, "terrain", None)
    if terrain is None or getattr(terrain.cfg, "terrain_type", "plane") == "plane":
        return

    from pxr import Usd, UsdGeom

    stage = getattr(unwrapped.sim, "stage", None)
    if stage is None:
        return

    prim_paths = getattr(terrain, "terrain_prim_paths", []) or [terrain.cfg.prim_path]
    for idx, root_path in enumerate(prim_paths):
        root_prim = stage.GetPrimAtPath(root_path)
        if not root_prim.IsValid():
            continue
        for prim in Usd.PrimRange(root_prim):
            if prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(prim)
                points = mesh.GetPointsAttr().Get()
                indices = mesh.GetFaceVertexIndicesAttr().Get()
                counts = mesh.GetFaceVertexCountsAttr().Get()
                if points is None or indices is None or counts is None:
                    continue
                if all(c == 3 for c in counts):
                    tris = [
                        [indices[i], indices[i + 1], indices[i + 2]]
                        for i in range(0, len(indices), 3)
                    ]
                    recorder.add_static_mesh(
                        f"/Terrain_{idx}" if idx > 0 else "/Terrain",
                        points,
                        tris,
                    )
                    break


def _record_mode(
    env,
    policy,
    mode: str,
    episode_s: float,
    output_dir: Path,
    robot_usd_ref: Path,
    env_index: int,
) -> Path:
    """Roll out ``policy`` for ``episode_s`` from ``mode`` and save ``<mode>.usda``."""
    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]

    term_cfg = unwrapped.event_manager.get_term_cfg("reset_fallen")
    term_cfg.params["forced_mode"] = mode
    term_cfg.params["difficulty"] = 1.0

    obs, _ = env.reset()
    step_dt = float(unwrapped.step_dt)
    num_steps = max(1, int(round(episode_s / step_dt)))

    env_origin = _as_torch(unwrapped.scene.env_origins)[env_index].cpu().numpy()
    recorder = UsdRolloutRecorder(
        output_usda=output_dir / f"{mode}.usda",
        robot_usd_ref=robot_usd_ref,
        body_names=list(robot.body_names),
        step_dt=step_dt,
        env_origin=env_origin,
    )
    _maybe_export_terrain(recorder, unwrapped)

    # Record initial fallen state (frame 0)
    recorder.record_step(
        _as_torch(robot.data.body_pos_w)[env_index].cpu().numpy(),
        _as_torch(robot.data.body_quat_w)[env_index].cpu().numpy(),
    )

    for _ in range(num_steps):
        actions = policy(obs)
        obs, _, dones, _ = env.step(actions)
        if hasattr(policy, "reset"):
            policy.reset(dones)

        recorder.record_step(
            _as_torch(robot.data.body_pos_w)[env_index].cpu().numpy(),
            _as_torch(robot.data.body_quat_w)[env_index].cpu().numpy(),
        )

    return recorder.save()


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()

    env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")

    if hasattr(env_cfg, "play_mode"):
        env_cfg.play_mode()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    agent_cfg.seed = args.seed
    env_cfg.episode_length_s = max(
        float(env_cfg.episode_length_s), float(args.episode_s) + 1.0
    )
    if (
        hasattr(env_cfg.observations, "policy")
        and env_cfg.observations.policy is not None
    ):
        env_cfg.observations.policy.enable_corruption = False
    if hasattr(env_cfg.events, "push_robot"):
        env_cfg.events.push_robot = None
    if hasattr(env_cfg, "curriculum") and env_cfg.curriculum is not None:
        if hasattr(env_cfg.curriculum, "reset_difficulty"):
            env_cfg.curriculum.reset_difficulty = None

    robot_usd_ref = export_local_robot_usd(
        env_cfg.scene.robot.spawn.usd_path,
        output_dir / "go2_asset.usdc",
        hide_collisions=True,
    )
    print(f"[record_usd] Exported local robot USD: {robot_usd_ref}")

    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        configure_rsl_rl_env_cfg(env_cfg, agent_cfg, inference=True)
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(lambda: close_env(env))
        env = wrap_rsl_rl_env(env, agent_cfg)

        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None, inference=True)
        runner.load(args.checkpoint, map_location=agent_cfg.device)
        policy = runner.get_inference_policy(device=agent_cfg.device)

        modes = args.modes if args.modes is not None else list(DEFAULT_MODES)
        for mode in modes:
            out_path = _record_mode(
                env=env,
                policy=policy,
                mode=mode,
                episode_s=args.episode_s,
                output_dir=output_dir,
                robot_usd_ref=robot_usd_ref,
                env_index=args.env_index,
            )
            print(f"[record_usd] Saved {mode} animation -> {out_path}")


if __name__ == "__main__":
    main()
