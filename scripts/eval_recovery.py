# Copyright (c) 2026, Filip Skubacz
# SPDX-License-Identifier: BSD-3-Clause

"""Deterministic multi-mode fall-recovery evaluation script for Unitree Go2.

Evaluates a trained RSL-RL v6 checkpoint across all five fallen initializations
(``prone``, ``side_left``, ``side_right``, ``back``, ``falling``) at full
difficulty (``difficulty = 1.0``), reporting sustained recovery success rate,
median time to recover, and hardware safety telemetry (peak torque, joint
velocity, mechanical power, and base contact impact force).
"""

from __future__ import annotations

import argparse
import contextlib
import math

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

DEFAULT_MODES: tuple[str, ...] = ("prone", "side_left", "side_right", "back", "falling")


def _as_torch(tensor_or_proxy) -> torch.Tensor:
    """Return a ``torch.Tensor`` from either a raw tensor or an IsaacLab v3 ``ProxyArray``."""
    return (
        tensor_or_proxy.torch if hasattr(tensor_or_proxy, "torch") else tensor_or_proxy
    )


def _relative_base_height(unwrapped, robot) -> torch.Tensor:
    """Compute base height above local ground using height scanner if available, else env origins."""
    base_z = _as_torch(robot.data.root_pos_w)[:, 2]
    origin_z = _as_torch(unwrapped.scene.env_origins)[:, 2]
    sensors = getattr(unwrapped.scene, "sensors", {})
    if "height_scanner" in sensors:
        ray_z = _as_torch(sensors["height_scanner"].data.ray_hits_w)[..., 2]
        finite = torch.isfinite(ray_z)
        safe_z = torch.where(finite, ray_z, origin_z.unsqueeze(-1))
        count = finite.sum(dim=1).clamp(min=1)
        ground_z = torch.where(finite.any(dim=1), safe_z.sum(dim=1) / count, origin_z)
        return base_z - ground_z
    return base_z - origin_z


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a Unitree Go2 fall-recovery policy across fallen modes."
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
        "--num_envs",
        type=int,
        default=64,
        help="Number of parallel evaluation environments.",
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
        default=list(DEFAULT_MODES),
        help="Recovery initialization modes to evaluate.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    add_launcher_args(parser)
    args, remaining_args = setup_preset_cli(parser)
    set_hydra_args(remaining_args)
    return args


def _evaluate_mode(
    env,
    policy,
    mode: str,
    episode_s: float,
    base_body_ids: list[int] | None,
) -> dict[str, float]:
    """Roll out ``policy`` for ``episode_s`` from ``mode`` at full difficulty and collect metrics."""
    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    sensors = getattr(unwrapped.scene, "sensors", {})
    contact_sensor = sensors.get("contact_forces", None)

    term_cfg = unwrapped.event_manager.get_term_cfg("reset_fallen")
    term_cfg.params["forced_mode"] = mode
    term_cfg.params["difficulty"] = 1.0

    obs, _ = env.reset()
    num_envs = unwrapped.num_envs
    device = unwrapped.device
    step_dt = float(unwrapped.step_dt)

    num_steps = max(1, int(round(episode_s / step_dt)))
    tail_steps = max(1, int(round(0.5 / step_dt)))
    tail_start = max(0, num_steps - tail_steps)

    sustained_ok = torch.ones(num_envs, dtype=torch.bool, device=device)
    first_upright_step = torch.full((num_envs,), -1, dtype=torch.long, device=device)
    peak_torque = torch.zeros(num_envs, device=device)
    peak_jvel = torch.zeros(num_envs, device=device)
    peak_power = torch.zeros(num_envs, device=device)
    peak_base_force = torch.zeros(num_envs, device=device)

    for step in range(num_steps):
        actions = policy(obs)
        obs, _, dones, _ = env.step(actions)
        if hasattr(policy, "reset"):
            policy.reset(dones)

        g_z = _as_torch(robot.data.projected_gravity_b)[:, 2]
        rel_h = _relative_base_height(unwrapped, robot)
        lin_vel_norm = torch.linalg.norm(_as_torch(robot.data.root_lin_vel_b), dim=-1)
        ang_vel_norm = torch.linalg.norm(_as_torch(robot.data.root_ang_vel_b), dim=-1)

        # First time upright (g_z < -0.85 and rel_height > 0.26)
        upright_now = (g_z < -0.85) & (rel_h > 0.26)
        newly_upright = (first_upright_step < 0) & upright_now
        first_upright_step = torch.where(
            newly_upright,
            torch.full_like(first_upright_step, step + 1),
            first_upright_step,
        )

        # Sustained recovery criteria over final 0.5 s
        if step >= tail_start:
            step_ok = (
                (g_z < -0.90)
                & (rel_h >= 0.27)
                & (rel_h <= 0.42)
                & (lin_vel_norm < 0.35)
                & (ang_vel_norm < 0.60)
            )
            sustained_ok &= step_ok

        # Hardware safety telemetry
        torques = _as_torch(robot.actuators.applied_effort)
        jvel = _as_torch(robot.data.joint_vel)
        peak_torque = torch.maximum(peak_torque, torques.abs().amax(dim=-1))
        peak_jvel = torch.maximum(peak_jvel, jvel.abs().amax(dim=-1))
        peak_power = torch.maximum(
            peak_power, torch.sum(torch.abs(torques * jvel), dim=-1)
        )

        if contact_sensor is not None and base_body_ids:
            net_forces = _as_torch(contact_sensor.data.net_forces_w)[
                :, base_body_ids, :
            ]
            base_force_norm = torch.linalg.norm(net_forces, dim=-1).amax(dim=-1)
            peak_base_force = torch.maximum(peak_base_force, base_force_norm)

    recovered_mask = first_upright_step >= 0
    if recovered_mask.any():
        median_t = float(
            torch.median(first_upright_step[recovered_mask].float() * step_dt).item()
        )
    else:
        median_t = float("nan")

    return {
        "success_pct": 100.0 * float(sustained_ok.float().mean().item()),
        "median_time_s": median_t,
        "torque_p95": float(torch.quantile(peak_torque, 0.95).item()),
        "torque_max": float(peak_torque.max().item()),
        "jvel_p95": float(torch.quantile(peak_jvel, 0.95).item()),
        "jvel_max": float(peak_jvel.max().item()),
        "power_p95": float(torch.quantile(peak_power, 0.95).item()),
        "power_max": float(peak_power.max().item()),
        "base_force_p95": float(torch.quantile(peak_base_force, 0.95).item()),
        "base_force_max": float(peak_base_force.max().item()),
    }


def _print_summary_table(results: dict[str, dict[str, float]]) -> None:
    header = (
        f"{'Mode':<12} | {'Success %':>9} | {'T_rec (s)':>9} | "
        f"{'Torque p95/max (Nm)':>19} | {'JVel p95/max (r/s)':>18} | "
        f"{'Power p95/max (W)':>17} | {'BaseF p95/max (N)':>17}"
    )
    sep = "-" * len(header)
    print(f"\n{sep}\n{header}\n{sep}")
    for mode, m in results.items():
        t_str = (
            f"{m['median_time_s']:>9.2f}"
            if math.isfinite(m["median_time_s"])
            else f"{'N/A':>9}"
        )
        print(
            f"{mode:<12} | {m['success_pct']:>8.1f}% | {t_str} | "
            f"{m['torque_p95']:>8.1f} / {m['torque_max']:<8.1f} | "
            f"{m['jvel_p95']:>7.1f} / {m['jvel_max']:<8.1f} | "
            f"{m['power_p95']:>7.0f} / {m['power_max']:<7.0f} | "
            f"{m['base_force_p95']:>7.0f} / {m['base_force_max']:<7.0f}"
        )
    if len(results) > 1:
        mean_success = sum(m["success_pct"] for m in results.values()) / len(results)
        valid_t = [
            m["median_time_s"]
            for m in results.values()
            if math.isfinite(m["median_time_s"])
        ]
        mean_t_str = (
            f"{sum(valid_t) / len(valid_t):>9.2f}" if valid_t else f"{'N/A':>9}"
        )
        print(sep)
        print(
            f"{'OVERALL':<12} | {mean_success:>8.1f}% | {mean_t_str} | "
            f"{max(m['torque_p95'] for m in results.values()):>8.1f} / "
            f"{max(m['torque_max'] for m in results.values()):<8.1f} | "
            f"{max(m['jvel_p95'] for m in results.values()):>7.1f} / "
            f"{max(m['jvel_max'] for m in results.values()):<8.1f} | "
            f"{max(m['power_p95'] for m in results.values()):>7.0f} / "
            f"{max(m['power_max'] for m in results.values()):<7.0f} | "
            f"{max(m['base_force_p95'] for m in results.values()):>7.0f} / "
            f"{max(m['base_force_max'] for m in results.values()):<7.0f}"
        )
    print(f"{sep}\n")


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")

    # Deterministic evaluation configuration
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

    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        configure_rsl_rl_env_cfg(env_cfg, agent_cfg, inference=True)
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(lambda: close_env(env))
        env = wrap_rsl_rl_env(env, agent_cfg)

        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None, inference=True)
        runner.load(args.checkpoint, map_location=agent_cfg.device)
        policy = runner.get_inference_policy(device=agent_cfg.device)

        sensors = getattr(env.unwrapped.scene, "sensors", {})
        contact_sensor = sensors.get("contact_forces", None)
        base_body_ids: list[int] | None = None
        if contact_sensor is not None:
            ids, _ = contact_sensor.find_bodies("base")
            base_body_ids = list(ids)

        results: dict[str, dict[str, float]] = {}
        for mode in args.modes:
            results[mode] = _evaluate_mode(
                env, policy, mode, args.episode_s, base_body_ids
            )

        _print_summary_table(results)


if __name__ == "__main__":
    main()
