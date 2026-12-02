# Copyright (c) 2026, Filip Skubacz
# SPDX-License-Identifier: BSD-3-Clause

"""Unit and integration tests for MLflow logging with Isaac Lab CLI and RSL-RL."""

from __future__ import annotations

import argparse
import pathlib
from dataclasses import dataclass
from types import SimpleNamespace

import mlflow
import torch
from isaaclab.utils import to_dict
from isaaclab_rl.entrypoints.backends.cli_args_rsl_rl import add_rsl_rl_args, update_rsl_rl_cfg
from isaaclab_rl.entrypoints.common import dump_train_configs
from isaaclab_rl.rsl_rl.mlflow_log_writer import MlflowLogWriter
from mlflow.tracking import MlflowClient
from rsl_rl.utils.logger import Logger

from go2_recover.tasks.rsl_rl_cfg import Go2RecoverFlatPPORunnerCfg, Go2RecoverRoughPPORunnerCfg


@dataclass
class _DummyEnvCfg:
    num_envs: int = 4
    device: str = "cpu"
    nested_path: pathlib.Path = pathlib.Path("/tmp/example")


def test_rsl_rl_cfg_logger_env_flag(monkeypatch) -> None:
    monkeypatch.delenv("GO2_USE_MLFLOW", raising=False)
    flat_default = Go2RecoverFlatPPORunnerCfg()
    rough_default = Go2RecoverRoughPPORunnerCfg()
    assert flat_default.logger == "tensorboard"
    assert rough_default.logger == "tensorboard"

    monkeypatch.setenv("GO2_USE_MLFLOW", "1")
    flat_mlflow = Go2RecoverFlatPPORunnerCfg()
    rough_mlflow = Go2RecoverRoughPPORunnerCfg()
    assert flat_mlflow.logger == "mlflow"
    assert rough_mlflow.logger == "mlflow"


def test_isaaclab_cli_logger_mlflow_option(tmp_path: pathlib.Path, monkeypatch) -> None:
    monkeypatch.delenv("GO2_USE_MLFLOW", raising=False)
    parser = argparse.ArgumentParser()
    add_rsl_rl_args(parser)
    args_cli = parser.parse_args(["--logger", "mlflow", "--log_project_name", "custom_mlflow_exp"])
    args_cli.device = "cpu"
    args_cli.seed = 42

    agent_cfg = Go2RecoverFlatPPORunnerCfg()
    updated_cfg = update_rsl_rl_cfg(agent_cfg, args_cli)
    assert updated_cfg.logger == "mlflow"
    assert updated_cfg.mlflow_experiment == "custom_mlflow_exp"

    dump_train_configs(str(tmp_path), _DummyEnvCfg(), updated_cfg)
    assert (tmp_path / "params" / "agent.yaml").is_file()
    assert (tmp_path / "params" / "env.yaml").is_file()


def test_mlflow_log_writer_with_rsl_rl_logger(tmp_path: pathlib.Path, monkeypatch) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)

    cfg = to_dict(Go2RecoverFlatPPORunnerCfg())
    cfg["logger"] = {
        "class_name": "isaaclab_rl.rsl_rl.mlflow_log_writer:MlflowLogWriter",
        "experiment_name": cfg["experiment_name"],
    }
    log_dir = tmp_path / "logs" / "2026-12-01_test_run"
    log_dir.mkdir(parents=True)

    rsl_logger = Logger(
        log_dir=str(log_dir),
        cfg=cfg,
        env_cfg=_DummyEnvCfg(),
        num_envs=4,
        is_distributed=False,
        gpu_world_size=1,
        gpu_global_rank=0,
        device="cpu",
    )
    rsl_logger.init_logging_writer()
    assert isinstance(rsl_logger.writer, MlflowLogWriter)

    active_run = mlflow.active_run()
    assert active_run is not None
    run_id = active_run.info.run_id

    # Scalar logging with both float and torch.Tensor
    rsl_logger.writer.add_scalar("Loss/value", 0.25, global_step=1)
    rsl_logger.writer.add_scalar("Episode/rew_stand", torch.tensor(1.5), global_step=1)

    # Artifact uploads
    ckpt = log_dir / "model_10.pt"
    ckpt.write_text("dummy checkpoint")
    rsl_logger.save_model(str(ckpt), it=10)

    extra_file = log_dir / "notes.txt"
    extra_file.write_text("dummy file")
    rsl_logger.writer.save_file(str(extra_file))

    video = log_dir / "play.mp4"
    video.write_bytes(b"mp4")
    rsl_logger.writer.save_video(video, it=10)

    rsl_logger.stop_logging_writer()
    assert mlflow.active_run() is None

    client = MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.info.run_name == "2026-12-01_test_run"
    assert run.data.metrics["Loss/value"] == 0.25
    assert run.data.metrics["Episode/rew_stand"] == 1.5
    assert run.data.params["experiment_name"] == "unitree_go2_recover_flat"
    assert run.data.params["algorithm.learning_rate"] == "0.001"

    artifacts = {item.path for item in client.list_artifacts(run_id)}
    assert {"config", "checkpoints", "files", "videos"} <= artifacts


def test_mlflow_log_writer_abort_marks_killed(tmp_path: pathlib.Path, monkeypatch) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)

    log_dir = tmp_path / "logs" / "aborted_run"
    log_dir.mkdir(parents=True)

    writer = MlflowLogWriter(log_dir=str(log_dir), experiment_name="abort_test")
    active_run = mlflow.active_run()
    assert active_run is not None
    run_id = active_run.info.run_id

    writer.abort()
    assert mlflow.active_run() is None

    client = MlflowClient(tracking_uri=tracking_uri)
    assert client.get_run(run_id).info.status == "KILLED"
