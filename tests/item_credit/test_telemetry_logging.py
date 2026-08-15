"""Regression coverage for nested learner telemetry logging."""

from __future__ import annotations

from pathlib import Path

from env.Domain import PlatformProfitBreakdown
from training.utils.ProgressUtils import TensorBoardMetricLogger


class _FakeSummaryWriter:
    def __init__(self) -> None:
        self.scalars: list[tuple[str, float, int]] = []

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        self.scalars.append((tag, value, step))

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


def test_tensorboard_flattens_nested_wait_prior_telemetry() -> None:
    writer = _FakeSummaryWriter()

    with TensorBoardMetricLogger(
        log_dir=Path("."),
        enabled=True,
        flush_secs=1,
        purge_step=0,
        writer_factory=lambda **_: writer,
    ) as logger:
        logger.log_training_episode(
            episode=3,
            global_steps=7,
            platform_profit_totals={"P1": 0.0},
            platform_profit_breakdowns={"P1": PlatformProfitBreakdown()},
            decision_outcome_score_totals={"P1": 0.0},
            federated_model_version=0,
            telemetry={
                "action_mix": {},
                "ddqn": {
                    "P1": {
                        "epsilon": 0.5,
                        "wait_prior": {
                            "wait_prior_applied_count": 4,
                            "wait_to_local_rate": 0.25,
                        },
                    },
                },
                "federated": {},
                "economic_interval": {},
            },
        )

    assert (
        "train/ddqn/wait_prior/wait_prior_applied_count/P1",
        4.0,
        3,
    ) in writer.scalars
    assert (
        "train/ddqn/wait_prior/wait_to_local_rate/P1",
        0.25,
        3,
    ) in writer.scalars
