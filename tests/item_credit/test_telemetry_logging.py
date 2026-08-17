"""Regression coverage for learner telemetry and metric artifact logging."""

from __future__ import annotations

from pathlib import Path

from artifact_schema import PROFIT_REPORT_SCHEMA_VERSION
from env.Domain import PlatformProfitBreakdown
from training.utils.MetricPlotUtils import (
    PlatformMetricValues,
    TrainingMetricArtifactManager,
)
from training.utils.ProgressUtils import TensorBoardMetricLogger
from utility import profit_report_payload


class _FakeSummaryWriter:
    def __init__(self) -> None:
        self.scalars: list[tuple[str, float, int]] = []

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        self.scalars.append((tag, value, step))

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


def test_tensorboard_logs_opportunity_loss_and_wait_streak_telemetry() -> None:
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
            platform_profit_totals={"P1": 1.0},
            platform_profit_breakdowns={
                "P1": PlatformProfitBreakdown(local_utility_amount=1.0)
            },
            rl_opportunity_loss_totals={"P1": -0.15},
            rl_local_cost_totals={"P1": 3.0},
            rl_cross_payment_totals={"P1": 0.0},
            rl_lost_fare_totals={"P1": 0.0},
            fare_endowment_totals={"P1": 15.0},
            origin_reconciliation_errors={"P1": 0.0},
            platform_reconciliation_errors={"P1": 0.0},
            federated_model_version=0,
            telemetry={
                "action_mix": {},
                "ddqn": {
                    "P1": {
                        "epsilon": 0.5,
                        "wait_streak": {
                            "wait_to_local_rate": 0.25,
                        },
                    },
                },
                "federated": {},
                "economic_interval": {},
            },
        )

    tags = {(tag, value, step) for tag, value, step in writer.scalars}
    assert ("train/rl_opportunity_loss/P1", -0.15, 3) in tags
    assert ("train/rl_local_cost/P1", 3.0, 3) in tags
    assert ("train/fare_endowment/P1", 15.0, 3) in tags
    assert ("train/origin_reconciliation_error/P1", 0.0, 3) in tags
    assert (
        "train/ddqn/wait_streak/wait_to_local_rate/P1",
        0.25,
        3,
    ) in tags


def test_training_metrics_csv_from_older_schema_starts_fresh(
    tmp_path: Path,
) -> None:
    """A pre-refactor metrics CSV (no RL loss columns) must not abort training."""

    path = tmp_path / "train_episode_metrics.csv"
    path.write_text(
        "episode,platform_id,decision_outcome_score,platform_profit,"
        "decision_count,release_count,release_action_rate,"
        "local_utility_amount,origin_cross_utility_amount,"
        "serving_cross_utility_amount,dropoff_operational_utility_amount,"
        "origin_cross_revenue_numerator,origin_cross_revenue_denominator,"
        "origin_cross_revenue_share,cross_economy_revenue_numerator,"
        "cross_economy_revenue_denominator,cross_economy_revenue_share\n"
        "0,P1,0.1,0.2,10,3,0.3,1,2,3,4,5,6,0.8,7,8,0.9\n",
        encoding="utf-8",
    )
    manager = TrainingMetricArtifactManager(
        output_dir=tmp_path,
        platform_ids=("P1",),
    )
    # The stale history is dropped instead of crashing the training entry.
    assert manager._training_samples == []
    manager.record_training_episode(
        episode=1,
        metrics_by_platform={
            "P1": PlatformMetricValues(
                rl_opportunity_loss=-0.15,
                rl_local_cost=3.0,
                rl_cross_payment=0.0,
                rl_lost_fare=0.0,
                platform_profit=1.5,
                decision_count=4,
                release_count=1,
                local_count=2,
                wait_count=1,
                local_utility_amount=1.0,
                origin_cross_utility_amount=2.0,
                serving_cross_utility_amount=0.5,
                dropoff_operational_utility_amount=0.0,
            )
        },
    )
    manager.flush_training(smoothing_window=1)
    reloaded = TrainingMetricArtifactManager(
        output_dir=tmp_path,
        platform_ids=("P1",),
    )
    assert [
        (episode, tuple(reports)) for episode, reports in reloaded._training_samples
    ] == [(1, ("P1", "ALL"))]


def test_profit_report_payload_uses_opportunity_loss_schema() -> None:
    payload = profit_report_payload(
        platform_profit_totals={"P1": 1.0},
        platform_profit_breakdowns={
            "P1": PlatformProfitBreakdown(local_utility_amount=1.0)
        },
        rl_opportunity_loss_totals={"P1": -0.15},
        fare_endowment_totals={"P1": 15.0},
    )

    assert payload["profit_report_schema_version"] == 4
    assert PROFIT_REPORT_SCHEMA_VERSION == 4
    assert payload["rl_opportunity_loss_totals"] == {"P1": -0.15}
    assert payload["fare_endowment_totals"] == {"P1": 15.0}
    assert payload["economic_profit_totals"] == {"P1": 1.0}
