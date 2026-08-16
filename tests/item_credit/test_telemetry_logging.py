"""Regression coverage for nested learner telemetry logging."""

from __future__ import annotations

from pathlib import Path

from env.Domain import PlatformProfitBreakdown
from training.utils.MetricPlotUtils import TrainingMetricArtifactManager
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


def test_training_metrics_csv_from_older_schema_starts_fresh(
    tmp_path: Path,
) -> None:
    """A pre-S4 metrics CSV (no local/wait counts) must not abort training."""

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
    # The next flush rewrites the CSV in the current schema and it reloads.
    from training.utils.MetricPlotUtils import PlatformMetricValues

    manager.record_training_episode(
        episode=1,
        metrics_by_platform={
            "P1": PlatformMetricValues(
                decision_outcome_score=0.5,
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
    assert [(episode, tuple(reports)) for episode, reports in reloaded._training_samples] == [
        (1, ("P1", "ALL"))
    ]
