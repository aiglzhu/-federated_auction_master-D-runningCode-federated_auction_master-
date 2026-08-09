from __future__ import annotations

import csv
from hashlib import sha256
from pathlib import Path

import pytest

from training.utils.MetricPlotUtils import (
    ALL_PLATFORM_ID,
    PlatformMetricValues,
    TrainingMetricArtifactManager,
    _rolling_mean_std,
    build_metric_reports,
)


def _metrics(*, offset: float = 0.0) -> dict[str, PlatformMetricValues]:
    return {
        "P1": PlatformMetricValues(
            action_reward=1.0 + offset,
            platform_profit=11.0 + offset,
            decision_count=4,
            release_count=1,
            local_utility_amount=10.0,
            origin_cross_utility_amount=5.0,
            serving_cross_utility_amount=3.0,
            dropoff_operational_utility_amount=2.0,
        ),
        "P2": PlatformMetricValues(
            action_reward=2.0 + offset,
            platform_profit=3.0 + offset,
            decision_count=2,
            release_count=2,
            local_utility_amount=-4.0,
            origin_cross_utility_amount=2.0,
            serving_cross_utility_amount=-1.0,
            dropoff_operational_utility_amount=1.0,
        ),
        "P3": PlatformMetricValues.zero(),
        "P4": PlatformMetricValues.zero(),
    }


def test_metric_values_save_raw_inputs_and_paper_ratio_definitions() -> None:
    value = _metrics()["P1"]

    assert value.to_dict() == {
        "action_reward": 1.0,
        "platform_profit": 11.0,
        "decision_count": 4,
        "release_count": 1,
        "release_action_rate": 0.25,
        "local_utility_amount": 10.0,
        "origin_cross_utility_amount": 5.0,
        "serving_cross_utility_amount": 3.0,
        "dropoff_operational_utility_amount": 2.0,
        "origin_cross_revenue_numerator": 5.0,
        "origin_cross_revenue_denominator": 15.0,
        "origin_cross_revenue_share": 5.0 / 15.0,
        "cross_economy_revenue_numerator": 8.0,
        "cross_economy_revenue_denominator": 20.0,
        "cross_economy_revenue_share": 0.4,
    }
    assert PlatformMetricValues.zero() + value == value


def test_ratios_return_zero_for_zero_decision_or_revenue_denominators() -> None:
    report = build_metric_reports(_metrics())["P3"]

    assert report.release_action_rate == 0.0
    assert report.origin_cross_revenue_share == 0.0
    assert report.cross_economy_revenue_share == 0.0


def test_all_uses_added_ratio_numerators_and_denominators_not_ratio_mean() -> None:
    reports = build_metric_reports(_metrics())
    all_report = reports[ALL_PLATFORM_ID]

    assert all_report.values.decision_count == 6
    assert all_report.values.release_count == 3
    assert all_report.release_action_rate == pytest.approx(0.5)
    assert all_report.origin_cross_revenue_numerator == 7.0
    assert all_report.origin_cross_revenue_denominator == 17.0
    assert all_report.origin_cross_revenue_share == pytest.approx(7.0 / 17.0)
    assert all_report.cross_economy_revenue_numerator == 10.0
    assert all_report.cross_economy_revenue_denominator == 23.0
    assert all_report.cross_economy_revenue_share == pytest.approx(10.0 / 23.0)


def test_manager_writes_stable_training_csv_and_static_pngs(tmp_path: Path) -> None:
    manager = TrainingMetricArtifactManager(output_dir=tmp_path)
    manager.record_training_episode(episode=1, metrics_by_platform=_metrics())
    manager.record_training_episode(
        episode=2,
        metrics_by_platform=_metrics(offset=1.0),
    )
    manager.flush_training(smoothing_window=2)

    rows = _read_csv(tmp_path / "train_episode_metrics.csv")
    assert len(rows) == 10
    assert list(rows[0]) == [
        "episode",
        "platform_id",
        "action_reward",
        "platform_profit",
        "decision_count",
        "release_count",
        "release_action_rate",
        "local_utility_amount",
        "origin_cross_utility_amount",
        "serving_cross_utility_amount",
        "dropoff_operational_utility_amount",
        "origin_cross_revenue_numerator",
        "origin_cross_revenue_denominator",
        "origin_cross_revenue_share",
        "cross_economy_revenue_numerator",
        "cross_economy_revenue_denominator",
        "cross_economy_revenue_share",
    ]
    all_row = next(
        row
        for row in rows
        if row["episode"] == "1" and row["platform_id"] == "ALL"
    )
    assert float(all_row["origin_cross_revenue_share"]) == pytest.approx(
        7.0 / 17.0
    )
    assert float(all_row["cross_economy_revenue_share"]) == pytest.approx(
        10.0 / 23.0
    )
    _assert_nonempty_files(
        tmp_path,
        (
            "train_action_reward_by_episode.png",
            "train_platform_profit_by_episode.png",
            "train_release_action_rate_by_episode.png",
            "train_origin_cross_revenue_share_by_episode.png",
            "train_cross_economy_revenue_share_by_episode.png",
        ),
    )


def test_manager_writes_evaluation_step_csv_and_incremental_cumulative_plots(
    tmp_path: Path,
) -> None:
    manager = TrainingMetricArtifactManager(output_dir=tmp_path)
    manager.record_evaluation_episode(
        after_episode=12,
        steps=(_metrics(), _metrics(offset=1.0)),
        smoothing_window=2,
    )

    stem = "eval_after_episode_000012"
    rows = _read_csv(tmp_path / f"{stem}_step_metrics.csv")
    assert len(rows) == 10
    assert rows[0]["after_episode"] == "12"
    assert {row["step"] for row in rows} == {"0", "1"}
    _assert_nonempty_files(
        tmp_path,
        (
            f"{stem}_action_reward_by_step.png",
            f"{stem}_platform_profit_by_step.png",
            f"{stem}_action_reward_cumulative_by_step.png",
            f"{stem}_platform_profit_cumulative_by_step.png",
            f"{stem}_release_action_rate_by_step.png",
            f"{stem}_origin_cross_revenue_share_by_step.png",
            f"{stem}_cross_economy_revenue_share_by_step.png",
        ),
    )


def test_manager_loads_existing_training_csv_for_checkpoint_resume(
    tmp_path: Path,
) -> None:
    first = TrainingMetricArtifactManager(output_dir=tmp_path)
    first.record_training_episode(episode=1, metrics_by_platform=_metrics())
    first.record_training_episode(
        episode=2,
        metrics_by_platform=_metrics(offset=99.0),
    )
    first.flush_training(smoothing_window=2)

    resumed = TrainingMetricArtifactManager(
        output_dir=tmp_path,
        purge_after_episode=1,
    )
    resumed.record_training_episode(
        episode=2,
        metrics_by_platform=_metrics(offset=1.0),
    )
    resumed.flush_training(smoothing_window=2)

    rows = _read_csv(tmp_path / "train_episode_metrics.csv")
    assert {row["episode"] for row in rows} == {"1", "2"}
    resumed_p2 = next(
        row
        for row in rows
        if row["episode"] == "2" and row["platform_id"] == "P2"
    )
    assert float(resumed_p2["action_reward"]) == 3.0


def test_plot_statistics_and_output_are_reproducible_without_random_noise(
    tmp_path: Path,
) -> None:
    assert _rolling_mean_std([1.0, 4.0, 7.0], 2) == _rolling_mean_std(
        [1.0, 4.0, 7.0],
        2,
    )
    first = TrainingMetricArtifactManager(output_dir=tmp_path / "first")
    second = TrainingMetricArtifactManager(output_dir=tmp_path / "second")
    for manager in (first, second):
        manager.record_training_episode(episode=1, metrics_by_platform=_metrics())
        manager.record_training_episode(
            episode=2,
            metrics_by_platform=_metrics(offset=1.0),
        )
        manager.flush_training(smoothing_window=2)
    first_hash = sha256(
        (tmp_path / "first" / "train_action_reward_by_episode.png").read_bytes()
    ).hexdigest()
    second_hash = sha256(
        (tmp_path / "second" / "train_action_reward_by_episode.png").read_bytes()
    ).hexdigest()

    assert first_hash == second_hash


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def _assert_nonempty_files(directory: Path, names: tuple[str, ...]) -> None:
    for name in names:
        assert (directory / name).is_file()
        assert (directory / name).stat().st_size > 0
