from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from threading import Lock
from time import sleep

import pytest

from experiments.flows import EXPERIMENTS, run_all, run_experiment
from experiments.metrics import (
    AlgorithmResult,
    aggregate_algorithm_result,
    aggregate_algorithm_results,
)
from experiments.orchestrator import (
    ExperimentOrchestrator,
    PointSummary,
    run_sweep,
)
from experiments.run_suite import main as run_suite_main
from experiments.specs import build_sweep_points
import experiments.utility as utility
from experiments.utility import (
    BatchProgressEvent,
    ProgressReporter,
    _format_bpt,
)


def _result(method: str, point) -> AlgorithmResult:
    return AlgorithmResult(
        method=method,
        platform_series={
            "P1": [
                {
                    "timestamp_s": 1,
                    "step_index": 0,
                    "local_profit": 1,
                    "origin_cross_profit": 0,
                    "serving_cross_profit": 0,
                    "total_profit": 1,
                    "matched_orders": 1,
                    "total_orders": 1,
                    "batch_processing_time_s": 0.001,
                }
            ]
        },
        matched_orders=1,
        total_orders=1,
    )


class _Runner:
    def __init__(self) -> None:
        self.prepare_calls: list[str] = []

    def prepare(self, point):
        prepared = object()
        self.prepare_calls.append(point.point_id)
        return prepared

    def run_algorithm(self, method, point, prepared, seed, progress):
        progress(method)
        return _result(method, point)


class _UnavailableRunner(_Runner):
    def run_algorithm(self, method, point, prepared, seed, progress):
        return AlgorithmResult(
            method=method,
            status="unavailable",
            reason="explicit checkpoint is unavailable",
        )


class _LockProbeRunner(_Runner):
    def __init__(self) -> None:
        super().__init__()
        self._lock = Lock()
        self._active = {"flta": 0, "other": 0}
        self.max_active = {"flta": 0, "other": 0}

    def run_algorithm(self, method, point, prepared, seed, progress):
        key = "flta" if method == "flta" else "other"
        with self._lock:
            self._active[key] += 1
            self.max_active[key] = max(
                self.max_active[key], self._active[key]
            )
        sleep(0.02)
        with self._lock:
            self._active[key] -= 1
        return _result(method, point)


def test_named_flows_and_axis_compatibility() -> None:
    assert EXPERIMENTS == (
        "parcel_num",
        "ev_num",
        "capacity",
        "platform_num",
        "serving_range",
        "default",
    )
    runner = _Runner()
    named = run_experiment(
        point_runner=runner,
        experiment="ev_num",
        methods=("localsum",),
        progress_enabled=False,
    )
    compatible = run_experiment(
        point_runner=runner,
        experiment="default",
        axis="capacity",
        methods=("localsum",),
        progress_enabled=False,
    )
    assert len(named.points) == 5
    assert named.axis_name == "ev_num"
    assert len(compatible.points) == 5
    assert compatible.axis_name == "capacity"


def test_formal_cd_rejects_parcel_flow_at_cli_boundary(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        run_suite_main(
            [
                "--preset",
                "formal_cd",
                "--experiment",
                "parcel_num",
                "--output-dir",
                str(tmp_path / "formal"),
                "--dry-run",
            ]
        )


@pytest.mark.parametrize("preset", ("formal_cd", "formal_cainiao"))
def test_formal_all_dry_run_contains_only_supported_flows(
    tmp_path: Path,
    preset: str,
) -> None:
    output_dir = tmp_path / f"{preset}-all"
    assert (
        run_suite_main(
            [
                "--preset",
                preset,
                "--experiment",
                "all",
                "--output-dir",
                str(output_dir),
                "--dry-run",
            ]
        )
        == 0
    )
    payload = json.loads((output_dir / "points.json").read_text())
    assert set(payload["experiments"]) == {
        "default",
        "ev_num",
        "capacity",
        "platform_num",
        "serving_range",
    }


def test_cli_selects_named_experiment_and_keeps_axis_alias(tmp_path: Path) -> None:
    named_dir = tmp_path / "named"
    assert (
        run_suite_main(
            [
                "--experiment",
                "platform_num",
                "--output-dir",
                str(named_dir),
                "--dry-run",
            ]
        )
        == 0
    )
    named_payload = json.loads((named_dir / "points.json").read_text())
    assert named_payload["experiment"] == "platform_num"
    assert [point["platform_num"] for point in named_payload["points"]] == [
        2,
        3,
        4,
    ]


def test_cli_accepts_formal_cd_and_formal_alias(tmp_path: Path) -> None:
    for preset in ("formal_cd", "formal"):
        output_dir = tmp_path / preset
        assert (
            run_suite_main(
                [
                    "--preset",
                    preset,
                    "--experiment",
                    "default",
                    "--output-dir",
                    str(output_dir),
                    "--dry-run",
                ]
            )
            == 0
        )
        payload = json.loads((output_dir / "points.json").read_text())
        assert payload["preset"] == "formal_cd"
        point = payload["points"][0]
        assert point["preset"] == "formal_cd"
        assert point["workload_policy"] == "window_all"
        assert point["parcel_num"] is None
        assert point["ev_num"] == 300
        assert point["ev_total"] == 1_200
        assert point["capacity"] == 30.0
        assert point["platform_num"] == 4
        assert point["serving_range_km"] == 4.0
        assert point["window_start_s"] == 13 * 60 * 60
        assert point["window_end_s"] == 14 * 60 * 60


def test_cli_accepts_formal_cainiao(tmp_path: Path) -> None:
    output_dir = tmp_path / "formal_cainiao"
    assert (
        run_suite_main(
            [
                "--preset",
                "formal_cainiao",
                "--experiment",
                "default",
                "--output-dir",
                str(output_dir),
                "--dry-run",
            ]
        )
        == 0
    )
    payload = json.loads((output_dir / "points.json").read_text())
    assert payload["preset"] == "formal_cainiao"
    point = payload["points"][0]
    assert point["preset"] == "formal_cainiao"
    assert point["workload_policy"] == "window_all"
    assert point["parcel_num"] is None
    assert point["ev_num"] == 100
    assert point["ev_total"] == 400
    assert point["serving_range_km"] == 4.0
    assert point["window_start_s"] == 9 * 60 * 60
    assert point["window_end_s"] == 10 * 60 * 60


@pytest.mark.parametrize("preset", ("formal_cd", "formal", "formal_cainiao"))
@pytest.mark.parametrize("dataset_split", ("train", "validation"))
def test_builtin_formal_cli_rejects_non_test_split_before_artifacts(
    tmp_path: Path,
    preset: str,
    dataset_split: str,
) -> None:
    output_dir = tmp_path / f"{preset}-{dataset_split}"
    with pytest.raises(SystemExit):
        run_suite_main(
            [
                "--preset",
                preset,
                "--experiment",
                "default",
                "--dataset-split",
                dataset_split,
                "--output-dir",
                str(output_dir),
                "--dry-run",
            ]
        )
    assert not output_dir.exists()


def test_run_all_exposes_six_shared_flow_entries() -> None:
    results = run_all(
        point_runner=_Runner(),
        methods=("localsum",),
        progress_enabled=False,
    )

    assert tuple(results) == EXPERIMENTS
    assert tuple(result.axis_name for result in results.values()) == EXPERIMENTS


def test_multi_seed_writes_raw_csv_and_cross_seed_aggregate(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "study"
    result = run_sweep(
        point_runner=_Runner(),
        axis="default",
        methods=("localsum",),
        master_seeds=(11, 13),
        output_dir=output_dir,
        progress_enabled=False,
    )

    assert result.master_seeds == (11, 13)
    for seed in result.master_seeds:
        raw_dir = output_dir / "raw" / f"seed-{seed}"
        assert (raw_dir / "metrics.csv").exists()
        assert (raw_dir / "summary.json").exists()
    assert (output_dir / "metrics.csv").exists()
    assert (output_dir / "summary.json").exists()
    payload = json.loads((output_dir / "summary.json").read_text())
    assert payload["master_seeds"] == [11, 13]
    assert payload["points"][0]["algorithms"]["localsum"]["metadata"][
        "seed_count"
    ] == 2
    compact_algorithm = payload["points"][0]["algorithms"]["localsum"]
    assert "platform_series" not in compact_algorithm
    assert compact_algorithm["metadata"]["confidence_intervals"][
        "overall_profit"
    ]["lower"] == pytest.approx(compact_algorithm["overall_profit"])
    assert "platform_series" in result.points[0].algorithms["localsum"].to_dict()
    for metrics_path in output_dir.rglob("metrics.json"):
        assert "platform_series" not in json.loads(metrics_path.read_text())
    csv_paths = list(output_dir.rglob("platform_timeseries.csv"))
    assert csv_paths
    csv_payload = csv_paths[0].read_text()
    assert "timestamp_s" in csv_payload
    assert "P1" in csv_payload
    raw_pngs = list((output_dir / "raw").rglob("*.png"))
    assert len(raw_pngs) == 12
    assert {path.name for path in raw_pngs} == {
        "platform_total_profit.png",
        "platform_local_profit.png",
        "platform_origin_cross_profit.png",
        "platform_serving_cross_profit.png",
        "platform_origin_op.png",
        "platform_profit_rates.png",
    }
    aggregate_pngs = list((output_dir / "aggregate").rglob("*.png"))
    assert len(aggregate_pngs) == 6
    assert {path.name for path in aggregate_pngs} == {
        "platform_total_profit.png",
        "platform_local_profit.png",
        "platform_origin_cross_profit.png",
        "platform_serving_cross_profit.png",
        "platform_origin_op.png",
        "platform_profit_rates.png",
    }
    assert not list(output_dir.glob("comparison_*.png"))
    artifact_keys = set(result.points[0].artifacts["localsum"])
    assert artifact_keys == {
        "metrics_json",
        "platform_timeseries_csv",
        "profit_timeseries_csv",
        "platform_total_profit_png",
        "platform_local_profit_png",
        "platform_origin_cross_profit_png",
        "platform_serving_cross_profit_png",
        "platform_origin_op_png",
        "platform_profit_rates_png",
    }


def test_nondefault_output_has_three_comparison_pngs_only(tmp_path: Path) -> None:
    output_dir = tmp_path / "capacity"
    result = run_sweep(
        point_runner=_Runner(),
        axis="capacity",
        methods=("localsum",),
        output_dir=output_dir,
        progress_enabled=False,
    )

    comparison_pngs = list(output_dir.glob("*.png"))
    assert len(comparison_pngs) == 3
    assert {path.name for path in comparison_pngs} == {
        "overall_profit_vs_capacity.png",
        "answer_rate_vs_capacity.png",
        "batch_processing_time_vs_capacity.png",
    }
    assert not list((output_dir / "raw").rglob("*.png"))
    assert not list((output_dir / "aggregate").rglob("*.png"))
    assert set(result.points[0].artifacts["localsum"]) == {
        "metrics_json",
        "platform_timeseries_csv",
    }


def test_only_flta_algorithm_calls_are_serialized() -> None:
    runner = _LockProbeRunner()
    points = build_sweep_points(preset="small", axis="capacity", master_seed=7)
    result = ExperimentOrchestrator(
        point_runner=runner,
        methods=("localsum", "flta"),
        max_workers=2,
        progress_enabled=False,
    ).run(points)

    assert result.effective_max_workers == 2
    assert runner.max_active["flta"] == 1
    assert runner.max_active["other"] >= 2


def test_point_summary_and_rich_reporter_have_runtime_safe_defaults() -> None:
    point = build_sweep_points(preset="small", axis="default", master_seed=5)[0]
    summary = PointSummary(point=point, algorithms={})
    assert summary.artifacts == {}

    batch = BatchProgressEvent(
        simulated_time_s=30,
        batch_number=1,
        max_batches=10,
        percentage=10.0,
        matched=1,
        expired=0,
        total=2,
        local_waiting=1,
        cross_pool=0,
        cumulative_failed_cross_attempts=0,
        op=3.0,
        ar=0.5,
        bpt_by_platform={"P1": 0.001},
        wall_runtime_s=0.1,
        point_id="small-default-default",
        method="localsum",
    )
    assert _format_bpt({"P2": 0.002, "P1": 0.001}) == (
        "P1=1.0ms, P2=2.0ms (mean=1.5ms)"
    )
    reporter = ProgressReporter(1, enabled=True)
    with reporter:
        reporter.emit_batch(batch)
        assert len(reporter.batch_events) == 1
        assert reporter.batch_events[0].percentage == 10.0
        if reporter._rich_progress is not None:
            assert reporter._rich_progress.live.auto_refresh is True
            assert reporter._rich_live is not None
        reporter.advance()
    assert reporter.completed == 1

    bounded = ProgressReporter(0, enabled=False)
    for batch_number in range(1, 514):
        bounded.emit_batch(replace(batch, batch_number=batch_number))
    assert len(bounded.batch_events) == 512
    assert bounded.batch_events[0].batch_number == 2


def _multi_platform_result(method: str = "localsum"):
    start = 8 * 60 * 60
    series = {}
    for index in range(1, 5):
        platform_id = f"P{index}"
        series[platform_id] = [
            {
                "timestamp_s": start + (step + 1) * 20,
                "step_index": step,
                "local_profit": float(index + step),
                "origin_cross_profit": float(step),
                "serving_cross_profit": float(index),
                "total_profit": float(index + 2 * step),
                "matched_orders": step,
                "total_orders": 18,
            }
            for step in range(18)
        ]
    return aggregate_algorithm_result(
        AlgorithmResult(
            method=method,
            platform_series=series,
            matched_orders=0,
            total_orders=40,
        )
    )


def _fixed_profit_interval_result():
    start = 8 * 60 * 60
    return aggregate_algorithm_result(
        AlgorithmResult(
            method="flta",
            platform_series={
                "P1": [
                    {
                        "timestamp_s": start + 120,
                        "step_index": 5,
                        "local_profit": 6,
                        "origin_cross_profit": 2,
                        "serving_cross_profit": 2,
                        "total_profit": 10,
                        "matched_success_fare": 10,
                    },
                    {
                        "timestamp_s": start + 240,
                        "step_index": 11,
                        "local_profit": 6,
                        "origin_cross_profit": 2,
                        "serving_cross_profit": 2,
                        "total_profit": 10,
                        "matched_success_fare": 10,
                    },
                ],
                "P2": [
                    {
                        "timestamp_s": start + 120,
                        "step_index": 5,
                        "local_profit": 4,
                        "origin_cross_profit": 1,
                        "serving_cross_profit": 1,
                        "total_profit": 6,
                        "matched_success_fare": 6,
                    },
                    {
                        "timestamp_s": start + 240,
                        "step_index": 11,
                        "local_profit": 5,
                        "origin_cross_profit": 1,
                        "serving_cross_profit": 1,
                        "total_profit": 7,
                        "matched_success_fare": 8,
                    },
                ],
            },
            matched_orders=0,
            total_orders=2,
        )
    )


def test_profit_timeseries_csv_contains_op_origin_op_and_rates(tmp_path) -> None:
    output_path = utility.write_profit_timeseries_csv(
        _fixed_profit_interval_result(),
        tmp_path / "profit_timeseries.csv",
    )

    with output_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_key = {
        (row["platform_id"], int(row["interval_index"])): row
        for row in rows
    }

    first_p1 = by_key[("P1", 0)]
    assert float(first_p1["op"]) == pytest.approx(10.0)
    assert float(first_p1["origin_op"]) == pytest.approx(8.0)
    assert float(first_p1["local_profit_rate"]) == pytest.approx(6 / 10)
    assert float(first_p1["origin_cross_profit_rate"]) == pytest.approx(2 / 10)
    assert float(first_p1["serving_cross_profit_rate"]) == pytest.approx(2 / 10)
    assert float(first_p1["matched_success_fare"]) == pytest.approx(10.0)
    assert float(first_p1["profit_upper_bound"]) == pytest.approx(10.0)

    first_all = by_key[("ALL", 0)]
    assert float(first_all["local_profit"]) == pytest.approx(10.0)
    assert float(first_all["origin_cross_profit"]) == pytest.approx(3.0)
    assert float(first_all["serving_cross_profit"]) == pytest.approx(3.0)
    assert float(first_all["op"]) == pytest.approx(16.0)
    assert float(first_all["origin_op"]) == pytest.approx(13.0)
    assert float(first_all["local_profit_rate"]) == pytest.approx(10 / 16)
    assert float(first_all["origin_cross_profit_rate"]) == pytest.approx(3 / 16)
    assert float(first_all["serving_cross_profit_rate"]) == pytest.approx(3 / 16)
    assert float(first_all["matched_success_fare"]) == pytest.approx(16.0)
    assert float(first_all["profit_upper_bound"]) == pytest.approx(16.0)

    second_p1 = by_key[("P1", 1)]
    assert float(second_p1["op"]) == pytest.approx(0.0)
    assert float(second_p1["origin_op"]) == pytest.approx(0.0)
    assert float(second_p1["local_profit_rate"]) == pytest.approx(0.0)
    assert float(second_p1["origin_cross_profit_rate"]) == pytest.approx(0.0)
    assert float(second_p1["serving_cross_profit_rate"]) == pytest.approx(0.0)
    assert float(second_p1["matched_success_fare"]) == pytest.approx(0.0)
    assert float(second_p1["profit_upper_bound"]) == pytest.approx(0.0)


def test_platform_metrics_csv_contains_platform_and_average_op_ar_bpt(
    tmp_path: Path,
) -> None:
    result = aggregate_algorithm_result(
        AlgorithmResult(
            method="flta",
            platform_series={
                "P1": [
                    {
                        "timestamp_s": 60,
                        "step_index": 2,
                        "total_profit": 10,
                        "matched_orders": 2,
                        "total_orders": 4,
                        "matched_success_fare": 15,
                        "batch_processing_time_s": 0.1,
                    }
                ],
                "P2": [
                    {
                        "timestamp_s": 60,
                        "step_index": 2,
                        "total_profit": 20,
                        "matched_orders": 1,
                        "total_orders": 2,
                        "matched_success_fare": 11,
                        "batch_processing_time_s": 0.3,
                    }
                ],
            },
        )
    )
    output_path = utility.write_platform_metrics_csv(
        result,
        tmp_path / "platform_metrics.csv",
    )

    with output_path.open(encoding="utf-8", newline="") as handle:
        rows = {row["platform_id"]: row for row in csv.DictReader(handle)}

    assert float(rows["P1"]["op"]) == pytest.approx(10.0)
    assert float(rows["P1"]["ar"]) == pytest.approx(0.5)
    assert float(rows["P1"]["bpt"]) == pytest.approx(0.1)
    assert float(rows["P1"]["matched_success_fare"]) == pytest.approx(15.0)
    assert float(rows["P2"]["op"]) == pytest.approx(20.0)
    assert float(rows["AVG"]["op"]) == pytest.approx(15.0)
    assert float(rows["AVG"]["ar"]) == pytest.approx(0.5)
    assert float(rows["AVG"]["bpt"]) == pytest.approx(0.2)
    assert float(rows["AVG"]["matched_success_fare"]) == pytest.approx(13.0)


def test_formal_default_cli_selects_local_sum_and_flta(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def process_run(**kwargs):
        captured.update(kwargs)
        return type("Result", (), {"status": "succeeded", "to_dict": lambda self, **_: {}})()

    monkeypatch.setattr("experiments.run_suite.run_process_experiment", process_run)
    assert (
        run_suite_main(
            [
                "--preset",
                "formal_cd",
                "--experiment",
                "default",
                "--output-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert captured["methods"] == ("localsum", "flta")


def test_profit_timeseries_supports_three_batch_minute_intervals(tmp_path) -> None:
    start = 8 * 60 * 60
    result = aggregate_algorithm_result(
        AlgorithmResult(
            method="flta",
            platform_series={
                "P1": [
                    {
                        "timestamp_s": start + 60,
                        "step_index": 2,
                        "local_profit": 6,
                        "origin_cross_profit": 2,
                        "serving_cross_profit": 2,
                        "total_profit": 10,
                    },
                    {
                        "timestamp_s": start + 120,
                        "step_index": 5,
                        "local_profit": 8,
                        "origin_cross_profit": 3,
                        "serving_cross_profit": 3,
                        "total_profit": 14,
                    },
                ]
            },
        )
    )
    output_path = utility.write_profit_timeseries_csv(
        result,
        tmp_path / "minute-profit-timeseries.csv",
        interval_s=60,
    )
    with output_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    first_p1 = next(
        row
        for row in rows
        if row["platform_id"] == "P1" and row["interval_index"] == "0"
    )
    assert float(first_p1["interval_end_s"]) == pytest.approx(8 * 60 * 60 + 60)
    assert "avg_op" in first_p1


def test_formal_default_artifacts_write_avg_op_plot_and_rows(tmp_path: Path) -> None:
    result = _multi_platform_result()
    artifacts = utility.write_algorithm_artifacts(
        result,
        tmp_path,
        include_platform_plots=True,
        profit_interval_s=60,
    )

    assert "avg_op_timeseries_png" in artifacts
    assert "platform_metrics_csv" in artifacts
    assert (tmp_path / "platform_metrics.csv").exists()
    with (tmp_path / "profit_timeseries.csv").open(
        encoding="utf-8",
        newline="",
    ) as handle:
        rows = list(csv.DictReader(handle))
    average_row = next(
        row
        for row in rows
        if row["platform_id"] == "AVG" and row["interval_index"] == "0"
    )
    assert float(average_row["avg_op"]) == pytest.approx(9.0)


def test_cumulative_matched_orders_must_not_decrease() -> None:
    with pytest.raises(ValueError, match="non-decreasing"):
        AlgorithmResult(
            method="localsum",
            platform_series={
                "P1": [
                    {
                        "timestamp_s": 1,
                        "step_index": 0,
                        "matched_orders": 2,
                        "total_orders": 3,
                    },
                    {
                        "timestamp_s": 2,
                        "step_index": 1,
                        "matched_orders": 1,
                        "total_orders": 3,
                    },
                ]
            },
        )


def test_multi_seed_aggregate_rejects_matched_orders_above_total() -> None:
    def make_result(*, matched_orders=None, total_orders=None):
        return aggregate_algorithm_result(
            AlgorithmResult(
                method="localsum",
                platform_series={
                    "P1": [
                        {
                            "timestamp_s": 1,
                            "step_index": 0,
                            "local_profit": 1,
                            "total_profit": 1,
                            "matched_orders": matched_orders,
                            "total_orders": total_orders,
                        }
                    ]
                },
            )
        )

    with pytest.raises(ValueError, match="cannot exceed"):
        aggregate_algorithm_results(
            [
                make_result(matched_orders=3),
                make_result(total_orders=2),
            ]
        )


def test_multi_seed_aggregate_keeps_available_values_with_unavailable_metadata() -> None:
    available = _multi_platform_result()
    unavailable = aggregate_algorithm_result(
        AlgorithmResult(
            method="localsum",
            status="unavailable",
            reason="checkpoint was not usable",
            metadata={"checkpoint": "missing"},
        )
    )

    aggregate = aggregate_algorithm_results(
        [available, unavailable],
        metadata={"master_seeds": [11, 13]},
    )

    assert aggregate.is_available
    assert aggregate.overall_profit == available.overall_profit
    assert aggregate.metadata["available_seed_count"] == 1
    assert aggregate.metadata["unavailable_seed_count"] == 1
    assert aggregate.metadata["unavailable_results"] == [
        {
            "reason": "checkpoint was not usable",
            "metadata": {"checkpoint": "missing"},
        }
    ]


def test_unavailable_algorithms_do_not_fail_suite_aggregation() -> None:
    result = run_sweep(
        point_runner=_UnavailableRunner(),
        axis="default",
        methods=("flta",),
        master_seeds=(11, 13),
        progress_enabled=False,
    )

    assert result.status == "succeeded"
    assert result.failures == ()
    metrics = result.points[0].algorithms["flta"]
    assert not metrics.is_available
    assert metrics.metadata["aggregate"] == "unavailable"


def test_platform_plots_use_two_minute_profit_and_same_window_average(
    monkeypatch,
    tmp_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as real_pyplot

    captured_figures = []

    class _PyplotProxy:
        def __getattr__(self, name):
            return getattr(real_pyplot, name)

        def close(self, figure):
            captured_figures.append(figure)
            real_pyplot.close(figure)

    monkeypatch.setattr(utility, "_matplotlib", lambda: _PyplotProxy())
    result = _multi_platform_result()
    artifacts = utility.write_algorithm_artifacts(
        result,
        tmp_path / "algorithm",
        include_platform_plots=True,
    )

    pngs = sorted((tmp_path / "algorithm").glob("*.png"))
    assert len(pngs) == 6
    assert set(artifacts) == {
        "metrics_json",
        "platform_timeseries_csv",
        "profit_timeseries_csv",
        "platform_total_profit_png",
        "platform_local_profit_png",
        "platform_origin_cross_profit_png",
        "platform_serving_cross_profit_png",
        "platform_origin_op_png",
        "platform_profit_rates_png",
    }
    profit_figures = [figure for figure in captured_figures if len(figure.axes) == 1]
    assert len(profit_figures) == 5
    rate_figure = next(figure for figure in captured_figures if len(figure.axes) == 3)
    axis = profit_figures[-1].axes[0]
    assert {line.get_label() for line in axis.get_lines()} == {
        "P1",
        "P2",
        "P3",
        "P4",
        "platform mean",
    }
    total_axis = profit_figures[0].axes[0]
    average_line = next(
        line
        for line in total_axis.get_lines()
        if line.get_label() == "platform mean"
    )
    start = 8 * 60 * 60
    assert average_line.get_xdata().tolist() == [
        start + 120,
        start + 240,
        start + 360,
    ]
    assert average_line.get_ydata().tolist() == [12.5, 12.0, 12.0]
    p1_lines = [line for line in total_axis.get_lines() if line.get_label() == "P1"]
    assert len(p1_lines) == 2
    assert any(
        line.get_marker() == "o" and line.get_alpha() == pytest.approx(0.35)
        for line in p1_lines
    )
    formatter = axis.xaxis.get_major_formatter()
    assert formatter(8 * 60 * 60, 0) == "08:00"
    assert axis.get_xlabel() == "time (HH:MM)"
    assert axis.xaxis.get_major_locator()._edge.step == 10 * 60
    long_figure, long_axis = real_pyplot.subplots()
    long_axis.set_xlim(start, start + 24 * 60 * 60)
    utility._set_clock_x_axis(long_axis)
    assert long_axis.xaxis.get_major_locator()._edge.step == 2 * 60 * 60
    real_pyplot.close(long_figure)
    assert axis.get_ylabel() == "profit per 2 min"
    assert len(rate_figure.axes) == 3
    assert {
        line.get_label()
        for line in rate_figure.axes[0].get_lines()
    } == {
        "P1",
        "P2",
        "P3",
        "P4",
        "ALL (federation)",
        "platform mean",
    }
    assert rate_figure.axes[-1].xaxis.get_major_formatter()(start + 120, 0) == "08:02"


def test_sweep_comparison_writes_three_independent_figures(
    monkeypatch,
    tmp_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as real_pyplot

    captured_figures = []

    class _PyplotProxy:
        def __getattr__(self, name):
            return getattr(real_pyplot, name)

        def close(self, figure):
            captured_figures.append(figure)
            real_pyplot.close(figure)

    monkeypatch.setattr(utility, "_matplotlib", lambda: _PyplotProxy())
    points = build_sweep_points(preset="small", axis="capacity", master_seed=5)
    summaries = tuple(
        PointSummary(
            point=point,
            algorithms={
                method: aggregate_algorithm_result(_result(method, point))
                for method in (
                    "localsum",
                    "rl-capa",
                    "mra",
                    "impgta",
                    "fed-ltd",
                    "flta",
                )
            },
        )
        for point in points
    )

    paths = utility.plot_sweep_comparison(
        summaries,
        tmp_path,
        axis_name="capacity",
    )

    assert set(paths) == {
        "overall_profit",
        "answer_rate",
        "batch_processing_time",
    }
    assert len(list(tmp_path.glob("*.png"))) == 3
    utility.plot_sweep_comparison(
        summaries,
        tmp_path / "ev_num",
        axis_name="ev_num",
    )
    assert all(
        figure.axes[0].get_xlabel() == "EVs per platform"
        for figure in captured_figures[-3:]
    )
    assert utility.plot_sweep_comparison(
        summaries,
        tmp_path / "default.png",
        axis_name="default",
    ) == {}


def test_formal_sweep_uses_avg_op_comparison_figure(
    monkeypatch,
    tmp_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as real_pyplot

    class _PyplotProxy:
        def __getattr__(self, name):
            return getattr(real_pyplot, name)

        def close(self, figure):
            real_pyplot.close(figure)

    monkeypatch.setattr(utility, "_matplotlib", lambda: _PyplotProxy())
    points = build_sweep_points(preset="formal_cd", axis="capacity", master_seed=5)
    summaries = tuple(
        PointSummary(
            point=point,
            algorithms={"localsum": aggregate_algorithm_result(_result("localsum", point))},
        )
        for point in points
    )

    paths = utility.plot_sweep_comparison(
        summaries,
        tmp_path,
        axis_name="capacity",
    )

    assert set(paths) == {"avg_op", "answer_rate", "batch_processing_time"}
    assert (tmp_path / "avg_op_vs_capacity.png").exists()


def test_sweep_comparison_draws_ci_only_when_metadata_has_multiple_seeds(
    monkeypatch,
    tmp_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as real_pyplot

    captured_figures = []

    class _PyplotProxy:
        def __getattr__(self, name):
            return getattr(real_pyplot, name)

        def close(self, figure):
            captured_figures.append(figure)
            real_pyplot.close(figure)

    monkeypatch.setattr(utility, "_matplotlib", lambda: _PyplotProxy())
    points = build_sweep_points(preset="small", axis="capacity", master_seed=5)
    summaries = []
    single_summaries = []
    for index, point in enumerate(points):
        seed_results = []
        for seed in (11, 13):
            seed_result = aggregate_algorithm_result(
                AlgorithmResult(
                    method="localsum",
                    platform_series={
                        "P1": [
                            {
                                "timestamp_s": 1,
                                "step_index": 0,
                                "local_profit": float(index + seed),
                                "total_profit": float(index + seed),
                                "matched_orders": 1,
                                "total_orders": 2,
                            }
                        ]
                    },
                    matched_orders=1,
                    total_orders=2,
                )
            )
            seed_results.append(seed_result)
        single_summaries.append(
            PointSummary(point=point, algorithms={"localsum": seed_results[0]})
        )
        aggregate = aggregate_algorithm_results(seed_results)
        summaries.append(
            PointSummary(point=point, algorithms={"localsum": aggregate})
        )

    utility.plot_sweep_comparison(summaries, tmp_path, axis_name="capacity")
    assert any(axis.collections for figure in captured_figures for axis in figure.axes)

    single_result = single_summaries[0].algorithms["localsum"]
    assert "confidence_intervals" not in single_result.metadata
    figure_count = len(captured_figures)
    utility.plot_sweep_comparison(
        single_summaries,
        tmp_path / "single",
        axis_name="capacity",
    )
    assert all(
        not axis.collections
        for figure in captured_figures[figure_count:]
        for axis in figure.axes
    )
