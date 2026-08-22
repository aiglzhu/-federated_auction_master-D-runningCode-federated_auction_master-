from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from time import sleep

from experiments.flows import EXPERIMENTS, run_all, run_experiment
from experiments.metrics import AlgorithmResult, aggregate_algorithm_result
from experiments.orchestrator import (
    ExperimentOrchestrator,
    PointSummary,
    run_sweep,
)
from experiments.run_suite import main as run_suite_main
from experiments.specs import build_sweep_points
import experiments.utility as utility
from experiments.utility import ProgressReporter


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
    assert "platform_series" in result.points[0].algorithms["localsum"].to_dict()
    for metrics_path in output_dir.rglob("metrics.json"):
        assert "platform_series" not in json.loads(metrics_path.read_text())
    csv_paths = list(output_dir.rglob("platform_timeseries.csv"))
    assert csv_paths
    csv_payload = csv_paths[0].read_text()
    assert "timestamp_s" in csv_payload
    assert "P1" in csv_payload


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

    reporter = ProgressReporter(1, enabled=True)
    with reporter:
        if reporter._rich_progress is not None:
            assert reporter._rich_progress.live.auto_refresh is True
        reporter.advance()
    assert reporter.completed == 1


def test_platform_plot_places_legend_below_title(monkeypatch, tmp_path: Path) -> None:
    class _Axis:
        def plot(self, *args, **kwargs):
            pass

        def set_title(self, title):
            pass

        def set_xlabel(self, label):
            pass

        def grid(self, *args, **kwargs):
            pass

        def get_legend_handles_labels(self):
            return (["handle"], ["P1"])

    class _Axes:
        def __init__(self) -> None:
            self.flat = tuple(_Axis() for _ in range(4))

    class _Figure:
        def __init__(self) -> None:
            self.legend_kwargs = None
            self.suptitle_kwargs = None
            self.tight_rect = None
            self.saved_path = None

        def legend(self, *args, **kwargs):
            self.legend_kwargs = kwargs

        def suptitle(self, *args, **kwargs):
            self.suptitle_kwargs = kwargs

        def tight_layout(self, *, rect):
            self.tight_rect = rect

        def savefig(self, path, *, dpi):
            self.saved_path = (path, dpi)

    class _Pyplot:
        def __init__(self) -> None:
            self.figure = _Figure()
            self.axes = _Axes()

        def subplots(self, rows, columns, **kwargs):
            assert (rows, columns) == (2, 2)
            assert kwargs["figsize"] == (12, 8)
            return self.figure, self.axes

        def close(self, figure):
            assert figure is self.figure

    pyplot = _Pyplot()
    monkeypatch.setattr(utility, "_matplotlib", lambda: pyplot)
    point = build_sweep_points(preset="small", axis="default", master_seed=5)[0]
    result = utility.plot_platform_series(
        aggregate_algorithm_result(_result("localsum", point)),
        tmp_path / "platform.png",
    )

    assert result == tmp_path / "platform.png"
    assert len(pyplot.axes.flat) == 4
    assert pyplot.figure.legend_kwargs["loc"] == "upper center"
    assert pyplot.figure.legend_kwargs["bbox_to_anchor"] == (0.5, 0.94)
    assert pyplot.figure.suptitle_kwargs["y"] == 0.99
    assert pyplot.figure.tight_rect == (0, 0, 1, 0.84)
