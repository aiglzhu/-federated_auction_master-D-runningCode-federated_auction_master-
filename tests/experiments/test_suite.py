from __future__ import annotations

import json
from dataclasses import dataclass, replace
from math import ceil
from pathlib import Path

import pytest

from config import (
    DatasetSplit,
    ExperimentConfig,
    PlatformSourceFiles,
    config_for_data_profile,
    synthetic_experiment_config,
)
from experiments.environment_runner import ChengduPointRunner
from experiments.data_profiles import get_formal_data_profile
from experiments.metrics import AlgorithmResult, aggregate_algorithm_result
from experiments.orchestrator import ExperimentOrchestrator
from experiments.run_suite import build_parser
from experiments.run_suite import main as run_suite_main
from experiments.specs import (
    ALGORITHM_METHODS,
    ExperimentPoint,
    build_sweep_points,
    get_preset,
    parcel_totals,
    split_total_evenly,
)


def test_small_axis_values_and_federation_totals() -> None:
    expected = {
        "parcel_num": (100, 200, 300, 400, 500),
        "ev_num": (5, 10, 15, 20, 30),
        "capacity": (10, 20, 30, 40, 50),
        "platform_num": (2, 3, 4),
        "serving_range": (0.5, 1.0, 1.5, 2.0, 2.5),
    }
    for axis, values in expected.items():
        points = build_sweep_points(preset="small", axis=axis, master_seed=11)
        assert tuple(point.axis_value for point in points) == values
        for point in points:
            assert point.window_start_s == 8 * 60 * 60
            assert point.window_end_s == 9 * 60 * 60
            assert point.pickup_total == point.parcel_num
            assert point.dropoff_total == (3 * point.parcel_num + 3) // 7
            assert sum(point.ev_counts_by_platform.values()) == point.ev_num


def test_small_default_uses_four_platforms() -> None:
    point = build_sweep_points(preset="small", axis="default", master_seed=12)[0]
    assert point.parcel_num == 300
    assert point.ev_num == 10
    assert point.platform_num == 4
    assert tuple(point.pickup_counts_by_platform) == ("P1", "P2", "P3", "P4")


def test_formal_cd_axes_default_and_alias_are_canonical() -> None:
    expected = {
        "ev_num": (100, 200, 300, 400, 500),
        "capacity": (10, 20, 30, 40, 50),
        "platform_num": (2, 4, 8, 12, 16),
        "serving_range": (2, 3, 4, 5, 6),
    }
    for axis, values in expected.items():
        points = build_sweep_points(preset="formal_cd", axis=axis, master_seed=12)
        assert tuple(point.axis_value for point in points) == values
        assert all(point.preset == "formal_cd" for point in points)

    canonical = build_sweep_points(
        preset="formal_cd", axis="default", master_seed=12
    )[0]
    alias = build_sweep_points(preset="formal", axis="default", master_seed=12)[0]
    assert canonical.to_dict() == alias.to_dict()


def test_formal_cd_default_is_an_unresolved_window_all_spec() -> None:
    point = build_sweep_points(
        preset="formal_cd", axis="default", master_seed=12
    )[0]

    assert point.workload_policy == "window_all"
    assert point.parcel_num is None
    assert point.window_start_s == 13 * 60 * 60
    assert point.window_end_s == 14 * 60 * 60
    assert point.ev_num == 300
    assert point.ev_total == 300 * point.platform_num


def test_formal_cd_rejects_parcel_flow_and_override() -> None:
    with pytest.raises(ValueError, match="parcel_num"):
        build_sweep_points(preset="formal_cd", axis="parcel_num")
    with pytest.raises(ValueError, match="parcel_num"):
        build_sweep_points(
            preset="formal_cd", axis="default", overrides={"parcel_num": 10}
        )


def test_formal_cainiao_axes_defaults_window_and_deadline() -> None:
    expected = {
        "ev_num": (20, 50, 100, 200, 300),
        "capacity": (20, 30, 50, 80, 100),
        "platform_num": (2, 4, 8, 12, 16),
        "serving_range": (1, 2, 4, 8, 10),
    }
    for axis, values in expected.items():
        points = build_sweep_points(
            preset="formal_cainiao", axis=axis, master_seed=12
        )
        assert tuple(point.axis_value for point in points) == values
        assert all(point.preset == "formal_cainiao" for point in points)

    point = build_sweep_points(
        preset="formal_cainiao", axis="default", master_seed=12
    )[0]
    assert point.workload_policy == "window_all"
    assert point.parcel_num is None
    assert point.ev_num == 100
    assert point.ev_total == 100 * point.platform_num
    assert point.capacity == 50
    assert point.platform_num == 4
    assert point.serving_range_km == 4
    assert point.window_start_s == 9 * 60 * 60
    assert point.window_end_s == 10 * 60 * 60
    assert get_preset("formal_cainiao").pickup_deadline_s == 600


def test_formal_cainiao_rejects_parcel_flow_and_override() -> None:
    with pytest.raises(ValueError, match="parcel_num"):
        build_sweep_points(preset="formal_cainiao", axis="parcel_num")
    with pytest.raises(ValueError, match="parcel_num"):
        build_sweep_points(
            preset="formal_cainiao", axis="default", overrides={"parcel_num": 10}
        )
def test_formal_profiles_are_preset_owned_and_resolve_alias() -> None:
    chengdu = get_formal_data_profile("formal_cd")
    assert get_formal_data_profile("formal") is chengdu
    assert chengdu.profile_id == "chengdu_formal"
    assert chengdu.allowed_split is DatasetSplit.TEST
    assert chengdu.source_groups == (
        "order_20161121",
        "order_20161122",
        "order_20161123",
        "order_20161124",
    )
    assert chengdu.platform_day_source_groups == tuple(
        f"order_201611{day:02d}" for day in range(1, 17)
    )
    assert chengdu.window_start_s == 13 * 60 * 60
    assert chengdu.window_end_s == 14 * 60 * 60
    assert chengdu.pickup_deadline_s == 720
    assert chengdu.station_bounds_inset_ratio == 0.415
    assert chengdu.source_crs == "GCJ-02"
    assert chengdu.coordinate_transform == "gcj02_to_wgs84"
    assert chengdu.road_parser == "legacy-chengdu-v1"

    shanghai = get_formal_data_profile("formal_cainiao")
    assert shanghai.profile_id == "shanghai_cainiao"
    assert shanghai.allowed_split is DatasetSplit.TEST
    assert shanghai.source_groups == (
        "order_20260619",
        "order_20260621",
        "order_20260625",
        "order_20260626",
    )
    assert shanghai.window_start_s == 9 * 60 * 60
    assert shanghai.window_end_s == 10 * 60 * 60
    assert shanghai.pickup_deadline_s == 600
    assert shanghai.station_bounds_inset_ratio == 0.275
    assert shanghai.source_crs == "EPSG:4326"
    assert shanghai.coordinate_transform == "identity"
    assert shanghai.road_parser == "osm-shanghai-v1"


def test_formal_has_no_parcel_quota_axis() -> None:
    config = ExperimentConfig()
    assert tuple(
        len(config.dataset.source_files_for_platform(platform, DatasetSplit.TEST))
        for platform in config.platform_ids
    ) == (3, 3, 2, 2)
    with pytest.raises(ValueError, match="parcel_num"):
        build_sweep_points(
            preset="formal_cd", axis="parcel_num", master_seed=config.master_seed
        )


def test_runner_deadline_is_formal_fixed_and_small_inherits_base(
    tmp_path: Path,
) -> None:
    base = synthetic_experiment_config(output_root=tmp_path / "run")
    base = replace(
        base,
        regions=replace(base.regions, region_count=100),
        stations=replace(base.stations, station_count=100),
        privacy=replace(base.privacy, location_landmark_count=100),
    )
    dataset = base.dataset
    dataset = replace(
        dataset,
        train_source_files=(
            *dataset.train_source_files,
            "synthetic-train-p3",
            "synthetic-train-p4",
        ),
        validation_source_files=(
            *dataset.validation_source_files,
            "synthetic-validation-p3",
            "synthetic-validation-p4",
        ),
        test_source_files=(
            *dataset.test_source_files,
            "synthetic-test-p3",
            "synthetic-test-p4",
        ),
        platform_source_files=(
            *dataset.platform_source_files,
            PlatformSourceFiles(
                platform_id="P3",
                train_source_files=("synthetic-train-p3",),
                validation_source_files=("synthetic-validation-p3",),
                test_source_files=("synthetic-test-p3",),
            ),
            PlatformSourceFiles(
                platform_id="P4",
                train_source_files=("synthetic-train-p4",),
                validation_source_files=("synthetic-validation-p4",),
                test_source_files=("synthetic-test-p4",),
            ),
        ),
    )
    runner = ChengduPointRunner(base_config=replace(base, dataset=dataset))

    for preset in ("formal_cd", "formal"):
        formal_spec = build_sweep_points(
            preset=preset, axis="default", master_seed=12
        )[0]
        formal_point = ExperimentPoint(
            preset=formal_spec.preset,
            axis_name=formal_spec.axis_name,
            axis_value=formal_spec.axis_value,
            seed=formal_spec.seed,
            parcel_num=4,
            ev_num=formal_spec.ev_num,
            platform_num=formal_spec.platform_num,
            capacity=formal_spec.capacity,
            serving_range_km=formal_spec.serving_range_km,
            window_start_s=formal_spec.window_start_s,
            window_end_s=formal_spec.window_end_s,
            pickup_counts_by_platform={
                platform_id: 1
                for platform_id in (
                    "P1",
                    "P2",
                    "P3",
                    "P4",
                )
            },
            dropoff_counts_by_platform={
                platform_id: 0
                for platform_id in (
                    "P1",
                    "P2",
                    "P3",
                    "P4",
                )
            },
            ev_counts_by_platform={
                platform_id: formal_spec.ev_num
                for platform_id in (
                    "P1",
                    "P2",
                    "P3",
                    "P4",
                )
            },
        )
        assert set(formal_point.ev_counts_by_platform.values()) == {
            formal_spec.ev_num
        }
        assert formal_point.ev_total == formal_spec.ev_num * formal_point.platform_num
        formal = runner._config_for_point(formal_point)
        assert formal.parcel.pickup_deadline_min_s == 720
        assert formal.parcel.pickup_deadline_max_s == 720
        assert formal.simulation.end_time_s == formal_point.window_end_s + 720
        assert runner._max_batches(formal) == ceil(
            4320 / formal.simulation.step_size_s
        )

    cainiao = config_for_data_profile("formal_cainiao")
    assert cainiao.dataset.schema_name == "lade_shanghai_parcel_v2"
    assert cainiao.dataset.arrival_window_start_s == 9 * 60 * 60
    assert cainiao.dataset.arrival_window_end_s == 10 * 60 * 60
    assert cainiao.parcel.pickup_deadline_min_s == 600
    assert cainiao.parcel.pickup_deadline_max_s == 600
    assert cainiao.simulation.end_time_s == 10 * 60 * 60 + 600

    small_point = build_sweep_points(
        preset="small", axis="default", master_seed=12
    )[0]
    small = runner._config_for_point(small_point)
    assert (
        small.parcel.pickup_deadline_min_s
        == base.parcel.pickup_deadline_min_s
    )
    assert (
        small.parcel.pickup_deadline_max_s
        == base.parcel.pickup_deadline_max_s
    )
    assert small.simulation.end_time_s == (
        small_point.window_end_s + base.parcel.pickup_deadline_max_s
    )


def test_even_split_and_parcel_ratio_are_deterministic() -> None:
    assert dict(split_total_evenly(10, 3)) == {"P1": 4, "P2": 3, "P3": 3}
    assert parcel_totals(100) == (100, 43)
    assert parcel_totals(500) == (500, 214)


def test_metrics_use_component_sum_for_op_and_explicit_ar_bpt() -> None:
    result = AlgorithmResult(
        method="localsum",
        platform_series={
            "P1": [
                {
                    "timestamp_s": 1,
                    "local_profit": 10,
                    "origin_cross_profit": 2,
                    "serving_cross_profit": 1,
                    "total_profit": 999,
                    "matched_orders": 3,
                    "total_orders": 5,
                    "batch_processing_time_s": 2,
                }
            ],
            "P2": [
                {
                    "timestamp_s": 1,
                    "local_profit": 4,
                    "origin_cross_profit": 1,
                    "serving_cross_profit": 0,
                    "total_profit": -20,
                    "matched_orders": 1,
                    "total_orders": 5,
                    "batch_processing_time_s": 4,
                }
            ],
        },
        matched_orders=4,
        total_orders=10,
        batch_processing_time_s=1.25,
    )
    metrics = aggregate_algorithm_result(result)
    assert metrics.overall_profit == pytest.approx(18)
    assert metrics.avg_op == pytest.approx(9)
    assert metrics.answer_rate == pytest.approx(0.4)
    assert metrics.batch_processing_time_s == pytest.approx(3.0)
    assert metrics.batch_processing_time_sum_ms == pytest.approx(6000)
    assert metrics.batch_processing_time_mean_ms == pytest.approx(3000)
    assert metrics.batch_processing_time_median_ms == pytest.approx(3000)
    assert metrics.batch_processing_time_p95_ms == pytest.approx(3900)
    assert metrics.batch_processing_time_count == 2


@dataclass
class _Breakdown:
    local_utility_amount: float = 2
    origin_cross_utility_amount: float = 3
    serving_cross_utility_amount: float = 1


def test_breakdown_payload_is_normalized_without_mapping_only_assumptions() -> None:
    result = AlgorithmResult.from_payload(
        "mra",
        {"platform_profit_breakdowns": {"P1": _Breakdown()}},
    )
    metrics = aggregate_algorithm_result(result)
    assert metrics.overall_profit == pytest.approx(6)
    assert metrics.platform_series["P1"][0].local_profit == pytest.approx(2)


class _FakeRunner:
    def __init__(self) -> None:
        self.prepare_calls: list[str] = []
        self.algorithm_calls: list[tuple[str, str, int, int]] = []
        self.prepared: dict[str, object] = {}

    def prepare(self, point):
        prepared = object()
        self.prepare_calls.append(point.point_id)
        self.prepared[point.point_id] = prepared
        return prepared

    def run_algorithm(self, method, point, prepared, seed, progress):
        assert prepared is self.prepared[point.point_id]
        self.algorithm_calls.append((method, point.point_id, id(prepared), seed))
        progress("fake")
        series = {
            platform_id: [
                {
                    "timestamp_s": point.window_start_s,
                    "step_index": 0,
                    "local_profit": 1,
                    "origin_cross_profit": 2,
                    "serving_cross_profit": 3,
                    "total_profit": 6,
                    "matched_orders": 1,
                    "total_orders": 2,
                    "batch_processing_time_s": 0.5,
                }
            ]
            for platform_id in point.pickup_counts_by_platform
        }
        return {
            "platform_series": series,
            "matched_orders": point.platform_num,
            "total_orders": point.platform_num * 2,
            "batch_processing_time_s": 0.5,
        }


def test_orchestrator_releases_prepared_point_even_when_algorithm_fails(
    tmp_path: Path,
) -> None:
    points = build_sweep_points(preset="small", axis="default", master_seed=41)
    released: list[object] = []

    class Runner(_FakeRunner):
        def release(self, prepared) -> None:
            released.append(prepared)

        def run_algorithm(self, method, point, prepared, seed, progress):
            raise RuntimeError("algorithm failed")

    runner = Runner()
    orchestrator = ExperimentOrchestrator(
        point_runner=runner,
        methods=("localsum",),
        output_dir=tmp_path,
        progress_enabled=False,
    )
    with pytest.raises(RuntimeError, match="algorithm failed"):
        orchestrator.run(points)
    assert released == [runner.prepared[points[0].point_id]]


def test_orchestrator_prepares_once_and_passes_same_seed_in_method_order(
    tmp_path: Path,
) -> None:
    points = build_sweep_points(preset="small", axis="default", master_seed=41)
    runner = _FakeRunner()
    orchestrator = ExperimentOrchestrator(
        point_runner=runner,
        methods=ALGORITHM_METHODS,
        output_dir=tmp_path,
        max_workers=2,
        progress_enabled=False,
    )
    result = orchestrator.run(points)

    assert result.effective_max_workers == 2
    assert runner.prepare_calls == [points[0].point_id]
    assert [call[0] for call in runner.algorithm_calls] == list(ALGORITHM_METHODS)
    assert {call[2] for call in runner.algorithm_calls} == {
        id(runner.prepared[points[0].point_id])
    }
    assert {call[3] for call in runner.algorithm_calls} == {points[0].seed}
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "metrics.csv").exists()
    for method in ALGORITHM_METHODS:
        method_dir = tmp_path / points[0].point_id / method
        assert (method_dir / "metrics.json").exists()
        csv_path = method_dir / "platform_timeseries.csv"
        assert csv_path.exists()
        assert "batch_processing_time_p95_ms" in csv_path.read_text(encoding="utf-8")
        metrics_payload = json.loads((method_dir / "metrics.json").read_text(encoding="utf-8"))
        assert metrics_payload["seed"] == points[0].seed
        assert metrics_payload["batch_processing_time_mean_ms"] == pytest.approx(500)
        assert (method_dir / "profit_timeseries.csv").exists()
        assert {
            path.name for path in method_dir.glob("*.png")
        } == {
            "platform_total_profit.png",
            "platform_local_profit.png",
            "platform_origin_cross_profit.png",
            "platform_serving_cross_profit.png",
            "platform_origin_op.png",
            "platform_profit_rates.png",
        }
    assert result.points[0].artifacts["localsum"]["metrics_json"].endswith(
        "metrics.json"
    )
    assert set(result.points[0].artifacts["localsum"]) == {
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


def test_cli_dry_run_exposes_point_generation(tmp_path: Path) -> None:
    assert (
        run_suite_main(
            [
                "--preset",
                "small",
                "--axis",
                "ev_num",
                "--output-dir",
                str(tmp_path),
                "--dry-run",
            ]
        )
        == 0
    )
    payload = json.loads((tmp_path / "points.json").read_text(encoding="utf-8"))
    assert [point["ev_num"] for point in payload["points"]] == [5, 10, 15, 20, 30]


def test_cli_parser_accepts_unrestricted_workers_and_rebuild_flag(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--max-workers",
            "7",
            "--flta-max-workers",
            "3",
            "--rebuild-data-pool",
        ]
    )

    assert args.max_workers == 7
    assert args.flta_max_workers == 3
    assert args.rebuild_data_pool is True


def test_cli_parser_rejects_nonpositive_worker_values(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["--output-dir", str(tmp_path), "--max-workers", "0"]
        )
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["--output-dir", str(tmp_path), "--flta-max-workers", "0"]
        )


def test_cli_rejects_flta_workers_above_point_workers(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        run_suite_main(
            [
                "--output-dir",
                str(tmp_path),
                "--max-workers",
                "2",
                "--flta-max-workers",
                "3",
                "--dry-run",
            ]
        )


@pytest.mark.parametrize(
    "preset", ("small", "formal_cd", "formal_cainiao", "formal")
)
def test_cli_rejects_train_for_every_builtin_process_preset(
    tmp_path: Path,
    preset: str,
) -> None:
    with pytest.raises(SystemExit):
        run_suite_main(
            [
                "--preset",
                preset,
                "--output-dir",
                str(tmp_path / preset),
                "--dataset-split",
                "train",
                "--dry-run",
            ]
        )


class _CliResult:
    def __init__(self, status: str = "succeeded") -> None:
        self.status = status

    def to_dict(self, *, include_platform_series: bool = False) -> dict[str, object]:
        return {
            "status": self.status,
            "include_platform_series": include_platform_series,
        }


def test_cli_builtin_routes_to_process_runner_and_passes_runtime_controls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def process_run(**kwargs):
        captured.update(kwargs)
        return _CliResult()

    monkeypatch.setattr("experiments.run_suite.run_process_experiment", process_run)
    monkeypatch.setattr(
        "experiments.run_suite.run_process_all",
        lambda **_kwargs: pytest.fail("single-axis CLI should not run all axes"),
    )

    checkpoint = tmp_path / "flta.pt"
    config = tmp_path / "config.json"
    assert (
        run_suite_main(
            [
                "--preset",
                "small",
                "--experiment",
                "capacity",
                "--methods",
                *ALGORITHM_METHODS,
                "--master-seed",
                "19",
                "--output-dir",
                str(tmp_path / "out"),
                "--max-workers",
                "7",
                "--flta-max-workers",
                "2",
                "--rebuild-data-pool",
                "--checkpoint",
                str(checkpoint),
                "--base-config",
                str(config),
                "--dataset-split",
                "validation",
                "--no-progress",
            ]
        )
        == 0
    )

    assert captured["preset"] == "small"
    assert captured["experiment"] == "capacity"
    assert captured["methods"] == ALGORITHM_METHODS
    assert captured["master_seed"] == 19
    assert captured["max_workers"] == 7
    assert captured["flta_max_workers"] == 2
    assert captured["rebuild_data_pool"] is True
    assert captured["checkpoint_path"] == checkpoint
    assert captured["base_config_path"] == config
    assert captured["dataset_split"].value == "validation"
    assert captured["comparison_dataset_split"].value == "validation"


def test_cli_injected_runner_keeps_legacy_in_process_seam(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    runner = object()
    monkeypatch.setattr("experiments.run_suite._load_runner", lambda _spec: runner)
    monkeypatch.setattr(
        "experiments.run_suite.run_process_experiment",
        lambda **_kwargs: pytest.fail("injected runner must not use processes"),
    )

    def legacy_run(**kwargs):
        captured.update(kwargs)
        assert kwargs["point_runner"] is runner
        return _CliResult()

    monkeypatch.setattr("experiments.run_suite.run_experiment", legacy_run)
    assert (
        run_suite_main(
            [
                "--runner-module",
                "example:runner",
                "--experiment",
                "ev_num",
                "--output-dir",
                str(tmp_path),
                "--max-workers",
                "4",
                "--dataset-split",
                "train",
            ]
        )
        == 0
    )
    assert captured["max_workers"] == 4


def test_cli_builtin_all_routes_to_sequential_process_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def process_all(**kwargs):
        captured.update(kwargs)
        return {"parcel_num": _CliResult()}

    monkeypatch.setattr("experiments.run_suite.run_process_all", process_all)
    monkeypatch.setattr(
        "experiments.run_suite.run_process_experiment",
        lambda **_kwargs: pytest.fail("--experiment all should use run_process_all"),
    )

    assert (
        run_suite_main(
            [
                "--experiment",
                "all",
                "--output-dir",
                str(tmp_path),
                "--max-workers",
                "5",
                "--flta-max-workers",
                "1",
            ]
        )
        == 0
    )
    assert captured["max_workers"] == 5
    assert captured["flta_max_workers"] == 1


def test_cli_returns_nonzero_after_process_point_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "experiments.run_suite.run_process_experiment",
        lambda **_kwargs: _CliResult("failed"),
    )

    assert (
        run_suite_main(
            [
                "--output-dir",
                str(tmp_path),
                "--experiment",
                "default",
                "--methods",
                "localsum",
            ]
        )
        == 1
    )
