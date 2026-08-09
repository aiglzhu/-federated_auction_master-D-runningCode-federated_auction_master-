"""Stable checks for the production environment benchmark contract."""

from __future__ import annotations

from dataclasses import dataclass, replace
import builtins
import importlib.util
import json
from pathlib import Path
import sys
from types import MappingProxyType

import pytest


_BENCHMARK_PATH = (
    Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "benchmark_environment.py"
)


def _benchmark_module() -> object:
    assert _BENCHMARK_PATH.is_file(), (
        "the production environment benchmark is missing"
    )
    spec = importlib.util.spec_from_file_location(
        "benchmark_environment",
        _BENCHMARK_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_timing_summary_reports_stable_distribution_fields() -> None:
    benchmark = _benchmark_module()

    summary = benchmark.TimingSummary.from_seconds(
        (0.001, 0.002, 0.003, 0.004),
    )

    assert summary.sample_count == 4
    assert summary.total_ms == pytest.approx(10.0)
    assert summary.mean_ms == pytest.approx(2.5)
    assert summary.median_ms == pytest.approx(2.5)
    assert summary.p95_ms == pytest.approx(3.85)
    assert summary.to_dict() == {
        "sample_count": 4,
        "total_ms": pytest.approx(10.0),
        "mean_ms": pytest.approx(2.5),
        "median_ms": pytest.approx(2.5),
        "p95_ms": pytest.approx(3.85),
    }


def test_benchmark_module_imports_without_unix_resource(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_import = builtins.__import__

    def import_without_resource(
        name: str,
        globals: object = None,
        locals: object = None,
        fromlist: object = (),
        level: int = 0,
    ) -> object:
        if name == "resource":
            raise ModuleNotFoundError("No module named 'resource'")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", import_without_resource)

    benchmark = _benchmark_module()

    assert benchmark.resource is None


def test_process_rss_peak_uses_platform_units_and_reports_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    benchmark = _benchmark_module()

    class ResourceUsage:
        ru_maxrss = 7

    class FakeResource:
        RUSAGE_SELF = object()

        @staticmethod
        def getrusage(_: object) -> ResourceUsage:
            return ResourceUsage()

    monkeypatch.setattr(benchmark, "resource", FakeResource())
    monkeypatch.setattr(benchmark.sys, "platform", "linux")
    assert benchmark._process_rss_peak_bytes() == 7 * 1024

    monkeypatch.setattr(benchmark.sys, "platform", "darwin")
    assert benchmark._process_rss_peak_bytes() == 7

    monkeypatch.setattr(benchmark, "resource", None)
    monkeypatch.setattr(benchmark.sys, "platform", "freebsd")
    with pytest.raises(RuntimeError, match="unavailable"):
        benchmark._process_rss_peak_bytes()


def test_process_rss_peak_uses_windows_peak_working_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    benchmark = _benchmark_module()
    monkeypatch.setattr(benchmark.sys, "platform", "win32")
    monkeypatch.setattr(
        benchmark,
        "_windows_peak_working_set_bytes",
        lambda: 4_096,
    )

    assert benchmark._process_rss_peak_bytes() == 4_096


def test_process_rss_peak_is_a_positive_byte_count() -> None:
    benchmark = _benchmark_module()

    peak_bytes = benchmark._process_rss_peak_bytes()

    assert type(peak_bytes) is int
    assert peak_bytes > 0


@dataclass(frozen=True, slots=True)
class _MemoryLeaf:
    values: tuple[int, ...]


def test_deep_size_counts_nested_dataset_objects_once() -> None:
    benchmark = _benchmark_module()
    small = {"P1": (_MemoryLeaf((1, 2)),)}
    large = {
        **small,
        "P2": (_MemoryLeaf((3, 4, 5, 6)),),
    }

    small_bytes = benchmark.deep_size_bytes(small)
    large_bytes = benchmark.deep_size_bytes(large)

    assert small_bytes > 0
    assert large_bytes > small_bytes
    assert benchmark.deep_size_bytes((small, small)) < 2 * small_bytes + 200


def test_performance_report_contains_every_task25_metric() -> None:
    benchmark = _benchmark_module()
    timing = benchmark.TimingSummary.from_seconds((0.001,))
    report = benchmark.PerformanceReport(
        shortest_path_cache_hits=9,
        shortest_path_cache_misses=1,
        insertion_candidate_peak=3,
        insertion_candidate_limit=4,
        truth_kernel_revalidation_count=4,
        step_wall_time=timing,
        ddqn_update_time=timing,
        federation_serialization_time=timing,
        federation_masking_time=timing,
        dataset_memory_bytes=1_024,
        joint_step_count=2,
        clock_advance_count=2,
        federation_commit_count=1,
        semantic_guards={
            "feasibility": True,
            "privacy": True,
            "barrier": True,
        },
        ddqn_inference_time=timing,
        route_projection_time=timing,
        decision_count=1,
        transition_count=1,
        route_projection_count=1,
        route_projection_stop_count=1,
        insertion_enumeration_count=1,
        insertion_candidate_total=1,
        shortest_distance_query_count=10,
        truth_revalidation_counts={
            "_revalidate_or_replan": 2,
            "_best_option_across_vehicles": 2,
        },
        process_rss_peak_bytes=2_048,
    )

    payload = report.to_dict()

    assert payload["shortest_path_cache"]["hit_rate"] == pytest.approx(0.9)
    assert payload["insertion_candidates"] == {
        "peak": 3,
        "limit": 4,
    }
    assert payload["truth_kernel"] == {
        "revalidation_count": 4,
        "by_method": {
            "_best_option_across_vehicles": 2,
            "_revalidate_or_replan": 2,
        },
    }
    assert set(payload["timings_ms"]) == {
        "step_wall",
        "ddqn_inference",
        "ddqn_update",
        "route_projection",
        "federation_serialization",
        "federation_masking",
    }
    assert payload["dataset_memory"]["deep_size_bytes"] == 1_024
    assert payload["semantic_guards"] == {
        "feasibility": True,
        "privacy": True,
        "barrier": True,
    }
    report.validate_semantics()
    unbounded_exact_report = replace(
        report,
        insertion_candidate_peak=100,
        insertion_candidate_limit=None,
    )
    unbounded_exact_report.validate_semantics()
    assert (
        unbounded_exact_report.to_dict()["insertion_candidates"]["limit"]
        is None
    )
    replace(
        report,
        federation_masking_time=benchmark.TimingSummary.from_seconds(()),
    ).validate_semantics()

    with pytest.raises(RuntimeError, match="ddqn_update_time"):
        replace(
            report,
            ddqn_update_time=benchmark.TimingSummary.from_seconds(()),
        ).validate_semantics()


def test_machine_baseline_comparison_flags_only_regressions() -> None:
    benchmark = _benchmark_module()
    baseline = {
        "shortest_path_cache": {"hit_rate": 0.8},
        "timings_ms": {
            "step_wall": {"p95_ms": 10.0},
            "ddqn_update": {"p95_ms": 5.0},
            "federation_serialization": {"p95_ms": 2.0},
            "federation_masking": {"p95_ms": 1.0},
        },
        "dataset_memory": {"deep_size_bytes": 1_000},
    }
    current = {
        "shortest_path_cache": {"hit_rate": 0.75},
        "timings_ms": {
            "step_wall": {"p95_ms": 16.0},
            "ddqn_update": {"p95_ms": 5.5},
            "federation_serialization": {"p95_ms": 2.1},
            "federation_masking": {"p95_ms": 1.0},
        },
        "dataset_memory": {"deep_size_bytes": 1_600},
    }

    regressions = benchmark.performance_regressions(
        current=current,
        baseline=baseline,
        max_ratio=1.5,
        minimum_cache_hit_rate_ratio=0.9,
    )

    assert regressions == (
        "timings_ms.step_wall.p95_ms",
        "dataset_memory.deep_size_bytes",
    )


def test_benchmark_profiles_are_explicit_and_medium_is_larger() -> None:
    benchmark = _benchmark_module()

    tiny = benchmark.benchmark_profile("tiny-v1")
    medium = benchmark.benchmark_profile("medium-v1")

    assert tiny.to_dict() == {
        "schema_version": 1,
        "name": "tiny-v1",
        "platform_count": 4,
        "pickup_tasks_per_platform": 12,
        "dropoff_tasks_per_platform": 12,
        "vehicles_per_platform": 5,
        "active_regions_per_platform": 5,
        "simulation_duration_s": 15 * 60,
        "step_size_s": 30,
        "training_episodes": 2,
        "evaluation_interval_episodes": 2,
        "checkpoint_interval_episodes": 2,
        "federation_interval_episodes": 2,
    }
    assert medium.to_dict() == {
        "schema_version": 1,
        "name": "medium-v1",
        "platform_count": 4,
        "pickup_tasks_per_platform": 24,
        "dropoff_tasks_per_platform": 24,
        "vehicles_per_platform": 10,
        "active_regions_per_platform": 10,
        "simulation_duration_s": 20 * 60,
        "step_size_s": 30,
        "training_episodes": 4,
        "evaluation_interval_episodes": 4,
        "checkpoint_interval_episodes": 4,
        "federation_interval_episodes": 2,
    }
    assert medium.pickup_tasks_per_platform > tiny.pickup_tasks_per_platform
    assert medium.dropoff_tasks_per_platform > tiny.dropoff_tasks_per_platform
    assert medium.vehicles_per_platform > tiny.vehicles_per_platform
    assert medium.training_episodes > tiny.training_episodes

    with pytest.raises(ValueError, match="unknown benchmark profile"):
        benchmark.benchmark_profile("paper")


def test_profile_config_applies_every_bounded_workload_value(
    tmp_path: Path,
) -> None:
    benchmark = _benchmark_module()
    profile = benchmark.benchmark_profile("medium-v1")

    config = benchmark.profile_config(
        profile=profile,
        output_root=tmp_path,
    )

    assert config.simulation.platform_num == profile.platform_count
    assert (
        config.dataset.pickup_count_per_platform
        == profile.pickup_tasks_per_platform
    )
    assert (
        config.dataset.dropoff_count_per_platform
        == profile.dropoff_tasks_per_platform
    )
    assert (
        config.dataset.active_regions_per_platform
        == profile.active_regions_per_platform
    )
    assert config.ev.vehicles_per_platform == profile.vehicles_per_platform
    assert (
        config.simulation.end_time_s - config.simulation.start_time_s
        == profile.simulation_duration_s
    )
    assert config.simulation.step_size_s == profile.step_size_s
    assert config.training.total_episodes == profile.training_episodes
    assert (
        config.training.evaluation_interval_episodes
        == profile.evaluation_interval_episodes
    )
    assert (
        config.training.checkpoint_interval_episodes
        == profile.checkpoint_interval_episodes
    )
    assert (
        config.federated.round_interval_episodes
        == profile.federation_interval_episodes
    )


def test_extended_report_reconciles_truth_counts_and_runtime_work() -> None:
    benchmark = _benchmark_module()
    timing = benchmark.TimingSummary.from_seconds((0.001, 0.002))
    report = benchmark.PerformanceReport(
        shortest_path_cache_hits=9,
        shortest_path_cache_misses=1,
        insertion_candidate_peak=3,
        insertion_candidate_limit=4,
        truth_kernel_revalidation_count=6,
        step_wall_time=timing,
        ddqn_update_time=timing,
        federation_serialization_time=timing,
        federation_masking_time=timing,
        dataset_memory_bytes=1_024,
        joint_step_count=2,
        clock_advance_count=2,
        federation_commit_count=1,
        semantic_guards={
            "feasibility": True,
            "privacy": True,
            "barrier": True,
        },
        ddqn_inference_time=timing,
        route_projection_time=timing,
        decision_count=8,
        transition_count=6,
        route_projection_count=5,
        route_projection_stop_count=12,
        insertion_enumeration_count=4,
        insertion_candidate_total=7,
        shortest_distance_query_count=10,
        truth_revalidation_counts={
            "_revalidate_or_replan": 2,
            "_best_option_across_vehicles": 4,
        },
        process_rss_peak_bytes=2_048,
        cuda_peak_allocated_bytes=None,
        cuda_peak_reserved_bytes=None,
    )

    payload = report.to_dict()

    assert payload["truth_kernel"] == {
        "revalidation_count": 6,
        "by_method": {
            "_best_option_across_vehicles": 4,
            "_revalidate_or_replan": 2,
        },
    }
    assert payload["work_counts"] == {
        "decisions": 8,
        "transitions": 6,
        "route_projections": 5,
        "route_projection_stops": 12,
        "insertion_enumerations": 4,
        "insertion_candidates_returned": 7,
        "shortest_distance_queries": 10,
    }
    assert set(payload["timings_ms"]) == {
        "step_wall",
        "ddqn_inference",
        "ddqn_update",
        "route_projection",
        "federation_serialization",
        "federation_masking",
    }
    assert payload["memory"]["process_rss_peak_bytes"] == 2_048
    assert payload["memory"]["cuda_peak_allocated_bytes"] is None
    report.validate_semantics()

    with pytest.raises(ValueError, match="truth revalidation counts"):
        replace(
            report,
            truth_kernel_revalidation_count=10,
        )


def test_safe_provenance_and_content_fingerprint_have_bounded_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    benchmark = _benchmark_module()
    monkeypatch.setattr(
        benchmark.platform,
        "system",
        lambda: "TestOS",
    )
    monkeypatch.setattr(
        benchmark.platform,
        "release",
        lambda: "1.0",
    )
    monkeypatch.setattr(
        benchmark.platform,
        "machine",
        lambda: "test-arch",
    )
    monkeypatch.setattr(benchmark.os, "cpu_count", lambda: 8)

    provenance = benchmark.safe_provenance()
    encoded = repr(provenance).lower()

    assert provenance["machine"] == {
        "os_family": "TestOS",
        "os_release": "1.0",
        "architecture": "test-arch",
        "cpu_count": 8,
    }
    assert "hostname" not in encoded
    assert "username" not in encoded
    assert "home/" not in encoded
    assert benchmark.canonical_fingerprint(
        {"partition": "a", "graph": {"edge": 1}},
    ) == benchmark.canonical_fingerprint(
        MappingProxyType(
            {"graph": MappingProxyType({"edge": 1}), "partition": "a"}
        ),
    )
    assert benchmark.canonical_fingerprint(
        {"partition": "a", "graph": {"edge": 1}},
    ) != benchmark.canonical_fingerprint(
        {"partition": "a", "graph": {"edge": 2}},
    )


def test_structural_fingerprint_ignores_timings_but_tracks_semantics() -> None:
    benchmark = _benchmark_module()
    first = {
        "profile": {"name": "tiny-v1"},
        "config_fingerprint": "a" * 64,
        "data_fingerprint": "b" * 64,
        "barrier_counts": {
            "joint_steps": 90,
            "clock_advances": 90,
            "federation_commits": 1,
        },
        "platform_ids": ("P2", "P1"),
        "timings_ms": {"step_wall": {"total_ms": 100.0}},
        "memory": {"process_rss_peak_bytes": 1_000},
    }
    reordered_with_new_timings = {
        "memory": {"process_rss_peak_bytes": 9_999},
        "platform_ids": ("P1", "P2"),
        "barrier_counts": {
            "federation_commits": 1,
            "clock_advances": 90,
            "joint_steps": 90,
        },
        "data_fingerprint": "b" * 64,
        "config_fingerprint": "a" * 64,
        "profile": {"name": "tiny-v1"},
        "timings_ms": {"step_wall": {"total_ms": 999.0}},
    }

    expected = benchmark.structural_semantic_fingerprint_v1(first)

    assert (
        benchmark.structural_semantic_fingerprint_v1(
            reordered_with_new_timings
        )
        == expected
    )
    changed = {
        **first,
        "barrier_counts": {
            **first["barrier_counts"],
            "clock_advances": 89,
        },
    }
    assert benchmark.structural_semantic_fingerprint_v1(changed) != expected


def test_repeated_report_requires_five_matching_runs_and_aggregates() -> None:
    benchmark = _benchmark_module()
    fingerprint = "c" * 64
    context = "d" * 64
    runs = tuple(
        {
            "schema_version": benchmark.BENCHMARK_REPORT_SCHEMA_VERSION,
            "structural_semantic_fingerprint_v1": fingerprint,
            "context_fingerprint": context,
            "timings_ms": {
                name: {
                    "total_ms": (
                        float(value) if name == "step_wall" else 1.0
                    ),
                    "p95_ms": (
                        float(value) / 10.0
                        if name == "step_wall"
                        else 0.1
                    ),
                }
                for name in (
                    "step_wall",
                    "ddqn_inference",
                    "ddqn_update",
                    "route_projection",
                    "federation_serialization",
                    "federation_masking",
                )
            },
        }
        for value in (10, 20, 30, 40, 50)
    )

    repeated = benchmark.aggregate_repeated_reports(runs)

    assert repeated["repetition_count"] == 5
    assert repeated["structural_semantic_fingerprint_v1"] == fingerprint
    assert repeated["context_fingerprint"] == context
    assert repeated["aggregate"]["timings_ms.step_wall.total_ms"] == {
        "median": 30.0,
        "p95": pytest.approx(48.0),
    }
    assert len(repeated["runs"]) == 5

    with pytest.raises(ValueError, match="at least five"):
        benchmark.aggregate_repeated_reports(runs[:4])
    with pytest.raises(ValueError, match="structural semantic fingerprint"):
        benchmark.aggregate_repeated_reports(
            (
                *runs[:4],
                {
                    **runs[4],
                    "structural_semantic_fingerprint_v1": "e" * 64,
                },
            )
        )


def test_baseline_context_must_match_before_timing_comparison() -> None:
    benchmark = _benchmark_module()
    current = {"context_fingerprint": "a" * 64}
    baseline = {"context_fingerprint": "b" * 64}

    with pytest.raises(ValueError, match="baseline context"):
        benchmark.validate_baseline_context(
            current=current,
            baseline=baseline,
        )


def test_context_bound_comparison_rejects_missing_timing_metrics() -> None:
    benchmark = _benchmark_module()
    timing_names = (
        "step_wall",
        "ddqn_inference",
        "ddqn_update",
        "route_projection",
        "federation_serialization",
        "federation_masking",
    )
    baseline = {
        "schema_version": benchmark.BENCHMARK_REPORT_SCHEMA_VERSION,
        "context_fingerprint": "a" * 64,
        "shortest_path_cache": {"hit_rate": 0.8},
        "timings_ms": {
            name: {"total_ms": 10.0, "p95_ms": 1.0}
            for name in timing_names
        },
        "dataset_memory": {"deep_size_bytes": 1_000},
    }
    current = {
        **baseline,
        "timings_ms": {
            name: {"total_ms": 10.0, "p95_ms": 1.0}
            for name in timing_names
            if name != "ddqn_inference"
        },
    }

    with pytest.raises(ValueError, match="timing metric schema"):
        benchmark.performance_regressions(
            current=current,
            baseline=baseline,
            max_ratio=1.5,
            minimum_cache_hit_rate_ratio=0.9,
        )


def test_cli_rejects_shared_report_and_baseline_before_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    benchmark = _benchmark_module()
    shared_path = tmp_path / "baseline.json"
    original = {"sentinel": "must-survive"}
    shared_path.write_text(
        json.dumps(original),
        encoding="utf-8",
    )

    def unexpected_run(**_: object) -> object:
        raise AssertionError("benchmark must not start")

    monkeypatch.setattr(
        benchmark,
        "run_repeated_benchmark",
        unexpected_run,
    )

    with pytest.raises(ValueError, match="different files"):
        benchmark.main(
            (
                "--output-root",
                str(tmp_path / "output"),
                "--report",
                str(shared_path),
                "--baseline",
                str(shared_path),
            )
        )

    assert json.loads(shared_path.read_text(encoding="utf-8")) == original


def test_runtime_probe_restores_methods_when_measurement_fails() -> None:
    benchmark = _benchmark_module()
    original_step = benchmark.MultiPlatformTrainer.step
    original_remember_batches = (
        benchmark.PrivateDDQNAgent.remember_batches
    )

    with pytest.raises(RuntimeError, match="sentinel"):
        with benchmark.RuntimeProbe():
            assert benchmark.MultiPlatformTrainer.step is not original_step
            assert (
                benchmark.PrivateDDQNAgent.remember_batches
                is not original_remember_batches
            )
            raise RuntimeError("sentinel")

    assert benchmark.MultiPlatformTrainer.step is original_step
    assert (
        benchmark.PrivateDDQNAgent.remember_batches
        is original_remember_batches
    )
