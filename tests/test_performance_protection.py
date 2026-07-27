"""Stable checks for the production environment benchmark contract."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys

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
        truth_kernel_revalidation_count=5,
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
    )

    payload = report.to_dict()

    assert payload["shortest_path_cache"]["hit_rate"] == pytest.approx(0.9)
    assert payload["insertion_candidates"] == {
        "peak": 3,
        "limit": 4,
    }
    assert payload["truth_kernel"]["revalidation_count"] == 5
    assert set(payload["timings_ms"]) == {
        "step_wall",
        "ddqn_update",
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
