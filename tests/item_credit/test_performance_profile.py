"""Regression tests for the opt-in performance observation surface."""

from __future__ import annotations

from performance import PerformanceProfiler


def test_performance_profiler_is_zero_cost_in_shape_when_disabled() -> None:
    profiler = PerformanceProfiler()

    profiler.count("state_encodings", 3)
    with profiler.measure("decision"):
        pass

    assert profiler.snapshot() == {
        "enabled": False,
        "counts": {},
        "timings_ms": {},
    }


def test_performance_profiler_aggregates_deterministic_json_safe_values() -> None:
    profiler = PerformanceProfiler(enabled=True)

    profiler.count("state_encodings", 3)
    profiler.count("state_encodings")
    with profiler.measure("decision"):
        pass

    snapshot = profiler.snapshot()
    assert snapshot["enabled"] is True
    assert snapshot["counts"] == {"state_encodings": 4}
    assert set(snapshot["timings_ms"]) == {"decision"}
    assert snapshot["timings_ms"]["decision"] >= 0.0


def test_performance_profiler_reset_clears_interval() -> None:
    profiler = PerformanceProfiler(enabled=True)

    profiler.count("state_encodings", 3)
    with profiler.measure("decision"):
        pass
    profiler.reset()

    snapshot = profiler.snapshot()
    assert snapshot["enabled"] is True
    assert snapshot["counts"] == {}
    assert snapshot["timings_ms"] == {}
