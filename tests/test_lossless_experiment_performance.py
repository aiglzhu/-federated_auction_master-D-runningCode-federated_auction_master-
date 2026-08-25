"""Focused contracts for the exact-work experiment benchmark surface."""

from __future__ import annotations

import json

from benchmarks.lossless_experiment_performance import (
    build_benchmark_report,
    run_synthetic_workload,
)

_COUNTER_NAMES = (
    "shortest_distance_api_calls",
    "source_tree_cache_misses",
    "pair_cache_hits",
    "pair_cache_misses",
    "route_projection_calls",
    "feasibility_checker_calls",
)


def test_workload_reports_separate_exact_work_and_semantic_fingerprint() -> None:
    result = run_synthetic_workload(seed=17, variant="baseline")

    counters = result["work_counters"]
    assert all(isinstance(counters[name], int) for name in _COUNTER_NAMES)
    assert counters["shortest_distance_api_calls"] > 0
    assert counters["source_tree_cache_misses"] > 0
    assert counters["pair_cache_hits"] == 0
    assert counters["pair_cache_misses"] == 0
    assert result["semantic_fingerprint"]
    assert result["authoritative_environment_metrics"] is False
    assert result["coverage"] == "synthetic-planning-only"
    facts = result["planning_semantics"]
    assert facts["ordered_route_options"]
    assert facts["ordered_assignment_like_proposals"]
    assert "ordered_action_like_decisions" in facts
    assert "lifecycle_facts" not in facts
    assert "ledger_components" not in facts
    json.dumps(result, sort_keys=True, allow_nan=False)


def test_same_seed_repeats_fingerprint_and_integer_work_counters() -> None:
    first = run_synthetic_workload(seed=17, variant="baseline")
    second = run_synthetic_workload(seed=17, variant="baseline")
    different = run_synthetic_workload(seed=18, variant="baseline")

    assert first["semantic_fingerprint"] == second["semantic_fingerprint"]
    assert first["work_counters"] == second["work_counters"]
    assert first["planning_semantics"] != different["planning_semantics"]
    assert first["semantic_fingerprint"] != different["semantic_fingerprint"]


def test_benchmark_report_schema_and_artifact_are_json_safe(tmp_path) -> None:
    output = tmp_path / "lossless-profile.json"
    report = build_benchmark_report(rounds=5, output=output)

    assert report["workload"] == "synthetic-route-planning-v1"
    assert report["seed"] == 17
    assert report["options"]["max_workers"] == 2
    assert report["max_workers"] == 2
    assert report["rounds"] == 5
    assert report["warmup_rounds"] == 1
    assert report["variant_execution_order"] == [
        ["baseline", "optimized"],
        ["optimized", "baseline"],
        ["baseline", "optimized"],
        ["optimized", "baseline"],
        ["baseline", "optimized"],
    ]
    assert report["percentile_method"] == "nearest-rank"
    assert report["process_peak_rss_kb"] is None or isinstance(
        report["process_peak_rss_kb"], int
    )
    assert report["rss_unit"] == "KiB"
    assert report["rss_source"] in {
        "resource.getrusage(RUSAGE_SELF)",
        "unavailable",
    }
    assert report["rss_scope"] == "whole-process"
    assert isinstance(report["rss_platform"], str)
    assert set(report["variants"]) == {"baseline", "optimized"}
    for label, variant in report["variants"].items():
        assert variant["label"] == label
        assert set(_COUNTER_NAMES) <= set(variant["work_counters"])
        assert variant["worker_count"] == 2
        assert len(variant["worker_fingerprints"]) == 2
        assert len(set(variant["worker_fingerprints"])) == 1
        assert variant["authoritative_environment_metrics"] is False
        assert variant["coverage"] == "synthetic-planning-only"
        assert "median_ms" in variant["timing"]
        assert "p90_ms" in variant["timing"]
        assert variant["semantic_fingerprint"]
    assert report["variants"]["baseline"]["semantic_fingerprint"] == report[
        "variants"
    ]["optimized"]["semantic_fingerprint"]
    assert output.exists()
    assert json.loads(output.read_text(encoding="utf-8")) == report
