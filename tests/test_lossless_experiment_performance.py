"""Focused contracts for the exact-work experiment benchmark surface."""

from __future__ import annotations

import inspect
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import networkx as nx

from benchmarks.lossless_experiment_performance import (
    build_benchmark_report,
    run_synthetic_workload,
)
from env.utils.RoadNetwork import RoadNetwork
from env.utils.RouteUtils import FeasibilityChecker, InsertionPlanner

_COUNTER_NAMES = (
    "shortest_distance_api_calls",
    "source_tree_cache_misses",
    "pair_cache_hits",
    "pair_cache_misses",
    "pair_cache_evictions",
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
    assert counters["pair_cache_evictions"] == 0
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
        assert variant["speed_claim"] == "observed-only"
        assert variant["implementation_status"] in {
            "combined-exact-baseline",
            "combined-exact-optimization",
        }
        assert len(variant["worker_cache_states"]) == 2
        assert variant["worker_cache_states"][0] == variant["worker_cache_states"][1]
        assert variant["cache_state"] == variant["worker_cache_states"][0]
        pair_state = variant["cache_state"]["pair_cache"]
        assert set(pair_state) == {"current_size", "max_size", "enabled"}
        assert isinstance(pair_state["current_size"], int)
        assert isinstance(pair_state["max_size"], int)
        assert isinstance(pair_state["enabled"], bool)
        assert "median_ms" in variant["timing"]
        assert "p90_ms" in variant["timing"]
        assert variant["semantic_fingerprint"]
    assert report["variants"]["baseline"]["semantic_fingerprint"] == report[
        "variants"
    ]["optimized"]["semantic_fingerprint"]
    assert report["variants"]["baseline"]["options"]["pair_cache"] == "disabled"
    assert (
        report["variants"]["baseline"]["options"]["planner_checker_reuse"]
        == "disabled"
    )
    assert (
        report["variants"]["optimized"]["options"]["pair_cache"]
        == "bounded-exact-default"
    )
    assert (
        report["variants"]["optimized"]["options"]["planner_checker_reuse"]
        == "same-frame-evidence"
    )
    assert report["variants"]["baseline"]["cache_state"]["pair_cache"]["enabled"] is False
    assert report["variants"]["optimized"]["cache_state"]["pair_cache"]["enabled"] is True
    assert set(report["timing_delta_optimized_vs_baseline"]) == {
        "median_ms",
        "median_percent",
        "p90_ms",
        "p90_percent",
    }
    assert output.exists()
    assert json.loads(output.read_text(encoding="utf-8")) == report


def _disconnected_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    for node_id, index in (("a", 0), ("b", 1), ("c", 2), ("d", 3)):
        graph.add_node(node_id, x=104.0 + index * 0.001, y=30.7)
    graph.add_edge("a", "b", length_m=1_000.0)
    graph.add_edge("b", "c", length_m=1_000.0)
    return graph


def test_pair_cache_reuses_finite_and_unreachable_exact_distances() -> None:
    road = RoadNetwork(
        _disconnected_graph(),
        source_cache_size=2,
        distance_pair_cache_size=2,
    )

    assert road.shortest_distance_m("a", "c") == 2_000.0
    assert road.shortest_distance_m("a", "c") == 2_000.0
    assert road.shortest_distance_m("a", "d") == float("inf")
    assert road.shortest_distance_m("a", "d") == float("inf")

    first = road.pair_cache_info()
    assert first.hits == 2
    assert first.misses == 2
    assert first.evictions == 0
    assert first.current_size == 2
    assert first.max_size == 2

    road.shortest_distance_m("b", "a")
    road.shortest_distance_m("a", "c")
    second = road.pair_cache_info()
    assert second.evictions == 2
    assert second.current_size == 2
    assert second.misses == 4
    assert not hasattr(road, "distance_cache_info")


def test_pair_cache_can_be_disabled_validates_capacity_and_is_thread_safe() -> None:
    graph = _disconnected_graph()
    for invalid in (True, -1):
        try:
            RoadNetwork(graph, source_cache_size=2, distance_pair_cache_size=invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid pair-cache capacity was accepted")

    disabled = RoadNetwork(
        graph,
        source_cache_size=2,
        distance_pair_cache_size=0,
    )
    assert disabled.shortest_distance_m("a", "d") == float("inf")
    assert disabled.shortest_distance_m("a", "d") == float("inf")
    assert disabled.pair_cache_info().max_size == 0
    assert disabled.pair_cache_info().hits == 0
    assert disabled.pair_cache_info().misses == 0

    road = RoadNetwork(graph, source_cache_size=2, distance_pair_cache_size=2)
    with ThreadPoolExecutor(max_workers=8) as executor:
        values = list(
            executor.map(
                lambda _: road.shortest_distance_m("a", "d"),
                range(32),
            )
        )
    assert values == [float("inf")] * 32
    info = road.pair_cache_info()
    assert info.current_size == 1
    assert info.current_size <= info.max_size
    assert info.hits + info.misses == 32
    assert info.evictions == 0
    assert road.cache_info().misses == 1


def test_insertion_planner_base_cache_is_scoped_to_time_and_vehicle_facts() -> None:
    from benchmarks.lossless_experiment_performance import (
        _build_graph,
        _build_requests,
        _build_vehicles,
    )

    road = RoadNetwork(_build_graph(), source_cache_size=4)
    request = _build_requests(road, [("p1", "n1", 600)])[0]
    vehicle = _build_vehicles(road, [("P1-EV1", "n0")])[0]
    planner = InsertionPlanner(road)

    planner.enumerate_feasible(parcel=request, vehicle=vehicle, current_time_s=0)
    assert len(planner._base_projection_by_key) == 1
    planner.enumerate_feasible(parcel=request, vehicle=vehicle, current_time_s=0)
    assert len(planner._base_projection_by_key) == 1

    planner.enumerate_feasible(parcel=request, vehicle=vehicle, current_time_s=1)
    assert len(planner._base_projection_by_key) == 1
    assert planner._base_projection_time_s == 1

    for route_version in range(1_000):
        versioned_vehicle = replace(vehicle, route_version=route_version)
        planner.enumerate_feasible(
            parcel=request,
            vehicle=versioned_vehicle,
            current_time_s=1,
        )
    assert len(planner._base_projection_by_key) == 1
    cached_vehicle, _ = next(iter(planner._base_projection_by_key.values()))
    assert cached_vehicle.route_version == 999

    moved_vehicle = replace(
        vehicle,
        current_road_node_id="n1",
        current_location=road.location("n1"),
    )
    planner.enumerate_feasible(
        parcel=request,
        vehicle=moved_vehicle,
        current_time_s=1,
    )
    cached_vehicle, _ = next(iter(planner._base_projection_by_key.values()))
    assert cached_vehicle == moved_vehicle


def test_optimized_reuses_exact_work_without_changing_planning_semantics() -> None:
    baseline = run_synthetic_workload(seed=17, variant="baseline")
    optimized = run_synthetic_workload(seed=17, variant="optimized")

    assert optimized["semantic_fingerprint"] == baseline["semantic_fingerprint"]
    assert optimized["planning_semantics"] == baseline["planning_semantics"]
    assert optimized["work_counters"]["shortest_distance_api_calls"] < baseline[
        "work_counters"
    ]["shortest_distance_api_calls"]
    assert optimized["work_counters"]["pair_cache_hits"] > 0
    assert optimized["work_counters"]["pair_cache_misses"] > 0


def test_public_checker_has_no_planner_reuse_switch() -> None:
    assert "_reuse_service_distance" not in inspect.signature(
        FeasibilityChecker.is_feasible
    ).parameters


def test_public_checker_rejects_forged_service_distance() -> None:
    from benchmarks.lossless_experiment_performance import (
        _build_graph,
        _build_requests,
        _build_vehicles,
    )

    road = RoadNetwork(_build_graph(), source_cache_size=4)
    request = _build_requests(road, [("p1", "n1", 600)])[0]
    vehicle = _build_vehicles(road, [("P1-EV1", "n0")])[0]
    option = InsertionPlanner(road).enumerate_feasible(
        parcel=request,
        vehicle=vehicle,
        current_time_s=0,
    )[0]

    assert not FeasibilityChecker(road).is_feasible(
        vehicle=vehicle,
        parcel=request,
        option=option,
        service_distance_km=0.0,
        current_time_s=0,
    )
