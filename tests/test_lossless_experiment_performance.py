"""Focused contracts for the exact-work experiment benchmark surface."""

from __future__ import annotations

import inspect
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import networkx as nx
import pytest

from benchmarks.lossless_experiment_performance import (
    build_benchmark_report,
    run_synthetic_workload,
)
from env.Domain import RouteStop, StopType, VehicleStatus
from env.utils.RoadNetwork import RoadNetwork
from env.utils.RouteUtils import (
    FeasibilityChecker,
    InsertionPlanner,
    RouteProjector,
)
from performance import PerformanceProfiler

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
    assert report["seed_set"] == [17]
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
        assert variant["timing"]["scope"] == "two-worker synthetic wall envelope"
        assert "median_ms" in variant["timing"]
        assert "p90_ms" in variant["timing"]
        assert variant["semantic_fingerprint"]
    assert report["variants"]["baseline"]["semantic_fingerprint"] == report[
        "variants"
    ]["optimized"]["semantic_fingerprint"]
    assert report["variants"]["optimized"]["work_counters"][
        "route_projection_calls"
    ] < report["variants"]["baseline"]["work_counters"][
        "route_projection_calls"
    ]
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
        == "same-frame-planner-checker-exact-evidence"
    )
    assert report["variants"]["baseline"]["cache_state"]["pair_cache"]["enabled"] is False
    assert report["variants"]["optimized"]["cache_state"]["pair_cache"]["enabled"] is True
    assert set(report["timing_delta_optimized_vs_baseline"]) == {
        "median_ms",
        "median_percent",
        "p90_ms",
        "p90_percent",
    }
    assert report["timing_scope"] == {
        "name": "two-worker synthetic wall envelope",
        "includes": [
            "executor",
            "fixture",
            "serialization",
            "fingerprint",
            "counter assembly",
        ],
        "excludes": ["formal BPT", "authoritative environment timing"],
    }
    acceptance = report["acceptance"]
    assert set(acceptance) == {
        "shortest_distance_api_reduction_percent",
        "shortest_distance_api_reduction_target_percent",
        "shortest_distance_api_reduction_passed",
        "median_runtime_improvement_percent",
        "median_runtime_improvement_target_percent",
        "median_runtime_improvement_passed",
        "overall_passed",
    }
    assert acceptance["shortest_distance_api_reduction_target_percent"] == 30
    assert acceptance["shortest_distance_api_reduction_passed"] is True
    assert acceptance["median_runtime_improvement_target_percent"] == 20
    assert isinstance(acceptance["median_runtime_improvement_passed"], bool)
    assert acceptance["overall_passed"] is (
        acceptance["shortest_distance_api_reduction_passed"]
        and acceptance["median_runtime_improvement_passed"]
    )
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


def test_batch_distances_preserve_target_order_duplicates_and_unreachable() -> None:
    profiler = PerformanceProfiler(enabled=True)
    road = RoadNetwork(_disconnected_graph(), source_cache_size=2, profiler=profiler)

    assert road.shortest_distances_m("a", ("c", "a", "c", "d")) == (
        2_000.0,
        0.0,
        2_000.0,
        float("inf"),
    )
    assert road.shortest_distances_m("a", ()) == ()
    assert road.cache_info().misses == 1
    assert profiler.snapshot()["counts"]["shortest_distances_api_calls"] == 2

    with pytest.raises(KeyError, match="unknown road node"):
        road.shortest_distances_m("a", ("missing",))
    with pytest.raises(KeyError, match="unknown road node"):
        road.shortest_distances_m("missing", ())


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
    assert optimized["work_counters"]["route_projection_calls"] < baseline[
        "work_counters"
    ]["route_projection_calls"]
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


def test_public_checker_recomputes_route_evidence_for_current_vehicle() -> None:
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
    projector = RouteProjector(road)
    proposed_projection = projector.project(
        vehicle=vehicle,
        route_stops=option.proposed_route_stops,
        current_time_s=0,
    )
    base_projection = projector.project(
        vehicle=vehicle,
        route_stops=vehicle.route_stops,
        current_time_s=0,
    )
    assert proposed_projection is not None
    assert base_projection is not None

    slow_vehicle = replace(vehicle, speed_km_per_s=0.001)

    assert not FeasibilityChecker(road).is_feasible(
        vehicle=slow_vehicle,
        parcel=request,
        option=option,
        service_distance_km=1.0,
        current_time_s=0,
        proposed_projection=proposed_projection,
        base_projection=base_projection,
    )


def test_planner_short_circuits_only_proof_backed_impossible_candidates() -> None:
    from benchmarks.lossless_experiment_performance import (
        _build_graph,
        _build_requests,
        _build_vehicles,
    )

    profiler = PerformanceProfiler(enabled=True)
    road = RoadNetwork(_build_graph(), source_cache_size=4, profiler=profiler)
    request = _build_requests(road, [("p1", "n1", 600)])[0]
    vehicle = _build_vehicles(road, [("P1-EV1", "n0")])[0]

    returning_vehicle = replace(
        vehicle,
        status=VehicleStatus.RETURNING,
        route_stops=(
            RouteStop(
                stop_id="return:P1-EV1",
                stop_type=StopType.STATION_RETURN,
                road_node_id="n0",
                parcel_id=None,
                station_id="station",
                deadline_s=None,
                load_delta=0,
            ),
        ),
    )
    duplicate_vehicle = replace(
        vehicle,
        route_stops=(
            RouteStop(
                stop_id="pickup:p1:existing",
                stop_type=StopType.PICKUP,
                road_node_id="n1",
                parcel_id="p1",
                station_id=None,
                deadline_s=600,
                load_delta=1,
            ),
        ),
    )
    cases = (
        (replace(request, parcel_id="returning"), returning_vehicle, 0),
        (replace(request, arrival_time_s=1), vehicle, 0),
        (request, duplicate_vehicle, 0),
        (replace(request, capacity_units=vehicle.max_capacity + 1), vehicle, 1),
        (replace(request, road_node_id="n3", deadline_s=100), vehicle, 1),
    )

    for candidate, candidate_vehicle, expected_projections in cases:
        profiler.reset()
        planner = InsertionPlanner(road)
        assert planner.enumerate_feasible(
            parcel=candidate,
            vehicle=candidate_vehicle,
            current_time_s=0,
        ) == ()
        counts = profiler.snapshot()["counts"]
        assert counts.get("route_projection_calls", 0) == expected_projections
        assert counts.get("feasibility_checker_calls", 0) == 0

    profiler.reset()
    options = InsertionPlanner(road).enumerate_feasible(
        parcel=request,
        vehicle=vehicle,
        current_time_s=0,
    )
    assert options
    counts = profiler.snapshot()["counts"]
    assert counts["route_projection_calls"] > 0
    assert counts["feasibility_checker_calls"] > 0

    unknown_request = replace(request, road_node_id="missing-node")
    with pytest.raises(KeyError, match="unknown road node"):
        InsertionPlanner(road).enumerate_feasible(
            parcel=unknown_request,
            vehicle=vehicle,
            current_time_s=0,
        )

    unknown_route_vehicle = replace(
        vehicle,
        route_stops=(
            RouteStop(
                stop_id="pickup:on-route",
                stop_type=StopType.PICKUP,
                road_node_id="missing-route-node",
                parcel_id="on-route",
                station_id=None,
                deadline_s=600,
                load_delta=1,
            ),
        ),
    )
    with pytest.raises(KeyError, match="unknown road node"):
        InsertionPlanner(road).enumerate_feasible(
            parcel=replace(request, road_node_id="n3", deadline_s=100),
            vehicle=unknown_route_vehicle,
            current_time_s=0,
        )

    oversized_request = replace(
        request,
        road_node_id="missing-oversized-pickup",
        capacity_units=vehicle.max_capacity + 1,
    )
    with pytest.raises(KeyError, match="unknown road node"):
        InsertionPlanner(road).enumerate_feasible(
            parcel=oversized_request,
            vehicle=vehicle,
            current_time_s=0,
        )

    oversized_route_vehicle = replace(
        vehicle,
        route_stops=(
            RouteStop(
                stop_id="pickup:oversized-on-route",
                stop_type=StopType.PICKUP,
                road_node_id="missing-oversized-route-node",
                parcel_id="oversized-on-route",
                station_id=None,
                deadline_s=600,
                load_delta=1,
            ),
        ),
    )
    with pytest.raises(KeyError, match="unknown road node"):
        InsertionPlanner(road).enumerate_feasible(
            parcel=replace(
                request,
                capacity_units=vehicle.max_capacity + 1,
            ),
            vehicle=oversized_route_vehicle,
            current_time_s=0,
        )


def test_active_leg_earliest_arrival_matches_projection_order() -> None:
    from benchmarks.lossless_experiment_performance import (
        _build_graph,
        _build_vehicles,
    )

    road = RoadNetwork(_build_graph(), source_cache_size=4)
    vehicle = _build_vehicles(road, [("P1-EV1", "n0")])[0]
    active_remaining_km = 1.742525540994428
    speed_km_per_s = 4.477683978870836e-12
    active_vehicle = replace(
        vehicle,
        status=VehicleStatus.EN_ROUTE,
        speed_km_per_s=speed_km_per_s,
        route_stops=(
            RouteStop(
                stop_id="locked-stop",
                stop_type=StopType.PICKUP,
                road_node_id="n1",
                parcel_id="locked-parcel",
                station_id=None,
                deadline_s=10**15,
                load_delta=1,
            ),
        ),
        active_leg_target_stop_id="locked-stop",
        active_leg_remaining_distance_km=active_remaining_km,
    )
    projector = RouteProjector(road)

    distance_km, earliest_arrival_s = projector._current_to_node_facts(
        vehicle=active_vehicle,
        target_node_id="n0",
        current_time_s=1,
    )

    expected_distance_km = active_remaining_km + 3.0
    expected_arrival_s = (
        1
        + active_remaining_km / speed_km_per_s
        + 3.0 / speed_km_per_s
    )
    combined_arrival_s = 1 + expected_distance_km / speed_km_per_s
    assert distance_km == expected_distance_km
    assert earliest_arrival_s == expected_arrival_s
    assert earliest_arrival_s != combined_arrival_s
    assert projector.current_to_node_distance_km(
        vehicle=active_vehicle,
        target_node_id="n0",
    ) == expected_distance_km


def test_deadline_prefilter_matches_checker_tolerance_at_boundary() -> None:
    from benchmarks.lossless_experiment_performance import (
        _build_graph,
        _build_requests,
        _build_vehicles,
    )

    road = RoadNetwork(_build_graph(), source_cache_size=4)
    request = _build_requests(road, [("p1", "n1", 50)])[0]
    vehicle = _build_vehicles(road, [("P1-EV1", "n0")])[0]
    boundary_vehicle = replace(
        vehicle,
        speed_km_per_s=1.0 / (50.0 + 5e-13),
    )

    options = InsertionPlanner(road).enumerate_feasible(
        parcel=request,
        vehicle=boundary_vehicle,
        current_time_s=0,
    )

    assert options
