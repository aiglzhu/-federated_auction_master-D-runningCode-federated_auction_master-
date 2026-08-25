"""Deterministic exact-work profile for the small route-planning path."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from math import ceil, isfinite
from pathlib import Path
from time import perf_counter
from typing import Any

import networkx as nx

try:
    import resource
except ImportError:  # pragma: no cover - Windows has no stdlib resource.
    resource = None  # type: ignore[assignment]

from env.Domain import PickupPlanningRequest, VehicleSnapshot, VehicleStatus
from env.utils.GraphUtils import RoadNetwork
from env.utils.RouteUtils import InsertionPlanner
from performance import PerformanceProfiler

WORKLOAD_NAME = "synthetic-route-planning-v1"
DEFAULT_SEED = 17
DEFAULT_ROUNDS = 5
MAX_WORKERS = 2
_PERCENTILE_METHOD = "nearest-rank"
_PAIR_CACHE_STATUSES = {
    "baseline": "disabled",
    "optimized": "bounded-exact-default",
}
_REQUIRED_COUNTERS = frozenset(
    {
        "shortest_distance_api_calls",
        "source_tree_cache_hits",
        "source_tree_cache_misses",
        "pair_cache_hits",
        "pair_cache_misses",
        "pair_cache_evictions",
        "route_projection_calls",
        "feasibility_checker_calls",
    }
)
_FORBIDDEN_PLANNING_FIELDS = frozenset(
    {"lifecycle_facts", "ledger_components", "OP", "AR"}
)
_TIMING_SCOPE = "two-worker synthetic wall envelope"
_TIMING_SCOPE_INCLUDES = (
    "executor",
    "fixture",
    "serialization",
    "fingerprint",
    "counter assembly",
)
_TIMING_SCOPE_EXCLUDES = (
    "formal BPT",
    "authoritative environment timing",
)
_API_CALL_REDUCTION_TARGET_PERCENT = 30.0
_MEDIAN_RUNTIME_IMPROVEMENT_TARGET_PERCENT = 20.0


def _workload_options(
    *,
    pair_cache: str = "per-variant",
    planner_checker_reuse: str = "per-variant",
) -> dict[str, Any]:
    """Return the fixed options shared by both benchmark variants."""

    return {
        "graph": "directed-four-node-fixture",
        "parcel_ids": ["p1", "p2", "p3"],
        "vehicle_ids": ["P1-EV1", "P1-EV2"],
        "source_cache_size": 8,
        "insertion_candidate_limit": None,
        "pair_cache": pair_cache,
        "planner_checker_reuse": planner_checker_reuse,
        "max_workers": MAX_WORKERS,
    }


def _build_graph() -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    coordinates = {
        "n0": (104.000, 30.700),
        "n1": (104.001, 30.700),
        "n2": (104.002, 30.700),
        "n3": (104.003, 30.700),
    }
    for node_id, (longitude, latitude) in coordinates.items():
        graph.add_node(node_id, x=longitude, y=latitude)
    edges = (
        ("n0", "n1", 1_000.0),
        ("n1", "n2", 1_000.0),
        ("n2", "n3", 1_000.0),
        ("n3", "n0", 1_000.0),
        ("n0", "n2", 2_200.0),
        ("n1", "n3", 2_200.0),
    )
    graph.add_weighted_edges_from(
        edges,
        weight="length_m",
    )
    return graph


def _build_requests(
    road: RoadNetwork,
    specs: list[tuple[str, str, int]],
) -> tuple[PickupPlanningRequest, ...]:
    return tuple(
        PickupPlanningRequest(
            parcel_id=parcel_id,
            origin_platform_id="P1",
            road_node_id=node_id,
            arrival_time_s=0,
            deadline_s=deadline_s,
            capacity_units=1,
        )
        for parcel_id, node_id, deadline_s in specs
    )


def _build_vehicles(
    road: RoadNetwork,
    specs: list[tuple[str, str]],
) -> tuple[VehicleSnapshot, ...]:
    return tuple(
        VehicleSnapshot(
            vehicle_id=vehicle_id,
            platform_id="P1",
            current_road_node_id=node_id,
            current_location=road.location(node_id),
            status=VehicleStatus.IDLE,
            max_capacity=3,
            speed_km_per_s=0.02,
            service_radius_km=20.0,
            load_count=0,
            route_version=0,
            route_stops=(),
            onboard_parcel_ids=(),
            active_leg_target_stop_id=None,
            active_leg_remaining_distance_km=0.0,
        )
        for vehicle_id, node_id in specs
    )


def _route_stop_payload(stop: object) -> dict[str, Any]:
    return {
        "stop_id": stop.stop_id,
        "stop_type": stop.stop_type.value,
        "road_node_id": stop.road_node_id,
        "parcel_id": stop.parcel_id,
        "station_id": stop.station_id,
        "deadline_s": stop.deadline_s,
        "load_delta": stop.load_delta,
    }


def _option_payload(option: object) -> dict[str, Any]:
    return {
        "parcel_id": option.parcel_id,
        "vehicle_id": option.vehicle_id,
        "insertion_index": option.insertion_index,
        "extra_distance_km": option.extra_distance_km,
        "projected_pickup_time_s": option.projected_pickup_time_s,
        "base_route_version": option.base_route_version,
        "proposed_route_stops": [
            _route_stop_payload(stop) for stop in option.proposed_route_stops
        ],
        "projected_arrival_times_s": list(option.projected_arrival_times_s),
        "projected_load_counts": list(option.projected_load_counts),
        "planning_time_s": option.planning_time_s,
    }


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _rss_kb() -> int | None:
    """Return process peak RSS in KiB, or None when unavailable."""

    if resource is None or sys.platform.startswith("win"):
        return None
    try:
        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (AttributeError, OSError):
        return None
    # Linux reports KiB; macOS reports bytes.  Keep the report unit stable.
    return value // 1024 if sys.platform == "darwin" else value


def run_synthetic_workload(
    *,
    seed: int = DEFAULT_SEED,
    variant: str = "baseline",
) -> dict[str, Any]:
    """Run the fixed exact planner and return JSON-safe semantic facts."""

    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    if variant not in {"baseline", "optimized"}:
        raise ValueError("variant must be baseline or optimized")

    profiler = PerformanceProfiler(enabled=True)
    road = RoadNetwork(
        _build_graph(),
        source_cache_size=8,
        profiler=profiler,
        distance_pair_cache_size=0 if variant == "baseline" else None,
    )
    rng = random.Random(seed)
    request_specs = [
        ("p1", "n1", 600),
        ("p2", "n2", 720),
        ("p3", "n3", 840),
    ]
    vehicle_specs = [("P1-EV1", "n0"), ("P1-EV2", "n1")]
    rng.shuffle(request_specs)
    rng.shuffle(vehicle_specs)
    requests = _build_requests(road, request_specs)
    vehicles = _build_vehicles(road, vehicle_specs)
    planner = InsertionPlanner(
        road,
        insertion_candidate_limit=None,
        _reuse_checker_evidence=variant == "optimized",
    )

    options_by_parcel: dict[str, list[dict[str, Any]]] = {}
    selected_by_parcel: dict[str, dict[str, Any] | None] = {}
    for request in requests:
        options: list[object] = []
        for vehicle in vehicles:
            options.extend(
                planner.enumerate_feasible(
                    parcel=request,
                    vehicle=vehicle,
                    current_time_s=0,
                )
            )
        ordered_options = sorted(
            options,
            key=lambda item: (
                item.extra_distance_km,
                item.projected_pickup_time_s,
                item.vehicle_id,
                item.insertion_index,
            ),
        )
        serialized_options = [_option_payload(option) for option in ordered_options]
        options_by_parcel[request.parcel_id] = serialized_options
        selected_by_parcel[request.parcel_id] = (
            serialized_options[0] if serialized_options else None
        )

    proposals = [
        {
            "proposal_token": (
                f"proposal:{parcel_id}:{selected['vehicle_id']}"
                if selected is not None
                else None
            ),
            "parcel_id": parcel_id,
            "vehicle_id": (
                selected["vehicle_id"] if selected is not None else None
            ),
            "insertion": selected,
        }
        for parcel_id, selected in selected_by_parcel.items()
    ]
    actions = [
        {
            "parcel_id": parcel_id,
            "action": "LOCAL" if selected is not None else "WAIT",
        }
        for parcel_id, selected in selected_by_parcel.items()
    ]
    planning_semantics = {
        "request_order": [request.parcel_id for request in requests],
        "vehicle_order": [vehicle.vehicle_id for vehicle in vehicles],
        "ordered_route_options": [
            {"parcel_id": parcel_id, "options": options}
            for parcel_id, options in options_by_parcel.items()
        ],
        "ordered_assignment_like_proposals": proposals,
        "ordered_action_like_decisions": actions,
    }
    fingerprint = sha256(
        _canonical_json({"seed": seed, "planning_semantics": planning_semantics}).encode(
            "utf-8"
        )
    ).hexdigest()
    profiler_snapshot = profiler.snapshot()
    cache_info = road.cache_info()
    pair_cache_info = road.pair_cache_info()
    counts = {
        name: int(value)
        for name, value in dict(profiler_snapshot["counts"]).items()
    }
    counts.update(
        {
            "source_tree_cache_hits": int(cache_info.hits),
            "source_tree_cache_misses": int(cache_info.misses),
            "pair_cache_hits": int(pair_cache_info.hits),
            "pair_cache_misses": int(pair_cache_info.misses),
            "pair_cache_evictions": int(pair_cache_info.evictions),
        }
    )
    for name in (
        "shortest_distance_api_calls",
        "route_projection_calls",
        "feasibility_checker_calls",
    ):
        counts.setdefault(name, 0)

    return {
        "workload": WORKLOAD_NAME,
        "seed": seed,
        "variant": variant,
        "options": _workload_options(
            pair_cache=_PAIR_CACHE_STATUSES[variant],
            planner_checker_reuse=(
                "same-frame-planner-checker-exact-evidence"
                if variant == "optimized"
                else "disabled"
            ),
        ),
        "work_counters": dict(sorted(counts.items())),
        "cache_state": {
            "pair_cache": {
                "current_size": int(pair_cache_info.current_size),
                "max_size": int(pair_cache_info.max_size),
                "enabled": bool(pair_cache_info.enabled),
            }
        },
        "semantic_fingerprint": fingerprint,
        "planning_semantics": planning_semantics,
        "authoritative_environment_metrics": False,
        "coverage": "synthetic-planning-only",
    }


def _measure_variant(
    seed: int,
    variant: str,
) -> tuple[
    float,
    dict[str, Any],
    dict[str, int],
    tuple[str, ...],
    tuple[dict[str, Any], ...],
    int | None,
]:
    started = perf_counter()
    # Keep variants isolated: this executor is created and joined for one
    # variant before the next variant is measured.
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [
            executor.submit(run_synthetic_workload, seed=seed, variant=variant)
            for _ in range(MAX_WORKERS)
        ]
        worker_results = [future.result() for future in futures]
    fingerprints = tuple(
        result["semantic_fingerprint"] for result in worker_results
    )
    if len(set(fingerprints)) != 1:
        raise RuntimeError("same-variant worker fingerprints differ")
    cache_states = tuple(result["cache_state"] for result in worker_results)
    if len({_canonical_json(state) for state in cache_states}) != 1:
        raise RuntimeError("same-variant worker cache states differ")
    counter_names = worker_results[0]["work_counters"]
    aggregate_counters = {
        name: sum(int(result["work_counters"][name]) for result in worker_results)
        for name in counter_names
    }
    elapsed_ms = (perf_counter() - started) * 1_000.0
    return (
        elapsed_ms,
        worker_results[0],
        aggregate_counters,
        fingerprints,
        cache_states,
        _rss_kb(),
    )


def _p90(values: list[float]) -> float:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, ceil(len(ordered) * 0.9) - 1))
    return float(ordered[index])


def _improvement_percent(baseline: float, optimized: float) -> float:
    """Return positive improvement when optimized is lower than baseline."""

    return ((baseline - optimized) / baseline * 100.0) if baseline else 0.0


def validate_benchmark_report(report: Mapping[str, Any]) -> None:
    """Validate the non-authoritative synthetic benchmark report contract."""

    if not isinstance(report, Mapping):
        raise TypeError("benchmark report must be a mapping")
    if report.get("schema_version") != 1:
        raise ValueError("unsupported benchmark report schema")
    if report.get("workload") != WORKLOAD_NAME:
        raise ValueError("benchmark workload identity changed")
    seed = report.get("seed")
    if type(seed) is not int or report.get("seed_set") != [seed]:
        raise ValueError("benchmark seed set must contain the recorded seed")
    if report.get("max_workers") != MAX_WORKERS:
        raise ValueError("benchmark requires max_workers=2")
    if type(report.get("rounds")) is not int or report["rounds"] <= 0:
        raise ValueError("benchmark rounds must be positive")
    if report.get("warmup_rounds") != 1:
        raise ValueError("benchmark requires one warm-up round")
    if report.get("options") != _workload_options():
        raise ValueError("benchmark workload options changed")
    expected_timing_scope = {
        "name": _TIMING_SCOPE,
        "includes": list(_TIMING_SCOPE_INCLUDES),
        "excludes": list(_TIMING_SCOPE_EXCLUDES),
    }
    if report.get("timing_scope") != expected_timing_scope:
        raise ValueError("benchmark timing scope is missing or inaccurate")

    variants = report.get("variants")
    if not isinstance(variants, Mapping) or set(variants) != {"baseline", "optimized"}:
        raise ValueError("benchmark must contain baseline and optimized variants")
    fingerprints: set[str] = set()
    for label in ("baseline", "optimized"):
        variant = variants[label]
        if not isinstance(variant, Mapping) or variant.get("label") != label:
            raise ValueError(f"invalid {label} variant label")
        expected_options = _workload_options(
            pair_cache=_PAIR_CACHE_STATUSES[label],
            planner_checker_reuse=(
                "same-frame-planner-checker-exact-evidence"
                if label == "optimized"
                else "disabled"
            ),
        )
        if variant.get("options") != expected_options:
            raise ValueError(f"{label} variant options changed")
        if variant.get("coverage") != "synthetic-planning-only":
            raise ValueError("benchmark must declare synthetic-planning-only coverage")
        if variant.get("authoritative_environment_metrics") is not False:
            raise ValueError("synthetic benchmark cannot claim authoritative metrics")
        expected_status = (
            "combined-exact-baseline"
            if label == "baseline"
            else "combined-exact-optimization"
        )
        if variant.get("implementation_status") != expected_status:
            raise ValueError(f"{label} implementation label is not honest")
        fingerprint = variant.get("semantic_fingerprint")
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError(f"{label} semantic fingerprint is missing")
        fingerprints.add(fingerprint)
        planning_semantics = variant.get("planning_semantics")
        if not isinstance(planning_semantics, Mapping) or (
            _FORBIDDEN_PLANNING_FIELDS & set(planning_semantics)
        ):
            raise ValueError("synthetic benchmark must not fabricate lifecycle or ledger facts")
        counters = variant.get("work_counters")
        if not isinstance(counters, Mapping):
            raise TypeError(f"{label} work counters are missing")
        for name in _REQUIRED_COUNTERS:
            value = counters.get(name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{label} counter {name} is invalid")
        if variant.get("worker_count") != MAX_WORKERS:
            raise ValueError(f"{label} worker count changed")
        timing = variant.get("timing")
        if not isinstance(timing, Mapping):
            raise TypeError(f"{label} timing fields are missing")
        if timing.get("scope") != _TIMING_SCOPE:
            raise ValueError(f"{label} timing scope is inaccurate")
        for name in ("median_ms", "p90_ms"):
            value = timing.get(name)
            if type(value) not in (int, float) or not isfinite(float(value)) or value < 0:
                raise ValueError(f"{label} timing field {name} is invalid")

    if len(fingerprints) != 1 or report.get("semantic_equal") is not True:
        raise ValueError("baseline and optimized semantic fingerprints differ")
    peak_rss = report.get("process_peak_rss_kb")
    if peak_rss is not None and (type(peak_rss) is not int or peak_rss < 0):
        raise ValueError("peak RSS must be a non-negative integer or null")
    baseline = variants["baseline"]
    optimized = variants["optimized"]
    baseline_projection_calls = baseline["work_counters"][
        "route_projection_calls"
    ]
    optimized_projection_calls = optimized["work_counters"][
        "route_projection_calls"
    ]
    if optimized_projection_calls >= baseline_projection_calls:
        raise ValueError(
            "optimized planner/checker evidence reuse did not reduce "
            "route projection calls"
        )
    baseline_api_calls = baseline["work_counters"]["shortest_distance_api_calls"]
    optimized_api_calls = optimized["work_counters"]["shortest_distance_api_calls"]
    api_reduction = _improvement_percent(
        float(baseline_api_calls), float(optimized_api_calls)
    )
    median_improvement = _improvement_percent(
        float(baseline["timing"]["median_ms"]),
        float(optimized["timing"]["median_ms"]),
    )
    expected_acceptance = {
        "shortest_distance_api_reduction_percent": api_reduction,
        "shortest_distance_api_reduction_target_percent": (
            _API_CALL_REDUCTION_TARGET_PERCENT
        ),
        "shortest_distance_api_reduction_passed": (
            api_reduction >= _API_CALL_REDUCTION_TARGET_PERCENT
        ),
        "median_runtime_improvement_percent": median_improvement,
        "median_runtime_improvement_target_percent": (
            _MEDIAN_RUNTIME_IMPROVEMENT_TARGET_PERCENT
        ),
        "median_runtime_improvement_passed": (
            median_improvement >= _MEDIAN_RUNTIME_IMPROVEMENT_TARGET_PERCENT
        ),
        "overall_passed": (
            api_reduction >= _API_CALL_REDUCTION_TARGET_PERCENT
            and median_improvement >= _MEDIAN_RUNTIME_IMPROVEMENT_TARGET_PERCENT
        ),
    }
    acceptance = report.get("acceptance")
    if not isinstance(acceptance, Mapping):
        raise TypeError("benchmark acceptance fields are missing")
    for name, expected in expected_acceptance.items():
        actual = acceptance.get(name)
        if isinstance(expected, float):
            if (
                type(actual) not in (int, float)
                or not isfinite(float(actual))
                or abs(float(actual) - expected) > 1e-12
            ):
                raise ValueError(f"acceptance field {name} is inconsistent")
        elif actual != expected:
            raise ValueError(f"acceptance field {name} is inconsistent")


def build_benchmark_report(
    *,
    rounds: int = DEFAULT_ROUNDS,
    output: Path | str | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run one warm-up plus measured rounds and optionally write one report."""

    if type(rounds) is not int or rounds <= 0:
        raise ValueError("rounds must be a positive integer")
    # This is an experiment contract, not a production setting.
    max_workers = MAX_WORKERS
    variants = ("baseline", "optimized")
    warmup_rss: list[int] = []
    for variant in variants:
        warmup = _measure_variant(seed, variant)
        if warmup[5] is not None:
            warmup_rss.append(warmup[5])
    measured: dict[
        str,
        list[
            tuple[
                float,
                dict[str, Any],
                dict[str, int],
                tuple[str, ...],
                tuple[dict[str, Any], ...],
                int | None,
            ]
        ],
    ] = {variant: [] for variant in variants}
    variant_execution_order: list[list[str]] = []
    for round_index in range(rounds):
        order = (
            variants
            if round_index % 2 == 0
            else tuple(reversed(variants))
        )
        variant_execution_order.append(list(order))
        for variant in order:
            measured[variant].append(_measure_variant(seed, variant))

    variant_reports: dict[str, dict[str, Any]] = {}
    semantic_fingerprints: set[str] = set()
    measured_rss: list[int] = list(warmup_rss)
    for variant in variants:
        runs = measured[variant]
        reference = runs[0][1]
        for _, run, counters, _, cache_states, rss in runs:
            if run["semantic_fingerprint"] != reference["semantic_fingerprint"]:
                raise RuntimeError("synthetic semantic fingerprint changed between rounds")
            if counters != runs[0][2]:
                raise RuntimeError("synthetic work counters changed between rounds")
            if cache_states != runs[0][4]:
                raise RuntimeError("synthetic cache states changed between rounds")
            if rss is not None:
                measured_rss.append(rss)
        semantic_fingerprints.add(reference["semantic_fingerprint"])
        timings = [elapsed_ms for elapsed_ms, _, _, _, _, _ in runs]
        variant_reports[variant] = {
            "label": variant,
            "implementation_status": (
                "combined-exact-baseline"
                if variant == "baseline"
                else "combined-exact-optimization"
            ),
            "speed_claim": "observed-only",
            "options": reference["options"],
            "semantic_fingerprint": reference["semantic_fingerprint"],
            "planning_semantics": reference["planning_semantics"],
            "authoritative_environment_metrics": False,
            "coverage": "synthetic-planning-only",
            "worker_count": max_workers,
            "worker_fingerprints": list(runs[0][3]),
            "cache_state": runs[0][1]["cache_state"],
            "worker_cache_states": list(runs[0][4]),
            "work_counters": runs[0][2],
            "timing": {
                "scope": _TIMING_SCOPE,
                "median_ms": float(sorted(timings)[len(timings) // 2])
                if len(timings) % 2
                else float(
                    (sorted(timings)[len(timings) // 2 - 1]
                    + sorted(timings)[len(timings) // 2])
                    / 2.0
                ),
                "p90_ms": _p90(timings),
            },
        }

    baseline_timing = variant_reports["baseline"]["timing"]
    optimized_timing = variant_reports["optimized"]["timing"]

    def _relative_delta(optimized: float, baseline: float) -> float:
        return ((optimized - baseline) / baseline * 100.0) if baseline else 0.0

    timing_delta = {
        "median_ms": float(
            optimized_timing["median_ms"] - baseline_timing["median_ms"]
        ),
        "median_percent": _relative_delta(
            optimized_timing["median_ms"], baseline_timing["median_ms"]
        ),
        "p90_ms": float(optimized_timing["p90_ms"] - baseline_timing["p90_ms"]),
        "p90_percent": _relative_delta(
            optimized_timing["p90_ms"], baseline_timing["p90_ms"]
        ),
    }
    baseline_api_calls = variant_reports["baseline"]["work_counters"][
        "shortest_distance_api_calls"
    ]
    optimized_api_calls = variant_reports["optimized"]["work_counters"][
        "shortest_distance_api_calls"
    ]
    api_reduction = _improvement_percent(
        float(baseline_api_calls), float(optimized_api_calls)
    )
    median_improvement = _improvement_percent(
        baseline_timing["median_ms"], optimized_timing["median_ms"]
    )
    acceptance = {
        "shortest_distance_api_reduction_percent": api_reduction,
        "shortest_distance_api_reduction_target_percent": (
            _API_CALL_REDUCTION_TARGET_PERCENT
        ),
        "shortest_distance_api_reduction_passed": (
            api_reduction >= _API_CALL_REDUCTION_TARGET_PERCENT
        ),
        "median_runtime_improvement_percent": median_improvement,
        "median_runtime_improvement_target_percent": (
            _MEDIAN_RUNTIME_IMPROVEMENT_TARGET_PERCENT
        ),
        "median_runtime_improvement_passed": (
            median_improvement >= _MEDIAN_RUNTIME_IMPROVEMENT_TARGET_PERCENT
        ),
        "overall_passed": (
            api_reduction >= _API_CALL_REDUCTION_TARGET_PERCENT
            and median_improvement >= _MEDIAN_RUNTIME_IMPROVEMENT_TARGET_PERCENT
        ),
    }

    report = {
        "schema_version": 1,
        "workload": WORKLOAD_NAME,
        "seed": seed,
        "seed_set": [seed],
        "options": {
            **_workload_options(
                pair_cache="per-variant",
                planner_checker_reuse="per-variant",
            ),
            "max_workers": max_workers,
        },
        "max_workers": max_workers,
        "rounds": rounds,
        "warmup_rounds": 1,
        "variant_execution_order": variant_execution_order,
        "percentile_method": _PERCENTILE_METHOD,
        "rss_unit": "KiB",
        "rss_source": (
            "resource.getrusage(RUSAGE_SELF)"
            if measured_rss
            else "unavailable"
        ),
        "rss_scope": "whole-process",
        "rss_platform": sys.platform,
        "process_peak_rss_kb": max(measured_rss) if measured_rss else None,
        "timing_scope": {
            "name": _TIMING_SCOPE,
            "includes": list(_TIMING_SCOPE_INCLUDES),
            "excludes": list(_TIMING_SCOPE_EXCLUDES),
        },
        "variants": variant_reports,
        "timing_delta_optimized_vs_baseline": timing_delta,
        "acceptance": acceptance,
        "semantic_equal": len(semantic_fingerprints) == 1,
        "notes": [
            "baseline disables bounded pair-distance caching and uses public full planner/checker recomputation",
            "optimized enables bounded pair-distance caching and same-frame planner/checker exact evidence reuse",
            "acceptance records the exact-call and median-runtime gate results from these measured rounds",
            "median_runtime_improvement_percent is positive when optimized is faster",
            "timing is a two-worker synthetic wall envelope, not formal BPT or authoritative environment timing",
            "timing deltas and RSS are observations, not pytest assertions",
            "authoritative Environment OP/AR remain covered by existing experiment tests",
            "work counters are sums across two independent same-variant workers",
            "RSS is a whole-process observation and is not attributed to a variant",
        ],
    }
    validate_benchmark_report(report)
    if output is not None:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    report = build_benchmark_report(rounds=args.rounds, output=args.output)
    print(json.dumps(report, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_ROUNDS",
    "DEFAULT_SEED",
    "MAX_WORKERS",
    "WORKLOAD_NAME",
    "build_benchmark_report",
    "main",
    "run_synthetic_workload",
    "validate_benchmark_report",
]
