"""Focused contracts for the shared private route shortcut."""

from __future__ import annotations

import json
from dataclasses import replace
from math import cos, radians, sin, sqrt

import networkx as nx
import pytest

from config import (
    CONFIG_SCHEMA_VERSION,
    ExperimentConfig,
    config_for_data_profile,
)
from env.Domain import (
    GeoPoint,
    PickupPlanningRequest,
    RouteStop,
    StopType,
    VehicleSnapshot,
    VehicleStatus,
)
from env.utils.RoadNetwork import RoadNetwork
from env.utils.RouteUtils import CandidateVehicleSelector, InsertionPlanner
from performance import PerformanceProfiler
from run_experiment import _apply_set_overrides


def _road(*, profiler: PerformanceProfiler | None = None) -> RoadNetwork:
    graph = nx.Graph()
    for node_id, longitude in (
        ("v1", 0.0),
        ("v2", 0.001),
        ("v3", 0.002),
        ("locked", 0.0025),
        ("pickup", 0.003),
        ("far", 1.0),
    ):
        graph.add_node(node_id, x=longitude, y=30.0)
    graph.add_edge("v1", "v2", length_m=100.0)
    graph.add_edge("v2", "v3", length_m=100.0)
    graph.add_edge("v3", "pickup", length_m=100.0)
    graph.add_edge("locked", "pickup", length_m=50.0)
    return RoadNetwork(graph, source_cache_size=8, profiler=profiler)


def _vehicle(
    vehicle_id: str,
    *,
    load_count: int = 0,
    route_stops: tuple[RouteStop, ...] = (),
    onboard_parcel_ids: tuple[str, ...] = (),
    current_road_node_id: str | None = None,
    current_location: GeoPoint | None = None,
    status: VehicleStatus = VehicleStatus.IDLE,
    max_capacity: int = 2,
    service_radius_km: float = 10.0,
    speed_km_per_s: float = 0.01,
) -> VehicleSnapshot:
    locations = {
        "v1": GeoPoint(longitude_deg=0.0, latitude_deg=30.0),
        "v2": GeoPoint(longitude_deg=0.001, latitude_deg=30.0),
        "v3": GeoPoint(longitude_deg=0.002, latitude_deg=30.0),
    }
    current_node = (
        vehicle_id
        if current_road_node_id is None
        else current_road_node_id
    )
    location = (
        locations[vehicle_id]
        if current_location is None
        else current_location
    )
    return VehicleSnapshot(
        vehicle_id=vehicle_id,
        platform_id="P1",
        current_road_node_id=current_node,
        current_location=location,
        status=status,
        max_capacity=max_capacity,
        speed_km_per_s=speed_km_per_s,
        service_radius_km=service_radius_km,
        load_count=load_count,
        route_version=0,
        route_stops=route_stops,
        onboard_parcel_ids=onboard_parcel_ids,
        active_leg_target_stop_id=None,
        active_leg_remaining_distance_km=0.0,
    )


def _request(
    *,
    capacity_units: int = 1,
    road_node_id: str = "pickup",
    deadline_s: int = 10_000,
) -> PickupPlanningRequest:
    return PickupPlanningRequest(
        parcel_id="new",
        origin_platform_id="P1",
        road_node_id=road_node_id,
        arrival_time_s=0,
        deadline_s=deadline_s,
        capacity_units=capacity_units,
    )


def _earth_chord_km(left: GeoPoint, right: GeoPoint) -> float:
    radius_km = 6_371.0088
    left_latitude = radians(left.latitude_deg)
    right_latitude = radians(right.latitude_deg)
    left_longitude = radians(left.longitude_deg)
    right_longitude = radians(right.longitude_deg)
    left_vector = (
        cos(left_latitude) * cos(left_longitude),
        cos(left_latitude) * sin(left_longitude),
        sin(left_latitude),
    )
    right_vector = (
        cos(right_latitude) * cos(right_longitude),
        cos(right_latitude) * sin(right_longitude),
        sin(right_latitude),
    )
    return radius_km * sqrt(
        sum(
            (left_coordinate - right_coordinate) ** 2
            for left_coordinate, right_coordinate in zip(
                left_vector,
                right_vector,
                strict=True,
            )
        )
    )


def test_exact_shortcut_mode_returns_all_vehicles_in_stable_order() -> None:
    road = _road()
    selector = CandidateVehicleSelector(
        road,
        shortcut_mode="exact",
        shortcut_candidate_ev_limit=1,
        shortcut_rescue_ev_limit=2,
    )

    selection = selector.select(
        parcel=_request(),
        vehicles=(
            _vehicle("v3"),
            _vehicle("v1"),
            _vehicle("v2"),
        ),
        current_time_s=0,
    )

    assert tuple(vehicle.vehicle_id for vehicle in selection.shortlist) == (
        "v1",
        "v2",
        "v3",
    )
    assert selection.rescue == ()
    assert selection.expanded == selection.shortlist


def test_balanced_shortcut_is_stable_and_exposes_rescue_tail() -> None:
    road = _road()
    selector = CandidateVehicleSelector(
        road,
        shortcut_mode="balanced-shortcut-v1",
        shortcut_candidate_ev_limit=1,
        shortcut_rescue_ev_limit=2,
    )

    selection = selector.select(
        parcel=_request(),
        vehicles=tuple(_vehicle(vehicle_id) for vehicle_id in ("v3", "v1", "v2")),
        current_time_s=0,
    )

    assert tuple(vehicle.vehicle_id for vehicle in selection.shortlist) == ("v3",)
    assert tuple(vehicle.vehicle_id for vehicle in selection.rescue) == ("v2",)
    assert tuple(vehicle.vehicle_id for vehicle in selection.expanded) == ("v3", "v2")


def test_shortcut_capacity_uses_route_prefix_after_dropoff() -> None:
    road = _road()
    dropoff = RouteStop(
        stop_id="drop:old",
        stop_type=StopType.DROPOFF,
        road_node_id="v1",
        parcel_id="old",
        station_id=None,
        deadline_s=None,
        load_delta=-1,
    )
    vehicle = _vehicle(
        "v1",
        load_count=2,
        route_stops=(dropoff,),
        onboard_parcel_ids=("old", "older"),
    )

    selection = CandidateVehicleSelector(
        road,
        shortcut_mode="balanced-shortcut-v1",
        shortcut_candidate_ev_limit=1,
        shortcut_rescue_ev_limit=1,
    ).select(
        parcel=_request(),
        vehicles=(vehicle,),
        current_time_s=0,
    )

    assert selection.shortlist == (vehicle,)
    assert InsertionPlanner(road).enumerate_feasible(
        parcel=_request(),
        vehicle=vehicle,
        current_time_s=0,
    )


def test_undirected_insertion_batches_parcel_adjacent_distances() -> None:
    route_stops = (
        RouteStop(
            stop_id="pickup:old-a",
            stop_type=StopType.PICKUP,
            road_node_id="v2",
            parcel_id="old-a",
            station_id=None,
            deadline_s=10_000,
            load_delta=1,
        ),
        RouteStop(
            stop_id="drop:old-a",
            stop_type=StopType.DROPOFF,
            road_node_id="v3",
            parcel_id="old-a",
            station_id=None,
            deadline_s=None,
            load_delta=-1,
        ),
        RouteStop(
            stop_id="pickup:old-b",
            stop_type=StopType.PICKUP,
            road_node_id="locked",
            parcel_id="old-b",
            station_id=None,
            deadline_s=10_000,
            load_delta=1,
        ),
    )
    vehicle = _vehicle(
        "v1",
        max_capacity=3,
        route_stops=route_stops,
    )
    optimized_profiler = PerformanceProfiler(enabled=True)
    reference_profiler = PerformanceProfiler(enabled=True)
    optimized_road = _road(profiler=optimized_profiler)
    reference_road = _road(profiler=reference_profiler)

    optimized_options = InsertionPlanner(optimized_road).enumerate_feasible(
        parcel=_request(),
        vehicle=vehicle,
        current_time_s=0,
    )
    reference_options = InsertionPlanner(
        reference_road,
        _reuse_checker_evidence=False,
    ).enumerate_feasible(
        parcel=_request(),
        vehicle=vehicle,
        current_time_s=0,
    )

    assert optimized_options == reference_options
    optimized_counts = optimized_profiler.snapshot()["counts"]
    reference_counts = reference_profiler.snapshot()["counts"]
    assert optimized_counts["shortest_distances_api_calls"] == 1
    assert (
        optimized_counts["shortest_distance_api_calls"]
        < reference_counts["shortest_distance_api_calls"]
    )
    assert optimized_road.cache_info().misses == 4


def test_directed_insertion_keeps_one_way_distance_semantics() -> None:
    profiler = PerformanceProfiler(enabled=True)
    graph = nx.DiGraph()
    for node_id, longitude in (
        ("v1", 0.0),
        ("v3", 0.002),
        ("pickup", 0.003),
    ):
        graph.add_node(node_id, x=longitude, y=30.0)
    graph.add_edge("v1", "v3", length_m=10.0)
    graph.add_edge("v1", "pickup", length_m=20.0)
    graph.add_edge("pickup", "v3", length_m=30.0)
    road = RoadNetwork(graph, source_cache_size=8, profiler=profiler)
    vehicle = _vehicle(
        "v1",
        load_count=1,
        route_stops=(
            RouteStop(
                stop_id="drop:old",
                stop_type=StopType.DROPOFF,
                road_node_id="v3",
                parcel_id="old",
                station_id=None,
                deadline_s=None,
                load_delta=-1,
            ),
        ),
    )

    options = InsertionPlanner(road).enumerate_feasible(
        parcel=_request(),
        vehicle=vehicle,
        current_time_s=0,
    )

    assert tuple(option.insertion_index for option in options) == (0,)
    assert (
        profiler.snapshot()["counts"].get(
            "shortest_distances_api_calls",
            0,
        )
        == 0
    )


def test_shortcut_exact_evaluation_counter_and_rescue_validation() -> None:
    profiler = PerformanceProfiler(enabled=True)
    road = _road(profiler=profiler)
    selector = CandidateVehicleSelector(
        road,
        shortcut_mode="balanced-shortcut-v1",
        shortcut_candidate_ev_limit=1,
        shortcut_rescue_ev_limit=2,
    )
    selection = selector.select(
        parcel=_request(),
        vehicles=(_vehicle("v1"), _vehicle("v2")),
        current_time_s=0,
    )
    assert selector.exact_candidates(selection) == selection.shortlist
    assert selector.exact_candidates(selection, rescue=True) == selection.rescue
    counts = profiler.snapshot()["counts"]
    assert counts["shortcut_candidates_considered"] == 2
    assert counts["shortcut_candidates_shortlisted"] == 1
    assert counts["shortcut_rescue_candidates"] == 1
    assert counts["shortcut_exact_evaluated"] == 2

    with pytest.raises(ValueError, match="candidate.*positive"):
        CandidateVehicleSelector(
            _road(),
            shortcut_mode="balanced-shortcut-v1",
            shortcut_candidate_ev_limit=0,
            shortcut_rescue_ev_limit=1,
        )
    with pytest.raises(ValueError, match="rescue.*candidate"):
        CandidateVehicleSelector(
            _road(),
            shortcut_mode="balanced-shortcut-v1",
            shortcut_candidate_ev_limit=2,
            shortcut_rescue_ev_limit=1,
        )


def test_active_leg_shortcut_uses_locked_stop_for_geometry_bounds() -> None:
    road = _road()
    locked_stop = RouteStop(
        stop_id="drop:old",
        stop_type=StopType.DROPOFF,
        road_node_id="locked",
        parcel_id="old",
        station_id=None,
        deadline_s=None,
        load_delta=-1,
    )
    vehicle = replace(
        _vehicle(
            "v1",
            load_count=1,
            route_stops=(locked_stop,),
            onboard_parcel_ids=("old",),
            current_road_node_id="far",
            current_location=GeoPoint(longitude_deg=1.0, latitude_deg=30.0),
            status=VehicleStatus.EN_ROUTE,
        ),
        active_leg_target_stop_id=locked_stop.stop_id,
        active_leg_remaining_distance_km=0.1,
    )

    selection = CandidateVehicleSelector(
        road,
        shortcut_mode="balanced-shortcut-v1",
        shortcut_candidate_ev_limit=1,
        shortcut_rescue_ev_limit=1,
    ).select(
        parcel=_request(),
        vehicles=(vehicle,),
        current_time_s=0,
    )

    assert selection.shortlist == (vehicle,)


def test_active_leg_zero_effective_radius_keeps_locked_stop_candidate() -> None:
    road = _road()
    locked_stop = RouteStop(
        stop_id="drop:old",
        stop_type=StopType.DROPOFF,
        road_node_id="locked",
        parcel_id="old",
        station_id=None,
        deadline_s=None,
        load_delta=-1,
    )
    vehicle = replace(
        _vehicle(
            "v1",
            load_count=1,
            route_stops=(locked_stop,),
            onboard_parcel_ids=("old",),
            current_road_node_id="far",
            current_location=GeoPoint(longitude_deg=1.0, latitude_deg=30.0),
            status=VehicleStatus.EN_ROUTE,
            service_radius_km=0.1,
        ),
        active_leg_target_stop_id=locked_stop.stop_id,
        active_leg_remaining_distance_km=0.1,
    )

    selection = CandidateVehicleSelector(
        road,
        shortcut_mode="balanced-shortcut-v1",
        shortcut_candidate_ev_limit=1,
        shortcut_rescue_ev_limit=1,
    ).select(
        parcel=_request(road_node_id="locked", deadline_s=100),
        vehicles=(vehicle,),
        current_time_s=0,
    )

    assert selection.shortlist == (vehicle,)


def test_shortcut_spherical_chord_does_not_delete_direct_edge_boundaries() -> None:
    origin = GeoPoint(longitude_deg=0.0, latitude_deg=0.0)
    pickup = GeoPoint(longitude_deg=60.0, latitude_deg=60.0)
    chord_km = _earth_chord_km(origin, pickup)
    speed_km_per_s = 0.01
    graph = nx.Graph()
    graph.add_node("origin", x=origin.longitude_deg, y=origin.latitude_deg)
    graph.add_node("pickup", x=pickup.longitude_deg, y=pickup.latitude_deg)
    graph.add_edge("origin", "pickup", length_m=chord_km * 1_000.0)
    road = RoadNetwork(graph, source_cache_size=8)

    for service_radius_km, deadline_s in (
        (chord_km + 0.001, 2_000_000),
        (20_000.0, int(chord_km / speed_km_per_s) + 1),
    ):
        vehicle = _vehicle(
            "v1",
            current_road_node_id="origin",
            current_location=origin,
            service_radius_km=service_radius_km,
            speed_km_per_s=speed_km_per_s,
        )
        parcel = _request(
            road_node_id="pickup",
            deadline_s=deadline_s,
        )
        selection = CandidateVehicleSelector(
            road,
            shortcut_mode="balanced-shortcut-v1",
            shortcut_candidate_ev_limit=1,
            shortcut_rescue_ev_limit=1,
        ).select(
            parcel=parcel,
            vehicles=(vehicle,),
            current_time_s=0,
        )

        assert selection.shortlist == (vehicle,)
        assert InsertionPlanner(road).enumerate_feasible(
            parcel=parcel,
            vehicle=vehicle,
            current_time_s=0,
        )


def test_shortcut_query_tolerance_keeps_physical_boundary_candidate() -> None:
    origin = GeoPoint(longitude_deg=0.0, latitude_deg=0.0)
    pickup = GeoPoint(longitude_deg=0.003, latitude_deg=0.0)
    chord_km = _earth_chord_km(origin, pickup)
    speed_km_per_s = 0.01
    graph = nx.Graph()
    graph.add_node("origin", x=origin.longitude_deg, y=origin.latitude_deg)
    graph.add_node("pickup", x=pickup.longitude_deg, y=pickup.latitude_deg)
    graph.add_edge("origin", "pickup", length_m=chord_km * 1_000.0)
    road = RoadNetwork(graph, source_cache_size=8)
    vehicle = _vehicle(
        "v1",
        current_road_node_id="origin",
        current_location=origin,
        service_radius_km=chord_km - 5e-13,
        speed_km_per_s=speed_km_per_s,
    )
    parcel = _request(
        road_node_id="pickup",
        deadline_s=int(chord_km / speed_km_per_s) + 1,
    )

    selection = CandidateVehicleSelector(
        road,
        shortcut_mode="balanced-shortcut-v1",
        shortcut_candidate_ev_limit=1,
        shortcut_rescue_ev_limit=1,
    ).select(
        parcel=parcel,
        vehicles=(vehicle,),
        current_time_s=0,
    )

    assert selection.shortlist == (vehicle,)


def test_shortcut_kd_tree_bounds_route_prefix_scans() -> None:
    profiler = PerformanceProfiler(enabled=True)
    graph = nx.Graph()
    graph.add_node("pickup", x=0.0, y=30.0)
    vehicles = []
    for index in range(200):
        vehicle_id = f"ev-{index:03d}"
        longitude = index * 0.001
        graph.add_node(vehicle_id, x=longitude, y=30.0)
        vehicles.append(
            _vehicle(
                vehicle_id,
                current_road_node_id=vehicle_id,
                current_location=GeoPoint(
                    longitude_deg=longitude,
                    latitude_deg=30.0,
                ),
            )
        )
    road = RoadNetwork(graph, source_cache_size=8, profiler=profiler)

    selection = CandidateVehicleSelector(
        road,
        shortcut_mode="balanced-shortcut-v1",
        shortcut_candidate_ev_limit=64,
        shortcut_rescue_ev_limit=128,
    ).select(
        parcel=_request(),
        vehicles=tuple(vehicles),
        current_time_s=0,
    )

    counts = profiler.snapshot()["counts"]
    assert 0 < len(selection.expanded) < 128
    assert counts["shortcut_spatial_candidates"] < len(vehicles)
    assert (
        counts["shortcut_route_prefix_score_calls"]
        == len(selection.expanded)
    )
    assert counts["shortcut_route_prefix_score_calls"] < len(vehicles)


def test_shortcut_skips_near_capacity_invalids_before_rescue_survivor() -> None:
    road = _road()
    invalid_nearby = (
        _vehicle("v1", max_capacity=1),
        _vehicle("v2", max_capacity=1),
    )
    valid_after_invalids = _vehicle("v3", max_capacity=2)

    selection = CandidateVehicleSelector(
        road,
        shortcut_mode="balanced-shortcut-v1",
        shortcut_candidate_ev_limit=1,
        shortcut_rescue_ev_limit=1,
    ).select(
        parcel=_request(capacity_units=2),
        vehicles=invalid_nearby + (valid_after_invalids,),
        current_time_s=0,
    )

    assert selection.shortlist == (valid_after_invalids,)
    assert selection.rescue == ()


def test_routing_shortcut_defaults_are_profile_specific_and_snapshot_strict(
) -> None:
    config = ExperimentConfig()
    assert config.routing.shortcut_mode == "exact"
    assert config.routing.shortcut_candidate_ev_limit == 64
    assert config.routing.shortcut_rescue_ev_limit == 128

    for profile_name in ("formal_cd", "formal_cainiao"):
        formal_config = config_for_data_profile(profile_name)
        assert formal_config.routing.shortcut_mode == "balanced-shortcut-v1"
        assert formal_config.routing.shortcut_candidate_ev_limit == 64
        assert formal_config.routing.shortcut_rescue_ev_limit == 128

    snapshot = config.to_snapshot_dict()
    assert snapshot["routing"]["shortcut_mode"] == "exact"
    restored = ExperimentConfig.from_snapshot_dict(snapshot)
    assert restored.routing == config.routing

    incomplete_snapshot = json.loads(config.to_json())
    del incomplete_snapshot["routing"]["shortcut_mode"]
    with pytest.raises(ValueError, match="shortcut_mode"):
        ExperimentConfig.from_snapshot_dict(incomplete_snapshot)
    with pytest.raises(ValueError, match="missing configuration fields"):
        ExperimentConfig.from_external_json(json.dumps(incomplete_snapshot))

    old_snapshot = config.to_snapshot_dict()
    old_snapshot["schema_version"] = CONFIG_SCHEMA_VERSION - 1
    with pytest.raises(ValueError, match="unsupported config schema version"):
        ExperimentConfig.from_json(json.dumps(old_snapshot))

    with pytest.raises(ValueError, match="shortcut_mode"):
        CandidateVehicleSelector(_road(), shortcut_mode="balanced")

    resolved, overrides = _apply_set_overrides(
        config,
        (
            'routing.shortcut_mode="exact"',
            "routing.shortcut_candidate_ev_limit=4",
            "routing.shortcut_rescue_ev_limit=8",
        ),
    )
    assert resolved.routing.shortcut_mode == "exact"
    assert resolved.routing.shortcut_candidate_ev_limit == 4
    assert resolved.routing.shortcut_rescue_ev_limit == 8
    assert [item.field_path for item in overrides] == [
        "routing.shortcut_mode",
        "routing.shortcut_candidate_ev_limit",
        "routing.shortcut_rescue_ev_limit",
    ]
