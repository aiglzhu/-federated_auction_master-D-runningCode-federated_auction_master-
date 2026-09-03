"""Focused contracts for the shared private route shortcut."""

from __future__ import annotations

import networkx as nx
import pytest

from config import ExperimentConfig
from env.Domain import (
    GeoPoint,
    PickupPlanningRequest,
    RouteStop,
    StopType,
    VehicleSnapshot,
    VehicleStatus,
)
from env.utils.RoadNetwork import RoadNetwork
from env.utils.RouteUtils import CandidateVehicleSelector
from performance import PerformanceProfiler
from run_experiment import _apply_set_overrides


def _road(*, profiler: PerformanceProfiler | None = None) -> RoadNetwork:
    graph = nx.Graph()
    for node_id, longitude in (
        ("v1", 0.0),
        ("v2", 0.001),
        ("v3", 0.002),
        ("pickup", 0.003),
    ):
        graph.add_node(node_id, x=longitude, y=30.0)
    graph.add_edge("v1", "v2", length_m=100.0)
    graph.add_edge("v2", "v3", length_m=100.0)
    graph.add_edge("v3", "pickup", length_m=100.0)
    return RoadNetwork(graph, source_cache_size=8, profiler=profiler)


def _vehicle(
    vehicle_id: str,
    *,
    load_count: int = 0,
    route_stops: tuple[RouteStop, ...] = (),
    onboard_parcel_ids: tuple[str, ...] = (),
) -> VehicleSnapshot:
    location = {
        "v1": GeoPoint(longitude_deg=0.0, latitude_deg=30.0),
        "v2": GeoPoint(longitude_deg=0.001, latitude_deg=30.0),
        "v3": GeoPoint(longitude_deg=0.002, latitude_deg=30.0),
    }[vehicle_id]
    return VehicleSnapshot(
        vehicle_id=vehicle_id,
        platform_id="P1",
        current_road_node_id=vehicle_id,
        current_location=location,
        status=VehicleStatus.IDLE,
        max_capacity=2,
        speed_km_per_s=0.01,
        service_radius_km=10.0,
        load_count=load_count,
        route_version=0,
        route_stops=route_stops,
        onboard_parcel_ids=onboard_parcel_ids,
        active_leg_target_stop_id=None,
        active_leg_remaining_distance_km=0.0,
    )


def _request(*, capacity_units: int = 1) -> PickupPlanningRequest:
    return PickupPlanningRequest(
        parcel_id="new",
        origin_platform_id="P1",
        road_node_id="pickup",
        arrival_time_s=0,
        deadline_s=10_000,
        capacity_units=capacity_units,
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
        shortcut_mode="balanced",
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
        shortcut_mode="balanced",
        shortcut_candidate_ev_limit=1,
        shortcut_rescue_ev_limit=1,
    ).select(
        parcel=_request(),
        vehicles=(vehicle,),
        current_time_s=0,
    )

    assert selection.shortlist == (vehicle,)


def test_shortcut_exact_evaluation_counter_and_rescue_validation() -> None:
    profiler = PerformanceProfiler(enabled=True)
    road = _road(profiler=profiler)
    selector = CandidateVehicleSelector(
        road,
        shortcut_mode="balanced",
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
            shortcut_mode="balanced",
            shortcut_candidate_ev_limit=0,
            shortcut_rescue_ev_limit=1,
        )
    with pytest.raises(ValueError, match="rescue.*candidate"):
        CandidateVehicleSelector(
            _road(),
            shortcut_mode="balanced",
            shortcut_candidate_ev_limit=2,
            shortcut_rescue_ev_limit=1,
        )


def test_routing_shortcut_defaults_are_snapshot_and_override_visible() -> None:
    config = ExperimentConfig()
    assert config.routing.shortcut_mode == "balanced"
    assert config.routing.shortcut_candidate_ev_limit == 64
    assert config.routing.shortcut_rescue_ev_limit == 128

    snapshot = config.to_snapshot_dict()
    assert snapshot["routing"]["shortcut_mode"] == "balanced"
    restored = ExperimentConfig.from_snapshot_dict(snapshot)
    assert restored.routing == config.routing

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
