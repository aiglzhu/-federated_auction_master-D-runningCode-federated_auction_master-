from __future__ import annotations

from dataclasses import replace
from math import inf

import networkx as nx
import pytest

from env.Domain import (
    DecisionFrameRef,
    GeoPoint,
    PickupPlanningRequest,
    PlatformPlanningSnapshot,
    RouteInsertionOption,
    RouteStop,
    StopType,
    VehicleSnapshot,
    VehicleStatus,
)
from env.utils.GraphUtils import RoadNetwork
from env.utils.RouteUtils import (
    FeasibilityChecker,
    InsertionPlanner,
    RoutePlanningServiceImpl,
    RouteProjector,
)


def _point(node_id: str) -> GeoPoint:
    coordinates = {
        "station_west": (0.0, 0.0),
        "dropoff": (1.0, 0.0),
        "pickup": (2.0, 0.0),
        "station_east": (3.0, 0.0),
        "dead_end": (2.0, 1.0),
        "isolated": (4.0, 4.0),
    }
    longitude, latitude = coordinates[node_id]
    return GeoPoint(longitude_deg=longitude, latitude_deg=latitude)


def _pickup_stop(
    parcel_id: str,
    *,
    node_id: str = "pickup",
    deadline_s: int = 100,
    capacity_units: int = 1,
) -> RouteStop:
    return RouteStop(
        stop_id=f"pickup:{parcel_id}",
        stop_type=StopType.PICKUP,
        road_node_id=node_id,
        parcel_id=parcel_id,
        station_id=None,
        deadline_s=deadline_s,
        load_delta=capacity_units,
    )


def _dropoff_stop(
    parcel_id: str = "dropoff-1",
    *,
    node_id: str = "dropoff",
    capacity_units: int = 1,
) -> RouteStop:
    return RouteStop(
        stop_id=f"dropoff:{parcel_id}",
        stop_type=StopType.DROPOFF,
        road_node_id=node_id,
        parcel_id=parcel_id,
        station_id=None,
        deadline_s=None,
        load_delta=-capacity_units,
    )


def _return_stop(
    *,
    node_id: str = "station_east",
) -> RouteStop:
    return RouteStop(
        stop_id="return:S2",
        stop_type=StopType.STATION_RETURN,
        road_node_id=node_id,
        parcel_id=None,
        station_id="S2",
        deadline_s=None,
        load_delta=0,
    )


def _vehicle(
    *,
    status: VehicleStatus = VehicleStatus.IDLE,
    current_node_id: str = "station_west",
    max_capacity: int = 4,
    load_count: int = 0,
    route_version: int = 7,
    route_stops: tuple[RouteStop, ...] = (),
    onboard_parcel_ids: tuple[str, ...] = (),
    active_leg_target_stop_id: str | None = None,
    active_leg_remaining_distance_km: float = 0.0,
    speed_km_per_s: float = 0.01,
    service_radius_km: float = 10.0,
) -> VehicleSnapshot:
    return VehicleSnapshot(
        vehicle_id="P1-EV1",
        platform_id="P1",
        current_road_node_id=current_node_id,
        current_location=_point(current_node_id),
        status=status,
        max_capacity=max_capacity,
        load_count=load_count,
        route_version=route_version,
        route_stops=route_stops,
        onboard_parcel_ids=onboard_parcel_ids,
        active_leg_target_stop_id=active_leg_target_stop_id,
        active_leg_remaining_distance_km=active_leg_remaining_distance_km,
        speed_km_per_s=speed_km_per_s,
        service_radius_km=service_radius_km,
    )


def _request(
    *,
    parcel_id: str = "new-pickup",
    node_id: str = "pickup",
    arrival_time_s: int = 0,
    deadline_s: int = 100,
    capacity_units: int = 1,
) -> PickupPlanningRequest:
    return PickupPlanningRequest(
        parcel_id=parcel_id,
        origin_platform_id="P1",
        road_node_id=node_id,
        arrival_time_s=arrival_time_s,
        deadline_s=deadline_s,
        capacity_units=capacity_units,
    )


@pytest.fixture
def road_network(
    directed_road_graph: nx.MultiDiGraph,
) -> RoadNetwork:
    return RoadNetwork(directed_road_graph, source_cache_size=4)


def test_vehicle_snapshot_carries_exact_motion_and_service_parameters() -> None:
    stop = _dropoff_stop()

    vehicle = _vehicle(
        status=VehicleStatus.EN_ROUTE,
        route_stops=(stop,),
        load_count=1,
        onboard_parcel_ids=("dropoff-1",),
        active_leg_target_stop_id=stop.stop_id,
        active_leg_remaining_distance_km=0.075,
        speed_km_per_s=0.0125,
        service_radius_km=3.25,
    )

    assert vehicle.speed_km_per_s == pytest.approx(0.0125)
    assert vehicle.service_radius_km == pytest.approx(3.25)
    assert vehicle.active_leg_remaining_distance_km == pytest.approx(0.075)


def test_vehicle_active_leg_must_lock_the_first_route_stop() -> None:
    first = _dropoff_stop()
    second = _pickup_stop("accepted")

    with pytest.raises(ValueError, match="first|active-leg"):
        _vehicle(
            status=VehicleStatus.EN_ROUTE,
            route_stops=(first, second),
            load_count=1,
            onboard_parcel_ids=("dropoff-1",),
            active_leg_target_stop_id=second.stop_id,
            active_leg_remaining_distance_km=0.05,
        )


@pytest.mark.parametrize(
    ("target_stop_id", "remaining_distance_km"),
    ((None, 0.01), ("missing-stop", 0.01)),
)
def test_vehicle_active_leg_distance_and_target_are_consistent(
    target_stop_id: str | None,
    remaining_distance_km: float,
) -> None:
    with pytest.raises(ValueError, match="active-leg"):
        _vehicle(
            route_stops=(),
            active_leg_target_stop_id=target_stop_id,
            active_leg_remaining_distance_km=remaining_distance_km,
        )


def test_pickup_planning_request_validates_capacity_and_deadline() -> None:
    request = _request(capacity_units=2, arrival_time_s=10, deadline_s=10)

    assert request.capacity_units == 2

    with pytest.raises(ValueError, match="capacity"):
        _request(capacity_units=0)
    with pytest.raises(ValueError, match="deadline"):
        _request(arrival_time_s=11, deadline_s=10)


def test_route_insertion_evidence_uses_continuous_time_and_is_self_consistent() -> None:
    inserted_stop = _pickup_stop("new-pickup")

    option = RouteInsertionOption(
        parcel_id="new-pickup",
        vehicle_id="P1-EV1",
        insertion_index=0,
        extra_distance_km=0.1,
        projected_pickup_time_s=10.0 / 3.0,
        base_route_version=7,
        proposed_route_stops=(inserted_stop,),
        projected_arrival_times_s=(10.0 / 3.0,),
        projected_load_counts=(1,),
    )

    assert option.projected_pickup_time_s == pytest.approx(10.0 / 3.0)
    assert option.projected_arrival_times_s == pytest.approx((10.0 / 3.0,))


@pytest.mark.parametrize(
    "changes",
    (
        {
            "proposed_route_stops": (_pickup_stop("different-parcel"),),
        },
        {
            "projected_pickup_time_s": 4.0,
        },
        {
            "projected_arrival_times_s": (inf,),
        },
    ),
)
def test_route_insertion_rejects_identity_time_and_finite_evidence_mismatch(
    changes: dict[str, object],
) -> None:
    values: dict[str, object] = {
        "parcel_id": "new-pickup",
        "vehicle_id": "P1-EV1",
        "insertion_index": 0,
        "extra_distance_km": 0.1,
        "projected_pickup_time_s": 3.0,
        "base_route_version": 7,
        "proposed_route_stops": (_pickup_stop("new-pickup"),),
        "projected_arrival_times_s": (3.0,),
        "projected_load_counts": (1,),
    }
    values.update(changes)

    with pytest.raises(ValueError):
        RouteInsertionOption(**values)  # type: ignore[arg-type]


def test_route_insertion_rejects_non_monotonic_arrivals_and_load_deltas() -> None:
    first = _pickup_stop("new-pickup", node_id="dropoff")
    second = _pickup_stop("accepted", node_id="pickup")
    base_values = {
        "parcel_id": "new-pickup",
        "vehicle_id": "P1-EV1",
        "insertion_index": 0,
        "extra_distance_km": 0.3,
        "projected_pickup_time_s": 3.0,
        "base_route_version": 7,
        "proposed_route_stops": (first, second),
    }

    with pytest.raises(ValueError, match="arrival|time"):
        RouteInsertionOption(
            **base_values,
            projected_arrival_times_s=(3.0, 2.0),
            projected_load_counts=(1, 2),
        )
    with pytest.raises(ValueError, match="load"):
        RouteInsertionOption(
            **base_values,
            projected_arrival_times_s=(3.0, 4.0),
            projected_load_counts=(1, 1),
        )


def test_projector_uses_continuous_time_and_dropoff_has_no_deadline(
    road_network: RoadNetwork,
) -> None:
    route = (_dropoff_stop(),)
    vehicle = _vehicle(
        load_count=1,
        route_stops=route,
        onboard_parcel_ids=("dropoff-1",),
        speed_km_per_s=0.03,
    )

    projection = RouteProjector(road_network).project(
        vehicle=vehicle,
        route_stops=route,
        current_time_s=10,
    )

    assert projection is not None
    assert projection.route_stops == route
    assert projection.arrival_times_s == pytest.approx((10.0 + 10.0 / 3.0,))
    assert projection.load_counts == (0,)
    assert projection.total_distance_km == pytest.approx(0.1)


def test_new_pickup_is_feasible_at_exact_deadline_and_radius_boundary(
    road_network: RoadNetwork,
) -> None:
    vehicle = _vehicle(
        speed_km_per_s=0.01,
        service_radius_km=0.3,
    )

    options = InsertionPlanner(road_network).enumerate_feasible(
        parcel=_request(deadline_s=30),
        vehicle=vehicle,
        current_time_s=0,
    )

    assert len(options) == 1
    option = options[0]
    assert option.insertion_index == 0
    assert option.projected_pickup_time_s == pytest.approx(30.0)
    assert option.projected_pickup_time_s <= 30
    assert option.base_route_version == vehicle.route_version


def test_service_radius_uses_directed_road_distance(
    road_network: RoadNetwork,
) -> None:
    outside = _vehicle(service_radius_km=0.299)
    boundary = replace(outside, service_radius_km=0.3)
    planner = InsertionPlanner(road_network)
    request = _request(deadline_s=100)

    assert (
        planner.enumerate_feasible(
            parcel=request,
            vehicle=outside,
            current_time_s=0,
        )
        == ()
    )
    assert len(
        planner.enumerate_feasible(
            parcel=request,
            vehicle=boundary,
            current_time_s=0,
        )
    ) == 1


def test_capacity_is_checked_after_every_stop(
    road_network: RoadNetwork,
) -> None:
    existing_dropoff = _dropoff_stop(capacity_units=1)
    vehicle = _vehicle(
        max_capacity=3,
        load_count=2,
        route_stops=(existing_dropoff,),
        onboard_parcel_ids=("dropoff-1",),
    )

    options = InsertionPlanner(road_network).enumerate_feasible(
        parcel=_request(capacity_units=2),
        vehicle=vehicle,
        current_time_s=0,
    )

    assert tuple(option.insertion_index for option in options) == (1,)
    assert options[0].projected_load_counts == (1, 3)


def test_insertion_must_preserve_deadline_of_an_already_accepted_pickup(
    road_network: RoadNetwork,
) -> None:
    accepted = _pickup_stop("accepted", deadline_s=30)
    vehicle = _vehicle(
        max_capacity=3,
        route_stops=(accepted,),
        service_radius_km=1.0,
    )

    options = InsertionPlanner(road_network).enumerate_feasible(
        parcel=_request(node_id="station_east", deadline_s=200),
        vehicle=vehicle,
        current_time_s=0,
    )

    assert tuple(option.insertion_index for option in options) == (1,)
    option = options[0]
    accepted_index = next(
        index
        for index, stop in enumerate(option.proposed_route_stops)
        if stop.parcel_id == "accepted"
    )
    assert option.projected_arrival_times_s[accepted_index] <= 30


def test_active_leg_is_locked_and_uses_remaining_distance_not_stale_node(
    road_network: RoadNetwork,
) -> None:
    locked = _dropoff_stop()
    vehicle = _vehicle(
        status=VehicleStatus.EN_ROUTE,
        load_count=1,
        route_stops=(locked,),
        onboard_parcel_ids=("dropoff-1",),
        active_leg_target_stop_id=locked.stop_id,
        active_leg_remaining_distance_km=0.05,
        service_radius_km=0.25,
    )
    projector = RouteProjector(road_network)

    assert projector.current_to_node_distance_km(
        vehicle=vehicle,
        target_node_id="dropoff",
    ) == pytest.approx(0.05)
    assert projector.current_to_node_distance_km(
        vehicle=vehicle,
        target_node_id="pickup",
    ) == pytest.approx(0.25)

    options = InsertionPlanner(road_network).enumerate_feasible(
        parcel=_request(deadline_s=25),
        vehicle=vehicle,
        current_time_s=0,
    )

    assert tuple(option.insertion_index for option in options) == (1,)
    assert options[0].proposed_route_stops[0] is locked
    assert options[0].projected_pickup_time_s == pytest.approx(25.0)


def test_unreachable_pickup_has_no_insertion_candidate(
    road_network: RoadNetwork,
) -> None:
    options = InsertionPlanner(road_network).enumerate_feasible(
        parcel=_request(node_id="isolated", deadline_s=10_000),
        vehicle=_vehicle(service_radius_km=10_000.0),
        current_time_s=0,
    )

    assert options == ()


def test_returning_vehicle_has_no_pickup_candidate(
    road_network: RoadNetwork,
) -> None:
    station_return = _return_stop()
    vehicle = _vehicle(
        status=VehicleStatus.RETURNING,
        route_stops=(station_return,),
        active_leg_target_stop_id=station_return.stop_id,
        active_leg_remaining_distance_km=0.6,
    )

    options = InsertionPlanner(road_network).enumerate_feasible(
        parcel=_request(deadline_s=100),
        vehicle=vehicle,
        current_time_s=0,
    )

    assert options == ()


def test_planning_is_deterministic_and_does_not_mutate_canonical_route(
    road_network: RoadNetwork,
) -> None:
    canonical_route = (
        _dropoff_stop(),
        _pickup_stop("accepted", deadline_s=100),
    )
    vehicle = _vehicle(
        max_capacity=3,
        load_count=1,
        route_stops=canonical_route,
        onboard_parcel_ids=("dropoff-1",),
    )
    planner = InsertionPlanner(road_network)
    request = _request(node_id="station_east", deadline_s=200)

    first = planner.enumerate_feasible(
        parcel=request,
        vehicle=vehicle,
        current_time_s=0,
    )
    second = planner.enumerate_feasible(
        parcel=request,
        vehicle=vehicle,
        current_time_s=0,
    )

    assert first == second
    assert vehicle.route_stops is canonical_route
    assert vehicle.route_stops == canonical_route
    assert all(
        option.proposed_route_stops is not canonical_route for option in first
    )


def test_insertion_candidate_limit_keeps_exact_best_options(
    road_network: RoadNetwork,
) -> None:
    route = tuple(
        _dropoff_stop(f"dropoff-{index}")
        for index in range(3)
    )
    vehicle = _vehicle(
        max_capacity=4,
        load_count=3,
        route_stops=route,
        onboard_parcel_ids=tuple(
            f"dropoff-{index}" for index in range(3)
        ),
        service_radius_km=10.0,
    )
    request = _request(deadline_s=1_000)
    all_options = InsertionPlanner(road_network).enumerate_feasible(
        parcel=request,
        vehicle=vehicle,
        current_time_s=0,
    )

    limited_options = InsertionPlanner(
        road_network,
        insertion_candidate_limit=2,
    ).enumerate_feasible(
        parcel=request,
        vehicle=vehicle,
        current_time_s=0,
    )

    def priority(
        item: RouteInsertionOption,
    ) -> tuple[float, float, str, int]:
        return (
            item.extra_distance_km,
            item.projected_pickup_time_s,
            item.vehicle_id,
            item.insertion_index,
        )
    assert len(all_options) == 4
    assert limited_options == tuple(
        sorted(all_options, key=priority)[:2]
    )


@pytest.mark.parametrize("invalid_limit", (0, -1, True, 1.5))
def test_insertion_candidate_limit_must_be_a_positive_integer(
    road_network: RoadNetwork,
    invalid_limit: object,
) -> None:
    with pytest.raises(ValueError, match="candidate limit"):
        InsertionPlanner(
            road_network,
            insertion_candidate_limit=invalid_limit,  # type: ignore[arg-type]
        )


def test_stale_route_version_rejects_the_original_validated_option(
    road_network: RoadNetwork,
) -> None:
    vehicle = _vehicle(service_radius_km=0.3)
    parcel = _request(deadline_s=30)
    option = InsertionPlanner(road_network).enumerate_feasible(
        parcel=parcel,
        vehicle=vehicle,
        current_time_s=0,
    )[0]
    stale_vehicle = replace(vehicle, route_version=vehicle.route_version + 1)

    checker = FeasibilityChecker(road_network)

    assert not checker.is_feasible(
        vehicle=stale_vehicle,
        parcel=parcel,
        option=option,
        service_distance_km=0.3,
        current_time_s=0,
    )
    assert not checker.is_feasible(
        vehicle=replace(vehicle, load_count=1),
        parcel=parcel,
        option=option,
        service_distance_km=0.3,
        current_time_s=0,
    )
    assert not checker.is_feasible(
        vehicle=vehicle,
        parcel=parcel,
        option=option,
        service_distance_km=0.3,
        current_time_s=1,
    )


def test_checker_uses_recomputed_arrival_for_deadline_at_large_times(
    road_network: RoadNetwork,
) -> None:
    current_time_s = 10**15
    parcel = _request(
        arrival_time_s=current_time_s,
        deadline_s=current_time_s + 29,
    )
    stop = _pickup_stop(
        parcel.parcel_id,
        deadline_s=parcel.deadline_s,
    )
    forged_option = RouteInsertionOption(
        parcel_id=parcel.parcel_id,
        vehicle_id="P1-EV1",
        insertion_index=0,
        extra_distance_km=0.3,
        projected_pickup_time_s=float(parcel.deadline_s),
        base_route_version=7,
        proposed_route_stops=(stop,),
        projected_arrival_times_s=(float(parcel.deadline_s),),
        projected_load_counts=(1,),
    )

    assert not FeasibilityChecker(road_network).is_feasible(
        vehicle=_vehicle(service_radius_km=0.3),
        parcel=parcel,
        option=forged_option,
        service_distance_km=0.3,
        current_time_s=current_time_s,
    )


def test_unreachable_canonical_route_fails_fast_before_pickup_shortcuts(
    road_network: RoadNetwork,
) -> None:
    corrupt_route = (_pickup_stop("accepted", node_id="isolated"),)
    vehicle = _vehicle(
        route_stops=corrupt_route,
        service_radius_km=0.01,
    )

    with pytest.raises(ValueError, match="canonical.*unreachable"):
        InsertionPlanner(road_network).enumerate_feasible(
            parcel=_request(deadline_s=100),
            vehicle=vehicle,
            current_time_s=0,
        )


def test_cross_platform_pickup_request_is_route_plannable(
    road_network: RoadNetwork,
) -> None:
    cross_request = replace(
        _request(deadline_s=30),
        origin_platform_id="P2",
    )

    options = InsertionPlanner(road_network).enumerate_feasible(
        parcel=cross_request,
        vehicle=_vehicle(service_radius_km=0.3),
        current_time_s=0,
    )

    assert len(options) == 1
    assert options[0].parcel_id == cross_request.parcel_id


def test_directed_extra_distance_matches_manual_route_delta(
    road_network: RoadNetwork,
) -> None:
    existing = _dropoff_stop()
    vehicle = _vehicle(
        load_count=1,
        route_stops=(existing,),
        onboard_parcel_ids=("dropoff-1",),
        service_radius_km=1.0,
    )

    options = InsertionPlanner(road_network).enumerate_feasible(
        parcel=_request(node_id="station_east", deadline_s=200),
        vehicle=vehicle,
        current_time_s=0,
    )

    after_existing = next(
        option for option in options if option.insertion_index == 1
    )
    # Base is west -> dropoff = 0.1 km.  Appending the pickup adds the
    # directed dropoff -> pickup -> east path = 0.5 km.
    assert after_existing.extra_distance_km == pytest.approx(0.5)


def test_station_return_is_terminal_for_pickup_insertion(
    road_network: RoadNetwork,
) -> None:
    station_return = _return_stop()
    vehicle = _vehicle(
        route_stops=(station_return,),
        service_radius_km=1.0,
    )

    options = InsertionPlanner(road_network).enumerate_feasible(
        parcel=_request(deadline_s=100),
        vehicle=vehicle,
        current_time_s=0,
    )

    assert tuple(option.insertion_index for option in options) == (0,)
    assert options[0].proposed_route_stops[-1] is station_return


def test_route_planning_service_uses_frame_time_and_platform_state(
    road_network: RoadNetwork,
) -> None:
    vehicle = _vehicle(speed_km_per_s=0.01, service_radius_km=0.3)
    frame = DecisionFrameRef(
        environment_id="env-1",
        episode_id="episode-1",
        decision_frame_id="frame-1",
        current_time_s=5,
    )
    state = PlatformPlanningSnapshot(
        frame=frame,
        platform_id="P1",
        vehicles=(vehicle,),
    )
    service = RoutePlanningServiceImpl("P1", road_network)

    options = service.feasible_insertions(
        _request(arrival_time_s=5, deadline_s=35),
        state,
    )

    assert len(options) == 1
    assert options[0].projected_pickup_time_s == pytest.approx(35.0)
    assert options[0].vehicle_id == vehicle.vehicle_id


def test_route_planning_service_applies_one_global_candidate_limit(
    road_network: RoadNetwork,
) -> None:
    route = tuple(
        _dropoff_stop(f"dropoff-{index}")
        for index in range(3)
    )
    first = _vehicle(
        max_capacity=4,
        load_count=3,
        route_stops=route,
        onboard_parcel_ids=tuple(
            f"dropoff-{index}" for index in range(3)
        ),
    )
    second = replace(first, vehicle_id="P1-EV2")
    frame = DecisionFrameRef(
        environment_id="env-1",
        episode_id="episode-1",
        decision_frame_id="frame-1",
        current_time_s=0,
    )
    state = PlatformPlanningSnapshot(
        frame=frame,
        platform_id="P1",
        vehicles=(second, first),
    )
    service = RoutePlanningServiceImpl(
        "P1",
        road_network,
        insertion_candidate_limit=3,
    )

    options = service.feasible_insertions(
        _request(deadline_s=1_000),
        state,
    )

    assert len(options) == 3
    assert options == tuple(
        sorted(
            options,
            key=lambda item: (
                item.extra_distance_km,
                item.projected_pickup_time_s,
                item.vehicle_id,
                item.insertion_index,
            ),
        )
    )
