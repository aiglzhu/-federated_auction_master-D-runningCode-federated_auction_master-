from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import networkx as nx
import pytest

from env.Domain import (
    GeoPoint,
    Parcel,
    ParcelType,
    RouteStop,
    Station,
    StopType,
    VehicleSnapshot,
    VehicleStatus,
)
from env.utils.DynamicsUtils import (
    DynamicsEventType,
    StationArrival,
    StationDispatchTrigger,
    StationDispatcher,
    StationInventory,
    VehicleDynamics,
    VehicleRuntimeState,
)
from env.utils.GraphUtils import RoadNetwork, StationIndex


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
    return GeoPoint(
        longitude_deg=longitude,
        latitude_deg=latitude,
    )


def _dropoff(
    parcel_id: str,
    *,
    platform_id: str = "P1",
    station_id: str = "S-east",
    node_id: str = "dropoff",
    arrival_time_s: int = 0,
) -> Parcel:
    return Parcel(
        parcel_id=parcel_id,
        parcel_type=ParcelType.DROPOFF,
        origin_platform_id=platform_id,
        road_node_id=node_id,
        location=_point(node_id),
        region_id="R1",
        arrival_time_s=arrival_time_s,
        deadline_s=None,
        fare_amount=1.0,
        dispatch_station_id=station_id,
    )


def _pickup(
    parcel_id: str,
    *,
    platform_id: str = "P1",
    node_id: str = "pickup",
    arrival_time_s: int = 0,
    deadline_s: int = 1_000,
) -> Parcel:
    return Parcel(
        parcel_id=parcel_id,
        parcel_type=ParcelType.PICKUP,
        origin_platform_id=platform_id,
        road_node_id=node_id,
        location=_point(node_id),
        region_id="R1",
        arrival_time_s=arrival_time_s,
        deadline_s=deadline_s,
        fare_amount=1.0,
        dispatch_station_id=None,
    )


def _dropoff_stop(
    parcel_id: str,
    *,
    node_id: str = "dropoff",
) -> RouteStop:
    return RouteStop(
        stop_id=f"dropoff:{parcel_id}",
        stop_type=StopType.DROPOFF,
        road_node_id=node_id,
        parcel_id=parcel_id,
        station_id=None,
        deadline_s=None,
        load_delta=-1,
    )


def _pickup_stop(
    parcel_id: str,
    *,
    node_id: str = "pickup",
    deadline_s: int = 1_000,
) -> RouteStop:
    return RouteStop(
        stop_id=f"pickup:{parcel_id}",
        stop_type=StopType.PICKUP,
        road_node_id=node_id,
        parcel_id=parcel_id,
        station_id=None,
        deadline_s=deadline_s,
        load_delta=1,
    )


def _station_stop(station: Station) -> RouteStop:
    return RouteStop(
        stop_id=f"station-return:{station.station_id}",
        stop_type=StopType.STATION_RETURN,
        road_node_id=station.road_node_id,
        parcel_id=None,
        station_id=station.station_id,
        deadline_s=None,
        load_delta=0,
    )


def _runtime_vehicle(
    *,
    vehicle_id: str = "P1-EV1",
    platform_id: str = "P1",
    current_node_id: str = "station_west",
    status: VehicleStatus = VehicleStatus.IDLE,
    max_capacity: int = 3,
    load_count: int = 0,
    route_version: int = 7,
    route_stops: tuple[RouteStop, ...] = (),
    onboard_pickup_ids: tuple[str, ...] = (),
    onboard_dropoff_ids: tuple[str, ...] = (),
    active_leg_target_stop_id: str | None = None,
    active_leg_remaining_distance_km: float = 0.0,
    speed_km_per_s: float = 0.01,
) -> VehicleRuntimeState:
    onboard_ids = onboard_pickup_ids + onboard_dropoff_ids
    return VehicleRuntimeState(
        snapshot=VehicleSnapshot(
            vehicle_id=vehicle_id,
            platform_id=platform_id,
            current_road_node_id=current_node_id,
            current_location=_point(current_node_id),
            status=status,
            max_capacity=max_capacity,
            speed_km_per_s=speed_km_per_s,
            service_radius_km=10.0,
            load_count=load_count,
            route_version=route_version,
            route_stops=route_stops,
            onboard_parcel_ids=onboard_ids,
            active_leg_target_stop_id=active_leg_target_stop_id,
            active_leg_remaining_distance_km=(
                active_leg_remaining_distance_km
            ),
        ),
        onboard_pickup_parcel_ids=onboard_pickup_ids,
        onboard_dropoff_parcel_ids=onboard_dropoff_ids,
    )


@pytest.fixture
def road_network(
    directed_road_graph: nx.MultiDiGraph,
) -> RoadNetwork:
    return RoadNetwork(directed_road_graph, source_cache_size=4)


@pytest.fixture
def stations(
    road_network: RoadNetwork,
) -> tuple[Station, Station]:
    return (
        Station(
            station_id="S-west",
            region_id="R1",
            road_node_id="station_west",
            location=road_network.location("station_west"),
        ),
        Station(
            station_id="S-east",
            region_id="R2",
            road_node_id="station_east",
            location=road_network.location("station_east"),
        ),
    )


@pytest.fixture
def station_index(
    road_network: RoadNetwork,
    stations: tuple[Station, Station],
) -> StationIndex:
    return StationIndex(stations=stations, road_network=road_network)


@pytest.fixture
def dynamics(
    road_network: RoadNetwork,
    station_index: StationIndex,
) -> VehicleDynamics:
    return VehicleDynamics(
        road_network=road_network,
        station_index=station_index,
    )


def test_active_leg_movement_is_exact_and_emits_arrival_once(
    dynamics: VehicleDynamics,
) -> None:
    stop = _dropoff_stop("D1")
    original = _runtime_vehicle(
        status=VehicleStatus.EN_ROUTE,
        load_count=1,
        route_stops=(stop,),
        onboard_dropoff_ids=("D1",),
        active_leg_target_stop_id=stop.stop_id,
        active_leg_remaining_distance_km=0.1,
    )

    partial = dynamics.advance_active_leg(
        vehicle=original,
        start_time_s=10.0,
        elapsed_time_s=4.0,
    )

    assert partial.vehicle.snapshot.active_leg_remaining_distance_km == (
        pytest.approx(0.06)
    )
    assert partial.vehicle.snapshot.current_road_node_id == "station_west"
    assert partial.vehicle.snapshot.route_stops == (stop,)
    assert partial.vehicle.snapshot.route_version == original.snapshot.route_version
    assert partial.events == ()
    assert original.snapshot.active_leg_remaining_distance_km == pytest.approx(0.1)

    arrived = dynamics.advance_active_leg(
        vehicle=partial.vehicle,
        start_time_s=14.0,
        elapsed_time_s=6.0,
    )

    assert arrived.vehicle.snapshot.current_road_node_id == "dropoff"
    assert arrived.vehicle.snapshot.current_location == _point("dropoff")
    assert arrived.vehicle.snapshot.active_leg_target_stop_id is None
    assert arrived.vehicle.snapshot.active_leg_remaining_distance_km == 0.0
    assert arrived.vehicle.snapshot.route_stops == (stop,)
    assert tuple(event.event_type for event in arrived.events) == (
        DynamicsEventType.ROUTE_STOP_ARRIVED,
    )
    assert arrived.events[0].event_time_s == pytest.approx(20.0)


def test_station_active_leg_emits_explicit_station_arrival(
    dynamics: VehicleDynamics,
    stations: tuple[Station, Station],
) -> None:
    _, east = stations
    stop = _station_stop(east)
    returning = _runtime_vehicle(
        current_node_id="pickup",
        status=VehicleStatus.RETURNING,
        max_capacity=2,
        load_count=2,
        route_stops=(stop,),
        onboard_pickup_ids=("U0", "U1"),
        active_leg_target_stop_id=stop.stop_id,
        active_leg_remaining_distance_km=0.3,
    )

    arrived = dynamics.advance_active_leg(
        vehicle=returning,
        start_time_s=20.0,
        elapsed_time_s=30.0,
    )

    assert arrived.events[0].event_type is DynamicsEventType.STATION_ARRIVED
    assert arrived.events[0].station_id == east.station_id


def test_dropoff_delivery_releases_capacity_and_pickup_collection_occupies_it(
    dynamics: VehicleDynamics,
) -> None:
    dropoff = _dropoff("D1")
    dropoff_stop = _dropoff_stop("D1")
    carrying = _runtime_vehicle(
        current_node_id="dropoff",
        status=VehicleStatus.EN_ROUTE,
        max_capacity=3,
        load_count=2,
        route_stops=(dropoff_stop,),
        onboard_pickup_ids=("already-collected",),
        onboard_dropoff_ids=("D1",),
    )

    delivered = dynamics.complete_next_stop(
        vehicle=carrying,
        parcel=dropoff,
        event_time_s=20.0,
    )

    assert delivered.vehicle.snapshot.load_count == 1
    assert delivered.vehicle.onboard_dropoff_parcel_ids == ()
    assert delivered.vehicle.onboard_pickup_parcel_ids == (
        "already-collected",
    )
    assert delivered.vehicle.snapshot.route_stops == ()
    assert delivered.vehicle.snapshot.route_version == 8
    assert delivered.events[0].event_type is DynamicsEventType.DROPOFF_DELIVERED
    assert carrying.snapshot.load_count == 2
    assert carrying.snapshot.route_stops == (dropoff_stop,)

    pickup = _pickup("U1")
    pickup_stop = _pickup_stop("U1")
    empty = _runtime_vehicle(
        current_node_id="pickup",
        status=VehicleStatus.EN_ROUTE,
        max_capacity=3,
        route_stops=(pickup_stop,),
    )

    collected = dynamics.complete_next_stop(
        vehicle=empty,
        parcel=pickup,
        event_time_s=21.0,
    )

    assert collected.vehicle.snapshot.load_count == 1
    assert collected.vehicle.onboard_pickup_parcel_ids == ("U1",)
    assert collected.vehicle.snapshot.onboard_parcel_ids == ("U1",)
    assert collected.events[0].event_type is DynamicsEventType.PICKUP_COLLECTED


def test_vehicle_cannot_complete_another_platforms_dropoff(
    dynamics: VehicleDynamics,
) -> None:
    stop = _dropoff_stop("P2-D1")
    vehicle = _runtime_vehicle(
        current_node_id="dropoff",
        status=VehicleStatus.EN_ROUTE,
        load_count=1,
        route_stops=(stop,),
        onboard_dropoff_ids=("P2-D1",),
    )

    with pytest.raises(ValueError, match="platform|origin"):
        dynamics.complete_next_stop(
            vehicle=vehicle,
            parcel=_dropoff("P2-D1", platform_id="P2"),
            event_time_s=20.0,
        )


def test_pickup_completion_revalidates_location_deadline_and_arrival(
    dynamics: VehicleDynamics,
) -> None:
    stop = _pickup_stop("U1", deadline_s=100)
    vehicle = _runtime_vehicle(
        current_node_id="pickup",
        status=VehicleStatus.EN_ROUTE,
        route_stops=(stop,),
    )

    with pytest.raises(ValueError, match="road node|location"):
        dynamics.complete_next_stop(
            vehicle=vehicle,
            parcel=_pickup("U1", node_id="dropoff", deadline_s=100),
            event_time_s=50.0,
        )
    with pytest.raises(ValueError, match="deadline"):
        dynamics.complete_next_stop(
            vehicle=vehicle,
            parcel=_pickup("U1", deadline_s=200),
            event_time_s=50.0,
        )
    with pytest.raises(ValueError, match="arrival|arrived"):
        dynamics.complete_next_stop(
            vehicle=vehicle,
            parcel=_pickup(
                "U1",
                arrival_time_s=60,
                deadline_s=100,
            ),
            event_time_s=50.0,
        )


@pytest.mark.parametrize(
    (
        "max_capacity",
        "onboard_dropoff_ids",
        "remaining_stops",
        "expected_status",
    ),
    (
        (3, (), (), VehicleStatus.IDLE),
        (
            2,
            ("D1",),
            (_dropoff_stop("D1"),),
            VehicleStatus.EN_ROUTE,
        ),
    ),
)
def test_vehicle_does_not_return_unless_full_and_free_of_dropoffs(
    dynamics: VehicleDynamics,
    max_capacity: int,
    onboard_dropoff_ids: tuple[str, ...],
    remaining_stops: tuple[RouteStop, ...],
    expected_status: VehicleStatus,
) -> None:
    pickup = _pickup("U1")
    pickup_stop = _pickup_stop("U1")
    original_load = len(onboard_dropoff_ids)
    vehicle = _runtime_vehicle(
        current_node_id="pickup",
        status=VehicleStatus.EN_ROUTE,
        max_capacity=max_capacity,
        load_count=original_load,
        route_stops=(pickup_stop,) + remaining_stops,
        onboard_dropoff_ids=onboard_dropoff_ids,
    )

    result = dynamics.complete_next_stop(
        vehicle=vehicle,
        parcel=pickup,
        event_time_s=20.0,
    )

    assert result.vehicle.snapshot.status is expected_status
    assert all(
        stop.stop_type is not StopType.STATION_RETURN
        for stop in result.vehicle.snapshot.route_stops
    )


def test_full_vehicle_returns_to_nearest_global_station_across_region(
    dynamics: VehicleDynamics,
) -> None:
    pickup = _pickup("U1")
    pickup_stop = _pickup_stop("U1")
    vehicle = _runtime_vehicle(
        current_node_id="pickup",
        status=VehicleStatus.EN_ROUTE,
        max_capacity=2,
        load_count=1,
        route_stops=(pickup_stop,),
        onboard_pickup_ids=("U0",),
    )

    result = dynamics.complete_next_stop(
        vehicle=vehicle,
        parcel=pickup,
        event_time_s=20.0,
    )

    assert result.vehicle.snapshot.status is VehicleStatus.RETURNING
    assert result.vehicle.snapshot.load_count == 2
    assert result.vehicle.onboard_dropoff_parcel_ids == ()
    assert len(result.vehicle.snapshot.route_stops) == 1
    return_stop = result.vehicle.snapshot.route_stops[0]
    assert return_stop.stop_type is StopType.STATION_RETURN
    assert return_stop.station_id == "S-east"
    assert return_stop.road_node_id == "station_east"
    assert tuple(event.event_type for event in result.events) == (
        DynamicsEventType.PICKUP_COLLECTED,
        DynamicsEventType.STATION_RETURN_STARTED,
    )


def test_station_inventory_is_partitioned_by_station_and_origin_platform() -> None:
    inventory = StationInventory()
    inventory.enqueue(
        _dropoff(
            "P1-late",
            platform_id="P1",
            station_id="S-east",
            arrival_time_s=20,
        )
    )
    inventory.enqueue(
        _dropoff(
            "P2-early",
            platform_id="P2",
            station_id="S-east",
            arrival_time_s=1,
        )
    )
    inventory.enqueue(
        _dropoff(
            "P1-west",
            platform_id="P1",
            station_id="S-west",
            arrival_time_s=0,
        )
    )
    inventory.enqueue(
        _dropoff(
            "P1-early",
            platform_id="P1",
            station_id="S-east",
            arrival_time_s=2,
        )
    )

    assert inventory.queued_parcel_ids(
        station_id="S-east",
        origin_platform_id="P1",
    ) == ("P1-early", "P1-late")
    assert inventory.queued_parcel_ids(
        station_id="S-east",
        origin_platform_id="P2",
    ) == ("P2-early",)
    assert inventory.queued_parcel_ids(
        station_id="S-west",
        origin_platform_id="P1",
    ) == ("P1-west",)


def test_station_arrival_atomically_unloads_then_loads_own_fcfs_and_departs(
    stations: tuple[Station, Station],
) -> None:
    _, east = stations
    inventory = StationInventory()
    for parcel in (
        _dropoff(
            "P1-z",
            platform_id="P1",
            station_id=east.station_id,
            arrival_time_s=90,
        ),
        _dropoff(
            "P2-first",
            platform_id="P2",
            station_id=east.station_id,
            arrival_time_s=1,
        ),
        _dropoff(
            "P1-first",
            platform_id="P1",
            station_id=east.station_id,
            arrival_time_s=80,
        ),
        _dropoff(
            "P1-a",
            platform_id="P1",
            station_id=east.station_id,
            arrival_time_s=90,
        ),
    ):
        inventory.enqueue(parcel)
    dispatcher = StationDispatcher(
        inventory=inventory,
        dropoff_load_target=2,
    )
    returning = _runtime_vehicle(
        current_node_id=east.road_node_id,
        status=VehicleStatus.RETURNING,
        max_capacity=3,
        load_count=2,
        route_stops=(_station_stop(east),),
        onboard_pickup_ids=("cross-pickup", "local-pickup"),
    )

    (result,) = dispatcher.dispatch(
        arrivals=(
            StationArrival(
                vehicle=returning,
                station=east,
                arrival_time_s=100.0,
                trigger=StationDispatchTrigger.STATION_ARRIVED,
            ),
        )
    )

    assert tuple(event.event_type for event in result.events) == (
        DynamicsEventType.PICKUP_UNLOADED,
        DynamicsEventType.PICKUP_UNLOADED,
        DynamicsEventType.DROPOFF_LOADED,
        DynamicsEventType.DROPOFF_LOADED,
        DynamicsEventType.STATION_DEPARTED,
    )
    assert tuple(
        event.parcel_id
        for event in result.events
        if event.event_type is DynamicsEventType.PICKUP_UNLOADED
    ) == ("cross-pickup", "local-pickup")
    assert tuple(
        event.parcel_id
        for event in result.events
        if event.event_type is DynamicsEventType.DROPOFF_LOADED
    ) == ("P1-first", "P1-a")
    assert result.vehicle.onboard_pickup_parcel_ids == ()
    assert result.vehicle.onboard_dropoff_parcel_ids == (
        "P1-first",
        "P1-a",
    )
    assert result.vehicle.snapshot.load_count == 2
    assert result.vehicle.snapshot.status is VehicleStatus.EN_ROUTE
    assert tuple(
        stop.parcel_id for stop in result.vehicle.snapshot.route_stops
    ) == ("P1-first", "P1-a")
    assert inventory.queued_parcel_ids(
        station_id=east.station_id,
        origin_platform_id="P1",
    ) == ("P1-z",)
    assert inventory.queued_parcel_ids(
        station_id=east.station_id,
        origin_platform_id="P2",
    ) == ("P2-first",)
    assert "cross-pickup" not in inventory.all_queued_parcel_ids()
    assert "local-pickup" not in inventory.all_queued_parcel_ids()
    assert result.vehicle.snapshot.route_version == 8
    assert returning.snapshot.route_version == 7
    assert returning.snapshot.route_stops == (_station_stop(east),)


def test_empty_station_departure_is_idle_and_later_arrival_does_not_wake_it(
    stations: tuple[Station, Station],
) -> None:
    _, east = stations
    inventory = StationInventory()
    dispatcher = StationDispatcher(
        inventory=inventory,
        dropoff_load_target=2,
    )
    returning = _runtime_vehicle(
        current_node_id=east.road_node_id,
        status=VehicleStatus.RETURNING,
        max_capacity=3,
        load_count=1,
        route_stops=(_station_stop(east),),
        onboard_pickup_ids=("U1",),
    )

    (departed,) = dispatcher.dispatch(
        arrivals=(
            StationArrival(
                vehicle=returning,
                station=east,
                arrival_time_s=100.0,
                trigger=StationDispatchTrigger.STATION_ARRIVED,
            ),
        )
    )

    assert tuple(event.event_type for event in departed.events) == (
        DynamicsEventType.PICKUP_UNLOADED,
        DynamicsEventType.STATION_DEPARTED,
    )
    assert departed.vehicle.snapshot.status is VehicleStatus.IDLE
    assert departed.vehicle.snapshot.load_count == 0
    assert departed.vehicle.snapshot.route_stops == ()
    frozen_departed_vehicle = departed.vehicle
    frozen_departure_events = departed.events

    inventory.enqueue(
        _dropoff(
            "later-at-same-boundary",
            platform_id="P1",
            station_id=east.station_id,
            arrival_time_s=100,
        )
    )

    assert departed.vehicle is frozen_departed_vehicle
    assert departed.events is frozen_departure_events
    assert departed.vehicle.snapshot.status is VehicleStatus.IDLE
    assert departed.vehicle.snapshot.route_stops == ()
    assert inventory.queued_parcel_ids(
        station_id=east.station_id,
        origin_platform_id="P1",
    ) == ("later-at-same-boundary",)
    assert set(StationDispatchTrigger) == {
        StationDispatchTrigger.INITIALIZATION,
        StationDispatchTrigger.STATION_ARRIVED,
    }


def test_station_dispatch_requires_a_real_arrival_event(
    stations: tuple[Station, Station],
) -> None:
    _, east = stations
    return_stop = _station_stop(east)
    moving = _runtime_vehicle(
        current_node_id=east.road_node_id,
        status=VehicleStatus.RETURNING,
        max_capacity=2,
        load_count=1,
        route_stops=(return_stop,),
        onboard_pickup_ids=("U1",),
        active_leg_target_stop_id=return_stop.stop_id,
        active_leg_remaining_distance_km=0.1,
    )

    with pytest.raises(ValueError, match="active leg|arriv"):
        StationArrival(
            vehicle=moving,
            station=east,
            arrival_time_s=100.0,
            trigger=StationDispatchTrigger.STATION_ARRIVED,
        )
    with pytest.raises(ValueError, match="trigger"):
        StationArrival(
            vehicle=replace(
                moving,
                snapshot=replace(
                    moving.snapshot,
                    active_leg_target_stop_id=None,
                    active_leg_remaining_distance_km=0.0,
                ),
            ),
            station=east,
            arrival_time_s=100.0,
            trigger="station_arrived",  # type: ignore[arg-type]
        )


def test_runtime_state_rejects_unit_capacity_load_mismatch() -> None:
    with pytest.raises(ValueError, match="load"):
        _runtime_vehicle(
            load_count=2,
            onboard_pickup_ids=("U1",),
        )


def test_initialization_can_load_released_dropoff_then_depart(
    stations: tuple[Station, Station],
) -> None:
    west, _ = stations
    inventory = StationInventory()
    inventory.enqueue(
        _dropoff(
            "available-at-start",
            platform_id="P1",
            station_id=west.station_id,
            arrival_time_s=100,
        )
    )
    dispatcher = StationDispatcher(
        inventory=inventory,
        dropoff_load_target=2,
    )
    initial_vehicle = _runtime_vehicle(
        current_node_id=west.road_node_id,
        status=VehicleStatus.IDLE,
        max_capacity=3,
    )

    (result,) = dispatcher.dispatch(
        arrivals=(
            StationArrival(
                vehicle=initial_vehicle,
                station=west,
                arrival_time_s=100.0,
                trigger=StationDispatchTrigger.INITIALIZATION,
            ),
        )
    )

    assert tuple(event.event_type for event in result.events) == (
        DynamicsEventType.DROPOFF_LOADED,
        DynamicsEventType.STATION_DEPARTED,
    )
    assert result.vehicle.snapshot.status is VehicleStatus.EN_ROUTE
    assert result.vehicle.snapshot.load_count == 1
    assert result.vehicle.onboard_dropoff_parcel_ids == (
        "available-at-start",
    )


def test_simultaneous_station_arrivals_use_vehicle_id_tiebreak(
    stations: tuple[Station, Station],
) -> None:
    west, _ = stations
    inventory = StationInventory()
    inventory.enqueue(
        _dropoff(
            "only-dropoff",
            platform_id="P1",
            station_id=west.station_id,
            arrival_time_s=0,
        )
    )
    dispatcher = StationDispatcher(
        inventory=inventory,
        dropoff_load_target=1,
    )
    later_id = _runtime_vehicle(
        vehicle_id="P1-EV2",
        current_node_id=west.road_node_id,
    )
    earlier_id = _runtime_vehicle(
        vehicle_id="P1-EV1",
        current_node_id=west.road_node_id,
    )

    results = dispatcher.dispatch(
        arrivals=(
            StationArrival(
                vehicle=later_id,
                station=west,
                arrival_time_s=100.0,
                trigger=StationDispatchTrigger.INITIALIZATION,
            ),
            StationArrival(
                vehicle=earlier_id,
                station=west,
                arrival_time_s=100.0,
                trigger=StationDispatchTrigger.INITIALIZATION,
            ),
        )
    )

    assert tuple(
        result.vehicle.snapshot.vehicle_id for result in results
    ) == ("P1-EV1", "P1-EV2")
    assert results[0].vehicle.onboard_dropoff_parcel_ids == (
        "only-dropoff",
    )
    assert results[1].vehicle.onboard_dropoff_parcel_ids == ()
    assert results[1].vehicle.snapshot.status is VehicleStatus.IDLE


def test_route_state_and_event_evidence_are_immutable(
    dynamics: VehicleDynamics,
) -> None:
    pickup = _pickup("U1")
    stop = _pickup_stop("U1")
    original = _runtime_vehicle(
        current_node_id="pickup",
        status=VehicleStatus.EN_ROUTE,
        max_capacity=3,
        route_stops=(stop,),
    )

    result = dynamics.complete_next_stop(
        vehicle=original,
        parcel=pickup,
        event_time_s=20.0,
    )

    assert isinstance(result.vehicle.snapshot.route_stops, tuple)
    assert isinstance(result.events, tuple)
    assert original.snapshot.route_stops == (stop,)
    assert original.snapshot.route_version == 7
    assert result.vehicle.snapshot.route_version == 8
    assert all(
        event.route_version == result.vehicle.snapshot.route_version
        for event in result.events
    )
    with pytest.raises(FrozenInstanceError):
        result.vehicle.onboard_pickup_parcel_ids = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        result.events[0].parcel_id = "changed"  # type: ignore[misc]
