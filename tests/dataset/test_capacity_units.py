from __future__ import annotations

import pytest

from config import ExperimentConfig
from env.Domain import (
    GeoPoint,
    Parcel,
    ParcelType,
    Station,
    VehicleSnapshot,
    VehicleStatus,
)
from env.utils.DynamicsUtils import (
    StationArrival,
    StationDispatcher,
    StationDispatchTrigger,
    StationInventory,
    VehicleRuntimeState,
)


def _snapshot(
    *,
    load_count: int,
    onboard_parcel_ids: tuple[str, ...],
) -> VehicleSnapshot:
    return VehicleSnapshot(
        vehicle_id="P1-EV1",
        platform_id="P1",
        current_road_node_id="station-node",
        current_location=GeoPoint(longitude_deg=104.0, latitude_deg=30.0),
        status=VehicleStatus.IDLE,
        max_capacity=50,
        speed_km_per_s=0.01,
        service_radius_km=10.0,
        load_count=load_count,
        route_version=0,
        route_stops=(),
        onboard_parcel_ids=onboard_parcel_ids,
        active_leg_target_stop_id=None,
        active_leg_remaining_distance_km=0.0,
    )


def _dropoff(parcel_id: str, capacity_units: int, arrival_time_s: int) -> Parcel:
    return Parcel(
        parcel_id=parcel_id,
        parcel_type=ParcelType.DROPOFF,
        origin_platform_id="P1",
        road_node_id=f"node-{parcel_id}",
        location=GeoPoint(longitude_deg=104.1, latitude_deg=30.1),
        region_id="R1",
        arrival_time_s=arrival_time_s,
        deadline_s=None,
        fare_amount=0.0,
        dispatch_station_id="S1",
        capacity_units=capacity_units,
    )


def test_vehicle_runtime_load_is_sum_of_capacity_units() -> None:
    state = VehicleRuntimeState(
        snapshot=_snapshot(load_count=7, onboard_parcel_ids=("parcel",)),
        onboard_pickup_parcel_ids=("parcel",),
        onboard_dropoff_parcel_ids=(),
        onboard_pickup_capacity_units=(7,),
    )

    assert state.snapshot.load_count == 7
    assert state.onboard_pickup_capacity_units == (7,)
    with pytest.raises(ValueError, match="onboard capacity units"):
        VehicleRuntimeState(
            snapshot=_snapshot(load_count=7, onboard_parcel_ids=("parcel",)),
            onboard_pickup_parcel_ids=("parcel",),
            onboard_dropoff_parcel_ids=(),
            onboard_pickup_capacity_units=(6,),
        )


def test_station_load_target_is_capacity_units_not_parcel_count() -> None:
    inventory = StationInventory()
    for parcel in (
        _dropoff("p9", 9, 0),
        _dropoff("p8", 8, 1),
        _dropoff("p7", 7, 2),
    ):
        inventory.enqueue(parcel)
    station = Station(
        station_id="S1",
        region_id="R1",
        road_node_id="station-node",
        location=GeoPoint(longitude_deg=104.0, latitude_deg=30.0),
    )
    vehicle = VehicleRuntimeState(
        snapshot=_snapshot(load_count=0, onboard_parcel_ids=()),
        onboard_pickup_parcel_ids=(),
        onboard_dropoff_parcel_ids=(),
    )

    transition = StationDispatcher(
        inventory=inventory,
        dropoff_load_target=20,
    ).dispatch(
        arrivals=(
            StationArrival(
                vehicle=vehicle,
                station=station,
                arrival_time_s=10,
                trigger=StationDispatchTrigger.INITIALIZATION,
            ),
        )
    )[0]

    assert transition.vehicle.snapshot.load_count == 17
    assert transition.vehicle.onboard_dropoff_parcel_ids == ("p9", "p8")
    assert transition.vehicle.onboard_dropoff_capacity_units == (9, 8)
    assert inventory.queued_parcel_ids(
        station_id="S1",
        origin_platform_id="P1",
    ) == ("p7",)


def test_default_fleet_uses_fifty_capacity_units() -> None:
    config = ExperimentConfig()

    assert config.ev.vehicle_capacity == 50
    assert config.ev.dropoff_load_target == 50
