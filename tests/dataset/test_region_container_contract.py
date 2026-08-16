"""Region-as-spatial-container contract: fleet placement and quota selection."""

from __future__ import annotations

from dataclasses import replace

import networkx as nx
import pytest

from config import synthetic_experiment_config
from env.Domain import GeoPoint, ParcelType, Station
from env.Environment import _generate_initial_vehicles
from env.utils.GraphUtils import RoadNetwork, StationIndex
from env.utils.TaskUtils import (
    CanonicalOrder,
    _LocatedCandidate,
    _assign_globally,
)


def _two_region_world() -> tuple[RoadNetwork, StationIndex]:
    graph = nx.Graph()
    graph.add_node("n0", x=104.0, y=30.0)
    graph.add_node("n1", x=104.01, y=30.0)
    graph.add_edge("n0", "n1", length_m=900.0)
    road = RoadNetwork(graph, source_cache_size=4)
    station_index = StationIndex(
        stations=(
            Station(
                station_id="S1",
                region_id="R1",
                road_node_id="n0",
                location=GeoPoint(longitude_deg=104.0, latitude_deg=30.0),
            ),
            Station(
                station_id="S2",
                region_id="R2",
                road_node_id="n1",
                location=GeoPoint(longitude_deg=104.01, latitude_deg=30.0),
            ),
        ),
        road_network=road,
    )
    return road, station_index


def test_ev_placement_weights_regions_by_platform_tasks(tmp_path) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    config = replace(
        config,
        ev=replace(
            config.ev,
            vehicles_per_platform=20,
            platform_overrides=(),
        ),
    )
    _, station_index = _two_region_world()
    counts = {
        platform_id: (
            {"R1": 3, "R2": 1} if platform_id == "P1" else {"R1": 0, "R2": 1}
        )
        for platform_id in config.platform_ids
    }
    vehicles = _generate_initial_vehicles(
        config=config,
        station_index=station_index,
        region_task_counts_by_platform=counts,
    )
    for platform_id in config.platform_ids:
        placed = tuple(
            station_index.stations[0].station_id
            if vehicle.current_road_node_id == "n0"
            else station_index.stations[1].station_id
            for vehicle in vehicles[platform_id]
        )
        assert len(placed) == 20
        if platform_id == "P1":
            # R1 dominates 3:1 but R2 stays reachable by sampling.
            assert "S1" in placed
        else:
            # Zero-task Regions never receive an EV.
            assert set(placed) == {"S2"}

    # Deterministic under the same seed inputs.
    again = _generate_initial_vehicles(
        config=config,
        station_index=station_index,
        region_task_counts_by_platform=counts,
    )
    for platform_id in config.platform_ids:
        assert tuple(
            vehicle.current_road_node_id for vehicle in again[platform_id]
        ) == tuple(
            vehicle.current_road_node_id for vehicle in vehicles[platform_id]
        )


def test_ev_placement_rejects_platform_without_any_region_tasks(
    tmp_path,
) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    _, station_index = _two_region_world()
    counts = {
        platform_id: {"R1": 0, "R2": 0}
        for platform_id in config.platform_ids
    }
    with pytest.raises(ValueError, match="no Region tasks"):
        _generate_initial_vehicles(
            config=config,
            station_index=station_index,
            region_task_counts_by_platform=counts,
        )


def test_quota_selection_never_depends_on_a_region_subset() -> None:
    """A pool that no 10-Region support could serve still fills its quotas."""

    candidates_by_type: dict[ParcelType, tuple[_LocatedCandidate, ...]] = {
        ParcelType.PICKUP: (),
        ParcelType.DROPOFF: (),
    }
    for parcel_type, quota, total in (
        (ParcelType.PICKUP, 400, 600),
        (ParcelType.DROPOFF, 100, 300),
    ):
        bucket: list[_LocatedCandidate] = []
        for index in range(total):
            # 20 Regions, each holding at most 30 pickups / 15 dropoffs:
            # every 10-Region subset falls below the 400 pickup quota, so
            # the removed active-region logic would have failed here.
            region_id = f"R{(index % 20) + 1}"
            bucket.append(
                _LocatedCandidate(
                    order=CanonicalOrder(
                        canonical_order_id=f"{parcel_type.value}:{index:06d}",
                        semantic_order_id=f"sem-{index:06d}",
                        source_partition="source-1",
                        raw_order_id=f"raw-{index}",
                        start_epoch_s=1477964800,
                        arrival_time_s=0,
                        pickup_location=GeoPoint(
                            longitude_deg=104.0, latitude_deg=30.0
                        ),
                        dropoff_location=GeoPoint(
                            longitude_deg=104.01, latitude_deg=30.01
                        ),
                        parcel_type=parcel_type,
                        fare_amount=12.0 if parcel_type is ParcelType.PICKUP else 0.0,
                        capacity_units=5,
                    ),
                    parcel_type=parcel_type,
                    road_node_id="n0",
                    location=GeoPoint(longitude_deg=104.0, latitude_deg=30.0),
                    region_id=region_id,
                    dispatch_station_id=(
                        None if parcel_type is ParcelType.PICKUP else "S1"
                    ),
                )
            )
        candidates_by_type[parcel_type] = tuple(bucket)

    config = synthetic_experiment_config()
    config = replace(
        config,
        dataset=replace(
            config.dataset,
            pickup_count_per_platform=400,
            dropoff_count_per_platform=100,
        ),
    )
    selected = _assign_globally(
        platform_ids=("P1",),
        candidates_by_type=candidates_by_type,
        dataset_config=config.dataset,
        master_seed=7,
    )
    assert len(selected[("P1", ParcelType.PICKUP)]) == 400
    assert len(selected[("P1", ParcelType.DROPOFF)]) == 100
    # Orders spread across all 20 Regions instead of a chosen support.
    assert {candidate.region_id for candidate in selected[("P1", ParcelType.PICKUP)]} == {
        f"R{index}" for index in range(1, 21)
    }
