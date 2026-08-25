from __future__ import annotations

import networkx as nx

from dataclasses import replace

from config import DatasetSplit, synthetic_experiment_config
from env.Domain import GeoPoint, ParcelType
from env.utils.GraphUtils import RoadNetwork, build_legacy_station_grid
from env.utils.TaskUtils import CanonicalOrder, load_platform_order_split


def test_station_grid_can_record_unbounded_snap_distance() -> None:
    graph = nx.Graph()
    graph.add_node("road", x=104.0, y=30.0)
    graph.add_node("road-2", x=104.02, y=30.02)
    graph.add_edge("road", "road-2", length_m=2_000.0)
    road = RoadNetwork(graph, source_cache_size=4)

    _, stations, audit = build_legacy_station_grid(
        road_network=road,
        reference_points=(
            GeoPoint(longitude_deg=104.0, latitude_deg=30.0),
            GeoPoint(longitude_deg=104.02, latitude_deg=30.02),
        ),
        parts=2,
        inset_ratio=0.0,
        max_station_map_distance_m=None,
    )

    assert len(stations.stations) == 1
    assert audit.station_snap_distances_m
    assert audit.station_snap_distances_m[0] > 1_000.0


def test_selected_loader_does_not_open_other_split_sources(
    tmp_path,
    monkeypatch,
) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    for source_id in config.dataset.test_source_files:
        (tmp_path / source_id).write_text(
            "\n".join(
                f"{source_id}-order-{index},0,0,104.0,30.7,104.001,30.7"
                for index in range(4)
            ),
            encoding="utf-8",
        )
    dataset = replace(
        config.dataset,
        arrival_window_start_s=0,
        arrival_window_end_s=86_400,
    )
    def fake_iter(paths, _dataset):
        for path in paths:
            for index in range(4):
                identifier = f"{path.name}-{index}"
                yield CanonicalOrder(
                    canonical_order_id=identifier,
                    semantic_order_id=identifier,
                    source_partition=path.name,
                    raw_order_id=identifier,
                    start_epoch_s=0,
                    arrival_time_s=1,
                    pickup_location=GeoPoint(
                        longitude_deg=104.0,
                        latitude_deg=30.7,
                    ),
                    dropoff_location=GeoPoint(
                        longitude_deg=104.001,
                        latitude_deg=30.7,
                    ),
                    parcel_type=(
                        ParcelType.PICKUP
                        if index < 2
                        else ParcelType.DROPOFF
                    ),
                    fare_amount=10.0 if index < 2 else 0.0,
                    capacity_units=2,
                )

    monkeypatch.setattr(
        "env.utils.TaskUtils._iter_canonical_orders",
        fake_iter,
    )
    pools = load_platform_order_split(
        tmp_path,
        dataset,
        split=DatasetSplit.TEST,
        platform_ids=config.platform_ids,
        region_index=None,
        master_seed=17,
    )
    assert frozenset(pools) == frozenset(config.platform_ids)
