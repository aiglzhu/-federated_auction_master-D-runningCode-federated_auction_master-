from __future__ import annotations

import networkx as nx
import pytest

from dataclasses import replace

from config import (
    DatasetSplit,
    PlatformSourceFiles,
    synthetic_experiment_config,
)
from env.Domain import GeoPoint, ParcelType, Station
from env import Preparation
from env.utils.GraphUtils import (
    Region,
    RegionIndex,
    RoadNetwork,
    StationIndex,
    build_legacy_station_grid,
)
from env.utils.TaskUtils import (
    CanonicalOrder,
    build_platform_source_partition_manifest_linear,
    load_platform_order_split,
    scan_platform_order_split_bounds,
)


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


def test_legacy_grid_default_retains_the_order_mapmatch_cap() -> None:
    graph = nx.Graph()
    graph.add_node("far", x=104.02, y=30.02)
    road = RoadNetwork(graph, source_cache_size=4)

    with pytest.raises(ValueError, match="within 1000.0m"):
        build_legacy_station_grid(
            road_network=road,
            reference_points=(
                GeoPoint(longitude_deg=104.0, latitude_deg=30.0),
                GeoPoint(longitude_deg=104.001, latitude_deg=30.001),
            ),
            parts=2,
            inset_ratio=0.0,
        )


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


def test_full_scan_bounds_allows_post_grid_reservoir_to_fill_quota(
    tmp_path,
    monkeypatch,
) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    dataset = replace(
        config.dataset,
        test_source_files=("shared-test",),
        train_source_files=("P1-train", "P2-train"),
        validation_source_files=("P1-validation", "P2-validation"),
        platform_source_files=tuple(
            PlatformSourceFiles(
                platform_id=platform_id,
                train_source_files=(f"{platform_id}-train",),
                validation_source_files=(f"{platform_id}-validation",),
                test_source_files=("shared-test",),
            )
            for platform_id in config.platform_ids
        ),
        pickup_count_per_platform=1,
        dropoff_count_per_platform=1,
        pickup_counts_per_platform=(1, 1),
        dropoff_counts_per_platform=(1, 1),
        arrival_window_start_s=0,
        arrival_window_end_s=86_400,
    )
    source_ids = tuple(dataset.source_files_for(DatasetSplit.TEST))
    for source_id in source_ids:
        (tmp_path / source_id).write_text("placeholder\n", encoding="utf-8")

    def order(order_id: str, longitude: float, latitude: float, kind: ParcelType) -> CanonicalOrder:
        return CanonicalOrder(
            canonical_order_id=order_id,
            semantic_order_id=order_id,
            source_partition=source_ids[0],
            raw_order_id=order_id,
            start_epoch_s=0,
            arrival_time_s=1,
            pickup_location=GeoPoint(longitude_deg=longitude, latitude_deg=latitude),
            dropoff_location=GeoPoint(longitude_deg=longitude, latitude_deg=latitude),
            parcel_type=kind,
            fare_amount=10.0 if kind is ParcelType.PICKUP else 0.0,
            capacity_units=2,
        )

    all_orders = (
        order("outside-pickup", 104.0, 30.0, ParcelType.PICKUP),
        order("inside-pickup-1", 104.004, 30.004, ParcelType.PICKUP),
        order("inside-pickup-2", 104.006, 30.006, ParcelType.PICKUP),
        order("outside-dropoff", 104.01, 30.01, ParcelType.DROPOFF),
        order("inside-dropoff-1", 104.004, 30.004, ParcelType.DROPOFF),
        order("inside-dropoff-2", 104.006, 30.006, ParcelType.DROPOFF),
    )

    monkeypatch.setattr(
        "env.utils.TaskUtils._iter_canonical_orders",
        lambda _paths, _dataset: iter(all_orders),
    )
    scan = scan_platform_order_split_bounds(
        tmp_path,
        dataset,
        split=DatasetSplit.TEST,
        platform_ids=config.platform_ids,
    )
    graph = nx.Graph()
    graph.add_node("center", x=104.005, y=30.005)
    road = RoadNetwork(graph, source_cache_size=4)
    region_index, station_index, _ = build_legacy_station_grid(
        road_network=road,
        reference_bounds=scan.reference_bounds,
        parts=3,
        inset_ratio=0.2,
        max_station_map_distance_m=None,
    )
    pools = load_platform_order_split(
        tmp_path,
        dataset,
        split=DatasetSplit.TEST,
        platform_ids=config.platform_ids,
        region_index=region_index,
        master_seed=17,
    )

    assert scan.reference_bounds.reference_point_count == 12
    assert all(
        order.canonical_order_id.startswith("inside-")
        for pool in pools.values()
        for order in pool.orders
    )


def test_split_preparation_closes_road_on_post_load_validation_failure(
    tmp_path,
    monkeypatch,
) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    road = Preparation._synthetic_road_network(config)
    monkeypatch.setattr(
        Preparation,
        "_synthetic_road_network",
        lambda _config: road,
    )

    def fail_validation(*_args, **_kwargs):
        raise ValueError("intentional station validation failure")

    monkeypatch.setattr(Preparation, "_validate_index_sizes", fail_validation)
    with pytest.raises(ValueError, match="intentional station validation"):
        Preparation.SyntheticPreparationAdapter().prepare_split(
            config,
            DatasetSplit.TEST,
            road_artifact_dir=None,
            stage_reporter=None,
        )
    with pytest.raises(RuntimeError, match="closed"):
        road.node_ids


def test_canonical_platform_manifest_uses_linear_source_local_materialization(
    tmp_path,
    monkeypatch,
) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    dataset = replace(
        config.dataset,
        pickup_count_per_platform=2,
        dropoff_count_per_platform=1,
        pickup_counts_per_platform=(2, 2),
        dropoff_counts_per_platform=(1, 1),
    )
    graph = nx.Graph()
    graph.add_node("n0", x=104.0, y=30.7)
    road = RoadNetwork(graph, source_cache_size=2)
    regions = RegionIndex(
        regions=(Region(region_id="R1", node_ids=frozenset(("n0",))),),
        graph_node_ids=road.node_ids,
    )
    stations = StationIndex(
        stations=(
            Station(
                station_id="S1",
                region_id="R1",
                road_node_id="n0",
                location=road.location("n0"),
            ),
        ),
        road_network=road,
    )

    def order(platform: str, kind: ParcelType, index: int) -> CanonicalOrder:
        identifier = f"{platform}-{kind.value}-{index}"
        return CanonicalOrder(
            canonical_order_id=identifier,
            semantic_order_id=identifier,
            source_partition=f"{platform}-test",
            raw_order_id=identifier,
            start_epoch_s=0,
            arrival_time_s=index,
            pickup_location=road.location("n0"),
            dropoff_location=road.location("n0"),
            parcel_type=kind,
            fare_amount=10.0 if kind is ParcelType.PICKUP else 0.0,
            capacity_units=1,
        )

    pools = {
        platform: (
            order(platform, ParcelType.PICKUP, 1),
            order(platform, ParcelType.PICKUP, 2),
            order(platform, ParcelType.DROPOFF, 1),
        )
        for platform in config.platform_ids
    }

    def global_matcher_must_not_run(*args, **kwargs):
        raise AssertionError("canonical pools must not use global matching")

    monkeypatch.setattr(
        "env.utils.TaskUtils._assign_globally",
        global_matcher_must_not_run,
    )
    manifest = build_platform_source_partition_manifest_linear(
        orders_by_platform=pools,
        source_ids_by_platform={
            platform: (f"{platform}-test",)
            for platform in config.platform_ids
        },
        platform_ids=config.platform_ids,
        road_network=road,
        region_index=regions,
        station_index=stations,
        dataset_config=dataset,
        master_seed=17,
    )

    assert len(manifest.entries) == 6
    assert all(
        sum(
            entry.origin_platform_id == platform
            and entry.parcel_type is kind
            for entry in manifest.entries
        )
        == (2 if kind is ParcelType.PICKUP else 1)
        for platform in config.platform_ids
        for kind in ParcelType
    )
