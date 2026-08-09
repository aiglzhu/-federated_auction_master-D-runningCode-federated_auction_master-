from __future__ import annotations

from dataclasses import fields, replace
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import networkx as nx
import pytest

from config import (
    DatasetConfig,
    DatasetSplit,
    ParcelConfig,
    PlatformSourceFiles,
)
from env.Domain import GeoPoint, Parcel, ParcelType, Station
from env.utils.TaskUtils import (
    ArrivalStream,
    PartitionManifest,
    TaskPartition,
    TaskPartitioner,
    load_held_out_order_splits,
    load_platform_order_splits,
    parse_chengdu_orders,
)
from env.utils.GraphUtils import Region, RegionIndex, RoadNetwork, StationIndex


_TIMEZONE = ZoneInfo("Asia/Shanghai")
_WINDOW_START_S = 7 * 60 * 60
_PARTITION_VERSION_FOR_TEST = "platform-source-local-sparse-v2"


def _epoch_at(hour: int, minute: int, second: int = 0) -> int:
    return int(
        datetime(
            2016,
            11,
            1,
            hour,
            minute,
            second,
            tzinfo=_TIMEZONE,
        ).timestamp()
    )


def _epoch_on(
    day: int,
    hour: int,
    minute: int,
    second: int = 0,
) -> int:
    return int(
        datetime(
            2016,
            11,
            day,
            hour,
            minute,
            second,
            tzinfo=_TIMEZONE,
        ).timestamp()
    )


def _raw_row(
    *,
    raw_id: str,
    start_ts: int,
    trip_end: str,
    pickup: GeoPoint,
    dropoff: GeoPoint,
) -> str:
    return ",".join(
        (
            raw_id,
            str(start_ts),
            trip_end,
            str(pickup.longitude_deg),
            str(pickup.latitude_deg),
            str(dropoff.longitude_deg),
            str(dropoff.latitude_deg),
        )
    )


def _write_rows(path: Path, rows: list[str]) -> None:
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _dataset_config(
    *,
    pickup_count: int = 2,
    dropoff_count: int = 2,
    active_regions: int = 2,
    max_source_records: int = 100,
) -> DatasetConfig:
    return DatasetConfig(
        pickup_count_per_platform=pickup_count,
        dropoff_count_per_platform=dropoff_count,
        active_regions_per_platform=active_regions,
        max_source_records=max_source_records,
        pickup_window_start_s=_WINDOW_START_S,
        pickup_window_duration_s=15 * 60,
        dropoff_window_start_s=_WINDOW_START_S,
        dropoff_window_duration_s=15 * 60,
        timezone="Asia/Shanghai",
    )


def _source_mapping(
    *,
    train: tuple[str, ...],
    validation: tuple[str, ...],
    test: tuple[str, ...],
) -> tuple[PlatformSourceFiles, ...]:
    return (
        PlatformSourceFiles(
            platform_id="P1",
            train_source_files=train,
            validation_source_files=validation,
            test_source_files=test,
        ),
    )


def _road_indexes() -> tuple[RoadNetwork, RegionIndex, StationIndex]:
    graph = nx.MultiDiGraph()
    for ordinal in range(4):
        station_node = f"station-{ordinal}"
        task_node = f"task-{ordinal}"
        base_longitude = 104.0 + ordinal * 0.1
        graph.add_node(station_node, x=base_longitude, y=30.0)
        graph.add_node(task_node, x=base_longitude + 0.01, y=30.0)
        graph.add_edge(station_node, task_node, length_m=100.0)
        graph.add_edge(task_node, station_node, length_m=100.0)
        next_station = f"station-{(ordinal + 1) % 4}"
        graph.add_edge(task_node, next_station, length_m=1_000.0)

    road = RoadNetwork(graph, source_cache_size=4)
    regions = RegionIndex(
        regions=tuple(
            Region(
                region_id=f"R{ordinal + 1}",
                node_ids=frozenset(
                    {f"station-{ordinal}", f"task-{ordinal}"}
                ),
            )
            for ordinal in range(4)
        ),
        graph_node_ids=road.node_ids,
    )
    stations = StationIndex(
        stations=tuple(
            Station(
                station_id=f"S{ordinal + 1}",
                region_id=f"R{ordinal + 1}",
                road_node_id=f"station-{ordinal}",
                location=road.location(f"station-{ordinal}"),
            )
            for ordinal in range(4)
        ),
        road_network=road,
    )
    return road, regions, stations


def _candidate_rows(road: RoadNetwork, *, rows_per_region: int = 6) -> list[str]:
    rows: list[str] = []
    sequence = 0
    for region_ordinal in range(4):
        pickup = road.location(f"task-{region_ordinal}")
        dropoff = road.location(f"task-{(region_ordinal + 1) % 4}")
        for within_region in range(rows_per_region):
            rows.append(
                _raw_row(
                    raw_id=str(1_000 + sequence),
                    start_ts=_epoch_at(
                        7,
                        0,
                        sequence % 60,
                    ),
                    trip_end=str(_epoch_at(7, 20) + sequence),
                    pickup=pickup,
                    dropoff=dropoff,
                )
            )
            sequence += 1
    return rows


def _partitioner(
    *,
    road: RoadNetwork,
    regions: RegionIndex,
    stations: StationIndex,
    dataset_config: DatasetConfig,
    parcel_config: ParcelConfig | None = None,
    master_seed: int = 20260717,
) -> TaskPartitioner:
    return TaskPartitioner(
        road_network=road,
        region_index=regions,
        station_index=stations,
        dataset_config=dataset_config,
        parcel_config=parcel_config or ParcelConfig(),
        master_seed=master_seed,
    )


def _assignment_signature(
    partition: TaskPartition,
    *,
    include_deadline: bool = True,
) -> tuple[tuple[object, ...], ...]:
    records: list[tuple[object, ...]] = []
    for platform_id, dataset in partition.datasets.items():
        for parcel in (*dataset.pickup_parcels, *dataset.dropoff_parcels):
            record: tuple[object, ...] = (
                platform_id,
                parcel.parcel_type.value,
                parcel.parcel_id,
            )
            if include_deadline:
                record += (parcel.deadline_s,)
            records.append(record)
    return tuple(sorted(records))


def test_parser_requires_exactly_seven_columns(tmp_path: Path) -> None:
    config = _dataset_config()
    six_columns = tmp_path / "order_six"
    eight_columns = tmp_path / "order_eight"
    _write_rows(
        six_columns,
        ["1,1477954800,ignored,104.0,30.0,104.1"],
    )
    _write_rows(
        eight_columns,
        ["1,1477954800,ignored,104.0,30.0,104.1,30.0,extra"],
    )

    with pytest.raises(ValueError, match="7"):
        parse_chengdu_orders((six_columns,), config)
    with pytest.raises(ValueError, match="7"):
        parse_chengdu_orders((eight_columns,), config)


def test_trip_end_is_ignored_before_identity_deduplication_and_partition(
    tmp_path: Path,
) -> None:
    road, regions, stations = _road_indexes()
    config = _dataset_config(
        pickup_count=2,
        dropoff_count=2,
        active_regions=4,
    )
    source = tmp_path / "order_20161101"
    rows = _candidate_rows(road)
    _write_rows(source, rows)
    original_orders = parse_chengdu_orders((source,), config)
    original_partition = _partitioner(
        road=road,
        regions=regions,
        stations=stations,
        dataset_config=config,
        parcel_config=ParcelConfig(
            pickup_deadline_policy="uniform",
            pickup_deadline_min_s=120,
            pickup_deadline_max_s=600,
        ),
    ).partition(original_orders, platform_ids=("P1", "P2"))

    mutated_rows = []
    for row_number, row in enumerate(rows):
        columns = row.split(",")
        columns[2] = f"not-a-timestamp-{row_number}"
        mutated_rows.append(",".join(columns))
    _write_rows(source, mutated_rows)
    mutated_orders = parse_chengdu_orders((source,), config)
    mutated_partition = _partitioner(
        road=road,
        regions=regions,
        stations=stations,
        dataset_config=config,
        parcel_config=ParcelConfig(
            pickup_deadline_policy="uniform",
            pickup_deadline_min_s=120,
            pickup_deadline_max_s=600,
        ),
    ).partition(mutated_orders, platform_ids=("P1", "P2"))

    assert original_orders == mutated_orders
    assert _assignment_signature(original_partition) == _assignment_signature(
        mutated_partition
    )


def test_parser_semantically_deduplicates_rows_without_using_trip_end(
    tmp_path: Path,
) -> None:
    source = tmp_path / "order_20161101"
    pickup = GeoPoint(longitude_deg=104.0, latitude_deg=30.0)
    first_dropoff = GeoPoint(longitude_deg=104.1, latitude_deg=30.0)
    second_dropoff = GeoPoint(longitude_deg=104.2, latitude_deg=30.0)
    common = dict(
        raw_id="12345",
        start_ts=_epoch_at(7, 0),
        pickup=pickup,
    )
    _write_rows(
        source,
        [
            _raw_row(
                **common,
                trip_end="ignored-a",
                dropoff=first_dropoff,
            ),
            _raw_row(
                **common,
                trip_end="ignored-b",
                dropoff=first_dropoff,
            ),
            _raw_row(
                **common,
                trip_end="ignored-c",
                dropoff=second_dropoff,
            ),
        ],
    )

    orders = parse_chengdu_orders((source,), _dataset_config())

    assert len(orders) == 2
    assert len({order.canonical_order_id for order in orders}) == 2


def test_canonical_identity_preserves_full_float_precision_and_row_order(
    tmp_path: Path,
) -> None:
    source = tmp_path / "order_20161101"
    start = _epoch_at(7, 0)
    rows = [
        _raw_row(
            raw_id="same",
            start_ts=start,
            trip_end="ignored",
            pickup=GeoPoint(longitude_deg=longitude, latitude_deg=30.0),
            dropoff=GeoPoint(longitude_deg=104.1, latitude_deg=30.0),
        )
        for longitude in (104.000000000001, 104.000000000002)
    ]
    _write_rows(source, rows)
    forward = parse_chengdu_orders((source,), _dataset_config())
    _write_rows(source, list(reversed(rows)))
    reverse = parse_chengdu_orders((source,), _dataset_config())

    assert len(forward) == 2
    assert tuple(item.canonical_order_id for item in forward) == tuple(
        item.canonical_order_id for item in reverse
    )


def test_held_out_order_splits_are_source_and_semantically_disjoint(
    tmp_path: Path,
) -> None:
    point = GeoPoint(longitude_deg=104.0, latitude_deg=30.0)
    source_ids = {
        DatasetSplit.TRAIN: "order_train",
        DatasetSplit.VALIDATION: "order_validation",
        DatasetSplit.TEST: "order_test",
    }
    for split_index, (split, source_id) in enumerate(
        source_ids.items(),
        start=1,
    ):
        _write_rows(
            tmp_path / source_id,
            [
                _raw_row(
                    raw_id=f"{split.value}-{record_index}",
                    start_ts=_epoch_on(
                        split_index,
                        7,
                        0,
                        record_index,
                    ),
                    trip_end="ignored",
                    pickup=point,
                    dropoff=point,
                )
                for record_index in range(3)
            ],
        )
    config = replace(
        _dataset_config(max_source_records=1),
        train_source_files=(source_ids[DatasetSplit.TRAIN],),
        validation_source_files=(
            source_ids[DatasetSplit.VALIDATION],
        ),
        test_source_files=(source_ids[DatasetSplit.TEST],),
        platform_source_files=_source_mapping(
            train=(source_ids[DatasetSplit.TRAIN],),
            validation=(source_ids[DatasetSplit.VALIDATION],),
            test=(source_ids[DatasetSplit.TEST],),
        ),
    )

    first = load_held_out_order_splits(tmp_path, config)
    second = load_held_out_order_splits(tmp_path, config)

    assert first == second
    assert set(first) == set(DatasetSplit)
    assert all(len(pool.orders) == 1 for pool in first.values())
    assert {
        split: pool.source_ids
        for split, pool in first.items()
    } == {
        split: (source_id,)
        for split, source_id in source_ids.items()
    }
    for left_index, left in enumerate(DatasetSplit):
        for right in tuple(DatasetSplit)[left_index + 1 :]:
            assert set(first[left].canonical_order_ids).isdisjoint(
                first[right].canonical_order_ids
            )
            assert set(first[left].semantic_order_ids).isdisjoint(
                first[right].semantic_order_ids
            )
    assert len({pool.fingerprint for pool in first.values()}) == 3


def test_held_out_order_splits_reject_cross_file_semantic_duplicates(
    tmp_path: Path,
) -> None:
    point = GeoPoint(longitude_deg=104.0, latitude_deg=30.0)
    common = dict(
        raw_id="same-semantic-order",
        start_ts=_epoch_on(1, 7, 0),
        pickup=point,
        dropoff=point,
    )
    _write_rows(
        tmp_path / "order_train",
        [_raw_row(**common, trip_end="ignored-a")],
    )
    _write_rows(
        tmp_path / "order_validation",
        [_raw_row(**common, trip_end="ignored-b")],
    )
    _write_rows(
        tmp_path / "order_test",
        [
            _raw_row(
                raw_id="test-only",
                start_ts=_epoch_on(3, 7, 0),
                trip_end="ignored",
                pickup=point,
                dropoff=point,
            )
        ],
    )
    config = replace(
        _dataset_config(max_source_records=1),
        train_source_files=("order_train",),
        validation_source_files=("order_validation",),
        test_source_files=("order_test",),
        platform_source_files=_source_mapping(
            train=("order_train",),
            validation=("order_validation",),
            test=("order_test",),
        ),
    )

    with pytest.raises(ValueError, match="semantic|leak|overlap"):
        load_held_out_order_splits(tmp_path, config)


def test_held_out_order_splits_never_fall_back_for_a_missing_role(
    tmp_path: Path,
) -> None:
    point = GeoPoint(longitude_deg=104.0, latitude_deg=30.0)
    row = _raw_row(
        raw_id="available",
        start_ts=_epoch_on(1, 7, 0),
        trip_end="ignored",
        pickup=point,
        dropoff=point,
    )
    _write_rows(tmp_path / "order_train", [row])
    _write_rows(tmp_path / "order_validation", [row.replace("available", "v")])
    config = replace(
        _dataset_config(max_source_records=1),
        train_source_files=("order_train",),
        validation_source_files=("order_validation",),
        test_source_files=("order_missing_test",),
        platform_source_files=_source_mapping(
            train=("order_train",),
            validation=("order_validation",),
            test=("order_missing_test",),
        ),
    )

    with pytest.raises(FileNotFoundError, match="test|order_missing_test"):
        load_held_out_order_splits(tmp_path, config)


def test_platform_source_mapping_is_local_deterministic_and_namespaced(
    tmp_path: Path,
) -> None:
    road, regions, stations = _road_indexes()
    source_ids = {
        DatasetSplit.TRAIN: ("train-p1", "train-p2"),
        DatasetSplit.VALIDATION: ("validation-p1", "validation-p2"),
        DatasetSplit.TEST: ("test-p1", "test-p2"),
    }
    config = replace(
        _dataset_config(
            pickup_count=1,
            dropoff_count=1,
            active_regions=2,
        ),
        train_source_files=source_ids[DatasetSplit.TRAIN],
        validation_source_files=source_ids[DatasetSplit.VALIDATION],
        test_source_files=source_ids[DatasetSplit.TEST],
        platform_source_files=(
            PlatformSourceFiles(
                platform_id="P1",
                train_source_files=("train-p1",),
                validation_source_files=("validation-p1",),
                test_source_files=("test-p1",),
            ),
            PlatformSourceFiles(
                platform_id="P2",
                train_source_files=("train-p2",),
                validation_source_files=("validation-p2",),
                test_source_files=("test-p2",),
            ),
        ),
    )
    platform_regions = {"P1": (0, 1), "P2": (1, 2)}
    for split_index, split in enumerate(DatasetSplit, start=1):
        for platform_index, platform_id in enumerate(("P1", "P2")):
            rows = [
                _raw_row(
                    raw_id=f"shared-raw-{row_index}",
                    start_ts=_epoch_on(
                        split_index,
                        7,
                        0,
                        row_index + platform_index * 10,
                    ),
                    trip_end="ignored",
                    pickup=road.location(f"task-{region_ordinal}"),
                    dropoff=road.location(f"task-{region_ordinal}"),
                )
                for region_ordinal in platform_regions[platform_id]
                for row_index in range(2)
            ]
            _write_rows(
                tmp_path / source_ids[split][platform_index],
                rows,
            )

    pools = load_platform_order_splits(
        tmp_path,
        config,
        platform_ids=("P1", "P2"),
    )
    train_pools = pools[DatasetSplit.TRAIN]
    assert set(train_pools) == {"P1", "P2"}
    assert {
        platform_id: pool.source_ids
        for platform_id, pool in train_pools.items()
    } == {"P1": ("train-p1",), "P2": ("train-p2",)}
    assert all(
        {
            order.source_partition
            for order in pool.orders
        }
        == set(pool.source_ids)
        for pool in train_pools.values()
    )

    first = _partitioner(
        road=road,
        regions=regions,
        stations=stations,
        dataset_config=config,
    ).partition_platform_pools(
        train_pools,
        platform_ids=("P1", "P2"),
    )
    second = _partitioner(
        road=road,
        regions=regions,
        stations=stations,
        dataset_config=config,
    ).partition_platform_pools(
        train_pools,
        platform_ids=("P1", "P2"),
    )

    assert first.manifest == second.manifest
    assert {
        platform_id: dataset.active_region_ids
        for platform_id, dataset in first.datasets.items()
    } == {"P1": frozenset(("R1", "R2")), "P2": frozenset(("R2", "R3"))}
    assert first.datasets["P1"].active_region_ids & (
        first.datasets["P2"].active_region_ids
    ) == {"R2"}
    assert first.datasets["P1"].active_region_ids != (
        first.datasets["P2"].active_region_ids
    )
    assert all(
        entry.source_partition
        in dict(
            (selection.platform_id, set(selection.source_ids))
            for selection in first.manifest.source_selections
        )[entry.origin_platform_id]
        for entry in first.manifest.entries
    )
    parcel_ids = [
        parcel.parcel_id
        for dataset in first.datasets.values()
        for parcel in (*dataset.pickup_parcels, *dataset.dropoff_parcels)
    ]
    assert len(parcel_ids) == len(set(parcel_ids)) == 4
    assert any(parcel_id.startswith("P1:train-p1:shared-raw-") for parcel_id in parcel_ids)
    assert any(parcel_id.startswith("P2:train-p2:shared-raw-") for parcel_id in parcel_ids)


def test_local_timezone_window_is_start_inclusive_and_end_exclusive(
    tmp_path: Path,
) -> None:
    source = tmp_path / "order_20161101"
    point = GeoPoint(longitude_deg=104.0, latitude_deg=30.0)
    rows = [
        _raw_row(
            raw_id=label,
            start_ts=_epoch_at(hour, minute, second),
            trip_end="ignored",
            pickup=point,
            dropoff=point,
        )
        for label, hour, minute, second in (
            ("before", 6, 59, 59),
            ("at-start", 7, 0, 0),
            ("before-end", 7, 14, 59),
            ("at-end", 7, 15, 0),
        )
    ]
    _write_rows(source, rows)

    orders = parse_chengdu_orders((source,), _dataset_config())

    assert len(orders) == 2
    assert {order.arrival_time_s for order in orders} == {
        _WINDOW_START_S,
        _WINDOW_START_S + 15 * 60 - 1,
    }
    assert all(order.pickup_location != point for order in orders)


def test_partition_has_exact_sparse_counts_and_is_globally_without_replacement(
    tmp_path: Path,
) -> None:
    road, regions, stations = _road_indexes()
    config = _dataset_config(
        pickup_count=3,
        dropoff_count=4,
        active_regions=2,
    )
    source = tmp_path / "order_20161101"
    _write_rows(source, _candidate_rows(road, rows_per_region=10))
    orders = parse_chengdu_orders((source,), config)

    partition = _partitioner(
        road=road,
        regions=regions,
        stations=stations,
        dataset_config=config,
    ).partition(orders, platform_ids=("P1", "P2"))

    all_source_ids = {order.canonical_order_id for order in orders}
    assigned_ids: list[str] = []
    assert set(partition.datasets) == {"P1", "P2"}
    for dataset in partition.datasets.values():
        assert len(dataset.pickup_parcels) == 3
        assert len(dataset.dropoff_parcels) == 4
        assert len(dataset.active_region_ids) == 2
        assert {
            parcel.region_id
            for parcel in (*dataset.pickup_parcels, *dataset.dropoff_parcels)
        } <= dataset.active_region_ids
        assigned_ids.extend(
            parcel.parcel_id
            for parcel in (*dataset.pickup_parcels, *dataset.dropoff_parcels)
        )

    assert len(assigned_ids) == 2 * (3 + 4)
    assert len(set(assigned_ids)) == len(assigned_ids)
    assert {
        entry.canonical_order_id
        for entry in partition.manifest.entries
    } <= all_source_ids


def test_joint_partition_does_not_consume_dropoff_only_shared_supply(
    tmp_path: Path,
) -> None:
    road, regions, stations = _road_indexes()
    config = _dataset_config(
        pickup_count=2,
        dropoff_count=2,
        active_regions=1,
    )
    source = tmp_path / "order_20161101"
    valid = road.location("task-0")
    outlier = GeoPoint(longitude_deg=0.0, latitude_deg=0.0)
    _write_rows(
        source,
        [
            _raw_row(
                raw_id="shared",
                start_ts=_epoch_at(7, 0, ordinal),
                trip_end="ignored",
                pickup=pickup,
                dropoff=dropoff,
            )
            for ordinal, (pickup, dropoff) in enumerate(
                (
                    (valid, valid),
                    (valid, outlier),
                    (valid, outlier),
                    (outlier, valid),
                )
            )
        ],
    )
    orders = parse_chengdu_orders((source,), config)

    for master_seed in range(32):
        partition = _partitioner(
            road=road,
            regions=regions,
            stations=stations,
            dataset_config=config,
            master_seed=master_seed,
        ).partition(orders, platform_ids=("P1",))
        dataset = partition.datasets["P1"]
        assigned_ids = {
            parcel.parcel_id
            for parcel in (*dataset.pickup_parcels, *dataset.dropoff_parcels)
        }

        assert len(dataset.pickup_parcels) == 2
        assert len(dataset.dropoff_parcels) == 2
        assert len(assigned_ids) == 4


def test_global_matching_reassigns_shared_supply_across_platforms(
    tmp_path: Path,
) -> None:
    road, regions, stations = _road_indexes()
    config = _dataset_config(
        pickup_count=1,
        dropoff_count=1,
        active_regions=1,
    )
    source = tmp_path / "order_20161101"
    valid = road.location("task-0")
    outlier = GeoPoint(longitude_deg=0.0, latitude_deg=0.0)
    _write_rows(
        source,
        [
            _raw_row(
                raw_id="global-shared",
                start_ts=_epoch_at(7, 0, ordinal),
                trip_end="ignored",
                pickup=pickup,
                dropoff=dropoff,
            )
            for ordinal, (pickup, dropoff) in enumerate(
                (
                    (valid, valid),
                    (valid, outlier),
                    (valid, outlier),
                    (outlier, valid),
                )
            )
        ],
    )
    orders = parse_chengdu_orders((source,), config)

    for master_seed in range(16):
        partition = _partitioner(
            road=road,
            regions=regions,
            stations=stations,
            dataset_config=config,
            master_seed=master_seed,
        ).partition(orders, platform_ids=("P2", "P1"))
        assigned_ids = [
            parcel.parcel_id
            for dataset in partition.datasets.values()
            for parcel in (*dataset.pickup_parcels, *dataset.dropoff_parcels)
        ]

        assert len(assigned_ids) == 4
        assert len(set(assigned_ids)) == 4


def test_file_row_platform_and_input_order_do_not_change_partition(
    tmp_path: Path,
) -> None:
    road, regions, stations = _road_indexes()
    config = _dataset_config(
        pickup_count=2,
        dropoff_count=2,
        active_regions=4,
        max_source_records=12,
    )
    rows = _candidate_rows(road, rows_per_region=5)
    first_path = tmp_path / "order_a"
    second_path = tmp_path / "order_b"
    first_rows = rows[::2]
    second_rows = rows[1::2]
    _write_rows(first_path, first_rows)
    _write_rows(second_path, second_rows)

    forward_orders = parse_chengdu_orders(
        (first_path, second_path),
        config,
    )
    forward_partition = _partitioner(
        road=road,
        regions=regions,
        stations=stations,
        dataset_config=config,
    ).partition(forward_orders, platform_ids=("P1", "P2"))

    _write_rows(first_path, list(reversed(first_rows)))
    _write_rows(second_path, list(reversed(second_rows)))
    reversed_orders = parse_chengdu_orders(
        (second_path, first_path),
        config,
    )
    reversed_partition = _partitioner(
        road=road,
        regions=regions,
        stations=stations,
        dataset_config=config,
    ).partition(
        tuple(reversed(reversed_orders)),
        platform_ids=("P2", "P1"),
    )

    assert tuple(
        order.canonical_order_id for order in forward_orders
    ) == tuple(order.canonical_order_id for order in reversed_orders)
    assert _assignment_signature(forward_partition) == _assignment_signature(
        reversed_partition
    )


def test_deadline_policy_changes_deadlines_but_not_assignment_ids(
    tmp_path: Path,
) -> None:
    road, regions, stations = _road_indexes()
    config = _dataset_config(active_regions=4)
    source = tmp_path / "order_20161101"
    _write_rows(source, _candidate_rows(road))
    orders = parse_chengdu_orders((source,), config)

    fixed_partition = _partitioner(
        road=road,
        regions=regions,
        stations=stations,
        dataset_config=config,
        parcel_config=ParcelConfig(
            pickup_deadline_policy="fixed",
            pickup_deadline_min_s=120,
            pickup_deadline_max_s=120,
        ),
    ).partition(orders, platform_ids=("P1", "P2"))
    uniform_partition = _partitioner(
        road=road,
        regions=regions,
        stations=stations,
        dataset_config=config,
        parcel_config=ParcelConfig(
            pickup_deadline_policy="uniform",
            pickup_deadline_min_s=300,
            pickup_deadline_max_s=600,
        ),
    ).partition(orders, platform_ids=("P1", "P2"))

    assert _assignment_signature(
        fixed_partition,
        include_deadline=False,
    ) == _assignment_signature(
        uniform_partition,
        include_deadline=False,
    )
    assert {
        parcel.deadline_s - parcel.arrival_time_s
        for dataset in fixed_partition.datasets.values()
        for parcel in dataset.pickup_parcels
    } == {120}
    assert all(
        300 <= parcel.deadline_s - parcel.arrival_time_s <= 600
        for dataset in uniform_partition.datasets.values()
        for parcel in dataset.pickup_parcels
    )
    assert fixed_partition.manifest == uniform_partition.manifest
    assert "deadline_s" not in {
        item.name for item in fields(fixed_partition.manifest.entries[0])
    }


def test_dropoff_uses_destination_region_station_and_has_no_deadline(
    tmp_path: Path,
) -> None:
    road, regions, stations = _road_indexes()
    config = _dataset_config(
        pickup_count=1,
        dropoff_count=4,
        active_regions=4,
    )
    source = tmp_path / "order_20161101"
    _write_rows(source, _candidate_rows(road))
    orders = parse_chengdu_orders((source,), config)
    orders_by_id = {
        order.canonical_order_id: order
        for order in orders
    }

    partition = _partitioner(
        road=road,
        regions=regions,
        stations=stations,
        dataset_config=config,
    ).partition(orders, platform_ids=("P1", "P2"))

    for dataset in partition.datasets.values():
        for parcel in dataset.dropoff_parcels:
            manifest_entry = next(
                entry
                for entry in partition.manifest.entries
                if entry.origin_platform_id == parcel.origin_platform_id
                and entry.parcel_type is parcel.parcel_type
                and parcel.parcel_id.startswith(
                    f"{entry.origin_platform_id}:{entry.source_partition}:"
                    f"{entry.raw_order_id}:"
                )
            )
            source_order = orders_by_id[manifest_entry.canonical_order_id]
            destination_node = road.nearest_node_id(
                source_order.dropoff_location
            )
            destination_region = regions.region_id_for_node(destination_node)
            assert parcel.parcel_type is ParcelType.DROPOFF
            assert parcel.road_node_id == destination_node
            assert parcel.region_id == destination_region
            assert parcel.dispatch_station_id == (
                stations.station_for_region(destination_region).station_id
            )
            assert parcel.deadline_s is None
            assert (
                parcel.dispatch_station_id,
                parcel.origin_platform_id,
            ) == (
                stations.station_for_region(destination_region).station_id,
                dataset.platform_id,
            )


def test_global_manifest_round_trips_before_deadline_materialization(
    tmp_path: Path,
) -> None:
    road, regions, stations = _road_indexes()
    config = _dataset_config(active_regions=4)
    source = tmp_path / "order_20161101"
    _write_rows(source, _candidate_rows(road))
    partition = _partitioner(
        road=road,
        regions=regions,
        stations=stations,
        dataset_config=config,
    ).partition(
        parse_chengdu_orders((source,), config),
        platform_ids=("P1", "P2"),
    )
    manifest_path = tmp_path / "partition.jsonl"

    partition.manifest.write(manifest_path)
    restored = PartitionManifest.read(manifest_path)

    assert restored == partition.manifest
    assert restored.fingerprint == partition.manifest.fingerprint
    assert len({entry.canonical_order_id for entry in restored.entries}) == len(
        restored.entries
    )

    incompatible = partition.manifest.to_jsonl().replace(
        _PARTITION_VERSION_FOR_TEST,
        "unsupported-version",
        1,
    )
    manifest_path.write_text(incompatible, encoding="utf-8")
    with pytest.raises(ValueError, match="algorithm version"):
        PartitionManifest.read(manifest_path)

    outside_region = partition.manifest.to_jsonl().replace(
        '"region_id":"R',
        '"region_id":"OUTSIDE-R',
        1,
    )
    manifest_path.write_text(outside_region, encoding="utf-8")
    with pytest.raises(ValueError, match="outside platform active"):
        PartitionManifest.read(manifest_path)


@pytest.mark.parametrize(
    "schema_version",
    (True, 1.0, 3),
    ids=("bool", "float", "unknown"),
)
def test_partition_manifest_read_rejects_noncanonical_schema_versions(
    tmp_path: Path,
    schema_version: object,
) -> None:
    header = {
        "record_type": "header",
        "schema_version": schema_version,
        "algorithm_version": _PARTITION_VERSION_FOR_TEST,
        "dataset_name": "tiny",
        "master_seed": 1,
        "platform_ids": ["P1"],
        "region_selections": [
            {
                "platform_id": "P1",
                "active_region_ids": ["R1"],
            }
        ],
        "entry_count": 0,
    }
    target = tmp_path / "partition.jsonl"
    target.write_text(
        json.dumps(header, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="manifest schema version"):
        PartitionManifest.read(target)


def test_arrival_stream_releases_boundary_once_and_rejects_time_regression() -> None:
    point = GeoPoint(longitude_deg=104.0, latitude_deg=30.0)
    parcels = (
        Parcel(
            parcel_id="later",
            parcel_type=ParcelType.DROPOFF,
            origin_platform_id="P1",
            road_node_id="n1",
            location=point,
            region_id="R1",
            arrival_time_s=20,
            deadline_s=None,
            fare_amount=0.0,
            dispatch_station_id="S1",
        ),
        Parcel(
            parcel_id="boundary-0-dropoff",
            parcel_type=ParcelType.DROPOFF,
            origin_platform_id="P1",
            road_node_id="n1",
            location=point,
            region_id="R1",
            arrival_time_s=10,
            deadline_s=None,
            fare_amount=0.0,
            dispatch_station_id="S1",
        ),
        Parcel(
            parcel_id="boundary-b",
            parcel_type=ParcelType.PICKUP,
            origin_platform_id="P1",
            road_node_id="n1",
            location=point,
            region_id="R1",
            arrival_time_s=10,
            deadline_s=30,
            fare_amount=10.0,
            dispatch_station_id=None,
        ),
        Parcel(
            parcel_id="boundary-a",
            parcel_type=ParcelType.PICKUP,
            origin_platform_id="P1",
            road_node_id="n1",
            location=point,
            region_id="R1",
            arrival_time_s=10,
            deadline_s=30,
            fare_amount=10.0,
            dispatch_station_id=None,
        ),
    )
    stream = ArrivalStream(parcels)

    assert tuple(
        parcel.parcel_id for parcel in stream.release_through(10)
    ) == ("boundary-0-dropoff", "boundary-a", "boundary-b")
    assert stream.release_through(10) == ()
    assert stream.release_through(19) == ()
    assert tuple(
        parcel.parcel_id for parcel in stream.release_through(20)
    ) == ("later",)
    with pytest.raises(ValueError, match="backward|regression|nondecreasing"):
        stream.release_through(19)
