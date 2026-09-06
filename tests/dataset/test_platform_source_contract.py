from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from config import (
    DatasetConfig,
    DatasetSplit,
    PlatformSourceFiles,
    config_for_data_profile,
)
from env.Domain import GeoPoint
from env.Preparation import _combine_platform_pools, _validate_parcel_v2_metadata
from env.utils.GraphUtils import Region, RegionIndex
from env.utils.TaskUtils import (
    assign_formal_window_orders,
    load_platform_order_splits,
    scan_independent_formal_window_order_split,
    scan_formal_window_order_split,
)

_TIMEZONE = ZoneInfo("Asia/Shanghai")


def test_formal_cainiao_profile_derives_explicit_shanghai_reader_config() -> None:
    config = config_for_data_profile("formal_cainiao")

    assert config.dataset.schema_name == "lade_shanghai_parcel_v2"
    assert config.dataset.source_crs == "EPSG:4326"
    assert config.dataset.graph_crs == "EPSG:4326"
    assert config.dataset.coordinate_transform == "identity"
    assert config.dataset.road_parser == "osm-shanghai-v1"
    assert config.dataset.test_source_files == (
        "order_20260619",
        "order_20260621",
        "order_20260625",
        "order_20260626",
    )
    assert tuple(
        config.dataset.source_files_for_platform(platform, DatasetSplit.TEST)
        for platform in ("P1", "P2", "P3", "P4")
    ) == (
        ("order_20260619",),
        ("order_20260621",),
        ("order_20260625",),
        ("order_20260626",),
    )
    config.dataset.validate()


def test_shanghai_parcel_v2_reader_uses_identity_coordinates(tmp_path: Path) -> None:
    source = tmp_path / "order_20260619"
    source.write_text(
        "pickup,1781831700,1781831700,121.5,31.2,121.5,31.2,0,12,2\n",
        encoding="utf-8",
    )
    config = replace(
        DatasetConfig(
            train_source_files=("train",),
            validation_source_files=("validation",),
            test_source_files=("order_20260619",),
            platform_source_files=(
                PlatformSourceFiles(
                    platform_id="P1",
                    train_source_files=("train",),
                    validation_source_files=("validation",),
                    test_source_files=("order_20260619",),
                ),
            ),
            max_source_records=10,
            arrival_window_start_s=0,
            arrival_window_end_s=24 * 60 * 60,
        ),
        schema_name="lade_shanghai_parcel_v2",
        source_crs="EPSG:4326",
        graph_crs="EPSG:4326",
        coordinate_transform="identity",
        road_parser="osm-shanghai-v1",
    )
    from env.utils.TaskUtils import read_canonical_orders

    order = read_canonical_orders((source,), config)[0]
    assert order.pickup_location == GeoPoint(
        longitude_deg=121.5,
        latitude_deg=31.2,
    )


def test_shanghai_parcel_v2_metadata_contract_is_validated(tmp_path: Path) -> None:
    config = config_for_data_profile("formal_cainiao")
    config = replace(
        config,
        paths=replace(config.paths, dataset_root=tmp_path),
    )
    metadata = {
        "schema_name": "lade_shanghai_parcel_v2",
        "schema_version": 1,
        "reference_year": 2026,
        "timezone": "Asia/Shanghai",
        "crs": "EPSG:4326",
        "selected_ds": ["0619", "0621", "0625", "0626"],
        "output_columns": [
            "id",
            "start_epoch_s",
            "end_epoch_s",
            "pickup_lng",
            "pickup_lat",
            "dropoff_lng",
            "dropoff_lat",
            "tag",
            "fare",
            "capacity",
        ],
        "rules": {
            "fare": {
                "pickup": "deterministic integer in [10, 15]",
                "delivery": 0,
            },
            "capacity": "deterministic integer in [2, 10]",
            "coordinates": "WGS84 / EPSG:4326 without coordinate transform",
        },
        "sources": {
            "pickup": {"source_file": "pickup_sh.csv", "source_sha256": "0" * 64},
            "delivery": {"source_file": "delivery_sh.csv", "source_sha256": "1" * 64},
        },
    }
    (tmp_path / "metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    _validate_parcel_v2_metadata(config)
    metadata["crs"] = "GCJ-02"
    (tmp_path / "metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="metadata contract"):
        _validate_parcel_v2_metadata(config)

    metadata["crs"] = "EPSG:4326"
    metadata["sources"]["pickup"]["source_sha256"] = "z" * 64
    (tmp_path / "metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="source identity"):
        _validate_parcel_v2_metadata(config)


def _epoch(second: int) -> int:
    return int(
        datetime(
            2016,
            11,
            1,
            8,
            0,
            second,
            tzinfo=_TIMEZONE,
        ).timestamp()
    )


def _v2_row(
    raw_id: str,
    *,
    tag: int,
    point: GeoPoint,
    second: int,
) -> str:
    start = _epoch(second)
    fare = "12.0" if tag == 0 else "0.0"
    return ",".join(
        (
            raw_id,
            str(start),
            str(start + 60),
            str(point.longitude_deg),
            str(point.latitude_deg),
            str(point.longitude_deg),
            str(point.latitude_deg),
            str(tag),
            fare,
            "2",
        )
    )


def _write_v2_source(path: Path, prefix: str, *, extra_outside: bool = False) -> None:
    inside = GeoPoint(longitude_deg=104.0, latitude_deg=30.0)
    outside = GeoPoint(longitude_deg=105.0, latitude_deg=31.0)
    rows = [
        _v2_row(f"{prefix}-pickup-{index}", tag=0, point=inside, second=index)
        for index in range(4)
    ] + [
        _v2_row(f"{prefix}-dropoff-{index}", tag=1, point=inside, second=10 + index)
        for index in range(4)
    ]
    if extra_outside:
        rows.extend(
            (
                _v2_row(f"{prefix}-outside-pickup", tag=0, point=outside, second=20),
                _v2_row(f"{prefix}-outside-dropoff", tag=1, point=outside, second=21),
            )
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _config(
    *,
    source_ids: tuple[str, str, str],
    platform_source_files: tuple[PlatformSourceFiles, ...],
    pickup: int = 2,
    dropoff: int = 2,
    pickup_overrides: tuple[int, ...] | None = None,
    dropoff_overrides: tuple[int, ...] | None = None,
) -> DatasetConfig:
    return DatasetConfig(
        train_source_files=(source_ids[0],),
        validation_source_files=(source_ids[1],),
        test_source_files=(source_ids[2],),
        platform_source_files=platform_source_files,
        pickup_count_per_platform=pickup,
        dropoff_count_per_platform=dropoff,
        pickup_counts_per_platform=pickup_overrides,
        dropoff_counts_per_platform=dropoff_overrides,
        max_source_records=1,
        arrival_window_start_s=0,
        arrival_window_end_s=24 * 60 * 60,
    )


def _bounded_region_index() -> RegionIndex:
    return RegionIndex(
        regions=(
            Region(
                region_id="R1",
                node_ids=frozenset({"n1"}),
                bounds=(103.5, 29.5, 104.5, 30.5),
            ),
        ),
        graph_node_ids=("n1",),
        require_full_coverage=False,
    )


def test_chengdu_platform_mapping_reuses_p1_to_p4_by_modulo() -> None:
    config = DatasetConfig()
    for platform_index in range(1, 17):
        platform_id = f"P{platform_index}"
        base_id = f"P{(platform_index - 1) % 4 + 1}"
        assert config.source_files_for_platform(
            platform_id,
            DatasetSplit.TRAIN,
        ) == config.source_files_for_platform(base_id, DatasetSplit.TRAIN)


def test_independent_formal_window_scan_keeps_one_source_day_per_platform(
    tmp_path: Path,
) -> None:
    train_source = "train-independent"
    validation_source = "validation-independent"
    test_sources = ("test-independent-p1", "test-independent-p2")
    config = DatasetConfig(
        train_source_files=(train_source,),
        validation_source_files=(validation_source,),
        test_source_files=test_sources,
        platform_source_files=(
            PlatformSourceFiles(
                platform_id="P1",
                train_source_files=(train_source,),
                validation_source_files=(validation_source,),
                test_source_files=(test_sources[0],),
            ),
            PlatformSourceFiles(
                platform_id="P2",
                train_source_files=(train_source,),
                validation_source_files=(validation_source,),
                test_source_files=(test_sources[1],),
            ),
        ),
        arrival_window_start_s=0,
        arrival_window_end_s=24 * 60 * 60,
    )
    _write_v2_source(tmp_path / test_sources[0], "day-1")
    _write_v2_source(tmp_path / test_sources[1], "day-2")

    scan = scan_independent_formal_window_order_split(
        tmp_path,
        config,
        split=DatasetSplit.TEST,
        platform_ids=("P1", "P2"),
    )

    assert scan.source_ids_by_group == {
        "P1": (test_sources[0],),
        "P2": (test_sources[1],),
    }
    assert set(scan.orders_by_group) == {"P1", "P2"}
    assert scan.raw_in_window == {"P1": 8, "P2": 8}
    assert scan.duplicate == {"P1": 0, "P2": 0}


def test_shared_source_group_is_exclusive_reproducible_and_honors_platform_quota(
    tmp_path: Path,
) -> None:
    source_ids = ("train-shared", "validation-shared", "test-shared")
    config = _config(
        source_ids=source_ids,
        platform_source_files=(
            PlatformSourceFiles(
                platform_id="P1",
                train_source_files=(source_ids[0],),
                validation_source_files=(source_ids[1],),
                test_source_files=(source_ids[2],),
            ),
        ),
        pickup=1,
        dropoff=1,
        pickup_overrides=(1, 0, 0, 0, 2),
        dropoff_overrides=(1, 0, 0, 0, 2),
    )
    for split_index, source_id in enumerate(source_ids):
        _write_v2_source(tmp_path / source_id, f"split-{split_index}")

    first = load_platform_order_splits(
        tmp_path,
        config,
        platform_ids=("P1", "P5"),
        master_seed=1234,
    )
    second = load_platform_order_splits(
        tmp_path,
        config,
        platform_ids=("P1", "P5"),
        master_seed=1234,
    )
    for split in DatasetSplit:
        first_orders = {
            platform_id: first[split][platform_id].orders
            for platform_id in ("P1", "P5")
        }
        second_orders = {
            platform_id: second[split][platform_id].orders
            for platform_id in ("P1", "P5")
        }
        assert first_orders == second_orders
        first_ids = {
            platform_id: {
                order.canonical_order_id
                for order in orders
            }
            for platform_id, orders in first_orders.items()
        }
        assert first_ids["P1"].isdisjoint(first_ids["P5"])
        assert len(first_ids["P1"]) == 2
        assert len(first_ids["P5"]) == 4


def test_shared_source_group_combines_for_preparation_without_duplicate_audit_ids(
    tmp_path: Path,
) -> None:
    source_ids = ("train-shared", "validation-shared", "test-shared")
    config = _config(
        source_ids=source_ids,
        platform_source_files=(
            PlatformSourceFiles(
                platform_id="P1",
                train_source_files=(source_ids[0],),
                validation_source_files=(source_ids[1],),
                test_source_files=(source_ids[2],),
            ),
        ),
        pickup=1,
        dropoff=1,
    )
    for split_index, source_id in enumerate(source_ids):
        _write_v2_source(tmp_path / source_id, f"split-{split_index}")

    pools = load_platform_order_splits(
        tmp_path,
        config,
        platform_ids=("P1", "P5", "P9", "P13"),
        master_seed=1234,
    )
    source_by_split = dict(zip(DatasetSplit, source_ids))
    for split in DatasetSplit:
        platform_pools = pools[split]
        combined = _combine_platform_pools(
            split=split,
            pools_by_platform=platform_pools,
        )
        all_orders = tuple(
            order
            for platform_id in ("P1", "P5", "P9", "P13")
            for order in platform_pools[platform_id].orders
        )
        assert combined.source_ids == (source_by_split[split],)
        assert combined.orders == tuple(
            sorted(all_orders, key=lambda item: item.canonical_order_id)
        )
        assert len(combined.orders) == 8


def test_region_bounds_are_applied_before_source_sampling(tmp_path: Path) -> None:
    source_ids = ("train-bounds", "validation-bounds", "test-bounds")
    config = _config(
        source_ids=source_ids,
        platform_source_files=(
            PlatformSourceFiles(
                platform_id="P1",
                train_source_files=(source_ids[0],),
                validation_source_files=(source_ids[1],),
                test_source_files=(source_ids[2],),
            ),
        ),
        pickup=1,
        dropoff=1,
    )
    for source_id in source_ids:
        _write_v2_source(tmp_path / source_id, source_id, extra_outside=True)

    pools = load_platform_order_splits(
        tmp_path,
        config,
        platform_ids=("P1",),
        region_index=_bounded_region_index(),
        master_seed=7,
    )
    for split in DatasetSplit:
        assert all("outside" not in order.raw_order_id for order in pools[split]["P1"].orders)


def test_explicit_p1_to_p4_mappings_remain_unchanged() -> None:
    base = DatasetConfig()
    expected = {
        mapping.platform_id: mapping.train_source_files
        for mapping in base.platform_source_files
    }
    assert {
        platform_id: base.source_files_for_platform(platform_id, DatasetSplit.TRAIN)
        for platform_id in ("P1", "P2", "P3", "P4")
    } == {platform_id: expected[platform_id] for platform_id in ("P1", "P2", "P3", "P4")}


def test_current_schema_snapshot_defaults_new_quotas_to_uniform() -> None:
    from config import ExperimentConfig

    snapshot = ExperimentConfig().to_snapshot_dict()
    snapshot["dataset"].pop("pickup_counts_per_platform")
    snapshot["dataset"].pop("dropoff_counts_per_platform")
    restored = ExperimentConfig.from_snapshot_dict(snapshot)
    assert restored.dataset.pickup_counts_per_platform is None
    assert restored.dataset.dropoff_counts_per_platform is None
    assert restored.dataset.quota_for_platform("P1") == (
        restored.dataset.pickup_count_per_platform,
        restored.dataset.dropoff_count_per_platform,
    )


def _window_epoch(second: int, *, hour: int = 13) -> int:
    return int(
        datetime(
            2016,
            11,
            1,
            hour,
            0,
            second,
            tzinfo=_TIMEZONE,
        ).timestamp()
    )


def _window_v2_row(raw_id: str, *, second: int, hour: int = 13) -> str:
    start = _window_epoch(second, hour=hour)
    return ",".join(
        (
            raw_id,
            str(start),
            str(start + 60),
            "104.0",
            "30.0",
            "104.1",
            "30.1",
            "0",
            "12.0",
            "2",
        )
    )


def _window_config() -> DatasetConfig:
    source_ids = {
        split: tuple(f"{split.value}-g{index}" for index in range(1, 5))
        for split in DatasetSplit
    }
    return DatasetConfig(
        train_source_files=source_ids[DatasetSplit.TRAIN],
        validation_source_files=source_ids[DatasetSplit.VALIDATION],
        test_source_files=source_ids[DatasetSplit.TEST],
        platform_source_files=tuple(
            PlatformSourceFiles(
                platform_id=f"P{index}",
                train_source_files=(source_ids[DatasetSplit.TRAIN][index - 1],),
                validation_source_files=(
                    source_ids[DatasetSplit.VALIDATION][index - 1],
                ),
                test_source_files=(source_ids[DatasetSplit.TEST][index - 1],),
            )
            for index in range(1, 5)
        ),
        schema_name="didi_chengdu_parcel_v2",
        max_source_records=1,
        arrival_window_start_s=13 * 60 * 60,
        arrival_window_end_s=14 * 60 * 60,
    )


def test_formal_window_scan_keeps_real_window_and_deduplicates_without_quota(
    tmp_path: Path,
) -> None:
    config = _window_config()
    source_ids = config.source_files_for(DatasetSplit.TEST)
    for index, source_id in enumerate(source_ids, start=1):
        rows = [
            _window_v2_row(f"g{index}-{offset}", second=offset)
            for offset in range(2)
        ]
        rows.append(_window_v2_row(f"g{index}-0", second=0))
        rows.extend(
            (
                _window_v2_row(f"g{index}-before", second=0, hour=12),
                _window_v2_row(f"g{index}-at-end", second=0, hour=14),
            )
        )
        if index == 3:
            rows.append(_window_v2_row("g1-0", second=0))
        (tmp_path / source_id).write_text("\n".join(rows) + "\n")

    scan = scan_formal_window_order_split(
        tmp_path,
        config,
        split=DatasetSplit.TEST,
    )

    assert scan.raw_in_window == {"P1": 3, "P2": 3, "P3": 4, "P4": 3}
    assert scan.duplicate["P1"] == 1
    assert scan.duplicate["P2"] == 1
    assert scan.duplicate["P3"] == 2
    assert scan.duplicate["P4"] == 1
    assert sum(scan.duplicate.values()) == 5
    assert sum(len(orders) for orders in scan.orders_by_group.values()) == 8
    assert all(
        13 * 60 * 60 <= order.arrival_time_s < 14 * 60 * 60
        for orders in scan.orders_by_group.values()
        for order in orders
    )


@pytest.mark.parametrize("platform_count", (2, 4, 8, 12, 16))
def test_formal_window_platform_allocation_is_seed_free_and_conservative(
    tmp_path: Path,
    platform_count: int,
) -> None:
    config = _window_config()
    for index, source_id in enumerate(
        config.source_files_for(DatasetSplit.TEST),
        start=1,
    ):
        rows = [
            _window_v2_row(f"g{index}-{offset}", second=offset)
            for offset in range(4)
        ]
        (tmp_path / source_id).write_text("\n".join(rows) + "\n")

    scan = scan_formal_window_order_split(
        tmp_path,
        config,
        split=DatasetSplit.TEST,
    )
    platform_ids = tuple(f"P{index}" for index in range(1, platform_count + 1))
    first = assign_formal_window_orders(scan.orders_by_group, platform_ids)
    second = assign_formal_window_orders(scan.orders_by_group, platform_ids)
    first_ids = {
        platform_id: tuple(order.canonical_order_id for order in orders)
        for platform_id, orders in first.items()
    }
    second_ids = {
        platform_id: tuple(order.canonical_order_id for order in orders)
        for platform_id, orders in second.items()
    }
    source_union = {
        order.canonical_order_id
        for orders in scan.orders_by_group.values()
        for order in orders
    }
    assigned_ids = [order_id for values in first_ids.values() for order_id in values]
    assert first_ids == second_ids
    assert len(assigned_ids) == len(set(assigned_ids))
    assert set(assigned_ids) == source_union
    if platform_count == 2:
        assert set(first_ids["P1"]) == {
            order.canonical_order_id
            for order in (*scan.orders_by_group["P1"], *scan.orders_by_group["P3"])
        }
    if platform_count == 4:
        assert set(first_ids["P1"]) == {
            order.canonical_order_id for order in scan.orders_by_group["P1"]
        }
    if platform_count == 8:
        assert all(
            set(first_ids[platform_id]).issubset(
                {order.canonical_order_id for order in scan.orders_by_group[group]}
            )
            for group, platform_id in zip(
                ("P1", "P2", "P3", "P4", "P1", "P2", "P3", "P4"),
                platform_ids,
            )
        )
