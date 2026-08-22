from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from config import DatasetConfig, DatasetSplit, PlatformSourceFiles
from env.Domain import GeoPoint
from env.Preparation import _combine_platform_pools
from env.utils.GraphUtils import Region, RegionIndex
from env.utils.TaskUtils import load_platform_order_splits


_TIMEZONE = ZoneInfo("Asia/Shanghai")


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


def test_old_schema_v31_snapshot_defaults_new_quotas_to_uniform() -> None:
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
