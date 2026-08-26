from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from config import DatasetConfig, DatasetSplit, ParcelConfig, PlatformSourceFiles
from env.Domain import GeoPoint, ParcelType
from env.utils.TaskUtils import (
    ManifestEntry,
    PartitionManifest,
    materialize_parcels,
    read_canonical_orders,
    scan_platform_order_split_bounds,
)
from env.utils import TaskUtils


def _v2_config() -> DatasetConfig:
    return replace(
        DatasetConfig(),
        schema_name="didi_chengdu_parcel_v2",
        arrival_window_start_s=0,
        arrival_window_end_s=86_400,
    )


def test_bounds_scan_can_ignore_outside_map_reference_points(tmp_path: Path) -> None:
    source_name = "order_20161101"
    (tmp_path / source_name).write_text(
        "pickup,1477964800,1477964900,104.0,30.0,104.1,30.1,0,12.34,7\n"
        "dropoff,1477965000,1477965200,104.2,30.2,140.3,50.3,1,0.00,4\n",
        encoding="utf-8",
    )
    config = replace(
        _v2_config(),
        train_source_files=("order_train",),
        validation_source_files=("order_validation",),
        test_source_files=(source_name,),
        platform_source_files=(
            PlatformSourceFiles(
                platform_id="P1",
                train_source_files=("order_train",),
                validation_source_files=("order_validation",),
                test_source_files=(source_name,),
            ),
        ),
    )

    scan = scan_platform_order_split_bounds(
        tmp_path,
        config,
        split=DatasetSplit.TEST,
        platform_ids=("P1",),
        point_bounds=(100.0, 20.0, 110.0, 40.0),
    )

    min_lng, min_lat, max_lng, max_lat = scan.reference_bounds.source_bounds
    assert min_lng == pytest.approx(104.0, abs=0.01)
    assert min_lat == pytest.approx(30.0, abs=0.01)
    assert max_lng == pytest.approx(104.2, abs=0.01)
    assert max_lat == pytest.approx(30.2, abs=0.01)


def test_v2_reader_decodes_tag_fare_capacity_and_keeps_start_time(
    tmp_path: Path,
) -> None:
    source = tmp_path / "order_20161101"
    source.write_text(
        "pickup,1477964800,1477964900,104.0,30.0,104.1,30.1,0,12.34,7\n"
        "dropoff,1477965000,1477965200,104.2,30.2,104.3,30.3,1,0.00,4\n",
        encoding="utf-8",
    )

    orders = read_canonical_orders((source,), _v2_config())

    by_id = {order.raw_order_id: order for order in orders}
    assert by_id["pickup"].parcel_type is ParcelType.PICKUP
    assert by_id["pickup"].fare_amount == pytest.approx(12.34)
    assert by_id["pickup"].capacity_units == 7
    assert by_id["dropoff"].parcel_type is ParcelType.DROPOFF
    assert by_id["dropoff"].fare_amount == 0.0
    assert by_id["dropoff"].capacity_units == 4
    assert by_id["dropoff"].start_epoch_s == 1477965000

    class Road:
        def nearest_node_ids_within(self, points, *, max_distance_m):
            assert max_distance_m == _v2_config().max_map_match_distance_m
            return tuple(f"n{index}" for index, _ in enumerate(points))

    class Regions:
        has_point_bounds = True

        def region_id_for_point(self, location):
            return "R1"

    class Stations:
        def station_for_region(self, region_id):
            return SimpleNamespace(station_id="S1")

    candidates = TaskUtils._locate_candidates(
        orders=orders,
        road_network=Road(),
        region_index=Regions(),
        station_index=Stations(),
        dataset_config=_v2_config(),
    )
    assert len(candidates) == 2
    by_type = {candidate.parcel_type: candidate for candidate in candidates}
    assert by_type[ParcelType.PICKUP].location == by_id["pickup"].pickup_location
    assert by_type[ParcelType.DROPOFF].location == by_id["dropoff"].dropoff_location
    assert by_type[ParcelType.PICKUP].dispatch_station_id is None
    assert by_type[ParcelType.DROPOFF].dispatch_station_id == "S1"


def test_manifest_round_trip_materializes_per_parcel_economics(
    tmp_path: Path,
) -> None:
    entry = ManifestEntry(
        canonical_order_id="source:semantic",
        source_partition="order_20161101",
        raw_order_id="pickup",
        origin_platform_id="P1",
        parcel_type=ParcelType.PICKUP,
        arrival_time_s=1_000,
        road_node_id="n1",
        location=GeoPoint(longitude_deg=104.0, latitude_deg=30.0),
        region_id="R1",
        dispatch_station_id=None,
        fare_amount=13.57,
        capacity_units=8,
    )
    manifest = PartitionManifest(
        dataset_name="chengdu",
        master_seed=7,
        platform_ids=("P1",),
        entries=(entry,),
    )
    path = tmp_path / "manifest.jsonl"
    manifest.write(path)

    restored = PartitionManifest.read(path)
    parcel = materialize_parcels(
        manifest=restored,
        parcel_config=replace(
            ParcelConfig(),
            synthetic_pickup_fare_amount=1.0,
            synthetic_capacity_units_per_parcel=1,
        ),
        master_seed=7,
    )[0]

    assert restored.schema_version == 3
    assert parcel.fare_amount == pytest.approx(13.57)
    assert parcel.capacity_units == 8

    lines = path.read_text(encoding="utf-8").splitlines()
    legacy_header = json.loads(lines[0])
    legacy_header["schema_version"] = 2
    path.write_text(
        "\n".join((json.dumps(legacy_header), *lines[1:])) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="manifest schema version"):
        PartitionManifest.read(path)


@pytest.mark.parametrize(
    "row,match",
    [
        ("id,1,2,104,30,104,30,2,12.00,3\n", "tag must be 0 or 1"),
        ("id,1,2,104,30,104,30,0,0.00,3\n", "fare violates"),
        ("id,1,2,104,30,104,30,1,0.00,11\n", "capacity violates"),
    ],
)
def test_v2_reader_rejects_invalid_attributes(
    tmp_path: Path,
    row: str,
    match: str,
) -> None:
    source = tmp_path / "order_bad"
    source.write_text(row, encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        read_canonical_orders((source,), _v2_config())
