from __future__ import annotations

import csv
import json
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo

from dataset.LaDe.Shanghai.convert_to_parcel_v2 import convert_lade_shanghai

PICKUP_HEADER = (
    "order_id,region_id,city,courier_id,accept_time,time_window_start,"
    "time_window_end,lng,lat,aoi_id,aoi_type,pickup_time,pickup_gps_time,"
    "pickup_gps_lng,pickup_gps_lat,accept_gps_time,accept_gps_lng,"
    "accept_gps_lat,ds\n"
)
DELIVERY_HEADER = (
    "order_id,region_id,city,courier_id,lng,lat,aoi_id,aoi_type,accept_time,"
    "accept_gps_time,accept_gps_lng,accept_gps_lat,delivery_time,"
    "delivery_gps_time,delivery_gps_lng,delivery_gps_lat,ds\n"
)


def _write_fixture(
    root: Path,
    *,
    pickup_rows: list[str],
    delivery_rows: list[str],
) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    pickup_path = root / "pickup.csv"
    delivery_path = root / "delivery.csv"
    pickup_path.write_text(PICKUP_HEADER + "".join(pickup_rows), encoding="utf-8")
    delivery_path.write_text(
        DELIVERY_HEADER + "".join(delivery_rows), encoding="utf-8"
    )
    return pickup_path, delivery_path


def _pickup_row(
    order_id: str,
    *,
    ds: str,
    pickup_time: str,
    lng: str = "121.5000",
    lat: str = "31.2000",
) -> str:
    return (
        f"{order_id},0,Shanghai,courier,06-19 08:00:00,06-19 09:00:00,"
        f"06-19 11:00:00,{lng},{lat},aoi,14,{pickup_time},{pickup_time},"
        f"{lng},{lat},,,,{ds}\n"
    )


def _delivery_row(
    order_id: str,
    *,
    ds: str,
    delivery_time: str,
    lng: str = "121.6000",
    lat: str = "31.3000",
) -> str:
    return (
        f"{order_id},1,Shanghai,courier,{lng},{lat},aoi,1,"
        f"06-19 08:00:00,06-19 08:00:00,{lng},{lat},{delivery_time},"
        f"{delivery_time},{lng},{lat},{ds}\n"
    )


def _read_rows(output_root: Path, day: str) -> list[list[str]]:
    return list(csv.reader((output_root / f"order_2026{day}").read_text().splitlines()))


def _semantic_metadata(metadata: dict[str, object]) -> dict[str, object]:
    copied = json.loads(json.dumps(metadata))
    for source in copied["sources"].values():
        source.pop("source_file", None)
        source.pop("source_sha256", None)
    return copied


def test_conversion_selects_raw_ds_and_maps_typed_events_and_attributes(
    tmp_path: Path,
) -> None:
    pickup_path, delivery_path = _write_fixture(
        tmp_path / "raw",
        pickup_rows=[
            _pickup_row(
                "shared-id",
                ds="0619",
                pickup_time="06-19 09:15:00",
                lng="121.5000",
                lat="31.2000",
            ),
            _pickup_row(
                "not-selected",
                ds="0620",
                pickup_time="06-20 09:15:00",
            ),
        ],
        delivery_rows=[
            _delivery_row(
                "shared-id",
                ds="0619",
                delivery_time="06-19 10:20:00",
                lng="121.6000",
                lat="31.3000",
            )
        ],
    )
    output_root = tmp_path / "parcel_v2"

    metadata = convert_lade_shanghai(
        pickup_path,
        delivery_path,
        output_root,
        selected_ds=("0619",),
        seed=17,
    )

    rows = _read_rows(output_root, "0619")
    assert len(rows) == 2
    by_tag = {row[7]: row for row in rows}

    pickup = by_tag["0"]
    assert pickup[0] == "pickup:shared-id"
    assert pickup[1:3] == ["1781831700", "1781831700"]
    assert pickup[3:7] == ["121.5", "31.2", "121.5", "31.2"]
    assert 10 <= int(pickup[8]) <= 15
    assert 2 <= int(pickup[9]) <= 10

    delivery = by_tag["1"]
    assert delivery[0] == "delivery:shared-id"
    assert delivery[1:3] == ["1781835600", "1781835600"]
    assert delivery[3:7] == ["121.6", "31.3", "121.6", "31.3"]
    assert delivery[8] == "0"
    assert 2 <= int(delivery[9]) <= 10

    assert all(len(row) == 10 for row in rows)
    assert pickup[0] != delivery[0]
    assert metadata["schema_name"] == "lade_shanghai_parcel_v2"
    assert metadata["reference_year"] == 2026
    assert metadata["timezone"] == "Asia/Shanghai"
    assert metadata["crs"] == "EPSG:4326"
    assert metadata["sources"]["pickup"]["source_sha256"] == sha256(
        pickup_path.read_bytes()
    ).hexdigest()
    assert metadata["sources"]["delivery"]["source_sha256"] == sha256(
        delivery_path.read_bytes()
    ).hexdigest()
    assert metadata["counts"]["raw"]["0620"]["pickup"] == 1
    assert metadata["counts"]["selected"]["0619"] == {
        "pickup": 1,
        "delivery": 1,
    }
    assert metadata["counts"]["written"]["0619"] == {
        "pickup": 1,
        "delivery": 1,
    }


def test_event_date_mismatch_is_allowed_and_audited(tmp_path: Path) -> None:
    pickup_path, delivery_path = _write_fixture(
        tmp_path,
        pickup_rows=[
            _pickup_row(
                "mismatch",
                ds="0621",
                pickup_time="06-19 09:15:00",
            )
        ],
        delivery_rows=[],
    )

    metadata = convert_lade_shanghai(
        pickup_path,
        delivery_path,
        tmp_path / "output",
        selected_ds=("0621",),
    )

    rows = _read_rows(tmp_path / "output", "0621")
    assert rows[0][1:3] == ["1781831700", "1781831700"]
    assert metadata["mismatch_counts"] == {
        "pickup": {"0621": 1},
        "delivery": {},
        "total": 1,
    }


def test_output_and_metadata_are_independent_of_input_row_order(
    tmp_path: Path,
) -> None:
    pickup_rows = [
        _pickup_row("p-2", ds="0619", pickup_time="06-19 09:02:00"),
        _pickup_row("p-1", ds="0619", pickup_time="06-19 09:01:00"),
    ]
    delivery_rows = [
        _delivery_row("d-2", ds="0619", delivery_time="06-19 09:04:00"),
        _delivery_row("d-1", ds="0619", delivery_time="06-19 09:03:00"),
    ]
    first_raw = tmp_path / "first-raw"
    second_raw = tmp_path / "second-raw"
    first_pickup, first_delivery = _write_fixture(
        first_raw,
        pickup_rows=pickup_rows,
        delivery_rows=delivery_rows,
    )
    second_pickup, second_delivery = _write_fixture(
        second_raw,
        pickup_rows=list(reversed(pickup_rows)),
        delivery_rows=list(reversed(delivery_rows)),
    )

    first_root = tmp_path / "first-output"
    second_root = tmp_path / "second-output"
    first_metadata = convert_lade_shanghai(
        first_pickup,
        first_delivery,
        first_root,
        selected_ds=("0619", "0621"),
        seed=23,
    )
    second_metadata = convert_lade_shanghai(
        second_pickup,
        second_delivery,
        second_root,
        selected_ds=("0619", "0621"),
        seed=23,
    )

    assert _semantic_metadata(first_metadata) == _semantic_metadata(second_metadata)
    assert first_metadata["sources"]["pickup"]["source_sha256"] != second_metadata[
        "sources"
    ]["pickup"]["source_sha256"]
    for day in ("0619", "0621"):
        assert (first_root / f"order_2026{day}").read_bytes() == (
            second_root / f"order_2026{day}"
        ).read_bytes()

    expected_epoch = int(
        datetime(2026, 6, 19, 9, 1, tzinfo=ZoneInfo("Asia/Shanghai")).timestamp()
    )
    assert _read_rows(first_root, "0619")[0][1] == str(expected_epoch)
    assert json.loads((first_root / "metadata.json").read_text()) == first_metadata
