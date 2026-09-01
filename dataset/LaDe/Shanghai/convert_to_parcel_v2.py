"""Convert the raw LaDe Shanghai CSV files into deterministic parcel-v2 rows."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections.abc import Mapping, Sequence
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo

SCHEMA_NAME = "lade_shanghai_parcel_v2"
SCHEMA_VERSION = 1
DEFAULT_SEED = 2026
CONVERSION_SEED = DEFAULT_SEED
REFERENCE_YEAR = 2026
TIMEZONE_NAME = "Asia/Shanghai"
COORDINATE_CRS = "EPSG:4326"
TARGET_DS = ("0619", "0621", "0625", "0626")
OUTPUT_COLUMNS = (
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
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PICKUP_SOURCE = _REPOSITORY_ROOT / "dataset/LaDe/Shanghai/pickup/pickup_sh.csv"
DEFAULT_DELIVERY_SOURCE = (
    _REPOSITORY_ROOT / "dataset/LaDe/Shanghai/delivery/delivery_sh.csv"
)
DEFAULT_OUTPUT_ROOT = _REPOSITORY_ROOT / "dataset/LaDe/Shanghai/parcel_v2"


class _StableRowDigest:
    """A streaming, row-order-independent SHA-256 source digest.

    The raw files are large enough that retaining every row merely to sort it
    would defeat the converter's streaming boundary.  Each normalized row is
    hashed independently, and two modular multiset accumulators retain both
    order independence and duplicate rows before a final SHA-256 digest.
    """

    _MODULUS = 1 << 256

    def __init__(self) -> None:
        self.count = 0
        self._sum = 0
        self._square_sum = 0

    def update(self, row: Mapping[str, str], fieldnames: Sequence[str]) -> None:
        normalized = [
            (field, row.get(field, ""))
            for field in fieldnames
        ]
        if None in row:
            normalized.append(("__extra__", tuple(row[None] or ())))
        encoded = json.dumps(
            normalized,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        value = int.from_bytes(sha256(encoded).digest(), "big")
        self.count += 1
        self._sum = (self._sum + value) % self._MODULUS
        self._square_sum = (self._square_sum + value * value) % self._MODULUS

    def hexdigest(self) -> str:
        payload = b"".join(
            (
                self.count.to_bytes(8, "big"),
                self._sum.to_bytes(32, "big"),
                self._square_sum.to_bytes(32, "big"),
            )
        )
        return sha256(payload).hexdigest()


def _stable_uint64(*parts: object) -> int:
    digest = sha256()
    for part in parts:
        encoded = str(part).encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
    return int.from_bytes(digest.digest()[:8], "big")


def _normalize_ds(value: object) -> str:
    text = str(value or "").strip()
    if len(text) == 8 and text.isdigit():
        text = text[-4:]
    if len(text) == 3 and text.isdigit():
        text = text.zfill(4)
    if len(text) != 4 or not text.isdigit():
        return text
    return text


def _selected_days(selected_ds: Sequence[str]) -> tuple[str, ...]:
    normalized = {_normalize_ds(value) for value in selected_ds}
    normalized.discard("")
    if not normalized:
        raise ValueError("selected_ds must contain at least one day")
    invalid = sorted(day for day in normalized if len(day) != 4 or not day.isdigit())
    if invalid:
        raise ValueError(f"selected_ds contains invalid values: {invalid}")
    return tuple(sorted(normalized))


def _parse_event_time(
    value: str,
    *,
    role: str,
    source_name: str,
    line_number: int,
    reference_year: int,
    timezone: ZoneInfo,
) -> tuple[int, str]:
    text = str(value or "").strip()
    if not text:
        raise ValueError(
            f"{source_name}:{line_number} has an empty {role}_time field"
        )
    try:
        event = datetime.strptime(
            f"{reference_year}-{text}",
            "%Y-%m-%d %H:%M:%S",
        ).replace(tzinfo=timezone)
    except ValueError as exc:
        raise ValueError(
            f"{source_name}:{line_number} has an invalid {role}_time: {text!r}"
        ) from exc
    return int(event.timestamp()), event.strftime("%m%d")


def _coordinate(
    value: str,
    *,
    axis: str,
    source_name: str,
    line_number: int,
) -> str:
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{source_name}:{line_number} has an invalid {axis}: {value!r}"
        ) from exc
    if not math.isfinite(number):
        raise ValueError(
            f"{source_name}:{line_number} has a non-finite {axis}: {value!r}"
        )
    if axis.endswith("lng") and not -180.0 <= number <= 180.0:
        raise ValueError(f"{source_name}:{line_number} has an invalid longitude")
    if axis.endswith("lat") and not -90.0 <= number <= 90.0:
        raise ValueError(f"{source_name}:{line_number} has an invalid latitude")
    return str(number)


def _derived_attributes(
    *,
    seed: int,
    role: str,
    raw_order_id: str,
    day: str,
    event_epoch_s: int,
    pickup_lng: str,
    pickup_lat: str,
) -> tuple[int, int, int]:
    identity = (
        seed,
        role,
        raw_order_id,
        day,
        event_epoch_s,
        pickup_lng,
        pickup_lat,
    )
    fare = 10 + _stable_uint64(*identity, "fare") % 6 if role == "pickup" else 0
    capacity = 2 + _stable_uint64(*identity, "capacity") % 9
    return (0 if role == "pickup" else 1), fare, capacity


def _increment(
    counts: dict[str, dict[str, int]],
    day: str,
    role: str,
) -> None:
    counts.setdefault(day, {"pickup": 0, "delivery": 0})[role] += 1


def _empty_selected_counts(days: Sequence[str]) -> dict[str, dict[str, int]]:
    return {day: {"pickup": 0, "delivery": 0} for day in days}


def _source_required_fields(role: str) -> tuple[str, ...]:
    event_field = "pickup_time" if role == "pickup" else "delivery_time"
    return ("order_id", "ds", event_field, "lng", "lat")


def _read_source(
    source_path: Path,
    *,
    role: str,
    selected_days: set[str],
    reference_year: int,
    timezone: ZoneInfo,
    seed: int,
    records_by_day: dict[str, list[tuple[tuple[object, ...], tuple[str, ...]]]],
    raw_counts: dict[str, dict[str, int]],
    selected_counts: dict[str, dict[str, int]],
    mismatch_counts: dict[str, dict[str, int]],
) -> dict[str, object]:
    source_path = source_path.resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"source file does not exist: {source_path}")

    digest = _StableRowDigest()
    raw_count = 0
    selected_count = 0
    with source_path.open("r", encoding="utf-8-sig", newline="") as source_file:
        reader = csv.DictReader(source_file)
        fieldnames = tuple(reader.fieldnames or ())
        missing_header = sorted(
            set(_source_required_fields(role)).difference(fieldnames)
        )
        if missing_header:
            raise ValueError(
                f"{source_path.name} is missing required columns: {missing_header}"
            )
        for line_number, row in enumerate(reader, start=2):
            digest.update(row, fieldnames)
            raw_count += 1
            raw_day = _normalize_ds(row.get("ds"))
            _increment(raw_counts, raw_day or "unknown", role)
            if raw_day not in selected_days:
                continue

            raw_order_id = str(row.get("order_id") or "").strip()
            if not raw_order_id:
                raise ValueError(f"{source_path.name}:{line_number} has an empty order_id")
            event_field = "pickup_time" if role == "pickup" else "delivery_time"
            event_epoch_s, event_day = _parse_event_time(
                row.get(event_field, ""),
                role=role,
                source_name=source_path.name,
                line_number=line_number,
                reference_year=reference_year,
                timezone=timezone,
            )
            pickup_lng = _coordinate(
                row.get("lng", ""),
                axis="pickup_lng",
                source_name=source_path.name,
                line_number=line_number,
            )
            pickup_lat = _coordinate(
                row.get("lat", ""),
                axis="pickup_lat",
                source_name=source_path.name,
                line_number=line_number,
            )
            tag, fare, capacity = _derived_attributes(
                seed=seed,
                role=role,
                raw_order_id=raw_order_id,
                day=raw_day,
                event_epoch_s=event_epoch_s,
                pickup_lng=pickup_lng,
                pickup_lat=pickup_lat,
            )
            output_row = (
                f"{role}:{raw_order_id}",
                str(event_epoch_s),
                str(event_epoch_s),
                pickup_lng,
                pickup_lat,
                pickup_lng,
                pickup_lat,
                str(tag),
                str(fare),
                str(capacity),
            )
            records_by_day.setdefault(raw_day, []).append(
                ((event_epoch_s, tag, output_row[0], output_row), output_row)
            )
            _increment(selected_counts, raw_day, role)
            selected_count += 1
            if event_day != raw_day:
                mismatch_counts[role][raw_day] = (
                    mismatch_counts[role].get(raw_day, 0) + 1
                )

    return {
        "source_file": source_path.name,
        "source_sha256": digest.hexdigest(),
        "raw_count": raw_count,
        "selected_count": selected_count,
        "written_count": selected_count,
    }


def _write_rows_atomically(
    output_root: Path,
    day: str,
    records: Sequence[tuple[tuple[object, ...], tuple[str, ...]]],
    *,
    reference_year: int,
) -> None:
    output_path = output_root / f"order_{reference_year}{day}"
    temporary_path = output_root / f".{output_path.name}.{os.getpid()}.tmp"
    try:
        with temporary_path.open("w", encoding="utf-8", newline="") as output_file:
            writer = csv.writer(output_file, lineterminator="\n")
            for _, output_row in sorted(records, key=lambda item: item[0]):
                writer.writerow(output_row)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _write_metadata_atomically(output_root: Path, metadata: Mapping[str, object]) -> None:
    metadata_path = output_root / "metadata.json"
    temporary_path = output_root / f".metadata.{os.getpid()}.tmp"
    try:
        temporary_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, metadata_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def convert_lade_shanghai(
    pickup_source: Path | str | None = None,
    delivery_source: Path | str | None = None,
    output_root: Path | str | None = None,
    *,
    selected_ds: Sequence[str] = TARGET_DS,
    seed: int = DEFAULT_SEED,
    reference_year: int = REFERENCE_YEAR,
    timezone_name: str = TIMEZONE_NAME,
    timezone: str | None = None,
) -> dict[str, object]:
    """Convert selected raw Shanghai days and return the written metadata.

    ``ds`` selects the output day.  The event field supplies the event time,
    so a calendar date that disagrees with ``ds`` is retained and audited.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if isinstance(reference_year, bool) or not isinstance(reference_year, int):
        raise TypeError("reference_year must be an integer")
    if timezone is not None:
        timezone_name = timezone
    selected_days = _selected_days(selected_ds)
    timezone = ZoneInfo(timezone_name)
    pickup_path = Path(pickup_source or DEFAULT_PICKUP_SOURCE)
    delivery_path = Path(delivery_source or DEFAULT_DELIVERY_SOURCE)
    destination = Path(output_root or DEFAULT_OUTPUT_ROOT).resolve()
    destination.mkdir(parents=True, exist_ok=True)

    records_by_day: dict[
        str,
        list[tuple[tuple[object, ...], tuple[str, ...]]],
    ] = {day: [] for day in selected_days}
    raw_counts: dict[str, dict[str, int]] = {}
    selected_counts = _empty_selected_counts(selected_days)
    mismatch_counts: dict[str, dict[str, int]] = {
        "pickup": {},
        "delivery": {},
    }
    source_summaries = {}
    for role, source_path in (
        ("pickup", pickup_path),
        ("delivery", delivery_path),
    ):
        source_summaries[role] = _read_source(
            source_path,
            role=role,
            selected_days=set(selected_days),
            reference_year=reference_year,
            timezone=timezone,
            seed=seed,
            records_by_day=records_by_day,
            raw_counts=raw_counts,
            selected_counts=selected_counts,
            mismatch_counts=mismatch_counts,
        )

    written_counts = _empty_selected_counts(selected_days)
    for day in selected_days:
        records = records_by_day[day]
        _write_rows_atomically(
            destination,
            day,
            records,
            reference_year=reference_year,
        )
        for _, output_row in records:
            role = "pickup" if output_row[7] == "0" else "delivery"
            _increment(written_counts, day, role)

    metadata: dict[str, object] = {
        "schema_name": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "reference_year": reference_year,
        "timezone": timezone_name,
        "crs": COORDINATE_CRS,
        "selected_ds": list(selected_days),
        "output_columns": list(OUTPUT_COLUMNS),
        "counts": {
            "raw": {
                day: raw_counts[day]
                for day in sorted(raw_counts)
            },
            "selected": {
                day: selected_counts[day]
                for day in selected_days
            },
            "written": {
                day: written_counts[day]
                for day in selected_days
            },
        },
        "mismatch_counts": {
            "pickup": {
                day: mismatch_counts["pickup"][day]
                for day in sorted(mismatch_counts["pickup"])
            },
            "delivery": {
                day: mismatch_counts["delivery"][day]
                for day in sorted(mismatch_counts["delivery"])
            },
            "total": sum(
                sum(role_counts.values()) for role_counts in mismatch_counts.values()
            ),
        },
        "sources": source_summaries,
        "rules": {
            "selection": "raw ds",
            "event_time": {
                "pickup": "pickup_time",
                "delivery": "delivery_time",
            },
            "event_timezone": timezone_name,
            "endpoint_coordinates": "lng/lat copied to both endpoint pairs",
            "timestamp": "start_epoch_s=end_epoch_s=event time",
            "id_namespace": {
                "pickup": "pickup:<raw order_id>",
                "delivery": "delivery:<raw order_id>",
            },
            "fare": {
                "pickup": "deterministic integer in [10, 15]",
                "delivery": 0,
            },
            "capacity": "deterministic integer in [2, 10]",
            "source_digest": "order-independent SHA-256 of normalized source rows",
            "attribute_digest": "SHA-256 over typed semantic identities",
            "coordinates": "WGS84 / EPSG:4326 without coordinate transform",
        },
    }
    _write_metadata_atomically(destination, metadata)
    return metadata


def convert_to_parcel_v2(
    pickup_source: Path | str | None = None,
    delivery_source: Path | str | None = None,
    output_root: Path | str | None = None,
    **kwargs: object,
) -> dict[str, object]:
    """Compatibility name for callers that use the script's file name."""
    return convert_lade_shanghai(
        pickup_source,
        delivery_source,
        output_root,
        **kwargs,
    )


def convert_selected_days(
    pickup_source: Path | str | None = None,
    delivery_source: Path | str | None = None,
    output_root: Path | str | None = None,
    **kwargs: object,
) -> dict[str, object]:
    """Explicit alias emphasizing that selection is based on raw ``ds``."""
    return convert_lade_shanghai(
        pickup_source,
        delivery_source,
        output_root,
        **kwargs,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert selected LaDe Shanghai days into parcel-v2 files"
    )
    parser.add_argument("--pickup-source", type=Path, default=DEFAULT_PICKUP_SOURCE)
    parser.add_argument("--delivery-source", type=Path, default=DEFAULT_DELIVERY_SOURCE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--selected-ds", nargs="+", default=TARGET_DS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--reference-year", type=int, default=REFERENCE_YEAR)
    parser.add_argument("--timezone", default=TIMEZONE_NAME)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    metadata = convert_lade_shanghai(
        args.pickup_source,
        args.delivery_source,
        args.output_root,
        selected_ds=args.selected_ds,
        seed=args.seed,
        reference_year=args.reference_year,
        timezone_name=args.timezone,
    )
    print(json.dumps(metadata, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
