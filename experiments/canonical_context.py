"""Deterministic, immutable inputs shared by points on one experiment axis.

The axis context owns data ordering.  A point only asks for prefixes of that
already shuffled maximum pool; its point seed is intentionally not consulted
here and remains available to algorithm-specific randomness.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from hashlib import blake2b, sha256
from math import isfinite, nextafter
from numbers import Real
from random import Random
from typing import Any

from env.Domain import ParcelType, Station, VehicleSnapshot
from env.utils.GraphUtils import Region
from env.utils.TaskUtils import CanonicalOrder
from experiments.specs import ExperimentPoint, get_preset

_SECONDS_PER_DAY = 86_400.0
_MAX_SEED = 2**63
_FORMAL_PICKUP_DEADLINE_S = 720.0


class _FrozenDict(dict):
    """A small JSON- and pickle-friendly immutable dict implementation."""

    __slots__ = ()

    def _immutable(self, *args: object, **kwargs: object) -> None:
        raise TypeError("mapping is immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable
    __ior__ = _immutable

    def __reduce__(self) -> tuple[type[_FrozenDict], tuple[dict[Any, Any]]]:
        return type(self), (dict(self),)

    def copy(self) -> _FrozenDict:
        return type(self)(self)


def _canonical_preset_name(preset: str) -> str:
    if type(preset) is not str or not preset:
        raise ValueError("preset must be a non-empty string")
    return get_preset(preset).name


def derive_axis_seed(master_seed: int, preset: str, axis_name: str) -> int:
    """Derive the one stable data-order seed for an experiment axis."""

    if type(master_seed) is not int or master_seed < 0:
        raise ValueError("master_seed must be a non-negative integer")
    if type(axis_name) is not str or not axis_name:
        raise ValueError("axis_name must be a non-empty string")
    canonical_preset = _canonical_preset_name(preset)
    payload = (
        f"{master_seed}\0{canonical_preset}\0{axis_name}"
    ).encode()
    digest = blake2b(payload, digest_size=8, person=b"exp-axis-v1").digest()
    return int.from_bytes(digest, "big") & (_MAX_SEED - 1)


def _require_window_bound(name: str, value: object) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    return value


def compress_seconds_of_day(
    seconds_of_day: float,
    *,
    window_start_s: int,
    window_end_s: int,
) -> float:
    """Linearly map one full-day second into a half-open experiment window."""

    if isinstance(seconds_of_day, bool) or not isinstance(seconds_of_day, Real):
        raise TypeError("seconds_of_day must be a real number")
    seconds = float(seconds_of_day)
    if not isfinite(seconds) or seconds < 0.0 or seconds >= _SECONDS_PER_DAY:
        raise ValueError("seconds_of_day must be finite and in [0, 86400)")

    start = _require_window_bound("window_start_s", window_start_s)
    end = _require_window_bound("window_end_s", window_end_s)
    if start < 0 or end <= start or end > int(_SECONDS_PER_DAY):
        raise ValueError("window must satisfy 0 <= start < end <= 86400")

    mapped = start + seconds * (end - start) / _SECONDS_PER_DAY
    if not isfinite(mapped) or mapped < start:
        raise ValueError("mapped time is outside the requested half-open window")
    if mapped >= end:
        mapped = nextafter(float(end), float(start))
    if not start <= mapped < end:
        raise ValueError("mapped time is outside the requested half-open window")
    return mapped


def pickup_deadline_s(
    arrival_time_s: float,
    *,
    offset_s: float = _FORMAL_PICKUP_DEADLINE_S,
) -> float:
    """Return the formal pickup deadline derived from an arrival time."""

    for name, value in (("arrival_time_s", arrival_time_s), ("offset_s", offset_s)):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number")
        if not isfinite(float(value)):
            raise ValueError(f"{name} must be finite")
    if float(arrival_time_s) < 0.0 or float(offset_s) < 0.0:
        raise ValueError("arrival_time_s and offset_s must be non-negative")
    deadline = float(arrival_time_s) + float(offset_s)
    if not isfinite(deadline):
        raise ValueError("pickup deadline must be finite")
    return deadline


# A descriptive alias keeps call sites that use the verb form readable.
derive_pickup_deadline = pickup_deadline_s


def _normalise_counts(
    name: str,
    values: Mapping[str, int],
) -> _FrozenDict:
    if not isinstance(values, Mapping):
        raise TypeError(f"{name} must be a mapping")
    copied: dict[str, int] = {}
    for platform_id, count in values.items():
        if type(platform_id) is not str or not platform_id:
            raise ValueError(f"{name} platform IDs must be non-empty strings")
        if type(count) is not int or count < 0:
            raise ValueError(f"{name} must contain non-negative integers")
        copied[platform_id] = count
    if not copied:
        raise ValueError(f"{name} must cover at least one platform")
    return _FrozenDict(
        (platform_id, copied[platform_id])
        for platform_id in sorted(copied, key=_stable_identifier_key)
    )


def _normalise_time_mapping(values: Mapping[str, float | str]) -> _FrozenDict:
    if not isinstance(values, Mapping):
        raise TypeError("time_mapping must be a mapping")
    copied: dict[str, float | str] = {}
    for key, value in values.items():
        if type(key) is not str or not key:
            raise ValueError("time_mapping keys must be non-empty strings")
        if isinstance(value, bool):
            raise TypeError("time_mapping values cannot be bool")
        if isinstance(value, Real):
            numeric = float(value)
            if not isfinite(numeric):
                raise ValueError("time_mapping numeric values must be finite")
            copied[key] = numeric
        elif type(value) is str:
            if not value:
                raise ValueError("time_mapping string values must be non-empty")
            copied[key] = value
        else:
            raise TypeError("time_mapping values must be finite numbers or strings")
    if not copied:
        raise ValueError("time_mapping must be non-empty")
    return _FrozenDict((key, copied[key]) for key in sorted(copied))


def _manifest_payload(
    *,
    preset: str,
    axis_name: str,
    dataset_split: str,
    canonical_seed: int,
    road_fingerprint: str,
    region_station_fingerprint: str,
    source_ids: tuple[str, ...],
    pickup_counts_by_platform: Mapping[str, int],
    dropoff_counts_by_platform: Mapping[str, int],
    ev_counts_by_platform: Mapping[str, int],
    time_mapping: Mapping[str, float | str],
) -> dict[str, object]:
    return {
        "preset": _canonical_preset_name(preset),
        "axis_name": axis_name,
        "dataset_split": dataset_split,
        "canonical_seed": canonical_seed,
        "road_fingerprint": road_fingerprint,
        "region_station_fingerprint": region_station_fingerprint,
        "source_ids": list(source_ids),
        "pickup_counts_by_platform": dict(
            sorted(pickup_counts_by_platform.items(), key=lambda item: _stable_identifier_key(item[0]))
        ),
        "dropoff_counts_by_platform": dict(
            sorted(dropoff_counts_by_platform.items(), key=lambda item: _stable_identifier_key(item[0]))
        ),
        "ev_counts_by_platform": dict(
            sorted(ev_counts_by_platform.items(), key=lambda item: _stable_identifier_key(item[0]))
        ),
        "time_mapping": dict(sorted(_normalise_time_mapping(time_mapping).items())),
    }


def _canonical_json(value: object) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _canonical_value(value: object) -> object:
    """Encode domain values without relying on repr or mapping iteration."""

    if isinstance(value, Enum):
        return {
            "__enum__": f"{type(value).__module__}.{type(value).__qualname__}",
            "value": _canonical_value(value.value),
        }
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "__dataclass__": f"{type(value).__module__}.{type(value).__qualname__}",
            "fields": {
                item.name: _canonical_value(getattr(value, item.name))
                for item in fields(value)
            },
        }
    if isinstance(value, Mapping):
        entries = [
            (_canonical_value(key), _canonical_value(item))
            for key, item in value.items()
        ]
        entries.sort(key=lambda item: _canonical_json(item[0]))
        return {"__mapping__": entries}
    if isinstance(value, (tuple, list)):
        return {
            "__sequence__": type(value).__name__,
            "items": [_canonical_value(item) for item in value],
        }
    if isinstance(value, (set, frozenset)):
        items = [_canonical_value(item) for item in value]
        items.sort(key=_canonical_json)
        return {"__set__": items}
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError("fingerprint payload contains a non-finite float")
        return {"__float__": value.hex()}
    raise TypeError(f"unsupported fingerprint payload type: {type(value)!r}")


def canonical_manifest_fingerprint(
    *,
    preset: str,
    axis_name: str,
    dataset_split: str,
    canonical_seed: int,
    road_fingerprint: str,
    region_station_fingerprint: str,
    source_ids: tuple[str, ...],
    pickup_counts_by_platform: Mapping[str, int],
    dropoff_counts_by_platform: Mapping[str, int],
    ev_counts_by_platform: Mapping[str, int],
    time_mapping: Mapping[str, float | str],
) -> str:
    """Return the SHA-256 identity for a manifest's non-fingerprint fields."""

    payload = _manifest_payload(
        preset=preset,
        axis_name=axis_name,
        dataset_split=dataset_split,
        canonical_seed=canonical_seed,
        road_fingerprint=road_fingerprint,
        region_station_fingerprint=region_station_fingerprint,
        source_ids=tuple(sorted(source_ids)),
        pickup_counts_by_platform=pickup_counts_by_platform,
        dropoff_counts_by_platform=dropoff_counts_by_platform,
        ev_counts_by_platform=ev_counts_by_platform,
        time_mapping=time_mapping,
    )
    return sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class CanonicalContextManifest:
    """Auditable identity and maximum quotas for one canonical axis."""

    fingerprint: str
    preset: str
    axis_name: str
    dataset_split: str
    canonical_seed: int
    road_fingerprint: str
    region_station_fingerprint: str
    source_ids: tuple[str, ...]
    pickup_counts_by_platform: Mapping[str, int]
    dropoff_counts_by_platform: Mapping[str, int]
    ev_counts_by_platform: Mapping[str, int]
    time_mapping: Mapping[str, float | str]

    def __post_init__(self) -> None:
        if type(self.fingerprint) is not str or not self.fingerprint:
            raise ValueError("manifest fingerprint must be non-empty")
        preset = _canonical_preset_name(self.preset)
        if type(self.axis_name) is not str or not self.axis_name:
            raise ValueError("axis_name must be a non-empty string")
        if type(self.dataset_split) is not str or not self.dataset_split:
            raise ValueError("dataset_split must be a non-empty string")
        if type(self.canonical_seed) is not int or not 0 <= self.canonical_seed < _MAX_SEED:
            raise ValueError("canonical_seed must be an unsigned 63-bit integer")
        for name, value in (
            ("road_fingerprint", self.road_fingerprint),
            ("region_station_fingerprint", self.region_station_fingerprint),
        ):
            if type(value) is not str or not value:
                raise ValueError(f"{name} must be non-empty")

        source_ids = tuple(self.source_ids)
        if (
            not source_ids
            or any(type(source_id) is not str or not source_id for source_id in source_ids)
            or len(source_ids) != len(set(source_ids))
        ):
            raise ValueError("manifest source IDs must be non-empty and unique")
        source_ids = tuple(sorted(source_ids))
        pickup_counts = _normalise_counts(
            "pickup_counts_by_platform", self.pickup_counts_by_platform
        )
        dropoff_counts = _normalise_counts(
            "dropoff_counts_by_platform", self.dropoff_counts_by_platform
        )
        ev_counts = _normalise_counts("ev_counts_by_platform", self.ev_counts_by_platform)
        platform_ids = tuple(pickup_counts)
        if tuple(dropoff_counts) != platform_ids or tuple(ev_counts) != platform_ids:
            raise ValueError("manifest count mappings must cover identical platforms")
        time_mapping = _normalise_time_mapping(self.time_mapping)

        object.__setattr__(self, "preset", preset)
        object.__setattr__(self, "source_ids", source_ids)
        object.__setattr__(self, "pickup_counts_by_platform", pickup_counts)
        object.__setattr__(self, "dropoff_counts_by_platform", dropoff_counts)
        object.__setattr__(self, "ev_counts_by_platform", ev_counts)
        object.__setattr__(self, "time_mapping", time_mapping)

        expected = canonical_manifest_fingerprint(
            preset=preset,
            axis_name=self.axis_name,
            dataset_split=self.dataset_split,
            canonical_seed=self.canonical_seed,
            road_fingerprint=self.road_fingerprint,
            region_station_fingerprint=self.region_station_fingerprint,
            source_ids=source_ids,
            pickup_counts_by_platform=pickup_counts,
            dropoff_counts_by_platform=dropoff_counts,
            ev_counts_by_platform=ev_counts,
            time_mapping=time_mapping,
        )
        if self.fingerprint != expected:
            raise ValueError("manifest fingerprint does not match SHA-256 payload")

    def to_dict(self) -> dict[str, object]:
        return {
            "fingerprint": self.fingerprint,
            "preset": self.preset,
            "axis_name": self.axis_name,
            "dataset_split": self.dataset_split,
            "canonical_seed": self.canonical_seed,
            "road_fingerprint": self.road_fingerprint,
            "region_station_fingerprint": self.region_station_fingerprint,
            "source_ids": list(self.source_ids),
            "pickup_counts_by_platform": dict(self.pickup_counts_by_platform),
            "dropoff_counts_by_platform": dict(self.dropoff_counts_by_platform),
            "ev_counts_by_platform": dict(self.ev_counts_by_platform),
            "time_mapping": dict(self.time_mapping),
        }


def _stable_identifier_key(identifier: str) -> tuple[str, int, str]:
    prefix = identifier.rstrip("0123456789")
    suffix = identifier[len(prefix):]
    return prefix, int(suffix) if suffix else -1, identifier


def _bucket_seed(canonical_seed: int, namespace: str, platform_id: str) -> int:
    payload = f"{canonical_seed}\0{namespace}\0{platform_id}".encode()
    return int.from_bytes(
        blake2b(payload, digest_size=8, person=b"exp-axis-bkt").digest(),
        "big",
    )


def _typed_order_pools(
    orders: tuple[CanonicalOrder, ...],
    *,
    pickup_quota: int,
    dropoff_quota: int,
) -> tuple[tuple[CanonicalOrder, ...], tuple[CanonicalOrder, ...]]:
    """Split one mixed pool without reusing an untyped source identity."""

    pickup = [order for order in orders if order.parcel_type is ParcelType.PICKUP]
    dropoff = [order for order in orders if order.parcel_type is ParcelType.DROPOFF]
    untyped = [order for order in orders if order.parcel_type is None]
    pickup_needed = max(0, pickup_quota - len(pickup))
    dropoff_needed = max(0, dropoff_quota - len(dropoff))
    if pickup_needed + dropoff_needed > len(untyped):
        # Keep untyped legacy rows available to the type with the larger
        # deficit; the final quota validation reports a useful shortage.
        pickup_needed = min(pickup_needed, len(untyped))
        dropoff_needed = min(dropoff_needed, len(untyped) - pickup_needed)
    pickup.extend(untyped[:pickup_needed])
    dropoff.extend(untyped[pickup_needed : pickup_needed + dropoff_needed])
    return tuple(pickup), tuple(dropoff)


@dataclass(frozen=True, slots=True)
class CanonicalAxisContext:
    """One immutable maximum pool shared by every point on an axis."""

    manifest: CanonicalContextManifest
    orders_by_platform: Mapping[str, tuple[CanonicalOrder, ...]]
    vehicles_by_platform: Mapping[str, tuple[VehicleSnapshot, ...]]
    regions: tuple[Region, ...]
    stations: tuple[Station, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.manifest, CanonicalContextManifest):
            raise TypeError("manifest must be a CanonicalContextManifest")
        if not isinstance(self.orders_by_platform, Mapping) or not isinstance(
            self.vehicles_by_platform, Mapping
        ):
            raise TypeError("platform pools must be mappings")
        orders_input = dict(self.orders_by_platform)
        vehicles_input = dict(self.vehicles_by_platform)
        expected_platforms = tuple(self.manifest.pickup_counts_by_platform)
        if tuple(sorted(orders_input, key=_stable_identifier_key)) != expected_platforms:
            raise ValueError("order platforms do not match manifest count platforms")
        if tuple(sorted(vehicles_input, key=_stable_identifier_key)) != expected_platforms:
            raise ValueError("vehicle platforms do not match manifest count platforms")

        normalised_orders: dict[str, tuple[CanonicalOrder, ...]] = {}
        normalised_vehicles: dict[str, tuple[VehicleSnapshot, ...]] = {}
        order_ids: set[str] = set()
        vehicle_ids: set[str] = set()
        for platform_id in expected_platforms:
            raw_orders = tuple(orders_input[platform_id])
            if any(not isinstance(order, CanonicalOrder) for order in raw_orders):
                raise TypeError("orders_by_platform must contain CanonicalOrder records")
            local_order_ids = tuple(order.canonical_order_id for order in raw_orders)
            if len(local_order_ids) != len(set(local_order_ids)) or any(
                order_id in order_ids for order_id in local_order_ids
            ):
                raise ValueError("canonical order ID is reused across the context")
            order_ids.update(local_order_ids)
            ordered_orders = sorted(
                raw_orders,
                key=lambda order: _stable_identifier_key(order.canonical_order_id),
            )
            Random(_bucket_seed(self.manifest.canonical_seed, "orders", platform_id)).shuffle(
                ordered_orders
            )
            normalised_orders[platform_id] = tuple(ordered_orders)

            raw_vehicles = tuple(vehicles_input[platform_id])
            if any(not isinstance(vehicle, VehicleSnapshot) for vehicle in raw_vehicles):
                raise TypeError(
                    "vehicles_by_platform must contain VehicleSnapshot records"
                )
            if any(vehicle.platform_id != platform_id for vehicle in raw_vehicles):
                raise ValueError("vehicle platform ID does not match its pool")
            if any(vehicle.vehicle_id in vehicle_ids for vehicle in raw_vehicles):
                raise ValueError("vehicle ID is reused across the context")
            vehicle_ids.update(vehicle.vehicle_id for vehicle in raw_vehicles)
            ordered_vehicles = sorted(
                raw_vehicles,
                key=lambda vehicle: _stable_identifier_key(vehicle.vehicle_id),
            )
            Random(_bucket_seed(self.manifest.canonical_seed, "vehicles", platform_id)).shuffle(
                ordered_vehicles
            )
            normalised_vehicles[platform_id] = tuple(ordered_vehicles)

            pickup_pool, dropoff_pool = _typed_order_pools(
                normalised_orders[platform_id],
                pickup_quota=self.manifest.pickup_counts_by_platform[platform_id],
                dropoff_quota=self.manifest.dropoff_counts_by_platform[platform_id],
            )
            if len(pickup_pool) < self.manifest.pickup_counts_by_platform[platform_id]:
                raise ValueError(
                    f"pickup maximum pool is short for {platform_id}: "
                    f"available={len(pickup_pool)}, "
                    f"required={self.manifest.pickup_counts_by_platform[platform_id]}"
                )
            if len(dropoff_pool) < self.manifest.dropoff_counts_by_platform[platform_id]:
                raise ValueError(
                    f"dropoff maximum pool is short for {platform_id}: "
                    f"available={len(dropoff_pool)}, "
                    f"required={self.manifest.dropoff_counts_by_platform[platform_id]}"
                )
            if len(normalised_vehicles[platform_id]) < self.manifest.ev_counts_by_platform[platform_id]:
                raise ValueError(
                    f"EV maximum pool is short for {platform_id}: "
                    f"available={len(normalised_vehicles[platform_id])}, "
                    f"required={self.manifest.ev_counts_by_platform[platform_id]}"
                )

        regions = tuple(self.regions)
        stations = tuple(self.stations)
        if not regions or not stations:
            raise ValueError("canonical context requires Regions and Stations")
        if any(not isinstance(region, Region) for region in regions):
            raise TypeError("regions must contain Region records")
        if any(not isinstance(station, Station) for station in stations):
            raise TypeError("stations must contain Station records")
        if len({region.region_id for region in regions}) != len(regions):
            raise ValueError("Region IDs must be unique")
        if len({station.station_id for station in stations}) != len(stations):
            raise ValueError("Station IDs must be unique")

        object.__setattr__(
            self,
            "orders_by_platform",
            _FrozenDict(
                (platform_id, normalised_orders[platform_id])
                for platform_id in expected_platforms
            ),
        )
        object.__setattr__(
            self,
            "vehicles_by_platform",
            _FrozenDict(
                (platform_id, normalised_vehicles[platform_id])
                for platform_id in expected_platforms
            ),
        )
        object.__setattr__(
            self,
            "regions",
            tuple(sorted(regions, key=lambda region: _stable_identifier_key(region.region_id))),
        )
        object.__setattr__(
            self,
            "stations",
            tuple(sorted(stations, key=lambda station: _stable_identifier_key(station.station_id))),
        )

    @property
    def fingerprint(self) -> str:
        """Return a SHA-256 identity for the immutable context payload."""

        payload = _canonical_value(
            {
                "manifest": self.manifest,
                "orders": {
                    platform_id: orders
                    for platform_id, orders in self.orders_by_platform.items()
                },
                "vehicles": {
                    platform_id: vehicles
                    for platform_id, vehicles in self.vehicles_by_platform.items()
                },
                "regions": self.regions,
                "stations": self.stations,
            }
        )
        return sha256(_canonical_json(payload).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class CanonicalPointSelection:
    """Typed task prefixes and EV prefixes for one experiment point."""

    pickup_orders_by_platform: Mapping[str, tuple[CanonicalOrder, ...]]
    dropoff_orders_by_platform: Mapping[str, tuple[CanonicalOrder, ...]]
    vehicles_by_platform: Mapping[str, tuple[VehicleSnapshot, ...]]
    regions: tuple[Region, ...]
    stations: tuple[Station, ...]

    def __post_init__(self) -> None:
        pickup = {
            platform_id: tuple(orders)
            for platform_id, orders in self.pickup_orders_by_platform.items()
        }
        dropoff = {
            platform_id: tuple(orders)
            for platform_id, orders in self.dropoff_orders_by_platform.items()
        }
        vehicles = {
            platform_id: tuple(items)
            for platform_id, items in self.vehicles_by_platform.items()
        }
        if tuple(pickup) != tuple(dropoff) or tuple(pickup) != tuple(vehicles):
            raise ValueError("selection mappings must cover identical platforms")
        object.__setattr__(self, "pickup_orders_by_platform", _FrozenDict(pickup))
        object.__setattr__(self, "dropoff_orders_by_platform", _FrozenDict(dropoff))
        object.__setattr__(self, "vehicles_by_platform", _FrozenDict(vehicles))

    @property
    def orders_by_platform(self) -> Mapping[str, tuple[CanonicalOrder, ...]]:
        """Return a compatibility view with pickup rows before drop-offs."""

        platforms = tuple(self.pickup_orders_by_platform)
        return _FrozenDict(
            (
                platform_id,
                self.pickup_orders_by_platform[platform_id]
                + self.dropoff_orders_by_platform[platform_id],
            )
            for platform_id in platforms
        )

    @property
    def canonical_order_ids(self) -> tuple[str, ...]:
        return tuple(
            order.canonical_order_id
            for orders in self.orders_by_platform.values()
            for order in orders
        )


def derive_point_selection(
    context: CanonicalAxisContext,
    point: ExperimentPoint,
) -> CanonicalPointSelection:
    """Take exact per-type/per-platform prefixes from an axis maximum pool."""

    if not isinstance(context, CanonicalAxisContext):
        raise TypeError("context must be a CanonicalAxisContext")
    if not isinstance(point, ExperimentPoint):
        raise TypeError("point must be an ExperimentPoint")
    point_platforms = tuple(point.pickup_counts_by_platform)
    if (
        tuple(point.dropoff_counts_by_platform) != point_platforms
        or tuple(point.ev_counts_by_platform) != point_platforms
    ):
        raise ValueError("point quota mappings must cover identical platforms")
    context_platforms = set(context.orders_by_platform)
    if not set(point_platforms).issubset(context_platforms):
        missing = sorted(set(point_platforms) - context_platforms, key=_stable_identifier_key)
        raise ValueError(f"point requests unknown context platform(s): {missing}")

    pickup_selected: dict[str, tuple[CanonicalOrder, ...]] = {}
    dropoff_selected: dict[str, tuple[CanonicalOrder, ...]] = {}
    vehicles_selected: dict[str, tuple[VehicleSnapshot, ...]] = {}
    selected_ids: set[str] = set()
    for platform_id in point_platforms:
        pickup_quota = point.pickup_counts_by_platform[platform_id]
        dropoff_quota = point.dropoff_counts_by_platform[platform_id]
        ev_quota = point.ev_counts_by_platform[platform_id]
        maximum_pickup = context.manifest.pickup_counts_by_platform[platform_id]
        maximum_dropoff = context.manifest.dropoff_counts_by_platform[platform_id]
        maximum_ev = context.manifest.ev_counts_by_platform[platform_id]
        if pickup_quota > maximum_pickup:
            raise ValueError(
                f"pickup quota {pickup_quota} exceeds manifest maximum "
                f"{maximum_pickup} for {platform_id}"
            )
        if dropoff_quota > maximum_dropoff:
            raise ValueError(
                f"dropoff quota {dropoff_quota} exceeds manifest maximum "
                f"{maximum_dropoff} for {platform_id}"
            )
        if ev_quota > maximum_ev:
            raise ValueError(
                f"EV quota {ev_quota} exceeds manifest maximum "
                f"{maximum_ev} for {platform_id}"
            )
        pickup_pool, dropoff_pool = _typed_order_pools(
            context.orders_by_platform[platform_id],
            pickup_quota=maximum_pickup,
            dropoff_quota=maximum_dropoff,
        )
        if len(pickup_pool) < pickup_quota:
            raise ValueError(
                f"pickup maximum pool is short for {platform_id}: "
                f"available={len(pickup_pool)}, required={pickup_quota}"
            )
        if len(dropoff_pool) < dropoff_quota:
            raise ValueError(
                f"dropoff maximum pool is short for {platform_id}: "
                f"available={len(dropoff_pool)}, required={dropoff_quota}"
            )
        vehicle_pool = context.vehicles_by_platform[platform_id]
        if len(vehicle_pool) < ev_quota:
            raise ValueError(
                f"EV maximum pool is short for {platform_id}: "
                f"available={len(vehicle_pool)}, required={ev_quota}"
            )

        pickup_values = tuple(pickup_pool[:pickup_quota])
        dropoff_values = tuple(dropoff_pool[:dropoff_quota])
        for order in (*pickup_values, *dropoff_values):
            if order.canonical_order_id in selected_ids:
                raise ValueError("canonical order ID is reused across selection")
            selected_ids.add(order.canonical_order_id)
        pickup_selected[platform_id] = pickup_values
        dropoff_selected[platform_id] = dropoff_values
        vehicles_selected[platform_id] = tuple(vehicle_pool[:ev_quota])

    return CanonicalPointSelection(
        pickup_orders_by_platform=pickup_selected,
        dropoff_orders_by_platform=dropoff_selected,
        vehicles_by_platform=vehicles_selected,
        regions=context.regions,
        stations=context.stations,
    )


__all__ = (
    "CanonicalAxisContext",
    "CanonicalContextManifest",
    "CanonicalPointSelection",
    "canonical_manifest_fingerprint",
    "compress_seconds_of_day",
    "derive_axis_seed",
    "derive_pickup_deadline",
    "derive_point_selection",
    "pickup_deadline_s",
)
