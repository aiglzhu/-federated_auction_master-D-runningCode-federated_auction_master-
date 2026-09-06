"""Deterministic, immutable inputs shared by points on one experiment axis.

The axis context owns data ordering. Fixed-quota points ask for prefixes of the
maximum pool; formal points deterministically reassign the complete accepted
window union. Point seeds are intentionally not consulted for either selection.
"""

from __future__ import annotations

import json
import os
import pickle
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from enum import Enum
from hashlib import blake2b, sha256
from math import floor, isfinite, nextafter
from numbers import Real
from pathlib import Path
from random import Random
from typing import Any
from uuid import uuid4

from env.Domain import ParcelType, Station, VehicleSnapshot
from env.utils.BuildLock import ExclusiveBuildLock
from env.utils.GraphUtils import Region
from env.utils.TaskUtils import (
    CanonicalOrder,
    CanonicalOrderPool,
    PartitionManifest,
    assign_formal_window_orders,
    build_independent_formal_window_partition_manifest,
    scan_independent_formal_window_order_split,
)
from experiments.data_profiles import FormalDataProfile, get_formal_data_profile
from experiments.specs import (
    FIXED_QUOTA_WORKLOAD,
    WINDOW_ALL_WORKLOAD,
    ExperimentPoint,
    ExperimentPointSpec,
    get_preset,
)

_SECONDS_PER_DAY = 86_400.0
_MAX_SEED = 2**63
_FORMAL_PICKUP_DEADLINE_S = 720.0
_CANONICAL_CACHE_SCHEMA = "canonical-context-v3"
_CANONICAL_CONTEXT_SCHEMA_VERSION = "canonical-order-v3"
_CANONICAL_ADAPTER_VERSION = "canonical-adapter-v3"
_FORMAL_WINDOW_SCAN_VERSION = "formal-window-v1"
_FORMAL_ALLOCATION_VERSION = "formal-source-allocation-v2"
_CANONICAL_PAYLOAD_FILENAME = "context.pkl"
_CANONICAL_MANIFEST_FILENAME = "manifest.json"
_CANONICAL_MARKER = "trusted-local-canonical-context"
_FORMAL_PROFILE_PRESETS = frozenset({"formal_cd", "formal_cainiao"})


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


def _formal_profile_for_preset(
    preset: str,
) -> FormalDataProfile | None:
    """Return the registered profile for a built-in formal preset."""

    canonical_preset = _canonical_preset_name(preset)
    if canonical_preset not in _FORMAL_PROFILE_PRESETS:
        return None
    return get_formal_data_profile(canonical_preset)


def _profile_config_for_preset(
    base_config: Any,
    preset: str,
) -> tuple[Any, FormalDataProfile | None]:
    """Resolve one formal profile and derive its complete input config."""

    profile = _formal_profile_for_preset(preset)
    if profile is None:
        return base_config, None
    from config import config_for_data_profile

    return (
        config_for_data_profile(profile, base_config=base_config),
        profile,
    )


def _validate_profile_split(
    profile: FormalDataProfile | None,
    split: Any,
) -> None:
    """Reject disallowed formal splits before any source or road access."""

    if profile is None:
        return
    if split is not profile.allowed_split:
        raise ValueError(
            "formal data profile split is not allowed: "
            f"preset={profile.preset!r}, profile={profile.profile_id!r}, "
            f"allowed_split={profile.allowed_split.value!r}, "
            f"requested_split={getattr(split, 'value', split)!r}"
        )


def _profile_metadata(
    profile: FormalDataProfile | None,
    config: Any,
    *,
    metadata_identity: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Encode profile-owned inputs for cache and manifest identities."""

    if profile is None:
        return {}
    metadata = {
        "profile_id": profile.profile_id,
        "preset": profile.preset,
        "dataset_name": profile.dataset_name,
        "dataset_root": str(Path(config.paths.dataset_root).resolve()),
        "schema_name": profile.schema_name,
        "source_groups": list(profile.source_groups),
        "platform_day_source_groups": list(profile.platform_day_source_groups),
        "allowed_split": profile.allowed_split.value,
        "reference_year": profile.reference_year,
        "timezone": profile.timezone,
        "source_crs": profile.source_crs,
        "graph_crs": profile.graph_crs,
        "coordinate_transform": profile.coordinate_transform,
        "road_path": str(Path(config.paths.graph_path).resolve()),
        "road_parser": profile.road_parser,
        "window_start_s": profile.window_start_s,
        "window_end_s": profile.window_end_s,
        "pickup_deadline_s": profile.pickup_deadline_s,
        "station_bounds_inset_ratio": profile.station_bounds_inset_ratio,
        "max_map_match_distance_m": profile.max_map_match_distance_m,
        "station_grid_parts": profile.station_grid_parts,
    }
    if metadata_identity is not None:
        metadata.update(metadata_identity)
    return metadata


def _validated_profile_metadata(
    profile: FormalDataProfile | None,
    config: Any,
) -> dict[str, object]:
    """Validate and summarize the profile's parcel-v2 metadata identity.

    The schema-specific contract remains owned by ``Preparation``.  This
    boundary only records the small identity subset needed to reject a cache
    built from different conversion inputs.
    """

    if profile is None:
        return {}

    from env.Preparation import _validate_parcel_v2_metadata

    _validate_parcel_v2_metadata(config)
    metadata_path = Path(config.paths.dataset_root) / "metadata.json"
    try:
        metadata_bytes = metadata_path.read_bytes()
        metadata = json.loads(metadata_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("formal profile parcel-v2 metadata is invalid") from error
    if not isinstance(metadata, Mapping):
        raise TypeError("formal profile parcel-v2 metadata must be an object")
    if metadata.get("schema_name") != profile.schema_name:
        raise ValueError("formal profile parcel-v2 metadata schema is not exact")

    schema_version = metadata.get("schema_version")
    seed = metadata.get("seed")
    if type(schema_version) is not int or schema_version <= 0:
        raise ValueError("formal profile parcel-v2 metadata schema version is invalid")
    if type(seed) is not int or seed < 0:
        raise ValueError("formal profile parcel-v2 metadata seed is invalid")

    def _profile_or_metadata(key: str, fallback: object) -> object:
        value = metadata.get(key)
        return fallback if value is None else value

    reference_year = _profile_or_metadata(
        "reference_year", profile.reference_year
    )
    timezone = _profile_or_metadata("timezone", profile.timezone)
    crs = _profile_or_metadata("crs", profile.source_crs)
    selected_ds = _profile_or_metadata("selected_ds", list(profile.source_groups))
    if type(reference_year) is not int or reference_year <= 0:
        raise ValueError("formal profile parcel-v2 metadata reference year is invalid")
    if type(timezone) is not str or not timezone:
        raise ValueError("formal profile parcel-v2 metadata timezone is invalid")
    if type(crs) is not str or not crs:
        raise ValueError("formal profile parcel-v2 metadata CRS is invalid")
    if not isinstance(selected_ds, (list, tuple)) or any(
        type(day) is not str or not day for day in selected_ds
    ):
        raise ValueError("formal profile parcel-v2 metadata selected sources are invalid")

    return {
        "metadata_sha256": sha256(metadata_bytes).hexdigest(),
        "schema_version": schema_version,
        "seed": seed,
        "reference_year": reference_year,
        "timezone": timezone,
        "crs": crs,
        "selected_ds": list(selected_ds),
    }


def _canonical_pickup_deadline_s(preset: str) -> float:
    configured = get_preset(preset).pickup_deadline_s
    return float(
        _FORMAL_PICKUP_DEADLINE_S if configured is None else configured
    )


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


def materialize_canonical_arrival_s(
    mapped_time_s: float,
    *,
    window_start_s: int,
    window_end_s: int,
) -> int:
    """Convert the pure-float mapping at the integer parcel boundary."""

    if isinstance(mapped_time_s, bool) or not isinstance(mapped_time_s, Real):
        raise TypeError("mapped_time_s must be a real number")
    if not isfinite(float(mapped_time_s)):
        raise ValueError("mapped_time_s must be finite")
    if type(window_start_s) is not int or type(window_end_s) is not int:
        raise TypeError("window bounds must be integers")
    if (
        window_start_s < 0
        or window_end_s <= window_start_s
        or window_end_s > int(_SECONDS_PER_DAY)
    ):
        raise ValueError("window must be a positive half-open interval")
    if not window_start_s <= float(mapped_time_s) < window_end_s:
        raise ValueError("mapped_time_s must lie in the target half-open window")
    value = int(floor(float(mapped_time_s)))
    return max(window_start_s, min(value, window_end_s - 1))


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
    source_identities: Mapping[str, Mapping[str, int | str]] | None = None,
    source_ids_by_platform: Mapping[str, Sequence[str]] | None = None,
    schema_version: str = "canonical-order-v1",
    parser_version: str = "task-parser-v1",
    adapter_version: str = "canonical-adapter-v1",
    map_match_distance_m: float = 1_000.0,
    grid_parts: int = 11,
    grid_inset_ratio: float = 0.0,
    workload_policy: str = FIXED_QUOTA_WORKLOAD,
    window_audit: Mapping[str, object] | None = None,
    profile_id: str = "",
    profile_metadata: Mapping[str, object] | None = None,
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
        "source_identities": {
            key: dict(sorted(value.items()))
            for key, value in sorted((source_identities or {}).items())
        },
        "source_ids_by_platform": {
            key: list(value)
            for key, value in sorted(
                (source_ids_by_platform or {}).items()
            )
        },
        "schema_version": schema_version,
        "parser_version": parser_version,
        "adapter_version": adapter_version,
        "map_match_distance_m": float(map_match_distance_m),
        "grid_parts": grid_parts,
        "grid_inset_ratio": float(grid_inset_ratio),
        "workload_policy": workload_policy,
        "window_audit": dict(window_audit or {}),
        "profile_id": profile_id,
        "profile_metadata": dict(profile_metadata or {}),
    }


def _canonical_json(value: object) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _update_incremental_digest(digest, marker: str, value: object) -> None:
    encoded_marker = marker.encode("utf-8")
    encoded_value = _canonical_json(_canonical_value(value)).encode("utf-8")
    digest.update(len(encoded_marker).to_bytes(8, "big"))
    digest.update(encoded_marker)
    digest.update(len(encoded_value).to_bytes(8, "big"))
    digest.update(encoded_value)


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
    source_identities: Mapping[str, Mapping[str, int | str]] | None = None,
    source_ids_by_platform: Mapping[str, Sequence[str]] | None = None,
    schema_version: str = "canonical-order-v1",
    parser_version: str = "task-parser-v1",
    adapter_version: str = "canonical-adapter-v1",
    map_match_distance_m: float = 1_000.0,
    grid_parts: int = 11,
    grid_inset_ratio: float = 0.0,
    workload_policy: str = FIXED_QUOTA_WORKLOAD,
    window_audit: Mapping[str, object] | None = None,
    profile_id: str = "",
    profile_metadata: Mapping[str, object] | None = None,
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
        source_identities=source_identities,
        source_ids_by_platform=source_ids_by_platform,
        schema_version=schema_version,
        parser_version=parser_version,
        adapter_version=adapter_version,
        map_match_distance_m=map_match_distance_m,
        grid_parts=grid_parts,
        grid_inset_ratio=grid_inset_ratio,
        workload_policy=workload_policy,
        window_audit=window_audit,
        profile_id=profile_id,
        profile_metadata=profile_metadata,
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
    source_identities: Mapping[str, Mapping[str, int | str]] = field(
        default_factory=dict
    )
    source_ids_by_platform: Mapping[str, tuple[str, ...]] = field(
        default_factory=dict
    )
    schema_version: str = "canonical-order-v1"
    parser_version: str = "task-parser-v1"
    adapter_version: str = "canonical-adapter-v1"
    map_match_distance_m: float = 1_000.0
    grid_parts: int = 11
    grid_inset_ratio: float = 0.0
    workload_policy: str = FIXED_QUOTA_WORKLOAD
    window_audit: Mapping[str, object] = field(default_factory=dict)
    profile_id: str = ""
    profile_metadata: Mapping[str, object] = field(default_factory=dict)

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
        if not isinstance(self.source_identities, Mapping):
            raise TypeError("manifest source_identities must be a mapping")
        source_identities = {
            str(source_id): {
                str(key): value
                for key, value in dict(identity).items()
            }
            for source_id, identity in self.source_identities.items()
        }
        if any(
            type(size) not in {int, str}
            for identity in source_identities.values()
            for size in identity.values()
        ):
            raise TypeError("manifest source identities must be JSON-safe")
        if not isinstance(self.source_ids_by_platform, Mapping):
            raise TypeError("manifest source_ids_by_platform must be a mapping")
        source_ids_by_platform = {
            str(platform_id): tuple(sorted(tuple(source_ids)))
            for platform_id, source_ids in self.source_ids_by_platform.items()
        }
        if any(
            not platform_id
            or not source_ids
            or len(source_ids) != len(set(source_ids))
            or any(
                type(source_id) is not str or not source_id
                for source_id in source_ids
            )
            for platform_id, source_ids in source_ids_by_platform.items()
        ):
            raise ValueError("manifest platform source mappings are invalid")
        if source_ids_by_platform and (
            tuple(
                sorted(source_ids_by_platform, key=_stable_identifier_key)
            )
            != platform_ids
            or any(
                source_id not in source_ids
                for source_ids in source_ids_by_platform.values()
                for source_id in source_ids
            )
        ):
            raise ValueError(
                "manifest platform source mappings must cover source IDs"
            )
        if not self.schema_version or not self.parser_version or not self.adapter_version:
            raise ValueError("manifest version fields must be non-empty")
        if self.workload_policy not in {
            FIXED_QUOTA_WORKLOAD,
            WINDOW_ALL_WORKLOAD,
        }:
            raise ValueError("manifest workload policy is invalid")
        if not isinstance(self.window_audit, Mapping):
            raise TypeError("manifest window_audit must be a mapping")
        window_audit = dict(self.window_audit)
        if type(self.profile_id) is not str:
            raise TypeError("manifest profile_id must be a string")
        if not isinstance(self.profile_metadata, Mapping):
            raise TypeError("manifest profile_metadata must be a mapping")
        profile_metadata = dict(self.profile_metadata)
        if (
            not isfinite(float(self.map_match_distance_m))
            or self.map_match_distance_m <= 0
            or type(self.grid_parts) is not int
            or self.grid_parts < 2
            or not isfinite(float(self.grid_inset_ratio))
            or not 0 <= self.grid_inset_ratio < 0.5
        ):
            raise ValueError("manifest geometry settings are invalid")

        object.__setattr__(self, "preset", preset)
        object.__setattr__(self, "source_ids", source_ids)
        object.__setattr__(self, "pickup_counts_by_platform", pickup_counts)
        object.__setattr__(self, "dropoff_counts_by_platform", dropoff_counts)
        object.__setattr__(self, "ev_counts_by_platform", ev_counts)
        object.__setattr__(self, "time_mapping", time_mapping)
        object.__setattr__(self, "window_audit", _FrozenDict(window_audit))
        object.__setattr__(self, "profile_id", self.profile_id)
        object.__setattr__(self, "profile_metadata", _FrozenDict(profile_metadata))
        object.__setattr__(self, "source_identities", _FrozenDict(
            (key, _FrozenDict(value))
            for key, value in sorted(source_identities.items())
        ))
        object.__setattr__(
            self,
            "source_ids_by_platform",
            _FrozenDict(
                (platform_id, tuple(source_ids))
                for platform_id, source_ids in sorted(
                    source_ids_by_platform.items()
                )
            ),
        )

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
            source_identities=source_identities,
            source_ids_by_platform=source_ids_by_platform,
            schema_version=self.schema_version,
            parser_version=self.parser_version,
            adapter_version=self.adapter_version,
            map_match_distance_m=self.map_match_distance_m,
            grid_parts=self.grid_parts,
            grid_inset_ratio=self.grid_inset_ratio,
            workload_policy=self.workload_policy,
            window_audit=window_audit,
            profile_id=self.profile_id,
            profile_metadata=profile_metadata,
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
            "source_identities": {
                key: dict(value)
                for key, value in self.source_identities.items()
            },
            "source_ids_by_platform": {
                platform_id: list(source_ids)
                for platform_id, source_ids in self.source_ids_by_platform.items()
            },
            "schema_version": self.schema_version,
            "parser_version": self.parser_version,
            "adapter_version": self.adapter_version,
            "map_match_distance_m": self.map_match_distance_m,
            "grid_parts": self.grid_parts,
            "grid_inset_ratio": self.grid_inset_ratio,
            "workload_policy": self.workload_policy,
            "window_audit": dict(self.window_audit),
            "profile_id": self.profile_id,
            "profile_metadata": dict(self.profile_metadata),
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
        digest = sha256()
        _update_incremental_digest(digest, "manifest", self.manifest.to_dict())
        for platform_id in self.orders_by_platform:
            _update_incremental_digest(digest, "orders-platform", platform_id)
            orders = self.orders_by_platform[platform_id]
            _update_incremental_digest(digest, "orders-count", len(orders))
            for order in orders:
                _update_incremental_digest(digest, "order", order)
        for platform_id in self.vehicles_by_platform:
            _update_incremental_digest(digest, "vehicles-platform", platform_id)
            vehicles = self.vehicles_by_platform[platform_id]
            _update_incremental_digest(digest, "vehicles-count", len(vehicles))
            for vehicle in vehicles:
                _update_incremental_digest(digest, "vehicle", vehicle)
        _update_incremental_digest(digest, "regions-count", len(self.regions))
        for region in self.regions:
            _update_incremental_digest(digest, "region", region)
        _update_incremental_digest(digest, "stations-count", len(self.stations))
        for station in self.stations:
            _update_incremental_digest(digest, "station", station)
        return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class CanonicalPointSelection:
    """Typed task and EV selections for one experiment point."""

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
    point: ExperimentPoint | ExperimentPointSpec,
) -> CanonicalPointSelection:
    """Select one fixed-quota prefix or the complete formal window union."""

    if not isinstance(context, CanonicalAxisContext):
        raise TypeError("context must be a CanonicalAxisContext")
    if isinstance(point, ExperimentPointSpec):
        return _derive_formal_point_selection(context, point)
    if not isinstance(point, ExperimentPoint):
        raise TypeError("point must be an ExperimentPoint")
    if point.workload_policy == WINDOW_ALL_WORKLOAD:
        return _derive_formal_point_selection(context, point)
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


def _derive_formal_point_selection(
    context: CanonicalAxisContext,
    point: ExperimentPoint | ExperimentPointSpec,
) -> CanonicalPointSelection:
    """Reassign the complete formal window union to a point's platform axis."""

    if context.manifest.workload_policy != WINDOW_ALL_WORKLOAD:
        raise ValueError("formal point requires a window-all canonical context")
    if (
        context.manifest.preset != point.preset
        or context.manifest.axis_name != point.axis_name
    ):
        raise ValueError("formal point does not match the canonical context")
    platform_count = point.platform_num
    if platform_count not in {2, 4, 8, 12, 16}:
        raise ValueError(
            "formal window platform count must be one of 2, 4, 8, 12, or 16"
        )
    point_platforms = tuple(f"P{index}" for index in range(1, platform_count + 1))
    context_platforms = tuple(context.orders_by_platform)
    if len(context_platforms) not in {2, 4, 8, 12, 16}:
        raise ValueError("formal context has an unsupported platform count")
    if not set(point_platforms).issubset(context_platforms):
        missing = sorted(
            set(point_platforms) - set(context_platforms),
            key=_stable_identifier_key,
        )
        raise ValueError(f"point requests unknown context platform(s): {missing}")
    if _uses_independent_platform_days(context):
        allocated = {
            platform_id: context.orders_by_platform[platform_id]
            for platform_id in point_platforms
        }
    elif len(context_platforms) == 2:
        if platform_count != 2:
            raise ValueError("two-platform formal context cannot serve this point")
        allocated = {
            platform_id: context.orders_by_platform[platform_id]
            for platform_id in point_platforms
        }
    else:
        expected = tuple(
            f"P{index}" for index in range(1, len(context_platforms) + 1)
        )
        if context_platforms != expected:
            raise ValueError("formal context platforms must be contiguous P1..Pn")
        grouped: dict[str, list[CanonicalOrder]] = {
            f"P{index}": [] for index in range(1, 5)
        }
        for platform_id, orders in context.orders_by_platform.items():
            group = f"P{(int(platform_id[1:]) - 1) % 4 + 1}"
            grouped[group].extend(orders)
        allocated = assign_formal_window_orders(
            grouped,
            point_platforms,
        )

    pickup_selected: dict[str, tuple[CanonicalOrder, ...]] = {}
    dropoff_selected: dict[str, tuple[CanonicalOrder, ...]] = {}
    vehicles_selected: dict[str, tuple[VehicleSnapshot, ...]] = {}
    selected_ids: set[str] = set()
    for platform_id in point_platforms:
        orders = tuple(allocated[platform_id])
        if any(order.parcel_type is None for order in orders):
            raise ValueError("formal context orders require an explicit parcel type")
        pickup = tuple(
            order for order in orders if order.parcel_type is ParcelType.PICKUP
        )
        dropoff = tuple(
            order for order in orders if order.parcel_type is ParcelType.DROPOFF
        )
        for order in orders:
            if order.canonical_order_id in selected_ids:
                raise ValueError("canonical order ID is reused across selection")
            selected_ids.add(order.canonical_order_id)
        ev_num = point.ev_num
        if ev_num > context.manifest.ev_counts_by_platform[platform_id]:
            raise ValueError(
                f"EV quota {ev_num} exceeds manifest maximum for {platform_id}"
            )
        vehicle_pool = context.vehicles_by_platform[platform_id]
        if len(vehicle_pool) < ev_num:
            raise ValueError(
                f"EV maximum pool is short for {platform_id}: "
                f"available={len(vehicle_pool)}, required={ev_num}"
            )
        pickup_selected[platform_id] = pickup
        dropoff_selected[platform_id] = dropoff
        vehicles_selected[platform_id] = tuple(vehicle_pool[:ev_num])
    return CanonicalPointSelection(
        pickup_orders_by_platform=pickup_selected,
        dropoff_orders_by_platform=dropoff_selected,
        vehicles_by_platform=vehicles_selected,
        regions=context.regions,
        stations=context.stations,
    )


def resolve_point_from_context(
    context: CanonicalAxisContext,
    spec: ExperimentPointSpec,
) -> ExperimentPoint:
    """Resolve a formal spec using all accepted orders in its context."""

    if not isinstance(context, CanonicalAxisContext):
        raise TypeError("context must be a CanonicalAxisContext")
    if not isinstance(spec, ExperimentPointSpec):
        raise TypeError("spec must be an ExperimentPointSpec")
    if (
        context.manifest.preset != spec.preset
        or context.manifest.axis_name != spec.axis_name
    ):
        raise ValueError("formal spec does not match the canonical context")
    selection = derive_point_selection(context, spec)
    pickup_counts = {
        platform_id: len(values)
        for platform_id, values in selection.pickup_orders_by_platform.items()
    }
    dropoff_counts = {
        platform_id: len(values)
        for platform_id, values in selection.dropoff_orders_by_platform.items()
    }
    parcel_num = sum(pickup_counts.values())
    if parcel_num <= 0:
        raise ValueError("formal context contains no accepted pickup orders")
    return ExperimentPoint(
        preset=spec.preset,
        axis_name=spec.axis_name,
        axis_value=spec.axis_value,
        seed=spec.seed,
        parcel_num=parcel_num,
        ev_num=spec.ev_num,
        platform_num=spec.platform_num,
        capacity=spec.capacity,
        serving_range_km=spec.serving_range_km,
        window_start_s=spec.window_start_s,
        window_end_s=spec.window_end_s,
        pickup_counts_by_platform=pickup_counts,
        dropoff_counts_by_platform=dropoff_counts,
        ev_counts_by_platform={
            platform_id: spec.ev_num
            for platform_id in pickup_counts
        },
    )


def _canonical_cache_directory(path: Path) -> Path:
    candidate = Path(path)
    if candidate.name in {
        _CANONICAL_MANIFEST_FILENAME,
        _CANONICAL_PAYLOAD_FILENAME,
    }:
        return candidate.parent
    return candidate


def _source_file_identities(
    config: Any,
    split: Any,
    source_ids: Sequence[str],
) -> dict[str, dict[str, int | str]]:
    identities: dict[str, dict[str, int | str]] = {}
    for source_id in source_ids:
        path = (config.paths.dataset_root / source_id).resolve()
        if not path.is_file():
            if config.dataset.adapter == "synthetic":
                identities[source_id] = {
                    "path": str(path),
                    "size": 0,
                    "mtime_ns": 0,
                }
                continue
            raise FileNotFoundError(
                f"{split.value} source file does not exist: {source_id}"
            )
        stat = path.stat()
        identities[source_id] = {
            "path": str(path),
            "size": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
        }
    return identities


def _source_ids_by_platform(
    config: Any,
    split: Any,
    platform_ids: Sequence[str],
) -> dict[str, tuple[str, ...]]:
    return {
        platform_id: tuple(
            sorted(
                config.dataset.source_files_for_platform(
                    platform_id,
                    split,
                )
            )
        )
        for platform_id in sorted(platform_ids, key=_stable_identifier_key)
    }


def _formal_source_ids_by_platform(
    config: Any,
    split: Any,
    platform_ids: Sequence[str],
    *,
    independent_platform_days: bool = False,
) -> dict[str, tuple[str, ...]]:
    """Expand the four Chengdu source groups over a formal platform axis."""

    ordered_platform_ids = tuple(
        sorted(platform_ids, key=_stable_identifier_key)
    )
    if independent_platform_days:
        return _source_ids_by_platform(config, split, ordered_platform_ids)

    base = _source_ids_by_platform(
        config,
        split,
        tuple(f"P{index}" for index in range(1, 5)),
    )
    if len(ordered_platform_ids) == 2:
        return {
            "P1": tuple(sorted(set(base["P1"]) | set(base["P3"]))),
            "P2": tuple(sorted(set(base["P2"]) | set(base["P4"]))),
        }
    return {
        platform_id: base[
            f"P{(int(platform_id.removeprefix('P')) - 1) % 4 + 1}"
        ]
        for platform_id in ordered_platform_ids
    }


def _formal_platform_day_config(
    config: Any,
    profile: FormalDataProfile,
    platform_ids: Sequence[str],
) -> Any:
    """Derive a test config that gives each platform one selected source day."""

    from config import PlatformSourceFiles

    ordered_platform_ids = tuple(
        sorted(platform_ids, key=_stable_identifier_key)
    )
    source_ids = tuple(
        profile.platform_day_source_for_platform(platform_id)
        for platform_id in ordered_platform_ids
    )
    train_sources = tuple(config.dataset.test_source_files)
    validation_sources = tuple(
        source_id
        for source_id in config.dataset.validation_source_files
        if source_id not in source_ids
    )
    if not validation_sources:
        validation_sources = tuple(
            source_id
            for source_id in config.dataset.train_source_files
            if source_id not in source_ids
        )
    if not train_sources or not validation_sources:
        raise ValueError(
            "formal platform-day config requires non-overlapping auxiliary splits"
        )
    if not config.dataset.platform_source_files:
        raise ValueError("formal platform-day config requires source mappings")
    mappings = [
        PlatformSourceFiles(
            platform_id=platform_id,
            train_source_files=train_sources,
            validation_source_files=validation_sources,
            test_source_files=(source_id,),
        )
        for platform_id, source_id in zip(ordered_platform_ids, source_ids)
    ]
    dataset = replace(
        config.dataset,
        train_source_files=train_sources,
        validation_source_files=validation_sources,
        test_source_files=source_ids,
        platform_source_files=tuple(mappings),
    )
    return replace(config, dataset=dataset)


def _uses_independent_platform_days(
    context: CanonicalAxisContext,
) -> bool:
    """Identify the Chengdu platform-day context from its manifest mapping."""

    if context.manifest.preset != "formal_cd":
        return False
    if context.manifest.axis_name != "platform_num":
        return False
    source_groups = tuple(context.manifest.source_ids_by_platform.values())
    return bool(source_groups) and all(len(values) == 1 for values in source_groups) and (
        len({values[0] for values in source_groups}) == len(source_groups)
    )


def _formal_platform_ids(points: Sequence[ExperimentPoint | ExperimentPointSpec]) -> tuple[str, ...]:
    supported = {2, 4, 8, 12, 16}
    if any(point.platform_num not in supported for point in points):
        raise ValueError("formal window platform count must be one of 2, 4, 8, 12, or 16")
    platform_count = max(point.platform_num for point in points)
    return tuple(f"P{index}" for index in range(1, platform_count + 1))


def _road_identity(config: Any) -> tuple[str, str]:
    """Return a stat/parser identity without parsing the XML source."""

    from env.utils.RoadArtifact import road_artifact_fingerprint

    if config.dataset.adapter == "chengdu":
        parser_version = config.dataset.road_parser
        return (
            road_artifact_fingerprint(config.paths.graph_path, parser_version),
            parser_version,
        )
    return ("synthetic-road-v1", "synthetic-road-v1")


def _road_reference_point_bounds(
    road_network: Any,
    *,
    max_map_match_distance_m: float,
) -> tuple[float, float, float, float]:
    """Return a conservative map envelope for the reference geometry scan."""

    coordinates = getattr(road_network, "_coordinates", None)
    if coordinates is None or getattr(coordinates, "ndim", None) != 2:
        raise ValueError("road network has no coordinate array")
    if len(coordinates) == 0 or coordinates.shape[1] != 2:
        raise ValueError("road network coordinate array is empty or malformed")
    # One degree is roughly 100 km at Chengdu's latitude.  A slightly wider
    # padding than the order map-match threshold keeps valid edge points while
    # excluding the known out-of-city sentinel endpoints in parcel-v2.
    padding = max(0.01, float(max_map_match_distance_m) / 100_000.0)
    return (
        float(coordinates[:, 0].min()) - padding,
        float(coordinates[:, 1].min()) - padding,
        float(coordinates[:, 0].max()) + padding,
        float(coordinates[:, 1].max()) + padding,
    )


def _axis_maxima(
    points: tuple[ExperimentPoint, ...],
) -> tuple[dict[str, int], dict[str, int], dict[str, int], tuple[str, ...]]:
    platform_ids = tuple(
        sorted(
            {
                platform_id
                for point in points
                for platform_id in point.pickup_counts_by_platform
            },
            key=_stable_identifier_key,
        )
    )
    if not platform_ids:
        raise ValueError("canonical axis requires at least one platform")
    pickup = {
        platform_id: max(
            point.pickup_counts_by_platform.get(platform_id, 0)
            for point in points
        )
        for platform_id in platform_ids
    }
    dropoff = {
        platform_id: max(
            point.dropoff_counts_by_platform.get(platform_id, 0)
            for point in points
        )
        for platform_id in platform_ids
    }
    ev = {
        platform_id: max(
            point.ev_counts_by_platform.get(platform_id, 0)
            for point in points
        )
        for platform_id in platform_ids
    }
    return pickup, dropoff, ev, platform_ids


def _canonical_cache_identity(
    *,
    config: Any,
    split: Any,
    points: tuple[ExperimentPoint | ExperimentPointSpec, ...],
    canonical_seed: int,
    source_identities: Mapping[str, Mapping[str, int | str]],
    source_ids_by_platform: Mapping[str, Sequence[str]],
    road_fingerprint: str,
    parser_version: str,
    pickup_counts: Mapping[str, int],
    dropoff_counts: Mapping[str, int],
    ev_counts: Mapping[str, int],
    profile: FormalDataProfile | None = None,
    profile_metadata: Mapping[str, object] | None = None,
) -> tuple[str, dict[str, object]]:
    first = points[0]
    deadline_s = float(
        profile.pickup_deadline_s
        if profile is not None
        else _canonical_pickup_deadline_s(first.preset)
    )
    profile_metadata = (
        dict(profile_metadata)
        if profile_metadata is not None
        else _profile_metadata(profile, config)
    )
    payload: dict[str, object] = {
        "cache_schema": _CANONICAL_CACHE_SCHEMA,
        "dataset_split": split.value,
        "preset": _canonical_preset_name(first.preset),
        "profile": profile_metadata,
        "workload_policy": get_preset(first.preset).workload_policy,
        "axis_name": first.axis_name,
        "canonical_seed": canonical_seed,
        "master_seed": config.master_seed,
        "source_identities": {
            key: dict(value)
            for key, value in sorted(source_identities.items())
        },
        "source_ids_by_platform": {
            key: list(value)
            for key, value in sorted(source_ids_by_platform.items())
        },
        "source_schema": config.dataset.schema_name,
        "timezone": config.dataset.timezone,
        "adapter": config.dataset.adapter,
        "parser_version": parser_version,
        "formal_window_scan_version": _FORMAL_WINDOW_SCAN_VERSION,
        "formal_allocation_version": _FORMAL_ALLOCATION_VERSION,
        "road_fingerprint": road_fingerprint,
        "map_match_distance_m": config.dataset.max_map_match_distance_m,
        "grid_parts": config.stations.station_grid_parts,
        "grid_inset_ratio": config.stations.station_bounds_inset_ratio,
        "time_mapping": {
            "window_start_s": first.window_start_s,
            "window_end_s": first.window_end_s,
            "source_day_s": _SECONDS_PER_DAY,
            "pickup_deadline_s": deadline_s,
            "arrival_mapping": (
                "identity"
                if get_preset(first.preset).workload_policy == WINDOW_ALL_WORKLOAD
                else "linear_full_day"
            ),
        },
        "pickup_counts_by_platform": dict(pickup_counts),
        "dropoff_counts_by_platform": dict(dropoff_counts),
        "ev_counts_by_platform": dict(ev_counts),
        "points": [
            {
                "axis_value": point.axis_value,
                "platform_num": point.platform_num,
                "capacity": float(point.capacity),
                "serving_range_km": float(point.serving_range_km),
                "window_start_s": point.window_start_s,
                "window_end_s": point.window_end_s,
            }
            for point in points
        ],
    }
    return sha256(_canonical_json(payload).encode("utf-8")).hexdigest(), payload


def _load_cache_manifest(cache_dir: Path) -> dict[str, object]:
    if not _is_regular_directory(cache_dir):
        raise ValueError("canonical cache directory must be a regular directory")
    manifest_path = cache_dir / _CANONICAL_MANIFEST_FILENAME
    if not _is_regular_file(manifest_path):
        raise ValueError("canonical cache manifest must be a regular file")
    with manifest_path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError("canonical cache manifest must be an object")
    if value.get("marker") != _CANONICAL_MARKER:
        raise ValueError("canonical cache manifest marker is invalid")
    if value.get("cache_schema") != _CANONICAL_CACHE_SCHEMA:
        raise ValueError("unsupported canonical cache schema")
    if value.get("payload_filename") != _CANONICAL_PAYLOAD_FILENAME:
        raise ValueError("canonical cache payload filename is invalid")
    return value


def load_canonical_context(
    path: Path,
    *,
    trusted_root: Path,
) -> CanonicalAxisContext:
    """Load only builder-produced local cache files.

    The payload path is derived from the validated JSON manifest in the same
    directory; arbitrary caller-provided pickle paths are never accepted as a
    payload source.  This remains a trusted-local cache boundary by design.
    """

    if trusted_root is None:
        raise TypeError("trusted_root is required for canonical cache loading")
    cache_dir = _canonical_cache_directory(Path(path))
    if not _is_regular_directory(cache_dir):
        raise ValueError("canonical cache directory must be a regular directory")
    root = Path(trusted_root).resolve()
    resolved_cache = cache_dir.resolve()
    if resolved_cache != root and root not in resolved_cache.parents:
        raise ValueError("canonical cache path escapes trusted root")
    manifest = _load_cache_manifest(cache_dir)
    payload_path = cache_dir / _CANONICAL_PAYLOAD_FILENAME
    if not _is_regular_file(payload_path):
        if payload_path.exists() or payload_path.is_symlink():
            raise ValueError("canonical cache payload must be a regular file")
        raise ValueError("canonical cache payload is missing")
    payload_digest = manifest.get("payload_sha256")
    if type(payload_digest) is not str:
        raise ValueError("canonical cache payload digest is missing")
    if _sha256_file(payload_path) != payload_digest:
        raise ValueError("canonical cache payload digest mismatch")
    with payload_path.open("rb") as handle:
        context = pickle.load(handle)
    if not isinstance(context, CanonicalAxisContext):
        raise ValueError("canonical cache payload has an invalid type")
    expected_context_fingerprint = manifest.get("context_fingerprint")
    if expected_context_fingerprint != context.fingerprint:
        raise ValueError("canonical cache payload fingerprint differs")
    manifest_payload = manifest.get("context_manifest")
    if manifest_payload != context.manifest.to_dict():
        raise ValueError("canonical cache manifest differs from payload")
    if context.manifest.schema_version != _CANONICAL_CONTEXT_SCHEMA_VERSION:
        raise ValueError("canonical cache context schema is stale")
    grid_audit = manifest.get("grid_audit")
    if not isinstance(grid_audit, Mapping) or not grid_audit.get(
        "station_snap_distances_m"
    ):
        raise ValueError("canonical cache grid audit is missing station distances")
    return context


def build_or_load_canonical_context(
    base_config: Any,
    points: tuple[ExperimentPoint | ExperimentPointSpec, ...]
    | list[ExperimentPoint | ExperimentPointSpec],
    split: Any,
    cache_dir: Path,
    force: bool = False,
    *,
    road_artifact_dir: Path | None = None,
    stage_reporter: object | None = None,
    trusted_root: Path,
    cache_status_reporter: Callable[[str], object] | None = None,
) -> CanonicalAxisContext:
    cache_path = _canonical_cache_directory(Path(cache_dir))
    if cache_path.is_symlink():
        raise ValueError("canonical cache directory must not be a symlink")
    root = Path(trusted_root).resolve()
    resolved_cache = cache_path.resolve()
    if resolved_cache != root and root not in resolved_cache.parents:
        raise ValueError("canonical cache path escapes trusted root")
    with ExclusiveBuildLock(cache_path):
        return _build_or_load_canonical_context_unlocked(
            base_config,
            points,
            split,
            cache_path,
            force=force,
            road_artifact_dir=road_artifact_dir,
            stage_reporter=stage_reporter,
            trusted_root=trusted_root,
            cache_status_reporter=cache_status_reporter,
        )


def _build_or_load_canonical_context_unlocked(
    base_config: Any,
    points: tuple[ExperimentPoint | ExperimentPointSpec, ...]
    | list[ExperimentPoint | ExperimentPointSpec],
    split: Any,
    cache_dir: Path,
    force: bool = False,
    *,
    road_artifact_dir: Path | None = None,
    stage_reporter: object | None = None,
    trusted_root: Path,
    cache_status_reporter: Callable[[str], object] | None = None,
) -> CanonicalAxisContext:
    """Build one selected-split maximum context, or hit its local cache."""

    from config import DatasetSplit, PlatformEVConfig
    from env.utils.GraphUtils import (
        RegionIndex,
        StationIndex,
        build_legacy_station_grid,
    )
    from env.utils.TaskUtils import (
        TaskPartitioner,
        build_independent_formal_window_partition_manifest,
        build_formal_window_partition_manifest,
        load_platform_order_split,
        scan_independent_formal_window_order_split,
        scan_formal_window_order_split,
        scan_platform_order_split_bounds,
    )

    if not isinstance(split, DatasetSplit):
        raise TypeError("split must be a DatasetSplit")
    if not isinstance(base_config, object):
        raise TypeError("base_config must be an ExperimentConfig")
    normalised_points = tuple(points)
    if not normalised_points or any(
        not isinstance(point, (ExperimentPoint, ExperimentPointSpec))
        for point in normalised_points
    ):
        raise ValueError(
            "canonical axis points must be non-empty ExperimentPoints or specs"
        )
    first = normalised_points[0]
    for point in normalised_points:
        _validate_profile_split(
            _formal_profile_for_preset(point.preset),
            split,
        )
    effective_config, profile = _profile_config_for_preset(
        base_config,
        first.preset,
    )
    workload_policy = get_preset(first.preset).workload_policy
    if any(
        get_preset(point.preset).workload_policy != workload_policy
        or point.workload_policy != workload_policy
        for point in normalised_points
    ):
        raise ValueError("canonical points must share one workload policy")
    if workload_policy == WINDOW_ALL_WORKLOAD and any(
        isinstance(point, ExperimentPoint)
        and point.axis_name == "parcel_num"
        for point in normalised_points
    ):
        raise ValueError("formal window-all points cannot use parcel_num")
    deadline_s = float(
        profile.pickup_deadline_s
        if profile is not None
        else _canonical_pickup_deadline_s(first.preset)
    )
    if any(
        _canonical_preset_name(point.preset) != _canonical_preset_name(first.preset)
        or point.axis_name != first.axis_name
        for point in normalised_points
    ):
        raise ValueError("canonical points must share one preset and axis")
    if (
        profile is not None
        and effective_config.stations.station_grid_parts != profile.station_grid_parts
    ):
        raise ValueError(
            "formal canonical context requires "
            f"station_grid_parts={profile.station_grid_parts}"
        )
    if profile is not None and any(
        point.window_start_s != profile.window_start_s
        or point.window_end_s != profile.window_end_s
        for point in normalised_points
    ):
        raise ValueError(
            "formal point window does not match data profile: "
            f"preset={profile.preset!r}, profile={profile.profile_id!r}, "
            f"window=[{profile.window_start_s},{profile.window_end_s})"
        )
    profile_metadata = _profile_metadata(
        profile,
        effective_config,
        metadata_identity=_validated_profile_metadata(profile, effective_config),
    )
    if first.axis_name == "default":
        axis_name = "default"
    else:
        axis_name = first.axis_name
    canonical_seed = derive_axis_seed(
        effective_config.master_seed,
        first.preset,
        axis_name,
    )
    independent_platform_days = bool(
        workload_policy == WINDOW_ALL_WORKLOAD
        and first.axis_name == "platform_num"
        and profile is not None
        and profile.platform_day_source_groups
    )
    if workload_policy == WINDOW_ALL_WORKLOAD:
        platform_ids = _formal_platform_ids(normalised_points)
        if independent_platform_days:
            effective_config = _formal_platform_day_config(
                effective_config,
                profile,
                platform_ids,
            )
        pickup_counts = {platform_id: 0 for platform_id in platform_ids}
        dropoff_counts = {platform_id: 0 for platform_id in platform_ids}
        maximum_ev = max(point.ev_num for point in normalised_points)
        ev_counts = {platform_id: maximum_ev for platform_id in platform_ids}
        source_ids_by_platform = _formal_source_ids_by_platform(
            effective_config,
            split,
            platform_ids,
            independent_platform_days=independent_platform_days,
        )
    else:
        pickup_counts, dropoff_counts, ev_counts, platform_ids = _axis_maxima(
            tuple(point for point in normalised_points if isinstance(point, ExperimentPoint))
        )
        source_ids_by_platform = _source_ids_by_platform(
            effective_config,
            split,
            platform_ids,
        )
    source_ids = tuple(
        sorted(
            {
                source_id
                for values in source_ids_by_platform.values()
                for source_id in values
            }
        )
    )
    source_identities = _source_file_identities(
        effective_config,
        split,
        source_ids,
    )
    road_fingerprint, parser_version = _road_identity(effective_config)
    cache_fingerprint, cache_identity = _canonical_cache_identity(
        config=effective_config,
        split=split,
        points=normalised_points,
        canonical_seed=canonical_seed,
        source_identities=source_identities,
        source_ids_by_platform=source_ids_by_platform,
        road_fingerprint=road_fingerprint,
        parser_version=parser_version,
        pickup_counts=pickup_counts,
        dropoff_counts=dropoff_counts,
        ev_counts=ev_counts,
        profile=profile,
        profile_metadata=profile_metadata,
    )
    cache_path = _canonical_cache_directory(Path(cache_dir))
    if cache_status_reporter is not None and not callable(cache_status_reporter):
        raise TypeError("cache_status_reporter must be callable")

    def report_cache_status(status: str) -> None:
        if cache_status_reporter is not None:
            cache_status_reporter(status)

    if force:
        report_cache_status("rebuild")
    else:
        try:
            manifest = _load_cache_manifest(cache_path)
            if manifest.get("cache_fingerprint") == cache_fingerprint:
                context = load_canonical_context(
                    cache_path,
                    trusted_root=trusted_root,
                )
                report_cache_status("hit")
                return context
        except (
            EOFError,
            OSError,
            TypeError,
            ValueError,
            pickle.PickleError,
            json.JSONDecodeError,
            UnicodeError,
            AttributeError,
            ImportError,
        ):
            # Corrupt, truncated, or stale caches are safely rebuilt below.
            pass
        report_cache_status("miss")

    full_day_dataset = replace(
        effective_config.dataset,
        pickup_count_per_platform=max(pickup_counts.values()),
        dropoff_count_per_platform=max(dropoff_counts.values()),
        pickup_counts_per_platform=tuple(
            pickup_counts[platform_id] for platform_id in platform_ids
        ),
        dropoff_counts_per_platform=tuple(
            dropoff_counts[platform_id] for platform_id in platform_ids
        ),
        max_source_records=max(
            effective_config.dataset.max_source_records,
            max(
                pickup_counts[platform_id] + dropoff_counts[platform_id]
                for platform_id in platform_ids
            ),
        ),
        arrival_window_start_s=0,
        arrival_window_end_s=int(_SECONDS_PER_DAY),
    )
    window_dataset = replace(
        effective_config.dataset,
        arrival_window_start_s=first.window_start_s,
        arrival_window_end_s=first.window_end_s,
    )
    ev_overrides = tuple(
        PlatformEVConfig(
            platform_id=platform_id,
            vehicles_per_platform=ev_counts[platform_id],
            speed_km_per_s=effective_config.ev.for_platform(platform_id).speed_km_per_s,
            vehicle_capacity=effective_config.ev.for_platform(platform_id).vehicle_capacity,
            service_radius_km=effective_config.ev.for_platform(platform_id).service_radius_km,
            dropoff_load_target=effective_config.ev.for_platform(platform_id).dropoff_load_target,
        )
        for platform_id in platform_ids
    )
    canonical_config = replace(
        effective_config,
        master_seed=canonical_seed,
        dataset=full_day_dataset,
        simulation=replace(
            effective_config.simulation,
            platform_num=len(platform_ids),
        ),
        ev=replace(effective_config.ev, platform_overrides=ev_overrides),
        parcel=replace(
            effective_config.parcel,
            pickup_deadline_policy="fixed",
            pickup_deadline_min_s=int(deadline_s),
            pickup_deadline_max_s=int(deadline_s),
        ),
    )
    if effective_config.dataset.adapter == "chengdu":
        # Preparation owns parser selection and artifact loading.  Keeping the
        # canonical boundary on that dispatch avoids a second road loader and
        # makes Shanghai and Chengdu obey the same artifact contract.
        from env.Preparation import _load_chengdu_road_network

        if road_artifact_dir is not None:
            # ``Preparation`` can load a structurally valid artifact without
            # knowing which source/parser it was compiled from.  Compile's
            # existing identity check first, with the configured parser, so a
            # stale artifact cannot be paired with this canonical identity.
            from env.utils.RoadArtifact import compile_road_artifact

            compile_road_artifact(
                canonical_config.paths.graph_path,
                Path(road_artifact_dir),
                parser_version=canonical_config.dataset.road_parser,
            )
        road_network, _ = _load_chengdu_road_network(
            canonical_config,
            road_artifact_dir=road_artifact_dir,
        )
    else:
        from env.Preparation import _synthetic_road_network

        road_network = _synthetic_road_network(canonical_config)

    try:
        scan = None
        window_audit: Mapping[str, object] = {}
        if effective_config.dataset.adapter != "synthetic":
            reference_point_bounds = _road_reference_point_bounds(
                road_network,
                max_map_match_distance_m=(
                    effective_config.dataset.max_map_match_distance_m
                ),
            )
            with _stage_context(stage_reporter, "dataset_scan", split=split.value):
                scan = scan_platform_order_split_bounds(
                    effective_config.paths.dataset_root,
                    full_day_dataset,
                    split=split,
                    platform_ids=(
                        platform_ids
                        if independent_platform_days
                        else (
                            tuple(f"P{index}" for index in range(1, 5))
                            if workload_policy == WINDOW_ALL_WORKLOAD
                            else platform_ids
                        )
                    ),
                    point_bounds=reference_point_bounds,
                )
        if effective_config.dataset.adapter == "synthetic":
            if workload_policy == WINDOW_ALL_WORKLOAD:
                raise ValueError(
                    "formal window-all canonical preparation requires "
                    "a profile-backed parcel-v2 dataset"
                )
            from env.Domain import Station
            from env.Preparation import _synthetic_pool
            from env.utils.GraphUtils import Region

            with _stage_context(stage_reporter, "dataset_parse", split=split.value):
                raw_pools = {
                    platform_id: _synthetic_pool(
                        config=canonical_config,
                        split=split,
                        platform_id=platform_id,
                        road_network=road_network,
                    )
                    for platform_id in platform_ids
                }

            region_index = RegionIndex(
                regions=(
                    Region(
                        region_id=f"R{index + 1}",
                        node_ids=frozenset((f"n{index}",)),
                    )
                    for index in range(effective_config.regions.region_count)
                ),
                graph_node_ids=road_network.node_ids,
            )
            station_index = StationIndex(
                stations=(
                    Station(
                        station_id=f"S{index + 1}",
                        region_id=f"R{index + 1}",
                        road_node_id=f"n{index}",
                        location=road_network.location(f"n{index}"),
                    )
                    for index in range(effective_config.regions.region_count)
                ),
                road_network=road_network,
            )
            grid_audit = {
                "adapter": "synthetic",
                "reference_point_count": sum(
                    len(pool.orders) * 2 for pool in raw_pools.values()
                ),
                "station_count": len(station_index.stations),
                "station_snap_distances_m": [0.0] * len(station_index.stations),
            }
        else:
            assert scan is not None
            region_index, station_index, grid_audit = build_legacy_station_grid(
                road_network=road_network,
                reference_bounds=scan.reference_bounds,
                parts=effective_config.stations.station_grid_parts,
                inset_ratio=effective_config.stations.station_bounds_inset_ratio,
                max_station_map_distance_m=(
                    effective_config.dataset.max_map_match_distance_m
                ),
            )
            with _stage_context(stage_reporter, "dataset_parse", split=split.value):
                if workload_policy == WINDOW_ALL_WORKLOAD:
                    window_scan = (
                        scan_independent_formal_window_order_split(
                            effective_config.paths.dataset_root,
                            window_dataset,
                            split=split,
                            platform_ids=platform_ids,
                        )
                        if independent_platform_days
                        else scan_formal_window_order_split(
                            effective_config.paths.dataset_root,
                            window_dataset,
                            split=split,
                        )
                    )
                    partition_builder = (
                        build_independent_formal_window_partition_manifest
                        if independent_platform_days
                        else build_formal_window_partition_manifest
                    )
                    partition, window_audit, accepted_orders = partition_builder(
                        scan=window_scan,
                        platform_ids=platform_ids,
                        source_ids_by_platform=source_ids_by_platform,
                        road_network=road_network,
                        region_index=region_index,
                        station_index=station_index,
                        dataset_config=window_dataset,
                        master_seed=canonical_seed,
                    )
                    raw_pools = {
                        "formal-window": CanonicalOrderPool(
                            role=split,
                            source_ids=source_ids,
                            orders=accepted_orders,
                        )
                    }
                else:
                    raw_pools = load_platform_order_split(
                        effective_config.paths.dataset_root,
                        full_day_dataset,
                        split=split,
                        platform_ids=platform_ids,
                        region_index=region_index,
                        master_seed=canonical_seed,
                    )
    except BaseException:
        road_network.close()
        raise
    partition_seed = canonical_seed
    try:
        if workload_policy != WINDOW_ALL_WORKLOAD:
            partition = TaskPartitioner(
                road_network=road_network,
                region_index=region_index,
                station_index=station_index,
                dataset_config=full_day_dataset,
                parcel_config=canonical_config.parcel,
                master_seed=partition_seed,
            ).partition_platform_pools(
                raw_pools,
                platform_ids=platform_ids,
            )
    except ValueError as error:
        road_network.close()
        available = {
            platform_id: {
                ParcelType.PICKUP: sum(
                    order.parcel_type in (None, ParcelType.PICKUP)
                    for order in raw_pools[platform_id].orders
                ),
                ParcelType.DROPOFF: sum(
                    order.parcel_type in (None, ParcelType.DROPOFF)
                    for order in raw_pools[platform_id].orders
                ),
            }
            for platform_id in platform_ids
        }
        detail_parts: list[str] = []
        for platform_id in platform_ids:
            for parcel_type in ParcelType:
                required_count = (
                    pickup_counts[platform_id]
                    if parcel_type is ParcelType.PICKUP
                    else dropoff_counts[platform_id]
                )
                detail_parts.append(
                    f"{split.value}/{platform_id}/{parcel_type.value} "
                    f"required={required_count}, "
                    f"available={available[platform_id][parcel_type]}"
                )
        details = "; ".join(detail_parts)
        raise ValueError(
            f"canonical {split.value} maximum pool is insufficient: {details}; "
            f"source_error={error}"
        ) from error
    except BaseException:
        road_network.close()
        raise

    try:
        return _materialize_canonical_context(
            base_config=effective_config,
            first=first,
            split=split,
            canonical_seed=canonical_seed,
            pickup_counts=pickup_counts,
            dropoff_counts=dropoff_counts,
            ev_counts=ev_counts,
            platform_ids=platform_ids,
            source_ids=source_ids,
            source_ids_by_platform=source_ids_by_platform,
            source_identities=source_identities,
            road_fingerprint=road_fingerprint,
            parser_version=parser_version,
            full_day_dataset=full_day_dataset,
            canonical_config=canonical_config,
            region_index=region_index,
            station_index=station_index,
            partition=partition,
            raw_pools=raw_pools,
            cache_path=cache_path,
            cache_fingerprint=cache_fingerprint,
            cache_identity=cache_identity,
            grid_audit=grid_audit,
            workload_policy=workload_policy,
            window_audit=window_audit,
            profile=profile,
            profile_metadata=profile_metadata,
        )
    finally:
        # This function owns the loaded road network until context publication
        # finishes; the materialized context retains only immutable snapshots.
        road_network.close()


def _materialize_canonical_context(
    *,
    base_config: Any,
    first: ExperimentPoint | ExperimentPointSpec,
    split: Any,
    canonical_seed: int,
    pickup_counts: Mapping[str, int],
    dropoff_counts: Mapping[str, int],
    ev_counts: Mapping[str, int],
    platform_ids: tuple[str, ...],
    source_ids: tuple[str, ...],
    source_ids_by_platform: Mapping[str, Sequence[str]],
    source_identities: Mapping[str, Mapping[str, int | str]],
    road_fingerprint: str,
    parser_version: str,
    full_day_dataset: Any,
    canonical_config: Any,
    region_index: Any,
    station_index: Any,
    partition: Any,
    raw_pools: Mapping[str, Any],
    cache_path: Path,
    cache_fingerprint: str,
    cache_identity: Mapping[str, object],
    grid_audit: object,
    workload_policy: str = FIXED_QUOTA_WORKLOAD,
    window_audit: Mapping[str, object] | None = None,
    profile: FormalDataProfile | None = None,
    profile_metadata: Mapping[str, object] | None = None,
) -> CanonicalAxisContext:
    """Materialize snapshots and publish a canonical context cache.

    The caller keeps ownership of the temporary RoadNetwork while this helper
    runs.  Nothing returned here retains that network or any of its mappings.
    """

    from env.Environment import _fleet_seeds_for_split, _generate_initial_vehicles

    deadline_s = float(
        profile.pickup_deadline_s
        if profile is not None
        else _canonical_pickup_deadline_s(first.preset)
    )
    profile_metadata = (
        dict(profile_metadata)
        if profile_metadata is not None
        else _profile_metadata(profile, base_config)
    )

    original_by_id = {
        order.canonical_order_id: order
        for pool in raw_pools.values()
        for order in pool.orders
    }
    orders_by_platform: dict[str, list[CanonicalOrder]] = {
        platform_id: [] for platform_id in platform_ids
    }
    selected_type_counts = {
        platform_id: {ParcelType.PICKUP: 0, ParcelType.DROPOFF: 0}
        for platform_id in platform_ids
    }
    seen_ids: set[str] = set()
    partition_manifest = (
        partition
        if isinstance(partition, PartitionManifest)
        else partition.manifest
    )
    for entry in partition_manifest.entries:
        if entry.canonical_order_id in seen_ids:
            raise ValueError(
                "canonical maximum partition reuses a canonical order ID"
            )
        seen_ids.add(entry.canonical_order_id)
        selected_type_counts[entry.origin_platform_id][entry.parcel_type] += 1
        try:
            original = original_by_id[entry.canonical_order_id]
        except KeyError as error:
            raise ValueError(
                "canonical partition references unknown source order"
            ) from error
        orders_by_platform[entry.origin_platform_id].append(
            replace(
                original,
                arrival_time_s=(
                    original.arrival_time_s
                    if workload_policy == WINDOW_ALL_WORKLOAD
                    else materialize_canonical_arrival_s(
                        compress_seconds_of_day(
                            original.arrival_time_s,
                            window_start_s=first.window_start_s,
                            window_end_s=first.window_end_s,
                        ),
                        window_start_s=first.window_start_s,
                        window_end_s=first.window_end_s,
                    )
                ),
            )
        )
    if workload_policy == WINDOW_ALL_WORKLOAD:
        pickup_counts = {
            platform_id: selected_type_counts[platform_id][ParcelType.PICKUP]
            for platform_id in platform_ids
        }
        dropoff_counts = {
            platform_id: selected_type_counts[platform_id][ParcelType.DROPOFF]
            for platform_id in platform_ids
        }
    for platform_id in platform_ids:
        pickup_count = selected_type_counts[platform_id][ParcelType.PICKUP]
        dropoff_count = selected_type_counts[platform_id][ParcelType.DROPOFF]
        if workload_policy != WINDOW_ALL_WORKLOAD and (
            pickup_count != pickup_counts[platform_id]
            or dropoff_count != dropoff_counts[platform_id]
        ):
            raise ValueError(
                f"canonical {split.value}/{platform_id} maximum quota mismatch: "
                f"pickup required={pickup_counts[platform_id]} available={pickup_count}, "
                f"dropoff required={dropoff_counts[platform_id]} available={dropoff_count}"
            )

    fleet_seeds = _fleet_seeds_for_split(
        config=canonical_config,
        split=split,
    )
    if isinstance(partition, PartitionManifest):
        region_counts: dict[str, dict[str, int]] = {
            platform_id: {} for platform_id in platform_ids
        }
        for entry in partition_manifest.entries:
            platform_counts = region_counts[entry.origin_platform_id]
            platform_counts[entry.region_id] = (
                platform_counts.get(entry.region_id, 0) + 1
            )
        region_task_counts_by_platform = region_counts
    else:
        region_task_counts_by_platform = {
            platform_id: dict(dataset.region_task_counts)
            for platform_id, dataset in partition.datasets.items()
        }
    vehicles = _generate_initial_vehicles(
        config=canonical_config,
        station_index=station_index,
        region_task_counts_by_platform=region_task_counts_by_platform,
        fleet_seeds_by_platform=fleet_seeds,
    )
    region_station_fingerprint = sha256(
        _canonical_json(
            _canonical_value(
                {
                    "regions": region_index.regions,
                    "stations": station_index.stations,
                }
            )
        ).encode("utf-8")
    ).hexdigest()
    manifest_values = {
        "preset": first.preset,
        "axis_name": first.axis_name,
        "dataset_split": split.value,
        "canonical_seed": canonical_seed,
        "road_fingerprint": road_fingerprint,
        "region_station_fingerprint": region_station_fingerprint,
        "source_ids": source_ids,
        "source_ids_by_platform": source_ids_by_platform,
        "pickup_counts_by_platform": pickup_counts,
        "dropoff_counts_by_platform": dropoff_counts,
        "ev_counts_by_platform": ev_counts,
        "time_mapping": {
            "window_start_s": first.window_start_s,
            "window_end_s": first.window_end_s,
            "source_day_s": _SECONDS_PER_DAY,
            "pickup_deadline_s": deadline_s,
            "arrival_mapping": (
                "identity"
                if workload_policy == WINDOW_ALL_WORKLOAD
                else "linear_full_day"
            ),
        },
        "source_identities": source_identities,
        "schema_version": _CANONICAL_CONTEXT_SCHEMA_VERSION,
        "parser_version": parser_version,
        "adapter_version": _CANONICAL_ADAPTER_VERSION,
        "map_match_distance_m": full_day_dataset.max_map_match_distance_m,
        "grid_parts": base_config.stations.station_grid_parts,
        "grid_inset_ratio": base_config.stations.station_bounds_inset_ratio,
        "workload_policy": workload_policy,
        "window_audit": window_audit or {},
        "profile_id": profile.profile_id if profile is not None else "",
        "profile_metadata": profile_metadata,
    }
    context_manifest = CanonicalContextManifest(
        fingerprint=canonical_manifest_fingerprint(**manifest_values),
        **manifest_values,
    )
    context = CanonicalAxisContext(
        manifest=context_manifest,
        orders_by_platform={
            platform_id: tuple(orders_by_platform[platform_id])
            for platform_id in platform_ids
        },
        vehicles_by_platform=vehicles,
        regions=tuple(region_index.regions),
        stations=tuple(station_index.stations),
    )
    _write_canonical_cache(
        cache_path,
        context,
        cache_fingerprint=cache_fingerprint,
        cache_identity=cache_identity,
        grid_audit=grid_audit,
    )
    return context


def _write_canonical_cache(
    cache_dir: Path,
    context: CanonicalAxisContext,
    *,
    cache_fingerprint: str,
    cache_identity: Mapping[str, object],
    grid_audit: object,
) -> None:
    cache_dir = Path(cache_dir)
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{cache_dir.name}.tmp-",
            dir=str(cache_dir.parent.resolve()),
        )
    )
    try:
        payload_path = temporary_dir / _CANONICAL_PAYLOAD_FILENAME
        with payload_path.open("wb") as handle:
            pickle.dump(context, handle, protocol=pickle.HIGHEST_PROTOCOL)
        manifest = {
            "marker": _CANONICAL_MARKER,
            "cache_schema": _CANONICAL_CACHE_SCHEMA,
            "payload_filename": _CANONICAL_PAYLOAD_FILENAME,
            "cache_fingerprint": cache_fingerprint,
            "cache_identity": dict(cache_identity),
            "context_fingerprint": context.fingerprint,
            "payload_sha256": _sha256_file(payload_path),
            "context_manifest": context.manifest.to_dict(),
            "grid_audit": (
                asdict(grid_audit)
                if is_dataclass(grid_audit)
                else dict(grid_audit)
                if isinstance(grid_audit, Mapping)
                else {}
            ),
        }
        with (temporary_dir / _CANONICAL_MANIFEST_FILENAME).open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(manifest, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
        _replace_cache_directory(temporary_dir, cache_dir)
        temporary_dir = None  # type: ignore[assignment]
    finally:
        if temporary_dir is not None and temporary_dir.exists():
            shutil.rmtree(temporary_dir)


def _is_regular_file(path: Path) -> bool:
    return path.is_file() and not path.is_symlink()


def _is_regular_directory(path: Path) -> bool:
    return path.is_dir() and not path.is_symlink()


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _replace_cache_directory(temporary_dir: Path, cache_dir: Path) -> None:
    """Atomically publish a cache and preserve a failed-restore backup."""
    if not cache_dir.exists():
        os.replace(temporary_dir, cache_dir)
        return
    backup = cache_dir.with_name(f".{cache_dir.name}.old-{uuid4().hex}")
    os.replace(cache_dir, backup)
    try:
        os.replace(temporary_dir, cache_dir)
    except BaseException as publish_error:
        try:
            os.replace(backup, cache_dir)
        except BaseException as restore_error:
            raise RuntimeError(
                f"canonical cache publish failed: {publish_error}; "
                f"restore failed: {restore_error}"
            ) from publish_error
        raise
    shutil.rmtree(backup)


class _stage_context:
    """No-op stage wrapper for the optional preparation reporter."""

    def __init__(self, reporter: object | None, stage_id: str, **details: object) -> None:
        self._reporter = reporter
        self._stage_id = stage_id
        self._details = details
        self._context: Any = None

    def __enter__(self) -> object:
        if self._reporter is None:
            self._context = _NullContext()
        else:
            stage = getattr(self._reporter, "stage", None)
            if not callable(stage):
                raise TypeError("stage reporter must implement stage()")
            self._context = stage(self._stage_id, **self._details)
        return self._context.__enter__()

    def __exit__(self, *args: object) -> bool:
        return bool(self._context.__exit__(*args))


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: object) -> bool:
        return False


__all__ = (
    "CanonicalAxisContext",
    "CanonicalContextManifest",
    "CanonicalPointSelection",
    "build_or_load_canonical_context",
    "canonical_manifest_fingerprint",
    "compress_seconds_of_day",
    "derive_axis_seed",
    "derive_pickup_deadline",
    "derive_point_selection",
    "load_canonical_context",
    "materialize_canonical_arrival_s",
    "pickup_deadline_s",
    "resolve_point_from_context",
)
