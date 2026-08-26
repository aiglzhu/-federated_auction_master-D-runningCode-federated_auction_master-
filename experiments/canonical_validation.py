"""Small, dependency-free validation for canonical axis worker reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

from .specs import ExperimentPoint


def _expected_counts(points: Sequence[ExperimentPoint]) -> dict[str, dict[str, int]]:
    platform_ids = tuple(
        sorted(
            {
                platform_id
                for point in points
                for platform_id in point.pickup_counts_by_platform
            },
            key=lambda value: (len(value), value),
        )
    )
    return {
        platform_id: {
            "pickup": max(point.pickup_counts_by_platform.get(platform_id, 0) for point in points),
            "dropoff": max(point.dropoff_counts_by_platform.get(platform_id, 0) for point in points),
            "ev": max(point.ev_counts_by_platform.get(platform_id, 0) for point in points),
        }
        for platform_id in platform_ids
    }


def _counts(value: object, *, name: str, platform_ids: Sequence[str]) -> dict[str, dict[str, int]]:
    if not isinstance(value, Mapping):
        raise ValueError(f"canonical report has no {name}")
    if any(type(platform_id) is not str for platform_id in value):
        raise ValueError(f"canonical {name} platform IDs must be strings")
    if tuple(sorted(value, key=lambda item: (len(item), item))) != tuple(platform_ids):
        raise ValueError(f"canonical {name} platforms do not match points")
    result: dict[str, dict[str, int]] = {}
    for platform_id in platform_ids:
        item = value[platform_id]
        if not isinstance(item, Mapping):
            raise ValueError(f"canonical {name} has invalid {platform_id}")
        typed: dict[str, int] = {}
        for kind in ("pickup", "dropoff", "ev"):
            count = item.get(kind)
            if type(count) is not int or count < 0:
                raise ValueError(f"canonical {name} has invalid {platform_id}/{kind}")
            typed[kind] = count
        result[platform_id] = typed
    return result


def validate_axis_report(points: Sequence[ExperimentPoint], report: Mapping[str, Any]) -> None:
    """Validate exact point prefixes and all axis-owned artifact metadata."""

    if not points or not isinstance(report, Mapping) or report.get("status") != "success":
        raise ValueError("canonical axis report does not report success")
    expected = _expected_counts(points)
    platform_ids = tuple(expected)
    required = _counts(report.get("required_counts_by_platform"), name="required counts", platform_ids=platform_ids)
    available = _counts(report.get("available_counts_by_platform"), name="available counts", platform_ids=platform_ids)
    if required != expected:
        raise ValueError("canonical required counts do not equal maximum point quotas")
    for platform_id in platform_ids:
        for kind in ("pickup", "dropoff", "ev"):
            if available[platform_id][kind] < required[platform_id][kind]:
                raise ValueError(f"canonical available {platform_id}/{kind} is below required")
    prefixes = report.get("point_prefix_counts")
    if not isinstance(prefixes, list) or len(prefixes) != len(points):
        raise ValueError("canonical prefix count list does not cover every point")
    by_id: dict[str, Mapping[str, Any]] = {}
    for prefix in prefixes:
        if not isinstance(prefix, Mapping) or not isinstance(prefix.get("point_id"), str):
            raise ValueError("canonical prefix entry is invalid")
        point_id = prefix["point_id"]
        if point_id in by_id:
            raise ValueError(f"canonical prefix is duplicated for {point_id}")
        by_id[point_id] = prefix
    for point in points:
        prefix = by_id.get(point.point_id)
        if prefix is None:
            raise ValueError(f"canonical prefix is missing for {point.point_id}")
        for field_name, expected_values in ((
            ("pickup_counts_by_platform", point.pickup_counts_by_platform),
            ("dropoff_counts_by_platform", point.dropoff_counts_by_platform),
            ("ev_counts_by_platform", point.ev_counts_by_platform),
        )):
            if not isinstance(prefix.get(field_name), Mapping) or dict(prefix[field_name]) != dict(expected_values):
                raise ValueError(f"canonical prefix {field_name} is not exact for {point.point_id}")
        for field_name, expected_value in (("pickup_total", point.pickup_total), ("dropoff_total", point.dropoff_total), ("ev_total", point.ev_num)):
            if prefix.get(field_name) != expected_value:
                raise ValueError(f"canonical prefix {field_name} is not exact for {point.point_id}")
    if report.get("validated_points") != len(points):
        raise ValueError("canonical worker did not validate every point")
    for field_name in ("canonical_context_fingerprint", "road_artifact_fingerprint", "region_station_fingerprint", "canonical_context_path", "road_artifact_path"):
        if type(report.get(field_name)) is not str or not report[field_name]:
            raise ValueError(f"canonical report has no {field_name}")
    distance = report.get("station_max_snap_distance_m")
    if isinstance(distance, bool) or not isinstance(distance, (int, float)) or not math.isfinite(float(distance)) or float(distance) < 0:
        raise ValueError("canonical station maximum snap distance is invalid")
    cache_status = report.get("cache_status")
    if cache_status not in {"hit", "miss", "rebuild"} or report.get("cache_hit") is not (cache_status == "hit"):
        raise ValueError("canonical cache status is invalid")


__all__ = ("validate_axis_report",)
