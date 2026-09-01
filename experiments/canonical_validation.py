"""Small, dependency-free validation for canonical axis worker reports."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .canonical_context import _formal_profile_for_preset
from .specs import WINDOW_ALL_WORKLOAD, ExperimentPoint, ExperimentPointSpec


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


def _validate_report_metadata(report: Mapping[str, Any], point_count: int) -> None:
    if report.get("validated_points") != point_count:
        raise ValueError("canonical worker did not validate every point")
    for field_name in (
        "canonical_context_fingerprint",
        "road_artifact_fingerprint",
        "region_station_fingerprint",
        "canonical_context_path",
        "road_artifact_path",
    ):
        if type(report.get(field_name)) is not str or not report[field_name]:
            raise ValueError(f"canonical report has no {field_name}")
    distance = report.get("station_max_snap_distance_m")
    if (
        isinstance(distance, bool)
        or not isinstance(distance, (int, float))
        or not math.isfinite(float(distance))
        or float(distance) < 0
    ):
        raise ValueError("canonical station maximum snap distance is invalid")
    cache_status = report.get("cache_status")
    if cache_status not in {"hit", "miss", "rebuild"} or report.get(
        "cache_hit"
    ) is not (cache_status == "hit"):
        raise ValueError("canonical cache status is invalid")


def _validate_formal_report(
    points: Sequence[ExperimentPointSpec], report: Mapping[str, Any]
) -> None:
    profile = _formal_profile_for_preset(points[0].preset)
    if profile is not None:
        if report.get("dataset_split") != profile.allowed_split.value:
            raise ValueError(
                "formal axis report split is not allowed: "
                f"preset={profile.preset!r}, profile={profile.profile_id!r}, "
                f"allowed_split={profile.allowed_split.value!r}, "
                f"reported_split={report.get('dataset_split')!r}"
            )
    resolved_payload = report.get("resolved_points")
    if not isinstance(resolved_payload, list) or len(resolved_payload) != len(points):
        raise ValueError("canonical resolved point list does not cover every point")
    resolved_by_id: dict[str, Mapping[str, Any]] = {}
    for resolved in resolved_payload:
        if not isinstance(resolved, Mapping) or not isinstance(
            resolved.get("point_id"), str
        ):
            raise ValueError("canonical resolved point entry is invalid")
        point_id = resolved["point_id"]
        if point_id in resolved_by_id:
            raise ValueError(f"canonical resolved point is duplicated for {point_id}")
        resolved_by_id[point_id] = resolved

    expected_platforms_from_report = report.get("required_counts_by_platform")
    if not isinstance(expected_platforms_from_report, Mapping):
        raise ValueError("canonical report has no required counts")
    platform_ids = tuple(
        sorted(expected_platforms_from_report, key=lambda value: (len(value), value))
    )
    required = _counts(
        expected_platforms_from_report,
        name="required counts",
        platform_ids=platform_ids,
    )
    available = _counts(
        report.get("available_counts_by_platform"),
        name="available counts",
        platform_ids=platform_ids,
    )
    for platform_id in platform_ids:
        for kind in ("pickup", "dropoff", "ev"):
            if available[platform_id][kind] < required[platform_id][kind]:
                raise ValueError(
                    f"canonical available {platform_id}/{kind} is below required"
                )

    for point in points:
        resolved = resolved_by_id.get(point.point_id)
        if resolved is None:
            raise ValueError(f"canonical resolved point is missing for {point.point_id}")
        for field_name in (
            "preset",
            "axis_name",
            "axis_value",
            "seed",
            "ev_num",
            "platform_num",
            "capacity",
            "serving_range_km",
            "window_start_s",
            "window_end_s",
            "workload_policy",
        ):
            expected = (
                point.workload_policy
                if field_name == "workload_policy"
                else getattr(point, field_name)
            )
            if resolved.get(field_name) != expected:
                raise ValueError(
                    f"canonical resolved point {field_name} is not exact for {point.point_id}"
                )
        if resolved.get("parcel_num") is None:
            raise ValueError(f"canonical resolved point has no parcel count for {point.point_id}")
        pickup_total = resolved.get("pickup_total")
        dropoff_total = resolved.get("dropoff_total")
        parcel_total = resolved.get("parcel_total")
        parcel_num = resolved.get("parcel_num")
        if any(
            type(value) is not int or value <= 0
            for value in (pickup_total, parcel_num)
        ) or any(type(value) is not int or value < 0 for value in (dropoff_total, parcel_total)):
            raise ValueError(f"canonical resolved parcel totals are invalid for {point.point_id}")
        if parcel_num != pickup_total or parcel_total != pickup_total + dropoff_total:
            raise ValueError(f"canonical resolved parcel totals are inconsistent for {point.point_id}")

        expected_platforms = tuple(
            f"P{index}" for index in range(1, point.platform_num + 1)
        )
        point_counts: dict[str, Mapping[str, Any]] = {}
        for field_name in (
            "pickup_counts_by_platform",
            "dropoff_counts_by_platform",
            "ev_counts_by_platform",
        ):
            values = resolved.get(field_name)
            if not isinstance(values, Mapping) or set(values) != set(expected_platforms):
                raise ValueError(
                    f"canonical resolved {field_name} is invalid for {point.point_id}"
                )
            point_counts[field_name] = values
            if any(type(value) is not int or value < 0 for value in values.values()):
                raise ValueError(
                    f"canonical resolved {field_name} has invalid values for {point.point_id}"
                )
        if sum(point_counts["pickup_counts_by_platform"].values()) != pickup_total:
            raise ValueError(f"canonical resolved pickup total is not exact for {point.point_id}")
        if sum(point_counts["dropoff_counts_by_platform"].values()) != dropoff_total:
            raise ValueError(f"canonical resolved drop-off total is not exact for {point.point_id}")
        if any(
            value != point.ev_num
            for value in point_counts["ev_counts_by_platform"].values()
        ) or resolved.get("ev_total") != point.ev_total:
            raise ValueError(f"canonical resolved EV total is not exact for {point.point_id}")

    prefixes = report.get("point_prefix_counts")
    if not isinstance(prefixes, list) or len(prefixes) != len(points):
        raise ValueError("canonical point count list does not cover every point")
    prefix_by_id: dict[str, Mapping[str, Any]] = {}
    for prefix in prefixes:
        if not isinstance(prefix, Mapping) or not isinstance(prefix.get("point_id"), str):
            raise ValueError("canonical point count entry is invalid")
        point_id = prefix["point_id"]
        if point_id in prefix_by_id:
            raise ValueError(f"canonical point count is duplicated for {point_id}")
        prefix_by_id[point_id] = prefix
    for point in points:
        resolved = resolved_by_id[point.point_id]
        prefix = prefix_by_id.get(point.point_id)
        if prefix is None:
            raise ValueError(f"canonical point count is missing for {point.point_id}")
        for field_name in (
            "pickup_counts_by_platform",
            "dropoff_counts_by_platform",
            "ev_counts_by_platform",
            "pickup_total",
            "dropoff_total",
            "ev_total",
        ):
            if prefix.get(field_name) != resolved.get(field_name):
                raise ValueError(
                    f"canonical point count {field_name} is not exact for {point.point_id}"
                )
    window_audit = report.get("window_audit")
    if not isinstance(window_audit, Mapping):
        raise ValueError("canonical report has no window audit")
    if report.get("workload_policy") != WINDOW_ALL_WORKLOAD:
        raise ValueError("canonical report is not a window-all manifest")
    context_manifest = report.get("context_manifest")
    if not isinstance(context_manifest, Mapping):
        raise ValueError("canonical report has no context manifest")
    if context_manifest.get("workload_policy") != WINDOW_ALL_WORKLOAD:
        raise ValueError("canonical context is not a window-all manifest")
    if profile is not None:
        if context_manifest.get("profile_id") != profile.profile_id:
            raise ValueError("canonical context profile does not match points")
        profile_metadata = context_manifest.get("profile_metadata")
        if not isinstance(profile_metadata, Mapping):
            raise ValueError("canonical context profile metadata is missing")
        if (
            profile_metadata.get("profile_id") != profile.profile_id
            or profile_metadata.get("schema_name") != profile.schema_name
        ):
            raise ValueError("canonical context profile schema is not exact")
    _validate_report_metadata(report, len(points))


def validate_axis_report(
    points: Sequence[ExperimentPoint | ExperimentPointSpec], report: Mapping[str, Any]
) -> None:
    """Validate exact point prefixes and all axis-owned artifact metadata."""

    if not points or not isinstance(report, Mapping) or report.get("status") != "success":
        raise ValueError("canonical axis report does not report success")
    if any(isinstance(point, ExperimentPointSpec) for point in points):
        if not all(isinstance(point, ExperimentPointSpec) for point in points):
            raise ValueError("canonical axis points must not mix resolved and unresolved records")
        _validate_formal_report(points, report)  # type: ignore[arg-type]
        return
    if not all(isinstance(point, ExperimentPoint) for point in points):
        raise TypeError("canonical axis points must be ExperimentPoint records")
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
        for field_name, expected_value in (("pickup_total", point.pickup_total), ("dropoff_total", point.dropoff_total), ("ev_total", point.ev_total)):
            if prefix.get(field_name) != expected_value:
                raise ValueError(f"canonical prefix {field_name} is not exact for {point.point_id}")
    _validate_report_metadata(report, len(points))


__all__ = ("validate_axis_report",)
