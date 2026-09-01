"""Short-lived formal-axis preparation process.

The scheduler must remain a primitive-only coordinator.  This worker owns the
large canonical context and mmap/road objects long enough to build or reuse
the axis-max cache, then publishes only a small manifest before exiting.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import isfinite
from pathlib import Path

from config import DatasetSplit, ExperimentConfig, load_experiment_config
from env.Domain import ParcelType

from .canonical_context import (
    _formal_profile_for_preset,
    _validate_profile_split,
    build_or_load_canonical_context,
    derive_point_selection,
    resolve_point_from_context,
)
from .point_worker import _point_from_mapping
from .process_progress import process_creation_identity, read_json, write_json_atomic
from .specs import ExperimentPoint, ExperimentPointSpec, derive_point_seed

PROTOCOL_VERSION = 1

_SPEC_REQUIRED_FIELDS = frozenset(
    {
        "preset",
        "axis_name",
        "axis_value",
        "seed",
        "workload_policy",
        "parcel_num",
        "ev_num",
        "platform_num",
        "capacity",
        "serving_range_km",
        "window_start_s",
        "window_end_s",
    }
)
_SPEC_DERIVED_FIELDS = frozenset(
    {"point_id", "pickup_total", "dropoff_total", "parcel_total", "ev_total"}
)


def _point_spec_from_mapping(value: Mapping[str, object]) -> ExperimentPointSpec:
    """Reconstruct one unresolved specification at the prepare boundary."""

    if not isinstance(value, Mapping):
        raise TypeError("point specification must be a JSON object")
    unknown = set(value) - _SPEC_REQUIRED_FIELDS - _SPEC_DERIVED_FIELDS
    if unknown:
        raise ValueError(
            f"point specification contains unknown fields: {sorted(unknown)}"
        )
    missing = _SPEC_REQUIRED_FIELDS - set(value)
    if missing:
        raise ValueError(
            f"point specification is missing fields: {sorted(missing)}"
        )
    if any(
        value.get(name) is not None
        for name in ("pickup_total", "dropoff_total", "parcel_total")
    ):
        raise ValueError("unresolved point specification cannot carry parcel totals")
    try:
        spec = ExperimentPointSpec(
            preset=value["preset"],
            axis_name=value["axis_name"],
            axis_value=value["axis_value"],
            seed=value["seed"],
            ev_num=value["ev_num"],
            platform_num=value["platform_num"],
            capacity=value["capacity"],
            serving_range_km=value["serving_range_km"],
            window_start_s=value["window_start_s"],
            window_end_s=value["window_end_s"],
            workload_policy=value["workload_policy"],
            parcel_num=value["parcel_num"],
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid point specification: {error}") from error
    if "point_id" in value and value["point_id"] != spec.point_id:
        raise ValueError("point specification point_id does not match its fields")
    if "ev_total" in value and value["ev_total"] != spec.ev_total:
        raise ValueError("point specification ev_total does not match its fields")
    return spec


def _point_from_prepare_mapping(value: Mapping[str, object]) -> ExperimentPoint | ExperimentPointSpec:
    """Parse fixed points or unresolved window-all specs, never a mixed payload."""

    if not isinstance(value, Mapping):
        raise TypeError("axis prepare point must be a JSON object")
    if "workload_policy" in value and value.get("parcel_num") is None:
        return _point_spec_from_mapping(value)
    return _point_from_mapping(value)


def _resolve_points(
    context: object,
    points: Sequence[ExperimentPoint | ExperimentPointSpec],
) -> tuple[ExperimentPoint, ...]:
    """Resolve specs after the canonical context has been built."""

    resolved: list[ExperimentPoint] = []
    for point in points:
        if isinstance(point, ExperimentPointSpec):
            point = resolve_point_from_context(context, point)
            if not isinstance(point, ExperimentPoint):
                raise TypeError("canonical resolver must return ExperimentPoint")
        resolved.append(point)
    return tuple(resolved)


def _parent_is_alive(parent_pid: int, expected_identity: int | None) -> bool:
    if os.getppid() != parent_pid:
        return False
    if expected_identity is None:
        return True
    actual = process_creation_identity(parent_pid)
    return actual is None or actual == expected_identity


def _watch_parent(parent_pid: int | None, expected_identity: int | None, stop: threading.Event) -> None:
    if type(parent_pid) is not int or parent_pid <= 0:
        return
    while not stop.wait(0.2):
        if not _parent_is_alive(parent_pid, expected_identity):
            os.kill(os.getpid(), signal.SIGINT)
            return


def run(request_path: Path) -> int:
    request = read_json(request_path)
    if request.get("version") != PROTOCOL_VERSION:
        raise ValueError("unsupported axis prepare protocol version")
    points_payload = request.get("points")
    if not isinstance(points_payload, list) or not points_payload:
        raise ValueError("axis prepare points must be a non-empty list")
    points = tuple(_point_from_prepare_mapping(value) for value in points_payload)
    if len({point.point_id for point in points}) != len(points):
        raise ValueError("axis prepare points must be unique")
    if len({point.axis_name for point in points}) != 1:
        raise ValueError("axis prepare points must share one axis")
    master_seed = request.get("master_seed")
    if type(master_seed) is not int or master_seed < 0:
        raise ValueError("axis prepare master_seed must be non-negative")
    for point in points:
        expected = derive_point_seed(
            master_seed,
            preset=point.preset,
            axis_name=point.axis_name,
            axis_value=point.axis_value,
        )
        if point.seed != expected:
            raise ValueError(f"point seed does not match master_seed: {point.point_id}")
    split = DatasetSplit(request.get("dataset_split"))
    for point in points:
        _validate_profile_split(_formal_profile_for_preset(point.preset), split)
    config_path = request.get("base_config_path")
    config = (
        replace(ExperimentConfig(), master_seed=master_seed)
        if config_path is None
        else load_experiment_config(config_path).config
    )
    if config.master_seed != master_seed:
        raise ValueError("base config master_seed does not match axis master_seed")
    context_path = Path(request["canonical_context_path"])
    road_path = Path(request["road_artifact_path"])
    trusted_root = Path(request["trusted_root_path"])
    rebuild_data_pool = request.get("rebuild_data_pool", False)
    if type(rebuild_data_pool) is not bool:
        raise ValueError("axis prepare rebuild_data_pool must be a boolean")
    stop = threading.Event()
    watchdog = threading.Thread(
        target=_watch_parent,
        args=(request.get("parent_pid"), request.get("parent_process_start_ticks"), stop),
        daemon=True,
    )
    watchdog.start()
    cache_status: str | None = None

    def record_cache_status(status: str) -> None:
        nonlocal cache_status
        cache_status = status

    try:
        context = build_or_load_canonical_context(
            config,
            points,
            split,
            context_path,
            force=rebuild_data_pool,
            road_artifact_dir=road_path,
            trusted_root=trusted_root,
            cache_status_reporter=record_cache_status,
        )
        resolved_points = _resolve_points(context, points)
        road_manifest = read_json(road_path / "manifest.json")
        road_fingerprint = road_manifest.get("fingerprint")
        if not isinstance(road_fingerprint, str) or not road_fingerprint:
            raise ValueError("road artifact manifest has no fingerprint")

        # Keep all workload and selection checks in this short-lived
        # preparation process.  The scheduler receives only JSON metadata and
        # never loads the complete canonical context.
        required_counts = {
            platform_id: {
                "pickup": context.manifest.pickup_counts_by_platform[platform_id],
                "dropoff": context.manifest.dropoff_counts_by_platform[platform_id],
                "ev": context.manifest.ev_counts_by_platform[platform_id],
            }
            for platform_id in context.manifest.pickup_counts_by_platform
        }
        available_counts = {}
        for platform_id, orders in context.orders_by_platform.items():
            available_counts[platform_id] = {
                "pickup": sum(
                    order.parcel_type is ParcelType.PICKUP for order in orders
                ),
                "dropoff": sum(
                    order.parcel_type is ParcelType.DROPOFF for order in orders
                ),
                "ev": len(context.vehicles_by_platform[platform_id]),
            }

        point_prefix_counts = []
        for point in resolved_points:
            selection = derive_point_selection(context, point)
            prefix = {
                "point_id": point.point_id,
                "axis_value": point.axis_value,
                "platform_num": point.platform_num,
                "pickup_counts_by_platform": dict(
                    point.pickup_counts_by_platform
                ),
                "dropoff_counts_by_platform": dict(
                    point.dropoff_counts_by_platform
                ),
                "ev_counts_by_platform": dict(point.ev_counts_by_platform),
                "pickup_total": sum(
                    len(values)
                    for values in selection.pickup_orders_by_platform.values()
                ),
                "dropoff_total": sum(
                    len(values)
                    for values in selection.dropoff_orders_by_platform.values()
                ),
                "ev_total": sum(
                    len(values) for values in selection.vehicles_by_platform.values()
                ),
            }
            if prefix["pickup_total"] != point.pickup_total:
                raise ValueError(
                    f"canonical pickup prefix mismatch for {point.point_id}"
                )
            if prefix["dropoff_total"] != point.dropoff_total:
                raise ValueError(
                    f"canonical dropoff prefix mismatch for {point.point_id}"
                )
            if prefix["ev_total"] != point.ev_total:
                raise ValueError(f"canonical EV prefix mismatch for {point.point_id}")
            point_prefix_counts.append(prefix)

        context_cache_manifest = read_json(context_path / "manifest.json")
        grid_audit = context_cache_manifest.get("grid_audit")
        if not isinstance(grid_audit, dict):
            raise ValueError("canonical cache grid audit is missing")
        snap_distances = grid_audit.get("station_snap_distances_m")
        if not isinstance(snap_distances, list) or not snap_distances:
            raise ValueError("canonical cache grid audit has no station distances")
        station_max_snap_distance_m = max(float(value) for value in snap_distances)
        if not isfinite(station_max_snap_distance_m) or station_max_snap_distance_m < 0:
            raise ValueError("station snap distances must be finite and non-negative")
        if cache_status is None:
            raise ValueError("canonical cache status was not reported")
        context_manifest = context.manifest.to_dict()
        cache_identity = context_cache_manifest.get("cache_identity", {})
        if not isinstance(cache_identity, Mapping):
            raise ValueError("canonical cache identity is missing")
        manifest = {
            "version": PROTOCOL_VERSION,
            "status": "success",
            "preset": resolved_points[0].preset,
            "axis_name": resolved_points[0].axis_name,
            "dataset_split": split.value,
            "master_seed": master_seed,
            "canonical_context_path": str(context_path.resolve()),
            "road_artifact_path": str(road_path.resolve()),
            "canonical_context_fingerprint": context.fingerprint,
            "road_artifact_fingerprint": road_fingerprint,
            "region_station_fingerprint": context.manifest.region_station_fingerprint,
            "station_max_snap_distance_m": station_max_snap_distance_m,
            "cache_status": cache_status,
            "cache_hit": cache_status == "hit",
            "workload_policy": context_manifest.get(
                "workload_policy", resolved_points[0].workload_policy
            ),
            "profile_id": context_manifest.get("profile_id", ""),
            "profile_metadata": context_manifest.get("profile_metadata", {}),
            "cache_identity": dict(cache_identity),
            "required_counts_by_platform": required_counts,
            "available_counts_by_platform": available_counts,
            "point_prefix_counts": point_prefix_counts,
            "validated_points": len(point_prefix_counts),
            "resolved_points": [point.to_dict() for point in resolved_points],
            "window_audit": context_manifest.get("window_audit", {}),
            "context_manifest": context_manifest,
            "grid_audit": grid_audit,
        }
        write_json_atomic(Path(request["manifest_path"]), manifest)
        return 0
    finally:
        stop.set()
        watchdog.join(timeout=1.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    args = parser.parse_args(argv)
    try:
        return run(Path(args.request))
    except BaseException as error:
        traceback.print_exception(error, file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
