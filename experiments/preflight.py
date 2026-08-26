"""Prepare and audit experiment data without running an algorithm.

The preflight coordinator intentionally stays a small, data-free parent.  It
builds the primitive point list, asks the existing axis preparation worker to
own the canonical context, and reads back only the worker's JSON manifest.
This keeps XML parsing, map matching, and the large pickle payload out of the
parent process while still making quota failures easy to diagnose.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from .canonical_context import _stable_identifier_key
from .process_progress import read_json, write_json_atomic
from .specs import (
    DEFAULT_COMPARISON_AXIS,
    SWEEP_AXES,
    ExperimentPoint,
    build_sweep_points,
    get_preset,
)


EXPERIMENTS: tuple[str, ...] = (*SWEEP_AXES, DEFAULT_COMPARISON_AXIS)
PROTOCOL_VERSION = 1


def _nonnegative_int(value: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            "must be a non-negative integer"
        ) from error
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    """Return the manifest-only preflight CLI parser."""

    parser = argparse.ArgumentParser(
        description="Build/check canonical experiment pools without running algorithms."
    )
    parser.add_argument(
        "--preset",
        choices=("small", "formal_cd", "formal"),
        default="small",
    )
    parser.add_argument(
        "--experiment",
        choices=(*EXPERIMENTS, "all"),
        default=DEFAULT_COMPARISON_AXIS,
        help="one sweep axis or all axes",
    )
    parser.add_argument(
        "--axis",
        default=None,
        help="backward-compatible alias for one --experiment axis",
    )
    parser.add_argument(
        "--dataset-split",
        choices=("train", "validation", "test"),
        default="test",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="directory for cache, worker logs, and preflight.json",
    )
    parser.add_argument(
        "--master-seed",
        "--seed",
        dest="master_seed",
        type=_nonnegative_int,
        default=20260717,
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        default=None,
        help="optional validated JSON ExperimentConfig",
    )
    parser.add_argument(
        "--rebuild-data-pool",
        action="store_true",
        help="force rebuilding each canonical axis context",
    )
    return parser


def _resolve_axes(experiment: str, axis: str | None) -> tuple[str, ...]:
    if experiment == "all":
        if axis is not None:
            raise ValueError("--axis cannot be combined with --experiment all")
        return EXPERIMENTS
    selected = experiment if axis is None else axis
    if selected not in EXPERIMENTS:
        raise ValueError(
            f"unknown experiment {selected!r}; choose from {EXPERIMENTS}"
        )
    return (selected,)


def _axis_paths(
    output_dir: Path,
    *,
    preset: str,
    axis_name: str,
    dataset_split: str,
) -> dict[str, Path]:
    cache_root = output_dir / ".cache"
    return {
        "cache_root": cache_root,
        "context": cache_root / preset / f"{axis_name}-{dataset_split}",
        "road": cache_root / "road",
        "request": cache_root
        / f"{preset}-{axis_name}-{dataset_split}-prepare-request.json",
        "manifest": cache_root
        / f"{preset}-{axis_name}-{dataset_split}-prepare.json",
        "stdout": cache_root
        / f"{preset}-{axis_name}-{dataset_split}-prepare.stdout.log",
        "stderr": cache_root
        / f"{preset}-{axis_name}-{dataset_split}-prepare.stderr.log",
    }


def _prepare_axis(
    points: Sequence[ExperimentPoint],
    *,
    output_dir: Path,
    dataset_split: str,
    master_seed: int,
    base_config_path: Path | None = None,
    rebuild_data_pool: bool = False,
) -> dict[str, Any]:
    """Run one independent axis worker and return its small JSON manifest."""

    if not points:
        raise ValueError("axis preflight requires at least one point")
    first = points[0]
    preset = get_preset(first.preset).name
    if any(
        point.preset != first.preset or point.axis_name != first.axis_name
        for point in points
    ):
        raise ValueError("axis preflight points must share one preset and axis")
    paths = _axis_paths(
        output_dir,
        preset=preset,
        axis_name=first.axis_name,
        dataset_split=dataset_split,
    )
    paths["cache_root"].mkdir(parents=True, exist_ok=True)
    # In WSL the host may expose ``TMPDIR`` on a mounted Windows path.  The
    # canonical loader deliberately uses a disk-backed SQLite dedup set; keep
    # that temporary I/O beside the cache so a Linux run does not pay a
    # per-row cross-filesystem penalty.
    worker_tmp = paths["cache_root"] / "tmp"
    worker_tmp.mkdir(parents=True, exist_ok=True)
    request = {
        "version": PROTOCOL_VERSION,
        "points": [point.to_dict() for point in points],
        "base_config_path": (
            None if base_config_path is None else str(Path(base_config_path).absolute())
        ),
        "dataset_split": dataset_split,
        "master_seed": master_seed,
        "rebuild_data_pool": rebuild_data_pool,
        "canonical_context_path": str(paths["context"]),
        "road_artifact_path": str(paths["road"]),
        "trusted_root_path": str(output_dir.parent),
        "manifest_path": str(paths["manifest"]),
        "parent_pid": os.getpid(),
    }
    write_json_atomic(paths["request"], request)

    command = (
        sys.executable,
        "-m",
        "experiments.axis_prepare_worker",
        "--request",
        str(paths["request"]),
    )
    process: subprocess.Popen[str] | None = None
    stdout_handle = paths["stdout"].open("w", encoding="utf-8")
    stderr_handle = paths["stderr"].open("w", encoding="utf-8")
    try:
        kwargs: dict[str, Any] = {
            "cwd": Path(__file__).resolve().parents[1],
            "stdout": stdout_handle,
            "stderr": stderr_handle,
            "text": True,
            "env": {
                **os.environ,
                "TMPDIR": str(worker_tmp),
                "TMP": str(worker_tmp),
                "TEMP": str(worker_tmp),
            },
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0
            )
        else:
            kwargs["start_new_session"] = True
        process = subprocess.Popen(command, **kwargs)
        return_code = process.wait()
    finally:
        stdout_handle.close()
        stderr_handle.close()
    if return_code != 0:
        raise RuntimeError(
            f"axis prepare worker exited with code {return_code}; "
            f"see {paths['stderr']}"
        )

    manifest = read_json(paths["manifest"])
    if manifest.get("version") != PROTOCOL_VERSION:
        raise ValueError("axis prepare manifest has an unsupported version")
    if manifest.get("status") != "success":
        raise ValueError("axis prepare manifest does not report success")
    if manifest.get("preset") != preset:
        raise ValueError("axis prepare manifest preset does not match request")
    if manifest.get("axis_name") != first.axis_name:
        raise ValueError("axis prepare manifest axis does not match request")
    if manifest.get("dataset_split") != dataset_split:
        raise ValueError("axis prepare manifest split does not match request")
    if manifest.get("master_seed") != master_seed:
        raise ValueError("axis prepare manifest seed does not match request")
    manifest.update(
        {
            "prepare_request_path": str(paths["request"].resolve()),
            "prepare_manifest_path": str(paths["manifest"].resolve()),
            "prepare_stdout_log": str(paths["stdout"].resolve()),
            "prepare_stderr_log": str(paths["stderr"].resolve()),
        }
    )
    return manifest


def _expected_counts(
    points: Sequence[ExperimentPoint],
) -> dict[str, dict[str, int]]:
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
    return {
        platform_id: {
            "pickup": max(
                point.pickup_counts_by_platform.get(platform_id, 0)
                for point in points
            ),
            "dropoff": max(
                point.dropoff_counts_by_platform.get(platform_id, 0)
                for point in points
            ),
            "ev": max(
                point.ev_counts_by_platform.get(platform_id, 0)
                for point in points
            ),
        }
        for platform_id in platform_ids
    }


def _count_mapping(
    report: Mapping[str, Any], field_name: str
) -> Mapping[str, Mapping[str, Any]]:
    value = report.get(field_name)
    if not isinstance(value, Mapping):
        raise ValueError(f"preflight report has no {field_name}")
    return value


def _require_count_mapping(
    value: Mapping[str, Any],
    *,
    name: str,
    platform_ids: Sequence[str],
) -> dict[str, dict[str, int]]:
    if tuple(sorted(value, key=_stable_identifier_key)) != tuple(platform_ids):
        raise ValueError(f"preflight {name} platforms do not match requested points")
    result: dict[str, dict[str, int]] = {}
    for platform_id in platform_ids:
        counts = value[platform_id]
        if not isinstance(counts, Mapping):
            raise ValueError(f"preflight {name} has invalid {platform_id} counts")
        typed: dict[str, int] = {}
        for parcel_type in ("pickup", "dropoff", "ev"):
            count = counts.get(parcel_type)
            if type(count) is not int or count < 0:
                raise ValueError(
                    f"preflight {name} has invalid {platform_id}/{parcel_type} count"
                )
            typed[parcel_type] = count
        result[platform_id] = typed
    return result


def validate_axis_report(
    points: Sequence[ExperimentPoint],
    report: Mapping[str, Any],
) -> None:
    """Validate exact point prefixes and non-empty canonical maximum supply."""

    if not points:
        raise ValueError("preflight report has no points")
    if report.get("status") != "success":
        raise ValueError("preflight axis report does not report success")
    expected = _expected_counts(points)
    platform_ids = tuple(expected)
    required = _require_count_mapping(
        _count_mapping(report, "required_counts_by_platform"),
        name="required_counts_by_platform",
        platform_ids=platform_ids,
    )
    available = _require_count_mapping(
        _count_mapping(report, "available_counts_by_platform"),
        name="available_counts_by_platform",
        platform_ids=platform_ids,
    )
    if required != expected:
        raise ValueError(
            "preflight required counts do not equal the maximum point quotas"
        )
    for platform_id in platform_ids:
        for parcel_type in ("pickup", "dropoff", "ev"):
            needed = required[platform_id][parcel_type]
            supplied = available[platform_id][parcel_type]
            if supplied < needed:
                raise ValueError(
                    f"preflight available {platform_id}/{parcel_type} "
                    f"{supplied} is below required {needed}"
                )
            if needed > 0 and supplied <= 0:
                raise ValueError(
                    f"preflight available {platform_id}/{parcel_type} is zero"
                )

    prefixes = report.get("point_prefix_counts")
    if not isinstance(prefixes, list) or len(prefixes) != len(points):
        raise ValueError("preflight prefix count list does not cover every point")
    by_id: dict[str, Mapping[str, Any]] = {}
    for prefix in prefixes:
        if not isinstance(prefix, Mapping) or not isinstance(
            prefix.get("point_id"), str
        ):
            raise ValueError("preflight prefix entry is invalid")
        point_id = prefix["point_id"]
        if point_id in by_id:
            raise ValueError(f"preflight prefix is duplicated for {point_id}")
        by_id[point_id] = prefix
    for point in points:
        prefix = by_id.get(point.point_id)
        if prefix is None:
            raise ValueError(f"preflight prefix is missing for {point.point_id}")
        for field_name, expected_values in (
            ("pickup_counts_by_platform", point.pickup_counts_by_platform),
            ("dropoff_counts_by_platform", point.dropoff_counts_by_platform),
            ("ev_counts_by_platform", point.ev_counts_by_platform),
        ):
            actual = prefix.get(field_name)
            if not isinstance(actual, Mapping) or dict(actual) != dict(expected_values):
                raise ValueError(
                    f"preflight prefix {field_name} is not exact for {point.point_id}"
                )
        for field_name, expected_value in (
            ("pickup_total", point.pickup_total),
            ("dropoff_total", point.dropoff_total),
            ("ev_total", point.ev_num),
        ):
            if prefix.get(field_name) != expected_value:
                raise ValueError(
                    f"preflight prefix {field_name} is not exact for {point.point_id}"
                )
    if report.get("validated_points") != len(points):
        raise ValueError("preflight worker did not validate every point")

    for field_name in (
        "canonical_context_fingerprint",
        "road_artifact_fingerprint",
        "region_station_fingerprint",
        "canonical_context_path",
        "road_artifact_path",
    ):
        value = report.get(field_name)
        if type(value) is not str or not value:
            raise ValueError(f"preflight report has no {field_name}")
    snap_distance = report.get("station_max_snap_distance_m")
    if (
        isinstance(snap_distance, bool)
        or not isinstance(snap_distance, (int, float))
        or not math.isfinite(float(snap_distance))
        or float(snap_distance) < 0
    ):
        raise ValueError("preflight station maximum snap distance is invalid")
    cache_status = report.get("cache_status")
    if cache_status not in {"hit", "miss", "rebuild"}:
        raise ValueError("preflight cache status is invalid")
    if report.get("cache_hit") is not (cache_status == "hit"):
        raise ValueError("preflight cache_hit disagrees with cache_status")


def _prefix_summary(report: Mapping[str, Any]) -> str:
    prefixes = report.get("point_prefix_counts")
    if not isinstance(prefixes, list):
        return "-"
    return ", ".join(
        f"{item.get('point_id', '?')}:"
        f"task={item.get('pickup_total', '?')}+{item.get('dropoff_total', '?')}"
        f",EV={item.get('ev_total', '?')}"
        for item in prefixes
        if isinstance(item, Mapping)
    )


def _counts_summary(report: Mapping[str, Any]) -> str:
    required = report.get("required_counts_by_platform", {})
    available = report.get("available_counts_by_platform", {})
    if not isinstance(required, Mapping) or not isinstance(available, Mapping):
        return "-"
    parts: list[str] = []
    for platform_id in sorted(required, key=_stable_identifier_key):
        needed = required.get(platform_id, {})
        supplied = available.get(platform_id, {})
        if not isinstance(needed, Mapping) or not isinstance(supplied, Mapping):
            continue
        counts = ",".join(
            f"{kind}={needed.get(kind, '?')}/{supplied.get(kind, '?')}"
            for kind in ("pickup", "dropoff", "ev")
        )
        parts.append(f"{platform_id} {counts}")
    return "; ".join(parts) or "-"


def render_preflight_text(summary: Mapping[str, Any]) -> str:
    """Render a deterministic compact table for redirected/non-TTY output."""

    lines = [
        "preflight "
        f"status={summary.get('status', 'unknown')} "
        f"preset={summary.get('preset', '?')} "
        f"split={summary.get('dataset_split', '?')} "
        f"master_seed={summary.get('master_seed', '?')}",
        "axis | split | status | cache | platform/type required/available | "
        "fingerprints (context/road/region-station) | station max snap (m) | "
        "task/EV prefixes | artifacts",
    ]
    axes = summary.get("axes", ())
    if isinstance(axes, list):
        for report in axes:
            if not isinstance(report, Mapping):
                continue
            lines.append(
                f"{report.get('axis_name', '?')} | "
                f"{report.get('dataset_split', '?')} | "
                f"{report.get('status', '?')} | "
                f"{report.get('cache_status', '?')} | "
                f"{_counts_summary(report)} | "
                f"context={report.get('canonical_context_fingerprint', '-')} "
                f"road={report.get('road_artifact_fingerprint', '-')} "
                f"region={report.get('region_station_fingerprint', '-')} | "
                f"{report.get('station_max_snap_distance_m', '-')} | "
                f"{_prefix_summary(report)} | "
                f"context={report.get('canonical_context_path', '-')} "
                f"road={report.get('road_artifact_path', '-')}"
            )
    failures = summary.get("failures", ())
    if isinstance(failures, list):
        for failure in failures:
            if isinstance(failure, Mapping):
                lines.append(
                    f"{failure.get('axis_name', '?')} | {summary.get('dataset_split', '?')} | "
                    f"failed | - | {failure.get('error', 'unknown failure')}"
                )
    return "\n".join(lines)


def build_rich_table(summary: Mapping[str, Any]) -> Any:
    """Build the optional Rich table; import Rich only when a TTY is used."""

    from rich.table import Table

    table = Table(title="Canonical data preflight", expand=True)
    for column in (
        "axis",
        "split",
        "status",
        "cache",
        "platform/type required/available",
        "fingerprints (context/road/region-station)",
        "station max snap (m)",
        "task/EV prefixes",
        "artifacts",
    ):
        table.add_column(column, overflow="fold")
    axes = summary.get("axes", ())
    if isinstance(axes, list):
        for report in axes:
            if not isinstance(report, Mapping):
                continue
            table.add_row(
                str(report.get("axis_name", "?")),
                str(report.get("dataset_split", "?")),
                str(report.get("status", "?")),
                str(report.get("cache_status", "?")),
                _counts_summary(report),
                "context="
                + str(report.get("canonical_context_fingerprint", "-"))
                + "\nroad="
                + str(report.get("road_artifact_fingerprint", "-"))
                + "\nregion="
                + str(report.get("region_station_fingerprint", "-")),
                str(report.get("station_max_snap_distance_m", "-")),
                _prefix_summary(report),
                "context="
                + str(report.get("canonical_context_path", "-"))
                + "\nroad="
                + str(report.get("road_artifact_path", "-")),
            )
    failures = summary.get("failures", ())
    if isinstance(failures, list):
        for failure in failures:
            if isinstance(failure, Mapping):
                table.add_row(
                    str(failure.get("axis_name", "?")),
                    str(summary.get("dataset_split", "?")),
                    "failed",
                    "-",
                    str(failure.get("error", "unknown failure")),
                    "-",
                    "-",
                    "-",
                    "-",
                )
    return table


def run_preflight(
    *,
    preset: str = "small",
    experiment: str = DEFAULT_COMPARISON_AXIS,
    axis: str | None = None,
    dataset_split: str = "test",
    output_dir: str | Path,
    master_seed: int = 20260717,
    base_config_path: str | Path | None = None,
    rebuild_data_pool: bool = False,
) -> dict[str, Any]:
    """Build every requested axis sequentially and write ``preflight.json``."""

    canonical_preset = get_preset(preset).name
    axes = _resolve_axes(experiment, axis)
    if dataset_split not in {"train", "validation", "test"}:
        raise ValueError("dataset_split must be train, validation, or test")
    if type(master_seed) is not int or master_seed < 0:
        raise ValueError("master_seed must be a non-negative integer")
    if type(rebuild_data_pool) is not bool:
        raise TypeError("rebuild_data_pool must be a boolean")
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for axis_name in axes:
        points = build_sweep_points(
            preset=canonical_preset,
            axis=axis_name,
            master_seed=master_seed,
        )
        try:
            manifest = _prepare_axis(
                points,
                output_dir=destination,
                dataset_split=dataset_split,
                master_seed=master_seed,
                base_config_path=(
                    None if base_config_path is None else Path(base_config_path)
                ),
                rebuild_data_pool=rebuild_data_pool,
            )
            validate_axis_report(points, manifest)
            report = dict(manifest)
            report["points"] = [point.to_dict() for point in points]
            report["point_count"] = len(points)
            reports.append(report)
        except Exception as error:  # continue independent axes for diagnosis
            failures.append(
                {
                    "axis_name": axis_name,
                    "dataset_split": dataset_split,
                    "error": str(error),
                }
            )
    summary: dict[str, Any] = {
        "version": PROTOCOL_VERSION,
        "status": "success" if not failures else "failed",
        "preset": canonical_preset,
        "experiment": experiment,
        "dataset_split": dataset_split,
        "master_seed": master_seed,
        "rebuild_data_pool": rebuild_data_pool,
        "axes": reports,
        "failures": failures,
        "axis_count": len(axes),
        "validated_axis_count": len(reports),
        "point_count": sum(int(report.get("point_count", 0)) for report in reports),
    }
    write_json_atomic(destination / "preflight.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.axis is not None and args.experiment == "all":
        parser.error("--axis cannot be combined with --experiment all")
    try:
        summary = run_preflight(
            preset=args.preset,
            experiment=args.experiment,
            axis=args.axis,
            dataset_split=args.dataset_split,
            output_dir=args.output_dir,
            master_seed=args.master_seed,
            base_config_path=args.base_config,
            rebuild_data_pool=args.rebuild_data_pool,
        )
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    if getattr(sys.stdout, "isatty", lambda: False)():
        try:
            from rich.console import Console

            console = Console()
            console.print(
                f"preflight status={summary['status']} "
                f"preset={summary['preset']} split={summary['dataset_split']}"
            )
            console.print(build_rich_table(summary))
        except ImportError:
            print(render_preflight_text(summary))
    else:
        print(render_preflight_text(summary))
    return 0 if summary["status"] == "success" else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = (
    "EXPERIMENTS",
    "build_parser",
    "build_rich_table",
    "main",
    "render_preflight_text",
    "run_preflight",
    "validate_axis_report",
)
