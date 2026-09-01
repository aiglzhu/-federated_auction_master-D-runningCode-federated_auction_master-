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
import shutil
import signal
import subprocess
import sys
from typing import Any
from uuid import uuid4

from .canonical_context import _stable_identifier_key
from .canonical_validation import validate_axis_report
from .data_profiles import get_formal_data_profile
from .process_progress import (
    process_creation_identity,
    read_json,
    write_json_atomic,
)
from .specs import (
    DEFAULT_COMPARISON_AXIS,
    SWEEP_AXES,
    ExperimentPoint,
    ExperimentPointSpec,
    WINDOW_ALL_WORKLOAD,
    build_sweep_points,
    experiments_for_preset,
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
        choices=(
            "small",
            "formal_cd",
            "formal_cainiao",
            "formal",
        ),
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


def _resolve_axes(
    experiment: str,
    axis: str | None,
    *,
    preset: str = "small",
) -> tuple[str, ...]:
    supported = experiments_for_preset(preset)
    if experiment == "all":
        if axis is not None:
            raise ValueError("--axis cannot be combined with --experiment all")
        return supported
    selected = experiment if axis is None else axis
    if selected not in supported:
        raise ValueError(
            f"unknown experiment {selected!r} for preset {preset!r}; "
            f"choose from {supported}"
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
    points: Sequence[ExperimentPoint | ExperimentPointSpec],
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
    worker_tmp = paths["cache_root"] / f"tmp-{uuid4().hex}"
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
        "parent_process_start_ticks": process_creation_identity(os.getpid()),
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
    except BaseException:
        if process is not None:
            try:
                if os.name == "nt":
                    process.terminate()
                else:
                    os.killpg(process.pid, signal.SIGTERM)
            except (OSError, AttributeError):
                pass
            try:
                process.wait(timeout=1.0)
            except (subprocess.TimeoutExpired, OSError):
                try:
                    if os.name == "nt":
                        process.kill()
                    else:
                        os.killpg(process.pid, signal.SIGKILL)
                except (OSError, AttributeError):
                    pass
                try:
                    process.wait(timeout=1.0)
                except (subprocess.TimeoutExpired, OSError):
                    pass
        raise
    finally:
        stdout_handle.close()
        stderr_handle.close()
        shutil.rmtree(worker_tmp, ignore_errors=True)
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


def _prefix_summary(report: Mapping[str, Any]) -> str:
    entries = report.get("point_prefix_counts")
    if report.get("workload_policy") == WINDOW_ALL_WORKLOAD:
        entries = report.get("resolved_points", entries)
    if not isinstance(entries, list):
        return "-"
    return ", ".join(
        f"{item.get('point_id', '?')}:"
        f"{'actual' if report.get('workload_policy') == WINDOW_ALL_WORKLOAD else 'task'}="
        f"{item.get('pickup_total', '?')}+{item.get('dropoff_total', '?')}"
        f",EV={item.get('ev_total', '?')}"
        for item in entries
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

    window_all = summary.get("workload_policy") == WINDOW_ALL_WORKLOAD or any(
        isinstance(report, Mapping)
        and report.get("workload_policy") == WINDOW_ALL_WORKLOAD
        for report in summary.get("axes", ())
    )
    task_column = "task/EV totals" if window_all else "task/EV prefixes"
    lines = [
        "preflight "
        f"status={summary.get('status', 'unknown')} "
        f"preset={summary.get('preset', '?')} "
        f"split={summary.get('dataset_split', '?')} "
        f"master_seed={summary.get('master_seed', '?')}",
        "axis | split | status | cache | platform/type required/available | "
        "fingerprints (context/road/region-station) | station max snap (m) | "
        f"{task_column} | artifacts",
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
    window_all = summary.get("workload_policy") == WINDOW_ALL_WORKLOAD or any(
        isinstance(report, Mapping)
        and report.get("workload_policy") == WINDOW_ALL_WORKLOAD
        for report in summary.get("axes", ())
    )
    task_column = "task/EV totals" if window_all else "task/EV prefixes"
    for column in (
        "axis",
        "split",
        "status",
        "cache",
        "platform/type required/available",
        "fingerprints (context/road/region-station)",
        "station max snap (m)",
        task_column,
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
    axes = _resolve_axes(experiment, axis, preset=canonical_preset)
    if dataset_split not in {"train", "validation", "test"}:
        raise ValueError("dataset_split must be train, validation, or test")
    if canonical_preset in {"formal_cd", "formal_cainiao"}:
        profile = get_formal_data_profile(canonical_preset)
        if dataset_split != profile.allowed_split.value:
            raise ValueError(
                "formal data profiles only support "
                f"--dataset-split {profile.allowed_split.value}"
            )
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
            resolved_points = manifest.get("resolved_points")
            report["points"] = (
                list(resolved_points)
                if isinstance(resolved_points, list)
                else [point.to_dict() for point in points]
            )
            report["requested_points"] = [point.to_dict() for point in points]
            report["workload_policy"] = manifest.get(
                "workload_policy",
                get_preset(canonical_preset).workload_policy,
            )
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
        "workload_policy": get_preset(canonical_preset).workload_policy,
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
