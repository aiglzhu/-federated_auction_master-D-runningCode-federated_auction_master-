"""Shared experiment progress, CSV, and plotting utilities."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from math import fsum
from pathlib import Path
from sys import stderr
from threading import Lock
from time import monotonic
from typing import Any, Mapping, Sequence, TextIO

from .metrics import AggregatedAlgorithmResult


@dataclass(frozen=True, slots=True)
class ProgressEvent:
    completed: int
    total: int
    detail: str = ""


class ProgressReporter:
    """Thread-safe Rich progress with a plain-stream fallback."""

    def __init__(
        self,
        total: int,
        *,
        enabled: bool = True,
        stream: TextIO | None = None,
        description: str = "experiment",
        min_interval_s: float = 0.2,
    ) -> None:
        if type(total) is not int or total < 0:
            raise ValueError("progress total must be a non-negative integer")
        if min_interval_s < 0:
            raise ValueError("min_interval_s must be non-negative")
        self.total = total
        self.enabled = bool(enabled)
        self.stream = stream or stderr
        self.description = description
        self.min_interval_s = float(min_interval_s)
        self._completed = 0
        self._last_print = 0.0
        self._lock = Lock()
        self._rich_progress = None
        self._rich_task_id = None

    def __enter__(self) -> ProgressReporter:
        if self.enabled:
            try:
                from rich.progress import (
                    BarColumn,
                    Progress,
                    SpinnerColumn,
                    TaskProgressColumn,
                    TextColumn,
                    TimeRemainingColumn,
                )

                self._rich_progress = Progress(
                    SpinnerColumn(),
                    TextColumn("{task.description}"),
                    BarColumn(),
                    TaskProgressColumn(),
                    TimeRemainingColumn(),
                    auto_refresh=True,
                    refresh_per_second=10,
                    transient=False,
                )
                self._rich_progress.start()
                self._rich_task_id = self._rich_progress.add_task(
                    self.description,
                    total=self.total,
                )
            except (ImportError, RuntimeError, OSError):
                self._rich_progress = None
        return self

    def advance(self, detail: str = "", amount: int = 1) -> ProgressEvent:
        if type(amount) is not int or amount < 0:
            raise ValueError("progress amount must be a non-negative integer")
        with self._lock:
            self._completed = min(self.total, self._completed + amount)
            event = ProgressEvent(self._completed, self.total, detail)
            if not self.enabled:
                return event
            if self._rich_progress is not None and self._rich_task_id is not None:
                self._rich_progress.update(
                    self._rich_task_id,
                    completed=self._completed,
                    description=(
                        f"{self.description}: {detail}"
                        if detail
                        else self.description
                    ),
                )
                return event
            now = monotonic()
            if (
                self._completed == self.total
                or now - self._last_print >= self.min_interval_s
            ):
                self._last_print = now
                self.stream.write(
                    f"[{self.description}] {self._completed}/{self.total}"
                    f"{(' ' + detail) if detail else ''}\n"
                )
                self.stream.flush()
            return event

    @property
    def completed(self) -> int:
        with self._lock:
            return self._completed

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._rich_progress is not None:
            self._rich_progress.stop()
            self._rich_progress = None


def _token(value: object) -> str:
    return (
        str(value)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
        .replace(":", "-")
    )


def _matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        from matplotlib import pyplot as plt

        return plt
    except (ImportError, RuntimeError):
        return None


def write_platform_series_csv(
    result: AggregatedAlgorithmResult,
    output_path: Path,
    *,
    seed: int | None = None,
    master_seed: int | None = None,
) -> Path:
    """Write cumulative platform series and per-platform BPT statistics."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "master_seed",
        "seed",
        "method",
        "platform_id",
        "timestamp_s",
        "step_index",
        "total_profit",
        "local_profit",
        "origin_cross_profit",
        "serving_cross_profit",
        "matched_orders",
        "total_orders",
        "batch_processing_time_s",
        "batch_processing_time_sum_ms",
        "batch_processing_time_mean_ms",
        "batch_processing_time_median_ms",
        "batch_processing_time_p95_ms",
        "batch_processing_time_count",
    )
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for platform_id, samples in result.platform_series.items():
            platform_stats = result.platform_aggregates[platform_id]
            for sample in samples:
                writer.writerow(
                    {
                        "master_seed": master_seed,
                        "seed": seed,
                        "method": result.method,
                        "platform_id": platform_id,
                        **sample.to_dict(),
                        "batch_processing_time_sum_ms": (
                            platform_stats.batch_processing_time_sum_ms
                        ),
                        "batch_processing_time_mean_ms": (
                            platform_stats.batch_processing_time_mean_ms
                        ),
                        "batch_processing_time_median_ms": (
                            platform_stats.batch_processing_time_median_ms
                        ),
                        "batch_processing_time_p95_ms": (
                            platform_stats.batch_processing_time_p95_ms
                        ),
                        "batch_processing_time_count": (
                            platform_stats.batch_processing_time_count
                        ),
                    }
                )
    return output_path


_PROFIT_FIELDS: tuple[tuple[str, str], ...] = (
    ("total_profit", "Total profit"),
    ("local_profit", "Local profit"),
    ("origin_cross_profit", "Origin cross profit"),
    ("serving_cross_profit", "Serving cross profit"),
)
_PROFIT_INTERVAL_STEPS = 6
_PROFIT_INTERVAL_MINUTES = 2


def _clock_label(value: float, _position: float | None = None) -> str:
    """Format a seconds-since-midnight value as a real clock time."""

    total_minutes = (max(0, round(float(value))) // 60) % (24 * 60)
    hours, minutes = divmod(total_minutes, 60)
    return f"{hours:02d}:{minutes:02d}"


def _set_clock_x_axis(axis: Any) -> None:
    from matplotlib.ticker import FuncFormatter

    axis.xaxis.set_major_formatter(FuncFormatter(_clock_label))
    axis.set_xlabel("time (HH:MM)")


def _platform_field_series(
    result: AggregatedAlgorithmResult,
    field: str,
) -> tuple[dict[str, tuple[list[float], list[float]]], list[float], list[float]]:
    """Convert cumulative samples into same-window platform profit curves."""

    if field not in {name for name, _title in _PROFIT_FIELDS}:
        raise ValueError(f"unsupported platform profit field: {field}")

    platform_curves: dict[str, tuple[list[float], list[float]]] = {}
    values_by_window: dict[str, dict[int, tuple[float, float]]] = {}
    for platform_id, samples in result.platform_series.items():
        ordered = sorted(samples, key=lambda sample: sample.step_index)
        if not ordered:
            continue
        endpoints: dict[int, Any] = {}
        for sample in ordered:
            window_index = int(sample.step_index) // _PROFIT_INTERVAL_STEPS
            endpoints[window_index] = sample
        previous_cumulative = 0.0
        window_values: dict[int, tuple[float, float]] = {}
        for window_index, sample in sorted(endpoints.items()):
            cumulative = float(getattr(sample, field))
            window_values[window_index] = (
                float(sample.timestamp_s),
                cumulative - previous_cumulative,
            )
            previous_cumulative = cumulative
        values_by_window[platform_id] = window_values
        platform_curves[platform_id] = (
            [timestamp for timestamp, _value in window_values.values()],
            [value for _timestamp, value in window_values.values()],
        )

    average_timestamps: list[float] = []
    average_values: list[float] = []
    if values_by_window:
        common_windows = set.intersection(
            *(set(values) for values in values_by_window.values())
        )
        for window_index in sorted(common_windows):
            aligned = [
                values[window_index]
                for values in values_by_window.values()
            ]
            average_timestamps.append(aligned[0][0])
            average_values.append(
                fsum(value for _timestamp, value in aligned) / len(aligned)
            )
    return platform_curves, average_timestamps, average_values


def plot_platform_series(
    result: AggregatedAlgorithmResult,
    output_path: Path,
    *,
    field: str = "total_profit",
) -> Path | None:
    """Plot one profit component for all platforms plus their average."""

    plt = _matplotlib()
    if plt is None:
        return None
    title = dict(_PROFIT_FIELDS).get(field)
    if title is None:
        raise ValueError(f"unsupported platform profit field: {field}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    platform_curves, average_timestamps, average_values = _platform_field_series(
        result,
        field,
    )
    figure, axis = plt.subplots(figsize=(10, 5.5))
    for platform_id, (timestamps, values) in platform_curves.items():
        axis.plot(timestamps, values, label=platform_id)
    if average_timestamps:
        axis.plot(
            average_timestamps,
            average_values,
            label="average",
            color="black",
            linestyle="--",
            linewidth=2.2,
            zorder=10,
        )
    axis.set_title(
        f"{result.method}: {title} per {_PROFIT_INTERVAL_MINUTES} min"
    )
    axis.set_ylabel(f"profit per {_PROFIT_INTERVAL_MINUTES} min")
    _set_clock_x_axis(axis)
    axis.grid(True, alpha=0.25)
    handles, _labels = axis.get_legend_handles_labels()
    if handles:
        axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def plot_sweep_comparison(
    point_summaries: Sequence[Any],
    output_path: Path,
    *,
    axis_name: str,
) -> Mapping[str, Path]:
    """Render three independent OP/AR/BPT comparisons for one sweep."""

    if axis_name == "default":
        return {}
    plt = _matplotlib()
    if plt is None:
        return {}
    output_path = Path(output_path)
    output_dir = (
        output_path.parent
        if output_path.suffix.lower() == ".png"
        else output_path
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    method_names = tuple(
        sorted(
            {
                method
                for point in point_summaries
                for method in point.algorithms
            }
        )
    )
    methods: tuple[str, ...] = ()
    available_methods: list[str] = []
    for method in method_names:
        statuses = {
            point.algorithms[method].status_value
            for point in point_summaries
            if method in point.algorithms
        }
        if statuses == {"available"}:
            available_methods.append(method)
        elif "available" in statuses and "unavailable" in statuses:
            raise ValueError(
                f"cannot plot mixed available/unavailable results for {method}"
            )
    methods = tuple(available_methods)
    if not methods:
        return {}
    x_values = [
        index if point.point.axis_value is None else point.point.axis_value
        for index, point in enumerate(point_summaries)
    ]
    metrics = (
        ("overall_profit", "Overall profit (OP)", "overall_profit"),
        ("answer_rate", "Answer rate (AR)", "answer_rate"),
        (
            "batch_processing_time_mean_ms",
            "Batch processing time (mean ms/platform-batch)",
            "batch_processing_time",
        ),
    )
    paths: dict[str, Path] = {}
    for field, title, filename_token in metrics:
        path = output_dir / f"{filename_token}_vs_{_token(axis_name)}.png"
        figure, axis = plt.subplots(figsize=(7, 5))
        for method in methods:
            values = [
                getattr(point.algorithms[method], field)
                for point in point_summaries
            ]
            axis.plot(x_values, values, marker="o", label=method)
        axis.set_title(title)
        axis.set_xlabel(axis_name)
        axis.grid(True, alpha=0.25)
        if methods:
            axis.legend(loc="best")
        figure.tight_layout()
        figure.savefig(path, dpi=150)
        plt.close(figure)
        paths[filename_token] = path
    return paths


def write_algorithm_artifacts(
    result: AggregatedAlgorithmResult,
    output_dir: Path,
    *,
    seed: int | None = None,
    master_seed: int | None = None,
    include_platform_plots: bool = False,
) -> dict[str, str]:
    """Write one algorithm's normalized JSON/CSV and optional profit figures."""

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "metrics.json"
    payload = result.to_dict(include_platform_series=False)
    if seed is not None:
        payload["seed"] = seed
    if master_seed is not None:
        payload["master_seed"] = master_seed
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    if not result.is_available:
        return {"metrics_json": str(json_path)}
    csv_path = write_platform_series_csv(
        result,
        output_dir / "platform_timeseries.csv",
        seed=seed,
        master_seed=master_seed,
    )
    artifacts = {
        "metrics_json": str(json_path),
        "platform_timeseries_csv": str(csv_path),
    }
    if include_platform_plots:
        for field, _title in _PROFIT_FIELDS:
            plot_path = plot_platform_series(
                result,
                output_dir / f"platform_{field}.png",
                field=field,
            )
            if plot_path is not None:
                artifacts[f"platform_{field}_png"] = str(plot_path)
    return artifacts
