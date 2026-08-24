"""Shared experiment progress, CSV, and plotting utilities."""

from __future__ import annotations

import csv
import json
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import fsum, isfinite
from pathlib import Path
from sys import stderr
from threading import Lock
from time import monotonic
from types import MappingProxyType
from typing import Any, TextIO

from .metrics import AggregatedAlgorithmResult


_MAX_BATCH_EVENTS = 512


@dataclass(frozen=True, slots=True)
class ProgressEvent:
    completed: int
    total: int
    detail: str = ""
    batch: BatchProgressEvent | None = None


@dataclass(frozen=True, slots=True)
class BatchProgressEvent:
    """Structured snapshot emitted once after each simulation Batch."""

    simulated_time_s: float
    batch_number: int
    max_batches: int
    percentage: float
    matched: int
    expired: int
    total: int
    local_waiting: int
    cross_pool: int
    cumulative_failed_cross_attempts: int
    op: float
    ar: float
    bpt_by_platform: Mapping[str, float]
    wall_runtime_s: float
    point_id: str | None = None
    method: str | None = None

    def __post_init__(self) -> None:
        if not isfinite(float(self.simulated_time_s)):
            raise ValueError("simulated_time_s must be finite")
        if type(self.batch_number) is not int or self.batch_number <= 0:
            raise ValueError("batch_number must be positive")
        if type(self.max_batches) is not int or self.max_batches <= 0:
            raise ValueError("max_batches must be positive")
        if not isfinite(float(self.percentage)):
            raise ValueError("percentage must be finite")
        if not 0.0 <= float(self.percentage) <= 100.0:
            raise ValueError("percentage must be between 0 and 100")
        for name in (
            "matched",
            "expired",
            "total",
            "local_waiting",
            "cross_pool",
            "cumulative_failed_cross_attempts",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.matched + self.expired > self.total:
            raise ValueError("matched plus expired cannot exceed total")
        for name in ("op", "ar", "wall_runtime_s"):
            value = float(getattr(self, name))
            if not isfinite(value):
                raise ValueError(f"{name} must be finite")
            if name != "op" and value < 0:
                raise ValueError(f"{name} must be non-negative")
        if not 0.0 <= float(self.ar) <= 1.0:
            raise ValueError("ar must be between 0 and 1")
        values = {
            str(platform_id): float(value)
            for platform_id, value in dict(self.bpt_by_platform).items()
        }
        if any(not isfinite(value) or value < 0 for value in values.values()):
            raise ValueError("bpt values must be finite and non-negative")
        object.__setattr__(self, "bpt_by_platform", MappingProxyType(values))

    @property
    def bpt(self) -> Mapping[str, float]:
        return self.bpt_by_platform

    @property
    def failed_cross_attempts(self) -> int:
        return self.cumulative_failed_cross_attempts

    def to_dict(self) -> dict[str, Any]:
        return {
            "simulated_time_s": float(self.simulated_time_s),
            "batch_number": self.batch_number,
            "max_batches": self.max_batches,
            "percentage": float(self.percentage),
            "matched": self.matched,
            "expired": self.expired,
            "total": self.total,
            "local_waiting": self.local_waiting,
            "cross_pool": self.cross_pool,
            "cumulative_failed_cross_attempts": (
                self.cumulative_failed_cross_attempts
            ),
            "OP": float(self.op),
            "AR": float(self.ar),
            "BPT": dict(self.bpt_by_platform),
            "op": float(self.op),
            "ar": float(self.ar),
            "bpt_by_platform": dict(self.bpt_by_platform),
            "wall_runtime_s": float(self.wall_runtime_s),
            "point_id": self.point_id,
            "method": self.method,
        }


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
        self._rich_live = None
        self._batch_events: deque[BatchProgressEvent] = deque(
            maxlen=_MAX_BATCH_EVENTS
        )
        self._latest_batches: dict[tuple[str, str], BatchProgressEvent] = {}

    @property
    def batch_events(self) -> tuple[BatchProgressEvent, ...]:
        with self._lock:
            return tuple(self._batch_events)

    def __enter__(self) -> ProgressReporter:
        if self.enabled:
            try:
                from rich.live import Live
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
                self._rich_task_id = self._rich_progress.add_task(
                    self.description,
                    total=self.total,
                )
                self._rich_live = Live(
                    self._render_live(),
                    refresh_per_second=10,
                    auto_refresh=True,
                    transient=False,
                )
                self._rich_live.start()
            except (ImportError, RuntimeError, OSError):
                self._rich_progress = None
                self._rich_live = None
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
                if self._rich_live is not None:
                    self._rich_live.update(self._render_live())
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

    def emit_batch(self, event: BatchProgressEvent) -> ProgressEvent:
        """Record/render a Batch snapshot without advancing suite completion."""

        if not isinstance(event, BatchProgressEvent):
            raise TypeError("batch progress requires BatchProgressEvent")
        with self._lock:
            self._batch_events.append(event)
            key = (event.point_id or "", event.method or "")
            self._latest_batches[key] = event
            if self.enabled and self._rich_live is not None:
                self._rich_live.update(self._render_live())
                return ProgressEvent(self._completed, self.total, batch=event)
            if self.enabled and self._rich_progress is None:
                now = monotonic()
                if now - self._last_print >= self.min_interval_s:
                    self._last_print = now
                    self.stream.write(
                        f"[{self.description}] "
                        f"{event.point_id or '-'} / {event.method or '-'} "
                        f"batch {event.batch_number}/{event.max_batches} "
                        f"{event.percentage:.1f}% "
                        f"matched+expired={event.matched}+{event.expired}/"
                        f"{event.total}\n"
                    )
                    self.stream.flush()
            return ProgressEvent(self._completed, self.total, batch=event)

    @property
    def completed(self) -> int:
        with self._lock:
            return self._completed

    def _render_live(self):
        from rich.console import Group
        from rich.panel import Panel
        from rich.table import Table

        table = Table.grid(expand=True)
        table.add_column(style="cyan", no_wrap=True)
        table.add_column(justify="right", overflow="fold")
        table.add_row("overall", f"{self._completed}/{self.total}")
        latest = next(reversed(self._latest_batches.values()), None)
        if latest is not None:
            table.add_row(
                "run",
                f"{latest.point_id or '-'} / {latest.method or '-'}",
            )
            table.add_row(
                "batch",
                f"{latest.batch_number}/{latest.max_batches} "
                f"({latest.percentage:.1f}%)",
            )
            table.add_row(
                "pickups",
                f"{latest.matched}+{latest.expired}/{latest.total} "
                f"waiting={latest.local_waiting} cross={latest.cross_pool}",
            )
            table.add_row(
                "metrics",
                f"OP={latest.op:.3f} AR={latest.ar:.3f} "
                f"BPT={_format_bpt(latest.bpt_by_platform)}",
            )
            table.add_row(
                "runtime",
                f"sim={latest.simulated_time_s:.0f}s "
                f"wall={latest.wall_runtime_s:.2f}s "
                f"failed={latest.cumulative_failed_cross_attempts}",
            )
        return Panel(
            Group(self._rich_progress, Panel(table, title="latest Batch")),
            title=self.description,
        )

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._rich_live is not None:
            self._rich_live.stop()
            self._rich_live = None
        self._rich_progress = None


def _format_bpt(bpt_by_platform: Mapping[str, float]) -> str:
    """Render per-platform BPT in stable, compact milliseconds."""

    values = tuple(
        (str(platform_id), float(seconds) * 1000.0)
        for platform_id, seconds in sorted(
            bpt_by_platform.items(),
            key=lambda item: str(item[0]),
        )
    )
    if not values:
        return "-"
    details = ", ".join(
        f"{platform_id}={milliseconds:.1f}ms"
        for platform_id, milliseconds in values
    )
    mean = fsum(milliseconds for _, milliseconds in values) / len(values)
    return f"{details} (mean={mean:.1f}ms)"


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


def _display_curve(
    x_values: Sequence[float],
    y_values: Sequence[float],
) -> tuple[list[float], list[float]]:
    """Return a display-only shape-preserving interpolation when possible.

    The input lists are the raw values used by the plot and are never mutated.
    PCHIP is intentionally optional: missing SciPy, duplicate/non-ordered x
    values, or fewer than three distinct points all fall back to the raw line.
    """

    x = [float(value) for value in x_values]
    y = [float(value) for value in y_values]
    if len(x) < 3 or len(x) != len(y):
        return x, y
    if any(not isfinite(value) for value in (*x, *y)):
        return x, y
    if any(right <= left for left, right in zip(x, x[1:])):
        return x, y
    if len(set(x)) < 3:
        return x, y
    try:
        from scipy.interpolate import PchipInterpolator
    except (ImportError, RuntimeError, ValueError):
        return x, y
    try:
        sample_count = max(100, len(x) * 20)
        step = (x[-1] - x[0]) / (sample_count - 1)
        dense_x = [x[0] + index * step for index in range(sample_count)]
        dense_x[0] = x[0]
        dense_x[-1] = x[-1]
        interpolator = PchipInterpolator(x, y)
        dense_y = [float(value) for value in interpolator(dense_x)]
    except (ImportError, RuntimeError, ValueError, TypeError):
        return x, y
    # Make endpoint preservation exact even if the backend rounds its result.
    dense_y[0] = y[0]
    dense_y[-1] = y[-1]
    return dense_x, dense_y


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
        raw_line = axis.plot(
            timestamps,
            values,
            label=platform_id,
            marker="o",
            linewidth=1.0,
            alpha=0.35,
        )[0]
        display_timestamps, display_values = _display_curve(timestamps, values)
        axis.plot(
            display_timestamps,
            display_values,
            label=platform_id,
            color=raw_line.get_color(),
            linewidth=2.0,
            alpha=0.95,
        )
    if average_timestamps:
        average_raw = axis.plot(
            average_timestamps,
            average_values,
            label="average",
            color="black",
            marker="o",
            linestyle="--",
            linewidth=1.0,
            alpha=0.35,
            zorder=10,
        )[0]
        display_timestamps, display_values = _display_curve(
            average_timestamps,
            average_values,
        )
        axis.plot(
            display_timestamps,
            display_values,
            label="average",
            color=average_raw.get_color(),
            linestyle="--",
            linewidth=2.2,
            alpha=0.95,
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
        labels = axis.get_legend_handles_labels()[1]
        unique = {
            label: handle
            for handle, label in zip(handles, labels)
            if label not in {"_nolegend_"}
        }
        axis.legend(unique.values(), unique.keys(), loc="best")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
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
        # A method with any unavailable point is omitted from numeric curves;
        # its status/reason remains available in summary and CSV artifacts.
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
            raw_line = axis.plot(
                x_values,
                values,
                marker="o",
                linewidth=1.0,
                alpha=0.35,
                label=method,
            )[0]
            display_x, display_values = _display_curve(x_values, values)
            axis.plot(
                display_x,
                display_values,
                color=raw_line.get_color(),
                linewidth=2.0,
                alpha=0.95,
                label=f"_{method} PCHIP",
            )
            interval_values = []
            for point in point_summaries:
                interval = point.algorithms[method].metadata.get(
                    "confidence_intervals",
                    {},
                )
                interval_values.append(interval.get(field, {}))
            if (
                len(interval_values) == len(point_summaries)
                and len(point_summaries) >= 2
                and all(
                    isinstance(interval, Mapping)
                    and interval.get("n", 0) >= 2
                    and "lower" in interval
                    and "upper" in interval
                    for interval in interval_values
                )
            ):
                axis.fill_between(
                    x_values,
                    [float(interval["lower"]) for interval in interval_values],
                    [float(interval["upper"]) for interval in interval_values],
                    color=raw_line.get_color(),
                    alpha=0.16,
                    linewidth=0,
                    label=f"_{method} 95% CI",
                )
        axis.set_title(title)
        axis.set_xlabel(axis_name)
        axis.grid(True, alpha=0.25)
        if methods:
            axis.legend(loc="best")
        figure.tight_layout()
        figure.savefig(path, dpi=180)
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
