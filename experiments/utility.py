"""Shared experiment progress, CSV, and plotting utilities."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from sys import stderr
from threading import Lock
from time import monotonic
from typing import Any, Sequence, TextIO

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


def plot_platform_series(
    result: AggregatedAlgorithmResult,
    output_path: Path,
) -> Path | None:
    """Plot one algorithm/point's cumulative platform profit components."""

    plt = _matplotlib()
    if plt is None:
        return None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False)
    fields = (
        ("total_profit", "Total profit"),
        ("local_profit", "Local profit"),
        ("origin_cross_profit", "Origin cross profit"),
        ("serving_cross_profit", "Serving cross profit"),
    )
    for axis, (field, title) in zip(axes.flat, fields):
        for platform_id, samples in result.platform_series.items():
            if not samples:
                continue
            axis.plot(
                [sample.timestamp_s for sample in samples],
                [getattr(sample, field) for sample in samples],
                label=platform_id,
            )
        axis.set_title(title)
        axis.set_xlabel("time (s)")
        axis.grid(True, alpha=0.25)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        figure.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.94),
            ncol=min(6, len(labels)),
            frameon=False,
        )
    figure.suptitle(f"{result.method}: cumulative platform profit", y=0.99)
    figure.tight_layout(rect=(0, 0, 1, 0.84))
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def plot_sweep_comparison(
    point_summaries: Sequence[Any],
    output_path: Path,
    *,
    axis_name: str,
) -> Path | None:
    """Render the OP/AR/BPT comparison for one flow."""

    plt = _matplotlib()
    if plt is None:
        return None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    methods = tuple(
        sorted(
            {
                method
                for point in point_summaries
                for method in point.algorithms
            }
        )
    )
    x_values = [
        index if point.point.axis_value is None else point.point.axis_value
        for index, point in enumerate(point_summaries)
    ]
    metrics = (
        ("overall_profit", "Overall profit (OP)"),
        ("answer_rate", "Answer rate (AR)"),
        (
            "batch_processing_time_mean_ms",
            "Batch processing time (mean ms/platform-batch)",
        ),
    )
    for axis, (field, title) in zip(axes, metrics):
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
        axes[0].legend(loc="best")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def write_algorithm_artifacts(
    result: AggregatedAlgorithmResult,
    output_dir: Path,
    *,
    seed: int | None = None,
    master_seed: int | None = None,
) -> dict[str, str]:
    """Write one algorithm's normalized JSON, CSV, and component figure."""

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
    csv_path = write_platform_series_csv(
        result,
        output_dir / "platform_timeseries.csv",
        seed=seed,
        master_seed=master_seed,
    )
    plot_path = plot_platform_series(
        result,
        output_dir / "platform_profit_composition.png",
    )
    artifacts = {
        "metrics_json": str(json_path),
        "platform_timeseries_csv": str(csv_path),
    }
    if plot_path is not None:
        artifacts["platform_profit_composition_png"] = str(plot_path)
    return artifacts
