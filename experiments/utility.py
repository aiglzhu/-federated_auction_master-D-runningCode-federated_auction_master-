"""Shared experiment progress, CSV, and plotting utilities."""

from __future__ import annotations

import csv
import json
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import exp, fsum, isfinite
from pathlib import Path
from sys import stderr
from threading import Lock
from time import monotonic
from types import MappingProxyType
from typing import Any, TextIO

from arguments import PROFIT_INTERVAL_S, SIMULATION_STEP_SIZE_S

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


def _progress_number(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if isfinite(number) else default


def _progress_int(value: object, default: int = 0) -> int:
    if type(value) is int:
        return max(0, value)
    try:
        number = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return max(0, number)


def _progress_mapping(value: object) -> Mapping[str, float]:
    if not isinstance(value, Mapping):
        return {}
    return {
        str(key): _progress_number(item)
        for key, item in value.items()
        if str(key)
    }


def _progress_point_sort_key(item: tuple[str, Mapping[str, Any]]) -> tuple[int, float, str]:
    point_id, record = item
    point = record.get("point")
    point_mapping = point if isinstance(point, Mapping) else record
    axis_value = point_mapping.get("axis_value")
    if axis_value is None:
        return (0, 0.0, point_id)
    try:
        return (1, float(axis_value), point_id)
    except (TypeError, ValueError):
        return (2, 0.0, point_id)


def _normalize_process_point(
    point_id: str,
    record: Mapping[str, Any],
    *,
    now_s: float | None,
) -> dict[str, Any]:
    """Normalize one parent process record for rendering and aggregation."""

    progress_value = record.get("progress")
    progress = progress_value if isinstance(progress_value, Mapping) else record
    point_value = record.get("point")
    point = point_value if isinstance(point_value, Mapping) else {}
    state = str(record.get("state", progress.get("state", "pending")))
    pid = record.get("pid", progress.get("pid"))
    if type(pid) is not int:
        pid = None
    algorithm = progress.get(
        "algorithm",
        progress.get("current_algorithm", record.get("algorithm", "-")),
    )
    algorithm = "-" if algorithm in {None, ""} else str(algorithm)
    completed_value = progress.get("completed_algorithms", 0)
    if isinstance(completed_value, (list, tuple)):
        completed_algorithms = len(completed_value)
    else:
        completed_algorithms = _progress_int(completed_value)
    total_algorithms = _progress_int(
        progress.get("total_algorithms", record.get("total_algorithms", 0))
    )
    if total_algorithms == 0 and algorithm != "-":
        total_algorithms = 1
    batch_number = _progress_int(progress.get("batch_number", 0))
    max_batches = _progress_int(progress.get("max_batches", 0))
    percentage = min(
        100.0,
        max(0.0, _progress_number(progress.get("percentage", 0.0))),
    )
    matched = _progress_int(progress.get("matched", progress.get("assigned", 0)))
    expired = _progress_int(progress.get("expired", 0))
    total = _progress_int(progress.get("total", progress.get("total_orders", 0)))
    cross_pool = _progress_int(progress.get("cross_pool", 0))
    op = _progress_number(progress.get("op", progress.get("OP", 0.0)))
    ar = min(
        1.0,
        max(0.0, _progress_number(progress.get("ar", progress.get("AR", 0.0)))),
    )
    bpt = _progress_mapping(
        progress.get("bpt_by_platform", progress.get("BPT", progress.get("bpt", {})))
    )
    elapsed = _progress_number(record.get("elapsed_s"), default=-1.0)
    if elapsed < 0.0:
        elapsed = _progress_number(progress.get("wall_runtime_s"), default=0.0)
    if elapsed <= 0.0 and now_s is not None:
        started = _progress_number(record.get("started_at_epoch_s"), default=0.0)
        if started > 0.0:
            elapsed = max(0.0, float(now_s) - started)
    terminal_success = state in {"succeeded", "success", "finished", "completed"}
    if record.get("returncode") == 0:
        terminal_success = True
    if terminal_success:
        completed_algorithms = max(completed_algorithms, total_algorithms)
        percentage = 100.0 if total_algorithms else percentage
    fractional = 0.0
    if total_algorithms:
        fractional = min(
            float(total_algorithms),
            max(0.0, float(completed_algorithms) + percentage / 100.0),
        )
        # A terminal snapshot with a completed algorithm has no extra active
        # fraction.  Failed points retain only the algorithms they completed.
        if terminal_success:
            fractional = float(total_algorithms)
    else:
        fractional = float(completed_algorithms)
    return {
        "point_id": point_id,
        "point": dict(point),
        "axis_name": point.get("axis_name", record.get("axis_name", "-")),
        "axis_value": point.get("axis_value", record.get("axis_value")),
        "pid": pid,
        "state": state,
        "algorithm": algorithm,
        "completed_algorithms": completed_algorithms,
        "total_algorithms": total_algorithms,
        "batch_number": batch_number,
        "max_batches": max_batches,
        "percentage": percentage,
        "matched": matched,
        "expired": expired,
        "total": total,
        "cross_pool": cross_pool,
        "op": op,
        "ar": ar,
        "bpt_by_platform": dict(sorted(bpt.items())),
        "elapsed_s": elapsed,
        "algorithm_units": fractional,
        "terminal_success": terminal_success,
        "returncode": record.get("returncode"),
        "error": record.get("error"),
    }


def aggregate_process_progress(
    snapshots: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
    *,
    now_s: float | None = None,
) -> dict[str, Any]:
    """Normalize out-of-order point snapshots into one deterministic view.

    The scheduler supplies records keyed by point ID, while small adapters may
    pass a sequence containing ``point_id`` fields.  Rendering and aggregate
    counters are derived from the latest record for each point, never from
    filesystem or completion order.
    """

    if isinstance(snapshots, Mapping):
        records = {
            str(point_id): value
            for point_id, value in snapshots.items()
            if isinstance(value, Mapping)
        }
    else:
        records = {}
        for index, value in enumerate(snapshots):
            if not isinstance(value, Mapping):
                continue
            point_id = value.get("point_id", f"point-{index}")
            records[str(point_id)] = value
    normalized = {
        point_id: _normalize_process_point(point_id, record, now_s=now_s)
        for point_id, record in sorted(
            records.items(),
            key=_progress_point_sort_key,
        )
    }
    completed_points = sum(
        1 for point in normalized.values() if point["terminal_success"]
    )
    total_units = sum(
        float(point["total_algorithms"])
        for point in normalized.values()
    )
    completed_units = sum(
        min(float(point["algorithm_units"]), float(point["total_algorithms"]))
        if point["total_algorithms"]
        else float(point["algorithm_units"])
        for point in normalized.values()
    )
    return {
        "points": normalized,
        "completed_points": completed_points,
        "total_points": len(normalized),
        "completed_algorithm_units": completed_units,
        "total_algorithm_units": total_units,
    }


def build_process_progress_rows(
    snapshots: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
    *,
    now_s: float | None = None,
) -> tuple[Mapping[str, Any], ...]:
    """Return stable point rows for table renderers."""

    return tuple(
        aggregate_process_progress(snapshots, now_s=now_s)["points"].values()
    )


def render_process_progress_text(snapshot: Mapping[str, Any]) -> str:
    """Render a concise non-TTY process table without terminal control codes."""

    lines = [
        (
            f"points={snapshot.get('completed_points', 0)}"
            f"/{snapshot.get('total_points', 0)} "
            f"algorithms={float(snapshot.get('completed_algorithm_units', 0.0)):.2f}"
            f"/{float(snapshot.get('total_algorithm_units', 0.0)):.0f}"
        )
    ]
    for point in snapshot.get("points", {}).values():
        batch = (
            f"{point['batch_number']}/{point['max_batches']}"
            if point["max_batches"]
            else "-"
        )
        lines.append(
            f"axis={point.get('axis_name', '-')} | point={point['point_id']} "
            f"| pid={point['pid'] or '-'} "
            f"| state={point['state']} | algorithm={point['algorithm']} "
            f"| batch={batch} ({point['percentage']:.1f}%) "
            f"| matched/expired/total={point['matched']}/"
            f"{point['expired']}/{point['total']} "
            f"| cross={point['cross_pool']} | OP={point['op']:.3f} "
            f"| AR={point['ar']:.3f} | BPT={_format_bpt(point['bpt_by_platform'])} "
            f"| elapsed={point['elapsed_s']:.2f}s"
        )
    return "\n".join(lines)


def build_process_progress_panel(
    snapshot: Mapping[str, Any],
    *,
    title: str = "experiment points",
):
    """Build the parent-owned Rich panel for normalized process progress."""

    from rich.console import Group
    from rich.panel import Panel
    from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn
    from rich.table import Table

    table = Table(show_header=True, header_style="bold cyan", expand=True)
    for name in (
        "axis",
        "point",
        "pid",
        "state",
        "algorithm",
        "batch",
        "matched/expired/total",
        "cross pool",
        "OP",
        "AR",
        "BPT",
        "elapsed",
    ):
        table.add_column(name, no_wrap=name not in {"BPT"})
    for point in snapshot.get("points", {}).values():
        batch = (
            f"{point['batch_number']}/{point['max_batches']} "
            f"({point['percentage']:.1f}%)"
            if point["max_batches"]
            else "-"
        )
        table.add_row(
            str(point.get("axis_name", "-")),
            str(point["point_id"]),
            "-" if point["pid"] is None else str(point["pid"]),
            str(point["state"]),
            str(point["algorithm"]),
            batch,
            f"{point['matched']}/{point['expired']}/{point['total']}",
            str(point["cross_pool"]),
            f"{point['op']:.3f}",
            f"{point['ar']:.3f}",
            _format_bpt(point["bpt_by_platform"]),
            f"{point['elapsed_s']:.2f}s",
        )
    overall = Progress(
        TextColumn("[bold]overall"),
        BarColumn(),
        TaskProgressColumn(),
        expand=True,
    )
    task = overall.add_task(
        "overall",
        total=max(1.0, float(snapshot.get("total_algorithm_units", 0.0))),
        completed=float(snapshot.get("completed_algorithm_units", 0.0)),
    )
    del task
    header = (
        f"points {snapshot.get('completed_points', 0)}"
        f"/{snapshot.get('total_points', 0)}"
    )
    return Panel(Group(header, table, overall), title=title)


class ProcessProgressReporter:
    """Parent-only Rich Live reporter with a readable non-TTY fallback."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        stream: TextIO | None = None,
        description: str = "experiments",
        min_interval_s: float = 0.2,
        clock: Any = monotonic,
    ) -> None:
        if min_interval_s < 0 or not isfinite(float(min_interval_s)):
            raise ValueError("min_interval_s must be finite and non-negative")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self.enabled = bool(enabled)
        self.stream = stream or stderr
        self.description = description
        self.min_interval_s = float(min_interval_s)
        self.clock = clock
        self._last_print = -float("inf")
        self._last_snapshot: dict[str, Any] | None = None
        self._live = None
        self._console = None
        self.latest: dict[str, Any] | None = None

    @property
    def live_enabled(self) -> bool:
        return self._live is not None

    def __enter__(self) -> ProcessProgressReporter:
        if not self.enabled:
            return self
        is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        if not is_tty:
            return self
        try:
            from rich.console import Console
            from rich.live import Live

            self._console = Console(file=self.stream)
            self._live = Live(
                build_process_progress_panel(
                    aggregate_process_progress({}),
                    title=self.description,
                ),
                console=self._console,
                refresh_per_second=10,
                auto_refresh=False,
                transient=False,
            )
            self._live.start()
        except (ImportError, OSError, RuntimeError):
            self._live = None
            self._console = None
        return self

    def update(
        self,
        snapshots: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
        *,
        now_s: float | None = None,
    ) -> dict[str, Any]:
        normalized = aggregate_process_progress(snapshots, now_s=now_s)
        self.latest = normalized
        if not self.enabled:
            return normalized
        if self._live is not None:
            self._live.update(
                build_process_progress_panel(normalized, title=self.description),
                refresh=True,
            )
            return normalized
        now = float(self.clock())
        changed = normalized != self._last_snapshot
        if changed and now - self._last_print >= self.min_interval_s:
            self.stream.write(render_process_progress_text(normalized) + "\n")
            self.stream.flush()
            self._last_print = now
            self._last_snapshot = normalized
        return normalized

    def __exit__(self, *_args: object) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None
            self._console = None


# A few descriptive aliases keep adapters independent of the renderer class
# name while all paths continue to use the same normalized progress contract.
render_process_progress = render_process_progress_text
build_process_progress_renderable = build_process_progress_panel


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
        "matched_success_fare",
        "op",
        "ar",
        "bpt",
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


_PLATFORM_METRICS_FIELDS = (
    "master_seed",
    "seed",
    "method",
    "platform_id",
    "op",
    "ar",
    "bpt",
    "matched_orders",
    "total_orders",
    "matched_success_fare",
    "batch_processing_time_s",
    "batch_processing_time_sum_ms",
    "batch_processing_time_mean_ms",
    "batch_processing_time_median_ms",
    "batch_processing_time_p95_ms",
    "batch_processing_time_count",
)


def write_platform_metrics_csv(
    result: AggregatedAlgorithmResult,
    output_path: Path,
    *,
    seed: int | None = None,
    master_seed: int | None = None,
) -> Path:
    """Write final OP/AR/BPT/fare for every platform and their mean row."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for platform_id in sorted(result.platform_aggregates):
        aggregate = result.platform_aggregates[platform_id]
        samples = result.platform_series.get(platform_id, ())
        final = samples[-1] if samples else None
        matched_orders = (
            aggregate.matched_orders
            if final is None or final.matched_orders is None
            else final.matched_orders
        )
        total_orders = (
            aggregate.total_orders
            if final is None or final.total_orders is None
            else final.total_orders
        )
        matched_success_fare = (
            aggregate.matched_success_fare
            if final is None
            else final.matched_success_fare
        )
        rows.append(
            {
                "platform_id": str(platform_id),
                "op": aggregate.op,
                "ar": (
                    aggregate.ar
                    if final is None
                    else final.ar
                ),
                "bpt": aggregate.bpt,
                "matched_orders": matched_orders,
                "total_orders": total_orders,
                "matched_success_fare": matched_success_fare,
                "batch_processing_time_s": aggregate.batch_processing_time_s,
                "batch_processing_time_sum_ms": (
                    aggregate.batch_processing_time_sum_ms
                ),
                "batch_processing_time_mean_ms": (
                    aggregate.batch_processing_time_mean_ms
                ),
                "batch_processing_time_median_ms": (
                    aggregate.batch_processing_time_median_ms
                ),
                "batch_processing_time_p95_ms": (
                    aggregate.batch_processing_time_p95_ms
                ),
                "batch_processing_time_count": aggregate.batch_processing_time_count,
            }
        )

    if rows:
        def mean(name: str) -> float:
            return fsum(float(row[name]) for row in rows) / len(rows)

        rows.append(
            {
                "platform_id": "AVG",
                "op": mean("op"),
                "ar": mean("ar"),
                "bpt": mean("bpt"),
                "matched_orders": mean("matched_orders"),
                "total_orders": mean("total_orders"),
                "matched_success_fare": mean("matched_success_fare"),
                "batch_processing_time_s": mean("batch_processing_time_s"),
                "batch_processing_time_sum_ms": mean(
                    "batch_processing_time_sum_ms"
                ),
                "batch_processing_time_mean_ms": mean(
                    "batch_processing_time_mean_ms"
                ),
                "batch_processing_time_median_ms": mean(
                    "batch_processing_time_median_ms"
                ),
                "batch_processing_time_p95_ms": mean(
                    "batch_processing_time_p95_ms"
                ),
                "batch_processing_time_count": mean(
                    "batch_processing_time_count"
                ),
            }
        )

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_PLATFORM_METRICS_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "master_seed": master_seed,
                    "seed": seed,
                    "method": result.method,
                    **row,
                }
            )
    return output_path


_PROFIT_FIELDS: tuple[tuple[str, str], ...] = (
    ("total_profit", "Total profit"),
    ("local_profit", "Local profit"),
    ("origin_cross_profit", "Origin cross profit"),
    ("serving_cross_profit", "Serving cross profit"),
    ("origin_op", "Origin OP (excluding serving profit)"),
)
_RATE_FIELDS: tuple[tuple[str, str], ...] = (
    ("local_profit_rate", "Local profit rate"),
    ("origin_cross_profit_rate", "Origin cross-profit rate"),
    ("serving_cross_profit_rate", "Serving cross-profit rate"),
)
_PROFIT_TIMESERIES_FIELDS = (
    "master_seed",
    "seed",
    "method",
    "platform_id",
    "interval_index",
    "interval_start_s",
    "interval_end_s",
    "local_profit",
    "origin_cross_profit",
    "serving_cross_profit",
    "matched_success_fare",
    "profit_upper_bound",
    "op",
    "avg_op",
    "origin_op",
    "local_profit_rate",
    "origin_cross_profit_rate",
    "serving_cross_profit_rate",
)


if PROFIT_INTERVAL_S <= 0 or SIMULATION_STEP_SIZE_S <= 0:
    raise ValueError("profit interval and simulation step must be positive")
if PROFIT_INTERVAL_S % SIMULATION_STEP_SIZE_S:
    raise ValueError("profit interval must be divisible by simulation step")


def _safe_profit_rate(profit: float, op: float) -> float:
    return 0.0 if op == 0.0 else profit / op


def _profit_interval_config(interval_s: int | None) -> tuple[int, int, int]:
    resolved = PROFIT_INTERVAL_S if interval_s is None else interval_s
    if type(resolved) is not int or resolved <= 0:
        raise ValueError("profit interval must be a positive integer")
    if resolved % SIMULATION_STEP_SIZE_S:
        raise ValueError("profit interval must be divisible by simulation step")
    return resolved, resolved // SIMULATION_STEP_SIZE_S, resolved // 60


def _interval_profit_rows(
    result: AggregatedAlgorithmResult,
    *,
    interval_s: int | None = None,
) -> dict[str, tuple[dict[str, Any], ...]]:
    """Project cumulative samples into fixed-width profit intervals."""

    resolved_interval_s, interval_steps, _ = _profit_interval_config(interval_s)
    platform_rows: dict[str, tuple[dict[str, Any], ...]] = {}
    all_rows: dict[int, dict[str, Any]] = {}
    component_fields = (
        "local_profit",
        "origin_cross_profit",
        "serving_cross_profit",
    )
    cumulative_fields = (*component_fields, "matched_success_fare")
    for platform_id, samples in result.platform_series.items():
        ordered = sorted(samples, key=lambda sample: sample.step_index)
        if not ordered:
            continue
        endpoints: dict[int, Any] = {}
        for sample in ordered:
            interval_index = int(sample.step_index) // interval_steps
            endpoints[interval_index] = sample
        previous_cumulative = {field: 0.0 for field in cumulative_fields}
        previous_cumulative_total = 0.0
        rows: list[dict[str, Any]] = []
        for interval_index, sample in sorted(endpoints.items()):
            components = {
                field: float(getattr(sample, field)) - previous_cumulative[field]
                for field in component_fields
            }
            matched_success_fare = (
                float(sample.matched_success_fare)
                - previous_cumulative["matched_success_fare"]
            )
            op = float(sample.total_profit) - previous_cumulative_total
            row = {
                "platform_id": str(platform_id),
                "interval_index": interval_index,
                "interval_start_s": float(sample.timestamp_s) - resolved_interval_s,
                "interval_end_s": float(sample.timestamp_s),
                **components,
                "matched_success_fare": matched_success_fare,
                "profit_upper_bound": matched_success_fare,
                "op": op,
                "avg_op": None,
                "origin_op": op - components["serving_cross_profit"],
            }
            row.update(
                {
                    field: _safe_profit_rate(
                        float(row[profit_field]),
                        op,
                    )
                    for field, profit_field in (
                        ("local_profit_rate", "local_profit"),
                        ("origin_cross_profit_rate", "origin_cross_profit"),
                        ("serving_cross_profit_rate", "serving_cross_profit"),
                    )
                }
            )
            rows.append(row)
            previous_cumulative = {
                field: float(getattr(sample, field))
                for field in cumulative_fields
            }
            previous_cumulative_total = float(sample.total_profit)

            aggregate = all_rows.setdefault(
                interval_index,
                {
                    "platform_id": "ALL",
                    "interval_index": interval_index,
                    "interval_start_s": [],
                    "interval_end_s": [],
                    **{field: 0.0 for field in cumulative_fields},
                },
            )
            aggregate["interval_start_s"].append(row["interval_start_s"])
            aggregate["interval_end_s"].append(row["interval_end_s"])
            for field in component_fields:
                aggregate[field] += components[field]
            aggregate["matched_success_fare"] += matched_success_fare
        platform_rows[str(platform_id)] = tuple(rows)

    if all_rows:
        rows = []
        for interval_index, aggregate in sorted(all_rows.items()):
            components = {
                field: float(aggregate[field])
                for field in (
                    "local_profit",
                    "origin_cross_profit",
                    "serving_cross_profit",
                )
            }
            matched_success_fare = float(aggregate["matched_success_fare"])
            op = fsum(components.values())
            row = {
                "platform_id": "ALL",
                "interval_index": interval_index,
                "interval_start_s": fsum(aggregate["interval_start_s"])
                / len(aggregate["interval_start_s"]),
                "interval_end_s": fsum(aggregate["interval_end_s"])
                / len(aggregate["interval_end_s"]),
                **components,
                "matched_success_fare": matched_success_fare,
                "profit_upper_bound": matched_success_fare,
                "op": op,
                "avg_op": op / len(platform_rows),
                "origin_op": op - components["serving_cross_profit"],
            }
            row.update(
                {
                    field: _safe_profit_rate(
                        float(row[profit_field]),
                        op,
                    )
                    for field, profit_field in (
                        ("local_profit_rate", "local_profit"),
                        ("origin_cross_profit_rate", "origin_cross_profit"),
                        ("serving_cross_profit_rate", "serving_cross_profit"),
                    )
                }
            )
            rows.append(row)
        platform_rows["ALL"] = tuple(rows)
        average_rows = []
        for interval_index, aggregate in sorted(all_rows.items()):
            platform_count = len(aggregate["interval_start_s"])
            components = {
                field: float(aggregate[field]) / platform_count
                for field in (
                    "local_profit",
                    "origin_cross_profit",
                    "serving_cross_profit",
                )
            }
            matched_success_fare = (
                float(aggregate["matched_success_fare"]) / platform_count
            )
            avg_op = fsum(components.values())
            row = {
                "platform_id": "AVG",
                "interval_index": interval_index,
                "interval_start_s": fsum(aggregate["interval_start_s"])
                / platform_count,
                "interval_end_s": fsum(aggregate["interval_end_s"])
                / platform_count,
                **components,
                "matched_success_fare": matched_success_fare,
                "profit_upper_bound": matched_success_fare,
                "op": avg_op,
                "avg_op": avg_op,
                "origin_op": avg_op - components["serving_cross_profit"],
            }
            row.update(
                {
                    field: _safe_profit_rate(
                        float(row[profit_field]),
                        avg_op,
                    )
                    for field, profit_field in (
                        ("local_profit_rate", "local_profit"),
                        ("origin_cross_profit_rate", "origin_cross_profit"),
                        ("serving_cross_profit_rate", "serving_cross_profit"),
                    )
                }
            )
            average_rows.append(row)
        platform_rows["AVG"] = tuple(average_rows)
    return platform_rows


def write_profit_timeseries_csv(
    result: AggregatedAlgorithmResult,
    output_path: Path,
    *,
    seed: int | None = None,
    master_seed: int | None = None,
    interval_s: int | None = None,
) -> Path:
    """Write fixed-interval component profits, OP, and profit rates."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows_by_platform = _interval_profit_rows(result, interval_s=interval_s)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_PROFIT_TIMESERIES_FIELDS)
        writer.writeheader()
        for platform_id, rows in rows_by_platform.items():
            for row in rows:
                writer.writerow(
                    {
                        "master_seed": master_seed,
                        "seed": seed,
                        "method": result.method,
                        **row,
                    }
                )
    return output_path


def _clock_label(value: float, _position: float | None = None) -> str:
    """Format a seconds-since-midnight value as a real clock time."""

    total_minutes = (max(0, round(float(value))) // 60) % (24 * 60)
    hours, minutes = divmod(total_minutes, 60)
    return f"{hours:02d}:{minutes:02d}"


def _set_clock_x_axis(axis: Any) -> None:
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    span_s = abs(float(axis.get_xlim()[1]) - float(axis.get_xlim()[0]))
    if span_s <= 2 * 60 * 60:
        tick_interval_s = 10 * 60
    elif span_s <= 8 * 60 * 60:
        tick_interval_s = 30 * 60
    elif span_s <= 16 * 60 * 60:
        tick_interval_s = 60 * 60
    else:
        tick_interval_s = 2 * 60 * 60
    axis.xaxis.set_major_formatter(FuncFormatter(_clock_label))
    axis.xaxis.set_major_locator(MultipleLocator(tick_interval_s))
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


def _smooth_display_curve(
    x_values: Sequence[float],
    y_values: Sequence[float],
    *,
    sigma: float = 4.0,
    lower: float | None = None,
    upper: float | None = None,
) -> tuple[list[float], list[float]]:
    """Smooth noisy interval values for display without changing source data."""

    x = [float(value) for value in x_values]
    y = [float(value) for value in y_values]
    if len(x) < 3 or len(x) != len(y):
        return x, y
    if any(not isfinite(value) for value in (*x, *y)):
        return x, y
    if any(right <= left for left, right in zip(x, x[1:])):
        return x, y
    resolved_sigma = max(0.5, float(sigma))
    radius = max(1, int(round(resolved_sigma * 3.0)))
    weights = {
        offset: exp(-0.5 * (offset / resolved_sigma) ** 2)
        for offset in range(-radius, radius + 1)
    }
    smoothed: list[float] = []
    for index in range(len(y)):
        numerator = 0.0
        denominator = 0.0
        for offset, weight in weights.items():
            source_index = min(len(y) - 1, max(0, index + offset))
            numerator += y[source_index] * weight
            denominator += weight
        value = numerator / denominator
        if lower is not None:
            value = max(lower, value)
        if upper is not None:
            value = min(upper, value)
        smoothed.append(value)
    try:
        from scipy.interpolate import PchipInterpolator

        sample_count = max(300, min(1200, len(x) * 3))
        step = (x[-1] - x[0]) / (sample_count - 1)
        dense_x = [x[0] + index * step for index in range(sample_count)]
        dense_x[0] = x[0]
        dense_x[-1] = x[-1]
        interpolator = PchipInterpolator(x, smoothed)
        dense_y = [float(value) for value in interpolator(dense_x)]
        if lower is not None:
            dense_y = [max(lower, value) for value in dense_y]
        if upper is not None:
            dense_y = [min(upper, value) for value in dense_y]
        return dense_x, dense_y
    except (ImportError, RuntimeError, ValueError, TypeError):
        return x, smoothed


_PLATFORM_COLORS = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
)


def _platform_color(index: int) -> str:
    return _PLATFORM_COLORS[index % len(_PLATFORM_COLORS)]


def _sparse_markevery(point_count: int) -> int:
    return max(1, point_count // 18)


def _deduplicate_legend(axis: Any) -> None:
    handles, labels = axis.get_legend_handles_labels()
    unique: dict[str, Any] = {}
    for handle, label in zip(handles, labels):
        if label and not label.startswith("_"):
            unique[label] = handle
    if unique:
        axis.legend(
            unique.values(),
            unique.keys(),
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            borderaxespad=0.0,
            frameon=False,
        )


def _style_plot_axis(axis: Any) -> None:
    axis.set_facecolor("#FFFFFF")
    axis.grid(True, color="#D9DEE7", linewidth=0.8, alpha=0.8)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color("#AAB3C2")
    axis.spines["bottom"].set_color("#AAB3C2")
    axis.tick_params(colors="#4B5563")


def _platform_field_series(
    result: AggregatedAlgorithmResult,
    field: str,
    *,
    interval_s: int | None = None,
) -> tuple[dict[str, tuple[list[float], list[float]]], list[float], list[float]]:
    """Convert cumulative samples into same-window platform profit curves."""

    if field not in {name for name, _title in _PROFIT_FIELDS}:
        raise ValueError(f"unsupported platform profit field: {field}")

    interval_field = "op" if field == "total_profit" else field
    rows_by_platform = _interval_profit_rows(result, interval_s=interval_s)
    platform_curves: dict[str, tuple[list[float], list[float]]] = {}
    values_by_window: dict[str, dict[int, tuple[float, float]]] = {}
    for platform_id in result.platform_series:
        rows = rows_by_platform.get(str(platform_id), ())
        if not rows:
            continue
        window_values: dict[int, tuple[float, float]] = {}
        for row in rows:
            window_values[int(row["interval_index"])] = (
                float(row["interval_end_s"]),
                float(row[interval_field]),
            )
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
    interval_s: int | None = None,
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
        interval_s=interval_s,
    )
    resolved_interval_s, _, interval_minutes = _profit_interval_config(interval_s)
    figure, axis = plt.subplots(figsize=(11, 5.8), facecolor="#F8FAFC")
    _style_plot_axis(axis)
    for index, (platform_id, (timestamps, values)) in enumerate(
        platform_curves.items()
    ):
        color = _platform_color(index)
        raw_line = axis.plot(
            timestamps,
            values,
            label=platform_id,
            marker="o",
            linestyle="None",
            markersize=3.5,
            markevery=_sparse_markevery(len(timestamps)),
            color=color,
            alpha=0.35,
        )[0]
        display_timestamps, display_values = _smooth_display_curve(
            timestamps,
            values,
            sigma=5.0,
            lower=0.0,
        )
        axis.plot(
            display_timestamps,
            display_values,
            label=platform_id,
            color=raw_line.get_color(),
            linewidth=2.6,
            alpha=0.95,
            solid_capstyle="round",
        )
    if average_timestamps:
        average_raw = axis.plot(
            average_timestamps,
            average_values,
            label="platform mean",
            color="black",
            marker="o",
            linestyle="None",
            linewidth=0.9,
            markersize=3.5,
            markevery=_sparse_markevery(len(average_timestamps)),
            alpha=0.35,
            zorder=10,
        )[0]
        display_timestamps, display_values = _smooth_display_curve(
            average_timestamps,
            average_values,
            sigma=5.0,
            lower=0.0,
        )
        axis.plot(
            display_timestamps,
            display_values,
            label="platform mean",
            color=average_raw.get_color(),
            linestyle=(0, (6, 3)),
            linewidth=2.4,
            alpha=0.95,
            zorder=10,
            solid_capstyle="round",
        )
    axis.set_title(
        f"{result.method.upper()}  ·  {title} per {interval_minutes} min",
        loc="left",
        fontsize=15,
        fontweight="bold",
        color="#111827",
    )
    axis.set_ylabel(f"profit per {interval_minutes} min")
    x_values = [
        timestamp
        for timestamps, _values in platform_curves.values()
        for timestamp in timestamps
    ]
    if x_values:
        axis.set_xlim(min(x_values) - resolved_interval_s, max(x_values))
    _set_clock_x_axis(axis)
    _deduplicate_legend(axis)
    figure.tight_layout(rect=(0.0, 0.0, 0.84, 1.0))
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def plot_average_profit_series(
    result: AggregatedAlgorithmResult,
    output_path: Path,
    *,
    interval_s: int | None = None,
) -> Path | None:
    """Plot the unweighted per-platform average profit over time."""

    plt = _matplotlib()
    if plt is None:
        return None
    resolved_interval_s, _, interval_minutes = _profit_interval_config(interval_s)
    rows = _interval_profit_rows(result, interval_s=interval_s).get("AVG", ())
    if not rows:
        return None
    timestamps = [float(row["interval_end_s"]) for row in rows]
    values = [float(row["avg_op"]) for row in rows]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(11, 5.8), facecolor="#F8FAFC")
    _style_plot_axis(axis)
    raw_line = axis.plot(
        timestamps,
        values,
        label="avg_op",
        marker="o",
        linestyle="None",
        markersize=3.5,
        markevery=_sparse_markevery(len(timestamps)),
        color="#111827",
        alpha=0.35,
    )[0]
    display_timestamps, display_values = _smooth_display_curve(
        timestamps,
        values,
        sigma=5.0,
        lower=0.0,
    )
    axis.plot(
        display_timestamps,
        display_values,
        label="avg_op",
        color=raw_line.get_color(),
        linewidth=2.6,
        alpha=0.95,
        solid_capstyle="round",
    )
    axis.set_title(
        f"{result.method.upper()}  ·  avg_op per {interval_minutes} min",
        loc="left",
        fontsize=15,
        fontweight="bold",
        color="#111827",
    )
    axis.set_ylabel(f"avg_op per {interval_minutes} min")
    axis.set_xlim(min(timestamps) - resolved_interval_s, max(timestamps))
    _set_clock_x_axis(axis)
    _deduplicate_legend(axis)
    figure.tight_layout(rect=(0.0, 0.0, 0.84, 1.0))
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def _average_interval_series(
    rows_by_platform: Mapping[str, Sequence[Mapping[str, Any]]],
    platform_ids: Sequence[str],
    field: str,
) -> tuple[list[float], list[float]]:
    values_by_window: dict[str, dict[int, tuple[float, float]]] = {}
    for platform_id in platform_ids:
        values_by_window[platform_id] = {
            int(row["interval_index"]): (
                float(row["interval_end_s"]),
                float(row[field]),
            )
            for row in rows_by_platform.get(platform_id, ())
        }
    if not values_by_window:
        return [], []
    common_windows = set.intersection(
        *(set(values) for values in values_by_window.values())
    )
    timestamps: list[float] = []
    values: list[float] = []
    for interval_index in sorted(common_windows):
        aligned = [
            values_by_window[platform_id][interval_index]
            for platform_id in platform_ids
        ]
        timestamps.append(aligned[0][0])
        values.append(fsum(value for _timestamp, value in aligned) / len(aligned))
    return timestamps, values


def plot_profit_rates(
    result: AggregatedAlgorithmResult,
    output_path: Path,
    *,
    interval_s: int | None = None,
) -> Path | None:
    """Plot local, origin-cross, and serving-cross profit rates."""

    plt = _matplotlib()
    if plt is None:
        return None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_interval_s, _, _ = _profit_interval_config(interval_s)
    rows_by_platform = _interval_profit_rows(result, interval_s=interval_s)
    platform_ids = tuple(
        str(platform_id)
        for platform_id in result.platform_series
        if rows_by_platform.get(str(platform_id))
    )
    figure, axes = plt.subplots(
        len(_RATE_FIELDS),
        1,
        figsize=(11.5, 10.5),
        sharex=True,
    )
    figure.patch.set_facecolor("#F8FAFC")
    axes = tuple(axes)
    for axis, (field, title) in zip(axes, _RATE_FIELDS):
        _style_plot_axis(axis)
        for platform_index, platform_id in enumerate(platform_ids):
            rows = rows_by_platform[platform_id]
            color = _platform_color(platform_index)
            timestamps = [float(row["interval_end_s"]) for row in rows]
            values = [float(row[field]) for row in rows]
            axis.plot(
                timestamps,
                values,
                label=platform_id,
                marker="o",
                linestyle="None",
                markersize=3.0,
                markevery=_sparse_markevery(len(timestamps)),
                color=color,
                alpha=0.3,
            )
            display_timestamps, display_values = _smooth_display_curve(
                timestamps,
                values,
                sigma=5.0,
                lower=0.0,
                upper=1.0,
            )
            axis.plot(
                display_timestamps,
                display_values,
                label=platform_id,
                color=color,
                linewidth=2.3,
                alpha=0.95,
                solid_capstyle="round",
            )
        all_rows = rows_by_platform.get("ALL", ())
        if all_rows:
            all_timestamps = [
                float(row["interval_end_s"]) for row in all_rows
            ]
            all_values = [float(row[field]) for row in all_rows]
            axis.plot(
                all_timestamps,
                all_values,
                label="ALL (federation)",
                color="black",
                marker="o",
                linestyle="None",
                markersize=3.0,
                markevery=_sparse_markevery(len(all_timestamps)),
                alpha=0.3,
            )
            display_timestamps, display_values = _smooth_display_curve(
                all_timestamps,
                all_values,
                sigma=5.0,
                lower=0.0,
                upper=1.0,
            )
            axis.plot(
                display_timestamps,
                display_values,
                label="ALL (federation)",
                color="black",
                linewidth=2.8,
                alpha=0.95,
                solid_capstyle="round",
            )
        average_timestamps, average_values = _average_interval_series(
            rows_by_platform,
            platform_ids,
            field,
        )
        if average_timestamps:
            axis.plot(
                average_timestamps,
                average_values,
                label="platform mean",
                color="#6B7280",
                marker="o",
                linestyle="None",
                markersize=3.0,
                markevery=_sparse_markevery(len(average_timestamps)),
                alpha=0.3,
            )
            display_timestamps, display_values = _smooth_display_curve(
                average_timestamps,
                average_values,
                sigma=5.0,
                lower=0.0,
                upper=1.0,
            )
            axis.plot(
                display_timestamps,
                display_values,
                label="platform mean",
                color="#6B7280",
                linestyle=(0, (6, 3)),
                linewidth=2.0,
                alpha=0.95,
                solid_capstyle="round",
            )
        axis.set_title(
            title,
            loc="left",
            fontsize=13,
            fontweight="bold",
            color="#111827",
        )
        axis.set_ylabel("rate")
        axis.set_ylim(-0.02, 1.02)
    x_values = [
        float(row["interval_end_s"])
        for rows in rows_by_platform.values()
        for row in rows
    ]
    if x_values:
        axes[-1].set_xlim(min(x_values) - resolved_interval_s, max(x_values))
    _set_clock_x_axis(axes[-1])
    _deduplicate_legend(axes[0])
    figure.suptitle(
        f"{result.method.upper()}  ·  profit composition rates",
        x=0.08,
        ha="left",
        fontsize=16,
        fontweight="bold",
        color="#111827",
    )
    figure.tight_layout(rect=(0.0, 0.0, 0.83, 0.96))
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
    formal_cd = bool(point_summaries) and all(
        point.point.preset == "formal_cd" for point in point_summaries
    )
    metrics = (
        (
            "avg_op" if formal_cd else "overall_profit",
            "Average platform profit (avg_op)"
            if formal_cd
            else "Overall profit (OP)",
            "avg_op" if formal_cd else "overall_profit",
        ),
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
        axis.set_xlabel(
            "EVs per platform" if axis_name == "ev_num" else axis_name
        )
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
    profit_interval_s: int | None = None,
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
        profit_csv_path = write_profit_timeseries_csv(
            result,
            output_dir / "profit_timeseries.csv",
            seed=seed,
            master_seed=master_seed,
            interval_s=profit_interval_s,
        )
        artifacts["profit_timeseries_csv"] = str(profit_csv_path)
        if profit_interval_s is not None:
            platform_metrics_path = write_platform_metrics_csv(
                result,
                output_dir / "platform_metrics.csv",
                seed=seed,
                master_seed=master_seed,
            )
            artifacts["platform_metrics_csv"] = str(platform_metrics_path)
        for field, _title in _PROFIT_FIELDS:
            plot_path = plot_platform_series(
                result,
                output_dir / f"platform_{field}.png",
                field=field,
                interval_s=profit_interval_s,
            )
            if plot_path is not None:
                artifacts[f"platform_{field}_png"] = str(plot_path)
        rate_path = plot_profit_rates(
            result,
            output_dir / "platform_profit_rates.png",
            interval_s=profit_interval_s,
        )
        if rate_path is not None:
            artifacts["platform_profit_rates_png"] = str(rate_path)
        if profit_interval_s is not None:
            average_path = plot_average_profit_series(
                result,
                output_dir / "avg_op_timeseries.png",
                interval_s=profit_interval_s,
            )
            if average_path is not None:
                artifacts["avg_op_timeseries_png"] = str(average_path)
    return artifacts
