"""The sole terminal-progress and file-event output boundary.

Components never print and never construct nested progress bars.  A live bar
exists only for an interactive TTY; structured details always go to JSONL.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
import json
from math import isclose, isfinite
from pathlib import Path
import sys
from time import monotonic
from typing import Any, TextIO

from tqdm import tqdm

from env.Domain import PlatformProfitBreakdown
from training.utils.MetricPlotUtils import (
    PlatformMetricValues,
    build_metric_reports,
)
from utility import platform_profit_total


STAGE_IDS = frozenset(
    {
        "config_resolve",
        "graph_load",
        "region_build",
        "station_build",
        "dataset_parse",
        "split_build",
        "platform_partition",
        "fleet_init",
        "runtime_assemble",
        "episode_train",
        "episode_evaluate",
        "federation_round",
        "checkpoint_save",
        "finalize",
    }
)


class StageReporter:
    """Single stage-level terminal and JSONL reporting boundary."""

    __slots__ = ("_clock", "_enabled", "_event_log", "_stream")

    def __init__(
        self,
        *,
        enabled: bool,
        stream: TextIO | None = None,
        event_log: JsonlEventLogger | None = None,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("stage reporter enabled must be bool")
        if not callable(clock):
            raise TypeError("stage reporter clock must be callable")
        self._enabled = enabled
        self._stream = sys.stderr if stream is None else stream
        self._event_log = event_log
        self._clock = clock

    @contextmanager
    def stage(
        self,
        stage_id: str,
        **details: Any,
    ) -> Any:
        if stage_id not in STAGE_IDS:
            raise ValueError(f"unknown stage ID: {stage_id}")
        if not self._enabled:
            yield
            return
        started = float(self._clock())
        self._emit("START", stage_id, 0.0, details)
        try:
            yield
        except BaseException as error:
            elapsed = float(self._clock()) - started
            self._emit(
                "FAIL",
                stage_id,
                elapsed,
                {
                    **details,
                    "exception_type": type(error).__name__,
                },
            )
            raise
        elapsed = float(self._clock()) - started
        self._emit("DONE", stage_id, elapsed, details)

    def _emit(
        self,
        status: str,
        stage_id: str,
        elapsed_s: float,
        details: Mapping[str, Any],
    ) -> None:
        if not isfinite(elapsed_s) or elapsed_s < 0:
            raise ValueError("stage elapsed time must be finite")
        rendered_details = " ".join(
            f"{key}={value}"
            for key, value in sorted(details.items())
        )
        suffix = f" {rendered_details}" if rendered_details else ""
        message = (
            f"[{status}] {stage_id} elapsed_s={elapsed_s:.6f}"
            f"{suffix}\n"
        )
        if _is_tty(self._stream):
            # Let tqdm temporarily clear and redraw the sole live bar.
            with tqdm.external_write_mode(file=self._stream):
                self._stream.write(message)
                self._stream.flush()
        else:
            self._stream.write(message)
            self._stream.flush()
        if self._event_log is not None:
            self._event_log.emit(
                "stage",
                stage_id=stage_id,
                status=status.lower(),
                elapsed_s=elapsed_s,
                **dict(details),
            )


class TerminalProgress:
    """One throttled, in-place progress line for an entire training run."""

    __slots__ = (
        "_bar",
        "_clock",
        "_closed",
        "_current",
        "_last_postfix",
        "_last_refresh_s",
        "_min_interval_s",
        "_pending",
        "_total",
    )

    def __init__(
        self,
        *,
        total: int,
        enabled: bool,
        min_interval_s: float,
        description: str = "training",
        stream: TextIO | None = None,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if (
            not isinstance(total, int)
            or isinstance(total, bool)
            or total < 0
        ):
            raise ValueError("progress total must be non-negative")
        if not isinstance(enabled, bool):
            raise ValueError("progress enabled must be bool")
        if (
            not isfinite(float(min_interval_s))
            or min_interval_s < 0
        ):
            raise ValueError(
                "progress min_interval_s must be finite and non-negative"
            )
        if not isinstance(description, str) or not description:
            raise ValueError(
                "progress description must be non-empty"
            )
        if not callable(clock):
            raise TypeError("progress clock must be callable")
        output = sys.stderr if stream is None else stream
        live = enabled and _is_tty(output)
        self._total = total
        self._current = 0
        self._pending = 0
        self._min_interval_s = float(min_interval_s)
        self._clock = clock
        self._last_refresh_s: float | None = None
        self._last_postfix: dict[str, object] = {}
        self._closed = False
        self._bar = (
            tqdm(
                total=total,
                desc=description,
                file=output,
                disable=False,
                leave=True,
                dynamic_ncols=True,
                mininterval=0.0,
                miniters=1,
                position=0,
            )
            if live
            else None
        )

    @property
    def current(self) -> int:
        return self._current

    @property
    def total(self) -> int:
        return self._total

    @property
    def live_enabled(self) -> bool:
        return self._bar is not None

    def advance(
        self,
        amount: int = 1,
        *,
        postfix: Mapping[str, object] | None = None,
        force: bool = False,
    ) -> None:
        if self._closed:
            raise RuntimeError("progress bar is already closed")
        if (
            not isinstance(amount, int)
            or isinstance(amount, bool)
            or amount < 0
        ):
            raise ValueError(
                "progress amount must be a non-negative integer"
            )
        if self._current + amount > self._total:
            raise ValueError("progress cannot exceed its total")
        self._current += amount
        self._pending += amount
        if postfix is not None:
            self._last_postfix = {
                str(key): value
                for key, value in sorted(postfix.items())
            }
        now = float(self._clock())
        if not isfinite(now):
            raise ValueError("progress clock returned a non-finite value")
        due = (
            self._last_refresh_s is None
            or now - self._last_refresh_s >= self._min_interval_s
            or self._current == self._total
        )
        if force or due:
            self._flush(now=now, force=force)

    def close(self, *, status: str | None = None) -> None:
        if self._closed:
            return
        if status is not None:
            if not isinstance(status, str) or not status:
                raise ValueError("progress status must be non-empty")
            self._last_postfix = {
                **self._last_postfix,
                "status": status,
            }
        now = float(self._clock())
        if not isfinite(now):
            raise ValueError("progress clock returned a non-finite value")
        self._flush(now=now, force=True)
        if self._bar is not None:
            self._bar.close()
        self._closed = True

    def __enter__(self) -> TerminalProgress:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: object,
    ) -> bool:
        del exception, traceback
        self.close(
            status=("failed" if exception_type is not None else "complete")
        )
        return False

    def _flush(self, *, now: float, force: bool) -> None:
        bar = self._bar
        if bar is not None:
            if self._last_postfix:
                bar.set_postfix(self._last_postfix, refresh=False)
            if self._pending:
                bar.update(self._pending)
            elif force:
                bar.refresh()
        self._pending = 0
        self._last_refresh_s = now


class JsonlEventLogger:
    """Line-buffered structured event sink with no console handler."""

    __slots__ = ("_path", "_stream")

    def __init__(self, path: Path) -> None:
        path = Path(path)
        if not path.name:
            raise ValueError("event log path must name a file")
        self._path = path
        self._stream: TextIO | None = None

    @property
    def path(self) -> Path:
        return self._path

    def __enter__(self) -> JsonlEventLogger:
        if self._stream is not None:
            raise RuntimeError("event logger is already open")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self._path.open(
            "a",
            encoding="utf-8",
            buffering=1,
        )
        return self

    def emit(self, event: str, **details: Any) -> None:
        if self._stream is None:
            raise RuntimeError("event logger is not open")
        if not isinstance(event, str) or not event:
            raise ValueError("event name must be non-empty")
        record = {
            "event": event,
            **{
                str(key): value
                for key, value in sorted(details.items())
            },
        }
        self._stream.write(
            json.dumps(
                record,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        self._stream.write("\n")

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: object,
    ) -> bool:
        del exception_type, exception, traceback
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        return False


class TensorBoardMetricLogger:
    """Optional episode-level TensorBoard scalar sink."""

    __slots__ = (
        "_enabled",
        "_flush_secs",
        "_log_dir",
        "_opened",
        "_purge_step",
        "_writer",
        "_writer_factory",
    )

    def __init__(
        self,
        *,
        log_dir: Path,
        enabled: bool,
        flush_secs: int,
        purge_step: int,
        writer_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not isinstance(enabled, bool):
            raise ValueError("TensorBoard enabled must be bool")
        if (
            not isinstance(flush_secs, int)
            or isinstance(flush_secs, bool)
            or flush_secs <= 0
        ):
            raise ValueError(
                "TensorBoard flush_secs must be a positive integer"
            )
        if writer_factory is not None and not callable(writer_factory):
            raise TypeError("TensorBoard writer_factory must be callable")
        if (
            type(purge_step) is not int
            or purge_step < 0
        ):
            raise ValueError(
                "TensorBoard purge_step must be a "
                "non-negative integer"
            )
        self._log_dir = Path(log_dir)
        self._enabled = enabled
        self._flush_secs = flush_secs
        self._purge_step = purge_step
        self._writer_factory = (
            _create_summary_writer
            if writer_factory is None
            else writer_factory
        )
        self._writer: Any | None = None
        self._opened = False

    def __enter__(self) -> TensorBoardMetricLogger:
        if self._opened:
            raise RuntimeError("TensorBoard logger is already open")
        self._opened = True
        if self._enabled:
            self._writer = self._writer_factory(
                log_dir=str(self._log_dir),
                flush_secs=self._flush_secs,
                purge_step=self._purge_step,
            )
        return self

    def log_training_episode(
        self,
        *,
        episode: int,
        global_steps: int,
        platform_profit_totals: Mapping[str, float],
        platform_profit_breakdowns: Mapping[
            str,
            PlatformProfitBreakdown,
        ],
        rl_opportunity_loss_totals: Mapping[str, float],
        rl_local_cost_totals: Mapping[str, float],
        rl_cross_payment_totals: Mapping[str, float],
        rl_lost_fare_totals: Mapping[str, float],
        fare_endowment_totals: Mapping[str, float],
        origin_reconciliation_errors: Mapping[str, float],
        platform_reconciliation_errors: Mapping[str, float],
        federated_model_version: int,
        cooperation_metrics: Mapping[str, Any] | None = None,
        monitoring_metrics_by_platform: Mapping[
            str, PlatformMetricValues
        ] | None = None,
        telemetry: Mapping[str, Any] | None = None,
    ) -> None:
        writer = self._log_profit_report(
            prefix="train",
            step=episode,
            platform_profit_totals=platform_profit_totals,
            platform_profit_breakdowns=platform_profit_breakdowns,
            rl_opportunity_loss_totals=rl_opportunity_loss_totals,
            rl_local_cost_totals=rl_local_cost_totals,
            rl_cross_payment_totals=rl_cross_payment_totals,
            rl_lost_fare_totals=rl_lost_fare_totals,
            fare_endowment_totals=fare_endowment_totals,
            origin_reconciliation_errors=origin_reconciliation_errors,
            platform_reconciliation_errors=platform_reconciliation_errors,
            cooperation_metrics=cooperation_metrics,
            monitoring_metrics_by_platform=(
                monitoring_metrics_by_platform
            ),
        )
        if writer is None:
            return
        writer.add_scalar(
            "train/global_steps",
            global_steps,
            episode,
        )
        writer.add_scalar(
            "train/federated/active_model_version",
            federated_model_version,
            episode,
        )
        if telemetry is not None:
            self._log_telemetry_scalars(
                writer=writer,
                prefix="train",
                step=episode,
                telemetry=telemetry,
            )

    def log_evaluation_episode(
        self,
        *,
        after_episode: int,
        platform_profit_totals: Mapping[str, float],
        platform_profit_breakdowns: Mapping[
            str,
            PlatformProfitBreakdown,
        ],
        rl_opportunity_loss_totals: Mapping[str, float],
        rl_local_cost_totals: Mapping[str, float],
        rl_cross_payment_totals: Mapping[str, float],
        rl_lost_fare_totals: Mapping[str, float],
        fare_endowment_totals: Mapping[str, float],
        origin_reconciliation_errors: Mapping[str, float],
        platform_reconciliation_errors: Mapping[str, float],
        cooperation_metrics: Mapping[str, Any] | None = None,
        monitoring_metrics_by_platform: Mapping[
            str, PlatformMetricValues
        ] | None = None,
    ) -> None:
        self._log_profit_report(
            prefix="eval",
            step=after_episode,
            platform_profit_totals=platform_profit_totals,
            platform_profit_breakdowns=platform_profit_breakdowns,
            rl_opportunity_loss_totals=rl_opportunity_loss_totals,
            rl_local_cost_totals=rl_local_cost_totals,
            rl_cross_payment_totals=rl_cross_payment_totals,
            rl_lost_fare_totals=rl_lost_fare_totals,
            fare_endowment_totals=fare_endowment_totals,
            origin_reconciliation_errors=origin_reconciliation_errors,
            platform_reconciliation_errors=platform_reconciliation_errors,
            cooperation_metrics=cooperation_metrics,
            monitoring_metrics_by_platform=(
                monitoring_metrics_by_platform
            ),
        )

    def log_evaluation_steps(
        self,
        *,
        after_episode: int,
        steps: tuple[Mapping[str, PlatformMetricValues], ...],
    ) -> None:
        """Write one scalar family per evaluation physical step."""

        writer = self._active_writer()
        if writer is None:
            return
        cumulative: dict[str, PlatformMetricValues] | None = None
        prefix = f"eval_step/after_episode_{after_episode:06d}"
        for step_index, metrics in enumerate(steps):
            current = dict(metrics)
            if cumulative is None:
                cumulative = {
                    platform_id: PlatformMetricValues.zero()
                    for platform_id in current
                }
            cumulative = {
                platform_id: cumulative[platform_id] + values
                for platform_id, values in current.items()
            }
            self._log_monitoring_scalars(
                writer=writer,
                prefix=prefix,
                step=step_index,
                metrics_by_platform=current,
                cumulative_by_platform=cumulative,
            )

    def _log_profit_report(
        self,
        *,
        prefix: str,
        step: int,
        platform_profit_totals: Mapping[str, float],
        platform_profit_breakdowns: Mapping[
            str,
            PlatformProfitBreakdown,
        ],
        rl_opportunity_loss_totals: Mapping[str, float],
        rl_local_cost_totals: Mapping[str, float],
        rl_cross_payment_totals: Mapping[str, float],
        rl_lost_fare_totals: Mapping[str, float],
        fare_endowment_totals: Mapping[str, float],
        origin_reconciliation_errors: Mapping[str, float],
        platform_reconciliation_errors: Mapping[str, float],
        cooperation_metrics: Mapping[str, Any] | None,
        monitoring_metrics_by_platform: Mapping[
            str, PlatformMetricValues
        ] | None,
    ) -> Any | None:
        writer = self._active_writer()
        if writer is None:
            return None
        profits = {
            str(platform_id): float(value)
            for platform_id, value
            in sorted(platform_profit_totals.items())
        }
        breakdowns = dict(sorted(platform_profit_breakdowns.items()))
        rl_metric_totals: list[tuple[str, dict[str, float]]] = [
            (
                family,
                {
                    str(platform_id): float(value)
                    for platform_id, value in sorted(totals.items())
                },
            )
            for family, totals in (
                ("rl_opportunity_loss", rl_opportunity_loss_totals),
                ("rl_local_cost", rl_local_cost_totals),
                ("rl_cross_payment", rl_cross_payment_totals),
                ("rl_lost_fare", rl_lost_fare_totals),
                ("fare_endowment", fare_endowment_totals),
                ("origin_reconciliation_error", origin_reconciliation_errors),
                ("platform_reconciliation_error", platform_reconciliation_errors),
            )
        ]
        if not (
            profits.keys()
            == breakdowns.keys()
        ) or any(
            totals.keys() != profits.keys()
            for _, totals in rl_metric_totals
        ):
            raise ValueError(
                "TensorBoard profit, RL loss, fare endowment, and "
                "reconciliation participant sets differ"
            )
        for platform_id, breakdown in breakdowns.items():
            if type(breakdown) is not PlatformProfitBreakdown:
                raise TypeError(
                    "TensorBoard profit breakdown must be typed"
                )
            if not isclose(
                profits[platform_id],
                platform_profit_total(breakdown),
                rel_tol=1e-12,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    "TensorBoard platform profit differs from breakdown"
                )
        for platform_id, profit in profits.items():
            writer.add_scalar(
                f"{prefix}/economic_profit/{platform_id}",
                profit,
                step,
            )
        for platform_id, breakdown in breakdowns.items():
            for component, value in breakdown.to_dict().items():
                writer.add_scalar(
                    f"{prefix}/economic_profit_component/"
                    f"{component}/{platform_id}",
                    value,
                    step,
                )
        for family, totals in rl_metric_totals:
            for platform_id, value in totals.items():
                writer.add_scalar(
                    f"{prefix}/{family}/{platform_id}",
                    value,
                    step,
                )
        if monitoring_metrics_by_platform is not None:
            self._log_monitoring_scalars(
                writer=writer,
                prefix=prefix,
                step=step,
                metrics_by_platform=monitoring_metrics_by_platform,
            )
        if cooperation_metrics is not None:
            for metric_name in (
                "shared_out_committed_counts_by_platform_id",
                "served_for_others_awarded_counts_by_platform_id",
                "served_for_others_completed_counts_by_platform_id",
                "service_opportunity_counts_by_platform_id",
                "service_reliability_by_platform_id",
                "normalized_contributions_by_platform_id",
                "bounded_contributions_by_platform_id",
            ):
                values = cooperation_metrics.get(metric_name, {})
                if not isinstance(values, Mapping):
                    raise TypeError(
                        "cooperation metric must map platform IDs"
                    )
                for platform_id, value in sorted(values.items()):
                    writer.add_scalar(
                        f"{prefix}/cooperation/{metric_name}/"
                        f"{platform_id}",
                        float(value),
                        step,
                    )
        return writer

    @staticmethod
    def _log_telemetry_scalars(
        *,
        writer: Any,
        prefix: str,
        step: int,
        telemetry: Mapping[str, Any],
    ) -> None:
        """Write the compact, non-economic DDQN telemetry namespace."""

        for family in ("action_mix", "ddqn"):
            values_by_platform = telemetry.get(family, {})
            if not isinstance(values_by_platform, Mapping):
                raise TypeError(f"telemetry {family} must map platform IDs")
            for platform_id, values in sorted(values_by_platform.items()):
                if not isinstance(values, Mapping):
                    raise TypeError("platform telemetry must be a mapping")
                pending = [((), values)]
                while pending:
                    path, current = pending.pop()
                    for name, value in sorted(current.items(), reverse=True):
                        next_path = (*path, str(name))
                        if isinstance(value, Mapping):
                            pending.append((next_path, value))
                        elif value is not None:
                            writer.add_scalar(
                                f"{prefix}/{family}/"
                                f"{'/'.join(next_path)}/{platform_id}",
                                float(value),
                                step,
                            )
        federated = telemetry.get("federated", {})
        if not isinstance(federated, Mapping):
            raise TypeError("telemetry federated must be a mapping")
        for name, value in sorted(federated.items()):
            if isinstance(value, Mapping):
                for platform_id, count in sorted(value.items()):
                    writer.add_scalar(
                        f"{prefix}/federated/{name}/{platform_id}",
                        float(count),
                        step,
                    )
            elif value is not None:
                writer.add_scalar(
                    f"{prefix}/federated/{name}", float(value), step
                )
        economic_interval = telemetry.get("economic_interval", {})
        if not isinstance(economic_interval, Mapping):
            raise TypeError("telemetry economic_interval must be a mapping")
        for name, values in sorted(economic_interval.items()):
            if not isinstance(values, Mapping):
                raise TypeError("economic interval telemetry must map platforms")
            for platform_id, value in sorted(values.items()):
                writer.add_scalar(
                    f"{prefix}/economic_interval/{name}/{platform_id}",
                    float(value),
                    step,
                )

    @staticmethod
    def _log_monitoring_scalars(
        *,
        writer: Any,
        prefix: str,
        step: int,
        metrics_by_platform: Mapping[str, PlatformMetricValues],
        cumulative_by_platform: Mapping[
            str, PlatformMetricValues
        ] | None = None,
    ) -> None:
        reports = build_metric_reports(
            metrics_by_platform,
            platform_ids=tuple(sorted(metrics_by_platform)),
        )
        cumulative_reports = (
            None
            if cumulative_by_platform is None
            else build_metric_reports(
                cumulative_by_platform,
                platform_ids=tuple(sorted(cumulative_by_platform)),
            )
        )
        for platform_id, report in reports.items():
            fields = report.as_csv_fields()
            for metric_name in (
                "decision_count",
                "release_count",
                "local_count",
                "wait_count",
                "origin_cross_revenue_numerator",
                "origin_cross_revenue_denominator",
                "cross_economy_revenue_numerator",
                "cross_economy_revenue_denominator",
            ):
                writer.add_scalar(
                    f"{prefix}/{metric_name}/{platform_id}",
                    float(fields[metric_name]),
                    step,
                )
            if cumulative_reports is not None:
                cumulative = cumulative_reports[platform_id].values
                for metric_name, family in (
                    ("rl_opportunity_loss", "rl_opportunity_loss"),
                    ("rl_local_cost", "rl_local_cost"),
                    ("rl_cross_payment", "rl_cross_payment"),
                    ("rl_lost_fare", "rl_lost_fare"),
                    ("platform_profit", "economic_profit"),
                ):
                    writer.add_scalar(
                        f"{prefix}/{family}_increment/{platform_id}",
                        getattr(report.values, metric_name),
                        step,
                    )
                    writer.add_scalar(
                        f"{prefix}/{family}_cumulative/{platform_id}",
                        getattr(cumulative, metric_name),
                        step,
                    )

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: object,
    ) -> bool:
        del exception_type, exception, traceback
        writer = self._writer
        try:
            if writer is not None:
                writer.flush()
        finally:
            if writer is not None:
                writer.close()
            self._writer = None
            self._opened = False
        return False

    def _active_writer(self) -> Any | None:
        if not self._opened:
            raise RuntimeError("TensorBoard logger is not open")
        return self._writer


def _create_summary_writer(**kwargs: object) -> Any:
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as error:
        raise RuntimeError(
            "TensorBoard monitoring is enabled but unavailable; "
            "install requirements.txt before training"
        ) from error
    return SummaryWriter(**kwargs)


def _is_tty(stream: TextIO) -> bool:
    isatty = getattr(stream, "isatty", None)
    if not callable(isatty):
        return False
    try:
        return bool(isatty())
    except OSError:
        return False
