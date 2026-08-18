# ruff: noqa: I001, N999
"""Deterministic CSV and static plots for multi-platform training metrics."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import fsum, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib

matplotlib.use("Agg", force=True)
from matplotlib import pyplot as plt


DEFAULT_PLATFORM_IDS = ("P1", "P2", "P3", "P4")
ALL_PLATFORM_ID = "ALL"
AVERAGE_PLATFORM_ID = "AVG"

_METRIC_COLUMNS = (
    "rl_opportunity_loss",
    "rl_local_cost",
    "rl_cross_payment",
    "rl_lost_fare",
    "platform_profit",
    "decision_count",
    "release_count",
    "local_count",
    "wait_count",
    "release_action_rate",
    "local_utility_amount",
    "origin_cross_utility_amount",
    "serving_cross_utility_amount",
    "dropoff_operational_utility_amount",
    "origin_cross_revenue_numerator",
    "origin_cross_revenue_denominator",
    "origin_cross_revenue_share",
    "cross_economy_revenue_numerator",
    "cross_economy_revenue_denominator",
    "cross_economy_revenue_share",
)


@dataclass(frozen=True, slots=True)
class PlatformMetricValues:
    """Raw metrics for one platform during one physical step or episode.

    The RL fields are opportunity-loss measures already computed by the
    caller.  ``rl_opportunity_loss`` is the normalized step opportunity
    loss, while ``rl_local_cost``, ``rl_cross_payment``, and
    ``rl_lost_fare`` are raw positive magnitudes (the negated signed
    ``OriginRLLossEvent.raw_amount`` totals) for the LOCAL execution cost,
    cross payment, and unserved-fare event types respectively.
    """

    rl_opportunity_loss: float
    rl_local_cost: float
    rl_cross_payment: float
    rl_lost_fare: float
    platform_profit: float
    decision_count: int
    release_count: int
    local_count: int
    wait_count: int
    local_utility_amount: float
    origin_cross_utility_amount: float
    serving_cross_utility_amount: float
    dropoff_operational_utility_amount: float

    def __post_init__(self) -> None:
        for name in (
            "rl_opportunity_loss",
            "rl_local_cost",
            "rl_cross_payment",
            "rl_lost_fare",
            "platform_profit",
            "local_utility_amount",
            "origin_cross_utility_amount",
            "serving_cross_utility_amount",
            "dropoff_operational_utility_amount",
        ):
            value = getattr(self, name)
            if not isinstance(value, (float, int)) or isinstance(value, bool):
                raise TypeError(f"{name} must be a finite number")
            if not isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        for name in ("decision_count", "release_count", "local_count", "wait_count"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.release_count + self.local_count + self.wait_count > self.decision_count:
            raise ValueError("action counts cannot exceed decision_count")

    @classmethod
    def zero(cls) -> PlatformMetricValues:
        """Return the neutral, JSON-safe accumulator value."""

        return cls(
            rl_opportunity_loss=0.0,
            rl_local_cost=0.0,
            rl_cross_payment=0.0,
            rl_lost_fare=0.0,
            platform_profit=0.0,
            decision_count=0,
            release_count=0,
            local_count=0,
            wait_count=0,
            local_utility_amount=0.0,
            origin_cross_utility_amount=0.0,
            serving_cross_utility_amount=0.0,
            dropoff_operational_utility_amount=0.0,
        )

    def __add__(self, other: object) -> PlatformMetricValues:
        if type(other) is not PlatformMetricValues:
            return NotImplemented
        return PlatformMetricValues(
            rl_opportunity_loss=(
                self.rl_opportunity_loss + other.rl_opportunity_loss
            ),
            rl_local_cost=self.rl_local_cost + other.rl_local_cost,
            rl_cross_payment=self.rl_cross_payment + other.rl_cross_payment,
            rl_lost_fare=self.rl_lost_fare + other.rl_lost_fare,
            platform_profit=self.platform_profit + other.platform_profit,
            decision_count=self.decision_count + other.decision_count,
            release_count=self.release_count + other.release_count,
            local_count=self.local_count + other.local_count,
            wait_count=self.wait_count + other.wait_count,
            local_utility_amount=(
                self.local_utility_amount + other.local_utility_amount
            ),
            origin_cross_utility_amount=(
                self.origin_cross_utility_amount
                + other.origin_cross_utility_amount
            ),
            serving_cross_utility_amount=(
                self.serving_cross_utility_amount
                + other.serving_cross_utility_amount
            ),
            dropoff_operational_utility_amount=(
                self.dropoff_operational_utility_amount
                + other.dropoff_operational_utility_amount
            ),
        )

    def to_dict(self) -> dict[str, float | int]:
        """Return raw values and derived ratios as JSON-safe scalars."""

        return _report_for_values(self).as_csv_fields()


@dataclass(frozen=True, slots=True)
class MetricReport:
    """A raw metric value plus reproducible ratio numerators and denominators."""

    values: PlatformMetricValues
    origin_cross_revenue_numerator: float
    origin_cross_revenue_denominator: float
    cross_economy_revenue_numerator: float
    cross_economy_revenue_denominator: float

    @property
    def release_action_rate(self) -> float:
        if self.values.decision_count == 0:
            return 0.0
        return self.values.release_count / self.values.decision_count

    @property
    def local_action_rate(self) -> float:
        if self.values.decision_count == 0:
            return 0.0
        return self.values.local_count / self.values.decision_count

    @property
    def origin_profit(self) -> float:
        """Economic profit excluding the exogenous serving channel."""
        return float(
            self.values.platform_profit
            - self.values.serving_cross_utility_amount
        )

    @property
    def wait_action_rate(self) -> float:
        if self.values.decision_count == 0:
            return 0.0
        return self.values.wait_count / self.values.decision_count

    @property
    def origin_cross_revenue_share(self) -> float:
        return _safe_ratio(
            self.origin_cross_revenue_numerator,
            self.origin_cross_revenue_denominator,
        )

    @property
    def cross_economy_revenue_share(self) -> float:
        return _safe_ratio(
            self.cross_economy_revenue_numerator,
            self.cross_economy_revenue_denominator,
        )

    def as_csv_fields(self) -> dict[str, float | int]:
        values = self.values
        return {
            "rl_opportunity_loss": float(values.rl_opportunity_loss),
            "rl_local_cost": float(values.rl_local_cost),
            "rl_cross_payment": float(values.rl_cross_payment),
            "rl_lost_fare": float(values.rl_lost_fare),
            "platform_profit": float(values.platform_profit),
            "decision_count": values.decision_count,
            "release_count": values.release_count,
            "local_count": values.local_count,
            "wait_count": values.wait_count,
            "release_action_rate": self.release_action_rate,
            "local_utility_amount": float(values.local_utility_amount),
            "origin_cross_utility_amount": float(
                values.origin_cross_utility_amount
            ),
            "serving_cross_utility_amount": float(
                values.serving_cross_utility_amount
            ),
            "dropoff_operational_utility_amount": float(
                values.dropoff_operational_utility_amount
            ),
            "origin_cross_revenue_numerator": (
                self.origin_cross_revenue_numerator
            ),
            "origin_cross_revenue_denominator": (
                self.origin_cross_revenue_denominator
            ),
            "origin_cross_revenue_share": self.origin_cross_revenue_share,
            "cross_economy_revenue_numerator": (
                self.cross_economy_revenue_numerator
            ),
            "cross_economy_revenue_denominator": (
                self.cross_economy_revenue_denominator
            ),
            "cross_economy_revenue_share": self.cross_economy_revenue_share,
        }


def _average_series(
    samples: Sequence[tuple[int, Mapping[str, MetricReport]]],
    platform_ids: Sequence[str],
    extractor: object,
) -> list[float]:
    """Per-sample mean of one metric across platforms (total / N)."""
    return [
        fsum(
            extractor(reports[platform_id])
            for platform_id in platform_ids
        )
        / len(platform_ids)
        for _, reports in samples
    ]


def build_metric_reports(
    metrics_by_platform: Mapping[str, PlatformMetricValues],
    *,
    platform_ids: Sequence[str] = DEFAULT_PLATFORM_IDS,
) -> dict[str, MetricReport]:
    """Return per-platform reports plus weighted ``ALL`` aggregation.

    ``ALL`` adds each platform's ratio numerator and denominator before
    division, so it is not a mean of platform ratios.
    """

    normalized_ids = _validate_platform_ids(platform_ids)
    if set(metrics_by_platform) != set(normalized_ids):
        raise ValueError("metric platform IDs must exactly match platform_ids")
    reports: dict[str, MetricReport] = {}
    for platform_id in normalized_ids:
        values = metrics_by_platform[platform_id]
        if type(values) is not PlatformMetricValues:
            raise TypeError("metric values must be PlatformMetricValues")
        reports[platform_id] = _report_for_values(values)

    all_values = PlatformMetricValues(
        rl_opportunity_loss=sum(
            report.values.rl_opportunity_loss for report in reports.values()
        ),
        rl_local_cost=sum(
            report.values.rl_local_cost for report in reports.values()
        ),
        rl_cross_payment=sum(
            report.values.rl_cross_payment for report in reports.values()
        ),
        rl_lost_fare=sum(
            report.values.rl_lost_fare for report in reports.values()
        ),
        platform_profit=sum(
            report.values.platform_profit for report in reports.values()
        ),
        decision_count=sum(
            report.values.decision_count for report in reports.values()
        ),
        release_count=sum(
            report.values.release_count for report in reports.values()
        ),
        local_count=sum(
            report.values.local_count for report in reports.values()
        ),
        wait_count=sum(
            report.values.wait_count for report in reports.values()
        ),
        local_utility_amount=sum(
            report.values.local_utility_amount for report in reports.values()
        ),
        origin_cross_utility_amount=sum(
            report.values.origin_cross_utility_amount
            for report in reports.values()
        ),
        serving_cross_utility_amount=sum(
            report.values.serving_cross_utility_amount
            for report in reports.values()
        ),
        dropoff_operational_utility_amount=sum(
            report.values.dropoff_operational_utility_amount
            for report in reports.values()
        ),
    )
    reports[ALL_PLATFORM_ID] = MetricReport(
        values=all_values,
        origin_cross_revenue_numerator=sum(
            report.origin_cross_revenue_numerator
            for report in reports.values()
        ),
        origin_cross_revenue_denominator=sum(
            report.origin_cross_revenue_denominator
            for report in reports.values()
        ),
        cross_economy_revenue_numerator=sum(
            report.cross_economy_revenue_numerator
            for report in reports.values()
        ),
        cross_economy_revenue_denominator=sum(
            report.cross_economy_revenue_denominator
            for report in reports.values()
        ),
    )
    return reports


class TrainingMetricArtifactManager:
    """Accumulates monitoring rows and writes deterministic CSV/PNG artifacts."""

    __slots__ = (
        "_evaluation_samples",
        "_output_dir",
        "_platform_ids",
        "_training_samples",
    )

    def __init__(
        self,
        *,
        output_dir: Path,
        platform_ids: Sequence[str] = DEFAULT_PLATFORM_IDS,
        purge_after_episode: int | None = None,
    ) -> None:
        self._output_dir = Path(output_dir)
        self._platform_ids = _validate_platform_ids(platform_ids)
        self._training_samples = self._load_training_samples()
        if purge_after_episode is not None:
            _require_nonnegative_int(
                "purge_after_episode",
                purge_after_episode,
            )
            self._training_samples = [
                sample
                for sample in self._training_samples
                if sample[0] <= purge_after_episode
            ]
        self._evaluation_samples: dict[
            int,
            list[tuple[int, dict[str, MetricReport]]],
        ] = {}

    def record_training_episode(
        self,
        *,
        episode: int,
        metrics_by_platform: Mapping[str, PlatformMetricValues],
    ) -> None:
        """Record an episode; call :meth:`flush_training` to write artifacts."""

        _require_nonnegative_int("episode", episode)
        if any(item_episode == episode for item_episode, _ in self._training_samples):
            raise ValueError("training episode is already recorded")
        self._training_samples.append(
            (
                episode,
                build_metric_reports(
                    metrics_by_platform,
                    platform_ids=self._platform_ids,
                ),
            )
        )
        self._training_samples.sort(key=lambda item: item[0])

    def flush_training(self, *, smoothing_window: int) -> None:
        """Atomically write the training CSV and the three episode plots."""

        _require_positive_int("smoothing_window", smoothing_window)
        self._ensure_output_dir()
        self._write_csv(
            self._output_dir / "train_episode_metrics.csv",
            index_name="episode",
            samples=self._training_samples,
            extra_fields=None,
        )
        self._write_series_plots(
            samples=self._training_samples,
            index_name="episode",
            prefix="train",
            smoothing_window=smoothing_window,
            series=(
                ("rl_opportunity_loss", "RL opportunity loss (normalized)"),
                ("rl_local_cost", "RL LOCAL execution cost (raw)"),
                ("rl_cross_payment", "RL cross payment (raw)"),
                ("rl_lost_fare", "RL lost fare (raw)"),
                ("platform_profit", "Full platform profit"),
                (
                    "origin_profit",
                    "Origin profit (excluding serving)",
                ),
            ),
        )
        self._write_action_mix_plot(
            samples=self._training_samples,
            index_name="episode",
            prefix="train",
            smoothing_window=smoothing_window,
        )
        self._write_profit_composition_plot(
            samples=self._training_samples,
            index_name="episode",
            prefix="train",
            smoothing_window=smoothing_window,
        )

    def record_evaluation_episode(
        self,
        *,
        after_episode: int,
        steps: tuple[Mapping[str, PlatformMetricValues], ...],
        smoothing_window: int,
    ) -> None:
        """Write one completed evaluation's per-step CSV and plots once."""

        _require_nonnegative_int("after_episode", after_episode)
        _require_positive_int("smoothing_window", smoothing_window)
        if not steps:
            raise ValueError("evaluation steps must not be empty")
        if after_episode in self._evaluation_samples:
            raise ValueError("evaluation episode is already recorded")
        samples = [
            (
                step,
                build_metric_reports(
                    metrics_by_platform,
                    platform_ids=self._platform_ids,
                ),
            )
            for step, metrics_by_platform in enumerate(steps)
        ]
        self._evaluation_samples[after_episode] = samples
        self._ensure_output_dir()
        stem = f"eval_after_episode_{after_episode:06d}"
        self._write_csv(
            self._output_dir / f"{stem}_step_metrics.csv",
            index_name="step",
            samples=samples,
            extra_fields={"after_episode": after_episode},
        )
        self._write_series_plots(
            samples=samples,
            index_name="step",
            prefix=stem,
            smoothing_window=smoothing_window,
            series=(
                ("rl_opportunity_loss", "RL opportunity loss (normalized)"),
                ("rl_local_cost", "RL LOCAL execution cost (raw)"),
                ("rl_cross_payment", "RL cross payment (raw)"),
                ("rl_lost_fare", "RL lost fare (raw)"),
                ("platform_profit", "Full platform profit"),
                (
                    "origin_profit",
                    "Origin profit (excluding serving)",
                ),
            ),
        )
        self._write_action_mix_plot(
            samples=samples,
            index_name="step",
            prefix=stem,
            smoothing_window=smoothing_window,
        )
        self._write_profit_composition_plot(
            samples=samples,
            index_name="step",
            prefix=stem,
            smoothing_window=smoothing_window,
        )
        self._write_revenue_share_plot(
            samples=samples,
            index_name="step",
            prefix=stem,
            smoothing_window=smoothing_window,
        )

    def _ensure_output_dir(self) -> None:
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def _load_training_samples(
        self,
    ) -> list[tuple[int, dict[str, MetricReport]]]:
        path = self._output_dir / "train_episode_metrics.csv"
        if not path.is_file():
            return []
        with path.open(encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            expected_fields = {"episode", "platform_id", *_METRIC_COLUMNS}
            if reader.fieldnames is None:
                raise ValueError("existing training metrics CSV has no header")
            if not expected_fields.issubset(reader.fieldnames):
                # The CSV was written by an older metric schema whose rows
                # cannot populate the current columns; the history restarts
                # and the next flush rewrites the file in the new schema.
                return []
            per_episode: dict[int, dict[str, PlatformMetricValues]] = {}
            for row in reader:
                platform_id = row["platform_id"]
                if platform_id not in self._platform_ids:
                    continue
                episode = int(row["episode"])
                values = PlatformMetricValues(
                    rl_opportunity_loss=float(row["rl_opportunity_loss"]),
                    rl_local_cost=float(row["rl_local_cost"]),
                    rl_cross_payment=float(row["rl_cross_payment"]),
                    rl_lost_fare=float(row["rl_lost_fare"]),
                    platform_profit=float(row["platform_profit"]),
                    decision_count=int(row["decision_count"]),
                    release_count=int(row["release_count"]),
                    local_count=int(row["local_count"]),
                    wait_count=int(row["wait_count"]),
                    local_utility_amount=float(row["local_utility_amount"]),
                    origin_cross_utility_amount=float(
                        row["origin_cross_utility_amount"]
                    ),
                    serving_cross_utility_amount=float(
                        row["serving_cross_utility_amount"]
                    ),
                    dropoff_operational_utility_amount=float(
                        row["dropoff_operational_utility_amount"]
                    ),
                )
                episode_values = per_episode.setdefault(episode, {})
                if platform_id in episode_values:
                    raise ValueError("existing training metrics CSV has duplicate rows")
                episode_values[platform_id] = values
        samples: list[tuple[int, dict[str, MetricReport]]] = []
        for episode, values in per_episode.items():
            if set(values) != set(self._platform_ids):
                raise ValueError("existing training metrics CSV has incomplete episodes")
            samples.append(
                (
                    episode,
                    build_metric_reports(values, platform_ids=self._platform_ids),
                )
            )
        return sorted(samples, key=lambda item: item[0])

    def _write_csv(
        self,
        path: Path,
        *,
        index_name: str,
        samples: Sequence[tuple[int, Mapping[str, MetricReport]]],
        extra_fields: Mapping[str, int] | None,
    ) -> None:
        fieldnames = [index_name]
        if extra_fields is not None:
            fieldnames.extend(extra_fields)
        fieldnames.extend(("platform_id", *_METRIC_COLUMNS))
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            writer = csv.DictWriter(temporary, fieldnames=fieldnames)
            writer.writeheader()
            for sample_index, reports in samples:
                for platform_id in (*self._platform_ids, ALL_PLATFORM_ID):
                    row: dict[str, object] = {
                        index_name: sample_index,
                        "platform_id": platform_id,
                    }
                    if extra_fields is not None:
                        row.update(extra_fields)
                    row.update(reports[platform_id].as_csv_fields())
                    writer.writerow(row)
            temporary_path = Path(temporary.name)
        temporary_path.replace(path)

    def _write_series_plots(
        self,
        *,
        samples: Sequence[tuple[int, Mapping[str, MetricReport]]],
        index_name: str,
        prefix: str,
        smoothing_window: int,
        series: Sequence[tuple[str, str]],
    ) -> None:
        for metric_name, title in series:
            output_path = self._output_dir / (
                f"{prefix}_{metric_name}_by_{index_name}.png"
            )
            self._write_plot(
                output_path=output_path,
                samples=samples,
                metric_name=metric_name,
                title=title,
                index_name=index_name,
                smoothing_window=smoothing_window,
            )

    def _write_action_mix_plot(
        self,
        *,
        samples: Sequence[tuple[int, Mapping[str, MetricReport]]],
        index_name: str,
        prefix: str,
        smoothing_window: int,
    ) -> None:
        """One figure with LOCAL / WAIT / RELEASE rate subplots."""

        output_path = self._output_dir / f"{prefix}_action_mix_by_{index_name}.png"
        figure, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
        x_values = [sample_index for sample_index, _ in samples]
        for axis, (metric_name, title) in zip(
            axes,
            (
                ("local_action_rate", "LOCAL action rate"),
                ("wait_action_rate", "WAIT action rate"),
                ("release_action_rate", "RELEASE action rate"),
            ),
            strict=True,
        ):
            for platform_id in (*self._platform_ids, ALL_PLATFORM_ID):
                values = [
                    float(getattr(reports[platform_id], metric_name))
                    for _, reports in samples
                ]
                mean_values = _rolling_mean(values, smoothing_window)
                axis.plot(
                    x_values,
                    mean_values,
                    linewidth=2.6 if platform_id == ALL_PLATFORM_ID else 2.0,
                    label=platform_id,
                )
            average_values = _average_series(
                samples,
                self._platform_ids,
                lambda report: float(getattr(report, metric_name)),
            )
            axis.plot(
                x_values,
                _rolling_mean(average_values, smoothing_window),
                linewidth=2.6,
                linestyle="--",
                label=AVERAGE_PLATFORM_ID,
            )
            axis.set_title(title)
            axis.set_ylabel(metric_name)
            axis.grid(alpha=0.25)
            axis.legend(ncol=2, fontsize="small")
        axes[-1].set_xlabel(index_name)
        figure.tight_layout()
        self._save_figure(figure, output_path)

    def _write_profit_composition_plot(
        self,
        *,
        samples: Sequence[tuple[int, Mapping[str, MetricReport]]],
        index_name: str,
        prefix: str,
        smoothing_window: int,
    ) -> None:
        """One figure with the four economic profit component subplots.

        The four panels keep the authoritative PnL decomposition visible:
        local net utility (f-c), origin cross utility (f-p), serving cross
        utility (p-c^S), and drop-off operational utility.
        """

        output_path = (
            self._output_dir / f"{prefix}_profit_composition_by_{index_name}.png"
        )
        figure, axes = plt.subplots(4, 1, figsize=(9, 12), sharex=True)
        x_values = [sample_index for sample_index, _ in samples]
        for axis, (metric_name, title) in zip(
            axes,
            (
                (
                    "local_utility_amount",
                    "Local net utility (f - c)",
                ),
                (
                    "origin_cross_utility_amount",
                    "Origin cross utility (f - p)",
                ),
                (
                    "serving_cross_utility_amount",
                    "Serving cross utility (p - c^S)",
                ),
                (
                    "dropoff_operational_utility_amount",
                    "Drop-off operational utility",
                ),
            ),
            strict=True,
        ):
            for platform_id in (*self._platform_ids, ALL_PLATFORM_ID):
                values = [
                    float(
                        getattr(reports[platform_id].values, metric_name)
                    )
                    for _, reports in samples
                ]
                mean_values = _rolling_mean(values, smoothing_window)
                axis.plot(
                    x_values,
                    mean_values,
                    linewidth=2.6 if platform_id == ALL_PLATFORM_ID else 2.0,
                    label=platform_id,
                )
            average_values = _average_series(
                samples,
                self._platform_ids,
                lambda report: float(
                    getattr(report.values, metric_name)
                ),
            )
            axis.plot(
                x_values,
                _rolling_mean(average_values, smoothing_window),
                linewidth=2.6,
                linestyle="--",
                label=AVERAGE_PLATFORM_ID,
            )
            axis.set_title(title)
            axis.set_ylabel(metric_name)
            axis.grid(alpha=0.25)
            axis.legend(ncol=2, fontsize="small")
        axes[-1].set_xlabel(index_name)
        figure.tight_layout()
        self._save_figure(figure, output_path)

    def _write_revenue_share_plot(
        self,
        *,
        samples: Sequence[tuple[int, Mapping[str, MetricReport]]],
        index_name: str,
        prefix: str,
        smoothing_window: int,
    ) -> None:
        """One figure with the two revenue-share subplots."""

        output_path = (
            self._output_dir / f"{prefix}_revenue_share_by_{index_name}.png"
        )
        figure, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
        x_values = [sample_index for sample_index, _ in samples]
        for axis, (metric_name, title) in zip(
            axes,
            (
                ("origin_cross_revenue_share", "Origin cross revenue share"),
                ("cross_economy_revenue_share", "Cross economy revenue share"),
            ),
            strict=True,
        ):
            for platform_id in (*self._platform_ids, ALL_PLATFORM_ID):
                values = [
                    float(getattr(reports[platform_id], metric_name))
                    for _, reports in samples
                ]
                mean_values = _rolling_mean(values, smoothing_window)
                axis.plot(
                    x_values,
                    mean_values,
                    linewidth=2.6 if platform_id == ALL_PLATFORM_ID else 2.0,
                    label=platform_id,
                )
            average_values = _average_series(
                samples,
                self._platform_ids,
                lambda report: float(getattr(report, metric_name)),
            )
            axis.plot(
                x_values,
                _rolling_mean(average_values, smoothing_window),
                linewidth=2.6,
                linestyle="--",
                label=AVERAGE_PLATFORM_ID,
            )
            axis.set_title(title)
            axis.set_ylabel(metric_name)
            axis.grid(alpha=0.25)
            axis.legend(ncol=2, fontsize="small")
        axes[-1].set_xlabel(index_name)
        figure.tight_layout()
        self._save_figure(figure, output_path)

    def _write_plot(
        self,
        *,
        output_path: Path,
        samples: Sequence[tuple[int, Mapping[str, MetricReport]]],
        metric_name: str,
        title: str,
        index_name: str,
        smoothing_window: int,
    ) -> None:
        figure, axis = plt.subplots(figsize=(9, 5))
        x_values = [sample_index for sample_index, _ in samples]
        def _extract(report: MetricReport) -> float:
            if hasattr(report, metric_name):
                return float(getattr(report, metric_name))
            return float(getattr(report.values, metric_name))

        for platform_id in (*self._platform_ids, ALL_PLATFORM_ID):
            values = [
                _extract(reports[platform_id])
                for _, reports in samples
            ]
            mean_values = _rolling_mean(values, smoothing_window)
            is_all = platform_id == ALL_PLATFORM_ID
            axis.plot(
                x_values,
                values,
                alpha=0.25,
                linewidth=1.0,
                label=f"{platform_id} raw",
            )
            axis.plot(
                x_values,
                mean_values,
                linewidth=2.6 if is_all else 2.0,
                label=platform_id,
            )
        average_values = _average_series(
            samples,
            self._platform_ids,
            _extract,
        )
        axis.plot(
            x_values,
            _rolling_mean(average_values, smoothing_window),
            linewidth=2.6,
            linestyle="--",
            label=AVERAGE_PLATFORM_ID,
        )
        axis.set_title(title)
        axis.set_xlabel(index_name)
        axis.set_ylabel(metric_name)
        axis.grid(alpha=0.25)
        axis.legend(ncol=2, fontsize="small")
        figure.tight_layout()
        self._save_figure(figure, output_path)

    @staticmethod
    def _save_figure(figure: object, output_path: Path) -> None:
        with NamedTemporaryFile(
            mode="wb",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp.png",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        try:
            figure.savefig(temporary_path, dpi=140)
            temporary_path.replace(output_path)
        finally:
            plt.close(figure)
            if temporary_path.exists():
                temporary_path.unlink()


def _report_for_values(values: PlatformMetricValues) -> MetricReport:
    local_positive = max(0.0, float(values.local_utility_amount))
    origin_positive = max(0.0, float(values.origin_cross_utility_amount))
    serving_positive = max(0.0, float(values.serving_cross_utility_amount))
    dropoff_positive = max(
        0.0,
        float(values.dropoff_operational_utility_amount),
    )
    return MetricReport(
        values=values,
        origin_cross_revenue_numerator=origin_positive,
        origin_cross_revenue_denominator=local_positive + origin_positive,
        cross_economy_revenue_numerator=origin_positive + serving_positive,
        cross_economy_revenue_denominator=(
            local_positive + origin_positive + serving_positive + dropoff_positive
        ),
    )


def _rolling_mean(
    values: Sequence[float],
    window: int,
) -> list[float]:
    means: list[float] = []
    for position in range(len(values)):
        start = max(0, position - window + 1)
        subset = values[start : position + 1]
        means.append(sum(subset) / len(subset))
    return means


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0.0:
        return 0.0
    return numerator / denominator


def _validate_platform_ids(platform_ids: Sequence[str]) -> tuple[str, ...]:
    normalized_ids = tuple(platform_ids)
    if not normalized_ids or any(not isinstance(value, str) or not value for value in normalized_ids):
        raise ValueError("platform_ids must be non-empty platform ID strings")
    if len(set(normalized_ids)) != len(normalized_ids):
        raise ValueError("platform_ids must be unique")
    if ALL_PLATFORM_ID in normalized_ids:
        raise ValueError("platform_ids cannot include ALL")
    return normalized_ids


def _require_nonnegative_int(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _require_positive_int(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
