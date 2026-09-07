"""Metric contracts and aggregation for algorithm-independent experiments."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import fsum, isfinite, sqrt
from types import MappingProxyType
from typing import Any, Mapping, Sequence


class AlgorithmStatus(str, Enum):
    """Availability state for one numeric algorithm result."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


def _algorithm_status(value: AlgorithmStatus | str) -> AlgorithmStatus:
    try:
        return value if isinstance(value, AlgorithmStatus) else AlgorithmStatus(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "algorithm status must be 'available' or 'unavailable'"
        ) from error


def _finite(name: str, value: float | int) -> float:
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _optional_nonnegative_int(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer or None")
    return value


@dataclass(frozen=True, slots=True)
class PlatformMetricSample:
    """One cumulative platform sample, normally emitted after a batch/step."""

    timestamp_s: float
    step_index: int
    total_profit: float
    local_profit: float
    origin_cross_profit: float
    serving_cross_profit: float
    matched_orders: int | None = None
    total_orders: int | None = None
    batch_processing_time_s: float | None = None
    matched_success_fare: float = 0.0

    def __post_init__(self) -> None:
        if _finite("timestamp_s", self.timestamp_s) < 0:
            raise ValueError("timestamp_s must be non-negative")
        if type(self.step_index) is not int or self.step_index < 0:
            raise ValueError("step_index must be a non-negative integer")
        for name in (
            "total_profit",
            "local_profit",
            "origin_cross_profit",
            "serving_cross_profit",
        ):
            _finite(name, getattr(self, name))
        _optional_nonnegative_int("matched_orders", self.matched_orders)
        _optional_nonnegative_int("total_orders", self.total_orders)
        if (
            self.matched_orders is not None
            and self.total_orders is not None
            and self.matched_orders > self.total_orders
        ):
            raise ValueError("matched_orders cannot exceed total_orders")
        if self.batch_processing_time_s is not None:
            if _finite("batch_processing_time_s", self.batch_processing_time_s) < 0:
                raise ValueError("batch_processing_time_s must be non-negative")
        if _finite("matched_success_fare", self.matched_success_fare) < 0:
            raise ValueError("matched_success_fare must be non-negative")

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any],
        *,
        step_index: int = 0,
    ) -> PlatformMetricSample:
        """Accept the canonical names plus existing ledger-style aliases."""

        def first(*names: str, default: Any = None) -> Any:
            for name in names:
                if name in value:
                    return value[name]
            return default

        local = float(
            first("local_profit", "local_utility_amount", default=0.0)
        )
        origin = float(
            first(
                "origin_cross_profit",
                "origin_cross_utility_amount",
                default=0.0,
            )
        )
        serving = float(
            first(
                "serving_cross_profit",
                "serving_cross_utility_amount",
                default=0.0,
            )
        )
        total = first("total_profit", "platform_profit", default=None)
        if total is None:
            total = local + origin + serving
        timestamp = first(
            "timestamp_s",
            "time_s",
            "current_time_s",
            "timestamp",
            default=step_index,
        )
        bpt = first(
            "batch_processing_time_s",
            "decision_time_s",
            "BPT",
            "bpt",
            default=None,
        )
        bpt_ms = first("batch_processing_time_ms", "decision_time_ms", default=None)
        if bpt is None and bpt_ms is not None:
            bpt = float(bpt_ms) / 1000.0
        matched_success_fare = first(
            "matched_success_fare",
            "matched_fare",
            "successful_fare",
            default=0.0,
        )
        if matched_success_fare is None:
            matched_success_fare = 0.0
        return cls(
            timestamp_s=float(timestamp),
            step_index=int(first("step_index", "step", default=step_index)),
            total_profit=float(total),
            local_profit=local,
            origin_cross_profit=origin,
            serving_cross_profit=serving,
            matched_orders=first(
                "matched_orders",
                "answered_orders",
                "matched_count",
                default=None,
            ),
            total_orders=first(
                "total_orders",
                "all_orders",
                "parcel_count",
                default=None,
            ),
            batch_processing_time_s=None if bpt is None else float(bpt),
            matched_success_fare=float(matched_success_fare),
        )

    @property
    def op(self) -> float:
        """Return the cumulative platform profit."""

        return float(self.total_profit)

    @property
    def ar(self) -> float:
        """Return the cumulative platform answer rate."""

        if self.matched_orders is None or not self.total_orders:
            return 0.0
        return float(self.matched_orders) / float(self.total_orders)

    @property
    def bpt(self) -> float:
        """Return batch processing time in seconds, or zero when absent."""

        return (
            0.0
            if self.batch_processing_time_s is None
            else float(self.batch_processing_time_s)
        )

    def to_dict(self) -> dict[str, float | int | None]:
        return {
            "timestamp_s": float(self.timestamp_s),
            "step_index": self.step_index,
            "total_profit": float(self.total_profit),
            "local_profit": float(self.local_profit),
            "origin_cross_profit": float(self.origin_cross_profit),
            "serving_cross_profit": float(self.serving_cross_profit),
            "matched_orders": self.matched_orders,
            "total_orders": self.total_orders,
            "batch_processing_time_s": (
                None
                if self.batch_processing_time_s is None
                else float(self.batch_processing_time_s)
            ),
            "matched_success_fare": float(self.matched_success_fare),
            "op": self.op,
            "ar": self.ar,
            "bpt": self.bpt,
        }


def _percentile(values: Sequence[float], percentile: float) -> float:
    """Return a deterministic linearly interpolated percentile."""

    if not values:
        return 0.0
    ordered = tuple(sorted(float(value) for value in values))
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


@dataclass(frozen=True, slots=True)
class BatchTimeStatistics:
    """Batch processing statistics in milliseconds per platform-batch."""

    count: int
    sum_ms: float
    mean_ms: float
    median_ms: float
    p95_ms: float

    @classmethod
    def from_seconds(cls, values: Sequence[float]) -> "BatchTimeStatistics":
        milliseconds = tuple(float(value) * 1000.0 for value in values)
        if any(value < 0 or not isfinite(value) for value in milliseconds):
            raise ValueError("batch processing times must be finite and non-negative")
        count = len(milliseconds)
        if not count:
            return cls(0, 0.0, 0.0, 0.0, 0.0)
        total = fsum(milliseconds)
        return cls(
            count=count,
            sum_ms=total,
            mean_ms=total / count,
            median_ms=_percentile(milliseconds, 0.5),
            p95_ms=_percentile(milliseconds, 0.95),
        )

    def to_dict(self) -> dict[str, float | int]:
        return {
            "batch_processing_time_sum_ms": float(self.sum_ms),
            "batch_processing_time_mean_ms": float(self.mean_ms),
            "batch_processing_time_median_ms": float(self.median_ms),
            "batch_processing_time_p95_ms": float(self.p95_ms),
            "batch_processing_time_count": self.count,
        }


@dataclass(frozen=True, slots=True)
class AlgorithmResult:
    """Raw strategy output accepted by the experiment orchestrator."""

    method: str
    platform_series: Mapping[str, Sequence[PlatformMetricSample | Mapping[str, Any]]] = ()
    matched_orders: int | None = None
    total_orders: int | None = None
    batch_processing_time_s: float | None = None
    metadata: Mapping[str, Any] = ()
    status: AlgorithmStatus | str = AlgorithmStatus.AVAILABLE
    reason: str | None = None

    def __post_init__(self) -> None:
        if not self.method:
            raise ValueError("algorithm result method must be non-empty")
        status = _algorithm_status(self.status)
        if status is AlgorithmStatus.UNAVAILABLE:
            if self.reason is None or not str(self.reason).strip():
                raise ValueError("unavailable algorithm results require a reason")
            if self.platform_series:
                raise ValueError(
                    "unavailable algorithm results cannot contain numeric series"
                )
        object.__setattr__(self, "status", status)
        object.__setattr__(
            self,
            "reason",
            None if self.reason is None else str(self.reason),
        )
        normalized: dict[str, tuple[PlatformMetricSample, ...]] = {}
        for platform_id, values in dict(self.platform_series).items():
            if not platform_id:
                raise ValueError("platform IDs must be non-empty")
            samples = tuple(
                item
                if isinstance(item, PlatformMetricSample)
                else PlatformMetricSample.from_mapping(item, step_index=index)
                for index, item in enumerate(values)
            )
            if any(
                right.step_index < left.step_index
                for left, right in zip(samples, samples[1:])
            ):
                raise ValueError("platform samples must be ordered by step_index")
            for field in (
                "matched_orders",
                "total_orders",
                "matched_success_fare",
            ):
                cumulative_values = [
                    getattr(sample, field)
                    for sample in samples
                    if getattr(sample, field) is not None
                ]
                if any(
                    right < left
                    for left, right in zip(cumulative_values, cumulative_values[1:])
                ):
                    raise ValueError(
                        f"cumulative {field} must be non-decreasing"
                    )
            normalized[platform_id] = samples
        object.__setattr__(self, "platform_series", MappingProxyType(dict(sorted(normalized.items()))))
        object.__setattr__(self, "matched_orders", _optional_nonnegative_int("matched_orders", self.matched_orders))
        object.__setattr__(self, "total_orders", _optional_nonnegative_int("total_orders", self.total_orders))
        if (
            self.matched_orders is not None
            and self.total_orders is not None
            and self.matched_orders > self.total_orders
        ):
            raise ValueError("matched_orders cannot exceed total_orders")
        if self.batch_processing_time_s is not None:
            if _finite("batch_processing_time_s", self.batch_processing_time_s) < 0:
                raise ValueError("batch_processing_time_s must be non-negative")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def is_available(self) -> bool:
        """Whether this result contains usable numeric metrics."""
        return _algorithm_status(self.status) is AlgorithmStatus.AVAILABLE

    @property
    def status_value(self) -> str:
        """Return the canonical serialized availability value."""
        return _algorithm_status(self.status).value

    def to_dict(self) -> dict[str, Any]:
        """Serialize status first and omit numeric values when unavailable."""
        payload: dict[str, Any] = {
            "method": self.method,
            "status": self.status_value,
            "reason": self.reason,
            "metadata": dict(self.metadata),
        }
        if not self.is_available:
            return payload
        payload.update(
            {
                "platform_series": {
                    platform_id: [sample.to_dict() for sample in samples]
                    for platform_id, samples in self.platform_series.items()
                },
                "matched_orders": self.matched_orders,
                "total_orders": self.total_orders,
                "batch_processing_time_s": self.batch_processing_time_s,
            }
        )
        return payload

    @classmethod
    def from_payload(
        cls,
        method: str,
        payload: AlgorithmResult | Mapping[str, Any],
    ) -> AlgorithmResult:
        """Normalize a callback payload without importing any baseline module."""

        if isinstance(payload, cls):
            if payload.method == method:
                return payload
            return cls(
                method=method,
                platform_series=payload.platform_series,
                matched_orders=payload.matched_orders,
                total_orders=payload.total_orders,
                batch_processing_time_s=payload.batch_processing_time_s,
                metadata=payload.metadata,
                status=payload.status,
                reason=payload.reason,
            )
        if not isinstance(payload, Mapping):
            raise TypeError("algorithm runner must return AlgorithmResult or mapping")
        nested = payload.get("metrics")
        source = nested if isinstance(nested, Mapping) else payload
        status = _algorithm_status(
            source.get("status", payload.get("status", AlgorithmStatus.AVAILABLE))
        )
        reason = source.get("reason", payload.get("reason"))
        if status is AlgorithmStatus.UNAVAILABLE:
            return cls(
                method=method,
                metadata=source.get("metadata", payload.get("metadata", {})),
                status=status,
                reason=reason,
            )
        series = source.get(
            "platform_series",
            source.get("platform_metrics", source.get("time_series", {})),
        )
        if not series and isinstance(source.get("platform_profit_breakdowns"), Mapping):
            def breakdown_value(breakdown: Any, *names: str) -> float:
                if isinstance(breakdown, Mapping):
                    for name in names:
                        if name in breakdown:
                            return float(breakdown[name])
                    return 0.0
                for name in names:
                    value = getattr(breakdown, name, None)
                    if value is not None:
                        return float(value)
                return 0.0

            series = {
                platform_id: [
                    {
                        "total_profit": breakdown_value(
                            breakdown,
                            "total_profit",
                            "total",
                        ),
                        "local_profit": breakdown_value(
                            breakdown,
                            "local_profit",
                            "local_utility_amount",
                        ),
                        "origin_cross_profit": breakdown_value(
                            breakdown,
                            "origin_cross_profit",
                            "origin_cross_utility_amount",
                        ),
                        "serving_cross_profit": breakdown_value(
                            breakdown,
                            "serving_cross_profit",
                            "serving_cross_utility_amount",
                        ),
                    }
                ]
                for platform_id, breakdown in source["platform_profit_breakdowns"].items()
            }
        batch_time_s = source.get(
            "batch_processing_time_s",
            source.get("BPT", source.get("bpt")),
        )
        if batch_time_s is None and source.get("batch_processing_time_ms") is not None:
            batch_time_s = float(source["batch_processing_time_ms"]) / 1000.0
        return cls(
            method=method,
            platform_series=series or {},
            matched_orders=source.get(
                "matched_orders", source.get("answered_orders", source.get("matched_count"))
            ),
            total_orders=source.get(
                "total_orders", source.get("all_orders", source.get("parcel_count"))
            ),
            batch_processing_time_s=batch_time_s,
            metadata=source.get("metadata", payload.get("metadata", {})),
            status=status,
            reason=reason,
        )

    @classmethod
    def from_dict(
        cls,
        method: str,
        payload: Mapping[str, Any],
    ) -> AlgorithmResult:
        """Reconstruct a raw result from a worker-owned JSON object."""

        return cls.from_payload(method, payload)


@dataclass(frozen=True, slots=True)
class PlatformAggregate:
    platform_id: str
    total_profit: float
    local_profit: float
    origin_cross_profit: float
    serving_cross_profit: float
    batch_processing_time_s: float
    batch_processing_time_sum_ms: float = 0.0
    batch_processing_time_mean_ms: float = 0.0
    batch_processing_time_median_ms: float = 0.0
    batch_processing_time_p95_ms: float = 0.0
    batch_processing_time_count: int = 0
    matched_orders: int = 0
    total_orders: int = 0
    matched_success_fare: float = 0.0

    @property
    def op(self) -> float:
        return float(self.total_profit)

    @property
    def ar(self) -> float:
        if not self.total_orders:
            return 0.0
        return float(self.matched_orders) / float(self.total_orders)

    @property
    def bpt(self) -> float:
        return float(self.batch_processing_time_s)

    def to_dict(self) -> dict[str, float | str]:
        return {
            "platform_id": self.platform_id,
            "total_profit": float(self.total_profit),
            "local_profit": float(self.local_profit),
            "origin_cross_profit": float(self.origin_cross_profit),
            "serving_cross_profit": float(self.serving_cross_profit),
            "batch_processing_time_s": float(self.batch_processing_time_s),
            "batch_processing_time_sum_ms": float(self.batch_processing_time_sum_ms),
            "batch_processing_time_mean_ms": float(self.batch_processing_time_mean_ms),
            "batch_processing_time_median_ms": float(
                self.batch_processing_time_median_ms
            ),
            "batch_processing_time_p95_ms": float(self.batch_processing_time_p95_ms),
            "batch_processing_time_count": self.batch_processing_time_count,
            "matched_orders": self.matched_orders,
            "total_orders": self.total_orders,
            "matched_success_fare": float(self.matched_success_fare),
            "op": self.op,
            "ar": self.ar,
            "bpt": self.bpt,
        }


@dataclass(frozen=True, slots=True)
class AggregatedAlgorithmResult:
    """Normalized OP/AR/BPT plus immutable platform time-series."""

    method: str
    overall_profit: float
    answer_rate: float
    batch_processing_time_s: float
    matched_orders: int
    total_orders: int
    platform_aggregates: Mapping[str, PlatformAggregate]
    platform_series: Mapping[str, tuple[PlatformMetricSample, ...]]
    metadata: Mapping[str, Any]
    batch_processing_time_sum_ms: float = 0.0
    batch_processing_time_mean_ms: float = 0.0
    batch_processing_time_median_ms: float = 0.0
    batch_processing_time_p95_ms: float = 0.0
    batch_processing_time_count: int = 0
    status: AlgorithmStatus | str = AlgorithmStatus.AVAILABLE
    reason: str | None = None

    @property
    def is_available(self) -> bool:
        """Whether this result contains usable numeric metrics."""
        return _algorithm_status(self.status) is AlgorithmStatus.AVAILABLE

    @property
    def status_value(self) -> str:
        """Return the canonical serialized availability value."""
        return _algorithm_status(self.status).value

    @property
    def avg_op(self) -> float:
        """Return the arithmetic mean of final platform profits."""

        if not self.platform_aggregates:
            return 0.0
        return float(self.overall_profit) / len(self.platform_aggregates)

    def to_dict(
        self,
        *,
        include_platform_series: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "method": self.method,
            "status": self.status_value,
            "reason": self.reason,
            "metadata": dict(self.metadata),
        }
        if not self.is_available:
            return payload
        payload.update(
            {
                "overall_profit": float(self.overall_profit),
                "avg_op": self.avg_op,
                "answer_rate": float(self.answer_rate),
                "batch_processing_time_s": float(self.batch_processing_time_s),
                "batch_processing_time_sum_ms": float(
                    self.batch_processing_time_sum_ms
                ),
                "batch_processing_time_mean_ms": float(
                    self.batch_processing_time_mean_ms
                ),
                "batch_processing_time_median_ms": float(
                    self.batch_processing_time_median_ms
                ),
                "batch_processing_time_p95_ms": float(
                    self.batch_processing_time_p95_ms
                ),
                "batch_processing_time_count": self.batch_processing_time_count,
                "matched_orders": self.matched_orders,
                "total_orders": self.total_orders,
                "platform_aggregates": {
                    platform_id: aggregate.to_dict()
                    for platform_id, aggregate in self.platform_aggregates.items()
                },
            }
        )
        if include_platform_series:
            payload["platform_series"] = {
                platform_id: [sample.to_dict() for sample in samples]
                for platform_id, samples in self.platform_series.items()
            }
        return payload

    @classmethod
    def from_payload(
        cls,
        method: str,
        payload: AggregatedAlgorithmResult | Mapping[str, Any],
    ) -> AggregatedAlgorithmResult:
        """Rebuild canonical metrics from a plain worker result payload.

        The raw ``AlgorithmResult`` remains the source of truth.  Recomputing
        here intentionally preserves the existing OP/AR/BPT aggregation
        semantics instead of trusting duplicated display-only scalar fields in
        a JSON document.
        """

        if isinstance(payload, cls):
            if payload.method == method:
                return payload
            raise ValueError(
                f"aggregated result method differs: {payload.method!r} != {method!r}"
            )
        if not isinstance(payload, Mapping):
            raise TypeError("aggregated result payload must be a mapping")
        if "overall_profit" in payload or "platform_aggregates" in payload:
            return cls._from_compact_payload(method, payload)
        return aggregate_algorithm_result(
            AlgorithmResult.from_payload(method, payload)
        )

    @classmethod
    def _from_compact_payload(
        cls,
        method: str,
        payload: Mapping[str, Any],
    ) -> AggregatedAlgorithmResult:
        """Rebuild a display/aggregate payload without a raw time series."""

        payload_method = payload.get("method", method)
        if payload_method != method:
            raise ValueError(
                f"aggregated result method differs: {payload_method!r} != {method!r}"
            )
        status = _algorithm_status(payload.get("status", AlgorithmStatus.AVAILABLE))
        metadata = payload.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise TypeError("aggregated result metadata must be a mapping")
        reason = payload.get("reason")
        if status is AlgorithmStatus.UNAVAILABLE:
            return cls(
                method=method,
                overall_profit=0.0,
                answer_rate=0.0,
                batch_processing_time_s=0.0,
                matched_orders=0,
                total_orders=0,
                platform_aggregates=MappingProxyType({}),
                platform_series=MappingProxyType({}),
                metadata=metadata,
                status=status,
                reason=reason,
            )

        required = (
            "overall_profit",
            "answer_rate",
            "batch_processing_time_s",
            "batch_processing_time_sum_ms",
            "batch_processing_time_mean_ms",
            "batch_processing_time_median_ms",
            "batch_processing_time_p95_ms",
            "batch_processing_time_count",
            "matched_orders",
            "total_orders",
            "platform_aggregates",
        )
        missing = [name for name in required if name not in payload]
        if missing:
            raise ValueError(
                f"compact aggregated result is missing fields: {missing}"
            )
        aggregate_payload = payload["platform_aggregates"]
        if not isinstance(aggregate_payload, Mapping):
            raise TypeError("platform_aggregates must be a mapping")
        platform_aggregates: dict[str, PlatformAggregate] = {}
        aggregate_fields = (
            "total_profit",
            "local_profit",
            "origin_cross_profit",
            "serving_cross_profit",
            "batch_processing_time_s",
            "batch_processing_time_sum_ms",
            "batch_processing_time_mean_ms",
            "batch_processing_time_median_ms",
            "batch_processing_time_p95_ms",
            "batch_processing_time_count",
        )
        for platform_id, value in aggregate_payload.items():
            if type(platform_id) is not str or not platform_id:
                raise ValueError("platform aggregate IDs must be non-empty strings")
            if not isinstance(value, Mapping):
                raise TypeError("platform aggregate values must be mappings")
            if any(field not in value for field in aggregate_fields):
                raise ValueError(
                    f"platform aggregate is missing fields: {platform_id}"
                )
            platform_aggregates[platform_id] = PlatformAggregate(
                platform_id=platform_id,
                total_profit=float(value["total_profit"]),
                local_profit=float(value["local_profit"]),
                origin_cross_profit=float(value["origin_cross_profit"]),
                serving_cross_profit=float(value["serving_cross_profit"]),
                batch_processing_time_s=float(
                    value["batch_processing_time_s"]
                ),
                batch_processing_time_sum_ms=float(
                    value["batch_processing_time_sum_ms"]
                ),
                batch_processing_time_mean_ms=float(
                    value["batch_processing_time_mean_ms"]
                ),
                batch_processing_time_median_ms=float(
                    value["batch_processing_time_median_ms"]
                ),
                batch_processing_time_p95_ms=float(
                    value["batch_processing_time_p95_ms"]
                ),
                batch_processing_time_count=int(
                    value["batch_processing_time_count"]
                ),
                matched_orders=int(value.get("matched_orders", 0)),
                total_orders=int(value.get("total_orders", 0)),
                matched_success_fare=float(
                    value.get("matched_success_fare", 0.0)
                ),
            )

        series_payload = payload.get("platform_series", {})
        if not isinstance(series_payload, Mapping):
            raise TypeError("platform_series must be a mapping")
        platform_series = {
            platform_id: tuple(
                sample
                if isinstance(sample, PlatformMetricSample)
                else PlatformMetricSample.from_mapping(sample, step_index=index)
                for index, sample in enumerate(samples)
            )
            for platform_id, samples in series_payload.items()
        }
        return cls(
            method=method,
            overall_profit=float(payload["overall_profit"]),
            answer_rate=float(payload["answer_rate"]),
            batch_processing_time_s=float(payload["batch_processing_time_s"]),
            matched_orders=int(payload["matched_orders"]),
            total_orders=int(payload["total_orders"]),
            platform_aggregates=MappingProxyType(
                dict(sorted(platform_aggregates.items()))
            ),
            platform_series=MappingProxyType(dict(sorted(platform_series.items()))),
            metadata=metadata,
            batch_processing_time_sum_ms=float(
                payload["batch_processing_time_sum_ms"]
            ),
            batch_processing_time_mean_ms=float(
                payload["batch_processing_time_mean_ms"]
            ),
            batch_processing_time_median_ms=float(
                payload["batch_processing_time_median_ms"]
            ),
            batch_processing_time_p95_ms=float(
                payload["batch_processing_time_p95_ms"]
            ),
            batch_processing_time_count=int(
                payload["batch_processing_time_count"]
            ),
            status=status,
            reason=reason,
        )

    @classmethod
    def from_dict(
        cls,
        method: str,
        payload: Mapping[str, Any],
    ) -> AggregatedAlgorithmResult:
        """Alias for reconstructing metrics from a decoded JSON object."""

        return cls.from_payload(method, payload)


def aggregate_algorithm_result(result: AlgorithmResult) -> AggregatedAlgorithmResult:
    """Compute OP, AR and BPT from the same canonical platform samples."""

    if result.status is AlgorithmStatus.UNAVAILABLE:
        return AggregatedAlgorithmResult(
            method=result.method,
            overall_profit=0.0,
            answer_rate=0.0,
            batch_processing_time_s=0.0,
            matched_orders=0,
            total_orders=0,
            platform_aggregates=MappingProxyType({}),
            platform_series=MappingProxyType({}),
            metadata=result.metadata,
            status=AlgorithmStatus.UNAVAILABLE,
            reason=result.reason,
        )

    platform_aggregates: dict[str, PlatformAggregate] = {}
    matched_values: list[int] = []
    total_values: list[int] = []
    all_batch_times_s: list[float] = []
    for platform_id, samples in result.platform_series.items():
        if not samples:
            continue
        final = samples[-1]
        bpt_values = tuple(
            sample.batch_processing_time_s
            for sample in samples
            if sample.batch_processing_time_s is not None
        )
        all_batch_times_s.extend(bpt_values)
        platform_bpt = BatchTimeStatistics.from_seconds(bpt_values)
        platform_aggregates[platform_id] = PlatformAggregate(
            platform_id=platform_id,
            total_profit=final.total_profit,
            local_profit=final.local_profit,
            origin_cross_profit=final.origin_cross_profit,
            serving_cross_profit=final.serving_cross_profit,
            batch_processing_time_s=platform_bpt.mean_ms / 1000.0,
            batch_processing_time_sum_ms=platform_bpt.sum_ms,
            batch_processing_time_mean_ms=platform_bpt.mean_ms,
            batch_processing_time_median_ms=platform_bpt.median_ms,
            batch_processing_time_p95_ms=platform_bpt.p95_ms,
            batch_processing_time_count=platform_bpt.count,
            matched_orders=(
                0 if final.matched_orders is None else final.matched_orders
            ),
            total_orders=(
                0 if final.total_orders is None else final.total_orders
            ),
            matched_success_fare=final.matched_success_fare,
        )
        if final.matched_orders is not None:
            matched_values.append(final.matched_orders)
        if final.total_orders is not None:
            total_values.append(final.total_orders)
    matched = result.matched_orders if result.matched_orders is not None else sum(matched_values)
    total = result.total_orders if result.total_orders is not None else sum(total_values)
    overall_profit = fsum(
        aggregate.local_profit
        + aggregate.origin_cross_profit
        + aggregate.serving_cross_profit
        for aggregate in platform_aggregates.values()
    )
    if not all_batch_times_s and result.batch_processing_time_s is not None:
        # A scalar callback result is retained as one observation when a runner
        # does not expose its per-batch samples.
        all_batch_times_s.append(float(result.batch_processing_time_s))
    batch_stats = BatchTimeStatistics.from_seconds(all_batch_times_s)
    return AggregatedAlgorithmResult(
        method=result.method,
        overall_profit=overall_profit,
        answer_rate=(float(matched) / total if total else 0.0),
        batch_processing_time_s=batch_stats.mean_ms / 1000.0,
        matched_orders=matched,
        total_orders=total,
        platform_aggregates=MappingProxyType(dict(sorted(platform_aggregates.items()))),
        platform_series=result.platform_series,
        metadata=result.metadata,
        batch_processing_time_sum_ms=batch_stats.sum_ms,
        batch_processing_time_mean_ms=batch_stats.mean_ms,
        batch_processing_time_median_ms=batch_stats.median_ms,
        batch_processing_time_p95_ms=batch_stats.p95_ms,
        batch_processing_time_count=batch_stats.count,
    )


def aggregate_algorithm_results(
    results: Sequence[AggregatedAlgorithmResult],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> AggregatedAlgorithmResult:
    """Average one algorithm across independent master-seed results."""

    resolved = tuple(results)
    if not resolved:
        raise ValueError("at least one algorithm result is required")
    if len(resolved) == 1 and metadata is None:
        return resolved[0]
    method = resolved[0].method
    if any(result.method != method for result in resolved):
        raise ValueError("cannot aggregate different algorithm methods")
    statuses = {_algorithm_status(result.status) for result in resolved}
    if len(statuses) > 1:
        # A missing optional algorithm (for example, FLTA without a usable
        # checkpoint) must not discard successful seeds.  Aggregate the
        # available observations and retain the unavailable observations as
        # explicit metadata so callers can report a partial run honestly.
        available = tuple(
            result
            for result in resolved
            if _algorithm_status(result.status) is AlgorithmStatus.AVAILABLE
        )
        unavailable = tuple(
            result
            for result in resolved
            if _algorithm_status(result.status) is AlgorithmStatus.UNAVAILABLE
        )
        partial_metadata: dict[str, Any] = dict(available[0].metadata)
        partial_metadata.update(
            {
                "seed_count": len(resolved),
                "available_seed_count": len(available),
                "unavailable_seed_count": len(unavailable),
                "aggregate": "mean",
                "unavailable_results": [
                    {
                        "reason": result.reason or "algorithm unavailable",
                        "metadata": dict(result.metadata),
                    }
                    for result in unavailable
                ],
            }
        )
        if metadata is not None:
            partial_metadata.update(metadata)
        return aggregate_algorithm_results(available, metadata=partial_metadata)
    if statuses == {AlgorithmStatus.UNAVAILABLE}:
        aggregate_metadata = dict(resolved[0].metadata)
        aggregate_metadata.update(
            {"seed_count": len(resolved), "aggregate": "unavailable"}
        )
        if metadata is not None:
            aggregate_metadata.update(metadata)
        reasons = tuple(
            dict.fromkeys(
                str(result.reason)
                for result in resolved
                if result.reason
            )
        )
        return AggregatedAlgorithmResult(
            method=method,
            overall_profit=0.0,
            answer_rate=0.0,
            batch_processing_time_s=0.0,
            matched_orders=0,
            total_orders=0,
            platform_aggregates=MappingProxyType({}),
            platform_series=MappingProxyType({}),
            metadata=aggregate_metadata,
            status=AlgorithmStatus.UNAVAILABLE,
            reason="; ".join(reasons) or "algorithm unavailable",
        )

    def mean(values: Sequence[float]) -> float:
        return fsum(float(value) for value in values) / len(values)

    platform_ids = tuple(
        sorted(
            {
                platform_id
                for result in resolved
                for platform_id in result.platform_series
            }
        )
    )
    platform_series: dict[str, tuple[PlatformMetricSample, ...]] = {}
    platform_aggregates: dict[str, PlatformAggregate] = {}
    for platform_id in platform_ids:
        sample_lists = [
            result.platform_series.get(platform_id, ()) for result in resolved
        ]
        nonempty = [samples for samples in sample_lists if samples]
        if not nonempty:
            continue
        sample_count = min(len(samples) for samples in nonempty)
        samples: list[PlatformMetricSample] = []
        for index in range(sample_count):
            aligned = [samples[index] for samples in nonempty]
            matched_values = [
                sample.matched_orders
                for sample in aligned
                if sample.matched_orders is not None
            ]
            total_values = [
                sample.total_orders
                for sample in aligned
                if sample.total_orders is not None
            ]
            matched = (
                None if not matched_values else int(round(mean(matched_values)))
            )
            total = (
                None if not total_values else int(round(mean(total_values)))
            )
            if matched is not None and total is not None:
                if matched > total:
                    raise ValueError(
                        "aggregated matched_orders cannot exceed total_orders"
                    )
            bpt_values = [
                sample.batch_processing_time_s
                for sample in aligned
                if sample.batch_processing_time_s is not None
            ]
            local = mean([sample.local_profit for sample in aligned])
            origin = mean([sample.origin_cross_profit for sample in aligned])
            serving = mean([sample.serving_cross_profit for sample in aligned])
            matched_success_fare = mean(
                [sample.matched_success_fare for sample in aligned]
            )
            samples.append(
                PlatformMetricSample(
                    timestamp_s=mean([sample.timestamp_s for sample in aligned]),
                    step_index=index,
                    total_profit=fsum((local, origin, serving)),
                    local_profit=local,
                    origin_cross_profit=origin,
                    serving_cross_profit=serving,
                    matched_orders=matched,
                    total_orders=total,
                    batch_processing_time_s=(
                        None if not bpt_values else mean(bpt_values)
                    ),
                    matched_success_fare=matched_success_fare,
                )
            )
        platform_series[platform_id] = tuple(samples)

        source_aggregates = [
            result.platform_aggregates[platform_id]
            for result in resolved
            if platform_id in result.platform_aggregates
        ]
        if source_aggregates:
            platform_aggregates[platform_id] = PlatformAggregate(
                platform_id=platform_id,
                total_profit=mean(
                    [aggregate.total_profit for aggregate in source_aggregates]
                ),
                local_profit=mean(
                    [aggregate.local_profit for aggregate in source_aggregates]
                ),
                origin_cross_profit=mean(
                    [
                        aggregate.origin_cross_profit
                        for aggregate in source_aggregates
                    ]
                ),
                serving_cross_profit=mean(
                    [
                        aggregate.serving_cross_profit
                        for aggregate in source_aggregates
                    ]
                ),
                batch_processing_time_s=mean(
                    [
                        aggregate.batch_processing_time_s
                        for aggregate in source_aggregates
                    ]
                ),
                batch_processing_time_sum_ms=mean(
                    [
                        aggregate.batch_processing_time_sum_ms
                        for aggregate in source_aggregates
                    ]
                ),
                batch_processing_time_mean_ms=mean(
                    [
                        aggregate.batch_processing_time_mean_ms
                        for aggregate in source_aggregates
                    ]
                ),
                batch_processing_time_median_ms=mean(
                    [
                        aggregate.batch_processing_time_median_ms
                        for aggregate in source_aggregates
                    ]
                ),
                batch_processing_time_p95_ms=mean(
                    [
                        aggregate.batch_processing_time_p95_ms
                        for aggregate in source_aggregates
                    ]
                ),
                batch_processing_time_count=int(
                    round(
                        mean(
                            [
                                aggregate.batch_processing_time_count
                                for aggregate in source_aggregates
                            ]
                        )
                    )
                ),
                matched_orders=int(
                    round(
                        mean(
                            [
                                aggregate.matched_orders
                                for aggregate in source_aggregates
                            ]
                        )
                    )
                ),
                total_orders=int(
                    round(
                        mean(
                            [
                                aggregate.total_orders
                                for aggregate in source_aggregates
                            ]
                        )
                    )
                ),
                matched_success_fare=mean(
                    [
                        aggregate.matched_success_fare
                        for aggregate in source_aggregates
                    ]
                ),
            )

    matched = int(round(mean([result.matched_orders for result in resolved])))
    total = int(round(mean([result.total_orders for result in resolved])))
    if matched > total:
        raise ValueError(
            "aggregated matched_orders cannot exceed total_orders"
        )
    aggregate_metadata = dict(resolved[0].metadata)
    aggregate_metadata.update(
        {"seed_count": len(resolved), "aggregate": "mean"}
    )
    if metadata is not None:
        aggregate_metadata.update(metadata)
    if len(resolved) >= 2:
        def confidence_interval(values: Sequence[float]) -> dict[str, float | int]:
            observations = tuple(float(value) for value in values)
            average = mean(observations)
            variance = fsum(
                (value - average) ** 2 for value in observations
            ) / (len(observations) - 1)
            margin = 1.96 * sqrt(variance) / sqrt(len(observations))
            return {
                "mean": average,
                "lower": average - margin,
                "upper": average + margin,
                "n": len(observations),
                "confidence": 0.95,
            }

        aggregate_metadata["confidence_intervals"] = {
            "overall_profit": confidence_interval(
                [result.overall_profit for result in resolved]
            ),
            "avg_op": confidence_interval(
                [result.avg_op for result in resolved]
            ),
            "answer_rate": confidence_interval(
                [result.answer_rate for result in resolved]
            ),
            "batch_processing_time_mean_ms": confidence_interval(
                [result.batch_processing_time_mean_ms for result in resolved]
            ),
        }
    return AggregatedAlgorithmResult(
        method=method,
        overall_profit=mean([result.overall_profit for result in resolved]),
        answer_rate=mean([result.answer_rate for result in resolved]),
        batch_processing_time_s=mean(
            [result.batch_processing_time_s for result in resolved]
        ),
        matched_orders=matched,
        total_orders=total,
        platform_aggregates=MappingProxyType(platform_aggregates),
        platform_series=MappingProxyType(platform_series),
        metadata=aggregate_metadata,
        batch_processing_time_sum_ms=mean(
            [result.batch_processing_time_sum_ms for result in resolved]
        ),
        batch_processing_time_mean_ms=mean(
            [result.batch_processing_time_mean_ms for result in resolved]
        ),
        batch_processing_time_median_ms=mean(
            [result.batch_processing_time_median_ms for result in resolved]
        ),
        batch_processing_time_p95_ms=mean(
            [result.batch_processing_time_p95_ms for result in resolved]
        ),
        batch_processing_time_count=int(
            round(mean([result.batch_processing_time_count for result in resolved]))
        ),
    )
