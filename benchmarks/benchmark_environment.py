"""Measure the production synchronous environment without weakening semantics.

The benchmark runs the real four-platform smoke profile.  It observes public
runtime calls and reports machine-comparable metrics; it never disables route
feasibility, privacy encoding, secure masking, or synchronous barriers.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence, Set
from contextlib import AbstractContextManager
from dataclasses import dataclass, fields, is_dataclass, replace
from io import StringIO
import json
from math import ceil, floor, isfinite
from pathlib import Path
from statistics import mean, median
import sys
from time import perf_counter
from types import MappingProxyType
from typing import Any


_SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOURCE_ROOT))


from config import smoke_experiment_config  # noqa: E402
from env.utils.RouteUtils import InsertionPlanner  # noqa: E402
from env.utils.SettlementUtils import SettlementEngine  # noqa: E402
from flta.DDQN import PrivateDDQNAgent  # noqa: E402
from flta.FederatedLearning import FederatedClient  # noqa: E402
from training.Experiment import (  # noqa: E402
    ExperimentMethod,
    RunMode,
    build_experiment_runtime,
    execute_experiment,
)
from training.Trainer import MultiPlatformTrainer  # noqa: E402


@dataclass(frozen=True, slots=True, kw_only=True)
class TimingSummary:
    """Stable millisecond distribution for one measured operation."""

    sample_count: int
    total_ms: float
    mean_ms: float
    median_ms: float
    p95_ms: float

    def __post_init__(self) -> None:
        if (
            not isinstance(self.sample_count, int)
            or isinstance(self.sample_count, bool)
            or self.sample_count < 0
        ):
            raise ValueError("sample_count must be a non-negative integer")
        for name in ("total_ms", "mean_ms", "median_ms", "p95_ms"):
            value = float(getattr(self, name))
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")

    @classmethod
    def from_seconds(
        cls,
        samples_s: Sequence[float],
    ) -> TimingSummary:
        samples_ms = tuple(float(value) * 1_000.0 for value in samples_s)
        if any(not isfinite(value) or value < 0 for value in samples_ms):
            raise ValueError("timing samples must be finite and non-negative")
        if not samples_ms:
            return cls(
                sample_count=0,
                total_ms=0.0,
                mean_ms=0.0,
                median_ms=0.0,
                p95_ms=0.0,
            )
        return cls(
            sample_count=len(samples_ms),
            total_ms=sum(samples_ms),
            mean_ms=mean(samples_ms),
            median_ms=median(samples_ms),
            p95_ms=_percentile(samples_ms, 0.95),
        )

    def to_dict(self) -> dict[str, int | float]:
        return {
            "sample_count": self.sample_count,
            "total_ms": self.total_ms,
            "mean_ms": self.mean_ms,
            "median_ms": self.median_ms,
            "p95_ms": self.p95_ms,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class PerformanceReport:
    """Task-25 metrics plus explicit semantic coverage guards."""

    shortest_path_cache_hits: int
    shortest_path_cache_misses: int
    insertion_candidate_peak: int
    insertion_candidate_limit: int
    truth_kernel_revalidation_count: int
    step_wall_time: TimingSummary
    ddqn_update_time: TimingSummary
    federation_serialization_time: TimingSummary
    federation_masking_time: TimingSummary
    dataset_memory_bytes: int
    joint_step_count: int
    clock_advance_count: int
    federation_commit_count: int
    semantic_guards: Mapping[str, bool]

    def __post_init__(self) -> None:
        for name in (
            "shortest_path_cache_hits",
            "shortest_path_cache_misses",
            "insertion_candidate_peak",
            "truth_kernel_revalidation_count",
            "dataset_memory_bytes",
            "joint_step_count",
            "clock_advance_count",
            "federation_commit_count",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer")
        if (
            not isinstance(self.insertion_candidate_limit, int)
            or isinstance(self.insertion_candidate_limit, bool)
            or self.insertion_candidate_limit <= 0
        ):
            raise ValueError(
                "insertion_candidate_limit must be a positive integer"
            )
        for name in (
            "step_wall_time",
            "ddqn_update_time",
            "federation_serialization_time",
            "federation_masking_time",
        ):
            if not isinstance(getattr(self, name), TimingSummary):
                raise TypeError(f"{name} must be a TimingSummary")
        guards = dict(sorted(self.semantic_guards.items()))
        if any(
            not isinstance(name, str)
            or not name
            or not isinstance(enabled, bool)
            for name, enabled in guards.items()
        ):
            raise ValueError("semantic guards require named bool values")
        object.__setattr__(
            self,
            "semantic_guards",
            MappingProxyType(guards),
        )

    @property
    def shortest_path_cache_hit_rate(self) -> float:
        query_count = (
            self.shortest_path_cache_hits
            + self.shortest_path_cache_misses
        )
        return (
            self.shortest_path_cache_hits / query_count
            if query_count
            else 0.0
        )

    def validate_semantics(self) -> None:
        required_guards = {"feasibility", "privacy", "barrier"}
        if (
            not required_guards.issubset(self.semantic_guards)
            or not all(
                self.semantic_guards[name] for name in required_guards
            )
        ):
            raise RuntimeError(
                "benchmark did not exercise every protected semantic boundary"
            )
        if (
            self.insertion_candidate_peak
            > self.insertion_candidate_limit
        ):
            raise RuntimeError("insertion candidate cap was exceeded")
        if self.joint_step_count != self.clock_advance_count:
            raise RuntimeError("step barrier and global clock diverged")
        if (
            self.shortest_path_cache_hits
            + self.shortest_path_cache_misses
            == 0
            or self.truth_kernel_revalidation_count == 0
            or self.dataset_memory_bytes == 0
            or self.federation_commit_count == 0
            or any(
                summary.sample_count == 0
                for summary in (
                    self.step_wall_time,
                    self.ddqn_update_time,
                    self.federation_serialization_time,
                    self.federation_masking_time,
                )
            )
        ):
            raise RuntimeError(
                "benchmark workload did not cover every Task-25 metric"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "shortest_path_cache": {
                "hits": self.shortest_path_cache_hits,
                "misses": self.shortest_path_cache_misses,
                "hit_rate": self.shortest_path_cache_hit_rate,
            },
            "insertion_candidates": {
                "peak": self.insertion_candidate_peak,
                "limit": self.insertion_candidate_limit,
            },
            "truth_kernel": {
                "revalidation_count": (
                    self.truth_kernel_revalidation_count
                ),
            },
            "timings_ms": {
                "step_wall": self.step_wall_time.to_dict(),
                "ddqn_update": self.ddqn_update_time.to_dict(),
                "federation_serialization": (
                    self.federation_serialization_time.to_dict()
                ),
                "federation_masking": (
                    self.federation_masking_time.to_dict()
                ),
            },
            "dataset_memory": {
                "deep_size_bytes": self.dataset_memory_bytes,
            },
            "barrier_counts": {
                "joint_steps": self.joint_step_count,
                "clock_advances": self.clock_advance_count,
                "federation_commits": self.federation_commit_count,
            },
            "semantic_guards": dict(self.semantic_guards),
        }


class _RuntimeProbe(AbstractContextManager["_RuntimeProbe"]):
    """Temporarily time production calls and restore every class method."""

    def __init__(self) -> None:
        self.step_seconds: list[float] = []
        self.ddqn_update_seconds: list[float] = []
        self.federation_serialization_seconds: list[float] = []
        self.federation_masking_seconds: list[float] = []
        self.insertion_candidate_counts: list[int] = []
        self.truth_kernel_revalidation_count = 0
        self._originals: list[tuple[type[Any], str, Any]] = []

    def __enter__(self) -> _RuntimeProbe:
        probe = self

        original_step = MultiPlatformTrainer.step

        def measured_step(
            trainer: MultiPlatformTrainer,
        ) -> Any:
            started = perf_counter()
            try:
                return original_step(trainer)
            finally:
                probe.step_seconds.append(perf_counter() - started)

        self._replace(MultiPlatformTrainer, "step", measured_step)

        original_optimize = PrivateDDQNAgent.optimize

        def measured_optimize(agent: PrivateDDQNAgent) -> Any:
            started = perf_counter()
            result = original_optimize(agent)
            elapsed = perf_counter() - started
            if result is not None:
                probe.ddqn_update_seconds.append(elapsed)
            return result

        self._replace(PrivateDDQNAgent, "optimize", measured_optimize)

        original_enumerate = InsertionPlanner.enumerate_feasible

        def measured_enumerate(
            planner: InsertionPlanner,
            **kwargs: Any,
        ) -> Any:
            result = original_enumerate(planner, **kwargs)
            probe.insertion_candidate_counts.append(len(result))
            return result

        self._replace(
            InsertionPlanner,
            "enumerate_feasible",
            measured_enumerate,
        )

        for method_name in (
            "_revalidate_or_replan",
            "_candidate_vehicle_is_feasible",
            "_best_option_across_vehicles",
        ):
            original = getattr(SettlementEngine, method_name)

            def counted(
                engine: SettlementEngine,
                _original: Any = original,
                **kwargs: Any,
            ) -> Any:
                probe.truth_kernel_revalidation_count += 1
                return _original(engine, **kwargs)

            self._replace(SettlementEngine, method_name, counted)

        original_mask = FederatedClient._mask_weighted_delta

        def measured_mask(
            client: FederatedClient,
            **kwargs: Any,
        ) -> Any:
            started = perf_counter()
            try:
                return original_mask(client, **kwargs)
            finally:
                probe.federation_masking_seconds.append(
                    perf_counter() - started
                )

        self._replace(
            FederatedClient,
            "_mask_weighted_delta",
            measured_mask,
        )

        original_build_update = FederatedClient.build_update

        def measured_build_update(
            client: FederatedClient,
            authorization: Any = None,
        ) -> Any:
            mask_before = sum(probe.federation_masking_seconds)
            started = perf_counter()
            result = original_build_update(client, authorization)
            elapsed = perf_counter() - started
            mask_elapsed = (
                sum(probe.federation_masking_seconds) - mask_before
            )
            probe.federation_serialization_seconds.append(
                max(0.0, elapsed - mask_elapsed)
            )
            return result

        self._replace(
            FederatedClient,
            "build_update",
            measured_build_update,
        )
        return self

    def __exit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        del exc_type, exc_value, traceback
        for owner, name, original in reversed(self._originals):
            setattr(owner, name, original)
        self._originals.clear()

    def _replace(
        self,
        owner: type[Any],
        name: str,
        replacement: Any,
    ) -> None:
        self._originals.append((owner, name, getattr(owner, name)))
        setattr(owner, name, replacement)


def deep_size_bytes(value: object) -> int:
    """Estimate retained bytes recursively while counting shared objects once."""

    seen: set[int] = set()

    def visit(item: object) -> int:
        identity = id(item)
        if identity in seen:
            return 0
        seen.add(identity)
        size = sys.getsizeof(item)
        if isinstance(item, Mapping):
            return size + sum(
                visit(key) + visit(child)
                for key, child in item.items()
            )
        if isinstance(item, (Sequence, Set)) and not isinstance(
            item,
            (str, bytes, bytearray),
        ):
            return size + sum(visit(child) for child in item)
        if is_dataclass(item) and not isinstance(item, type):
            return size + sum(
                visit(getattr(item, field.name))
                for field in fields(item)
            )
        return size

    return visit(value)


def performance_regressions(
    *,
    current: Mapping[str, Any],
    baseline: Mapping[str, Any],
    max_ratio: float,
    minimum_cache_hit_rate_ratio: float,
) -> tuple[str, ...]:
    """Return stable metric paths whose machine-local baseline regressed."""

    if not isfinite(max_ratio) or max_ratio < 1.0:
        raise ValueError("max_ratio must be finite and at least one")
    if (
        not isfinite(minimum_cache_hit_rate_ratio)
        or not 0 < minimum_cache_hit_rate_ratio <= 1
    ):
        raise ValueError(
            "minimum_cache_hit_rate_ratio must be in (0, 1]"
        )
    regressions: list[str] = []
    current_hit_rate = float(
        current["shortest_path_cache"]["hit_rate"]
    )
    baseline_hit_rate = float(
        baseline["shortest_path_cache"]["hit_rate"]
    )
    if (
        baseline_hit_rate > 0
        and current_hit_rate
        < baseline_hit_rate * minimum_cache_hit_rate_ratio
    ):
        regressions.append("shortest_path_cache.hit_rate")

    for timing_name in (
        "step_wall",
        "ddqn_update",
        "federation_serialization",
        "federation_masking",
    ):
        path = f"timings_ms.{timing_name}.p95_ms"
        if _ratio_exceeds(
            float(current["timings_ms"][timing_name]["p95_ms"]),
            float(baseline["timings_ms"][timing_name]["p95_ms"]),
            max_ratio,
        ):
            regressions.append(path)
    if _ratio_exceeds(
        float(current["dataset_memory"]["deep_size_bytes"]),
        float(baseline["dataset_memory"]["deep_size_bytes"]),
        max_ratio,
    ):
        regressions.append("dataset_memory.deep_size_bytes")
    return tuple(regressions)


def run_benchmark(*, output_root: Path) -> PerformanceReport:
    """Run the real smoke workload and return a validated report."""

    config = smoke_experiment_config(output_root=output_root)
    config = replace(
        config,
        progress=replace(config.progress, enabled=False),
    )
    runtime = build_experiment_runtime(
        config=config,
        method=ExperimentMethod.FLTA,
    )
    dataset_memory = deep_size_bytes(
        runtime.prepared.task_partition.datasets
    )
    cache_before = runtime.prepared.road_network.cache_info()
    with _RuntimeProbe() as probe:
        summary = execute_experiment(
            runtime=runtime,
            mode=RunMode.TRAIN,
            progress_stream=StringIO(),
        )
    cache_after = runtime.prepared.road_network.cache_info()
    audit = summary.process_audit
    action_counts = audit["action_counts"]
    report = PerformanceReport(
        shortest_path_cache_hits=cache_after.hits - cache_before.hits,
        shortest_path_cache_misses=(
            cache_after.misses - cache_before.misses
        ),
        insertion_candidate_peak=max(
            probe.insertion_candidate_counts,
            default=0,
        ),
        insertion_candidate_limit=(
            config.routing.insertion_candidate_limit
        ),
        truth_kernel_revalidation_count=(
            probe.truth_kernel_revalidation_count
        ),
        step_wall_time=TimingSummary.from_seconds(probe.step_seconds),
        ddqn_update_time=TimingSummary.from_seconds(
            probe.ddqn_update_seconds
        ),
        federation_serialization_time=TimingSummary.from_seconds(
            probe.federation_serialization_seconds
        ),
        federation_masking_time=TimingSummary.from_seconds(
            probe.federation_masking_seconds
        ),
        dataset_memory_bytes=dataset_memory,
        joint_step_count=int(audit["joint_step_count"]),
        clock_advance_count=int(audit["clock_advance_count"]),
        federation_commit_count=int(
            audit["federation_commit_count"]
        ),
        semantic_guards={
            "feasibility": (
                probe.truth_kernel_revalidation_count > 0
                and bool(probe.insertion_candidate_counts)
            ),
            "privacy": int(action_counts["RELEASE"]) > 0,
            "barrier": (
                int(audit["joint_step_count"])
                == int(audit["clock_advance_count"])
            ),
        },
    )
    report.validate_semantics()
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark the production four-platform environment.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Directory for smoke-run artifacts.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional JSON report path.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Optional prior report from the same machine.",
    )
    parser.add_argument(
        "--max-regression-ratio",
        type=float,
        default=1.5,
    )
    parser.add_argument(
        "--minimum-cache-hit-rate-ratio",
        type=float,
        default=0.9,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_benchmark(output_root=args.output_root.resolve())
    payload = report.to_dict()
    if args.report is not None:
        report_path = args.report.resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if args.baseline is not None:
        baseline = json.loads(
            args.baseline.read_text(encoding="utf-8")
        )
        regressions = performance_regressions(
            current=payload,
            baseline=baseline,
            max_ratio=args.max_regression_ratio,
            minimum_cache_hit_rate_ratio=(
                args.minimum_cache_hit_rate_ratio
            ),
        )
        if regressions:
            raise RuntimeError(
                "performance regression: " + ", ".join(regressions)
            )
    print(json.dumps(payload, sort_keys=True))
    return 0


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * fraction
    lower = floor(position)
    upper = ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return (
        ordered[lower] * (1.0 - weight)
        + ordered[upper] * weight
    )


def _ratio_exceeds(
    current: float,
    baseline: float,
    max_ratio: float,
) -> bool:
    if not isfinite(current) or current < 0:
        raise ValueError("current performance value is invalid")
    if not isfinite(baseline) or baseline < 0:
        raise ValueError("baseline performance value is invalid")
    return baseline > 0 and current / baseline > max_ratio


if __name__ == "__main__":
    raise SystemExit(main())
