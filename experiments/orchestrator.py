"""Shared-seed point orchestration without simulator or baseline dependencies."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Lock
from typing import Any, Protocol

from .metrics import (
    AggregatedAlgorithmResult,
    AlgorithmResult,
    aggregate_algorithm_result,
    aggregate_algorithm_results,
)
from .specs import (
    ALGORITHM_METHODS,
    DEFAULT_COMPARISON_AXIS,
    ExperimentPoint,
    build_sweep_points,
)
from .utility import (
    BatchProgressEvent,
    ProgressReporter,
    plot_sweep_comparison,
    write_algorithm_artifacts,
)

ProgressCallback = Callable[[str | BatchProgressEvent], None]
PrepareCallback = Callable[[ExperimentPoint], Any]
AlgorithmCallback = Callable[
    [str, ExperimentPoint, Any, int, ProgressCallback],
    AlgorithmResult | Mapping[str, Any],
]


class PointRunner(Protocol):
    """Injectable bridge to the real Environment and algorithm adapters."""

    def prepare(self, point: ExperimentPoint) -> Any:
        """Prepare one immutable/shared point context exactly once."""

    def run_algorithm(
        self,
        method: str,
        point: ExperimentPoint,
        prepared: Any,
        seed: int,
        progress: ProgressCallback,
    ) -> AlgorithmResult | Mapping[str, Any]:
        """Run one method against the already-prepared point context."""


@dataclass(frozen=True, slots=True)
class CallbackPointRunner:
    """Adapter for two plain callbacks, convenient for tests and integration."""

    prepare_callback: PrepareCallback
    algorithm_callback: AlgorithmCallback

    def prepare(self, point: ExperimentPoint) -> Any:
        return self.prepare_callback(point)

    def run_algorithm(
        self,
        method: str,
        point: ExperimentPoint,
        prepared: Any,
        seed: int,
        progress: ProgressCallback,
    ) -> AlgorithmResult | Mapping[str, Any]:
        return self.algorithm_callback(method, point, prepared, seed, progress)


@dataclass(frozen=True, slots=True)
class PointSummary:
    point: ExperimentPoint
    algorithms: Mapping[str, AggregatedAlgorithmResult]
    artifacts: Mapping[str, Mapping[str, str]] = field(default_factory=dict)

    def to_dict(self, *, include_platform_series: bool = False) -> dict[str, Any]:
        return {
            **self.point.to_dict(),
            "algorithms": {
                method: result.to_dict(
                    include_platform_series=include_platform_series
                )
                for method, result in self.algorithms.items()
            },
            "artifacts": {
                method: dict(paths) for method, paths in self.artifacts.items()
            },
        }


@dataclass(frozen=True, slots=True)
class ExperimentSuiteResult:
    preset: str
    axis_name: str
    methods: tuple[str, ...]
    points: tuple[PointSummary, ...]
    output_dir: Path | None
    effective_max_workers: int
    master_seeds: tuple[int, ...] = ()
    raw_seed_dirs: Mapping[str, str] = field(default_factory=dict)
    failures: tuple[Mapping[str, Any], ...] = ()

    @property
    def status(self) -> str:
        """Return the suite terminal state, including point failures."""

        return "failed" if self.failures else "succeeded"

    @property
    def failed_points(self) -> tuple[Mapping[str, Any], ...]:
        """Compatibility alias for callers that use point-oriented wording."""

        return self.failures

    def to_dict(self, *, include_platform_series: bool = False) -> dict[str, Any]:
        return {
            "preset": self.preset,
            "axis_name": self.axis_name,
            "methods": list(self.methods),
            "effective_max_workers": self.effective_max_workers,
            "master_seeds": list(self.master_seeds),
            "raw_seed_dirs": dict(self.raw_seed_dirs),
            "status": self.status,
            "failures": [dict(failure) for failure in self.failures],
            "points": [
                point.to_dict(
                    include_platform_series=include_platform_series
                )
                for point in self.points
            ],
        }


def _validate_methods(methods: Sequence[str]) -> tuple[str, ...]:
    resolved = tuple(methods)
    if not resolved:
        raise ValueError("at least one algorithm method is required")
    if len(set(resolved)) != len(resolved):
        raise ValueError("algorithm methods must be unique")
    unknown = set(resolved) - set(ALGORITHM_METHODS)
    if unknown:
        raise ValueError(f"unsupported algorithm method(s): {sorted(unknown)}")
    return resolved


class ExperimentOrchestrator:
    """Run all algorithms for each point with one prepare and ordered methods."""

    def __init__(
        self,
        *,
        point_runner: PointRunner,
        methods: Sequence[str] = ALGORITHM_METHODS,
        output_dir: Path | None = None,
        max_workers: int = 1,
        progress_enabled: bool = True,
        master_seed: int | None = None,
    ) -> None:
        self.point_runner = point_runner
        self.methods = _validate_methods(methods)
        if type(max_workers) is not int or max_workers <= 0:
            raise ValueError("max_workers must be a positive integer")
        self.requested_max_workers = max_workers
        self.output_dir = None if output_dir is None else Path(output_dir)
        self.progress_enabled = bool(progress_enabled)
        if master_seed is not None and (
            type(master_seed) is not int or master_seed < 0
        ):
            raise ValueError("master_seed must be a non-negative integer or None")
        self.master_seed = master_seed

    def run(self, points: Sequence[ExperimentPoint]) -> ExperimentSuiteResult:
        """Run points, preserving input order in the normalized result."""

        resolved_points = tuple(points)
        if not resolved_points:
            raise ValueError("experiment requires at least one point")
        effective_workers = self.requested_max_workers
        # FLTA is serialized at the algorithm call, while preparation and
        # non-FLTA methods can still use the requested point-level workers.
        flta_lock = Lock() if "flta" in self.methods else None
        reporter = ProgressReporter(
            len(resolved_points) * len(self.methods),
            enabled=self.progress_enabled,
            description="experiments",
        )
        with reporter:
            if effective_workers == 1 or len(resolved_points) == 1:
                summaries = [
                    self._run_point(point, reporter, flta_lock)
                    for point in resolved_points
                ]
            else:
                with ThreadPoolExecutor(max_workers=effective_workers) as executor:
                    futures = {
                        point.point_id: executor.submit(
                            self._run_point, point, reporter, flta_lock
                        )
                        for point in resolved_points
                    }
                    summaries = [future.result() for future in futures.values()]
        summaries = tuple(summaries)
        result = ExperimentSuiteResult(
            preset=resolved_points[0].preset,
            axis_name=resolved_points[0].axis_name,
            methods=self.methods,
            points=summaries,
            output_dir=self.output_dir,
            effective_max_workers=effective_workers,
            master_seeds=(
                () if self.master_seed is None else (self.master_seed,)
            ),
        )
        if self.output_dir is not None:
            result = self._write_outputs(result)
        return result

    def _run_point(
        self,
        point: ExperimentPoint,
        reporter: ProgressReporter,
        flta_lock: Lock | None,
    ) -> PointSummary:
        prepared = self.point_runner.prepare(point)
        try:
            return self._run_prepared_point(point, prepared, reporter, flta_lock)
        finally:
            release = getattr(self.point_runner, "release", None)
            if callable(release):
                release(prepared)

    def _run_prepared_point(
        self,
        point: ExperimentPoint,
        prepared: Any,
        reporter: ProgressReporter,
        flta_lock: Lock | None,
    ) -> PointSummary:
        normalized: dict[str, AggregatedAlgorithmResult] = {}
        for method in self.methods:
            def emit(
                detail: str | BatchProgressEvent = "",
                *,
                _point=point,
                _method=method,
            ) -> None:
                if isinstance(detail, BatchProgressEvent):
                    reporter.emit_batch(
                        replace(
                            detail,
                            point_id=_point.point_id,
                            method=_method,
                        )
                    )
                    return
                reporter.advance(
                    detail=(
                        f"{_point.point_id}/{_method}: {detail}"
                        if detail
                        else f"{_point.point_id}/{_method}"
                    ),
                    amount=0,
                )

            if method == "flta" and flta_lock is not None:
                with flta_lock:
                    raw = self.point_runner.run_algorithm(
                        method,
                        point,
                        prepared,
                        point.seed,
                        emit,
                    )
            else:
                raw = self.point_runner.run_algorithm(
                    method,
                    point,
                    prepared,
                    point.seed,
                    emit,
                )
            normalized[method] = aggregate_algorithm_result(
                AlgorithmResult.from_payload(method, raw)
            )
            reporter.advance(detail=f"{point.point_id}/{method}")
        return PointSummary(point=point, algorithms=normalized)

    def _write_outputs(self, result: ExperimentSuiteResult) -> ExperimentSuiteResult:
        assert self.output_dir is not None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        point_summaries: list[PointSummary] = []
        for point_summary in result.points:
            point_artifacts: dict[str, Mapping[str, str]] = {}
            point_dir = self.output_dir / point_summary.point.point_id
            for method, algorithm_result in point_summary.algorithms.items():
                point_artifacts[method] = write_algorithm_artifacts(
                    algorithm_result,
                    point_dir / method,
                    seed=point_summary.point.seed,
                    master_seed=self.master_seed,
                )
            point_summaries.append(
                PointSummary(
                    point=point_summary.point,
                    algorithms=point_summary.algorithms,
                    artifacts=point_artifacts,
                )
            )
        result_with_artifacts = ExperimentSuiteResult(
            preset=result.preset,
            axis_name=result.axis_name,
            methods=result.methods,
            points=tuple(point_summaries),
            output_dir=result.output_dir,
            effective_max_workers=result.effective_max_workers,
            master_seeds=result.master_seeds,
            raw_seed_dirs=result.raw_seed_dirs,
            failures=result.failures,
        )
        (self.output_dir / "summary.json").write_text(
            json.dumps(
                result_with_artifacts.to_dict(),
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        self._write_metrics_csv(result_with_artifacts)
        return result_with_artifacts

    def _write_metrics_csv(self, result: ExperimentSuiteResult) -> None:
        assert self.output_dir is not None
        _write_metrics_csv_file(
            result,
            self.output_dir / "metrics.csv",
            master_seed=self.master_seed,
        )


def _write_metrics_csv_file(
    result: ExperimentSuiteResult,
    path: Path,
    *,
    master_seed: int | None,
) -> None:
    fields = (
        "master_seed",
        "point_id",
        "preset",
        "axis_name",
        "axis_value",
        "seed",
        "method",
        "status",
        "reason",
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
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for point in result.points:
            for method, metrics in point.algorithms.items():
                unavailable = not metrics.is_available
                writer.writerow(
                    {
                        "master_seed": master_seed,
                        "point_id": point.point.point_id,
                        "preset": point.point.preset,
                        "axis_name": point.point.axis_name,
                        "axis_value": point.point.axis_value,
                        "seed": point.point.seed,
                        "method": method,
                        "status": metrics.status_value,
                        "reason": metrics.reason,
                        "overall_profit": (
                            None if unavailable else metrics.overall_profit
                        ),
                        "answer_rate": None if unavailable else metrics.answer_rate,
                        "batch_processing_time_s": (
                            None
                            if unavailable
                            else metrics.batch_processing_time_s
                        ),
                        "batch_processing_time_sum_ms": (
                            None
                            if unavailable
                            else metrics.batch_processing_time_sum_ms
                        ),
                        "batch_processing_time_mean_ms": (
                            None
                            if unavailable
                            else metrics.batch_processing_time_mean_ms
                        ),
                        "batch_processing_time_median_ms": (
                            None
                            if unavailable
                            else metrics.batch_processing_time_median_ms
                        ),
                        "batch_processing_time_p95_ms": (
                            None
                            if unavailable
                            else metrics.batch_processing_time_p95_ms
                        ),
                        "batch_processing_time_count": (
                            None
                            if unavailable
                            else metrics.batch_processing_time_count
                        ),
                        "matched_orders": (
                            None if unavailable else metrics.matched_orders
                        ),
                        "total_orders": (
                            None if unavailable else metrics.total_orders
                        ),
                    }
                )


def _validate_master_seeds(
    master_seed: int,
    master_seeds: Sequence[int] | None,
) -> tuple[int, ...]:
    resolved = (master_seed,) if master_seeds is None else tuple(master_seeds)
    if not resolved:
        raise ValueError("at least one master seed is required")
    if any(type(seed) is not int or seed < 0 for seed in resolved):
        raise ValueError("master seeds must be non-negative integers")
    if len(set(resolved)) != len(resolved):
        raise ValueError("master seeds must be unique")
    return resolved


def _aggregate_suite_results(
    results: Sequence[ExperimentSuiteResult],
    *,
    master_seeds: tuple[int, ...],
    output_dir: Path | None,
    raw_seed_dirs: Mapping[str, str],
) -> ExperimentSuiteResult:
    resolved = tuple(results)
    if not resolved:
        raise ValueError("at least one seed result is required")
    first = resolved[0]
    if any(
        (result.preset, result.axis_name, result.methods)
        != (first.preset, first.axis_name, first.methods)
        for result in resolved[1:]
    ):
        raise ValueError("seed results do not describe the same sweep")
    if any(len(result.points) != len(first.points) for result in resolved[1:]):
        raise ValueError("seed results contain different point counts")

    points: list[PointSummary] = []
    failures: list[Mapping[str, Any]] = [
        failure
        for result in resolved
        for failure in result.failures
    ]
    for point_index, first_point in enumerate(first.points):
        algorithms = {}
        for method in first.methods:
            seed_results = [
                result.points[point_index].algorithms[method]
                for result in resolved
            ]
            algorithms[method] = aggregate_algorithm_results(
                seed_results,
                metadata=(
                    None
                    if len(master_seeds) == 1
                    else {"master_seeds": list(master_seeds)}
                ),
            )
            # Preserve an unavailable seed as failure metadata even when one
            # or more other seeds produced a usable aggregate.  This keeps
            # the aggregate useful while making the CLI terminal status
            # non-zero and the missing observation auditable.
            for seed, seed_result in zip(master_seeds, seed_results):
                if seed_result.is_available:
                    continue
                failures.append(
                    {
                        "type": "algorithm_unavailable",
                        "state": "unavailable",
                        "master_seed": seed,
                        "point_id": first_point.point.point_id,
                        "point": first_point.point.to_dict(),
                        "method": method,
                        "reason": seed_result.reason or "algorithm unavailable",
                        "metadata": dict(seed_result.metadata),
                    }
                )
        points.append(PointSummary(point=first_point.point, algorithms=algorithms))
    return ExperimentSuiteResult(
        preset=first.preset,
        axis_name=first.axis_name,
        methods=first.methods,
        points=tuple(points),
        output_dir=output_dir,
        effective_max_workers=max(result.effective_max_workers for result in resolved),
        master_seeds=master_seeds,
        raw_seed_dirs=raw_seed_dirs,
        failures=tuple(dict(failure) for failure in failures),
    )


def _write_aggregate_outputs(
    result: ExperimentSuiteResult,
    output_dir: Path,
) -> ExperimentSuiteResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    point_summaries: list[PointSummary] = []
    for point_summary in result.points:
        point_artifacts: dict[str, Mapping[str, str]] = {}
        point_dir = output_dir / "aggregate" / point_summary.point.point_id
        for method, algorithm_result in point_summary.algorithms.items():
            point_artifacts[method] = write_algorithm_artifacts(
                algorithm_result,
                point_dir / method,
                seed=point_summary.point.seed,
                include_platform_plots=(
                    result.axis_name == DEFAULT_COMPARISON_AXIS
                ),
            )
        point_summaries.append(
            PointSummary(
                point=point_summary.point,
                algorithms=point_summary.algorithms,
                artifacts=point_artifacts,
            )
        )
    result_with_artifacts = ExperimentSuiteResult(
        preset=result.preset,
        axis_name=result.axis_name,
        methods=result.methods,
        points=tuple(point_summaries),
        output_dir=output_dir,
        effective_max_workers=result.effective_max_workers,
        master_seeds=result.master_seeds,
        raw_seed_dirs=result.raw_seed_dirs,
        failures=result.failures,
    )
    (output_dir / "summary.json").write_text(
        json.dumps(
            result_with_artifacts.to_dict(),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    _write_metrics_csv_file(
        result_with_artifacts,
        output_dir / "metrics.csv",
        master_seed=None,
    )
    if result.axis_name != DEFAULT_COMPARISON_AXIS:
        plot_sweep_comparison(
            result_with_artifacts.points,
            output_dir,
            axis_name=result.axis_name,
        )
    return result_with_artifacts


def run_sweep(
    *,
    point_runner: PointRunner,
    preset: str = "small",
    axis: str = DEFAULT_COMPARISON_AXIS,
    methods: Sequence[str] = ALGORITHM_METHODS,
    master_seed: int = 20260717,
    master_seeds: Sequence[int] | None = None,
    overrides: Mapping[str, int | float] | None = None,
    output_dir: Path | None = None,
    max_workers: int = 1,
    progress_enabled: bool = True,
) -> ExperimentSuiteResult:
    """Run one flow for one or more independent master seeds."""

    resolved_seeds = _validate_master_seeds(master_seed, master_seeds)
    seed_results: list[ExperimentSuiteResult] = []
    raw_seed_dirs: dict[str, str] = {}
    for seed in resolved_seeds:
        points = build_sweep_points(
            preset=preset,
            axis=axis,
            master_seed=seed,
            overrides=overrides,
        )
        seed_output_dir = (
            None
            if output_dir is None
            else Path(output_dir) / "raw" / f"seed-{seed}"
        )
        seed_result = ExperimentOrchestrator(
            point_runner=point_runner,
            methods=methods,
            output_dir=seed_output_dir,
            max_workers=max_workers,
            progress_enabled=progress_enabled,
            master_seed=seed,
        ).run(points)
        seed_results.append(seed_result)
        if seed_output_dir is not None:
            raw_seed_dirs[str(seed)] = str(seed_output_dir)

    aggregate = _aggregate_suite_results(
        seed_results,
        master_seeds=resolved_seeds,
        output_dir=None if output_dir is None else Path(output_dir),
        raw_seed_dirs=raw_seed_dirs,
    )
    if output_dir is None:
        return aggregate
    return _write_aggregate_outputs(aggregate, Path(output_dir))
