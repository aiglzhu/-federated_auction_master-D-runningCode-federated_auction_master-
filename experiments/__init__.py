"""Composable experiment orchestration for the shared Environment runtime."""

from .metrics import (
    AggregatedAlgorithmResult,
    AlgorithmResult,
    BatchTimeStatistics,
    PlatformMetricSample,
    aggregate_algorithm_result,
    aggregate_algorithm_results,
)
from .flows import (
    EXPERIMENTS,
    EXPERIMENT_NAMES,
    resolve_experiment,
    run_all,
    run_experiment,
)
from .orchestrator import (
    CallbackPointRunner,
    ExperimentOrchestrator,
    ExperimentSuiteResult,
    PointRunner,
    PointSummary,
    run_sweep,
)
from .specs import (
    ALGORITHM_METHODS,
    DEFAULT_COMPARISON_AXIS,
    PRESETS,
    SWEEP_AXES,
    ExperimentPoint,
    PresetSpec,
    build_sweep_points,
    derive_point_seed,
    get_preset,
    parcel_totals,
    split_total_evenly,
)

__all__ = [
    "ALGORITHM_METHODS",
    "AggregatedAlgorithmResult",
    "AlgorithmResult",
    "BatchTimeStatistics",
    "CallbackPointRunner",
    "DEFAULT_COMPARISON_AXIS",
    "EXPERIMENTS",
    "EXPERIMENT_NAMES",
    "ExperimentOrchestrator",
    "ExperimentPoint",
    "ExperimentSuiteResult",
    "PRESETS",
    "PlatformMetricSample",
    "PointRunner",
    "PointSummary",
    "PresetSpec",
    "SWEEP_AXES",
    "aggregate_algorithm_result",
    "aggregate_algorithm_results",
    "build_sweep_points",
    "derive_point_seed",
    "get_preset",
    "parcel_totals",
    "run_sweep",
    "run_all",
    "run_experiment",
    "resolve_experiment",
    "split_total_evenly",
]
