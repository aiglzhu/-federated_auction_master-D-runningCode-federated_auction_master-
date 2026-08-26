"""Named experiment flows and their shared execution entry points."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from .orchestrator import ExperimentSuiteResult, PointRunner, run_sweep
from .specs import (
    ALGORITHM_METHODS,
    DEFAULT_COMPARISON_AXIS,
    build_sweep_points,
)

EXPERIMENTS: tuple[str, ...] = (
    "parcel_num",
    "ev_num",
    "capacity",
    "platform_num",
    "serving_range",
    DEFAULT_COMPARISON_AXIS,
)
EXPERIMENT_NAMES = EXPERIMENTS


def resolve_experiment(
    experiment: str = DEFAULT_COMPARISON_AXIS,
    *,
    axis: str | None = None,
) -> str:
    """Resolve the new named flow flag while retaining the old axis flag."""

    if experiment == "all":
        if axis is not None:
            raise ValueError("--axis cannot be combined with --experiment all")
        raise ValueError("all selects run_all, not a single experiment")
    selected = experiment if axis is None else axis
    if selected not in EXPERIMENTS:
        raise ValueError(
            f"unknown experiment {selected!r}; choose from {EXPERIMENTS}"
        )
    return selected


def run_experiment(
    *,
    point_runner: PointRunner,
    experiment: str = DEFAULT_COMPARISON_AXIS,
    axis: str | None = None,
    preset: str = "small",
    methods: Sequence[str] = ALGORITHM_METHODS,
    master_seed: int = 20260717,
    master_seeds: Sequence[int] | None = None,
    overrides: Mapping[str, int | float] | None = None,
    output_dir: Path | None = None,
    max_workers: int = 1,
    progress_enabled: bool = True,
    process_orchestrator: object | None = None,
) -> ExperimentSuiteResult:
    """Run exactly one of the six named flows."""

    selected = resolve_experiment(experiment, axis=axis)
    if process_orchestrator is not None:
        points = build_sweep_points(
            preset=preset,
            axis=selected,
            master_seed=master_seed,
            overrides=overrides,
        )
        run = getattr(process_orchestrator, "run", None)
        if not callable(run):
            raise TypeError("process_orchestrator must expose run(points)")
        return run(points)
    return run_sweep(
        point_runner=point_runner,
        preset=preset,
        axis=selected,
        methods=methods,
        master_seed=master_seed,
        master_seeds=master_seeds,
        overrides=overrides,
        output_dir=output_dir,
        max_workers=max_workers,
        progress_enabled=progress_enabled,
    )


def run_all(
    *,
    point_runner: PointRunner,
    preset: str = "small",
    methods: Sequence[str] = ALGORITHM_METHODS,
    master_seed: int = 20260717,
    master_seeds: Sequence[int] | None = None,
    overrides: Mapping[str, int | float] | None = None,
    output_dir: Path | None = None,
    max_workers: int = 1,
    progress_enabled: bool = True,
    process_orchestrator: object | None = None,
) -> dict[str, ExperimentSuiteResult]:
    """Run all six named flows with one shared runner and common seed panel."""

    if process_orchestrator is not None:
        points_by_axis = {
            experiment: build_sweep_points(
                preset=preset,
                axis=experiment,
                master_seed=master_seed,
                overrides=overrides,
            )
            for experiment in EXPERIMENTS
        }
        run_all_processes = getattr(process_orchestrator, "run_all", None)
        if not callable(run_all_processes):
            raise TypeError(
                "process_orchestrator must expose run_all(points_by_axis)"
            )
        return run_all_processes(points_by_axis)
    results: dict[str, ExperimentSuiteResult] = {}
    for experiment in EXPERIMENTS:
        flow_output = (
            None
            if output_dir is None
            else Path(output_dir) / experiment
        )
        results[experiment] = run_experiment(
            point_runner=point_runner,
            experiment=experiment,
            preset=preset,
            methods=methods,
            master_seed=master_seed,
            master_seeds=master_seeds,
            overrides=overrides,
            output_dir=flow_output,
            max_workers=max_workers,
            progress_enabled=progress_enabled,
        )
    return results


def run_process_experiment(
    *,
    experiment: str = DEFAULT_COMPARISON_AXIS,
    axis: str | None = None,
    preset: str = "small",
    methods: Sequence[str] = ALGORITHM_METHODS,
    master_seed: int = 20260717,
    overrides: Mapping[str, int | float] | None = None,
    output_dir: Path | None = None,
    max_workers: int = 2,
    flta_max_workers: int = 1,
    progress_enabled: bool = True,
    **orchestrator_kwargs: object,
) -> ExperimentSuiteResult:
    """Run one named flow with independent point worker processes."""

    from .process_orchestrator import ProcessOrchestrator

    selected = resolve_experiment(experiment, axis=axis)
    points = build_sweep_points(
        preset=preset,
        axis=selected,
        master_seed=master_seed,
        overrides=overrides,
    )
    return ProcessOrchestrator(
        output_dir=output_dir or Path("output") / selected,
        methods=methods,
        max_workers=max_workers,
        flta_max_workers=flta_max_workers,
        progress_enabled=progress_enabled,
        master_seed=master_seed,
        **orchestrator_kwargs,
    ).run(points)


def run_process_all(
    *,
    preset: str = "small",
    methods: Sequence[str] = ALGORITHM_METHODS,
    master_seed: int = 20260717,
    overrides: Mapping[str, int | float] | None = None,
    output_dir: Path | None = None,
    max_workers: int = 2,
    flta_max_workers: int = 1,
    progress_enabled: bool = True,
    **orchestrator_kwargs: object,
) -> dict[str, ExperimentSuiteResult]:
    """Run every axis sequentially through one process scheduler."""

    from .process_orchestrator import ProcessOrchestrator

    points_by_axis = {
        experiment: build_sweep_points(
            preset=preset,
            axis=experiment,
            master_seed=master_seed,
            overrides=overrides,
        )
        for experiment in EXPERIMENTS
    }
    return ProcessOrchestrator(
        output_dir=output_dir or Path("output") / preset,
        methods=methods,
        max_workers=max_workers,
        flta_max_workers=flta_max_workers,
        progress_enabled=progress_enabled,
        master_seed=master_seed,
        **orchestrator_kwargs,
    ).run_all(points_by_axis)
