"""Named experiment flows and their shared execution entry points."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from .orchestrator import (
    ExperimentSuiteResult,
    PointRunner,
    _aggregate_suite_results,
    _validate_master_seeds,
    _write_aggregate_outputs,
    run_sweep,
)
from .specs import (
    ALGORITHM_METHODS,
    DEFAULT_COMPARISON_AXIS,
    build_sweep_points,
    experiments_for_preset,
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
    preset: str = "small",
) -> str:
    """Resolve a named flow while retaining the old axis flag."""

    if experiment == "all":
        if axis is not None:
            raise ValueError("--axis cannot be combined with --experiment all")
        raise ValueError("all selects run_all, not a single experiment")
    selected = experiment if axis is None else axis
    supported = experiments_for_preset(preset)
    if selected not in supported:
        raise ValueError(
            f"unknown experiment {selected!r} for preset {preset!r}; "
            f"choose from {supported}"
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
    """Run exactly one flow supported by ``preset``."""

    selected = resolve_experiment(experiment, axis=axis, preset=preset)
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
    """Run all supported named flows with one shared runner and seed panel."""

    experiments = experiments_for_preset(preset)

    if process_orchestrator is not None:
        points_by_axis = {
            experiment: build_sweep_points(
                preset=preset,
                axis=experiment,
                master_seed=master_seed,
                overrides=overrides,
            )
            for experiment in experiments
        }
        run_all_processes = getattr(process_orchestrator, "run_all", None)
        if not callable(run_all_processes):
            raise TypeError(
                "process_orchestrator must expose run_all(points_by_axis)"
            )
        return run_all_processes(points_by_axis)
    results: dict[str, ExperimentSuiteResult] = {}
    for experiment in experiments:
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
    master_seeds: Sequence[int] | None = None,
    overrides: Mapping[str, int | float] | None = None,
    output_dir: Path | None = None,
    max_workers: int = 2,
    flta_max_workers: int = 1,
    progress_enabled: bool = True,
    rebuild_data_pool: bool = False,
    **orchestrator_kwargs: object,
) -> ExperimentSuiteResult:
    """Run one named flow with independent point worker processes.

    A single seed keeps the historical process-run output layout.  When a
    seed panel is requested, each seed is isolated below ``raw/`` and the
    existing suite aggregation/presentation code combines those results.
    """

    from .process_orchestrator import ProcessOrchestrator

    selected = resolve_experiment(experiment, axis=axis, preset=preset)
    resolved_seeds = _validate_master_seeds(master_seed, master_seeds)
    if len(resolved_seeds) == 1:
        seed = resolved_seeds[0]
        points = build_sweep_points(
            preset=preset,
            axis=selected,
            master_seed=seed,
            overrides=overrides,
        )
        return ProcessOrchestrator(
            output_dir=output_dir or Path("output") / selected,
            methods=methods,
            max_workers=max_workers,
            flta_max_workers=flta_max_workers,
            progress_enabled=progress_enabled,
            master_seed=seed,
            rebuild_data_pool=rebuild_data_pool,
            **orchestrator_kwargs,
        ).run(points)

    seed_results: list[ExperimentSuiteResult] = []
    raw_seed_dirs: dict[str, str] = {}
    for seed in resolved_seeds:
        points = build_sweep_points(
            preset=preset,
            axis=selected,
            master_seed=seed,
            overrides=overrides,
        )
        seed_output_dir = (
            None
            if output_dir is None
            else Path(output_dir) / "raw" / f"seed-{seed}"
        )
        result = ProcessOrchestrator(
            output_dir=seed_output_dir or Path("output") / selected,
            methods=methods,
            max_workers=max_workers,
            flta_max_workers=flta_max_workers,
            write_plots=False,
            progress_enabled=progress_enabled,
            master_seed=seed,
            rebuild_data_pool=rebuild_data_pool,
            **orchestrator_kwargs,
        ).run(points)
        seed_results.append(result)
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


def run_process_all(
    *,
    preset: str = "small",
    methods: Sequence[str] = ALGORITHM_METHODS,
    master_seed: int = 20260717,
    master_seeds: Sequence[int] | None = None,
    overrides: Mapping[str, int | float] | None = None,
    output_dir: Path | None = None,
    max_workers: int = 2,
    flta_max_workers: int = 1,
    progress_enabled: bool = True,
    rebuild_data_pool: bool = False,
    **orchestrator_kwargs: object,
) -> dict[str, ExperimentSuiteResult]:
    """Run every axis sequentially through one process scheduler.

    Axes remain sequential inside each process-backed seed run.  Multi-seed
    panels use the same raw/aggregate layout as the legacy suite.
    """

    from .process_orchestrator import ProcessOrchestrator

    experiments = experiments_for_preset(preset)
    resolved_seeds = _validate_master_seeds(master_seed, master_seeds)
    if len(resolved_seeds) == 1:
        seed = resolved_seeds[0]
        points_by_axis = {
            experiment: build_sweep_points(
                preset=preset,
                axis=experiment,
                master_seed=seed,
                overrides=overrides,
            )
            for experiment in experiments
        }
        return ProcessOrchestrator(
            output_dir=output_dir or Path("output") / preset,
            methods=methods,
            max_workers=max_workers,
            flta_max_workers=flta_max_workers,
            progress_enabled=progress_enabled,
            master_seed=seed,
            rebuild_data_pool=rebuild_data_pool,
            **orchestrator_kwargs,
        ).run_all(points_by_axis)

    seed_results_by_axis: dict[str, list[ExperimentSuiteResult]] = {
        experiment: [] for experiment in experiments
    }
    raw_seed_dirs: dict[str, str] = {}
    for seed in resolved_seeds:
        points_by_axis = {
            experiment: build_sweep_points(
                preset=preset,
                axis=experiment,
                master_seed=seed,
                overrides=overrides,
            )
            for experiment in experiments
        }
        seed_output_dir = (
            None
            if output_dir is None
            else Path(output_dir) / "raw" / f"seed-{seed}"
        )
        results = ProcessOrchestrator(
            output_dir=seed_output_dir or Path("output") / preset,
            methods=methods,
            max_workers=max_workers,
            flta_max_workers=flta_max_workers,
            write_plots=False,
            progress_enabled=progress_enabled,
            master_seed=seed,
            rebuild_data_pool=rebuild_data_pool,
            **orchestrator_kwargs,
        ).run_all(points_by_axis)
        for experiment, result in results.items():
            seed_results_by_axis[experiment].append(result)
        if seed_output_dir is not None:
            raw_seed_dirs[str(seed)] = str(seed_output_dir)

    aggregated: dict[str, ExperimentSuiteResult] = {}
    for experiment, seed_results in seed_results_by_axis.items():
        axis_raw_dirs = {
            str(seed): str(Path(path) / experiment)
            for seed, path in raw_seed_dirs.items()
        }
        aggregate = _aggregate_suite_results(
            seed_results,
            master_seeds=resolved_seeds,
            output_dir=(
                None
                if output_dir is None
                else Path(output_dir) / experiment
            ),
            raw_seed_dirs=axis_raw_dirs,
        )
        aggregated[experiment] = (
            aggregate
            if output_dir is None
            else _write_aggregate_outputs(
                aggregate,
                Path(output_dir) / experiment,
            )
        )
    return aggregated
