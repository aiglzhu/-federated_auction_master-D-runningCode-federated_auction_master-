"""Command-line entry for the shared-environment experiment suite."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

from .flows import (
    EXPERIMENTS,
    resolve_experiment,
    run_all,
    run_experiment,
    run_process_all,
    run_process_experiment,
)
from .orchestrator import _validate_methods
from .specs import (
    ALGORITHM_METHODS,
    DEFAULT_COMPARISON_AXIS,
    build_sweep_points,
    experiments_for_preset,
    get_preset,
)


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            "must be a positive integer"
        ) from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a shared-seed experiment sweep.")
    parser.add_argument(
        "--preset",
        choices=(
            "small",
            "formal_cd",
            "formal_cainiao",
            "formal",
        ),
        default="small",
    )
    parser.add_argument(
        "--experiment",
        choices=(*EXPERIMENTS, "all"),
        default=DEFAULT_COMPARISON_AXIS,
        help="named flow; --axis remains a backward-compatible alias",
    )
    parser.add_argument("--axis", default=None)
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument(
        "--master-seed",
        "--seed",
        dest="master_seed",
        type=int,
        default=20260717,
    )
    parser.add_argument(
        "--master-seeds",
        "--seeds",
        dest="master_seeds",
        nargs="+",
        type=int,
        default=None,
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--max-workers",
        type=_positive_int,
        default=2,
        metavar="N",
        help="maximum number of point processes (default: 2)",
    )
    parser.add_argument(
        "--flta-max-workers",
        type=_positive_int,
        default=1,
        metavar="N",
        help="maximum concurrent FLTA checkpoint loads (default: 1)",
    )
    parser.add_argument(
        "--rebuild-data-pool",
        action="store_true",
        help="rebuild canonical caches before launching points",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="explicit FLTA weights-only checkpoint; omitted means FLTA unavailable",
    )
    parser.add_argument("--base-config", type=Path, default=None)
    parser.add_argument(
        "--dataset-split",
        choices=("train", "validation", "test"),
        default="test",
    )
    parser.add_argument(
        "--runner-module",
        help="Optional module:factory override returning a PointRunner",
    )
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="write points.json without running algorithms")
    return parser


def _load_runner(spec: str) -> Any:
    if ":" not in spec:
        raise ValueError("--runner-module must use module:factory syntax")
    module_name, factory_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    factory = getattr(module, factory_name)
    runner = factory() if callable(factory) else factory
    if not hasattr(runner, "prepare") or not hasattr(runner, "run_algorithm"):
        raise TypeError("runner factory must return a PointRunner")
    return runner


def _validate_cli_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> str | None:
    """Validate cross-argument invariants before creating any artifacts."""

    if args.flta_max_workers > args.max_workers:
        parser.error("--flta-max-workers cannot exceed --max-workers")
    if args.master_seed < 0:
        parser.error("--master-seed must be a non-negative integer")
    if args.master_seeds is not None:
        if any(seed < 0 for seed in args.master_seeds):
            parser.error("--master-seeds must contain non-negative integers")
        if len(set(args.master_seeds)) != len(args.master_seeds):
            parser.error("--master-seeds values must be unique")
    if not args.runner_module:
        if args.preset in {"formal", "formal_cd", "formal_cainiao"} and (
            args.dataset_split != "test"
        ):
            parser.error(
                "formal data profiles only support "
                "--dataset-split test"
            )
        if args.dataset_split == "train":
            parser.error(
                "built-in process runs do not support "
                "--dataset-split train; choose validation or test"
            )
    if args.experiment == "all":
        if args.axis is not None:
            parser.error("--axis cannot be combined with --experiment all")
        selected = None
    else:
        try:
            selected = resolve_experiment(
                args.experiment,
                axis=args.axis,
                preset=args.preset,
            )
        except ValueError as error:
            parser.error(str(error))
    if args.methods is None:
        methods = (
            ("localsum", "flta")
            if args.preset in {"formal", "formal_cd"}
            and selected == DEFAULT_COMPARISON_AXIS
            else ALGORITHM_METHODS
        )
        args.methods = list(methods)
    try:
        _validate_methods(args.methods)
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    return selected


def _status_failed(result: Any) -> bool:
    """Return whether a suite result contains an isolated point failure."""

    if isinstance(result, dict):
        return any(_status_failed(value) for value in result.values())
    return bool(
        getattr(result, "status", None) == "failed"
        or getattr(result, "failures", ())
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    selected = _validate_cli_args(parser, args)
    preset = get_preset(args.preset).name
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        experiments = experiments_for_preset(preset)
        if args.experiment == "all":
            payload = {
                "preset": preset,
                "experiments": {
                    experiment: [
                        point.to_dict()
                        for point in build_sweep_points(
                            preset=preset,
                            axis=experiment,
                            master_seed=args.master_seed,
                        )
                    ]
                    for experiment in experiments
                },
            }
        else:
            assert selected is not None
            points = build_sweep_points(
                preset=preset,
                axis=selected,
                master_seed=args.master_seed,
            )
            payload = {
                "preset": preset,
                "experiment": selected,
                "axis": selected,
                "master_seeds": args.master_seeds or [args.master_seed],
                "points": [point.to_dict() for point in points],
            }
        (output_dir / "points.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return 0

    methods = tuple(args.methods)
    if args.runner_module:
        try:
            runner = _load_runner(args.runner_module)
        except Exception as error:  # noqa: BLE001 - make CLI input errors clear
            parser.error(f"invalid --runner-module: {error}")
        if args.experiment == "all":
            results = run_all(
                point_runner=runner,
                preset=preset,
                methods=methods,
                master_seed=args.master_seed,
                master_seeds=args.master_seeds,
                output_dir=output_dir,
                max_workers=args.max_workers,
                progress_enabled=not args.no_progress,
            )
        else:
            assert selected is not None
            result = run_experiment(
                point_runner=runner,
                experiment=args.experiment,
                axis=args.axis,
                preset=preset,
                methods=methods,
                master_seed=args.master_seed,
                master_seeds=args.master_seeds,
                output_dir=output_dir,
                max_workers=args.max_workers,
                progress_enabled=not args.no_progress,
            )
            results = result
    else:
        # Process-backed runs receive only primitive/path options.  The point
        # worker loads the configuration and selected split in its own
        # interpreter, so importing the simulator here is unnecessary.
        from config import DatasetSplit

        dataset_split = DatasetSplit(args.dataset_split)
        process_options = {
            "preset": preset,
            "methods": methods,
            "master_seed": args.master_seed,
            "master_seeds": args.master_seeds,
            "output_dir": output_dir,
            "max_workers": args.max_workers,
            "flta_max_workers": args.flta_max_workers,
            "rebuild_data_pool": args.rebuild_data_pool,
            "base_config_path": args.base_config,
            "checkpoint_path": args.checkpoint,
            "dataset_split": dataset_split,
            # FLTA's comparison split is intentionally not allowed to drift
            # from the prepared split in either process or legacy paths.
            "comparison_dataset_split": dataset_split,
            "progress_enabled": not args.no_progress,
        }
        if args.experiment == "all":
            results = run_process_all(**process_options)
        else:
            assert selected is not None
            results = run_process_experiment(
                experiment=args.experiment,
                axis=args.axis,
                **process_options,
            )

    if isinstance(results, dict):
        payload = {
            "experiments": {
                name: result.to_dict(include_platform_series=False)
                for name, result in results.items()
            }
        }
    else:
        payload = results.to_dict(include_platform_series=False)
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 1 if _status_failed(results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
