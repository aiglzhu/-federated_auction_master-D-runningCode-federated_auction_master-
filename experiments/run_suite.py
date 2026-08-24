"""Command-line entry for the shared-environment experiment suite."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

from .flows import EXPERIMENTS, run_all, run_experiment, resolve_experiment
from .specs import (
    ALGORITHM_METHODS,
    DEFAULT_COMPARISON_AXIS,
    build_sweep_points,
    get_preset,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a shared-seed experiment sweep.")
    parser.add_argument(
        "--preset",
        choices=("small", "formal_cd", "formal"),
        default="small",
    )
    parser.add_argument(
        "--experiment",
        choices=(*EXPERIMENTS, "all"),
        default=DEFAULT_COMPARISON_AXIS,
        help="named flow; --axis remains a backward-compatible alias",
    )
    parser.add_argument("--axis", default=None)
    parser.add_argument("--methods", nargs="+", default=list(ALGORITHM_METHODS))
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
    parser.add_argument("--max-workers", type=int, choices=(1, 2), default=1)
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


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    preset = get_preset(args.preset).name
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        if args.experiment == "all":
            if args.axis is not None:
                raise SystemExit("--axis cannot be combined with --experiment all")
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
                    for experiment in EXPERIMENTS
                },
            }
        else:
            selected = resolve_experiment(args.experiment, axis=args.axis)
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
    if args.runner_module:
        runner = _load_runner(args.runner_module)
    else:
        from config import DatasetSplit, load_experiment_config

        from .environment_runner import ChengduPointRunner

        runner = ChengduPointRunner(
            base_config=(
                None
                if args.base_config is None
                else load_experiment_config(args.base_config).config
            ),
            checkpoint_path=args.checkpoint,
            output_root=output_dir / "runtime",
            dataset_split=DatasetSplit(args.dataset_split),
        )
    if args.experiment == "all":
        if args.axis is not None:
            raise SystemExit("--axis cannot be combined with --experiment all")
        results = run_all(
            point_runner=runner,
            preset=preset,
            methods=args.methods,
            master_seed=args.master_seed,
            master_seeds=args.master_seeds,
            output_dir=output_dir,
            max_workers=args.max_workers,
            progress_enabled=not args.no_progress,
        )
        payload = {
            "experiments": {
                name: result.to_dict(include_platform_series=False)
                for name, result in results.items()
            }
        }
    else:
        result = run_experiment(
            point_runner=runner,
            experiment=args.experiment,
            axis=args.axis,
            preset=preset,
            methods=args.methods,
            master_seed=args.master_seed,
            master_seeds=args.master_seeds,
            output_dir=output_dir,
            max_workers=args.max_workers,
            progress_enabled=not args.no_progress,
        )
        payload = result.to_dict(include_platform_series=False)
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
