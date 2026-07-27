"""Command-line entry for the synchronous multi-platform experiment."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Sequence

from config import ExperimentConfig, smoke_experiment_config
from training.Experiment import (
    ExperimentMethod,
    RunMode,
    build_experiment_runtime,
    execute_experiment,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the config.py-backed multi-platform auction simulation."
        )
    )
    parser.add_argument(
        "--mode",
        choices=tuple(item.value for item in RunMode),
        required=True,
    )
    parser.add_argument(
        "--method",
        choices=tuple(item.value for item in ExperimentMethod),
        required=True,
    )
    parser.add_argument(
        "--master-seed",
        type=int,
        default=None,
        help="Explicitly override config.py's master seed.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use config.py's bounded four-platform real-data profile.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Write generated artifacts below this directory.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Resume FLTA numeric state from a trainer checkpoint.",
    )
    parser.add_argument(
        "--tensorboard",
        action="store_true",
        help=(
            "Enable episode metrics below the configured TensorBoard "
            "log directory."
        ),
    )
    return parser


def build_cli_config(args: argparse.Namespace) -> ExperimentConfig:
    """Apply only explicit CLI overrides to the typed Python config."""
    config = (
        smoke_experiment_config(output_root=args.output_root)
        if args.smoke
        else ExperimentConfig()
    )
    if args.master_seed is not None:
        config = replace(config, master_seed=args.master_seed)
    if args.output_root is not None and not args.smoke:
        output_root = args.output_root.resolve()
        config = replace(
            config,
            paths=replace(
                config.paths,
                output_root=output_root,
                checkpoint_dir=output_root / "checkpoints",
                manifest_dir=output_root / "manifests",
                training_log_path=(
                    output_root / "logs" / "training.jsonl"
                ),
                tensorboard_log_dir=output_root / "tensorboard",
            ),
        )
    if args.tensorboard:
        config = replace(
            config,
            training=replace(
                config.training,
                tensorboard_enabled=True,
            ),
        )
    config.validate()
    return config


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = build_cli_config(args)
    checkpoint_path = args.checkpoint
    if (
        checkpoint_path is None
        and args.smoke
        and args.mode == RunMode.EVAL.value
        and args.method == ExperimentMethod.FLTA.value
    ):
        checkpoint_path = (
            config.paths.checkpoint_dir
            / "flta-train"
            / "trainer-episode-000002.pt"
        )
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                "smoke evaluation requires the preceding FLTA smoke "
                f"training checkpoint: {checkpoint_path}"
            )
    runtime = build_experiment_runtime(
        config=config,
        method=ExperimentMethod(args.method),
        checkpoint_path=checkpoint_path,
    )
    summary = execute_experiment(
        runtime=runtime,
        mode=RunMode(args.mode),
    )
    # The entry owns the sole final console summary; components stay silent.
    print(
        json.dumps(
            summary.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
