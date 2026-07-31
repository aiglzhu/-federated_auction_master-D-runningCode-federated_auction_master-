"""Command-line entry for the synchronous multi-platform experiment."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Sequence

import torch

from config import (
    ConfigOverride,
    ConfigSource,
    ExperimentConfig,
    ResolvedExperimentConfig,
    load_experiment_config,
    smoke_experiment_config,
    synthetic_experiment_config,
)
from training.Experiment import (
    ExperimentMethod,
    RunMode,
    build_experiment_runtime,
    execute_experiment,
)
from training.utils.ProgressUtils import (
    JsonlEventLogger,
    StageReporter,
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
    config_source = parser.add_mutually_exclusive_group()
    config_source.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Load one complete strict schema-versioned JSON config.",
    )
    config_source.add_argument(
        "--smoke",
        action="store_true",
        help="Use config.py's bounded four-platform real-data profile.",
    )
    config_source.add_argument(
        "--synthetic",
        action="store_true",
        help="Use the bounded no-input two-platform synthetic profile.",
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
        "--allow-final-test",
        action="store_true",
        help=(
            "Explicitly unlock the held-out test split after the "
            "configuration and checkpoint are frozen."
        ),
    )
    parser.add_argument(
        "--tensorboard",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Explicitly enable or disable episode TensorBoard metrics."
        ),
    )
    return parser


def resolve_cli_config(
    args: argparse.Namespace,
) -> ResolvedExperimentConfig:
    """Resolve one explicit base and audit only user-supplied overrides."""

    config_path = getattr(args, "config", None)
    if config_path is not None:
        loaded = load_experiment_config(config_path)
        config = loaded.config
        source = loaded.to_config_source()
    elif args.smoke:
        config = smoke_experiment_config()
        source = ConfigSource(kind="smoke")
    elif getattr(args, "synthetic", False):
        config = synthetic_experiment_config()
        source = ConfigSource(kind="synthetic")
    else:
        config = ExperimentConfig()
        source = ConfigSource(kind="default")
    overrides: list[ConfigOverride] = []

    if args.master_seed is not None:
        previous = config.master_seed
        config = replace(config, master_seed=args.master_seed)
        overrides.append(
            ConfigOverride(
                option="--master-seed",
                field_path="master_seed",
                previous_value=previous,
                resolved_value=config.master_seed,
            )
        )
    if args.output_root is not None:
        previous_paths = config.paths
        output_root = args.output_root.resolve()
        resolved_paths = replace(
            config.paths,
            output_root=output_root,
            checkpoint_dir=output_root / "checkpoints",
            manifest_dir=output_root / "manifests",
            training_log_path=(
                output_root / "logs" / "training.jsonl"
            ),
            tensorboard_log_dir=output_root / "tensorboard",
        )
        config = replace(config, paths=resolved_paths)
        for field_name in (
            "output_root",
            "checkpoint_dir",
            "manifest_dir",
            "training_log_path",
            "tensorboard_log_dir",
        ):
            overrides.append(
                ConfigOverride(
                    option="--output-root",
                    field_path=f"paths.{field_name}",
                    previous_value=str(
                        getattr(previous_paths, field_name)
                    ),
                    resolved_value=str(
                        getattr(resolved_paths, field_name)
                    ),
                )
            )
    if args.tensorboard is not None:
        previous = config.training.tensorboard_enabled
        config = replace(
            config,
            training=replace(
                config.training,
                tensorboard_enabled=args.tensorboard,
            ),
        )
        overrides.append(
            ConfigOverride(
                option=(
                    "--tensorboard"
                    if args.tensorboard
                    else "--no-tensorboard"
                ),
                field_path="training.tensorboard_enabled",
                previous_value=previous,
                resolved_value=config.training.tensorboard_enabled,
            )
        )
    config.validate()
    resolved = ResolvedExperimentConfig(
        config=config,
        source=source,
        overrides=tuple(overrides),
    )
    resolved.validate()
    return resolved


def build_cli_config(args: argparse.Namespace) -> ExperimentConfig:
    """Compatibility wrapper returning only the resolved typed config."""
    return resolve_cli_config(args).config


def _configure_torch_cpu_threads(config: ExperimentConfig) -> None:
    """Apply config-backed CPU thread limits before tensor work begins."""
    torch.set_num_threads(config.training.torch_cpu_threads)
    desired_interop = config.training.torch_interop_threads
    if torch.get_num_interop_threads() == desired_interop:
        return
    try:
        torch.set_num_interop_threads(desired_interop)
    except RuntimeError as error:
        raise RuntimeError(
            "training.torch_interop_threads must be configured before "
            "PyTorch parallel work begins"
        ) from error


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config_resolution = resolve_cli_config(args)
    config = config_resolution.config
    _configure_torch_cpu_threads(config)
    if (
        args.mode == RunMode.TEST.value
        and not args.allow_final_test
    ):
        raise PermissionError(
            "--mode test requires --allow-final-test"
        )
    if (
        args.allow_final_test
        and args.mode != RunMode.TEST.value
    ):
        raise ValueError(
            "--allow-final-test is only valid with --mode test"
        )
    if args.mode == RunMode.TEST.value:
        final_manifest = config.paths.manifest_dir / (
            f"{args.method}-test-experiment.json"
        )
        if final_manifest.exists():
            raise FileExistsError(
                "final test already exists for this method/output root; "
                "use a new frozen output root for another study"
            )
    checkpoint_path = args.checkpoint
    if (
        checkpoint_path is None
        and (args.smoke or args.synthetic)
        and args.mode in {
            RunMode.EVAL.value,
            RunMode.TEST.value,
        }
        and args.method == ExperimentMethod.FLTA.value
    ):
        checkpoint_path = (
            config.paths.checkpoint_dir
            / "flta-train"
            / "trainer-episode-000002.pt"
        )
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                "profile evaluation requires the preceding FLTA "
                f"training checkpoint: {checkpoint_path}"
            )
    stage_log_path = (
        config.paths.training_log_path.parent / "stages.jsonl"
    )
    with JsonlEventLogger(stage_log_path) as stage_log:
        reporter = StageReporter(
            enabled=config.progress.enabled,
            stream=sys.stderr,
            event_log=stage_log,
        )
        with reporter.stage(
            "config_resolve",
            source=config_resolution.source.kind,
        ):
            pass
        with reporter.stage(
            "runtime_assemble",
            method=args.method,
        ):
            runtime = build_experiment_runtime(
                config=config,
                method=ExperimentMethod(args.method),
                checkpoint_path=checkpoint_path,
                config_resolution=config_resolution,
                stage_reporter=reporter,
            )
        try:
            summary = execute_experiment(
                runtime=runtime,
                mode=RunMode(args.mode),
                stage_reporter=reporter,
                allow_final_test=args.allow_final_test,
            )
        finally:
            runtime.close()
        with reporter.stage("finalize"):
            pass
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
