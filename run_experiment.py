"""Command-line entry for the synchronous multi-platform experiment."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from config import (
    ConfigOverride,
    ConfigSource,
    DatasetSplit,
    ExperimentConfig,
    ResolvedExperimentConfig,
    load_experiment_config,
    smoke_experiment_config,
    synthetic_experiment_config,
)

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the config.py-backed multi-platform auction simulation."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("train", "eval", "test"),
        required=True,
    )
    parser.add_argument(
        "--method",
        choices=("greedy", "flta"),
        required=True,
    )
    parser.add_argument(
        "--comparison-dataset-split",
        choices=("validation", "test"),
        default=None,
        help=(
            "Explicit split for standalone FLTA evaluation; defaults to "
            "validation for --mode eval and test for --mode test."
        ),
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
    parser.add_argument(
        "--set",
        dest="set_values",
        action="append",
        default=[],
        metavar="DOTTED.PATH=JSON_VALUE",
        help="Strictly override one typed config field; may be repeated.",
    )
    parser.add_argument(
        "--print-resolved-config",
        action="store_true",
        help="Print the resolved config and override audit, then exit.",
    )
    return parser


def _parse_set_expression(expression: str) -> tuple[str, Any]:
    path, separator, serialized = expression.partition("=")
    if not separator or not path or not serialized:
        raise ValueError(
            "--set must be DOTTED.PATH=JSON_VALUE"
        )
    if path == "schema_version" or path.startswith("schema_version."):
        raise ValueError("schema_version cannot be overridden")
    try:
        value = json.loads(
            serialized,
            parse_constant=lambda item: (_ for _ in ()).throw(
                ValueError(f"JSON value must be finite: {item}")
            ),
        )
    except (json.JSONDecodeError, ValueError) as error:
        raise ValueError(
            f"invalid JSON value for --set {path}: {serialized}"
        ) from error
    return path, value


def _snapshot_field(
    snapshot: dict[str, Any],
    path: str,
) -> tuple[dict[str, Any], str]:
    current: dict[str, Any] = snapshot
    parts = path.split(".")
    if any(not part for part in parts):
        raise ValueError(f"unknown configuration path: {path}")
    for part in parts[:-1]:
        value = current.get(part)
        if type(value) is not dict:
            raise ValueError(f"unknown configuration path: {path}")
        current = value
    if parts[-1] not in current:
        raise ValueError(f"unknown configuration path: {path}")
    return current, parts[-1]


def _apply_set_overrides(
    config: ExperimentConfig,
    expressions: Sequence[str],
) -> tuple[ExperimentConfig, tuple[ConfigOverride, ...]]:
    """Apply unique, strict JSON snapshot-field overrides with an audit."""

    snapshot = config.to_snapshot_dict()
    overrides: list[ConfigOverride] = []
    paths: set[str] = set()
    for expression in expressions:
        path, value = _parse_set_expression(expression)
        if path in paths:
            raise ValueError(f"conflicting --set overrides for {path}")
        paths.add(path)
        parent, field_name = _snapshot_field(snapshot, path)
        previous = parent[field_name]
        if not _is_auditable_set_value(value):
            raise ValueError(
                "--set values must be scalar JSON values or arrays of them"
            )
        parent[field_name] = value
        overrides.append(
            ConfigOverride(
                option="--set",
                field_path=path,
                previous_value=previous,
                resolved_value=value,
            )
        )
    if not overrides:
        return config, ()
    try:
        resolved = ExperimentConfig.from_external_json(
            json.dumps(snapshot, ensure_ascii=False, allow_nan=False)
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid --set override: {error}") from error
    return resolved, tuple(overrides)


def _is_auditable_set_value(value: Any) -> bool:
    if value is None or type(value) in {str, int, float, bool}:
        return True
    return type(value) is list and all(
        _is_auditable_set_value(item) for item in value
    )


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
    set_values = tuple(getattr(args, "set_values", ()))
    set_paths = {
        _parse_set_expression(expression)[0]
        for expression in set_values
    }
    if len(set_paths) != len(set_values):
        raise ValueError("conflicting repeated --set override paths")
    special_paths: set[str] = set()

    if args.master_seed is not None:
        special_paths.add("master_seed")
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
        special_paths.update(
            {
                "paths.output_root",
                "paths.checkpoint_dir",
                "paths.manifest_dir",
                "paths.training_log_path",
                "paths.tensorboard_log_dir",
            }
        )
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
        special_paths.add("training.tensorboard_enabled")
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
    conflicts = sorted(set_paths.intersection(special_paths))
    if conflicts:
        raise ValueError(
            "--set conflicts with dedicated CLI override(s): "
            + ", ".join(conflicts)
        )
    config, set_overrides = _apply_set_overrides(config, set_values)
    overrides.extend(set_overrides)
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
    import torch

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
    if args.print_resolved_config:
        print(
            json.dumps(
                config_resolution.to_manifest_dict(),
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 0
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
            / (
                "trainer-episode-"
                f"{config.training.total_episodes:06d}.pt"
            )
        )
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                "profile evaluation requires the preceding FLTA "
                f"training checkpoint: {checkpoint_path}"
            )
    comparison_dataset_split = (
        None
        if args.comparison_dataset_split is None
        else DatasetSplit(args.comparison_dataset_split)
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
                comparison_dataset_split=comparison_dataset_split,
            )
        try:
            summary = execute_experiment(
                runtime=runtime,
                mode=RunMode(args.mode),
                stage_reporter=reporter,
                allow_final_test=args.allow_final_test,
                comparison_dataset_split=comparison_dataset_split,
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
