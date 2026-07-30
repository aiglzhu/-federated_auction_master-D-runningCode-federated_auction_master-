"""Run a reproducible, artifact-checked experiment matrix.

The runner only schedules variants implemented by the production runtime.
Unsupported preregistered ablations are reported explicitly in dry-run and
summary artifacts instead of being approximated silently.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Iterable

from config import (
    AuctionMechanism,
    ConfigSource,
    ExperimentConfig,
    FLTAMode,
    RandomMode,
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


_REQUIRED_MANIFEST_FIELDS = frozenset(
    {
        "schema_version",
        "method",
        "mode",
        "config_fingerprint",
        "config_resolution",
        "behavior_versions",
        "source_control",
        "runtime_randomness",
        "data_split",
        "data_splits",
        "config",
        "partition",
        "seed_audit",
        "model",
        "execution",
        "manifest_fingerprint",
    }
)

_UNSUPPORTED_PREREGISTERED_ABLATIONS = {
    "random_policy": (
        "no production RandomParcelPolicy exists"
    ),
    "constant_embedding": (
        "federated clients expose learned or disabled knowledge only"
    ),
    "legacy_wait_reward": (
        "the unsafe discounted WAIT reward was removed from schema 14"
    ),
    "independent_multi_parcel_selector": (
        "production selection is intentionally shadow-sequential"
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run supported RL/FL paper experiment variants.",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--smoke", action="store_true")
    source.add_argument("--config", type=Path)
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--seeds",
        default="20260717,20260718,20260719",
        help="Comma-separated non-negative master seeds.",
    )
    parser.add_argument(
        "--flta-modes",
        default=",".join(
            (
                FLTAMode.REGION_NON_DP_NO_FL.value,
                FLTAMode.PRIVATE_DP_FL_CLEAR.value,
                FLTAMode.PRIVATE_DP_FL_MASKED.value,
            )
        ),
    )
    parser.add_argument(
        "--mechanisms",
        default=",".join(
            (
                AuctionMechanism.PAPER_BASELINE.value,
                AuctionMechanism.CONTRIBUTION_AWARE_V1.value,
            )
        ),
    )
    parser.add_argument(
        "--include-greedy",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--validation",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="Unlock each run's held-out test exactly once.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _csv_values(value: str) -> tuple[str, ...]:
    values = tuple(
        item.strip() for item in value.split(",") if item.strip()
    )
    if not values:
        raise ValueError("matrix dimension cannot be empty")
    return values


def _base_config(args: argparse.Namespace) -> ExperimentConfig:
    if args.config is not None:
        return load_experiment_config(args.config).config
    if args.smoke:
        return smoke_experiment_config()
    return synthetic_experiment_config()


def _matrix_configs(
    args: argparse.Namespace,
) -> Iterable[tuple[str, ExperimentMethod, ExperimentConfig]]:
    base = _base_config(args)
    seeds = tuple(int(item) for item in _csv_values(args.seeds))
    if any(seed < 0 for seed in seeds):
        raise ValueError("matrix seeds must be non-negative")
    modes = tuple(
        FLTAMode(item) for item in _csv_values(args.flta_modes)
    )
    mechanisms = tuple(
        AuctionMechanism(item)
        for item in _csv_values(args.mechanisms)
    )
    root = args.output_root.resolve()
    for seed in seeds:
        for mode in modes:
            federated = replace(
                base.federated,
                enabled=mode.federation_enabled,
                secure_aggregation_enabled=(
                    mode.secure_aggregation_enabled
                ),
            )
            for mechanism in mechanisms:
                methods = [ExperimentMethod.FLTA]
                if args.include_greedy:
                    methods.insert(0, ExperimentMethod.GREEDY)
                for method in methods:
                    run_id = (
                        f"seed-{seed}-{method.value}-"
                        f"{mode.value}-{mechanism.value}"
                    )
                    output = root / run_id
                    config = replace(
                        base,
                        master_seed=seed,
                        random_mode=(
                            RandomMode.RESEARCH_REPRODUCIBLE
                        ),
                        flta_mode=mode,
                        federated=federated,
                        auction=replace(
                            base.auction,
                            mechanism=mechanism,
                        ),
                        paths=replace(
                            base.paths,
                            output_root=output,
                            checkpoint_dir=output / "checkpoints",
                            manifest_dir=output / "manifests",
                            training_log_path=(
                                output / "logs" / "training.jsonl"
                            ),
                            tensorboard_log_dir=(
                                output / "tensorboard"
                            ),
                        ),
                    )
                    config.validate()
                    yield run_id, method, config


def validate_experiment_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    missing = sorted(_REQUIRED_MANIFEST_FIELDS - set(payload))
    if missing:
        raise ValueError(
            f"experiment manifest omits required fields: {missing}"
        )
    if (
        payload["config_fingerprint"]
        != payload["resolved_config_fingerprint"]
        or payload["data_split"]["role"]
        != payload["data_splits"]["active_role"]
    ):
        raise ValueError("experiment manifest fingerprints/roles differ")
    execution = payload["execution"]
    for field in (
        "platform_profit_totals",
        "platform_profit_breakdowns",
        "action_reward_totals",
        "cooperation_metrics",
    ):
        if field not in execution:
            raise ValueError(
                f"experiment execution omits {field}"
            )
    return payload


def main() -> int:
    args = build_parser().parse_args()
    runs = tuple(_matrix_configs(args))
    plan = {
        "run_count": len(runs),
        "run_ids": [run_id for run_id, _, _ in runs],
        "unsupported_preregistered_ablations": (
            _UNSUPPORTED_PREREGISTERED_ABLATIONS
        ),
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    plan_path = args.output_root / "matrix-plan.json"
    plan_path.write_text(
        json.dumps(plan, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if args.dry_run:
        print(json.dumps(plan, sort_keys=True))
        return 0

    records: list[dict[str, Any]] = []
    for run_id, method, config in runs:
        resolution = ResolvedExperimentConfig(
            config=config,
            source=ConfigSource(kind="programmatic"),
        )
        runtime = build_experiment_runtime(
            config=config,
            method=method,
            config_resolution=resolution,
        )
        summaries = [
            execute_experiment(
                runtime=runtime,
                mode=RunMode.TRAIN,
            )
        ]
        if args.validation:
            summaries.append(
                execute_experiment(
                    runtime=runtime,
                    mode=RunMode.EVAL,
                )
            )
        if args.final_test:
            summaries.append(
                execute_experiment(
                    runtime=runtime,
                    mode=RunMode.TEST,
                    allow_final_test=True,
                )
            )
        for summary in summaries:
            manifest = validate_experiment_manifest(
                summary.experiment_manifest_path
            )
            records.append(
                {
                    "run_id": run_id,
                    "mode": summary.mode.value,
                    "method": method.value,
                    "manifest_path": str(
                        summary.experiment_manifest_path
                    ),
                    "manifest_fingerprint": (
                        manifest["manifest_fingerprint"]
                    ),
                    "platform_profit_totals": dict(
                        summary.platform_profit_totals
                    ),
                    "cooperation_metrics": dict(
                        summary.cooperation_metrics
                    ),
                }
            )
    summary_path = args.output_root / "matrix-summary.json"
    summary_path.write_text(
        json.dumps(
            {
                **plan,
                "records": records,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "run_count": len(runs),
                "record_count": len(records),
                "summary_path": str(summary_path),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
