"""Import smoke test for the documented clean-environment dependencies."""

from __future__ import annotations

import importlib
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from zoneinfo import ZoneInfo

import pytest


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_IMPORT_NAMES = {
    "cryptography": "cryptography",
    "matplotlib": "matplotlib",
    "networkx": "networkx",
    "numpy": "numpy",
    "pytest": "pytest",
    "ruff": "ruff",
    "scipy": "scipy",
    "tensorboard": "tensorboard",
    "torch": "torch",
    "tqdm": "tqdm",
    "tzdata": "tzdata",
}
_RUNTIME_REQUIREMENTS = frozenset(
    {
        "cryptography",
        "matplotlib",
        "networkx",
        "numpy",
        "scipy",
        "tensorboard",
        "torch",
        "tqdm",
    }
)


def test_declared_requirements_and_production_entrypoints_import() -> None:
    requirements_path = _PROJECT_ROOT / "requirements.txt"
    assert requirements_path.is_file(), "requirements.txt is missing"
    declared = {
        re.split(r"[<>=!~;\[]", line, maxsplit=1)[0].strip().lower()
        for line in requirements_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }

    assert _RUNTIME_REQUIREMENTS.issubset(declared)
    assert declared.issubset(_IMPORT_NAMES)
    for distribution_name in sorted(declared):
        if distribution_name == "tzdata" and sys.platform != "win32":
            continue
        importlib.import_module(_IMPORT_NAMES[distribution_name])

    cold_import = subprocess.run(
        (
            sys.executable,
            "-c",
            (
                "import utility; "
                "from env import Environment; "
                "assert Environment.__name__ == 'Environment'"
            ),
        ),
        cwd=_PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert cold_import.returncode == 0, cold_import.stderr

    for module_name in (
        "config",
        "env.Environment",
        "baseline.Greedy",
        "flta.DDQN",
        "flta.FLTA",
        "flta.Auction",
        "flta.FederatedLearning",
        "flta.Privacy",
        "training.Experiment",
        "training.Trainer",
        "run_experiment",
    ):
        importlib.import_module(module_name)


def test_tensorboard_version_avoids_the_protobuf_six_transition() -> None:
    requirement_lines = (
        _PROJECT_ROOT / "requirements.txt"
    ).read_text(encoding="utf-8").splitlines()
    tensorboard_requirement = next(
        line.strip()
        for line in requirement_lines
        if line.strip().lower().startswith("tensorboard")
    )

    assert ">=2.16" in tensorboard_requirement
    assert "<2.21" in tensorboard_requirement


def test_windows_install_declares_iana_timezone_data() -> None:
    requirement_lines = (
        _PROJECT_ROOT / "requirements.txt"
    ).read_text(encoding="utf-8").splitlines()
    timezone_requirements = [
        line.strip()
        for line in requirement_lines
        if line.strip().lower().startswith("tzdata")
    ]

    assert len(timezone_requirements) == 1
    assert 'platform_system == "Windows"' in timezone_requirements[0]
    assert ZoneInfo("Asia/Shanghai").key == "Asia/Shanghai"


def test_cli_can_enable_tensorboard_and_rebase_its_output(
    tmp_path: Path,
) -> None:
    from run_experiment import build_cli_config, build_parser

    args = build_parser().parse_args(
        (
            "--mode",
            "train",
            "--method",
            "flta",
            "--smoke",
            "--tensorboard",
            "--output-root",
            str(tmp_path / "run"),
        )
    )

    config = build_cli_config(args)

    assert config.training.tensorboard_enabled is True
    assert config.paths.tensorboard_log_dir == (
        tmp_path / "run" / "tensorboard"
    ).resolve()


def test_cli_config_source_is_exclusive_and_tensorboard_is_three_state(
    tmp_path: Path,
) -> None:
    from run_experiment import build_parser

    parser = build_parser()
    common = ("--mode", "train", "--method", "flta")
    with pytest.raises(SystemExit) as raised:
        parser.parse_args(
            (
                *common,
                "--smoke",
                "--config",
                str(tmp_path / "config.json"),
            )
        )

    assert raised.value.code == 2
    assert parser.parse_args(common).tensorboard is None
    assert parser.parse_args((*common, "--tensorboard")).tensorboard is True
    assert (
        parser.parse_args((*common, "--no-tensorboard")).tensorboard
        is False
    )


def test_cli_set_overrides_are_typed_audited_and_do_not_import_torch() -> None:
    from run_experiment import build_parser, resolve_cli_config

    args = build_parser().parse_args(
        (
            "--mode",
            "train",
            "--method",
            "flta",
            "--synthetic",
            "--set",
            "ddqn.batch_size=8",
            "--set",
            "ddqn.hidden_dims=[32,16]",
            "--set",
            "routing.candidate_ev_limit=3",
            "--set",
            "routing.insertion_candidate_limit=null",
        )
    )

    resolved = resolve_cli_config(args)

    assert resolved.config.ddqn.batch_size == 8
    assert resolved.config.ddqn.hidden_dims == (32, 16)
    assert resolved.config.routing.candidate_ev_limit == 3
    assert resolved.config.routing.insertion_candidate_limit is None
    assert [override.field_path for override in resolved.overrides] == [
        "ddqn.batch_size",
        "ddqn.hidden_dims",
        "routing.candidate_ev_limit",
        "routing.insertion_candidate_limit",
    ]
    assert resolved.overrides[1].previous_value == [64, 64]
    assert resolved.overrides[1].resolved_value == [32, 16]


@pytest.mark.parametrize(
    "set_values,error",
    (
        (("unknown.value=1",), "unknown configuration path"),
        (("ddqn.batch_size=\"8\"",), "invalid --set override"),
        (("schema_version=20",), "schema_version cannot be overridden"),
        (("ddqn.batch_size=8", "ddqn.batch_size=16"), "conflicting"),
    ),
)
def test_cli_set_rejects_unknown_schema_type_and_conflicts(
    set_values: tuple[str, ...],
    error: str,
) -> None:
    from run_experiment import build_parser, resolve_cli_config

    argv = ["--mode", "train", "--method", "flta"]
    for value in set_values:
        argv.extend(("--set", value))

    with pytest.raises(ValueError, match=error):
        resolve_cli_config(build_parser().parse_args(argv))


def test_cli_set_rejects_conflict_with_dedicated_override() -> None:
    from run_experiment import build_parser, resolve_cli_config

    args = build_parser().parse_args(
        (
            "--mode",
            "train",
            "--method",
            "flta",
            "--master-seed",
            "91",
            "--set",
            "master_seed=92",
        )
    )

    with pytest.raises(ValueError, match="conflicts with dedicated"):
        resolve_cli_config(args)


def test_cli_can_print_resolved_config_without_loading_training_runtime(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from run_experiment import main

    assert main(
        (
            "--mode",
            "train",
            "--method",
            "flta",
            "--synthetic",
            "--set",
            "training.total_episodes=3",
            "--print-resolved-config",
        )
    ) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["resolved_config"]["training"]["total_episodes"] == 3
    assert printed["overrides"][-1]["field_path"] == "training.total_episodes"


def test_cli_json_config_preserves_values_without_implicit_overrides(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    from config import ExperimentConfig
    from run_experiment import build_parser, resolve_cli_config

    base = ExperimentConfig()
    configured = replace(
        base,
        training=replace(
            base.training,
            tensorboard_enabled=True,
        ),
    )
    config_path = tmp_path / "experiment.json"
    source_bytes = (configured.to_json() + "\n").encode("utf-8")
    config_path.write_bytes(source_bytes)
    args = build_parser().parse_args(
        (
            "--mode",
            "train",
            "--method",
            "flta",
            "--config",
            str(config_path),
        )
    )

    resolved = resolve_cli_config(args)

    assert resolved.config == configured
    assert resolved.source.kind == "json"
    assert resolved.source.content_sha256 == (
        sha256(source_bytes).hexdigest()
    )
    assert resolved.overrides == ()


def test_cli_records_only_explicit_overrides_and_rebases_all_outputs(
    tmp_path: Path,
) -> None:
    from config import ExperimentConfig
    from run_experiment import (
        build_cli_config,
        build_parser,
        resolve_cli_config,
    )

    source = ExperimentConfig()
    config_path = tmp_path / "experiment.json"
    config_path.write_text(source.to_json(), encoding="utf-8")
    output_root = tmp_path / "resolved-output"
    args = build_parser().parse_args(
        (
            "--mode",
            "train",
            "--method",
            "flta",
            "--config",
            str(config_path),
            "--master-seed",
            "91",
            "--output-root",
            str(output_root),
            "--no-tensorboard",
        )
    )

    resolved = resolve_cli_config(args)
    config = resolved.config

    assert build_cli_config(args) == config
    assert config.master_seed == 91
    assert config.paths.output_root == output_root.resolve()
    assert config.paths.checkpoint_dir == output_root.resolve() / "checkpoints"
    assert config.paths.manifest_dir == output_root.resolve() / "manifests"
    assert config.paths.training_log_path == (
        output_root.resolve() / "logs" / "training.jsonl"
    )
    assert config.paths.tensorboard_log_dir == (
        output_root.resolve() / "tensorboard"
    )
    assert config.training.tensorboard_enabled is False
    assert [
        (override.option, override.field_path)
        for override in resolved.overrides
    ] == [
        ("--master-seed", "master_seed"),
        ("--output-root", "paths.output_root"),
        ("--output-root", "paths.checkpoint_dir"),
        ("--output-root", "paths.manifest_dir"),
        ("--output-root", "paths.training_log_path"),
        ("--output-root", "paths.tensorboard_log_dir"),
        ("--no-tensorboard", "training.tensorboard_enabled"),
    ]
