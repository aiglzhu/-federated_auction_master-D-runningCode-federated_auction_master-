"""Import smoke test for the documented clean-environment dependencies."""

from __future__ import annotations

import importlib
from pathlib import Path
import re
import subprocess
import sys
from zoneinfo import ZoneInfo


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_IMPORT_NAMES = {
    "cryptography": "cryptography",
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
