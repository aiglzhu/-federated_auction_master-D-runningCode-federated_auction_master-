"""Import smoke test for the documented clean-environment dependencies."""

from __future__ import annotations

import importlib
from pathlib import Path
import re
import subprocess
import sys


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_IMPORT_NAMES = {
    "cryptography": "cryptography",
    "networkx": "networkx",
    "numpy": "numpy",
    "pytest": "pytest",
    "ruff": "ruff",
    "scipy": "scipy",
    "torch": "torch",
    "tqdm": "tqdm",
}
_RUNTIME_REQUIREMENTS = frozenset(
    {
        "cryptography",
        "networkx",
        "numpy",
        "scipy",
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
