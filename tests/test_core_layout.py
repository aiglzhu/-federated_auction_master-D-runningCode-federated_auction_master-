"""Regression checks for the supported source-tree boundary."""

from __future__ import annotations

from pathlib import Path

import flta


PROJECT_ROOT = Path(__file__).resolve().parents[1]

LEGACY_PATHS = (
    "Platform.py",
    "TrainBidPolicy.py",
    "Tensorboard present RL-Training",
    "config/experiment.json",
    "config/rl_settings.json",
    "flta/auction.py",
    "flta/data.py",
    "flta/engine.py",
    "flta/federated.py",
    "flta/matching.py",
    "flta/models.py",
    "flta/monitoring.py",
    "flta/privacy.py",
    "flta/router.py",
    "benchmarks/benchmark_simulation_hotpaths.py",
    "tests/test_flta.py",
    "tests/test_performance_regressions.py",
    "docs/plans/2026-07-23-simulation-hot-path-optimization.md",
)


def test_legacy_paths_are_absent_from_supported_tree() -> None:
    existing = [
        relative_path
        for relative_path in LEGACY_PATHS
        if _case_sensitive_exists(relative_path)
    ]

    assert existing == []


def _case_sensitive_exists(relative_path: str) -> bool:
    """Check the declared source spelling even on case-insensitive Windows."""

    current = PROJECT_ROOT
    for part in Path(relative_path).parts:
        if not current.is_dir():
            return False
        match = next(
            (child for child in current.iterdir() if child.name == part),
            None,
        )
        if match is None:
            return False
        current = match
    return True


def test_local_legacy_archive_is_ignored_at_repository_root() -> None:
    ignore_rules = {
        line.strip()
        for line in (PROJECT_ROOT / ".gitignore").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }

    assert "/legacy/" in ignore_rules


def test_flta_package_does_not_export_obsolete_engine_or_models() -> None:
    obsolete_exports = (
        "ElectricVehicle",
        "ExperimentMetrics",
        "FLTAConfig",
        "FLTAEngine",
        "Parcel",
        "Platform",
    )

    assert [
        name for name in obsolete_exports if hasattr(flta, name)
    ] == []
