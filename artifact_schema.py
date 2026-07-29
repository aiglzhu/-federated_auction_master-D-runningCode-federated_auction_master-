"""Central behavior and persisted-artifact version identifiers."""

from __future__ import annotations

from pathlib import Path
import subprocess


AUCTION_MECHANISM_VERSION = "paper-reverse-vickrey-v1"
REWARD_SCHEMA_VERSION = 1
PROFIT_REPORT_SCHEMA_VERSION = 1
AUTHORIZED_FL_FEATURE_SCHEMA_VERSION = 1
DDQN_CHECKPOINT_SCHEMA_VERSION = 1
DATA_SPLIT_MANIFEST_SCHEMA_VERSION = 1
EXPERIMENT_MANIFEST_SCHEMA_VERSION = 6
TRAINER_MANIFEST_SCHEMA_VERSION = 5

_PROJECT_ROOT = Path(__file__).resolve().parent


def behavior_versions() -> dict[str, str | int]:
    """Return a fresh JSON-safe description of behavior-relevant versions."""

    return {
        "auction_mechanism": AUCTION_MECHANISM_VERSION,
        "reward_schema": REWARD_SCHEMA_VERSION,
        "profit_report_schema": PROFIT_REPORT_SCHEMA_VERSION,
        "authorized_fl_feature_schema": (
            AUTHORIZED_FL_FEATURE_SCHEMA_VERSION
        ),
        "ddqn_checkpoint_schema": DDQN_CHECKPOINT_SCHEMA_VERSION,
        "data_split_manifest_schema": DATA_SPLIT_MANIFEST_SCHEMA_VERSION,
        "experiment_manifest_schema": (
            EXPERIMENT_MANIFEST_SCHEMA_VERSION
        ),
        "trainer_manifest_schema": TRAINER_MANIFEST_SCHEMA_VERSION,
    }


def source_control_provenance() -> dict[str, str | bool | None]:
    """Return bounded Git provenance without paths, diffs, or identities."""

    revision = _run_git(["git", "rev-parse", "HEAD"])
    status = _run_git(
        [
            "git",
            "status",
            "--porcelain",
            "--untracked-files=normal",
        ]
    )
    commit = None
    if revision is not None and revision.returncode == 0:
        candidate = revision.stdout.strip().lower()
        if (
            len(candidate) == 40
            and all(character in "0123456789abcdef" for character in candidate)
        ):
            commit = candidate
    dirty = (
        bool(status.stdout.strip())
        if status is not None and status.returncode == 0
        else None
    )
    return {
        "commit": commit,
        "dirty": dirty,
    }


def _run_git(
    command: list[str],
) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            command,
            cwd=_PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
