from __future__ import annotations

from importlib import import_module
import json
from pathlib import Path
import subprocess


_EXPECTED_BEHAVIOR_VERSIONS = {
    "mechanism_lineage": "update-0811-staged",
    "auction_mechanism": "versioned-auction-v2",
    "reward_schema": 2,
    "profit_report_schema": 2,
    "authorized_fl_feature_schema": 2,
    "ddqn_checkpoint_schema": 2,
    "data_split_manifest_schema": 1,
    "experiment_manifest_schema": 7,
    "trainer_manifest_schema": 6,
}


def test_behavior_versions_are_stable_json_safe_values() -> None:
    schema = import_module("artifact_schema")

    first = schema.behavior_versions()
    first["reward_schema"] = 999
    second = schema.behavior_versions()

    assert type(second) is dict
    assert second == _EXPECTED_BEHAVIOR_VERSIONS
    assert json.loads(json.dumps(second)) == _EXPECTED_BEHAVIOR_VERSIONS


def test_source_control_provenance_records_only_commit_and_dirty(
    monkeypatch,
) -> None:
    schema = import_module("artifact_schema")
    calls: list[tuple[str, ...]] = []

    def fake_run(
        command: list[str],
        *,
        cwd: Path,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        del cwd, capture_output, text, check
        calls.append(tuple(command))
        if command == ["git", "rev-parse", "HEAD"]:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout=("a" * 40) + "\n",
                stderr="",
            )
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=" M training/Trainer.py\n",
            stderr="",
        )

    monkeypatch.setattr(schema.subprocess, "run", fake_run)

    assert schema.source_control_provenance() == {
        "commit": "a" * 40,
        "dirty": True,
    }
    assert calls == [
        ("git", "rev-parse", "HEAD"),
        ("git", "status", "--porcelain", "--untracked-files=normal"),
    ]


def test_source_control_provenance_is_honest_when_git_is_unavailable(
    monkeypatch,
) -> None:
    schema = import_module("artifact_schema")

    def unavailable(*_args, **_kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(schema.subprocess, "run", unavailable)

    assert schema.source_control_provenance() == {
        "commit": None,
        "dirty": None,
    }


def test_source_control_provenance_is_honest_outside_a_git_repository(
    monkeypatch,
) -> None:
    schema = import_module("artifact_schema")
    calls: list[tuple[str, ...]] = []

    def not_a_repository(
        command: list[str],
        *,
        cwd: Path,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        del cwd, capture_output, text, check
        calls.append(tuple(command))
        return subprocess.CompletedProcess(
            command,
            128,
            stdout="",
            stderr="fatal: not a git repository\n",
        )

    monkeypatch.setattr(schema.subprocess, "run", not_a_repository)

    assert schema.source_control_provenance() == {
        "commit": None,
        "dirty": None,
    }
    assert calls == [
        ("git", "rev-parse", "HEAD"),
        ("git", "status", "--porcelain", "--untracked-files=normal"),
    ]
