from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from config import synthetic_experiment_config
from experiments.metrics import AlgorithmResult, aggregate_algorithm_result
from experiments.point_worker import (
    POINT_WORKER_PROTOCOL_VERSION,
    PointWorkerRequest,
    read_point_worker_request,
    write_point_worker_request,
)
from experiments.process_progress import (
    append_event,
    read_json,
    write_json_atomic,
)
from experiments.specs import ExperimentPoint


REPO_ROOT = Path(__file__).resolve().parents[2]


def _tiny_point(seed: int = 17) -> ExperimentPoint:
    return ExperimentPoint(
        preset="small",
        axis_name="default",
        axis_value=None,
        seed=seed,
        parcel_num=4,
        ev_num=4,
        platform_num=2,
        capacity=3,
        serving_range_km=1.5,
        window_start_s=0,
        window_end_s=60,
        pickup_counts_by_platform={"P1": 2, "P2": 2},
        dropoff_counts_by_platform={"P1": 1, "P2": 1},
        ev_counts_by_platform={"P1": 2, "P2": 2},
    )


def _request(
    tmp_path: Path,
    *,
    point: ExperimentPoint | None = None,
    methods: tuple[str, ...] = ("localsum", "mra"),
    output_name: str = "point",
) -> PointWorkerRequest:
    config_path = tmp_path / "base-config.json"
    config_path.write_text(
        synthetic_experiment_config(output_root=tmp_path / "base").to_json(),
        encoding="utf-8",
    )
    output_dir = tmp_path / output_name
    return PointWorkerRequest(
        version=POINT_WORKER_PROTOCOL_VERSION,
        point=(point or _tiny_point()).to_dict(),
        methods=methods,
        base_config_path=str(config_path),
        checkpoint_path=None,
        dataset_split="test",
        canonical_context_path=str(tmp_path / "canonical"),
        road_artifact_path=str(tmp_path / "road"),
        output_dir=str(output_dir),
        flta_slot_dir=str(tmp_path / "flta-slots"),
        flta_max_workers=1,
    )


def test_point_worker_request_round_trip_and_path_validation(tmp_path: Path) -> None:
    request = _request(tmp_path)
    path = tmp_path / "request.json"

    write_point_worker_request(path, request)
    decoded = read_point_worker_request(path)

    assert decoded == request
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == 1

    bad_version = request.to_dict()
    bad_version["version"] = POINT_WORKER_PROTOCOL_VERSION + 1
    with pytest.raises(ValueError, match="protocol version"):
        PointWorkerRequest.from_dict(bad_version)

    escaped = request.to_dict()
    escaped["output_dir"] = str(tmp_path / "point" / ".." / "outside")
    with pytest.raises(ValueError, match="path"):
        PointWorkerRequest.from_dict(escaped)

    non_primitive = request.to_dict()
    non_primitive["point"]["seed"] = {"not": "a scalar"}
    with pytest.raises(ValueError, match="point"):
        PointWorkerRequest.from_dict(non_primitive)


def test_atomic_json_updates_are_never_published_as_temp_files(
    tmp_path: Path,
) -> None:
    progress_path = tmp_path / "progress.json"
    events_path = tmp_path / "events.jsonl"

    for sequence in range(30):
        write_json_atomic(
            progress_path,
            {"state": "running", "sequence": sequence},
        )
        payload = read_json(progress_path)
        assert payload["sequence"] == sequence
        append_event(events_path, {"sequence": sequence})

    assert not list(tmp_path.glob("progress.json.*.tmp"))
    lines = events_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 30
    assert all(json.loads(line)["sequence"] >= 0 for line in lines)


def test_two_real_point_workers_write_results_and_traceback(tmp_path: Path) -> None:
    success = _request(tmp_path, output_name="success")
    failure = _request(
        tmp_path,
        methods=("intentional-failure",),
        output_name="failure",
    )
    success_path = tmp_path / "success-request.json"
    failure_path = tmp_path / "failure-request.json"
    write_point_worker_request(success_path, success)
    write_point_worker_request(failure_path, failure)

    children = [
        subprocess.Popen(
            [sys.executable, "-m", "experiments.point_worker", str(path)],
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for path in (success_path, failure_path)
    ]
    completed = [child.communicate(timeout=120) for child in children]

    assert children[0].returncode == 0, completed[0]
    assert children[1].returncode != 0, completed[1]

    success_dir = Path(success.output_dir)
    failure_dir = Path(failure.output_dir)
    for directory in (success_dir, failure_dir):
        assert (directory / "progress.json").is_file()
        assert (directory / "events.jsonl").is_file()
        assert (directory / "stdout.log").is_file()
        assert (directory / "stderr.log").is_file()

    success_result = json.loads(
        (success_dir / "result.json").read_text(encoding="utf-8")
    )
    failure_result = json.loads(
        (failure_dir / "error.json").read_text(encoding="utf-8")
    )
    assert success_result["status"] == "success"
    assert success_result["pid"] != failure_result["pid"]
    assert set(success_result["algorithms"]) == {"localsum", "mra"}
    assert success_result["algorithms"]["localsum"]["method"] == "localsum"
    reconstructed = AlgorithmResult.from_dict(
        "localsum",
        success_result["algorithms"]["localsum"],
    )
    assert (
        aggregate_algorithm_result(reconstructed).to_dict()
        == success_result["metrics"]["localsum"]
    )
    assert failure_result["status"] == "failed"
    assert "Traceback (most recent call last)" in failure_result["traceback"]
    assert "intentional-failure" in failure_result["traceback"]
    assert read_json(success_dir / "progress.json")["state"] == "succeeded"
    assert read_json(failure_dir / "progress.json")["state"] == "failed"
