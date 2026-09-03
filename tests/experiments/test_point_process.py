from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from config import (
    DatasetSplit,
    ExperimentConfig,
    ResolvedExperimentConfig,
    synthetic_experiment_config,
)
from env.Environment import Environment
from experiments.environment_runner import (
    ChengduPointRunner,
    PreparedExperimentPoint,
)
from experiments.metrics import (
    AggregatedAlgorithmResult,
    AlgorithmResult,
    aggregate_algorithm_result,
)
from experiments.point_worker import (
    POINT_WORKER_PROTOCOL_VERSION,
    PointWorkerRequest,
    _validate_runtime_inputs,
    run_point_worker,
    read_point_worker_request,
    write_point_worker_request,
)
from experiments.process_progress import (
    PointAlreadyOwnedError,
    PointOwnerLock,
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
    dataset_split: str = "test",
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
        dataset_split=dataset_split,
        canonical_context_path=str(tmp_path / "canonical"),
        road_artifact_path=str(tmp_path / "road"),
        output_dir=str(output_dir),
        flta_slot_dir=str(tmp_path / "flta-slots"),
        flta_max_workers=1,
        trusted_root_path=str(tmp_path),
        canonical_context_fingerprint=None,
        road_artifact_fingerprint=None,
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

    unsafe_axis = request.to_dict()
    unsafe_axis["point"]["axis_name"] = "parcel_num"
    unsafe_axis["point"]["axis_value"] = "../escape"
    unsafe_axis["point"]["point_id"] = "small-parcel_num-../escape"
    with pytest.raises((TypeError, ValueError), match="axis_value"):
        PointWorkerRequest.from_dict(unsafe_axis)

    root = tmp_path / "trusted-root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    escaped_output = request.to_dict()
    escaped_output["trusted_root_path"] = str(root)
    escaped_output["output_dir"] = str(outside)
    with pytest.raises(ValueError, match="containment"):
        PointWorkerRequest.from_dict(escaped_output)

    linked_context = root / "linked-context"
    linked_context.symlink_to(outside, target_is_directory=True)
    symlinked = request.to_dict()
    symlinked["trusted_root_path"] = str(root)
    symlinked["canonical_context_path"] = str(linked_context)
    with pytest.raises(ValueError, match="symlink"):
        PointWorkerRequest.from_dict(symlinked)


def test_formal_worker_rejects_context_manifest_for_a_different_split(
    tmp_path: Path,
) -> None:
    point = replace(
        _tiny_point(),
        preset="formal_cd",
        ev_counts_by_platform={"P1": 4, "P2": 4},
    )
    request_payload = _request(tmp_path).to_dict()
    request_payload["point"] = point.to_dict()
    request_payload["canonical_context_fingerprint"] = "a" * 64
    request_payload["road_artifact_fingerprint"] = "b" * 64
    request = PointWorkerRequest.from_dict(request_payload)

    context_dir = Path(request.canonical_context_path)
    context_dir.mkdir()
    (context_dir / "manifest.json").write_text(
        json.dumps(
            {
                "context_fingerprint": "a" * 64,
                "context_manifest": {"dataset_split": "validation"},
            }
        ),
        encoding="utf-8",
    )
    road_dir = Path(request.road_artifact_path)
    road_dir.mkdir()
    (road_dir / "manifest.json").write_text(
        json.dumps({"fingerprint": "b" * 64}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="context split"):
        _validate_runtime_inputs(request, point)


def test_formal_cainiao_worker_requires_canonical_fingerprints(
    tmp_path: Path,
) -> None:
    point = replace(
        _tiny_point(),
        preset="formal_cainiao",
        ev_counts_by_platform={"P1": 4, "P2": 4},
    )
    request_payload = _request(tmp_path).to_dict()
    request_payload["point"] = point.to_dict()

    with pytest.raises(TypeError, match="fingerprint"):
        PointWorkerRequest.from_dict(request_payload)


@pytest.mark.parametrize("preset", ("formal_cd", "formal", "formal_cainiao"))
def test_formal_worker_rejects_non_test_split_before_artifacts(
    tmp_path: Path,
    preset: str,
) -> None:
    point = replace(
        _tiny_point(),
        preset=preset,
        ev_counts_by_platform={"P1": 4, "P2": 4},
    )
    request_payload = _request(tmp_path).to_dict()
    request_payload["point"] = point.to_dict()

    request_payload["dataset_split"] = "validation"
    request_payload["canonical_context_fingerprint"] = "a" * 64
    request_payload["road_artifact_fingerprint"] = "b" * 64
    with pytest.raises(ValueError, match="test"):
        PointWorkerRequest.from_dict(request_payload)


def test_point_worker_default_resolution_keeps_formal_shortcut_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import experiments.environment_runner as environment_runner_module
    import experiments.point_worker as point_worker_module

    point = replace(
        _tiny_point(),
        preset="formal_cd",
        window_start_s=13 * 60 * 60,
        window_end_s=14 * 60 * 60,
        ev_counts_by_platform={"P1": 4, "P2": 4},
    )
    request = replace(
        _request(tmp_path, methods=("localsum",)),
        point=point.to_dict(),
        base_config_path=None,
        canonical_context_fingerprint="a" * 64,
        road_artifact_fingerprint="b" * 64,
    )
    observed: dict[str, object] = {}
    real_runner = ChengduPointRunner

    class ProbeRunner:
        def __init__(self, **kwargs):
            observed["resolution"] = kwargs["config_resolution"]
            observed["base_config"] = kwargs["base_config"]
            self.delegate = real_runner(**kwargs)

        def prepare(self, point):
            prepared_config = self.delegate._config_for_point(point)
            observed["prepared_config"] = prepared_config
            return object()

        def run_algorithm(self, method, *_args, **_kwargs):
            return AlgorithmResult(method=method)

        def release(self, _prepared):
            return None

    monkeypatch.setattr(
        environment_runner_module,
        "ChengduPointRunner",
        ProbeRunner,
    )
    monkeypatch.setattr(
        point_worker_module,
        "_validate_runtime_inputs",
        lambda *_args, **_kwargs: None,
    )

    assert run_point_worker(request) == 0
    resolution = observed["resolution"]
    assert isinstance(resolution, ResolvedExperimentConfig)
    assert resolution.source.kind == "default"
    assert resolution.config is observed["base_config"]
    prepared_config = observed["prepared_config"]
    assert isinstance(prepared_config, ExperimentConfig)
    assert prepared_config.routing.shortcut_mode == "balanced-shortcut-v1"
    assert prepared_config.routing.shortcut_candidate_ev_limit == 64
    assert prepared_config.routing.shortcut_rescue_ev_limit == 128


def test_small_worker_rejects_context_manifest_for_a_different_split(
    tmp_path: Path,
) -> None:
    request_payload = _request(tmp_path).to_dict()
    request_payload["canonical_context_fingerprint"] = "a" * 64
    request_payload["road_artifact_fingerprint"] = "b" * 64
    request = PointWorkerRequest.from_dict(request_payload)

    context_dir = Path(request.canonical_context_path)
    context_dir.mkdir()
    (context_dir / "manifest.json").write_text(
        json.dumps(
            {
                "context_fingerprint": "a" * 64,
                "context_manifest": {"dataset_split": "validation"},
            }
        ),
        encoding="utf-8",
    )
    road_dir = Path(request.road_artifact_path)
    road_dir.mkdir()
    (road_dir / "manifest.json").write_text(
        json.dumps({"fingerprint": "b" * 64}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="context split"):
        _validate_runtime_inputs(request, _tiny_point())


def test_small_runner_materializes_point_from_canonical_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import experiments.environment_runner as environment_runner_module

    point = _tiny_point()
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    manifest = type(
        "Manifest",
        (),
        {
            "dataset_split": "test",
            "preset": "small",
            "axis_name": "default",
            "to_dict": lambda self: {
                "dataset_split": self.dataset_split,
                "preset": self.preset,
                "axis_name": self.axis_name,
            },
        },
    )()
    context = type(
        "Context",
        (),
        {"fingerprint": "a" * 64, "manifest": manifest},
    )()
    observed: dict[str, object] = {}

    def fake_load(path, *, trusted_root):
        observed["load"] = (path, trusted_root)
        return context

    def fake_select(context_arg, point_arg):
        observed["selection"] = (context_arg, point_arg)
        return object()

    def fake_prepare(config_arg, split_arg, **kwargs):
        observed["prepare"] = (config_arg, split_arg, kwargs)
        return object()

    monkeypatch.setattr(
        environment_runner_module,
        "load_canonical_context",
        fake_load,
    )
    monkeypatch.setattr(
        environment_runner_module,
        "derive_point_selection",
        fake_select,
    )
    monkeypatch.setattr(Environment, "prepare_environment_split", fake_prepare)

    runner = ChengduPointRunner(
        base_config=config,
        output_root=tmp_path / "run",
        dataset_split=DatasetSplit.TEST,
        canonical_context_path=tmp_path / "canonical",
        road_artifact_path=tmp_path / "road",
        canonical_context_root=tmp_path,
        canonical_context_fingerprint="a" * 64,
        road_artifact_fingerprint="b" * 64,
    )
    prepared = runner.prepare(point)

    assert observed["load"] == (tmp_path / "canonical", tmp_path)
    assert observed["selection"] == (context, point)
    prepared_config, prepared_split, kwargs = observed["prepare"]
    assert prepared_config.dataset.pickup_count_per_platform == 2
    assert prepared_split is DatasetSplit.TEST
    assert kwargs["canonical_context"] is context
    assert kwargs["road_artifact_dir"] == tmp_path / "road"


@pytest.mark.parametrize(
    "failure",
    ("context_fingerprint", "split", "road_fingerprint"),
)
def test_formal_runtime_validation_failure_writes_terminal_state(
    tmp_path: Path,
    failure: str,
) -> None:
    point = replace(
        _tiny_point(),
        preset="formal_cd",
        ev_counts_by_platform={"P1": 4, "P2": 4},
    )
    request_payload = _request(
        tmp_path,
        output_name=f"point-{failure}",
    ).to_dict()
    request_payload["point"] = point.to_dict()
    request_payload["canonical_context_fingerprint"] = "a" * 64
    request_payload["road_artifact_fingerprint"] = "b" * 64
    request = PointWorkerRequest.from_dict(request_payload)

    context_dir = Path(request.canonical_context_path)
    context_dir.mkdir()
    (context_dir / "manifest.json").write_text(
        json.dumps(
            {
                "context_fingerprint": (
                    "c" * 64
                    if failure == "context_fingerprint"
                    else "a" * 64
                ),
                "context_manifest": {
                    "dataset_split": (
                        "validation" if failure == "split" else "test"
                    ),
                },
            }
        ),
        encoding="utf-8",
    )
    road_dir = Path(request.road_artifact_path)
    road_dir.mkdir()
    (road_dir / "manifest.json").write_text(
        json.dumps(
            {
                "fingerprint": (
                    "c" * 64
                    if failure == "road_fingerprint"
                    else "b" * 64
                ),
            }
        ),
        encoding="utf-8",
    )

    assert run_point_worker(request) != 0
    output_dir = Path(request.output_dir)
    progress = read_json(output_dir / "progress.json")
    error = read_json(output_dir / "error.json")
    assert progress["state"] == "failed"
    assert error["status"] == "failed"
    assert error["traceback"]


def test_point_owner_lock_reports_conflicts_and_recovers_dead_owner(
    tmp_path: Path,
) -> None:
    lock_path = tmp_path / "point" / ".owner.lock"
    owner = PointOwnerLock(lock_path)
    owner.acquire()
    contender = PointOwnerLock(lock_path)
    with pytest.raises(PointAlreadyOwnedError, match="already owned"):
        contender.acquire()
    owner.release()

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(
        json.dumps(
            {
                "pid": 2_000_000_000,
                "started_at_epoch_s": 0.0,
                "token": "stale",
            }
        ),
        encoding="utf-8",
    )
    recovered = PointOwnerLock(lock_path)
    recovered.acquire()
    recovered.release()


def test_algorithm_order_gets_fresh_runtime_cache_and_bpt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    prepared = Environment.prepare_environment_split(config, DatasetSplit.TEST)
    point = _tiny_point()
    point_runner = ChengduPointRunner(base_config=config)
    prepared_point = PreparedExperimentPoint(config=config, prepared=prepared)
    observed: list[tuple[str, int, int]] = []
    networks = []

    def fake_baseline(method, prepared_arg, _seed, **_kwargs):
        network = prepared_arg.prepared.road_network
        networks.append(network)
        before = network.cache_info()
        observed.append((method, id(network), before.current_size))
        network.shortest_distance_m("n0", "n1")
        return AlgorithmResult(
            method=method,
            batch_processing_time_s=0.01 if before.current_size == 0 else 1.0,
        )

    monkeypatch.setattr(point_runner, "_run_baseline", fake_baseline)
    try:
        first_order = [
            aggregate_algorithm_result(
                point_runner.run_algorithm(
                    method,
                    point,
                    prepared_point,
                    point.seed,
                    lambda _detail: None,
                )
            ).batch_processing_time_s
            for method in ("localsum", "mra")
        ]
        second_order = [
            aggregate_algorithm_result(
                point_runner.run_algorithm(
                    method,
                    point,
                    prepared_point,
                    point.seed,
                    lambda _detail: None,
                )
            ).batch_processing_time_s
            for method in ("mra", "localsum")
        ]
    finally:
        prepared_point.close()

    assert first_order == [0.01, 0.01]
    assert second_order == [0.01, 0.01]
    assert [item[2] for item in observed] == [0, 0, 0, 0]
    assert len({item[1] for item in observed}) == 4


def test_keyboard_interrupt_writes_terminal_failure_and_releases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path, methods=("localsum",))
    released: list[object] = []

    class InterruptingRunner:
        def __init__(self, **_kwargs):
            pass

        def prepare(self, _point):
            return object()

        def run_algorithm(self, *_args, **_kwargs):
            raise KeyboardInterrupt("intentional interrupt")

        def release(self, prepared):
            released.append(prepared)

    monkeypatch.setattr(
        "experiments.environment_runner.ChengduPointRunner",
        InterruptingRunner,
    )
    assert run_point_worker(request) != 0
    output_dir = Path(request.output_dir)
    failure = read_json(output_dir / "error.json")
    assert failure["status"] == "failed"
    assert "intentional interrupt" in failure["traceback"]
    assert read_json(output_dir / "progress.json")["state"] == "failed"
    assert len(released) == 1


def test_compact_aggregate_payload_round_trip_preserves_metrics() -> None:
    raw = AlgorithmResult(
        method="localsum",
        platform_series={
            "P1": [
                {
                    "timestamp_s": 1,
                    "step_index": 0,
                    "total_profit": 7,
                    "local_profit": 3,
                    "origin_cross_profit": 2,
                    "serving_cross_profit": 2,
                    "matched_orders": 1,
                    "total_orders": 2,
                    "batch_processing_time_s": 0.01,
                }
            ]
        },
    )
    aggregate = aggregate_algorithm_result(raw)
    compact = aggregate.to_dict(include_platform_series=False)
    restored = AggregatedAlgorithmResult.from_payload("localsum", compact)

    assert restored.to_dict(include_platform_series=False) == compact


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
        methods=("localsum", "intentional-failure"),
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
    checkpoint = failure_dir / "checkpoints" / "localsum.json"
    assert checkpoint.is_file()
    assert read_json(checkpoint)["algorithm"] == "localsum"
    assert read_json(success_dir / "progress.json")["state"] == "succeeded"
    assert read_json(failure_dir / "progress.json")["state"] == "failed"
