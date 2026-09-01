from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from experiments.flows import run_process_experiment
from experiments.process_orchestrator import ProcessOrchestrator
from experiments.process_progress import FltaSlotPool, read_json, write_json_atomic
from experiments.specs import ExperimentPoint, ExperimentPointSpec, build_sweep_points
from experiments.utility import (
    ProcessProgressReporter,
    aggregate_process_progress,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_fake_worker(path: Path) -> Path:
    path.write_text(
        """
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

request_path, output_dir = map(Path, sys.argv[1:3])
payload = json.loads(request_path.read_text())
point = payload["point"]
output_dir.mkdir(parents=True, exist_ok=True)
(output_dir / "started").write_text(str(time.time()))
progress = {
    "version": 1,
    "pid": __import__("os").getpid(),
    "point_id": point["point_id"],
    "run_id": payload.get("run_id"),
    "state": "running",
    "algorithm": "localsum",
    "completed_algorithms": 0,
    "total_algorithms": 1,
    "batch_number": 1,
    "max_batches": 2,
    "percentage": 50.0,
    "matched": 0,
    "expired": 0,
    "total": 1,
    "cross_pool": 0,
    "op": 0.0,
    "ar": 0.0,
    "BPT": {"P1": 0.001},
    "updated_at_epoch_s": time.time(),
}
(output_dir / "progress.json").write_text(json.dumps(progress))
time.sleep(0.04)
if point["axis_value"] == 200:
    error = {
        "status": "failed",
        "pid": __import__("os").getpid(),
        "point_id": point["point_id"],
        "traceback": "intentional fake point failure",
    }
    (output_dir / "error.json").write_text(json.dumps(error))
    progress["state"] = "failed"
    (output_dir / "progress.json").write_text(json.dumps(progress))
    raise SystemExit(7)
result = {
    "version": 1,
    "status": "success",
    "pid": __import__("os").getpid(),
    "point_id": point["point_id"],
    "run_id": payload.get("run_id"),
    "algorithms": {
        "localsum": {
            "method": "localsum",
            "platform_series": {
                "P1": [{
                    "timestamp_s": 1,
                    "step_index": 0,
                    "total_profit": 2,
                    "local_profit": 2,
                    "origin_cross_profit": 0,
                    "serving_cross_profit": 0,
                    "matched_orders": 1,
                    "total_orders": 1,
                    "batch_processing_time_s": 0.001,
                }]
            },
            "matched_orders": 1,
            "total_orders": 1,
        }
    },
}
(output_dir / "result.json").write_text(json.dumps(result))
progress["state"] = "succeeded"
progress["completed_algorithms"] = 1
progress["percentage"] = 100.0
(output_dir / "progress.json").write_text(json.dumps(progress))
(output_dir / "ended").write_text(str(time.time()))
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return path


def test_process_orchestrator_bounds_points_and_continues_after_failure(
    tmp_path: Path,
) -> None:
    script = _write_fake_worker(tmp_path / "fake_worker.py")
    points = build_sweep_points(
        preset="small", axis="parcel_num", master_seed=7
    )[:3]
    orchestrator = ProcessOrchestrator(
        output_dir=tmp_path / "run",
        methods=("localsum",),
        max_workers=2,
        progress_enabled=False,
        command_builder=lambda point, request_path, _output_dir: (
            sys.executable,
            str(script),
            str(request_path),
            str(_output_dir),
        ),
    )

    result = orchestrator.run(points)

    assert result.status == "failed"
    assert len(result.failures) == 1
    assert result.failures[0]["point_id"].endswith("-200")
    assert len(result.points) == 3
    assert all(point.algorithms["localsum"].is_available for point in result.points if not point.point.point_id.endswith("-200"))
    status = read_json(tmp_path / "run" / "split_status.json")
    assert status["state"] == "failed"
    assert max(orchestrator.max_active_processes, default=0) <= 2
    assert len({point_status["pid"] for point_status in status["points"].values()}) == 3


def test_process_run_all_uses_instance_master_seed_for_supplied_points(
    tmp_path: Path,
) -> None:
    script = _write_fake_worker(tmp_path / "fake_worker.py")
    points = build_sweep_points(
        preset="small", axis="default", master_seed=13
    )
    orchestrator = ProcessOrchestrator(
        output_dir=tmp_path / "run",
        methods=("localsum",),
        master_seed=13,
        progress_enabled=False,
        command_builder=lambda point, request_path, output_dir: (
            sys.executable,
            str(script),
            str(request_path),
            str(output_dir),
        ),
    )

    results = orchestrator.run_all({"default": points})

    request = json.loads(
        (
            tmp_path
            / "run"
            / "default"
            / points[0].point_id
            / "request.json"
        ).read_text(encoding="utf-8")
    )
    assert request["master_seed"] == 13
    assert results["default"].master_seeds == (13,)


def test_process_default_writes_profit_data_and_plots(tmp_path: Path) -> None:
    script = _write_fake_worker(tmp_path / "fake_worker.py")
    points = build_sweep_points(
        preset="small", axis="default", master_seed=7
    )
    orchestrator = ProcessOrchestrator(
        output_dir=tmp_path / "run",
        methods=("localsum",),
        max_workers=1,
        progress_enabled=False,
        command_builder=lambda point, request_path, output_dir: (
            sys.executable,
            str(script),
            str(request_path),
            str(output_dir),
        ),
    )

    result = orchestrator.run(points)

    method_dir = tmp_path / "run" / points[0].point_id / "localsum"
    assert result.status == "succeeded"
    assert (method_dir / "profit_timeseries.csv").exists()
    assert {
        path.name for path in method_dir.glob("*.png")
    } == {
        "platform_total_profit.png",
        "platform_local_profit.png",
        "platform_origin_cross_profit.png",
        "platform_serving_cross_profit.png",
        "platform_origin_op.png",
        "platform_profit_rates.png",
    }
    assert set(result.points[0].artifacts["localsum"]) == {
        "metrics_json",
        "platform_timeseries_csv",
        "profit_timeseries_csv",
        "platform_total_profit_png",
        "platform_local_profit_png",
        "platform_origin_cross_profit_png",
        "platform_serving_cross_profit_png",
        "platform_origin_op_png",
        "platform_profit_rates_png",
    }


def test_small_default_process_bootstraps_canonical_axis(tmp_path: Path) -> None:
    points = build_sweep_points(
        preset="small", axis="parcel_num", master_seed=7
    )
    prepare_calls: list[tuple[str, ...]] = []

    class FakeProcess:
        pid = 31337

        def wait(self, *_args, **_kwargs) -> int:
            return 0

    def fake_popen(command: list[str], **_kwargs: object) -> FakeProcess:
        prepare_calls.append(tuple(command))
        request = read_json(Path(command[-1]))
        manifest_path = Path(request["manifest_path"])
        required = {
            platform_id: {
                "pickup": max(
                    point.pickup_counts_by_platform[platform_id]
                    for point in points
                ),
                "dropoff": max(
                    point.dropoff_counts_by_platform[platform_id]
                    for point in points
                ),
                "ev": max(
                    point.ev_counts_by_platform[platform_id]
                    for point in points
                ),
            }
            for platform_id in points[-1].pickup_counts_by_platform
        }
        write_json_atomic(
            manifest_path,
            {
                "version": 1,
                "status": "success",
                "preset": "small",
                "axis_name": "parcel_num",
                "dataset_split": "test",
                "master_seed": 7,
                "canonical_context_path": request["canonical_context_path"],
                "road_artifact_path": request["road_artifact_path"],
                "canonical_context_fingerprint": "a" * 64,
                "road_artifact_fingerprint": "b" * 64,
                "region_station_fingerprint": "c" * 64,
                "station_max_snap_distance_m": 0.0,
                "cache_status": "hit",
                "cache_hit": True,
                "required_counts_by_platform": required,
                "available_counts_by_platform": required,
                "point_prefix_counts": [
                    {
                        "point_id": point.point_id,
                        "pickup_counts_by_platform": dict(
                            point.pickup_counts_by_platform
                        ),
                        "dropoff_counts_by_platform": dict(
                            point.dropoff_counts_by_platform
                        ),
                        "ev_counts_by_platform": dict(point.ev_counts_by_platform),
                        "pickup_total": point.pickup_total,
                        "dropoff_total": point.dropoff_total,
                        "ev_total": point.ev_num,
                    }
                    for point in points
                ],
                "validated_points": len(points),
            },
        )
        return FakeProcess()

    orchestrator = ProcessOrchestrator(
        output_dir=tmp_path / "run",
        methods=("localsum",),
        master_seed=7,
        progress_enabled=False,
        popen_factory=fake_popen,
    )
    orchestrator.output_dir.mkdir(parents=True)

    orchestrator._bootstrap_axis(points)

    assert len(prepare_calls) == 1
    assert orchestrator.canonical_context_path == (
        tmp_path / "run" / ".cache" / "small" / "parcel_num-test"
    )
    assert orchestrator.road_artifact_path == tmp_path / "run" / ".cache" / "road"
    assert orchestrator.canonical_context_fingerprint == "a" * 64
    assert orchestrator.road_artifact_fingerprint == "b" * 64


def test_builtin_bootstrap_adopts_resolved_formal_points(tmp_path: Path) -> None:
    spec = build_sweep_points(
        preset="formal_cd", axis="default", master_seed=7
    )[0]
    assert isinstance(spec, ExperimentPointSpec)
    platform_ids = tuple(f"P{index}" for index in range(1, 5))
    resolved = ExperimentPoint(
        preset=spec.preset,
        axis_name=spec.axis_name,
        axis_value=spec.axis_value,
        seed=spec.seed,
        parcel_num=8,
        ev_num=spec.ev_num,
        platform_num=spec.platform_num,
        capacity=spec.capacity,
        serving_range_km=spec.serving_range_km,
        window_start_s=spec.window_start_s,
        window_end_s=spec.window_end_s,
        pickup_counts_by_platform={platform_id: 2 for platform_id in platform_ids},
        dropoff_counts_by_platform={platform_id: 1 for platform_id in platform_ids},
        ev_counts_by_platform={platform_id: spec.ev_num for platform_id in platform_ids},
    )
    required = {
        platform_id: {"pickup": 2, "dropoff": 1, "ev": spec.ev_num}
        for platform_id in platform_ids
    }

    class FakeProcess:
        pid = 31338

        def wait(self, *_args, **_kwargs) -> int:
            return 0

    def fake_popen(command: list[str], **_kwargs: object) -> FakeProcess:
        request = read_json(Path(command[-1]))
        write_json_atomic(
            Path(request["manifest_path"]),
            {
                "version": 1,
                "status": "success",
                "preset": "formal_cd",
                "axis_name": "default",
                "dataset_split": "test",
                "master_seed": 7,
                "canonical_context_path": request["canonical_context_path"],
                "road_artifact_path": request["road_artifact_path"],
                "canonical_context_fingerprint": "a" * 64,
                "road_artifact_fingerprint": "b" * 64,
                "region_station_fingerprint": "c" * 64,
                "station_max_snap_distance_m": 0.0,
                "cache_status": "hit",
                "cache_hit": True,
                "required_counts_by_platform": required,
                "available_counts_by_platform": required,
                "point_prefix_counts": [
                    {
                        "point_id": resolved.point_id,
                        "pickup_counts_by_platform": dict(resolved.pickup_counts_by_platform),
                        "dropoff_counts_by_platform": dict(resolved.dropoff_counts_by_platform),
                        "ev_counts_by_platform": dict(resolved.ev_counts_by_platform),
                        "pickup_total": resolved.pickup_total,
                        "dropoff_total": resolved.dropoff_total,
                        "ev_total": resolved.ev_total,
                    }
                ],
                "resolved_points": [resolved.to_dict()],
                "workload_policy": "window_all",
                "window_audit": {"P1": {"pickup": {"accepted": 8}}},
                "context_manifest": {
                    "workload_policy": "window_all",
                    "profile_id": "chengdu_formal",
                    "profile_metadata": {
                        "profile_id": "chengdu_formal",
                        "schema_name": "didi_chengdu_parcel_v2",
                    },
                },
                "validated_points": 1,
            },
        )
        return FakeProcess()

    orchestrator = ProcessOrchestrator(
        output_dir=tmp_path / "run",
        methods=("localsum",),
        master_seed=7,
        progress_enabled=False,
        popen_factory=fake_popen,
    )
    orchestrator.output_dir.mkdir(parents=True)

    adopted = orchestrator._bootstrap_axis((spec,))

    assert len(adopted) == 1
    assert isinstance(adopted[0], ExperimentPoint)
    assert adopted[0].to_dict() == resolved.to_dict()
    assert adopted[0].ev_total == spec.ev_num * spec.platform_num


def test_builtin_formal_process_rejects_non_test_split_before_artifacts(
    tmp_path: Path,
) -> None:
    point = build_sweep_points(
        preset="formal_cainiao", axis="default", master_seed=7
    )
    orchestrator = ProcessOrchestrator(
        output_dir=tmp_path / "run",
        methods=("localsum",),
        dataset_split="validation",
        comparison_dataset_split="validation",
        master_seed=7,
        progress_enabled=False,
    )

    with pytest.raises(ValueError, match="test"):
        orchestrator.run(point)
    assert not (tmp_path / "run").exists()


def test_process_snapshots_external_inputs_by_digest_and_reuses_them(
    tmp_path: Path,
) -> None:
    external = tmp_path / "external"
    external.mkdir()
    base_config = external / "config.json"
    base_config.write_text('{"master_seed": 13}\n', encoding="utf-8")
    checkpoint_dir = external / "checkpoints"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "trainer-episode-2.pt").write_bytes(b"old")
    checkpoint = checkpoint_dir / "trainer-episode-10.pt"
    checkpoint.write_bytes(b"new")

    orchestrator = ProcessOrchestrator(
        output_dir=tmp_path / "run",
        methods=("localsum",),
        base_config_path=base_config,
        checkpoint_path=checkpoint_dir,
        progress_enabled=False,
    )
    orchestrator.output_dir.mkdir(parents=True)
    orchestrator._snapshot_external_inputs()

    config_digest = hashlib.sha256(base_config.read_bytes()).hexdigest()
    checkpoint_digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert orchestrator.base_config_path == (
        tmp_path / "run" / "_inputs" / config_digest / "base-config.json"
    )
    assert orchestrator.checkpoint_path == (
        tmp_path / "run" / "_inputs" / checkpoint_digest / "checkpoint.pt"
    )
    assert orchestrator.base_config_path.read_bytes() == base_config.read_bytes()
    assert orchestrator.checkpoint_path.read_bytes() == checkpoint.read_bytes()
    point = build_sweep_points(
        preset="small", axis="default", master_seed=13
    )[0]
    request = orchestrator._default_request(
        point,
        orchestrator.output_dir / point.point_id,
    )
    assert request.base_config_path == str(orchestrator.base_config_path)
    assert request.checkpoint_path == str(orchestrator.checkpoint_path)
    assert request.trusted_root_path == str(tmp_path)

    first_config_snapshot = orchestrator.base_config_path
    first_checkpoint_snapshot = orchestrator.checkpoint_path
    orchestrator._snapshot_external_inputs()
    assert orchestrator.base_config_path == first_config_snapshot
    assert orchestrator.checkpoint_path == first_checkpoint_snapshot


def test_process_rejects_symlinked_external_input(tmp_path: Path) -> None:
    source = tmp_path / "config.json"
    source.write_text("{}\n", encoding="utf-8")
    link = tmp_path / "config-link.json"
    try:
        link.symlink_to(source)
    except OSError:
        pytest.skip("symlink creation is unavailable on this platform")
    orchestrator = ProcessOrchestrator(
        output_dir=tmp_path / "run",
        methods=("localsum",),
        base_config_path=link,
        progress_enabled=False,
    )
    orchestrator.output_dir.mkdir(parents=True)

    with pytest.raises(ValueError, match="symlink"):
        orchestrator._snapshot_external_inputs()


def test_process_missing_checkpoint_uses_safe_unavailable_descriptor(
    tmp_path: Path,
) -> None:
    script = _write_fake_worker(tmp_path / "fake_worker.py")
    missing = tmp_path / "external" / "missing.pt"
    points = build_sweep_points(
        preset="small", axis="default", master_seed=7
    )
    orchestrator = ProcessOrchestrator(
        output_dir=tmp_path / "run",
        methods=("localsum",),
        checkpoint_path=missing,
        progress_enabled=False,
        command_builder=lambda point, request_path, output_dir: (
            sys.executable,
            str(script),
            str(request_path),
            str(output_dir),
        ),
    )

    result = orchestrator.run(points)

    request = json.loads(
        (
            tmp_path
            / "run"
            / points[0].point_id
            / "request.json"
        ).read_text(encoding="utf-8")
    )
    checkpoint_path = Path(request["checkpoint_path"])
    assert result.status == "succeeded"
    assert not checkpoint_path.exists()
    assert checkpoint_path.is_relative_to(tmp_path / "run")
    descriptor = json.loads(
        (checkpoint_path.parent / "missing.json").read_text(encoding="utf-8")
    )
    assert descriptor["status"] == "missing"
    assert descriptor["requested_path"] == str(missing)


def test_process_worker_limit_is_bounded_by_cpu_and_point_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = _write_fake_worker(tmp_path / "fake_worker.py")
    monkeypatch.setattr("experiments.process_orchestrator.os.cpu_count", lambda: 2)
    points = build_sweep_points(
        preset="small", axis="parcel_num", master_seed=7
    )[:3]
    orchestrator = ProcessOrchestrator(
        output_dir=tmp_path / "run",
        methods=("localsum",),
        max_workers=99,
        progress_enabled=False,
        command_builder=lambda point, request_path, output_dir: (
            sys.executable,
            str(script),
            str(request_path),
            str(output_dir),
        ),
    )

    result = orchestrator.run(points)

    assert result.effective_max_workers == 2
    status = read_json(tmp_path / "run" / "split_status.json")
    assert status["requested_max_workers"] == 99
    assert status["effective_max_workers"] == 2
    assert max(orchestrator.max_active_processes, default=0) <= 2


def test_process_multi_seed_raw_outputs_do_not_render_pngs(tmp_path: Path) -> None:
    script = _write_fake_worker(tmp_path / "fake_worker.py")

    result = run_process_experiment(
        experiment="capacity",
        methods=("localsum",),
        master_seeds=(11, 13),
        output_dir=tmp_path / "study",
        progress_enabled=False,
        command_builder=lambda point, request_path, output_dir: (
            sys.executable,
            str(script),
            str(request_path),
            str(output_dir),
        ),
    )

    assert result.master_seeds == (11, 13)
    assert not list((tmp_path / "study" / "raw").rglob("*.png"))
    assert len(list((tmp_path / "study").glob("*.png"))) == 3


def test_process_spawn_closes_streams_when_command_builder_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    points = build_sweep_points(
        preset="small", axis="default", master_seed=7
    )
    opened = []
    original_open = Path.open

    def tracked_open(path: Path, *args, **kwargs):
        handle = original_open(path, *args, **kwargs)
        if path.name in {"stdout.log", "stderr.log"}:
            opened.append(handle)
        return handle

    monkeypatch.setattr(Path, "open", tracked_open)
    orchestrator = ProcessOrchestrator(
        output_dir=tmp_path / "run",
        methods=("localsum",),
        progress_enabled=False,
        command_builder=lambda *_args: (_ for _ in ()).throw(
            RuntimeError("command construction failed")
        ),
    )

    with pytest.raises(RuntimeError, match="command construction failed"):
        orchestrator._spawn(points[0], tmp_path / "run" / points[0].point_id)

    assert opened and all(handle.closed for handle in opened)


def test_flta_slots_reclaim_dead_owner_and_release_exact_token(
    tmp_path: Path,
) -> None:
    pool = FltaSlotPool(tmp_path / "slots", max_workers=1)
    lease = pool.acquire()
    slot_path = lease.path
    lease.release()
    assert not slot_path.exists()

    slot_path.write_text(
        json.dumps(
            {
                "pid": 2_000_000_000,
                "process_start_ticks": None,
                "token": "dead-owner",
            }
        ),
        encoding="utf-8",
    )
    recovered = pool.acquire()
    assert recovered.path == slot_path
    recovered.release()
    assert not slot_path.exists()


def test_non_tty_process_progress_is_normalized_by_point_not_update_order(
    tmp_path: Path,
) -> None:
    snapshots = {
        "small-parcel_num-200": {
            "point_id": "small-parcel_num-200",
            "pid": 22,
            "state": "running",
            "point": {"axis_value": 200},
            "progress": {
                "algorithm": "localsum",
                "batch_number": 2,
                "max_batches": 4,
                "percentage": 50.0,
                "matched": 2,
                "expired": 1,
                "total": 4,
                "op": 3.0,
                "ar": 0.5,
                "BPT": {"P1": 0.002},
            },
        },
        "small-parcel_num-100": {
            "point_id": "small-parcel_num-100",
            "pid": 11,
            "state": "succeeded",
            "point": {"axis_value": 100},
            "progress": {
                "algorithm": "localsum",
                "completed_algorithms": 1,
                "total_algorithms": 1,
                "batch_number": 4,
                "max_batches": 4,
                "percentage": 100.0,
                "matched": 4,
                "expired": 0,
                "total": 4,
                "op": 8.0,
                "ar": 1.0,
                "BPT": {"P1": 0.001},
            },
        },
    }
    summary = aggregate_process_progress(snapshots)
    assert list(summary["points"]) == [
        "small-parcel_num-100",
        "small-parcel_num-200",
    ]
    assert summary["completed_points"] == 1
    assert summary["completed_algorithm_units"] == pytest.approx(1.5)

    stream = tmp_path / "out.txt"
    with stream.open("w+", encoding="utf-8") as handle:
        reporter = ProcessProgressReporter(
            enabled=True,
            stream=handle,
        )
        with reporter:
            reporter.update(snapshots)
        handle.seek(0)
        text = handle.read()
    assert "small-parcel_num-100" in text
    assert "small-parcel_num-200" in text
    assert "11" in text and "22" in text
