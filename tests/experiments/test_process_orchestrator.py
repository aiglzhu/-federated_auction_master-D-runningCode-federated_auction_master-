from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from experiments.process_orchestrator import ProcessOrchestrator
from experiments.process_progress import FltaSlotPool, read_json
from experiments.specs import build_sweep_points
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
