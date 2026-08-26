"""Short-lived formal-axis preparation process.

The scheduler must remain a primitive-only coordinator.  This worker owns the
large canonical context and mmap/road objects long enough to build or reuse
the axis-max cache, then publishes only a small manifest before exiting.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import traceback
from dataclasses import replace
from pathlib import Path
from config import DatasetSplit, ExperimentConfig, load_experiment_config

from .canonical_context import build_or_load_canonical_context
from .point_worker import _point_from_mapping
from .process_progress import process_creation_identity, read_json, write_json_atomic
from .specs import derive_point_seed

PROTOCOL_VERSION = 1


def _parent_is_alive(parent_pid: int, expected_identity: int | None) -> bool:
    if os.getppid() != parent_pid:
        return False
    if expected_identity is None:
        return True
    actual = process_creation_identity(parent_pid)
    return actual is None or actual == expected_identity


def _watch_parent(parent_pid: int | None, expected_identity: int | None, stop: threading.Event) -> None:
    if type(parent_pid) is not int or parent_pid <= 0:
        return
    while not stop.wait(0.2):
        if not _parent_is_alive(parent_pid, expected_identity):
            os.kill(os.getpid(), signal.SIGINT)
            return


def run(request_path: Path) -> int:
    request = read_json(request_path)
    if request.get("version") != PROTOCOL_VERSION:
        raise ValueError("unsupported axis prepare protocol version")
    points_payload = request.get("points")
    if not isinstance(points_payload, list) or not points_payload:
        raise ValueError("axis prepare points must be a non-empty list")
    points = tuple(_point_from_mapping(value) for value in points_payload)
    if len({point.point_id for point in points}) != len(points):
        raise ValueError("axis prepare points must be unique")
    if len({point.axis_name for point in points}) != 1:
        raise ValueError("axis prepare points must share one axis")
    master_seed = request.get("master_seed")
    if type(master_seed) is not int or master_seed < 0:
        raise ValueError("axis prepare master_seed must be non-negative")
    for point in points:
        expected = derive_point_seed(
            master_seed,
            preset=point.preset,
            axis_name=point.axis_name,
            axis_value=point.axis_value,
        )
        if point.seed != expected:
            raise ValueError(f"point seed does not match master_seed: {point.point_id}")
    config_path = request.get("base_config_path")
    config = (
        replace(ExperimentConfig(), master_seed=master_seed)
        if config_path is None
        else load_experiment_config(config_path).config
    )
    if config.master_seed != master_seed:
        raise ValueError("base config master_seed does not match axis master_seed")
    split = DatasetSplit(request.get("dataset_split"))
    context_path = Path(request["canonical_context_path"])
    road_path = Path(request["road_artifact_path"])
    trusted_root = Path(request["trusted_root_path"])
    rebuild_data_pool = request.get("rebuild_data_pool", False)
    if type(rebuild_data_pool) is not bool:
        raise ValueError("axis prepare rebuild_data_pool must be a boolean")
    stop = threading.Event()
    watchdog = threading.Thread(
        target=_watch_parent,
        args=(request.get("parent_pid"), request.get("parent_process_start_ticks"), stop),
        daemon=True,
    )
    watchdog.start()
    try:
        context = build_or_load_canonical_context(
            config,
            points,
            split,
            context_path,
            force=rebuild_data_pool,
            road_artifact_dir=road_path,
            trusted_root=trusted_root,
        )
        road_manifest = read_json(road_path / "manifest.json")
        road_fingerprint = road_manifest.get("fingerprint")
        if not isinstance(road_fingerprint, str) or not road_fingerprint:
            raise ValueError("road artifact manifest has no fingerprint")
        manifest = {
            "version": PROTOCOL_VERSION,
            "status": "success",
            "preset": points[0].preset,
            "axis_name": points[0].axis_name,
            "dataset_split": split.value,
            "master_seed": master_seed,
            "canonical_context_path": str(context_path.resolve()),
            "road_artifact_path": str(road_path.resolve()),
            "canonical_context_fingerprint": context.fingerprint,
            "road_artifact_fingerprint": road_fingerprint,
        }
        write_json_atomic(Path(request["manifest_path"]), manifest)
        return 0
    finally:
        stop.set()
        watchdog.join(timeout=1.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    args = parser.parse_args(argv)
    try:
        return run(Path(args.request))
    except BaseException as error:
        traceback.print_exception(error, file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
