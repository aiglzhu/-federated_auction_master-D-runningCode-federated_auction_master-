"""Run one experiment point in an independent Python process.

The worker boundary is intentionally boring: a request is a versioned JSON
document containing only primitive values and paths, and all files written by
the worker are JSON or JSON Lines.  Prepared environments, road networks, and
algorithm objects never cross this boundary.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from config import DatasetSplit, ExperimentConfig, load_experiment_config

from .metrics import AlgorithmResult, aggregate_algorithm_result
from .process_progress import PointProgressWriter, read_json, write_json_atomic
from .specs import ExperimentPoint
from .utility import BatchProgressEvent

POINT_WORKER_PROTOCOL_VERSION = 1
RESULT_PROTOCOL_VERSION = 1

_REQUEST_FIELDS = frozenset(
    {
        "version",
        "point",
        "methods",
        "base_config_path",
        "checkpoint_path",
        "dataset_split",
        "canonical_context_path",
        "road_artifact_path",
        "output_dir",
        "flta_slot_dir",
        "flta_max_workers",
    }
)
_POINT_REQUIRED_FIELDS = frozenset(
    {
        "preset",
        "axis_name",
        "axis_value",
        "seed",
        "parcel_num",
        "ev_num",
        "platform_num",
        "capacity",
        "serving_range_km",
        "window_start_s",
        "window_end_s",
        "pickup_counts_by_platform",
        "dropoff_counts_by_platform",
        "ev_counts_by_platform",
    }
)
_POINT_DERIVED_FIELDS = frozenset({"point_id", "pickup_total", "dropoff_total"})


def _copy_json_value(value: object, *, path: str) -> object:
    """Return a strict JSON-safe copy, rejecting NaN and Python objects."""

    if value is None or type(value) in {str, int, bool}:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite number")
        return value
    if isinstance(value, Mapping):
        copied: dict[str, object] = {}
        for key, item in value.items():
            if type(key) is not str or not key:
                raise ValueError(f"{path} object keys must be non-empty strings")
            copied[key] = _copy_json_value(item, path=f"{path}.{key}")
        return copied
    if type(value) in {list, tuple}:
        return [
            _copy_json_value(item, path=f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    raise TypeError(f"{path} contains a non-JSON value of type {type(value).__name__}")


def _request_path(name: str, value: object, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if type(value) is not str or not value:
        suffix = " or None" if optional else ""
        raise TypeError(f"{name} must be a non-empty path string{suffix}")
    if "\x00" in value:
        raise ValueError(f"{name} path cannot contain NUL")
    candidate = Path(value)
    # Requests are sent between independently started interpreters.  Absolute
    # paths remove dependence on the child's working directory, while
    # rejecting ``..`` prevents a malformed request from escaping its intended
    # artifact/output tree.  On Windows Path understands drive and UNC paths;
    # the same check consequently remains portable there.
    if not candidate.is_absolute():
        raise ValueError(f"{name} path must be absolute")
    if ".." in candidate.parts or ".." in PureWindowsPath(value).parts:
        raise ValueError(f"{name} path cannot contain parent traversal")
    return value


def _point_from_mapping(value: Mapping[str, object]) -> ExperimentPoint:
    copied = _copy_json_value(value, path="point")
    if not isinstance(copied, dict):  # pragma: no cover - guarded by caller
        raise TypeError("point must be a JSON object")
    unknown = set(copied) - _POINT_REQUIRED_FIELDS - _POINT_DERIVED_FIELDS
    if unknown:
        raise ValueError(f"point contains unknown fields: {sorted(unknown)}")
    missing = _POINT_REQUIRED_FIELDS - set(copied)
    if missing:
        raise ValueError(f"point is missing fields: {sorted(missing)}")
    try:
        point = ExperimentPoint(
            preset=copied["preset"],
            axis_name=copied["axis_name"],
            axis_value=copied["axis_value"],
            seed=copied["seed"],
            parcel_num=copied["parcel_num"],
            ev_num=copied["ev_num"],
            platform_num=copied["platform_num"],
            capacity=copied["capacity"],
            serving_range_km=copied["serving_range_km"],
            window_start_s=copied["window_start_s"],
            window_end_s=copied["window_end_s"],
            pickup_counts_by_platform=copied["pickup_counts_by_platform"],
            dropoff_counts_by_platform=copied["dropoff_counts_by_platform"],
            ev_counts_by_platform=copied["ev_counts_by_platform"],
        )
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError(f"invalid point payload: {error}") from error
    if "point_id" in copied and copied["point_id"] != point.point_id:
        raise ValueError("point.point_id does not match the point fields")
    if "pickup_total" in copied and copied["pickup_total"] != point.pickup_total:
        raise ValueError("point.pickup_total does not match pickup counts")
    if "dropoff_total" in copied and copied["dropoff_total"] != point.dropoff_total:
        raise ValueError("point.dropoff_total does not match drop-off counts")
    return point


@dataclass(frozen=True, slots=True)
class PointWorkerRequest:
    """JSON-safe arguments needed to reconstruct and run one point."""

    version: int
    point: Mapping[str, object]
    methods: tuple[str, ...]
    base_config_path: str | None
    checkpoint_path: str | None
    dataset_split: str
    canonical_context_path: str
    road_artifact_path: str
    output_dir: str
    flta_slot_dir: str
    flta_max_workers: int

    def __post_init__(self) -> None:
        if (
            type(self.version) is not int
            or self.version != POINT_WORKER_PROTOCOL_VERSION
        ):
            raise ValueError(
                f"unsupported point worker protocol version: {self.version!r}"
            )
        if not isinstance(self.point, Mapping):
            raise TypeError("point must be a JSON object")
        point = _copy_json_value(self.point, path="point")
        if not isinstance(point, dict):  # pragma: no cover - guarded above
            raise TypeError("point must be a JSON object")
        # Constructing the domain record here catches out-of-range quotas and
        # prevents a request from carrying a non-reconstructable point.
        _point_from_mapping(point)
        if type(self.methods) not in {tuple, list}:
            raise TypeError("methods must be an array of strings")
        methods = tuple(self.methods)
        if not methods:
            raise ValueError("methods must contain at least one algorithm")
        if any(type(method) is not str or not method for method in methods):
            raise ValueError("methods must contain non-empty strings")
        if len(set(methods)) != len(methods):
            raise ValueError("methods must be unique")
        if type(self.dataset_split) is not str:
            raise TypeError("dataset_split must be a string")
        try:
            DatasetSplit(self.dataset_split)
        except ValueError as error:
            raise ValueError(
                f"dataset_split is not a supported split: {self.dataset_split!r}"
            ) from error
        for name, value, optional in (
            ("base_config_path", self.base_config_path, True),
            ("checkpoint_path", self.checkpoint_path, True),
            ("canonical_context_path", self.canonical_context_path, False),
            ("road_artifact_path", self.road_artifact_path, False),
            ("output_dir", self.output_dir, False),
            ("flta_slot_dir", self.flta_slot_dir, False),
        ):
            _request_path(name, value, optional=optional)
        if type(self.flta_max_workers) is not int or self.flta_max_workers <= 0:
            raise ValueError("flta_max_workers must be a positive integer")
        object.__setattr__(self, "point", point)
        object.__setattr__(self, "methods", methods)

    def to_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "point": _copy_json_value(self.point, path="point"),
            "methods": list(self.methods),
            "base_config_path": self.base_config_path,
            "checkpoint_path": self.checkpoint_path,
            "dataset_split": self.dataset_split,
            "canonical_context_path": self.canonical_context_path,
            "road_artifact_path": self.road_artifact_path,
            "output_dir": self.output_dir,
            "flta_slot_dir": self.flta_slot_dir,
            "flta_max_workers": self.flta_max_workers,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> PointWorkerRequest:
        if not isinstance(value, Mapping):
            raise TypeError("point worker request must be a JSON object")
        copied = _copy_json_value(value, path="request")
        if not isinstance(copied, dict):  # pragma: no cover - guarded above
            raise TypeError("point worker request must be a JSON object")
        unknown = set(copied) - _REQUEST_FIELDS
        missing = _REQUEST_FIELDS - set(copied)
        if unknown:
            raise ValueError(f"request contains unknown fields: {sorted(unknown)}")
        if missing:
            raise ValueError(f"request is missing fields: {sorted(missing)}")
        methods = copied["methods"]
        if type(methods) is not list:
            raise TypeError("request.methods must be an array")
        point = copied["point"]
        if not isinstance(point, Mapping):
            raise TypeError("request.point must be an object")
        return cls(
            version=copied["version"],
            point=point,
            methods=tuple(methods),
            base_config_path=copied["base_config_path"],
            checkpoint_path=copied["checkpoint_path"],
            dataset_split=copied["dataset_split"],
            canonical_context_path=copied["canonical_context_path"],
            road_artifact_path=copied["road_artifact_path"],
            output_dir=copied["output_dir"],
            flta_slot_dir=copied["flta_slot_dir"],
            flta_max_workers=copied["flta_max_workers"],
        )

    @classmethod
    def from_json(cls, serialized: str) -> PointWorkerRequest:
        def reject_constant(value: str) -> None:
            raise ValueError(f"request JSON contains non-finite number: {value}")

        def reject_duplicate_keys(
            pairs: list[tuple[str, object]],
        ) -> dict[str, object]:
            result: dict[str, object] = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"duplicate request field: {key}")
                result[key] = value
            return result

        value = json.loads(
            serialized,
            parse_constant=reject_constant,
            object_pairs_hook=reject_duplicate_keys,
        )
        return cls.from_dict(value)

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )


def write_point_worker_request(
    path: str | Path,
    request: PointWorkerRequest,
) -> Path:
    """Atomically write one validated request document."""

    if not isinstance(request, PointWorkerRequest):
        raise TypeError("request must be a PointWorkerRequest")
    return write_json_atomic(Path(path), request.to_dict())


def read_point_worker_request(path: str | Path) -> PointWorkerRequest:
    """Read and validate one request written by the parent process."""

    return PointWorkerRequest.from_dict(read_json(Path(path)))


def _load_config(path: str | None) -> ExperimentConfig:
    if path is None:
        config = ExperimentConfig()
        config.validate()
        return config
    loaded = load_experiment_config(path)
    return loaded.config


def _json_result(value: object) -> object:
    """Convert a result payload to primitives before it crosses the file edge."""

    return _copy_json_value(value, path="result")


def _touch_logs(output_dir: Path) -> None:
    for filename in ("stdout.log", "stderr.log"):
        path = output_dir / filename
        if path.is_symlink():
            raise ValueError(f"point log path must not be a symlink: {path}")
        if path.exists():
            if not path.is_file():
                raise ValueError(f"point log path must be a regular file: {path}")
            # A parent scheduler may already hold this file open as the
            # child's stdout/stderr target.  Avoid reopening it on Windows.
            continue
        path.touch()


def _write_failure(
    writer: PointProgressWriter,
    *,
    request: PointWorkerRequest,
    point: ExperimentPoint | None,
    error: Exception,
) -> None:
    trace = traceback.format_exc()
    if trace == "NoneType: None\n":
        trace = "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        )
    payload: dict[str, object] = {
        "version": RESULT_PROTOCOL_VERSION,
        "status": "failed",
        "exit_code": 1,
        "pid": os.getpid(),
        "point_id": None if point is None else point.point_id,
        "error_type": type(error).__name__,
        "message": str(error),
        "error": str(error),
        "traceback": trace,
    }
    write_json_atomic(Path(request.output_dir) / "error.json", payload)
    writer.update(
        "failed",
        event="failed",
        error_type=type(error).__name__,
        error=str(error),
        traceback=trace,
    )


def run_point_worker(request: PointWorkerRequest) -> int:
    """Run a validated request, retaining all successful/failed point files."""

    if not isinstance(request, PointWorkerRequest):
        raise TypeError("request must be a PointWorkerRequest")
    output_dir = Path(request.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _touch_logs(output_dir)
    point: ExperimentPoint | None = None
    prepared = None
    runner = None
    writer = PointProgressWriter(output_dir)
    failure: Exception | None = None
    result_payload: dict[str, object] | None = None
    try:
        writer.update("starting", event="started")
        point = _point_from_mapping(request.point)
        writer.point_id = point.point_id
        writer.update("initializing", event="initializing", point_id=point.point_id)
        base_config = _load_config(request.base_config_path)
        dataset_split = DatasetSplit(request.dataset_split)
        # Import lazily so request validation remains usable in tooling that
        # does not have to import the simulator/baseline stack.
        from .environment_runner import ChengduPointRunner

        runner = ChengduPointRunner(
            base_config=base_config,
            checkpoint_path=(
                None
                if request.checkpoint_path is None
                else Path(request.checkpoint_path)
            ),
            output_root=output_dir,
            dataset_split=dataset_split,
            canonical_context_path=Path(request.canonical_context_path),
            road_artifact_path=Path(request.road_artifact_path),
            canonical_context_root=Path(request.canonical_context_path).parent,
        )
        writer.update("preparing", event="preparing", point_id=point.point_id)
        prepared = runner.prepare(point)
        writer.update("running", event="prepared", point_id=point.point_id)

        raw_algorithms: dict[str, dict[str, object]] = {}
        metric_algorithms: dict[str, dict[str, object]] = {}
        for method in request.methods:
            writer.update(
                "running",
                event="algorithm_started",
                point_id=point.point_id,
                algorithm=method,
                completed_algorithms=len(raw_algorithms),
                total_algorithms=len(request.methods),
            )

            def progress(detail: str | BatchProgressEvent = "", *, _method=method):
                if isinstance(detail, BatchProgressEvent):
                    payload = detail.to_dict()
                    payload.update(
                        {
                            "point_id": point.point_id,
                            "algorithm": _method,
                        }
                    )
                    writer.update("running", event="batch", **payload)
                else:
                    writer.update(
                        "running",
                        event="detail",
                        point_id=point.point_id,
                        algorithm=_method,
                        detail=str(detail),
                    )

            raw = runner.run_algorithm(
                method,
                point,
                prepared,
                point.seed,
                progress,
            )
            normalized = AlgorithmResult.from_payload(method, raw)
            aggregate = aggregate_algorithm_result(normalized)
            raw_payload = _json_result(normalized.to_dict())
            metric_payload = _json_result(
                aggregate.to_dict(include_platform_series=True)
            )
            if not isinstance(raw_payload, dict) or not isinstance(
                metric_payload, dict
            ):
                raise TypeError("algorithm result serialization must produce objects")
            raw_algorithms[method] = raw_payload
            metric_algorithms[method] = metric_payload
            writer.update(
                "running",
                event="algorithm_finished",
                point_id=point.point_id,
                algorithm=method,
                completed_algorithms=len(raw_algorithms),
                total_algorithms=len(request.methods),
            )

        result_payload = {
            "version": RESULT_PROTOCOL_VERSION,
            "status": "success",
            "exit_code": 0,
            "pid": os.getpid(),
            "point_id": point.point_id,
            "point": point.to_dict(),
            # ``algorithms`` is the raw, existing AlgorithmResult shape so a
            # parent can reconstruct it with AlgorithmResult.from_payload.
            "algorithms": raw_algorithms,
            # Keep normalized metrics alongside raw values for a parent UI or
            # audit reader that does not need to recompute aggregation.
            "metrics": metric_algorithms,
        }
    except Exception as error:
        failure = error
    finally:
        if prepared is not None and runner is not None:
            try:
                runner.release(prepared)
            except Exception as release_error:
                if failure is None:
                    failure = release_error
    if failure is not None:
        try:
            _write_failure(
                writer,
                request=request,
                point=point,
                error=failure,
            )
        except Exception:
            # The original exception is still reported to the invoking
            # process if the output directory itself became unavailable.
            traceback.print_exception(failure, file=sys.stderr)
        return 1

    assert result_payload is not None
    write_json_atomic(output_dir / "result.json", result_payload)
    writer.update(
        "succeeded",
        event="succeeded",
        point_id=point.point_id if point is not None else None,
        completed_algorithms=len(request.methods),
        total_algorithms=len(request.methods),
    )
    return 0


def _read_request_argument(path: str) -> PointWorkerRequest:
    if path == "-":
        return PointWorkerRequest.from_json(sys.stdin.read())
    return read_point_worker_request(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("request_path", nargs="?", help="request JSON path")
    group.add_argument("--request", dest="request_option", help="request JSON path")
    args = parser.parse_args(argv)
    request_path = args.request_path or args.request_option
    try:
        request = _read_request_argument(request_path)
    except Exception as error:
        traceback.print_exception(error, file=sys.stderr)
        return 2
    return run_point_worker(request)


if __name__ == "__main__":  # pragma: no cover - exercised by subprocess tests
    raise SystemExit(main())


__all__ = (
    "POINT_WORKER_PROTOCOL_VERSION",
    "PointWorkerRequest",
    "main",
    "read_point_worker_request",
    "run_point_worker",
    "write_point_worker_request",
)
