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
import signal
import sys
import threading
import traceback
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path, PureWindowsPath

from config import (
    ConfigOverride,
    ConfigSource,
    DatasetSplit,
    ExperimentConfig,
    ResolvedExperimentConfig,
    load_experiment_config,
)

from .metrics import AlgorithmResult, aggregate_algorithm_result
from .data_profiles import get_formal_data_profile
from .process_progress import (
    FltaSlotPool,
    PointOwnerLock,
    PointProgressWriter,
    process_creation_identity,
    read_json,
    write_json_atomic,
)
from .specs import ExperimentPoint, WINDOW_ALL_WORKLOAD, derive_point_seed
from .utility import BatchProgressEvent

POINT_WORKER_PROTOCOL_VERSION = 1
RESULT_PROTOCOL_VERSION = 1

_CANONICAL_PROCESS_PRESETS = frozenset(
    {
        "small",
        "formal",
        "formal_cd",
        "formal_cainiao",
    }
)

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
        "trusted_root_path",
        "canonical_context_fingerprint",
        "road_artifact_fingerprint",
        "comparison_dataset_split",
        "run_id",
        "master_seed",
        "parent_pid",
        "parent_process_start_ticks",
    }
)
_OPTIONAL_REQUEST_FIELDS = frozenset(
    {"comparison_dataset_split", "run_id", "master_seed", "parent_pid", "parent_process_start_ticks"}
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
_POINT_DERIVED_FIELDS = frozenset(
    {
        "point_id",
        "pickup_total",
        "dropoff_total",
        "parcel_total",
        "ev_total",
        "workload_policy",
    }
)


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


def _reject_symlink_components(name: str, path: Path) -> None:
    current = path
    while True:
        if current.is_symlink():
            raise ValueError(f"{name} path must not contain a symlink: {path}")
        parent = current.parent
        if current == parent:
            return
        current = parent


def _resolve_within(name: str, path: Path, root: Path) -> Path:
    _reject_symlink_components(name, path)
    resolved_root = root.resolve(strict=False)
    resolved_path = path.resolve(strict=False)
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError as error:
        raise ValueError(
            f"{name} path escapes trusted-root containment: {path}"
        ) from error
    return resolved_path


def _validate_fingerprint(name: str, value: object, *, required: bool) -> str | None:
    if value is None and not required:
        return None
    if type(value) is not str or not value:
        suffix = "" if required else " or None"
        raise TypeError(f"{name} must be a non-empty string{suffix}")
    if "/" in value or "\\" in value or "\x00" in value:
        raise ValueError(f"{name} contains unsafe characters")
    return value


def _validate_point_id(point_id: object) -> str:
    if type(point_id) is not str or not point_id:
        raise ValueError("point_id must be a non-empty string")
    if (
        point_id in {".", ".."}
        or "/" in point_id
        or "\\" in point_id
        or "\x00" in point_id
        or any(part == ".." for part in PureWindowsPath(point_id).parts)
    ):
        raise ValueError("point_id contains unsafe path components")
    return point_id


def _validate_method_name(method: object) -> str:
    """Ensure an algorithm name is safe to use as a checkpoint filename."""

    if type(method) is not str or not method:
        raise ValueError("methods must contain non-empty strings")
    windows_path = PureWindowsPath(method)
    if (
        method in {".", ".."}
        or "/" in method
        or "\\" in method
        or "\x00" in method
        or ":" in method
        or any(part == ".." for part in windows_path.parts)
        or windows_path.drive
        or windows_path.root
    ):
        raise ValueError("algorithm method contains unsafe path components")
    return method


def _existing_path_kind(name: str, path: Path, *, directory: bool) -> None:
    _reject_symlink_components(name, path)
    if not path.exists():
        return
    if directory and not path.is_dir():
        raise ValueError(f"{name} must be a regular directory: {path}")
    if not directory and not path.is_file():
        raise ValueError(f"{name} must be a regular file: {path}")


def _validate_request_layout(
    *,
    trusted_root_path: str,
    canonical_context_path: str,
    road_artifact_path: str,
    output_dir: str,
    flta_slot_dir: str,
    base_config_path: str | None,
    checkpoint_path: str | None,
) -> None:
    root = Path(trusted_root_path)
    _reject_symlink_components("trusted_root_path", root)
    if not root.exists() or not root.is_dir():
        raise ValueError(
            f"trusted_root_path must be an existing regular directory: {root}"
        )
    context_path = Path(canonical_context_path)
    context_dir = (
        context_path.parent
        if context_path.name in {"manifest.json", "context.pkl"}
        else context_path
    )
    _resolve_within("canonical_context_path", context_dir, root)
    _resolve_within("road_artifact_path", Path(road_artifact_path), root)
    _resolve_within("output_dir", Path(output_dir), root)
    _resolve_within("flta_slot_dir", Path(flta_slot_dir), root)
    if context_path.name in {"manifest.json", "context.pkl"}:
        _existing_path_kind("canonical_context_path", context_path, directory=False)
        _existing_path_kind("canonical_context_path", context_dir, directory=True)
    else:
        _existing_path_kind("canonical_context_path", context_path, directory=True)
    _existing_path_kind(
        "road_artifact_path", Path(road_artifact_path), directory=True
    )
    _existing_path_kind("output_dir", Path(output_dir), directory=True)
    _existing_path_kind("flta_slot_dir", Path(flta_slot_dir), directory=True)
    if base_config_path is not None:
        _resolve_within("base_config_path", Path(base_config_path), root)
        _existing_path_kind("base_config_path", Path(base_config_path), directory=False)
    if checkpoint_path is not None:
        _resolve_within("checkpoint_path", Path(checkpoint_path), root)
        _existing_path_kind("checkpoint_path", Path(checkpoint_path), directory=False)


def _canonical_cache_directory(path: Path) -> Path:
    if path.name in {"manifest.json", "context.pkl"}:
        return path.parent
    return path


def _validate_runtime_inputs(
    request: PointWorkerRequest,
    point: ExperimentPoint,
) -> None:
    """Re-check resolved ownership and builder fingerprints at execution time."""

    _validate_request_layout(
        trusted_root_path=request.trusted_root_path,
        canonical_context_path=request.canonical_context_path,
        road_artifact_path=request.road_artifact_path,
        output_dir=request.output_dir,
        flta_slot_dir=request.flta_slot_dir,
        base_config_path=request.base_config_path,
        checkpoint_path=request.checkpoint_path,
    )
    has_context_fingerprint = request.canonical_context_fingerprint is not None
    has_road_fingerprint = request.road_artifact_fingerprint is not None
    if has_context_fingerprint != has_road_fingerprint:
        raise ValueError(
            "canonical context and road artifact fingerprints must be provided together"
        )
    if not has_context_fingerprint:
        return
    if point.preset not in _CANONICAL_PROCESS_PRESETS:
        return
    if request.master_seed is not None:
        expected_seed = request.master_seed
        if point.seed != derive_point_seed(
            expected_seed,
            preset=point.preset,
            axis_name=point.axis_name,
            axis_value=point.axis_value,
        ):
            raise ValueError("point seed does not match request master_seed")
    context_dir = _canonical_cache_directory(Path(request.canonical_context_path))
    road_dir = Path(request.road_artifact_path)
    context_manifest_path = context_dir / "manifest.json"
    road_manifest_path = road_dir / "manifest.json"
    _existing_path_kind("canonical context manifest", context_manifest_path, directory=False)
    _existing_path_kind("road artifact manifest", road_manifest_path, directory=False)
    context_manifest = read_json(context_manifest_path)
    road_manifest = read_json(road_manifest_path)
    if context_manifest.get("context_fingerprint") != request.canonical_context_fingerprint:
        raise ValueError("canonical context fingerprint does not match request")
    context_payload = context_manifest.get("context_manifest")
    if not isinstance(context_payload, Mapping):
        raise ValueError("canonical context manifest payload is missing")
    expected_split = request.dataset_split
    context_split = context_payload.get("dataset_split")
    if context_split != expected_split:
        raise ValueError(
            "canonical context split does not match request dataset_split: "
            f"context={context_split!r}, request={expected_split!r}"
        )
    comparison_split = (
        request.comparison_dataset_split or request.dataset_split
    )
    if context_split != comparison_split:
        raise ValueError(
            "canonical context split does not match comparison_dataset_split: "
            f"context={context_split!r}, comparison={comparison_split!r}"
        )
    if road_manifest.get("fingerprint") != request.road_artifact_fingerprint:
        raise ValueError("road artifact fingerprint does not match request")

    expected_preset = "formal_cd" if point.preset == "formal" else point.preset
    context_preset = context_payload.get("preset")
    if context_preset is not None and context_preset != expected_preset:
        raise ValueError(
            "canonical context preset does not match point preset: "
            f"context={context_preset!r}, point={expected_preset!r}"
        )
    context_axis = context_payload.get("axis_name")
    if context_axis is not None and context_axis != point.axis_name:
        raise ValueError(
            "canonical context axis does not match point axis: "
            f"context={context_axis!r}, point={point.axis_name!r}"
        )

    # The context is an axis maximum.  Check that this point is a member of
    # that maximum before the child loads the heavier pickle payload.
    for field_name, point_counts in (
        ("pickup_counts_by_platform", point.pickup_counts_by_platform),
        ("dropoff_counts_by_platform", point.dropoff_counts_by_platform),
        ("ev_counts_by_platform", point.ev_counts_by_platform),
    ):
        if (
            point.workload_policy == WINDOW_ALL_WORKLOAD
            and field_name
            in {"pickup_counts_by_platform", "dropoff_counts_by_platform"}
        ):
            # Formal window-all ownership is reallocated per point.  The
            # context's same-name platform counts describe the neutral axis
            # cache, not the point's derived ownership.
            continue
        maximum_counts = context_payload.get(field_name)
        if not isinstance(maximum_counts, Mapping):
            raise ValueError(
                f"canonical context manifest {field_name} is missing"
            )
        for platform_id, requested in point_counts.items():
            maximum = maximum_counts.get(platform_id)
            if type(maximum) is not int or maximum < 0:
                raise ValueError(
                    f"canonical context manifest has invalid {field_name} "
                    f"for {platform_id}"
                )
            if requested > maximum:
                raise ValueError(
                    f"point {field_name} quota {requested} exceeds canonical "
                    f"maximum {maximum} for {platform_id}"
                )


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
    axis_value = copied["axis_value"]
    if axis_value is not None and type(axis_value) not in {int, float}:
        raise TypeError("point.axis_value must be a finite number or None")
    if type(axis_value) is float and not math.isfinite(axis_value):
        raise ValueError("point.axis_value must be a finite number or None")
    try:
        point = ExperimentPoint(
            preset=copied["preset"],
            axis_name=copied["axis_name"],
            axis_value=axis_value,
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
    _validate_point_id(point.point_id)
    if "point_id" in copied:
        _validate_point_id(copied["point_id"])
    if "point_id" in copied and copied["point_id"] != point.point_id:
        raise ValueError("point.point_id does not match the point fields")
    if "pickup_total" in copied and copied["pickup_total"] != point.pickup_total:
        raise ValueError("point.pickup_total does not match pickup counts")
    if "dropoff_total" in copied and copied["dropoff_total"] != point.dropoff_total:
        raise ValueError("point.dropoff_total does not match drop-off counts")
    if "parcel_total" in copied and copied["parcel_total"] != point.parcel_total:
        raise ValueError("point.parcel_total does not match parcel counts")
    if "ev_total" in copied and copied["ev_total"] != point.ev_total:
        raise ValueError("point.ev_total does not match EV counts")
    if "workload_policy" in copied and copied["workload_policy"] != point.workload_policy:
        raise ValueError("point.workload_policy does not match the preset")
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
    trusted_root_path: str
    canonical_context_fingerprint: str | None
    road_artifact_fingerprint: str | None
    comparison_dataset_split: str | None = None
    run_id: str | None = None
    master_seed: int | None = None
    parent_pid: int | None = None
    parent_process_start_ticks: int | None = None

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
        validated_point = _point_from_mapping(point)
        if type(self.methods) not in {tuple, list}:
            raise TypeError("methods must be an array of strings")
        methods = tuple(self.methods)
        if not methods:
            raise ValueError("methods must contain at least one algorithm")
        methods = tuple(_validate_method_name(method) for method in methods)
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
        if validated_point.preset in {"formal_cd", "formal_cainiao"}:
            profile = get_formal_data_profile(validated_point.preset)
            if self.dataset_split != profile.allowed_split.value:
                raise ValueError(
                    "formal data profiles only support "
                    f"--dataset-split {profile.allowed_split.value}"
                )
        if self.comparison_dataset_split is not None:
            if type(self.comparison_dataset_split) is not str:
                raise TypeError(
                    "comparison_dataset_split must be a string or None"
                )
            try:
                comparison_split = DatasetSplit(
                    self.comparison_dataset_split
                )
            except ValueError as error:
                raise ValueError(
                    "comparison_dataset_split is not a supported split: "
                    f"{self.comparison_dataset_split!r}"
                ) from error
            if comparison_split is DatasetSplit.TRAIN:
                raise ValueError(
                    "comparison_dataset_split cannot select the training split"
                )
            if comparison_split.value != self.dataset_split:
                raise ValueError(
                    "comparison_dataset_split must match dataset_split"
                )
        if self.run_id is not None:
            if (
                type(self.run_id) is not str
                or not self.run_id
                or "/" in self.run_id
                or "\\" in self.run_id
                or "\x00" in self.run_id
            ):
                raise ValueError("run_id must be a safe non-empty string or None")
        if self.master_seed is not None and (
            type(self.master_seed) is not int or self.master_seed < 0
        ):
            raise ValueError("master_seed must be a non-negative integer or None")
        if self.parent_pid is not None and (
            type(self.parent_pid) is not int or self.parent_pid <= 0
        ):
            raise ValueError("parent_pid must be a positive integer or None")
        if self.parent_process_start_ticks is not None and (
            type(self.parent_process_start_ticks) is not int
            or self.parent_process_start_ticks < 0
        ):
            raise ValueError("parent_process_start_ticks must be a non-negative integer or None")
        for name, value, optional in (
            ("base_config_path", self.base_config_path, True),
            ("checkpoint_path", self.checkpoint_path, True),
            ("canonical_context_path", self.canonical_context_path, False),
            ("road_artifact_path", self.road_artifact_path, False),
            ("output_dir", self.output_dir, False),
            ("flta_slot_dir", self.flta_slot_dir, False),
            ("trusted_root_path", self.trusted_root_path, False),
        ):
            _request_path(name, value, optional=optional)
        if type(self.flta_max_workers) is not int or self.flta_max_workers <= 0:
            raise ValueError("flta_max_workers must be a positive integer")
        _validate_fingerprint(
            "canonical_context_fingerprint",
            self.canonical_context_fingerprint,
            required=point.get("preset")
            in {
                "formal",
                "formal_cd",
                "formal_cainiao",
            },
        )
        _validate_fingerprint(
            "road_artifact_fingerprint",
            self.road_artifact_fingerprint,
            required=point.get("preset")
            in {
                "formal",
                "formal_cd",
                "formal_cainiao",
            },
        )
        _validate_request_layout(
            trusted_root_path=self.trusted_root_path,
            canonical_context_path=self.canonical_context_path,
            road_artifact_path=self.road_artifact_path,
            output_dir=self.output_dir,
            flta_slot_dir=self.flta_slot_dir,
            base_config_path=self.base_config_path,
            checkpoint_path=self.checkpoint_path,
        )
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
            "trusted_root_path": self.trusted_root_path,
            "canonical_context_fingerprint": self.canonical_context_fingerprint,
            "road_artifact_fingerprint": self.road_artifact_fingerprint,
            "comparison_dataset_split": self.comparison_dataset_split,
            "run_id": self.run_id,
            "master_seed": self.master_seed,
            "parent_pid": self.parent_pid,
            "parent_process_start_ticks": self.parent_process_start_ticks,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> PointWorkerRequest:
        if not isinstance(value, Mapping):
            raise TypeError("point worker request must be a JSON object")
        copied = _copy_json_value(value, path="request")
        if not isinstance(copied, dict):  # pragma: no cover - guarded above
            raise TypeError("point worker request must be a JSON object")
        unknown = set(copied) - _REQUEST_FIELDS
        missing = _REQUEST_FIELDS - _OPTIONAL_REQUEST_FIELDS - set(copied)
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
            trusted_root_path=copied["trusted_root_path"],
            canonical_context_fingerprint=copied["canonical_context_fingerprint"],
            road_artifact_fingerprint=copied["road_artifact_fingerprint"],
            comparison_dataset_split=copied.get("comparison_dataset_split"),
            run_id=copied.get("run_id"),
            master_seed=copied.get("master_seed"),
            parent_pid=copied.get("parent_pid"),
            parent_process_start_ticks=copied.get("parent_process_start_ticks"),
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


def _load_config(path: str | None, *, master_seed: int | None = None) -> ExperimentConfig:
    if path is None:
        config = ExperimentConfig()
        if master_seed is not None:
            config = replace(config, master_seed=master_seed)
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
    error: BaseException,
    completed_algorithms: tuple[str, ...] = (),
) -> None:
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
        "completed_algorithms": list(completed_algorithms),
    }
    write_json_atomic(Path(request.output_dir) / "error.json", payload)
    writer.update(
        "failed",
        event="failed",
        error_type=type(error).__name__,
        error=str(error),
        traceback=trace,
        completed_algorithms=list(completed_algorithms),
    )


def _watch_parent(
    parent_pid: int,
    expected_identity: int | None,
    stop: threading.Event,
) -> None:
    """Interrupt a point when its scheduler disappears or is replaced."""

    while not stop.wait(0.2):
        if os.getppid() != parent_pid:
            os.kill(os.getpid(), signal.SIGINT)
            return
        if expected_identity is not None:
            actual = process_creation_identity(parent_pid)
            if actual is not None and actual != expected_identity:
                os.kill(os.getpid(), signal.SIGINT)
                return


def run_point_worker(request: PointWorkerRequest) -> int:
    """Run a validated request, retaining all successful/failed point files."""

    if not isinstance(request, PointWorkerRequest):
        raise TypeError("request must be a PointWorkerRequest")
    point = _point_from_mapping(request.point)
    output_dir = Path(request.output_dir)
    writer: PointProgressWriter | None = None
    owner_lock: PointOwnerLock | None = None
    prepared = None
    runner = None
    failure: BaseException | None = None
    result_payload: dict[str, object] | None = None
    completed_algorithms: list[str] = []
    parent_watchdog_stop = threading.Event()
    parent_watchdog: threading.Thread | None = None
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        owner_lock = PointOwnerLock(output_dir / ".point-owner.lock")
        owner_lock.acquire()
        if request.parent_pid is not None:
            parent_watchdog = threading.Thread(
                target=_watch_parent,
                args=(
                    request.parent_pid,
                    request.parent_process_start_ticks,
                    parent_watchdog_stop,
                ),
                daemon=True,
            )
            parent_watchdog.start()
        writer = PointProgressWriter(output_dir, point_id=point.point_id)
        _touch_logs(output_dir)
        writer.update("starting", event="started")
        writer.update("initializing", event="initializing", point_id=point.point_id)
        _validate_runtime_inputs(request, point)
        if request.base_config_path is None:
            base_config = _load_config(
                None,
                master_seed=request.master_seed,
            )
            default_config = ExperimentConfig()
            overrides: tuple[ConfigOverride, ...] = ()
            if base_config.master_seed != default_config.master_seed:
                overrides = (
                    ConfigOverride(
                        option="--master-seed",
                        field_path="master_seed",
                        previous_value=default_config.master_seed,
                        resolved_value=base_config.master_seed,
                    ),
                )
            base_config_resolution = ResolvedExperimentConfig(
                config=base_config,
                source=ConfigSource(kind="default"),
                overrides=overrides,
            )
        else:
            loaded_config = load_experiment_config(request.base_config_path)
            base_config = loaded_config.config
            base_config_resolution = ResolvedExperimentConfig(
                config=base_config,
                source=loaded_config.to_config_source(),
            )
        if (
            request.master_seed is not None
            and base_config.master_seed != request.master_seed
        ):
            raise ValueError(
                "base config master_seed does not match request master_seed"
            )
        dataset_split = DatasetSplit(request.dataset_split)
        # Import lazily so request validation remains usable in tooling that
        # does not have to import the simulator/baseline stack.
        from .environment_runner import ChengduPointRunner

        runner = ChengduPointRunner(
            base_config=base_config,
            config_resolution=base_config_resolution,
            checkpoint_path=(
                None
                if request.checkpoint_path is None
                else Path(request.checkpoint_path)
            ),
            output_root=output_dir,
            dataset_split=dataset_split,
            canonical_context_path=Path(request.canonical_context_path),
            road_artifact_path=Path(request.road_artifact_path),
            canonical_context_root=Path(request.trusted_root_path),
            canonical_context_fingerprint=request.canonical_context_fingerprint,
            road_artifact_fingerprint=request.road_artifact_fingerprint,
            comparison_dataset_split=(
                None
                if request.comparison_dataset_split is None
                else DatasetSplit(request.comparison_dataset_split)
            ),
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

            flta_lease = None
            if method == "flta":
                flta_pool = FltaSlotPool(
                    request.flta_slot_dir,
                    max_workers=request.flta_max_workers,
                )
                writer.update(
                    "waiting-flta-slot",
                    event="waiting-flta-slot",
                    point_id=point.point_id,
                    algorithm=method,
                    completed_algorithms=len(raw_algorithms),
                    total_algorithms=len(request.methods),
                )

                def report_flta_wait(
                    waited_s: float,
                    *,
                    _method: str = method,
                ) -> None:
                    writer.update(
                        "waiting-flta-slot",
                        event="waiting-flta-slot",
                        point_id=point.point_id,
                        algorithm=_method,
                        waited_s=max(0.0, float(waited_s)),
                        completed_algorithms=len(raw_algorithms),
                        total_algorithms=len(request.methods),
                    )

                flta_lease = flta_pool.acquire(on_wait=report_flta_wait)
                writer.update(
                    "running",
                    event="flta-slot-acquired",
                    point_id=point.point_id,
                    algorithm=method,
                    slot=str(flta_lease.path),
                    completed_algorithms=len(raw_algorithms),
                    total_algorithms=len(request.methods),
                )
            try:
                raw = runner.run_algorithm(
                    method,
                    point,
                    prepared,
                    point.seed,
                    progress,
                )
            finally:
                if flta_lease is not None:
                    flta_lease.release()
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
            write_json_atomic(
                output_dir / "checkpoints" / f"{method}.json",
                {
                    "version": RESULT_PROTOCOL_VERSION,
                    "status": "success",
                    "point_id": point.point_id,
                    "algorithm": method,
                    "point": point.to_dict(),
                    "algorithm_result": raw_payload,
                    "metrics": metric_payload,
                },
            )
            raw_algorithms[method] = raw_payload
            metric_algorithms[method] = metric_payload
            completed_algorithms.append(method)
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
            "run_id": request.run_id,
            "point": point.to_dict(),
            # ``algorithms`` is the raw, existing AlgorithmResult shape so a
            # parent can reconstruct it with AlgorithmResult.from_payload.
            "algorithms": raw_algorithms,
            # Keep normalized metrics alongside raw values for a parent UI or
            # audit reader that does not need to recompute aggregation.
            "metrics": metric_algorithms,
        }
        write_json_atomic(output_dir / "result.json", result_payload)
    except BaseException as error:
        failure = error
    finally:
        parent_watchdog_stop.set()
        if parent_watchdog is not None:
            parent_watchdog.join(timeout=1.0)
        if prepared is not None and runner is not None:
            try:
                runner.release(prepared)
            except BaseException as release_error:
                if failure is None:
                    failure = release_error
    if writer is None:
        if failure is not None:
            traceback.print_exception(failure, file=sys.stderr)
        if owner_lock is not None:
            owner_lock.release()
        return 1
    try:
        if failure is not None:
            try:
                _write_failure(
                    writer,
                    request=request,
                    point=point,
                    error=failure,
                    completed_algorithms=tuple(completed_algorithms),
                )
            except BaseException:
                # The original exception is still reported to the invoking
                # process if the output directory itself became unavailable.
                traceback.print_exception(failure, file=sys.stderr)
            return 1
        assert result_payload is not None
        try:
            writer.update(
                "succeeded",
                event="succeeded",
                point_id=point.point_id,
                completed_algorithms=len(request.methods),
                total_algorithms=len(request.methods),
            )
        except BaseException as error:
            try:
                _write_failure(
                    writer,
                    request=request,
                    point=point,
                    error=error,
                    completed_algorithms=tuple(completed_algorithms),
                )
            except BaseException:
                traceback.print_exception(error, file=sys.stderr)
            return 1
        return 0
    finally:
        if owner_lock is not None:
            owner_lock.release()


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
