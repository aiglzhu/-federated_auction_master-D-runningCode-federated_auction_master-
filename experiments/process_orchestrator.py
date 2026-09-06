"""Bounded subprocess orchestration for experiment points.

The process boundary deliberately carries only a validated JSON request.  A
point process owns preparation and runs its algorithms serially; this parent
only schedules those processes, consumes small progress snapshots, and
reconstructs the existing metric records after a point has finished.
"""

from __future__ import annotations

import hashlib
import inspect
import os
import re
import signal
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from math import isfinite
from pathlib import Path
from time import monotonic, time
from time import sleep as _sleep
from typing import Any, TextIO
from uuid import uuid4

from config import DatasetSplit

from .metrics import (
    AggregatedAlgorithmResult,
    AlgorithmResult,
    aggregate_algorithm_result,
)
from .canonical_validation import validate_axis_report
from .data_profiles import get_formal_data_profile
from .orchestrator import (
    ExperimentSuiteResult,
    PointSummary,
    _validate_methods,
    _write_metrics_csv_file,
)
from .point_worker import (
    PointWorkerRequest,
    RESULT_PROTOCOL_VERSION,
    _point_from_mapping,
    write_point_worker_request,
)
from .process_progress import (
    FltaSlotPool,
    PointOwnerLock,
    process_creation_identity,
    read_json,
    write_json_atomic,
)
from .specs import (
    ALGORITHM_METHODS,
    DEFAULT_COMPARISON_AXIS,
    ExperimentPoint,
    ExperimentPointSpec,
    build_sweep_points,
    derive_point_seed,
    experiments_for_preset,
)
from .utility import (
    ProcessProgressReporter,
    plot_sweep_comparison,
    write_algorithm_artifacts,
)

PointInput = ExperimentPoint | ExperimentPointSpec
CommandBuilder = Callable[[ExperimentPoint, Path, Path], Sequence[str]]
RequestBuilder = Callable[[ExperimentPoint, Path], PointWorkerRequest]


def _absolute(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _absolute_input(path: str | Path) -> Path:
    """Make an input absolute without resolving away symlink evidence."""

    return Path(path).expanduser().absolute()


def _reject_symlink_components(name: str, path: Path) -> None:
    """Reject symlinks in a path before using it as a trusted input."""

    current = path
    while True:
        if current.is_symlink():
            raise ValueError(f"{name} path must not contain a symlink: {path}")
        parent = current.parent
        if current == parent:
            return
        current = parent


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


_CHECKPOINT_SUFFIXES = frozenset({".ckpt", ".bin", ".pt", ".pth"})
_CHECKPOINT_EPISODE = re.compile(
    r"(?:episode|step|checkpoint)[-_]?(\d+)",
    flags=re.IGNORECASE,
)

_CANONICAL_PROCESS_PRESETS = frozenset(
    {
        "small",
        "formal",
        "formal_cd",
        "formal_cainiao",
    }
)


def _resolve_checkpoint_file(path: Path) -> Path:
    """Resolve a checkpoint directory to its deterministic checkpoint file."""

    _reject_symlink_components("checkpoint_path", path)
    if not path.is_dir():
        return path
    candidates: list[Path] = []
    for candidate in path.rglob("*"):
        if candidate.is_symlink():
            raise ValueError(
                f"checkpoint_path directory contains a symlink: {candidate}"
            )
        if candidate.is_file() and candidate.suffix.lower() in _CHECKPOINT_SUFFIXES:
            candidates.append(candidate)
    if not candidates:
        raise ValueError(
            f"checkpoint_path directory has no checkpoint file: {path}"
        )

    def sort_key(candidate: Path) -> tuple[int, str]:
        match = _CHECKPOINT_EPISODE.search(candidate.stem)
        episode = -1 if match is None else int(match.group(1))
        return episode, str(candidate)

    return max(candidates, key=sort_key)


def _safe_epoch(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if number >= 0 else default


def _read_progress(path: Path) -> dict[str, Any]:
    try:
        value = read_json(path)
    except (FileNotFoundError, OSError, TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _reclaim_owner_lock(path: Path, *, assume_dead: bool = False) -> None:
    """Reclaim a dead point lock without touching a live child owner."""

    if not path.exists() or path.is_symlink():
        return
    try:
        owner = read_json(path)
    except (FileNotFoundError, OSError, TypeError, ValueError):
        # A malformed owner is intentionally left in place.  The point worker
        # has the same conservative behavior and will report a conflict.
        return
    pid = owner.get("pid")
    if type(pid) is not int or pid <= 0:
        return
    expected_start = owner.get("process_start_ticks")
    if type(expected_start) is int:
        try:
            fields = Path(f"/proc/{pid}/stat").read_text(encoding="ascii").split(
                " ", 2
            )
            suffix = fields[2].rsplit(") ", 1)[-1].split()
            actual_start = int(suffix[19])
        except (FileNotFoundError, OSError, ValueError, IndexError):
            actual_start = None
        if actual_start is not None:
            alive = actual_start == expected_start
        else:
            alive = not assume_dead
    else:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            alive = False
        except OSError:
            alive = not assume_dead
        else:
            alive = True
    if alive:
        return
    stale_path = path.with_name(f".{path.name}.stale-{os.getpid()}")
    try:
        os.rename(path, stale_path)
    except (FileNotFoundError, FileExistsError):
        return
    try:
        stale_path.unlink()
    except FileNotFoundError:
        pass


def _point_failure(
    *,
    point: ExperimentPoint,
    output_dir: Path,
    pid: int | None,
    returncode: int | None,
    error: str,
    traceback: str | None = None,
    state: str = "failed",
) -> dict[str, Any]:
    return {
        "point_id": point.point_id,
        "point": point.to_dict(),
        "output_dir": str(output_dir),
        "pid": pid,
        "returncode": returncode,
        "state": state,
        "error": error,
        "traceback": traceback or error,
    }


@contextmanager
def _defer_sigint():
    """Defer Ctrl+C until a newly-created child is registered."""

    pending = False
    previous = signal.getsignal(signal.SIGINT)

    def handler(_signum: int, _frame: Any) -> None:
        nonlocal pending
        pending = True

    try:
        signal.signal(signal.SIGINT, handler)
    except ValueError:
        # ``run`` may be embedded from a worker thread; only the main thread
        # is allowed to install process signal handlers.
        yield
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
        if pending:
            raise KeyboardInterrupt


class ProcessOrchestrator:
    """Run points with a bounded set of independent Python interpreters."""

    def __init__(
        self,
        *,
        output_dir: str | Path,
        methods: Sequence[str] = ALGORITHM_METHODS,
        max_workers: int = 2,
        flta_max_workers: int = 1,
        rebuild_data_pool: bool = False,
        base_config_path: str | Path | None = None,
        checkpoint_path: str | Path | None = None,
        dataset_split: DatasetSplit | str = DatasetSplit.TEST,
        canonical_context_path: str | Path | None = None,
        road_artifact_path: str | Path | None = None,
        trusted_root_path: str | Path | None = None,
        flta_slot_dir: str | Path | None = None,
        canonical_context_fingerprint: str | None = None,
        road_artifact_fingerprint: str | None = None,
        comparison_dataset_split: DatasetSplit | str | None = None,
        request_builder: RequestBuilder | None = None,
        axis_bootstrap: Callable[[Sequence[PointInput]], Mapping[str, object]] | None = None,
        command_builder: CommandBuilder | Callable[..., Sequence[str]] | None = None,
        popen_factory: Callable[..., Any] = subprocess.Popen,
        cwd: str | Path | None = None,
        poll_interval_s: float = 0.05,
        interrupt_grace_s: float = 1.0,
        progress_enabled: bool = True,
        progress_stream: TextIO | None = None,
        progress_min_interval_s: float = 0.2,
        clock: Callable[[], float] = monotonic,
        sleep_fn: Callable[[float], object] = _sleep,
        write_plots: bool = True,
        master_seed: int | None = 20260717,
    ) -> None:
        self.output_dir = _absolute(output_dir)
        self.methods = _validate_methods(methods)
        if type(max_workers) is not int or max_workers <= 0:
            raise ValueError("max_workers must be a positive integer")
        if type(flta_max_workers) is not int or flta_max_workers <= 0:
            raise ValueError("flta_max_workers must be a positive integer")
        if flta_max_workers > max_workers:
            raise ValueError("flta_max_workers cannot exceed max_workers")
        if type(rebuild_data_pool) is not bool:
            raise TypeError("rebuild_data_pool must be a boolean")
        if not isinstance(dataset_split, DatasetSplit):
            try:
                dataset_split = DatasetSplit(dataset_split)
            except ValueError as error:
                raise ValueError("dataset_split must be a supported split") from error
        if comparison_dataset_split is not None and not isinstance(
            comparison_dataset_split, DatasetSplit
        ):
            try:
                comparison_dataset_split = DatasetSplit(comparison_dataset_split)
            except ValueError as error:
                raise ValueError(
                    "comparison_dataset_split must be a supported split"
                ) from error
        if comparison_dataset_split is None:
            comparison_dataset_split = dataset_split
        if comparison_dataset_split is not dataset_split:
            raise ValueError(
                "comparison_dataset_split must match dataset_split"
            )
        if poll_interval_s <= 0 or not isfinite(float(poll_interval_s)):
            raise ValueError("poll_interval_s must be finite and positive")
        if interrupt_grace_s < 0 or not isfinite(float(interrupt_grace_s)):
            raise ValueError(
                "interrupt_grace_s must be finite and non-negative"
            )
        if not callable(popen_factory) or not callable(clock) or not callable(sleep_fn):
            raise TypeError("popen_factory, clock, and sleep_fn must be callable")
        if master_seed is not None and (
            type(master_seed) is not int or master_seed < 0
        ):
            raise ValueError("master_seed must be a non-negative integer or None")
        self.requested_max_workers = max_workers
        self.max_workers = max_workers
        self.flta_max_workers = flta_max_workers
        self.rebuild_data_pool = rebuild_data_pool
        self.base_config_path = (
            None
            if base_config_path is None
            else _absolute_input(base_config_path)
        )
        self.checkpoint_path = (
            None
            if checkpoint_path is None
            else _absolute_input(checkpoint_path)
        )
        self.dataset_split = dataset_split
        self.comparison_dataset_split = comparison_dataset_split
        self.canonical_context_path = (
            None
            if canonical_context_path is None
            else _absolute(canonical_context_path)
        )
        self.road_artifact_path = (
            None if road_artifact_path is None else _absolute(road_artifact_path)
        )
        self.trusted_root_path = (
            None if trusted_root_path is None else _absolute(trusted_root_path)
        )
        self.flta_slot_dir = (
            None if flta_slot_dir is None else _absolute(flta_slot_dir)
        )
        self.canonical_context_fingerprint = canonical_context_fingerprint
        self.road_artifact_fingerprint = road_artifact_fingerprint
        self.request_builder = request_builder
        self.axis_bootstrap = axis_bootstrap
        self.command_builder = command_builder
        self.popen_factory = popen_factory
        self.cwd = (
            _absolute(cwd)
            if cwd is not None
            else Path(__file__).resolve().parents[1]
        )
        self.poll_interval_s = float(poll_interval_s)
        self.interrupt_grace_s = float(interrupt_grace_s)
        self.progress_enabled = bool(progress_enabled)
        self.progress_stream = progress_stream
        self.progress_min_interval_s = float(progress_min_interval_s)
        self.clock = clock
        self.sleep_fn = sleep_fn
        self.write_plots = bool(write_plots)
        self.master_seed = master_seed
        self.run_id = uuid4().hex
        self.max_active_processes: list[int] = []
        self.point_records: dict[str, dict[str, Any]] = {}
        self._missing_input_paths: set[Path] = set()
        self._missing_input_descriptors: dict[str, Path] = {}

    def _snapshot_input_file(
        self,
        source: Path,
        *,
        label: str,
    ) -> Path:
        """Copy one explicit input into the run-owned trusted snapshot tree."""

        _reject_symlink_components(f"{label}_path", source)
        if not source.exists():
            raise FileNotFoundError(f"{label}_path does not exist: {source}")
        if not source.is_file():
            raise ValueError(f"{label}_path must be a regular file: {source}")

        source_digest = _sha256_file(source)
        input_root = self.output_dir / "_inputs"
        _reject_symlink_components("input snapshot root", input_root)
        input_root.mkdir(parents=True, exist_ok=True)
        snapshot_dir = input_root / source_digest
        _reject_symlink_components("input snapshot directory", snapshot_dir)
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        destination = snapshot_dir / f"{label}{source.suffix}"
        _reject_symlink_components("input snapshot", destination)
        if destination.exists() or destination.is_symlink():
            if destination.is_symlink() or not destination.is_file():
                raise ValueError(
                    f"input snapshot is not a regular file: {destination}"
                )
            if _sha256_file(destination) != source_digest:
                raise ValueError(
                    f"input snapshot digest mismatch: {destination}"
                )
            return destination

        temporary_name: str | None = None
        try:
            with source.open("rb") as source_handle, tempfile.NamedTemporaryFile(
                mode="wb",
                dir=snapshot_dir,
                prefix=f".{label}.",
                suffix=".tmp",
                delete=False,
            ) as destination_handle:
                temporary_name = destination_handle.name
                shutil.copyfileobj(source_handle, destination_handle)
                destination_handle.flush()
                os.fsync(destination_handle.fileno())
            temporary = Path(temporary_name)
            if _sha256_file(temporary) != source_digest:
                raise ValueError(
                    f"{label}_path changed while creating input snapshot: {source}"
                )
            os.replace(temporary, destination)
            temporary_name = None
        finally:
            if temporary_name is not None:
                try:
                    Path(temporary_name).unlink()
                except FileNotFoundError:
                    pass
        if _sha256_file(destination) != source_digest:
            raise ValueError(f"input snapshot digest mismatch: {destination}")
        return destination

    def _snapshot_external_inputs(self) -> None:
        """Snapshot explicit config/checkpoint files while holding the run lock."""

        if self.base_config_path is not None:
            self.base_config_path = self._snapshot_input_file(
                self.base_config_path,
                label="base-config",
            )
        if self.checkpoint_path is not None:
            checkpoint = _resolve_checkpoint_file(self.checkpoint_path)
            if checkpoint in self._missing_input_paths:
                return
            if not checkpoint.exists():
                input_root = self.output_dir / "_inputs"
                _reject_symlink_components("input snapshot root", input_root)
                input_root.mkdir(parents=True, exist_ok=True)
                request_digest = hashlib.sha256(
                    str(checkpoint).encode("utf-8", errors="surrogatepass")
                ).hexdigest()
                snapshot_dir = input_root / f"missing-{request_digest}"
                _reject_symlink_components("input snapshot directory", snapshot_dir)
                snapshot_dir.mkdir(parents=True, exist_ok=True)
                missing_path = snapshot_dir / f"checkpoint{checkpoint.suffix}"
                _reject_symlink_components("missing checkpoint snapshot", missing_path)
                if missing_path.exists() or missing_path.is_symlink():
                    raise ValueError(
                        f"missing checkpoint descriptor path is unexpectedly present: "
                        f"{missing_path}"
                    )
                descriptor_path = snapshot_dir / "missing.json"
                _reject_symlink_components("missing checkpoint descriptor", descriptor_path)
                descriptor = {
                    "version": 1,
                    "status": "missing",
                    "kind": "checkpoint",
                    "requested_path": str(checkpoint),
                    "snapshot_path": str(missing_path),
                }
                if descriptor_path.exists() or descriptor_path.is_symlink():
                    if descriptor_path.is_symlink() or not descriptor_path.is_file():
                        raise ValueError(
                            f"missing checkpoint descriptor is not a regular file: "
                            f"{descriptor_path}"
                        )
                    if read_json(descriptor_path) != descriptor:
                        raise ValueError(
                            f"missing checkpoint descriptor mismatch: {descriptor_path}"
                        )
                else:
                    write_json_atomic(descriptor_path, descriptor)
                self._missing_input_paths.add(missing_path)
                self._missing_input_descriptors["checkpoint"] = descriptor_path
                self.checkpoint_path = missing_path
            else:
                self.checkpoint_path = self._snapshot_input_file(
                    checkpoint,
                    label="checkpoint",
                )

    def _default_request(self, point: ExperimentPoint, output_dir: Path) -> PointWorkerRequest:
        if point.preset in {"formal", "formal_cd", "formal_cainiao"} and (
            not isinstance(self.canonical_context_fingerprint, str)
            or not self.canonical_context_fingerprint
            or not isinstance(self.road_artifact_fingerprint, str)
            or not self.road_artifact_fingerprint
        ):
            raise ValueError(
                "formal point requests require canonical-context and road-artifact fingerprints"
            )
        cache_root = self.output_dir / ".cache"
        context_path = self.canonical_context_path or (
            cache_root
            / point.preset
            / f"{point.axis_name}-{self.dataset_split.value}"
        )
        road_path = self.road_artifact_path or (cache_root / "road")
        slot_path = self.flta_slot_dir or (cache_root / "flta-slots")
        trusted_root = self.trusted_root_path or self.output_dir.parent
        return PointWorkerRequest(
            version=1,
            point=point.to_dict(),
            methods=self.methods,
            base_config_path=(
                None
                if self.base_config_path is None
                else str(self.base_config_path)
            ),
            checkpoint_path=(
                None if self.checkpoint_path is None else str(self.checkpoint_path)
            ),
            dataset_split=self.dataset_split.value,
            canonical_context_path=str(context_path),
            road_artifact_path=str(road_path),
            output_dir=str(output_dir),
            flta_slot_dir=str(slot_path),
            flta_max_workers=self.flta_max_workers,
            trusted_root_path=str(trusted_root),
            canonical_context_fingerprint=self.canonical_context_fingerprint,
            road_artifact_fingerprint=self.road_artifact_fingerprint,
            comparison_dataset_split=self.comparison_dataset_split.value,
            run_id=self.run_id,
            master_seed=self.master_seed,
            parent_pid=os.getpid(),
            parent_process_start_ticks=process_creation_identity(os.getpid()),
        )

    def _bootstrap_axis(
        self, points: Sequence[PointInput]
    ) -> tuple[ExperimentPoint, ...]:
        """Resolve one axis' shared artifacts before writing point requests."""

        preset = points[0].preset
        builtin_process = (
            self.axis_bootstrap is None
            and self.command_builder is None
            and self.request_builder is None
        )
        if preset in _CANONICAL_PROCESS_PRESETS and builtin_process:
            if self.master_seed is None:
                raise ValueError("canonical process runs require master_seed")
            for point in points:
                expected_seed = derive_point_seed(
                    self.master_seed,
                    preset=point.preset,
                    axis_name=point.axis_name,
                    axis_value=point.axis_value,
                )
                if point.seed != expected_seed:
                    raise ValueError(
                        f"point seed does not match master_seed: {point.point_id}"
                    )
        if self.axis_bootstrap is not None:
            values = self.axis_bootstrap(points)
            if not isinstance(values, Mapping):
                raise TypeError("axis_bootstrap must return a mapping")
            for name in (
                "canonical_context_path",
                "road_artifact_path",
                "canonical_context_fingerprint",
                "road_artifact_fingerprint",
                "trusted_root_path",
            ):
                if name in values and values[name] is not None:
                    setattr(
                        self,
                        name,
                        _absolute(values[name])
                        if name.endswith("_path")
                        else values[name],
                    )
            return tuple(points)  # type: ignore[return-value]
        # A custom command or request builder is an explicit process seam for
        # tests/in-process callers.  Preserve that seam's legacy data setup;
        # only the built-in point-worker protocol owns canonical axis setup.
        if (
            preset not in _CANONICAL_PROCESS_PRESETS
            or self.command_builder is not None
            or self.request_builder is not None
        ):
            return tuple(points)  # type: ignore[return-value]
        cache_root = self.output_dir / ".cache"
        context_path = self.canonical_context_path or (
            cache_root / preset / f"{points[0].axis_name}-{self.dataset_split.value}"
        )
        road_path = self.road_artifact_path or (cache_root / "road")
        manifest_path = cache_root / f"{points[0].axis_name}-{self.dataset_split.value}-prepare.json"
        request_path = cache_root / f"{points[0].axis_name}-{self.dataset_split.value}-prepare-request.json"
        write_json_atomic(
            request_path,
            {
                "version": 1,
                "points": [point.to_dict() for point in points],
                "base_config_path": (
                    None if self.base_config_path is None else str(self.base_config_path)
                ),
                "dataset_split": self.dataset_split.value,
                "master_seed": self.master_seed,
                "rebuild_data_pool": self.rebuild_data_pool,
                "canonical_context_path": str(context_path),
                "road_artifact_path": str(road_path),
                "trusted_root_path": str(self.trusted_root_path or self.output_dir.parent),
                "manifest_path": str(manifest_path),
                "parent_pid": os.getpid(),
                "parent_process_start_ticks": process_creation_identity(os.getpid()),
            },
        )
        stdout_path = cache_root / "axis-prepare.stdout.log"
        stderr_path = cache_root / "axis-prepare.stderr.log"
        worker_tmp = cache_root / f"tmp-{self.run_id or uuid4().hex}"
        worker_tmp.mkdir(parents=True, exist_ok=True)
        stdout_handle: Any = None
        stderr_handle: Any = None
        process = None
        try:
            stdout_handle = stdout_path.open("w", encoding="utf-8")
            stderr_handle = stderr_path.open("w", encoding="utf-8")
            kwargs: dict[str, Any] = {
                "cwd": self.cwd,
                "stdout": stdout_handle,
                "stderr": stderr_handle,
                "text": True,
                "env": {
                    **os.environ,
                    "TMPDIR": str(worker_tmp),
                    "TMP": str(worker_tmp),
                    "TEMP": str(worker_tmp),
                },
            }
            if os.name == "nt":
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            else:
                kwargs["start_new_session"] = True
            with _defer_sigint():
                try:
                    process = self.popen_factory(
                        [sys.executable, "-m", "experiments.axis_prepare_worker", "--request", str(request_path)],
                        **kwargs,
                    )
                except TypeError as first_error:
                    try:
                        process = self.popen_factory(
                            [sys.executable, "-m", "experiments.axis_prepare_worker", "--request", str(request_path)]
                        )
                    except TypeError:
                        raise first_error
            return_code = process.wait()
            if return_code != 0:
                raise RuntimeError(f"axis prepare worker exited with code {return_code}")
        except BaseException:
            if process is not None:
                self._signal_process_group(process, terminate=True)
                try:
                    process.wait(timeout=max(0.1, self.interrupt_grace_s))
                except (BaseException):
                    try:
                        self._signal_process_group(process, terminate=False)
                    except BaseException:
                        pass
            raise
        finally:
            if stdout_handle is not None:
                stdout_handle.close()
            if stderr_handle is not None:
                stderr_handle.close()
            shutil.rmtree(worker_tmp, ignore_errors=True)
        manifest = read_json(manifest_path)
        if (
            manifest.get("version") != 1
            or manifest.get("status") != "success"
            or manifest.get("preset") != points[0].preset
            or manifest.get("axis_name") != points[0].axis_name
            or manifest.get("dataset_split") != self.dataset_split.value
            or manifest.get("master_seed") != self.master_seed
        ):
            raise ValueError("axis prepare manifest does not match the requested axis")
        validate_axis_report(points, manifest)
        if any(isinstance(point, ExperimentPointSpec) for point in points):
            resolved_payload = manifest.get("resolved_points")
            if not isinstance(resolved_payload, list):
                raise ValueError(
                    "formal axis prepare manifest has no resolved points"
                )
            resolved_points = tuple(
                _point_from_mapping(value) for value in resolved_payload
            )
            if tuple(point.point_id for point in resolved_points) != tuple(
                point.point_id for point in points
            ):
                raise ValueError(
                    "formal axis prepare resolved points do not match request"
                )
        else:
            resolved_points = tuple(points)  # type: ignore[assignment]
        for name in (
            "canonical_context_path",
            "road_artifact_path",
            "canonical_context_fingerprint",
            "road_artifact_fingerprint",
        ):
            if not isinstance(manifest.get(name), str) or not manifest[name]:
                raise ValueError(f"axis prepare manifest has no {name}")
        self.canonical_context_path = _absolute(manifest["canonical_context_path"])
        self.road_artifact_path = _absolute(manifest["road_artifact_path"])
        self.canonical_context_fingerprint = manifest["canonical_context_fingerprint"]
        self.road_artifact_fingerprint = manifest["road_artifact_fingerprint"]
        return resolved_points

    def _build_request(self, point: ExperimentPoint, output_dir: Path) -> PointWorkerRequest:
        builder = self.request_builder
        request = (
            self._default_request(point, output_dir)
            if builder is None
            else builder(point, output_dir)
        )
        if not isinstance(request, PointWorkerRequest):
            raise TypeError("request_builder must return PointWorkerRequest")
        # Explicit parent-owned inputs cannot be replaced by a request builder
        # (including an injected test builder).  By this point ``run`` has
        # already snapshotted them under the trusted output tree, so the
        # request can never self-authorize an external path.
        if self.base_config_path is not None:
            request = replace(
                request,
                base_config_path=str(self.base_config_path),
            )
        if self.checkpoint_path is not None:
            request = replace(
                request,
                checkpoint_path=str(self.checkpoint_path),
            )
        return request

    def _build_command(
        self,
        point: ExperimentPoint,
        request_path: Path,
        output_dir: Path,
    ) -> tuple[str, ...]:
        builder = self.command_builder
        if builder is None:
            return (
                sys.executable,
                "-m",
                "experiments.point_worker",
                "--request",
                str(request_path),
            )
        try:
            signature = inspect.signature(builder)
            positional = [
                parameter
                for parameter in signature.parameters.values()
                if parameter.kind
                in {
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                }
            ]
            has_varargs = any(
                parameter.kind is inspect.Parameter.VAR_POSITIONAL
                for parameter in signature.parameters.values()
            )
        except (TypeError, ValueError):
            positional = []
            has_varargs = True
        if has_varargs or len(positional) >= 3:
            command = builder(point, request_path, output_dir)
        elif len(positional) == 2:
            command = builder(request_path, output_dir)  # type: ignore[misc]
        else:
            command = builder(request_path)  # type: ignore[misc]
        return tuple(str(item) for item in command)

    def _spawn(
        self,
        point: ExperimentPoint,
        point_dir: Path,
    ) -> tuple[Any, Any, Any, Path, PointWorkerRequest]:
        point_dir.mkdir(parents=True, exist_ok=True)
        _reclaim_owner_lock(point_dir / ".point-owner.lock")
        request = self._build_request(point, point_dir)
        request_path = point_dir / "request.json"
        write_point_worker_request(request_path, request)
        stdout_handle: Any = None
        stderr_handle: Any = None
        try:
            stdout_handle = (point_dir / "stdout.log").open("w", encoding="utf-8")
            stderr_handle = (point_dir / "stderr.log").open("w", encoding="utf-8")
            # Build the command inside the same cleanup scope as Popen.  A
            # custom command builder is user code and can fail before Popen
            # gets a chance to own either stream.
            command = self._build_command(point, request_path, point_dir)
            try:
                process_kwargs: dict[str, Any] = {
                    "cwd": self.cwd,
                    "stdout": stdout_handle,
                    "stderr": stderr_handle,
                    "text": True,
                }
                if os.name == "nt":
                    process_kwargs["creationflags"] = getattr(
                        subprocess, "CREATE_NEW_PROCESS_GROUP", 0
                    )
                else:
                    process_kwargs["start_new_session"] = True
                process = self.popen_factory(
                    list(command),
                    **process_kwargs,
                )
            except TypeError as first_error:
                # Tiny injected fakes often model only ``Popen(command)``;
                # production subprocesses still receive isolated log handles.
                try:
                    process = self.popen_factory(list(command))
                except TypeError:
                    raise first_error
        except BaseException:
            for handle in (stdout_handle, stderr_handle):
                if handle is not None:
                    try:
                        handle.close()
                    except BaseException:
                        pass
            raise
        return process, stdout_handle, stderr_handle, request_path, request

    def _record_snapshot(
        self,
        point: ExperimentPoint,
        point_dir: Path,
        *,
        pid: int | None,
        state: str,
        returncode: int | None,
        started_at_epoch_s: float,
        started_at_monotonic_s: float,
        progress: Mapping[str, Any] | None = None,
        error: str | None = None,
        traceback: str | None = None,
    ) -> dict[str, Any]:
        elapsed = max(0.0, float(self.clock()) - started_at_monotonic_s)
        record = {
            "point_id": point.point_id,
            "point": point.to_dict(),
            "axis_name": point.axis_name,
            "axis_value": point.axis_value,
            "output_dir": str(point_dir),
            "pid": pid,
            "state": state,
            "returncode": returncode,
            "started_at_epoch_s": started_at_epoch_s,
            "elapsed_s": elapsed,
            "progress": dict(progress or {}),
            "error": error,
            "traceback": traceback,
            "total_algorithms": len(self.methods),
        }
        self.point_records[point.point_id] = record
        return record

    def _write_split_status(
        self,
        *,
        points: Sequence[ExperimentPoint],
        state: str,
        failures: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        records = {
            point_id: dict(record)
            for point_id, record in self.point_records.items()
        }
        # Do not expose a process object or any non-JSON value in the status
        # document; progress snapshots are already primitive protocol data.
        write_json_atomic(
            self.output_dir / "split_status.json",
            {
                "version": 1,
                "state": state,
                "preset": points[0].preset if points else None,
                "axis_name": points[0].axis_name if points else None,
                "requested_max_workers": self.requested_max_workers,
                "effective_max_workers": self.max_workers,
                "input_descriptors": {
                    name: str(path)
                    for name, path in self._missing_input_descriptors.items()
                },
                "points": records,
                "failures": [dict(failure) for failure in failures],
                "updated_at_epoch_s": float(time()),
            },
        )

    @staticmethod
    def _failure_result(
        method: str,
        reason: str,
    ) -> AggregatedAlgorithmResult:
        return aggregate_algorithm_result(
            AlgorithmResult(
                method=method,
                status="unavailable",
                reason=reason,
            )
        )

    def _read_point_result(
        self,
        point: ExperimentPoint,
        point_dir: Path,
        *,
        expected_run_id: str | None,
    ) -> tuple[PointSummary | None, str | None, str | None]:
        result_path = point_dir / "result.json"
        try:
            payload = read_json(result_path)
        except (FileNotFoundError, OSError, TypeError, ValueError) as error:
            return None, f"point result is unavailable: {error}", None
        if payload.get("version") != RESULT_PROTOCOL_VERSION:
            return None, "point result protocol version is unsupported", None
        if payload.get("status") != "success":
            return None, "point result does not have success status", None
        if payload.get("point_id") != point.point_id:
            return None, "point result ID does not match request", None
        if expected_run_id is not None and payload.get("run_id") != expected_run_id:
            return None, "point result run ID does not match request", None
        raw_payload = payload.get("algorithms")
        compact_payload = payload.get("metrics")
        raw = raw_payload if isinstance(raw_payload, Mapping) else {}
        compact = compact_payload if isinstance(compact_payload, Mapping) else {}
        normalized: dict[str, AggregatedAlgorithmResult] = {}
        try:
            if set(raw) | set(compact) != set(self.methods):
                raise ValueError("point result algorithms do not match request")
            if raw and set(raw) != set(self.methods):
                raise ValueError("point result raw algorithms do not match request")
            if compact and set(compact) != set(self.methods):
                raise ValueError("point result metric algorithms do not match request")
            for method in self.methods:
                if method in raw:
                    method_payload = raw[method]
                    if not isinstance(method_payload, Mapping):
                        raise TypeError(f"point result method {method!r} is not an object")
                    normalized[method] = aggregate_algorithm_result(
                        AlgorithmResult.from_payload(method, method_payload)
                    )
                else:
                    method_payload = compact[method]
                    if not isinstance(method_payload, Mapping):
                        raise TypeError(f"point result metric {method!r} is not an object")
                    normalized[method] = AggregatedAlgorithmResult.from_payload(
                        method, method_payload
                    )
        except (TypeError, ValueError, KeyError) as error:
            return None, f"point result metrics are invalid: {error}", None
        return PointSummary(point=point, algorithms=normalized), None, None

    def _finish_process(
        self,
        point: ExperimentPoint,
        entry: dict[str, Any],
    ) -> tuple[PointSummary | None, dict[str, Any] | None]:
        process = entry["process"]
        returncode = process.poll()
        if returncode is None:
            return None, None
        entry["returncode"] = returncode
        point_dir = entry["output_dir"]
        progress = _read_progress(point_dir / "progress.json")
        summary, error, traceback = self._read_point_result(
            point,
            point_dir,
            expected_run_id=entry.get("run_id"),
        )
        if returncode == 0 and summary is not None and error is None:
            record = self._record_snapshot(
                point,
                point_dir,
                pid=entry["pid"],
                state="succeeded",
                returncode=returncode,
                started_at_epoch_s=entry["started_at_epoch_s"],
                started_at_monotonic_s=entry["started_at_monotonic_s"],
                progress=progress,
            )
            entry["record"] = record
            return summary, None
        error_payload: Mapping[str, Any] = {}
        try:
            loaded_error = read_json(point_dir / "error.json")
            if isinstance(loaded_error, Mapping):
                error_payload = loaded_error
        except (FileNotFoundError, OSError, TypeError, ValueError):
            pass
        message = str(
            error_payload.get("error")
            or error_payload.get("message")
            or error
            or f"point process exited with code {returncode}"
        )
        trace = error_payload.get("traceback") or traceback or message
        record = self._record_snapshot(
            point,
            point_dir,
            pid=entry["pid"],
            state="failed",
            returncode=returncode,
            started_at_epoch_s=entry["started_at_epoch_s"],
            started_at_monotonic_s=entry["started_at_monotonic_s"],
            progress=progress,
            error=message,
            traceback=str(trace),
        )
        entry["record"] = record
        return None, _point_failure(
            point=point,
            output_dir=point_dir,
            pid=entry["pid"],
            returncode=returncode,
            error=message,
            traceback=str(trace),
        )

    def _update_running_records(
        self,
        points_by_id: Mapping[str, ExperimentPoint],
        running: Mapping[str, dict[str, Any]],
    ) -> None:
        for point_id, entry in running.items():
            point = points_by_id[point_id]
            progress = _read_progress(entry["output_dir"] / "progress.json")
            state = str(progress.get("state", entry.get("state", "starting")))
            self._record_snapshot(
                point,
                entry["output_dir"],
                pid=entry["pid"],
                state=state,
                returncode=None,
                started_at_epoch_s=entry["started_at_epoch_s"],
                started_at_monotonic_s=entry["started_at_monotonic_s"],
                progress=progress,
            )

    def _interrupt_children(
        self,
        points_by_id: Mapping[str, ExperimentPoint],
        running: Mapping[str, dict[str, Any]],
    ) -> None:
        processes = tuple(running.values())
        for entry in processes:
            process = entry["process"]
            try:
                self._signal_process_group(process, terminate=True)
            except BaseException:
                pass
        deadline = float(self.clock()) + self.interrupt_grace_s
        iterations = 0
        while processes and iterations < 64:
            alive = []
            for entry in processes:
                try:
                    if entry["process"].poll() is None:
                        alive.append(entry)
                except BaseException:
                    continue
            if not alive:
                break
            try:
                expired = float(self.clock()) >= deadline
            except BaseException:
                expired = True
            if expired:
                processes = tuple(alive)
                break
            try:
                remaining = max(0.0, deadline - float(self.clock()))
            except BaseException:
                remaining = 0.0
            try:
                self.sleep_fn(min(self.poll_interval_s or 0.01, remaining))
            except BaseException:
                # A second Ctrl+C must not bypass the terminate/kill cleanup
                # sequence.  Force the bounded path to kill below.
                processes = tuple(alive)
                break
            processes = tuple(alive)
            iterations += 1
        for entry in processes:
            process = entry["process"]
            try:
                if process.poll() is None:
                    self._signal_process_group(process, terminate=False)
            except BaseException:
                pass
        for entry in running.values():
            process = entry["process"]
            try:
                process.wait()
            except BaseException:
                pass
            point = points_by_id[entry["point_id"]]
            point_dir = entry["output_dir"]
            progress = _read_progress(point_dir / "progress.json")
            try:
                self._record_snapshot(
                    point,
                    point_dir,
                    pid=entry["pid"],
                    state="interrupted",
                    returncode=getattr(process, "returncode", None),
                    started_at_epoch_s=entry["started_at_epoch_s"],
                    started_at_monotonic_s=entry["started_at_monotonic_s"],
                    progress=progress,
                    error="interrupted by user",
                    traceback="interrupted by user",
                )
            except BaseException:
                pass
            try:
                _reclaim_owner_lock(point_dir / ".point-owner.lock", assume_dead=True)
            except BaseException:
                pass
        slot_dir = self.flta_slot_dir or (self.output_dir / ".cache" / "flta-slots")
        try:
            FltaSlotPool(slot_dir, max_workers=self.flta_max_workers).reclaim_stale()
        except BaseException:
            pass

    @staticmethod
    def _signal_process_group(process: Any, *, terminate: bool) -> None:
        """Stop a child session/process group with a portable fallback."""

        pid = getattr(process, "pid", None)
        if os.name != "nt" and type(pid) is int and pid > 0:
            try:
                os.killpg(pid, signal.SIGTERM if terminate else signal.SIGKILL)
                return
            except (OSError, ProcessLookupError):
                # Injected fakes and already-reaped children do not have a
                # usable process group; use the direct process API below.
                pass
        if os.name == "nt" and terminate:
            ctrl_break = getattr(signal, "CTRL_BREAK_EVENT", None)
            if ctrl_break is not None:
                try:
                    process.send_signal(ctrl_break)
                    return
                except (AttributeError, OSError, ProcessLookupError):
                    pass
        try:
            (process.terminate if terminate else process.kill)()
        except (AttributeError, OSError, ProcessLookupError):
            pass

    def _write_outputs(
        self,
        result: ExperimentSuiteResult,
    ) -> ExperimentSuiteResult:
        point_summaries: list[PointSummary] = []
        for point_summary in result.points:
            artifacts: dict[str, Mapping[str, str]] = {}
            point_dir = self.output_dir / point_summary.point.point_id
            for method, metrics in point_summary.algorithms.items():
                artifacts[method] = write_algorithm_artifacts(
                    metrics,
                    point_dir / method,
                    seed=point_summary.point.seed,
                    master_seed=self.master_seed,
                    include_platform_plots=(
                        result.axis_name == DEFAULT_COMPARISON_AXIS
                    ),
                    profit_interval_s=(
                        60
                        if result.preset == "formal_cd"
                        and result.axis_name == DEFAULT_COMPARISON_AXIS
                        else None
                    ),
                )
            point_summaries.append(
                PointSummary(
                    point=point_summary.point,
                    algorithms=point_summary.algorithms,
                    artifacts=artifacts,
                )
            )
        written = ExperimentSuiteResult(
            preset=result.preset,
            axis_name=result.axis_name,
            methods=result.methods,
            points=tuple(point_summaries),
            output_dir=self.output_dir,
            effective_max_workers=self.max_workers,
            master_seeds=result.master_seeds,
            raw_seed_dirs=result.raw_seed_dirs,
            failures=result.failures,
        )
        write_json_atomic(
            self.output_dir / "summary.json",
            written.to_dict(include_platform_series=False),
        )
        _write_metrics_csv_file(
            written,
            self.output_dir / "metrics.csv",
            master_seed=self.master_seed,
        )
        if self.write_plots and written.axis_name != "default":
            try:
                plot_sweep_comparison(written.points, self.output_dir, axis_name=written.axis_name)
            except (ImportError, OSError, RuntimeError, ValueError):
                # Plotting is presentation-only; point metrics remain valid.
                pass
        return written

    def run(self, points: Sequence[PointInput]) -> ExperimentSuiteResult:
        """Run one axis, retaining successful artifacts after point failures."""

        requested_points = tuple(points)
        if not requested_points:
            raise ValueError("experiment requires at least one point")
        if len({point.axis_name for point in requested_points}) != 1:
            raise ValueError("one process run may contain only one axis")
        if len({point.preset for point in requested_points}) != 1:
            raise ValueError("one process run may contain only one preset")
        builtin_process = (
            self.axis_bootstrap is None
            and self.command_builder is None
            and self.request_builder is None
        )
        if builtin_process and requested_points[0].preset in {
            "formal_cd",
            "formal_cainiao",
        }:
            profile = get_formal_data_profile(requested_points[0].preset)
            if self.dataset_split.value != profile.allowed_split.value:
                raise ValueError(
                    "formal data profiles only support "
                    f"--dataset-split {profile.allowed_split.value}"
                )
        cpu_count = os.cpu_count() or 1
        effective_workers = min(
            self.requested_max_workers,
            len(requested_points),
            cpu_count,
        )
        # Keep the requested value for diagnostics and clone construction, but
        # schedule no more than the actual point/CPU bound for this axis.
        self.max_workers = effective_workers
        self.output_dir.mkdir(parents=True, exist_ok=True)
        requested_ids = {point.point_id for point in requested_points}
        if len(requested_ids) != len(requested_points):
            raise ValueError("point IDs must be unique")
        resolved_points: tuple[ExperimentPoint, ...] = ()
        points_by_id: dict[str, ExperimentPoint] = {}
        run_lock = PointOwnerLock(self.output_dir / ".run-owner.lock")
        run_lock.acquire()
        self.run_id = uuid4().hex
        self.point_records = {}
        self.max_active_processes = []
        running: dict[str, dict[str, Any]] = {}
        failures: list[dict[str, Any]] = []
        summaries: dict[str, PointSummary] = {}
        next_index = 0
        try:
            # Formal CD setup is axis-scoped.  It runs once, before any point
            # request is materialized, so every child receives the same real
            # context/road fingerprints.
            self._snapshot_external_inputs()
            resolved_points = self._bootstrap_axis(requested_points)
            if not all(isinstance(point, ExperimentPoint) for point in resolved_points):
                raise TypeError("process orchestration requires resolved points")
            points_by_id = {point.point_id: point for point in resolved_points}
            if len(points_by_id) != len(resolved_points):
                raise ValueError("resolved point IDs must be unique")
        except BaseException:
            run_lock.release()
            raise
        try:
            for point in resolved_points:
                self._record_snapshot(
                    point,
                    self.output_dir / point.point_id,
                    pid=None,
                    state="pending",
                    returncode=None,
                    started_at_epoch_s=0.0,
                    started_at_monotonic_s=float(self.clock()),
                )
        except BaseException:
            run_lock.release()
            raise
        reporter = ProcessProgressReporter(
            enabled=self.progress_enabled,
            stream=self.progress_stream,
            description=(
                f"{resolved_points[0].preset}/{resolved_points[0].axis_name}"
            ),
            min_interval_s=self.progress_min_interval_s,
            clock=self.clock,
        )
        try:
            reporter.__enter__()
        except BaseException:
            run_lock.release()
            raise
        cleanup_previous_sigint: Any = None
        try:
            self._write_split_status(points=resolved_points, state="starting")
            while next_index < len(resolved_points) or running:
                while (
                    next_index < len(resolved_points)
                    and len(running) < self.max_workers
                ):
                    point = resolved_points[next_index]
                    next_index += 1
                    point_dir = self.output_dir / point.point_id
                    started_epoch = float(time())
                    started_mono = float(self.clock())
                    try:
                        with _defer_sigint():
                            process, stdout_handle, stderr_handle, _request_path, request = self._spawn(
                                point, point_dir
                            )
                            entry = {
                                "point_id": point.point_id,
                                "point": point,
                                "output_dir": point_dir,
                                "process": process,
                                "stdout_handle": stdout_handle,
                                "stderr_handle": stderr_handle,
                                "pid": getattr(process, "pid", None),
                                "state": "starting",
                                "returncode": None,
                                "started_at_epoch_s": started_epoch,
                                "started_at_monotonic_s": started_mono,
                                "run_id": request.run_id,
                            }
                            running[point.point_id] = entry
                    except Exception as error:  # noqa: BLE001 - point failure is isolated
                        message = f"could not start point process: {error}"
                        failure = _point_failure(
                            point=point,
                            output_dir=point_dir,
                            pid=None,
                            returncode=None,
                            error=message,
                        )
                        failures.append(failure)
                        self._record_snapshot(
                            point,
                            point_dir,
                            pid=None,
                            state="failed",
                            returncode=None,
                            started_at_epoch_s=started_epoch,
                            started_at_monotonic_s=started_mono,
                            error=message,
                        )
                        continue
                    self._record_snapshot(
                        point,
                        point_dir,
                        pid=entry["pid"],
                        state="starting",
                        returncode=None,
                        started_at_epoch_s=started_epoch,
                        started_at_monotonic_s=started_mono,
                    )
                self.max_active_processes.append(len(running))
                self._update_running_records(points_by_id, running)
                reporter.update(self.point_records)
                finished: list[str] = []
                for point_id, entry in tuple(running.items()):
                    summary, failure = self._finish_process(
                        points_by_id[point_id], entry
                    )
                    if entry.get("returncode") is None:
                        continue
                    finished.append(point_id)
                    if summary is not None:
                        summaries[point_id] = summary
                    if failure is not None:
                        failures.append(failure)
                    entry["stdout_handle"].close()
                    entry["stderr_handle"].close()
                for point_id in finished:
                    running.pop(point_id, None)
                state = "failed" if failures else "running"
                self._write_split_status(
                    points=resolved_points,
                    state=state,
                    failures=failures,
                )
                if running and not finished:
                    self.sleep_fn(self.poll_interval_s)
            final_state = "failed" if failures else "succeeded"
            self._write_split_status(
                points=resolved_points,
                state=final_state,
                failures=failures,
            )
        except BaseException as error:
            try:
                cleanup_previous_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
            except (ValueError, OSError):
                cleanup_previous_sigint = None
            try:
                try:
                    self._interrupt_children(points_by_id, running)
                except BaseException:
                    pass
                try:
                    self._write_split_status(
                        points=resolved_points,
                        state=("interrupted" if isinstance(error, KeyboardInterrupt) else "failed"),
                        failures=failures,
                    )
                except BaseException:
                    pass
            finally:
                run_lock.release()
            raise
        finally:
            for entry in running.values():
                for handle_name in ("stdout_handle", "stderr_handle"):
                    try:
                        entry[handle_name].close()
                    except BaseException:
                        pass
            try:
                reporter.__exit__(None, None, None)
            except BaseException:
                # Rendering must never prevent the run lock from being
                # released or mask a scheduler/worker failure.
                pass
            if cleanup_previous_sigint is not None:
                try:
                    signal.signal(signal.SIGINT, cleanup_previous_sigint)
                except (ValueError, OSError):
                    pass

        try:
            return self._finalize_process_result(
                resolved_points,
                summaries,
                failures,
            )
        finally:
            run_lock.release()

    def _finalize_process_result(
        self,
        resolved_points: Sequence[ExperimentPoint],
        summaries: Mapping[str, PointSummary],
        failures: Sequence[Mapping[str, Any]],
    ) -> ExperimentSuiteResult:
        ordered_summaries: list[PointSummary] = []
        failure_by_id = {failure["point_id"]: failure for failure in failures}
        for point in resolved_points:
            summary = summaries.get(point.point_id)
            if summary is None:
                reason = str(
                    failure_by_id.get(point.point_id, {}).get(
                        "error", "point process did not produce a result"
                    )
                )
                summary = PointSummary(
                    point=point,
                    algorithms={
                        method: self._failure_result(method, reason)
                        for method in self.methods
                    },
                )
            ordered_summaries.append(summary)
        result = ExperimentSuiteResult(
            preset=resolved_points[0].preset,
            axis_name=resolved_points[0].axis_name,
            methods=self.methods,
            points=tuple(ordered_summaries),
            output_dir=self.output_dir,
            effective_max_workers=self.max_workers,
            master_seeds=(() if self.master_seed is None else (self.master_seed,)),
            failures=tuple(dict(failure) for failure in failures),
        )
        return self._write_outputs(result)

    def run_all(
        self,
        points_by_axis: Mapping[str, Sequence[PointInput]] | None = None,
        *,
        preset: str = "small",
        master_seed: int | None = None,
        axes: Sequence[str] | None = None,
    ) -> dict[str, ExperimentSuiteResult]:
        """Run axes in order, waiting for every point before the next axis."""

        resolved_master_seed = (
            self.master_seed if master_seed is None else master_seed
        )
        if points_by_axis is None:
            if resolved_master_seed is None:
                raise ValueError(
                    "run_all requires master_seed when points are not provided"
                )
            selected_axes = tuple(axes or experiments_for_preset(preset))
            points_by_axis = {
                axis: build_sweep_points(
                    preset=preset,
                    axis=axis,
                    master_seed=resolved_master_seed,
                )
                for axis in selected_axes
            }
        results: dict[str, ExperimentSuiteResult] = {}
        for axis, points in points_by_axis.items():
            child = self._for_axis(axis, master_seed=resolved_master_seed)
            results[axis] = child.run(tuple(points))
        return results

    def _for_axis(self, axis: str, *, master_seed: int | None = None) -> ProcessOrchestrator:
        """Clone scheduling settings while isolating each axis output tree."""

        return ProcessOrchestrator(
            output_dir=self.output_dir / axis,
            methods=self.methods,
            max_workers=self.requested_max_workers,
            flta_max_workers=self.flta_max_workers,
            rebuild_data_pool=self.rebuild_data_pool,
            base_config_path=self.base_config_path,
            checkpoint_path=self.checkpoint_path,
            dataset_split=self.dataset_split,
            canonical_context_path=self.canonical_context_path,
            road_artifact_path=self.road_artifact_path,
            trusted_root_path=self.trusted_root_path,
            flta_slot_dir=self.flta_slot_dir,
            canonical_context_fingerprint=self.canonical_context_fingerprint,
            road_artifact_fingerprint=self.road_artifact_fingerprint,
            comparison_dataset_split=self.comparison_dataset_split,
            request_builder=self.request_builder,
            command_builder=self.command_builder,
            popen_factory=self.popen_factory,
            cwd=self.cwd,
            poll_interval_s=self.poll_interval_s,
            interrupt_grace_s=self.interrupt_grace_s,
            progress_enabled=self.progress_enabled,
            progress_stream=self.progress_stream,
            progress_min_interval_s=self.progress_min_interval_s,
            clock=self.clock,
            sleep_fn=self.sleep_fn,
            write_plots=self.write_plots,
            master_seed=self.master_seed if master_seed is None else master_seed,
            axis_bootstrap=self.axis_bootstrap,
        )


def run_process_sweep(
    points: Sequence[PointInput],
    **kwargs: Any,
) -> ExperimentSuiteResult:
    """Convenience entry point for one process-backed sweep axis."""

    return ProcessOrchestrator(**kwargs).run(points)


def run_process_all(
    points_by_axis: Mapping[str, Sequence[PointInput]],
    **kwargs: Any,
) -> dict[str, ExperimentSuiteResult]:
    """Convenience entry point that preserves mapping insertion order."""

    return ProcessOrchestrator(**kwargs).run_all(points_by_axis)


__all__ = (
    "ProcessOrchestrator",
    "run_process_all",
    "run_process_sweep",
)
