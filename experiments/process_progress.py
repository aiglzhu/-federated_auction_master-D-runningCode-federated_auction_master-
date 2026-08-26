"""Atomic, JSON-only progress files used by point worker processes.

The parent process deliberately communicates with point workers through files.
Every point owns its own directory, so a worker never needs to send a
non-pickleable environment object over an IPC boundary.  ``write_json_atomic``
publishes a complete document by replacing a sibling temporary file; readers
therefore see either the previous document or the new document, never a
partially written one.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import monotonic, time
from time import sleep as _sleep
from typing import Any
from uuid import uuid4

PROGRESS_PROTOCOL_VERSION = 1


def _json_value(value: object, *, path: str = "payload") -> object:
    """Validate and copy values accepted by the process-file protocol."""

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
                raise TypeError(f"{path} object keys must be non-empty strings")
            copied[key] = _json_value(item, path=f"{path}.{key}")
        return copied
    if type(value) in {list, tuple}:
        return [
            _json_value(item, path=f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    raise TypeError(f"{path} contains a non-JSON value of type {type(value).__name__}")


def _validate_file_path(path: Path) -> Path:
    candidate = Path(path)
    if not candidate.name:
        raise ValueError("JSON file path must name a file")
    if "\x00" in str(candidate):
        raise ValueError("JSON file path cannot contain NUL")
    return candidate


def _reject_symlink_components(name: str, path: Path) -> None:
    current = path
    while True:
        if current.is_symlink():
            raise ValueError(f"{name} must not contain a symlink: {path}")
        parent = current.parent
        if current == parent:
            return
        current = parent


def write_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Atomically publish one JSON object and return its destination path."""

    destination = _validate_file_path(Path(path))
    if not isinstance(payload, Mapping):
        raise TypeError("atomic JSON payload must be a mapping")
    copied = _json_value(payload)
    if not isinstance(copied, dict):  # pragma: no cover - guarded above
        raise TypeError("atomic JSON payload must be a mapping")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            json.dump(
                copied,
                handle,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
        temporary_name = None
    finally:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass
    return destination


def read_json(path: str | Path) -> dict[str, Any]:
    """Read one process JSON document and reject malformed/non-object data."""

    source = _validate_file_path(Path(path))

    def reject_constant(value: str) -> None:
        raise ValueError(f"JSON contains a non-finite number: {value}")

    def reject_duplicate_keys(
        pairs: list[tuple[str, object]],
    ) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON field: {key}")
            result[key] = value
        return result

    with source.open("r", encoding="utf-8") as handle:
        value = json.load(
            handle,
            parse_constant=reject_constant,
            object_pairs_hook=reject_duplicate_keys,
        )
    if not isinstance(value, dict):
        raise TypeError("process JSON document must contain an object")
    copied = _json_value(value)
    if not isinstance(copied, dict):  # pragma: no cover - guarded above
        raise TypeError("process JSON document must contain an object")
    return copied


def append_event(path: str | Path, event: Mapping[str, Any]) -> Path:
    """Append one complete JSON Lines event after flushing it to disk."""

    destination = _validate_file_path(Path(path))
    if not isinstance(event, Mapping):
        raise TypeError("event payload must be a mapping")
    copied = _json_value(event)
    if not isinstance(copied, dict):  # pragma: no cover - guarded above
        raise TypeError("event payload must be a mapping")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as handle:
        json.dump(
            copied,
            handle,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    return destination


def write_progress(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Compatibility spelling for publishing a progress snapshot."""

    return write_json_atomic(path, payload)


def read_progress(path: str | Path) -> dict[str, Any]:
    """Compatibility spelling for reading a progress snapshot."""

    return read_json(path)


def append_progress_event(path: str | Path, event: Mapping[str, Any]) -> Path:
    """Compatibility spelling for appending one lifecycle event."""

    return append_event(path, event)


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class PointAlreadyOwnedError(RuntimeError):
    """Raised when another live process owns a point output directory."""


def _process_start_ticks(pid: int) -> int | None:
    """Return Linux process-start ticks when available for PID-reuse safety."""

    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _FileTime(ctypes.Structure):
                _fields_ = [("low", wintypes.DWORD), ("high", wintypes.DWORD)]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            handle = kernel32.OpenProcess(0x1000, False, pid)
            if not handle:
                return None
            creation = _FileTime()
            exit_time = _FileTime()
            kernel_time = _FileTime()
            user_time = _FileTime()
            try:
                if not kernel32.GetProcessTimes(
                    handle,
                    ctypes.byref(creation),
                    ctypes.byref(exit_time),
                    ctypes.byref(kernel_time),
                    ctypes.byref(user_time),
                ):
                    return None
                return (int(creation.high) << 32) | int(creation.low)
            finally:
                kernel32.CloseHandle(handle)
        except (AttributeError, OSError, TypeError, ValueError):
            return None
    try:
        fields = (Path(f"/proc/{pid}/stat").read_text(encoding="ascii")).split(
            " ", 2
        )
        # The command name may contain spaces.  The suffix starts at field 3;
        # field 22 therefore has offset 19 in the remaining fields.
        suffix = fields[2].rsplit(") ", 1)[-1].split()
        return int(suffix[19])
    except (FileNotFoundError, OSError, ValueError, IndexError):
        return None


def process_creation_identity(pid: int) -> int | None:
    """Return a PID creation identity suitable for parent/owner checks."""

    return _process_start_ticks(pid)


def _owner_is_alive(owner: Mapping[str, Any]) -> bool:
    pid = owner.get("pid")
    if type(pid) is not int or pid <= 0:
        return True
    expected_start = owner.get("process_start_ticks")
    if type(expected_start) is int:
        actual_start = _process_start_ticks(pid)
        if actual_start is not None:
            return actual_start == expected_start
    if os.name == "nt" and expected_start is None:
        # Without a Windows creation identity, PID reuse cannot be ruled out.
        # Keep the claim occupied until its owner explicitly releases it.
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # An inaccessible process cannot safely be declared stale.
        return True
    except OSError:
        return True
    return True


def _read_owner_lock(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(value, dict):
        return None
    return value


class PointOwnerLock:
    """Cross-process owner lock with conservative stale-lock recovery.

    Acquisition uses ``O_EXCL`` and stale recovery first renames the old lock
    to a unique sibling.  A release only removes the exact token it created,
    so a late owner cannot delete a newer owner's lock.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = _validate_file_path(Path(path))
        self._token: str | None = None

    def acquire(self) -> PointOwnerLock:
        if self._token is not None:
            raise RuntimeError("point owner lock is already acquired")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_symlink():
            raise ValueError(f"point owner lock must not be a symlink: {self.path}")
        token = uuid4().hex
        owner = {
            "pid": os.getpid(),
            "process_start_ticks": _process_start_ticks(os.getpid()),
            "started_at_epoch_s": float(time()),
            "token": token,
        }
        encoded = json.dumps(
            owner,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        while True:
            try:
                descriptor = os.open(
                    self.path,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    0o600,
                )
            except FileExistsError:
                current = _read_owner_lock(self.path)
                if current is None or _owner_is_alive(current):
                    raise PointAlreadyOwnedError(
                        f"point output is already owned: {self.path}"
                    )
                stale_path = self.path.with_name(
                    f".{self.path.name}.stale-{uuid4().hex}"
                )
                try:
                    os.rename(self.path, stale_path)
                except (FileNotFoundError, FileExistsError):
                    # Another contender won the stale-recovery race.
                    continue
                try:
                    stale_path.unlink()
                except FileNotFoundError:
                    pass
                continue
            try:
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(encoded)
                    handle.flush()
                    os.fsync(handle.fileno())
            except BaseException:
                try:
                    self.path.unlink()
                except FileNotFoundError:
                    pass
                raise
            self._token = token
            return self

    def release(self) -> None:
        token = self._token
        self._token = None
        if token is None:
            return
        if self.path.is_symlink():
            return
        current = _read_owner_lock(self.path)
        if current is None or current.get("token") != token:
            return
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass

    def __enter__(self) -> PointOwnerLock:
        return self.acquire()

    def __exit__(self, *_args: object) -> None:
        self.release()


class FltaSlotLease:
    """A token-bound lease on one file-backed FLTA concurrency slot."""

    __slots__ = ("index", "path", "pool", "token")

    def __init__(
        self,
        pool: FltaSlotPool,
        path: Path,
        index: int,
        token: str,
    ) -> None:
        self.pool = pool
        self.path = path
        self.index = index
        self.token = token

    def release(self) -> None:
        """Release only the exact claim made by this lease."""

        self.pool._release(self)

    def __enter__(self) -> FltaSlotLease:
        return self

    def __exit__(self, *_args: object) -> None:
        self.release()


class FltaSlotPool:
    """Portable, crash-recoverable file-backed FLTA slot pool.

    A slot is represented by an atomically-created ``slot-N`` file.  Claims
    contain PID/start metadata and a random token.  A claim is reclaimed only
    when the recorded owner is confirmed dead; malformed claims remain
    occupied so a filesystem race cannot turn into concurrent checkpoint
    loading.
    """

    def __init__(
        self,
        slot_dir: str | Path,
        *,
        max_workers: int,
        poll_interval_s: float = 0.05,
        clock: Any = monotonic,
        sleep_fn: Any = _sleep,
    ) -> None:
        self.slot_dir = _validate_file_path(Path(slot_dir))
        if type(max_workers) is not int or max_workers <= 0:
            raise ValueError("max_workers must be a positive integer")
        if not math.isfinite(float(poll_interval_s)) or poll_interval_s <= 0:
            raise ValueError("poll_interval_s must be finite and positive")
        if not callable(clock) or not callable(sleep_fn):
            raise TypeError("clock and sleep_fn must be callable")
        self.max_workers = max_workers
        self.poll_interval_s = float(poll_interval_s)
        self.clock = clock
        self.sleep_fn = sleep_fn

    def _slot_path(self, index: int) -> Path:
        return self.slot_dir / f"slot-{index}"

    def _prepare_directory(self) -> None:
        _reject_symlink_components("flta slot directory", self.slot_dir)
        if self.slot_dir.exists() and not self.slot_dir.is_dir():
            raise ValueError(
                f"flta slot directory must be a regular directory: {self.slot_dir}"
            )
        self.slot_dir.mkdir(parents=True, exist_ok=True)
        if self.slot_dir.is_symlink():
            raise ValueError(
                f"flta slot directory must not be a symlink: {self.slot_dir}"
            )

    @staticmethod
    def _owner_payload(token: str) -> dict[str, object]:
        return {
            "version": PROGRESS_PROTOCOL_VERSION,
            "pid": os.getpid(),
            "process_start_ticks": _process_start_ticks(os.getpid()),
            "acquired_at_epoch_s": float(time()),
            "token": token,
        }

    def _try_claim(self, index: int) -> FltaSlotLease | None:
        path = self._slot_path(index)
        if path.is_symlink():
            raise ValueError(f"flta slot must not be a symlink: {path}")
        token = uuid4().hex
        payload = json.dumps(
            self._owner_payload(token),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        try:
            descriptor = os.open(
                path,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o600,
            )
        except FileExistsError:
            self._try_reclaim(path)
            return None
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            raise
        return FltaSlotLease(self, path, index, token)

    @staticmethod
    def _try_reclaim(path: Path) -> bool:
        """Rename and remove a confirmed-dead claim without clobbering races."""

        owner = _read_owner_lock(path)
        if owner is None or _owner_is_alive(owner):
            return False
        stale_path = path.with_name(f".{path.name}.stale-{uuid4().hex}")
        try:
            os.rename(path, stale_path)
        except (FileNotFoundError, FileExistsError):
            return False
        try:
            stale_path.unlink()
        except FileNotFoundError:
            pass
        return True

    def reclaim_stale(self) -> int:
        """Reclaim dead claims and return the number of removed slot files."""

        self._prepare_directory()
        reclaimed = 0
        for index in range(self.max_workers):
            if self._try_reclaim(self._slot_path(index)):
                reclaimed += 1
        return reclaimed

    def acquire(
        self,
        *,
        timeout_s: float | None = None,
        on_wait: Any = None,
    ) -> FltaSlotLease:
        """Wait until one slot can be claimed, optionally reporting wait time."""

        if timeout_s is not None and (
            not math.isfinite(float(timeout_s)) or timeout_s < 0
        ):
            raise ValueError("timeout_s must be finite and non-negative or None")
        if on_wait is not None and not callable(on_wait):
            raise TypeError("on_wait must be callable or None")
        self._prepare_directory()
        started = float(self.clock())
        while True:
            for index in range(self.max_workers):
                lease = self._try_claim(index)
                if lease is not None:
                    return lease
            waited_s = max(0.0, float(self.clock()) - started)
            if timeout_s is not None and waited_s >= float(timeout_s):
                raise TimeoutError(
                    f"no FLTA slot became available within {float(timeout_s):.3f}s"
                )
            if on_wait is not None:
                on_wait(waited_s)
            delay = self.poll_interval_s
            if timeout_s is not None:
                delay = min(delay, max(0.0, float(timeout_s) - waited_s))
            self.sleep_fn(delay)

    def _release(self, lease: FltaSlotLease) -> None:
        if lease.pool is not self or lease.path.is_symlink():
            return
        owner = _read_owner_lock(lease.path)
        if owner is None or owner.get("token") != lease.token:
            return
        try:
            lease.path.unlink()
        except FileNotFoundError:
            pass

    def active_slots(self) -> tuple[Path, ...]:
        """Return currently occupied slot paths for diagnostics/tests."""

        self._prepare_directory()
        return tuple(
            path
            for index in range(self.max_workers)
            if (path := self._slot_path(index)).exists()
        )


# The acronym spelling is convenient for callers while the title-case name
# remains the canonical public API.
FLTASlotPool = FltaSlotPool
FLTASlotLease = FltaSlotLease


class PointProgressWriter:
    """Write lifecycle and batch snapshots for one point directory."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        point_id: str | None = None,
        pid: int | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.progress_path = self.output_dir / "progress.json"
        self.events_path = self.output_dir / "events.jsonl"
        self.point_id = point_id
        self.pid = os.getpid() if pid is None else int(pid)
        self._lock = Lock()

    def _base(self) -> dict[str, Any]:
        updated_at = _utc_timestamp()
        updated_at_epoch_s = float(time())
        return {
            "version": PROGRESS_PROTOCOL_VERSION,
            "pid": self.pid,
            "point_id": self.point_id,
            "updated_at": updated_at,
            "updated_at_epoch_s": updated_at_epoch_s,
            "timestamp": updated_at_epoch_s,
        }

    def update(
        self,
        state: str,
        *,
        event: str | None = None,
        **details: Any,
    ) -> dict[str, Any]:
        """Atomically publish a progress state and append its lifecycle event."""

        if type(state) is not str or not state:
            raise ValueError("progress state must be a non-empty string")
        payload = self._base()
        payload.update({"state": state, "status": state, **details})
        with self._lock:
            write_json_atomic(self.progress_path, payload)
            append_event(
                self.events_path,
                {
                    **payload,
                    "event": event or state,
                    "type": event or state,
                },
            )
        return payload

    def emit(self, event: str, **details: Any) -> dict[str, Any]:
        """Append a structured event without replacing the latest snapshot."""

        if type(event) is not str or not event:
            raise ValueError("progress event must be a non-empty string")
        payload = self._base()
        payload.update(details)
        with self._lock:
            append_event(
                self.events_path,
                {**payload, "event": event, "type": event},
            )
        return payload


# Short aliases make the file protocol convenient for adapters that prefer a
# store-like name while keeping one implementation and one atomicity contract.
AtomicProgressWriter = PointProgressWriter
atomic_write_json = write_json_atomic


__all__ = (
    "PROGRESS_PROTOCOL_VERSION",
    "AtomicProgressWriter",
    "FLTASlotLease",
    "FLTASlotPool",
    "FltaSlotLease",
    "FltaSlotPool",
    "PointAlreadyOwnedError",
    "PointOwnerLock",
    "PointProgressWriter",
    "append_event",
    "append_progress_event",
    "atomic_write_json",
    "read_json",
    "read_progress",
    "write_json_atomic",
    "write_progress",
)
