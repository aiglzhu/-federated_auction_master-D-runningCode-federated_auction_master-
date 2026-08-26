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
from time import time
from typing import Any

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
    "PointProgressWriter",
    "append_event",
    "append_progress_event",
    "atomic_write_json",
    "read_json",
    "read_progress",
    "write_json_atomic",
    "write_progress",
)
