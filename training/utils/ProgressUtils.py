"""The sole terminal-progress and file-event output boundary.

Components never print and never construct nested progress bars.  A live bar
exists only for an interactive TTY; structured details always go to JSONL.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import json
from math import isfinite
from pathlib import Path
import sys
from time import monotonic
from typing import Any, TextIO

from tqdm import tqdm


class TerminalProgress:
    """One throttled, in-place progress line for an entire training run."""

    __slots__ = (
        "_bar",
        "_clock",
        "_closed",
        "_current",
        "_last_postfix",
        "_last_refresh_s",
        "_min_interval_s",
        "_pending",
        "_total",
    )

    def __init__(
        self,
        *,
        total: int,
        enabled: bool,
        min_interval_s: float,
        description: str = "training",
        stream: TextIO | None = None,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if (
            not isinstance(total, int)
            or isinstance(total, bool)
            or total < 0
        ):
            raise ValueError("progress total must be non-negative")
        if not isinstance(enabled, bool):
            raise ValueError("progress enabled must be bool")
        if (
            not isfinite(float(min_interval_s))
            or min_interval_s < 0
        ):
            raise ValueError(
                "progress min_interval_s must be finite and non-negative"
            )
        if not isinstance(description, str) or not description:
            raise ValueError(
                "progress description must be non-empty"
            )
        if not callable(clock):
            raise TypeError("progress clock must be callable")
        output = sys.stderr if stream is None else stream
        live = enabled and _is_tty(output)
        self._total = total
        self._current = 0
        self._pending = 0
        self._min_interval_s = float(min_interval_s)
        self._clock = clock
        self._last_refresh_s: float | None = None
        self._last_postfix: dict[str, object] = {}
        self._closed = False
        self._bar = (
            tqdm(
                total=total,
                desc=description,
                file=output,
                disable=False,
                leave=True,
                dynamic_ncols=True,
                mininterval=0.0,
                miniters=1,
                position=0,
            )
            if live
            else None
        )

    @property
    def current(self) -> int:
        return self._current

    @property
    def total(self) -> int:
        return self._total

    @property
    def live_enabled(self) -> bool:
        return self._bar is not None

    def advance(
        self,
        amount: int = 1,
        *,
        postfix: Mapping[str, object] | None = None,
        force: bool = False,
    ) -> None:
        if self._closed:
            raise RuntimeError("progress bar is already closed")
        if (
            not isinstance(amount, int)
            or isinstance(amount, bool)
            or amount < 0
        ):
            raise ValueError(
                "progress amount must be a non-negative integer"
            )
        if self._current + amount > self._total:
            raise ValueError("progress cannot exceed its total")
        self._current += amount
        self._pending += amount
        if postfix is not None:
            self._last_postfix = {
                str(key): value
                for key, value in sorted(postfix.items())
            }
        now = float(self._clock())
        if not isfinite(now):
            raise ValueError("progress clock returned a non-finite value")
        due = (
            self._last_refresh_s is None
            or now - self._last_refresh_s >= self._min_interval_s
            or self._current == self._total
        )
        if force or due:
            self._flush(now=now, force=force)

    def close(self, *, status: str | None = None) -> None:
        if self._closed:
            return
        if status is not None:
            if not isinstance(status, str) or not status:
                raise ValueError("progress status must be non-empty")
            self._last_postfix = {
                **self._last_postfix,
                "status": status,
            }
        now = float(self._clock())
        if not isfinite(now):
            raise ValueError("progress clock returned a non-finite value")
        self._flush(now=now, force=True)
        if self._bar is not None:
            self._bar.close()
        self._closed = True

    def __enter__(self) -> TerminalProgress:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: object,
    ) -> bool:
        del exception, traceback
        self.close(
            status=("failed" if exception_type is not None else "complete")
        )
        return False

    def _flush(self, *, now: float, force: bool) -> None:
        bar = self._bar
        if bar is not None:
            if self._last_postfix:
                bar.set_postfix(self._last_postfix, refresh=False)
            if self._pending:
                bar.update(self._pending)
            elif force:
                bar.refresh()
        self._pending = 0
        self._last_refresh_s = now


class JsonlEventLogger:
    """Line-buffered structured event sink with no console handler."""

    __slots__ = ("_path", "_stream")

    def __init__(self, path: Path) -> None:
        path = Path(path)
        if not path.name:
            raise ValueError("event log path must name a file")
        self._path = path
        self._stream: TextIO | None = None

    @property
    def path(self) -> Path:
        return self._path

    def __enter__(self) -> JsonlEventLogger:
        if self._stream is not None:
            raise RuntimeError("event logger is already open")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self._path.open(
            "a",
            encoding="utf-8",
            buffering=1,
        )
        return self

    def emit(self, event: str, **details: Any) -> None:
        if self._stream is None:
            raise RuntimeError("event logger is not open")
        if not isinstance(event, str) or not event:
            raise ValueError("event name must be non-empty")
        record = {
            "event": event,
            **{
                str(key): value
                for key, value in sorted(details.items())
            },
        }
        self._stream.write(
            json.dumps(
                record,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        self._stream.write("\n")

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: object,
    ) -> bool:
        del exception_type, exception, traceback
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        return False


def _is_tty(stream: TextIO) -> bool:
    isatty = getattr(stream, "isatty", None)
    if not callable(isatty):
        return False
    try:
        return bool(isatty())
    except OSError:
        return False
