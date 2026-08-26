"""Small cross-process build lock based on atomic directory creation."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from uuid import uuid4


class ExclusiveBuildLock:
    """Bounded, stale-aware lock usable on POSIX and Windows."""

    def __init__(
        self,
        target: Path,
        *,
        timeout_s: float = 120.0,
        stale_after_s: float = 600.0,
    ) -> None:
        self._lock_dir = Path(target).with_name(
            f".{Path(target).name}.lock"
        )
        self._timeout_s = timeout_s
        self._stale_after_s = stale_after_s
        self._owner = uuid4().hex

    def acquire(self) -> None:
        self._lock_dir.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self._timeout_s
        while True:
            if self._lock_dir.is_symlink():
                raise RuntimeError(f"build lock is a symlink: {self._lock_dir}")
            try:
                self._lock_dir.mkdir()
                (self._lock_dir / "owner").write_text(
                    f"{os.getpid()}:{self._owner}\n",
                    encoding="ascii",
                )
                return
            except FileExistsError:
                try:
                    age_s = max(0.0, time.time() - self._lock_dir.stat().st_mtime)
                except OSError:
                    continue
                if age_s > self._stale_after_s:
                    shutil.rmtree(self._lock_dir, ignore_errors=True)
                    continue
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"timed out waiting for build lock: {self._lock_dir}"
                    )
                time.sleep(0.05)

    def release(self) -> None:
        owner_path = self._lock_dir / "owner"
        try:
            owner = owner_path.read_text(encoding="ascii").strip()
        except OSError:
            return
        if not owner.endswith(f":{self._owner}"):
            return
        shutil.rmtree(self._lock_dir, ignore_errors=True)

    def __enter__(self) -> ExclusiveBuildLock:
        self.acquire()
        return self

    def __exit__(self, *_args: object) -> None:
        self.release()
