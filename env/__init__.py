"""Reusable multi-platform simulation environment with lazy public exports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from env.Environment import (
        Environment,
        GlobalClock,
        PlatformEnvironment,
        PreparedEnvironment,
    )

__all__ = [
    "Environment",
    "GlobalClock",
    "PlatformEnvironment",
    "PreparedEnvironment",
]


def __getattr__(name: str) -> Any:
    """Load the facade lazily so ``env.Domain`` has no import cycle."""

    if name not in __all__:
        raise AttributeError(f"module 'env' has no attribute {name!r}")
    from env.Environment import (
        Environment,
        GlobalClock,
        PlatformEnvironment,
        PreparedEnvironment,
    )

    exports = {
        "Environment": Environment,
        "GlobalClock": GlobalClock,
        "PlatformEnvironment": PlatformEnvironment,
        "PreparedEnvironment": PreparedEnvironment,
    }
    globals().update(exports)
    return exports[name]
