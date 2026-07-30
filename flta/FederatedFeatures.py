"""Versioned privacy-safe task features for federated learning."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite


AUTHORIZED_TASK_FEATURE_SCHEMA_VERSION = 2

_NORMALIZED_FIELD_NAMES = (
    "normalized_deadline_slack",
    "local_feasible_ev_ratio",
    "normalized_local_min_incremental_distance",
    "normalized_local_min_incremental_time",
    "own_similar_history_success_rate",
    "normalized_own_similar_history_return",
)
_BASE_FEATURE_COUNT = 8
_AVAILABILITY_MASK_COUNT = len(_NORMALIZED_FIELD_NAMES)
_MIN_SHARED_INPUT_DIM = _BASE_FEATURE_COUNT + _AVAILABILITY_MASK_COUNT


class TaskRole(str, Enum):
    """Privacy-safe role label for one platform's task view."""

    ORIGIN = "origin"
    CANDIDATE = "candidate"


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskFederatedFeatureInput:
    """Authorized task-local summaries; no exact or cross-platform state."""

    role: TaskRole
    normalized_deadline_slack: float | None
    local_feasible_ev_ratio: float | None
    normalized_local_min_incremental_distance: float | None
    normalized_local_min_incremental_time: float | None
    own_similar_history_success_rate: float | None
    normalized_own_similar_history_return: float | None

    def __post_init__(self) -> None:
        if not isinstance(self.role, TaskRole):
            raise TypeError("role must be a TaskRole")
        for field_name in _NORMALIZED_FIELD_NAMES:
            value = getattr(self, field_name)
            if value is None:
                continue
            if isinstance(value, bool):
                raise TypeError(f"{field_name} must be a real number")
            try:
                normalized = float(value)
            except (TypeError, ValueError) as error:
                raise TypeError(
                    f"{field_name} must be a real number"
                ) from error
            if not isfinite(normalized):
                raise ValueError(f"{field_name} must be finite")
            if not 0.0 <= normalized <= 1.0:
                raise ValueError(f"{field_name} must be in [0, 1]")
            object.__setattr__(self, field_name, normalized)

    def encode(self, shared_input_dim: int) -> tuple[float, ...]:
        """Encode eight fixed features, six masks, then zero padding."""

        if (
            not isinstance(shared_input_dim, int)
            or isinstance(shared_input_dim, bool)
            or shared_input_dim < _MIN_SHARED_INPUT_DIM
        ):
            raise ValueError(
                "shared_input_dim must be an integer of at least "
                f"{_MIN_SHARED_INPUT_DIM}"
            )
        normalized_values = tuple(
            getattr(self, field_name)
            for field_name in _NORMALIZED_FIELD_NAMES
        )
        base = (
            0.0 if normalized_values[0] is None else normalized_values[0],
            0.0 if normalized_values[1] is None else normalized_values[1],
            0.0 if normalized_values[2] is None else normalized_values[2],
            0.0 if normalized_values[3] is None else normalized_values[3],
            float(self.role is TaskRole.ORIGIN),
            float(self.role is TaskRole.CANDIDATE),
            0.0 if normalized_values[4] is None else normalized_values[4],
            0.0 if normalized_values[5] is None else normalized_values[5],
        )
        availability = tuple(
            float(value is not None)
            for value in normalized_values
        )
        encoded = (*base, *availability)
        return (
            *encoded,
            *(0.0 for _ in range(shared_input_dim - len(encoded))),
        )
