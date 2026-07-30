from __future__ import annotations

from dataclasses import fields
from math import nan

import pytest

from flta.FederatedFeatures import (
    AUTHORIZED_TASK_FEATURE_SCHEMA_VERSION,
    TaskFederatedFeatureInput,
    TaskRole,
)


def _feature_input(
    *,
    role: TaskRole = TaskRole.ORIGIN,
    normalized_deadline_slack: float | None = 0.4,
    local_feasible_ev_ratio: float | None = 0.5,
) -> TaskFederatedFeatureInput:
    return TaskFederatedFeatureInput(
        role=role,
        normalized_deadline_slack=normalized_deadline_slack,
        local_feasible_ev_ratio=local_feasible_ev_ratio,
        normalized_local_min_incremental_distance=0.3,
        normalized_local_min_incremental_time=0.2,
        own_similar_history_success_rate=0.7,
        normalized_own_similar_history_return=0.6,
    )


def test_same_frame_tasks_and_roles_produce_distinct_bounded_vectors() -> None:
    origin_a = _feature_input()
    origin_b = _feature_input(normalized_deadline_slack=0.8)
    candidate = _feature_input(
        role=TaskRole.CANDIDATE,
        normalized_deadline_slack=None,
    )

    vectors = tuple(
        item.encode(shared_input_dim=16)
        for item in (origin_a, origin_b, candidate)
    )

    assert AUTHORIZED_TASK_FEATURE_SCHEMA_VERSION == 2
    assert len(set(vectors)) == 3
    assert all(len(vector) == 16 for vector in vectors)
    assert all(0.0 <= value <= 1.0 for vector in vectors for value in vector)
    assert candidate.encode(shared_input_dim=14)[0] == 0.0
    assert candidate.encode(shared_input_dim=14)[8] == 0.0


def test_feature_input_rejects_non_finite_or_out_of_range_values() -> None:
    invalid_values = (
        ("normalized_deadline_slack", -0.01),
        ("local_feasible_ev_ratio", 1.01),
        ("normalized_local_min_incremental_time", nan),
    )
    for field_name, value in invalid_values:
        values = {
            "role": TaskRole.ORIGIN,
            "normalized_deadline_slack": 0.4,
            "local_feasible_ev_ratio": 0.5,
            "normalized_local_min_incremental_distance": 0.3,
            "normalized_local_min_incremental_time": 0.2,
            "own_similar_history_success_rate": 0.7,
            "normalized_own_similar_history_return": 0.6,
        }
        values[field_name] = value

        with pytest.raises(ValueError, match=r"\[0, 1\]|finite"):
            TaskFederatedFeatureInput(**values)


def test_input_schema_has_no_exact_or_other_platform_field_surface() -> None:
    field_names = {field.name for field in fields(TaskFederatedFeatureInput)}
    forbidden_fragments = (
        "node",
        "location",
        "coordinate",
        "route",
        "vehicle_id",
        "parcel_id",
        "other_platform",
    )

    assert field_names == {
        "role",
        "normalized_deadline_slack",
        "local_feasible_ev_ratio",
        "normalized_local_min_incremental_distance",
        "normalized_local_min_incremental_time",
        "own_similar_history_success_rate",
        "normalized_own_similar_history_return",
    }
    assert not any(
        fragment in field_name
        for field_name in field_names
        for fragment in forbidden_fragments
    )
    with pytest.raises(TypeError):
        TaskFederatedFeatureInput(
            **{
                **{
                    field.name: getattr(_feature_input(), field.name)
                    for field in fields(TaskFederatedFeatureInput)
                },
                "road_node_id": "exact-node",
            }
        )
