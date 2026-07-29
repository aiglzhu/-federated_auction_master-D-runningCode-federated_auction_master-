from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from math import fsum

import pytest

from env.Domain import (
    Assignment,
    DecisionFrameRef,
    ParcelLifecycleEvent,
    ParcelStatus,
    ParcelType,
    PlatformLedgerDelta,
    PlatformProfitBreakdown,
    SettlementLedger,
)
from env.utils.DynamicsUtils import DynamicsEvent, DynamicsEventType
from env.utils.MetricUtils import EventMetricAggregator, MetricSnapshot


def _dynamics_event(
    event_type: DynamicsEventType,
    *,
    parcel_id: str | None = None,
    station_id: str | None = None,
) -> DynamicsEvent:
    return DynamicsEvent(
        event_type=event_type,
        vehicle_id="P1-EV1",
        event_time_s=100.0,
        route_version=3,
        parcel_id=parcel_id,
        station_id=station_id,
    )


def _expiry_event(parcel_id: str = "U-expired") -> ParcelLifecycleEvent:
    return ParcelLifecycleEvent(
        parcel_id=parcel_id,
        parcel_type=ParcelType.PICKUP,
        from_status=ParcelStatus.WAITING,
        to_status=ParcelStatus.EXPIRED,
        event_time_s=100,
        origin_platform_id="P1",
        serving_platform_id=None,
        vehicle_id=None,
    )


def _assignment(
    assignment_id: str,
    *,
    origin_platform_id: str,
    serving_platform_id: str,
) -> Assignment:
    return Assignment(
        assignment_id=assignment_id,
        parcel_id=f"parcel-{assignment_id}",
        origin_platform_id=origin_platform_id,
        serving_platform_id=serving_platform_id,
        vehicle_id=f"{serving_platform_id}-EV1",
        committed_time_s=100,
    )


def _ledger(*entries: PlatformLedgerDelta) -> SettlementLedger:
    return SettlementLedger(
        frame=DecisionFrameRef(
            environment_id="env-1",
            episode_id="episode-1",
            decision_frame_id="frame-1",
            current_time_s=100,
        ),
        entries=entries,
    )


def test_event_aggregator_counts_domain_events_assignments_and_ledger() -> None:
    dynamics_events = [
        _dynamics_event(
            DynamicsEventType.PICKUP_COLLECTED,
            parcel_id="U1",
        ),
        _dynamics_event(
            DynamicsEventType.PICKUP_UNLOADED,
            parcel_id="U1",
            station_id="S1",
        ),
        _dynamics_event(
            DynamicsEventType.DROPOFF_DELIVERED,
            parcel_id="D1",
        ),
        _dynamics_event(
            DynamicsEventType.STATION_RETURN_STARTED,
            station_id="S1",
        ),
        _dynamics_event(
            DynamicsEventType.STATION_DEPARTED,
            station_id="S1",
        ),
    ]
    lifecycle_events = [_expiry_event()]
    assignments = [
        _assignment(
            "A-local",
            origin_platform_id="P1",
            serving_platform_id="P1",
        ),
        _assignment(
            "A-cross",
            origin_platform_id="P1",
            serving_platform_id="P2",
        ),
    ]
    ledger = _ledger(
        PlatformLedgerDelta(
            platform_id="P2",
            serving_cross_utility_amount=2.0,
            dropoff_operational_utility_amount=0.5,
        ),
        PlatformLedgerDelta(
            platform_id="P1",
            local_utility_amount=5.0,
            origin_cross_utility_amount=3.0,
            expiry_penalty_amount=-1.0,
            conflict_penalty_amount=-0.5,
        ),
    )

    snapshot = EventMetricAggregator().consume(
        dynamics_events=dynamics_events,
        lifecycle_events=lifecycle_events,
        assignments=assignments,
        ledger=ledger,
    )

    assert snapshot.pickup_collected_count == 1
    assert snapshot.pickup_unloaded_count == 1
    assert snapshot.dropoff_delivered_count == 1
    assert snapshot.station_return_started_count == 1
    assert snapshot.expired_pickup_count == 1
    assert snapshot.local_assignment_count == 1
    assert snapshot.cross_assignment_count == 1
    assert tuple(snapshot.ledger_totals_by_platform) == ("P1", "P2")
    assert snapshot.ledger_totals_by_platform == {
        "P1": pytest.approx(6.5),
        "P2": pytest.approx(2.5),
    }


def test_aggregator_accumulates_without_mutating_prior_frozen_snapshots() -> None:
    aggregator = EventMetricAggregator()
    first = aggregator.consume(
        dynamics_events=(
            _dynamics_event(
                DynamicsEventType.PICKUP_COLLECTED,
                parcel_id="U1",
            ),
        ),
        lifecycle_events=(),
        assignments=(),
        ledger=_ledger(
            PlatformLedgerDelta(
                platform_id="P2",
                local_utility_amount=1.0,
            ),
        ),
    )

    second = aggregator.consume(
        dynamics_events=(),
        lifecycle_events=(_expiry_event("U2"),),
        assignments=(
            _assignment(
                "A2",
                origin_platform_id="P1",
                serving_platform_id="P2",
            ),
        ),
        ledger=_ledger(
            PlatformLedgerDelta(
                platform_id="P1",
                local_utility_amount=4.0,
            ),
            PlatformLedgerDelta(
                platform_id="P2",
                serving_cross_utility_amount=2.0,
            ),
        ),
    )

    assert first.pickup_collected_count == 1
    assert first.expired_pickup_count == 0
    assert first.ledger_totals_by_platform == {"P2": pytest.approx(1.0)}
    assert second.pickup_collected_count == 1
    assert second.expired_pickup_count == 1
    assert second.cross_assignment_count == 1
    assert tuple(second.ledger_totals_by_platform) == ("P1", "P2")
    assert second.ledger_totals_by_platform == {
        "P1": pytest.approx(4.0),
        "P2": pytest.approx(3.0),
    }
    with pytest.raises(FrozenInstanceError):
        first.pickup_collected_count = 9  # type: ignore[misc]
    with pytest.raises(TypeError):
        first.ledger_totals_by_platform["P2"] = 9.0  # type: ignore[index]


def test_profit_breakdown_is_complete_json_safe_and_includes_zero_platform() -> None:
    snapshot = EventMetricAggregator().consume(
        dynamics_events=(),
        lifecycle_events=(),
        assignments=(),
        ledger=_ledger(
            PlatformLedgerDelta(
                platform_id="P1",
                local_utility_amount=8.125,
                origin_cross_utility_amount=-0.25,
                serving_cross_utility_amount=0.9,
                dropoff_operational_utility_amount=0.625,
                expiry_penalty_amount=-1.5,
                conflict_penalty_amount=-0.125,
                terminal_unserved_penalty_amount=-2.0,
            ),
            PlatformLedgerDelta(platform_id="P-zero"),
        ),
    )
    expected = {
        "local_utility_amount": 8.125,
        "origin_cross_utility_amount": -0.25,
        "serving_cross_utility_amount": 0.9,
        "dropoff_operational_utility_amount": 0.625,
        "expiry_penalty_amount": -1.5,
        "conflict_penalty_amount": -0.125,
        "terminal_unserved_penalty_amount": -2.0,
    }
    zero = dict.fromkeys(expected, 0.0)

    assert isinstance(
        snapshot.platform_profit_breakdowns["P1"],
        PlatformProfitBreakdown,
    )
    assert snapshot.platform_profit_breakdowns["P1"].to_dict() == expected
    assert snapshot.platform_profit_breakdowns["P-zero"].to_dict() == zero
    serialized = json.loads(
        json.dumps(
            {
                platform_id: breakdown.to_dict()
                for platform_id, breakdown in (
                    snapshot.platform_profit_breakdowns.items()
                )
            }
        )
    )
    assert serialized == {"P1": expected, "P-zero": zero}
    assert snapshot.ledger_totals_by_platform["P1"] == pytest.approx(
        fsum(expected.values())
    )
    assert snapshot.ledger_totals_by_platform["P-zero"] == 0.0


def test_profit_breakdown_accumulates_without_mutating_old_snapshot() -> None:
    aggregator = EventMetricAggregator()
    first = aggregator.consume(
        dynamics_events=(),
        lifecycle_events=(),
        assignments=(),
        ledger=_ledger(
            PlatformLedgerDelta(
                platform_id="P1",
                local_utility_amount=1.0,
            )
        ),
    )
    second = aggregator.consume(
        dynamics_events=(),
        lifecycle_events=(),
        assignments=(),
        ledger=_ledger(
            PlatformLedgerDelta(
                platform_id="P1",
                serving_cross_utility_amount=2.5,
            )
        ),
    )

    assert first.platform_profit_breakdowns["P1"].to_dict() == {
        "local_utility_amount": 1.0,
        "origin_cross_utility_amount": 0.0,
        "serving_cross_utility_amount": 0.0,
        "dropoff_operational_utility_amount": 0.0,
        "expiry_penalty_amount": 0.0,
        "conflict_penalty_amount": 0.0,
        "terminal_unserved_penalty_amount": 0.0,
    }
    assert second.platform_profit_breakdowns["P1"].local_utility_amount == 1.0
    assert (
        second.platform_profit_breakdowns["P1"].serving_cross_utility_amount
        == 2.5
    )
    with pytest.raises(TypeError):
        first.platform_profit_breakdowns["P1"] = PlatformProfitBreakdown()  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        first.platform_profit_breakdowns["P1"].local_utility_amount = 9.0  # type: ignore[misc]
    mutable_copy = first.platform_profit_breakdowns["P1"].to_dict()
    mutable_copy["local_utility_amount"] = 9.0
    assert first.platform_profit_breakdowns["P1"].local_utility_amount == 1.0


def test_metric_snapshot_rejects_total_not_conserved_by_breakdown() -> None:
    with pytest.raises(ValueError, match="ledger total does not match"):
        MetricSnapshot(
            pickup_collected_count=0,
            pickup_unloaded_count=0,
            dropoff_delivered_count=0,
            station_return_started_count=0,
            expired_pickup_count=0,
            local_assignment_count=0,
            cross_assignment_count=0,
            ledger_totals_by_platform={"P1": 99.0},
            platform_profit_breakdowns={
                "P1": PlatformProfitBreakdown(local_utility_amount=1.0)
            },
        )


def test_consume_is_silent_and_does_not_mutate_input_sequences(
    capsys: pytest.CaptureFixture[str],
) -> None:
    dynamics_events = [
        _dynamics_event(
            DynamicsEventType.ROUTE_STOP_ARRIVED,
            parcel_id="U1",
        )
    ]
    lifecycle_events = [_expiry_event()]
    assignments = [
        _assignment(
            "A1",
            origin_platform_id="P1",
            serving_platform_id="P1",
        )
    ]
    before = (
        tuple(dynamics_events),
        tuple(lifecycle_events),
        tuple(assignments),
    )

    aggregator = EventMetricAggregator()
    result = aggregator.consume(
        dynamics_events=dynamics_events,
        lifecycle_events=lifecycle_events,
        assignments=assignments,
        ledger=_ledger(),
    )

    assert tuple(dynamics_events) == before[0]
    assert tuple(lifecycle_events) == before[1]
    assert tuple(assignments) == before[2]
    assert result.pickup_collected_count == 0
    assert capsys.readouterr() == ("", "")
