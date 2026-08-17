"""Regression coverage for the batch-shared opportunity-loss RL accounting."""

from __future__ import annotations

from math import isfinite
from pathlib import Path

import pytest

from config import synthetic_experiment_config
from env.Domain import OriginRLLossEvent, ParcelAction, RLLossEventType
from flta.DDQN import DDQNDecisionItem, EncodedDecisionState
from training.Experiment import ExperimentMethod, build_experiment_runtime
from training.Trainer import _PendingDDQNBatch


def test_synthetic_episode_reconciles_opportunity_loss_and_economic_profit(
    tmp_path: Path,
) -> None:
    """End-to-end reconciliation plus normalized vs raw opportunity loss."""

    config = synthetic_experiment_config(output_root=tmp_path / "run")
    runtime = build_experiment_runtime(
        config=config,
        method=ExperimentMethod.FLTA,
    )
    try:
        trainer = runtime.trainer
        assert trainer is not None
        result = trainer.run_episode(
            seed=config.master_seed,
            explore=True,
            learning=True,
        )
        scale = config.reward.normalization_scale
        for platform_id in config.platform_ids:
            assert result.origin_reconciliation_errors[
                platform_id
            ] == pytest.approx(0.0, abs=1e-9)
            assert result.platform_reconciliation_errors[
                platform_id
            ] == pytest.approx(0.0, abs=1e-9)
            local_cost = result.rl_local_cost_totals[platform_id]
            cross_payment = result.rl_cross_payment_totals[platform_id]
            lost_fare = result.rl_lost_fare_totals[platform_id]
            fare_endowment = result.fare_endowment_totals[platform_id]
            for value in (local_cost, cross_payment, lost_fare, fare_endowment):
                assert isfinite(value)
                assert value >= 0.0
            expected_loss = -(local_cost + cross_payment + lost_fare) / scale
            assert result.rl_opportunity_loss_totals[
                platform_id
            ] == pytest.approx(expected_loss, abs=1e-9)
    finally:
        runtime.close()


def test_pending_wait_batch_finalizes_to_zero_reward() -> None:
    item = _item("parcel-wait", "frame-1", ParcelAction.WAIT, 0.1)
    batch = _pending("frame-1", (item,))
    replay = batch.finalize(normalization_scale=10.0, next_state=None, done=True)

    assert replay.reward_amount == 0.0
    assert replay.raw_opportunity_loss_total == 0.0


def test_pending_local_batch_finalizes_cost_over_scale() -> None:
    item = _item("parcel-local", "frame-1", ParcelAction.LOCAL, 0.1)
    batch = _pending("frame-1", (item,))
    batch.add_loss_events(
        (
            _event(
                "parcel-local",
                RLLossEventType.LOCAL_EXECUTION_COST,
                -3.0,
            ),
        )
    )
    replay = batch.finalize(normalization_scale=10.0, next_state=None, done=True)

    assert replay.raw_local_cost_total == pytest.approx(3.0)
    assert replay.raw_opportunity_loss_total == pytest.approx(-3.0)
    assert replay.reward_amount == pytest.approx(-0.3)


def test_pending_cross_payment_batch_finalizes_payment_over_scale() -> None:
    item = _item("parcel-release", "frame-1", ParcelAction.RELEASE, 0.1)
    batch = _pending("frame-1", (item,))
    batch.add_loss_events(
        (
            _event(
                "parcel-release",
                RLLossEventType.CROSS_PAYMENT,
                -5.0,
                assignment_id="assignment-1",
            ),
        )
    )
    replay = batch.finalize(normalization_scale=20.0, next_state=None, done=True)

    assert replay.raw_cross_payment_total == pytest.approx(5.0)
    assert replay.reward_amount == pytest.approx(-0.25)


def test_pending_lost_fare_batch_finalizes_fare_over_scale() -> None:
    item = _item("parcel-expired", "frame-1", ParcelAction.WAIT, 0.1)
    batch = _pending("frame-1", (item,))
    batch.add_loss_events(
        (
            _event(
                "parcel-expired",
                RLLossEventType.UNSERVED_FARE_LOSS,
                -15.0,
            ),
        )
    )
    replay = batch.finalize(normalization_scale=20.0, next_state=None, done=True)

    assert replay.raw_lost_fare_total == pytest.approx(15.0)
    assert replay.reward_amount == pytest.approx(-0.75)


def test_pending_batch_accumulates_mixed_events() -> None:
    item = _item("parcel-mixed", "frame-1", ParcelAction.LOCAL, 0.1)
    batch = _pending("frame-1", (item,))
    batch.add_loss_events(
        (
            _event("a", RLLossEventType.LOCAL_EXECUTION_COST, -3.0),
            _event("b", RLLossEventType.CROSS_PAYMENT, -5.0, assignment_id="a1"),
            _event("c", RLLossEventType.UNSERVED_FARE_LOSS, -15.0),
        )
    )
    replay = batch.finalize(normalization_scale=20.0, next_state=None, done=True)

    assert replay.raw_local_cost_total == pytest.approx(3.0)
    assert replay.raw_cross_payment_total == pytest.approx(5.0)
    assert replay.raw_lost_fare_total == pytest.approx(15.0)
    assert replay.raw_opportunity_loss_total == pytest.approx(-23.0)
    assert replay.reward_amount == pytest.approx(-23.0 / 20.0)


def _pending(
    frame: str,
    items: tuple[DDQNDecisionItem, ...],
) -> _PendingDDQNBatch:
    return _PendingDDQNBatch(
        platform_id="P1",
        decision_frame_id=frame,
        behavior_federated_round_id=0,
        behavior_federated_model_version=0,
        items=items,
    )


def _event(
    parcel_id: str,
    event_type: RLLossEventType,
    raw_amount: float,
    *,
    assignment_id: str | None = None,
) -> OriginRLLossEvent:
    return OriginRLLossEvent(
        parcel_id=parcel_id,
        origin_platform_id="P1",
        event_type=event_type,
        raw_amount=raw_amount,
        resolved_time_s=0,
        assignment_id=assignment_id,
    )


def _item(
    parcel_id: str,
    frame: str,
    action: ParcelAction,
    value: float,
) -> DDQNDecisionItem:
    return DDQNDecisionItem(
        parcel_id=parcel_id,
        state=_state(frame, value),
        action=action,
    )


def _state(frame: str, value: float) -> EncodedDecisionState:
    return EncodedDecisionState(
        platform_id="P1",
        local_observation=(value,) * 6,
        own_release_history=(),
        federated_embedding=(value,),
        action_mask=(True, True, True),
        environment_time_s=0,
        decision_frame_id=frame,
        behavior_federated_round_id=0,
        behavior_federated_model_version=0,
    )
