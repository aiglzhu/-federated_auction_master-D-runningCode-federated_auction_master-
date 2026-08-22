"""Regression coverage for the batch-shared controllable-value RL accounting."""

from __future__ import annotations

from math import isfinite
from pathlib import Path

import pytest

from config import synthetic_experiment_config
from env.Domain import OriginRLLossEvent, ParcelAction, RLLossEventType
from flta.DDQN import DDQNDecisionItem, EncodedDecisionState
from training.Experiment import ExperimentMethod, build_experiment_runtime
from training.Trainer import _PendingDDQNBatch


def test_synthetic_episode_reconciles_value_and_economic_profit(
    tmp_path: Path,
) -> None:
    """End-to-end reconciliation: reward == own-action value, both gaps zero."""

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
            normalized_reward = result.rl_opportunity_loss_totals[
                platform_id
            ]
            local_cost = result.rl_local_cost_totals[platform_id]
            local_fare = result.rl_local_fare_totals[platform_id]
            cross_payment = result.rl_cross_payment_totals[platform_id]
            lost_fare = result.rl_lost_fare_totals[platform_id]
            fare_endowment = result.fare_endowment_totals[platform_id]
            for value in (
                local_cost,
                local_fare,
                cross_payment,
                lost_fare,
                fare_endowment,
            ):
                assert isfinite(value)
                assert value >= 0.0
            serving_cost = result.rl_serving_cost_totals[platform_id]
            assert isfinite(serving_cost)
            assert serving_cost >= 0.0
            # Fallback contract:
            # G = local_fare - local_cost - payment - fare - serving_cost.
            assert normalized_reward * scale == pytest.approx(
                local_fare - local_cost - cross_payment - lost_fare
                - serving_cost,
                abs=1e-9,
            )
            # Hard reconciliation identities: both must be ~0.
            assert result.origin_reconciliation_errors[
                platform_id
            ] == pytest.approx(0.0, abs=1e-9)
            assert result.platform_reconciliation_errors[
                platform_id
            ] == pytest.approx(0.0, abs=1e-9)
    finally:
        runtime.close()


def test_pending_wait_batch_finalizes_to_zero_reward() -> None:
    item = _item("parcel-wait", "frame-1", ParcelAction.WAIT, 0.1)
    batch = _pending("frame-1", (item,))
    batch.capture_successor(next_state=None, done=True)
    replay = batch.finalize(normalization_scale=10.0)

    assert replay.reward_amount == 0.0
    assert replay.raw_opportunity_loss_total == 0.0


def test_pending_local_batch_finalizes_value_over_scale() -> None:
    item = _item("parcel-local", "frame-1", ParcelAction.LOCAL, 0.1)
    batch = _pending("frame-1", (item,))
    batch.add_loss_events(
        (
            _event(
                "parcel-local",
                RLLossEventType.LOCAL_EXECUTION_COST,
                -3.0,
                fare_amount=15.0,
            ),
        )
    )
    batch.capture_successor(next_state=None, done=True)
    replay = batch.finalize(normalization_scale=10.0)

    # LOCAL value = fare - frozen cost = 15 - 3 = 12.
    assert replay.raw_local_cost_total == pytest.approx(3.0)
    assert replay.raw_local_fare_total == pytest.approx(15.0)
    assert replay.raw_opportunity_loss_total == pytest.approx(12.0)
    assert replay.reward_amount == pytest.approx(12.0 / 10.0)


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
    batch.capture_successor(next_state=None, done=True)
    replay = batch.finalize(normalization_scale=20.0)

    # RELEASE is a fallback: it pays -p (no fare credit).
    assert replay.raw_cross_payment_total == pytest.approx(5.0)
    assert replay.raw_opportunity_loss_total == pytest.approx(-5.0)
    assert replay.reward_amount == pytest.approx(-5.0 / 20.0)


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
    batch.capture_successor(next_state=None, done=True)
    replay = batch.finalize(normalization_scale=20.0)

    # Expiry contributes the full lost fare to the batch reward.
    assert replay.raw_lost_fare_total == pytest.approx(15.0)
    assert replay.raw_opportunity_loss_total == pytest.approx(-15.0)
    assert replay.reward_amount == pytest.approx(-15.0 / 20.0)


def test_pending_batch_accumulates_mixed_events() -> None:
    item = _item("parcel-mixed", "frame-1", ParcelAction.LOCAL, 0.1)
    batch = _pending("frame-1", (item,))
    batch.add_loss_events(
        (
            _event(
                "a",
                RLLossEventType.LOCAL_EXECUTION_COST,
                -3.0,
                fare_amount=15.0,
            ),
            _event(
                "b",
                RLLossEventType.CROSS_PAYMENT,
                -5.0,
                assignment_id="a1",
            ),
            _event("c", RLLossEventType.UNSERVED_FARE_LOSS, -15.0),
        )
    )
    batch.capture_successor(next_state=None, done=True)
    replay = batch.finalize(normalization_scale=20.0)

    # 15 - 3 - 5 - 15 = -8.
    assert replay.raw_opportunity_loss_total == pytest.approx(-8.0)
    assert replay.reward_amount == pytest.approx(-8.0 / 20.0)


def test_delayed_cross_payment_lands_in_pending_interval() -> None:
    """An empty frame's delayed CROSS payment lands in batch t's interval."""

    item = _item("parcel-release", "frame-t", ParcelAction.RELEASE, 0.1)
    batch = _pending("frame-t", (item,))
    batch.advance_empty_frame()
    next_state = _state("frame-t+2", 0.2)
    batch.capture_successor(next_state=next_state, done=False)
    # The delayed CROSS payment resolves the release, then the batch
    # finalizes with the captured successor.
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
    batch.resolve_release("parcel-release")
    replay = batch.finalize(normalization_scale=20.0)

    assert replay.raw_cross_payment_total == pytest.approx(5.0)
    assert replay.reward_amount == pytest.approx(-0.25)
    assert replay.next_state == next_state
    assert replay.done is False
    assert replay.physical_span_steps == 2
    assert replay.empty_frame_count == 1


def test_episode_telemetry_reports_q_means_and_batch_reward_stats(
    tmp_path: Path,
) -> None:
    """Per-episode Q means, batch-reward stats, and expiry telemetry."""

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
        telemetry = result.telemetry_dict(agents=runtime.ddqn_agents)
        for platform_id in config.platform_ids:
            learner = telemetry["ddqn"][platform_id]
            for name in ("q_local_mean", "q_wait_mean", "q_release_mean"):
                assert isinstance(learner[name], float)
            stats = learner["batch_reward"]
            if stats["raw"]["mean"] is not None:
                assert isfinite(stats["raw"]["mean"])
            assert stats["normalized_total"] == pytest.approx(
                result.rl_opportunity_loss_totals[platform_id],
                abs=1e-9,
            )
            mix = telemetry["action_mix"][platform_id]
            assert isinstance(mix["expiry_count"], int)
            assert mix["expiry_count"] >= 0
            assert 0.0 <= mix["expiry_rate"] <= 1.0
    finally:
        runtime.close()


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
    fare_amount: float | None = None,
) -> OriginRLLossEvent:
    return OriginRLLossEvent(
        parcel_id=parcel_id,
        origin_platform_id="P1",
        event_type=event_type,
        raw_amount=raw_amount,
        resolved_time_s=0,
        assignment_id=assignment_id,
        fare_amount=fare_amount,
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
