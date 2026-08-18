"""Regression coverage for WAIT under the batch-shared opportunity-loss contract."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from config import DDQNConfig, synthetic_experiment_config
from env.Domain import ParcelAction, ParcelDecision
from flta.DDQN import (
    DDQNDecisionItem,
    EncodedDecisionState,
    PrivateDDQNAgent,
)
from training.Experiment import ExperimentMethod, build_experiment_runtime
from training.Trainer import _PendingDDQNBatch, _record_wait_streak_outcome


def test_wait_pending_batch_finalizes_to_zero_reward() -> None:
    item = _item("parcel-wait", "frame-1", ParcelAction.WAIT, 0.1)
    batch = _pending("frame-1", (item,))
    batch.capture_successor(next_state=None, done=True)
    replay = batch.finalize(normalization_scale=10.0)

    assert replay.reward_amount == 0.0
    assert replay.raw_opportunity_loss_total == 0.0


def test_wait_decision_emits_no_immediate_rl_loss_event(
    tmp_path: Path,
) -> None:
    """A WAIT decision produces zero events in its own physical step."""

    config = synthetic_experiment_config(output_root=tmp_path / "run")
    runtime = build_experiment_runtime(
        config=config,
        method=ExperimentMethod.FLTA,
    )
    try:
        trainer = runtime.trainer
        assert trainer is not None
        trainer.start_episode(
            seed=config.master_seed,
            explore=True,
            learning=True,
        )
        while not runtime.environment.done:
            step = trainer.step()
            wait_parcels = {
                decision.parcel_id
                for batch in step.action_batches.values()
                for decision in batch.decisions
                if decision.action is ParcelAction.WAIT
            }
            event_parcels = {
                event.parcel_id
                for platform_result in step.joint_result.platform_results.values()
                for event in platform_result.rl_loss_events
            }
            assert wait_parcels.isdisjoint(event_parcels)
        trainer.finish_episode()
    finally:
        runtime.close()


def test_wait_streak_telemetry_updates_via_record_wait_outcome() -> None:
    agent = _agent()
    agent.record_wait_outcome(action=ParcelAction.LOCAL, wait_count=3)
    agent.record_wait_outcome(action=ParcelAction.RELEASE, wait_count=1)
    diagnostics = agent.wait_prior_diagnostics

    assert diagnostics["wait_to_local_count"] == 1
    assert diagnostics["wait_to_release_count"] == 1
    assert diagnostics["mean_wait_count_before_local"] == pytest.approx(3.0)
    assert diagnostics["mean_wait_count_before_release"] == pytest.approx(1.0)


def test_record_wait_streak_outcome_feeds_agent_telemetry() -> None:
    agent = _agent()
    streaks: dict[str, int] = {}
    _record_wait_streak_outcome(
        agent=agent,
        streaks=streaks,
        decision=ParcelDecision(parcel_id="p", action=ParcelAction.WAIT),
    )
    _record_wait_streak_outcome(
        agent=agent,
        streaks=streaks,
        decision=ParcelDecision(parcel_id="p", action=ParcelAction.LOCAL),
    )
    diagnostics = agent.wait_prior_diagnostics

    assert diagnostics["wait_to_local_count"] == 1
    assert diagnostics["mean_wait_count_before_local"] == pytest.approx(1.0)


def _agent() -> PrivateDDQNAgent:
    return PrivateDDQNAgent(
        platform_id="P1",
        config=replace(DDQNConfig(), hidden_dims=(8,)),
        initialization_seed=1,
        exploration_seed=2,
        replay_seed=3,
    )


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
