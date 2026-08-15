"""Regression coverage for delayed per-item DDQN economic credit."""

from __future__ import annotations

from math import fsum
from pathlib import Path

import pytest

from config import synthetic_experiment_config
from env.Domain import ParcelAction
from flta.DDQN import DDQNDecisionItem, EncodedDecisionState
from training.Experiment import ExperimentMethod, build_experiment_runtime
from training.Trainer import _PendingDDQNBatch, _PendingDDQNCohorts


def test_synthetic_episode_reconciles_direct_credit_and_non_action_profit(
    tmp_path: Path,
) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    runtime = build_experiment_runtime(
        config=config,
        method=ExperimentMethod.FLTA,
    )
    release_decisions: set[str] = set()
    release_attributions: dict[str, str] = {}
    completed_releases: dict[str, str] = {}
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
            for batch in step.action_batches.values():
                release_decisions.update(
                    decision.parcel_id
                    for decision in batch.decisions
                    if decision.action is ParcelAction.RELEASE
                )
            for platform_result in step.joint_result.platform_results.values():
                for attribution in platform_result.item_economic_attributions:
                    if attribution.action is ParcelAction.RELEASE:
                        release_attributions[attribution.parcel_id] = (
                            attribution.assignment_id
                        )
                for resolution in platform_result.release_resolutions:
                    if resolution.assignment_id is not None:
                        completed_releases[resolution.parcel_id] = (
                            resolution.assignment_id
                        )
        result = trainer.finish_episode()

        direct_release_total = 0.0
        non_action_profit_total = 0.0
        for platform_id, agent in runtime.ddqn_agents.items():
            replay_state = agent.replay.state_dict()
            batches = tuple(
                batch
                for batch in replay_state["storage"]
                if batch is not None
            )
            transitions = tuple(
                transition
                for batch in batches
                for transition in batch.transitions
            )
            local_direct = fsum(
                transition.raw_item_economic_amount
                for transition in transitions
                if transition.item.action is ParcelAction.LOCAL
            )
            release_direct = fsum(
                transition.raw_item_economic_amount
                for transition in transitions
                if transition.item.action is ParcelAction.RELEASE
            )
            breakdown = result.platform_profit_breakdowns[platform_id]
            assert local_direct == pytest.approx(
                breakdown.local_utility_amount
            )
            assert release_direct == pytest.approx(
                breakdown.origin_cross_utility_amount
            )
            assert fsum(
                (
                    local_direct,
                    release_direct,
                    result.non_action_platform_profit_totals[
                        platform_id
                    ],
                )
            ) == pytest.approx(result.platform_profit_totals[platform_id])
            assert result.economic_reconciliation_errors[
                platform_id
            ] == pytest.approx(0.0)
            assert all(
                not hasattr(transition, "raw_tail_residual_amount")
                for transition in transitions
            )
            direct_release_total += release_direct
            non_action_profit_total += result.non_action_platform_profit_totals[
                platform_id
            ]
    finally:
        runtime.close()

    assert release_attributions
    assert set(release_attributions) <= release_decisions
    assert completed_releases == release_attributions
    assert direct_release_total > 0.0
    assert non_action_profit_total > 0.0


def test_serving_profit_never_enters_any_own_action_credit() -> None:
    release = _item("released", "frame-1", ParcelAction.RELEASE, 0.1)
    current = _item("current", "frame-2", ParcelAction.WAIT, 0.2)
    old = _cohort((release,))
    current_cohort = _cohort((current,))
    cohorts = _PendingDDQNCohorts(
        cohorts=[old, current_cohort],
        release_items_by_parcel_id={"released": old},
    )

    # The old cohort gets its next physical state before a later assignment.
    old.resolve_tail(
        next_state=current.state,
        next_parcel_id="current",
        done=False,
    )
    old.resolve_item(parcel_id="released", amount=7.0)
    del cohorts.release_items_by_parcel_id["released"]
    cohorts.attributed_release_assignment_ids_by_parcel[
        "released"
    ] = "assignment-1"
    # Serving-side/non-origin economics are accounted by the platform ledger,
    # never by the current WAIT or the old RELEASE item.
    current_cohort.resolve_wait_successor(
        parcel_id="current",
        next_state=None,
        done=True,
    )

    release_replay = old.finalize(normalization_scale=10.0)
    current_replay = current_cohort.finalize(normalization_scale=10.0)
    assert release_replay.transitions[0].raw_item_economic_amount == 7.0
    assert release_replay.transitions[0].reward_amount == pytest.approx(0.7)
    assert release_replay.transitions[0].next_state == current.state
    assert current_replay.transitions[0].raw_item_economic_amount == 0.0
    assert current_replay.transitions[0].reward_amount == pytest.approx(0.0)
    assert current_replay.transitions[0].done is True
    assert current_replay.physical_span_steps == 1


def test_release_expiry_resolves_zero_without_changing_internal_successor() -> None:
    released = _item("released", "frame-1", ParcelAction.RELEASE, 0.1)
    waited = _item("waited", "frame-1", ParcelAction.WAIT, 0.2)
    later = _state("frame-2", 0.3)
    cohort = _cohort((released, waited))

    # Expiry is a zero direct reward, while WAIT keeps its own successor.
    cohort.resolve_item(parcel_id="released", amount=0.0)
    cohort.resolve_wait_successor(
        parcel_id="waited",
        next_state=later,
        done=False,
    )
    replay = cohort.finalize(normalization_scale=10.0)

    assert tuple(
        transition.raw_item_economic_amount
        for transition in replay.transitions
    ) == (0.0, 0.0)
    assert replay.transitions[0].next_state == waited.state
    assert replay.transitions[1].next_state == later
    assert replay.transitions[1].successor_parcel_id == "waited"


def _cohort(items: tuple[DDQNDecisionItem, ...]) -> _PendingDDQNBatch:
    return _PendingDDQNBatch(
        platform_id="P1",
        decision_frame_id=items[0].state.decision_frame_id,
        behavior_federated_round_id=0,
        behavior_federated_model_version=0,
        items=items,
        raw_item_economic_amounts=[
            None if item.action is ParcelAction.RELEASE else 0.0
            for item in items
        ],
        raw_item_action_penalty_amounts=[0.0 for _item in items],
        physical_span_steps=1,
        empty_frame_count=0,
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
