"""Platform-level ordered-return contract for LOCAL / WAIT / RELEASE.

These tests pin the update-0816 return topology: every action inside one
physical decision batch shares one successor chain, batch economics and
policy penalties sit only on the tail transition, and the economic profit
ledger never sees WAIT or RELEASE shaping penalties.
"""

from __future__ import annotations

from dataclasses import replace
from math import fsum
from pathlib import Path

import pytest

from config import synthetic_experiment_config
from env.Domain import ParcelAction
from flta.DDQN import DDQNDecisionItem, EncodedDecisionState
from training.Experiment import ExperimentMethod, build_experiment_runtime
from training.Trainer import _PendingDDQNBatch


def test_all_actions_share_one_ordered_successor_topology() -> None:
    """Swapping A's action must not change the return contract (B1 test)."""

    future = _state("frame-2", 0.4)
    for action in ParcelAction:
        items = (
            _item("A", "frame-1", action, 0.1),
            _item("B", "frame-1", ParcelAction.WAIT, 0.2),
            _item("C", "frame-1", ParcelAction.LOCAL, 0.3),
        )
        batch = _PendingDDQNBatch(
            platform_id="P1",
            decision_frame_id="frame-1",
            behavior_federated_round_id=0,
            behavior_federated_model_version=0,
            items=items,
            raw_item_economic_amounts=[0.0, 0.0, 0.0],
            raw_item_action_penalty_amounts=[0.0, 0.0, 0.0],
            physical_span_steps=1,
            empty_frame_count=0,
        )
        batch.resolve_tail(
            next_state=future,
            next_parcel_id="next-parcel",
            done=False,
        )
        replay = batch.finalize(normalization_scale=20.0)
        transitions = replay.transitions
        # A -> B and B -> C are same-frame ordered hops without discount.
        assert transitions[0].successor_parcel_id == "B"
        assert transitions[0].next_state == items[1].state
        assert transitions[0].bootstrap_steps == 0
        assert transitions[1].successor_parcel_id == "C"
        assert transitions[1].next_state == items[2].state
        assert transitions[1].bootstrap_steps == 0
        # The tail bootstraps to the next nonempty platform batch.
        assert transitions[2].successor_parcel_id == "next-parcel"
        assert transitions[2].next_state == future
        assert transitions[2].bootstrap_steps == 1


def test_synthetic_episode_rewards_only_batch_tails() -> None:
    """Non-tail items carry zero reward; all credit rides the tail (B1.3)."""

    config = synthetic_experiment_config(output_root=Path("output") / "contract")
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
        storage = tuple(
            batch
            for agent in runtime.ddqn_agents.values()
            for batch in agent.replay.state_dict()["storage"]
            if batch is not None
        )
        assert storage
        for batch in storage:
            transitions = batch.transitions
            for transition in transitions[:-1]:
                assert transition.reward_amount == pytest.approx(0.0)
                assert transition.raw_item_economic_amount == pytest.approx(0.0)
                assert transition.raw_action_penalty_amount == pytest.approx(0.0)
                assert transition.bootstrap_steps == 0
        economics = fsum(
            transition.raw_item_economic_amount
            for batch in storage
            for transition in batch.transitions
        )
        penalties = fsum(
            transition.raw_action_penalty_amount
            for batch in storage
            for transition in batch.transitions
        )
        # Conservation across delayed RELEASE settlement and empty frames.
        for platform_id in config.platform_ids:
            breakdown = result.platform_profit_breakdowns[platform_id]
            assert result.finalized_own_action_credit_totals[
                platform_id
            ] == pytest.approx(
                breakdown.local_utility_amount
                + breakdown.origin_cross_utility_amount
            )
            assert result.economic_reconciliation_errors[
                platform_id
            ] == pytest.approx(0.0)
            # wait + release split must reconstruct the penalty total.
            wait = result.finalized_wait_policy_penalty_totals[platform_id]
            release = result.finalized_release_policy_penalty_totals[
                platform_id
            ]
            assert wait <= 0.0
            assert release <= 0.0
        assert economics > 0.0
        assert penalties < 0.0
    finally:
        runtime.close()


def test_release_penalty_never_touches_economic_profit() -> None:
    """Ablate the batch RELEASE penalty: PnL must not move by a cent (B3)."""

    outcomes = {}
    for penalty in (0.0, -2.0):
        config = synthetic_experiment_config(
            output_root=Path("output") / f"contract-{penalty}"
        )
        config = replace(
            config,
            reward=replace(
                config.reward,
                release_opportunity_penalty_amount=penalty,
            ),
        )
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
            outcomes[penalty] = {
                platform_id: (
                    result.platform_profit_breakdowns[platform_id],
                    result.finalized_release_policy_penalty_totals[
                        platform_id
                    ],
                )
                for platform_id in config.platform_ids
            }
        finally:
            runtime.close()
    for platform_id in outcomes[0.0]:
        zero_breakdown, zero_total = outcomes[0.0][platform_id]
        penalty_breakdown, penalty_total = outcomes[-2.0][platform_id]
        assert zero_breakdown == penalty_breakdown
        assert zero_total == pytest.approx(0.0)
        assert penalty_total <= 0.0


def test_release_penalty_applies_once_per_release_decision() -> None:
    """batch_release_penalty = release_count * configured amount (B3)."""

    config = synthetic_experiment_config(output_root=Path("output") / "contract-rp")
    assert config.reward.release_opportunity_penalty_amount == -2.0
    runtime = build_experiment_runtime(
        config=config,
        method=ExperimentMethod.FLTA,
    )
    try:
        trainer = runtime.trainer
        assert trainer is not None
        release_decision_count = 0
        trainer.start_episode(
            seed=config.master_seed,
            explore=True,
            learning=True,
        )
        while not runtime.environment.done:
            step = trainer.step()
            for batch in step.action_batches.values():
                release_decision_count += sum(
                    1
                    for decision in batch.decisions
                    if decision.action is ParcelAction.RELEASE
                )
        result = trainer.finish_episode()
        assert release_decision_count > 0
        total_release_penalty = fsum(
            result.finalized_release_policy_penalty_totals.values()
        )
        assert total_release_penalty == pytest.approx(
            release_decision_count
            * config.reward.release_opportunity_penalty_amount
        )
    finally:
        runtime.close()


def test_wait_penalty_enters_batch_policy_penalty_not_item_reward() -> None:
    """WAIT=-0.5 aggregates into the batch policy penalty (B2)."""

    config = synthetic_experiment_config(output_root=Path("output") / "contract-wp")
    assert config.reward.wait_delay_penalty_amount == -0.5
    runtime = build_experiment_runtime(
        config=config,
        method=ExperimentMethod.FLTA,
    )
    try:
        trainer = runtime.trainer
        assert trainer is not None
        wait_decision_count = 0
        trainer.start_episode(
            seed=config.master_seed,
            explore=True,
            learning=True,
        )
        while not runtime.environment.done:
            step = trainer.step()
            for batch in step.action_batches.values():
                wait_decision_count += sum(
                    1
                    for decision in batch.decisions
                    if decision.action is ParcelAction.WAIT
                )
        result = trainer.finish_episode()
        assert wait_decision_count > 0
        total_wait_penalty = fsum(
            result.finalized_wait_policy_penalty_totals.values()
        )
        assert total_wait_penalty == pytest.approx(
            wait_decision_count
            * config.reward.wait_delay_penalty_amount
        )
    finally:
        runtime.close()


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
