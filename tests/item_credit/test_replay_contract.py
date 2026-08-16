"""Lean regression tests for item-level physical-batch DDQN replay."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from config import DDQNConfig
from env.Domain import ParcelAction
from flta.DDQN import (
    DDQNDecisionItem,
    DDQNItemTransition,
    DDQNReplayBatch,
    EncodedDecisionState,
    PrivateDDQNAgent,
)
from training.Trainer import _PendingDDQNBatch
from utility import double_dqn_target


def test_replay_batch_keeps_item_owned_successors_without_tail_residual() -> None:
    first = _item(
        parcel_id="parcel-1",
        frame="frame-1",
        value=0.1,
        action=ParcelAction.LOCAL,
    )
    second = _item(
        parcel_id="parcel-2",
        frame="frame-1",
        value=0.2,
        action=ParcelAction.RELEASE,
    )
    future = _state(frame="frame-2", value=0.3)
    batch = DDQNReplayBatch(
        platform_id="P1",
        decision_frame_id="frame-1",
        behavior_federated_round_id=0,
        behavior_federated_model_version=0,
        transitions=(
            DDQNItemTransition(
                item=first,
                reward_amount=0.25,
                next_state=second.state,
                done=False,
                raw_item_economic_amount=2.5,
                successor_parcel_id="parcel-2",
            ),
            DDQNItemTransition(
                item=second,
                reward_amount=-0.5,
                next_state=future,
                done=False,
                raw_item_economic_amount=-1.0,
                successor_parcel_id="future-parcel",
            ),
        ),
    )

    assert batch.items == (first, second)
    assert batch.reward_amount == pytest.approx(-0.25)
    assert batch.raw_economic_total == pytest.approx(1.5)
    assert batch.next_state == future
    assert batch.done is False

    invalid_wait = _item(
        parcel_id="wait-parcel",
        frame="frame-1",
        value=0.4,
    )
    ordered_wait = (
        DDQNItemTransition(
            item=invalid_wait,
            reward_amount=0.0,
            next_state=future,
            done=False,
            successor_parcel_id="other-parcel",
        )
    )
    assert ordered_wait.successor_parcel_id == "other-parcel"

    with pytest.raises(ValueError, match="ordered return"):
        DDQNReplayBatch(
            platform_id="P1",
            decision_frame_id="frame-1",
            behavior_federated_round_id=0,
            behavior_federated_model_version=0,
            transitions=(
                DDQNItemTransition(
                    item=first,
                    reward_amount=0.0,
                    next_state=second.state,
                    done=False,
                    successor_parcel_id="wrong-parcel",
                ),
                DDQNItemTransition(
                    item=second,
                    reward_amount=0.0,
                    next_state=future,
                    done=False,
                    successor_parcel_id="future-parcel",
                ),
            ),
        )


def test_terminal_batch_ends_only_at_tail() -> None:
    item = _item(parcel_id="parcel-1", frame="frame-1", value=0.1)
    batch = DDQNReplayBatch(
        platform_id="P1",
        decision_frame_id="frame-1",
        behavior_federated_round_id=0,
        behavior_federated_model_version=0,
        transitions=(
            DDQNItemTransition(
                item=item,
                reward_amount=0.0,
                next_state=None,
                done=True,
            ),
        ),
    )

    assert batch.done is True
    assert batch.next_state is None


def test_trainer_places_batch_economics_on_the_tail_item() -> None:
    first = _item(
        parcel_id="parcel-1",
        frame="frame-1",
        value=0.1,
        action=ParcelAction.LOCAL,
    )
    second = _item(
        parcel_id="parcel-2",
        frame="frame-1",
        value=0.2,
        action=ParcelAction.RELEASE,
    )
    future = _state(frame="frame-2", value=0.3)

    # The whole platform batch economics (LOCAL + RELEASE origin credit) sit
    # on the tail item; earlier items carry zero immediate reward and inherit
    # the same batch return through the undiscounted ordered chain.
    batch = _PendingDDQNBatch(
        platform_id="P1",
        decision_frame_id="frame-1",
        behavior_federated_round_id=0,
        behavior_federated_model_version=0,
        items=(first, second),
        raw_item_economic_amounts=[0.0, 3.0],
        raw_item_action_penalty_amounts=[0.0, -2.0],
        physical_span_steps=1,
        empty_frame_count=0,
    )
    batch.resolve_tail(
        next_state=future,
        next_parcel_id="future-parcel",
        done=False,
    )
    replay = batch.finalize(
        normalization_scale=10.0,
    )

    assert tuple(item.reward_amount for item in replay.transitions) == (
        0.0,
        0.1,
    )
    assert tuple(
        item.raw_item_economic_amount for item in replay.transitions
    ) == (0.0, 3.0)
    assert replay.raw_economic_total == 3.0
    assert replay.raw_action_penalty_total == -2.0
    assert replay.raw_learning_reward_total == 1.0
    assert replay.transitions[0].next_state == second.state
    assert replay.transitions[1].next_state == future
    assert replay.transitions[0].successor_parcel_id == "parcel-2"
    assert replay.transitions[0].bootstrap_steps == 0
    assert replay.transitions[1].successor_parcel_id == "future-parcel"
    assert replay.transitions[1].bootstrap_steps == 1


def test_wait_penalty_sits_on_batch_tail_and_not_economic_profit() -> None:
    waited = _item(parcel_id="parcel-wait", frame="frame-1", value=0.1)
    batch = _PendingDDQNBatch(
        platform_id="P1",
        decision_frame_id="frame-1",
        behavior_federated_round_id=0,
        behavior_federated_model_version=0,
        items=(waited,),
        raw_item_economic_amounts=[0.0],
        raw_item_action_penalty_amounts=[-0.5],
        physical_span_steps=1,
        empty_frame_count=0,
    )
    batch.resolve_tail(
        next_state=_state(frame="frame-2", value=0.2),
        next_parcel_id="parcel-wait",
        done=False,
    )

    replay = batch.finalize(normalization_scale=20.0)

    transition = replay.transitions[0]
    # WAIT=-0.5 is a batch-level policy penalty: it rides the platform tail
    # transition and never enters the economic profit ledger.
    assert transition.reward_amount == pytest.approx(-0.025)
    assert transition.raw_item_economic_amount == 0.0
    assert transition.raw_action_penalty_amount == -0.5
    assert replay.raw_economic_total == 0.0
    assert replay.raw_action_penalty_total == -0.5
    assert replay.raw_learning_reward_total == -0.5
    assert transition.successor_parcel_id == "parcel-wait"
    assert transition.bootstrap_steps == 1


def test_physical_discount_ignores_item_order_and_uses_elapsed_steps() -> None:
    targets = double_dqn_target(
        reward=torch.tensor((1.0, 1.0)),
        done=torch.tensor((False, False)),
        gamma=0.5,
        bootstrap_steps=torch.tensor((0, 2), dtype=torch.long),
        online_next_q=torch.tensor(((3.0, 2.0, 1.0), (3.0, 2.0, 1.0))),
        target_next_q=torch.tensor(((8.0, 7.0, 6.0), (8.0, 7.0, 6.0))),
        next_action_mask=torch.tensor(((True, True, True), (True, True, True))),
    )

    assert torch.allclose(targets, torch.tensor((9.0, 3.0)))


def test_optimizer_uses_each_item_target_but_weights_physical_batches_equally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = replace(
        DDQNConfig(),
        batch_size=2,
        replay_capacity=4,
        warmup_transitions=2,
        hidden_dims=(4,),
    )
    agent = PrivateDDQNAgent(
        platform_id="P1",
        config=config,
        initialization_seed=1,
        exploration_seed=2,
        replay_seed=3,
    )
    first = _batch(
        frame="frame-1",
        values=(0.1, 0.2),
        rewards=(1.0, 3.0),
    )
    second = _batch(
        frame="frame-2",
        values=(0.3,),
        rewards=(10.0,),
    )
    agent.remember_batches((first, second))
    captured: dict[str, torch.Tensor] = {}

    def target(**kwargs: torch.Tensor | float) -> torch.Tensor:
        reward = kwargs["reward"]
        assert isinstance(reward, torch.Tensor)
        captured["reward"] = reward.detach().cpu()
        steps = kwargs["bootstrap_steps"]
        assert isinstance(steps, torch.Tensor)
        captured["bootstrap_steps"] = steps.detach().cpu()
        return reward

    monkeypatch.setattr("flta.DDQN.double_dqn_target", target)
    stats = agent.optimize()

    assert stats is not None
    assert sorted(captured["reward"].tolist()) == [1.0, 3.0, 10.0]
    assert dict(
        zip(
            captured["reward"].tolist(),
            captured["bootstrap_steps"].tolist(),
            strict=True,
        )
    ) == {1.0: 0, 3.0: 1, 10.0: 1}
    # Batch means are 2 and 10, then averaged. Flattened item weighting would
    # instead produce 14 / 3 and fail this assertion.
    assert stats.mean_target_amount == pytest.approx(6.0)


def _batch(
    *,
    frame: str,
    values: tuple[float, ...],
    rewards: tuple[float, ...],
) -> DDQNReplayBatch:
    assert values and len(values) == len(rewards)
    items = tuple(
        _item(
            parcel_id=f"{frame}-{index}",
            frame=frame,
            value=value,
            action=ParcelAction.LOCAL,
        )
        for index, value in enumerate(values)
    )
    future = _state(frame=f"{frame}-next", value=0.9)
    return DDQNReplayBatch(
        platform_id="P1",
        decision_frame_id=frame,
        behavior_federated_round_id=0,
        behavior_federated_model_version=0,
        transitions=tuple(
            DDQNItemTransition(
                item=item,
                reward_amount=rewards[index],
                next_state=(
                    future
                    if index == len(items) - 1
                    else items[index + 1].state
                ),
                done=False,
                successor_parcel_id=(
                    "future-parcel"
                    if index == len(items) - 1
                    else items[index + 1].parcel_id
                ),
                bootstrap_steps=(1 if index == len(items) - 1 else 0),
            )
            for index, item in enumerate(items)
        ),
    )


def _item(
    *,
    parcel_id: str,
    frame: str,
    value: float,
    action: ParcelAction = ParcelAction.WAIT,
) -> DDQNDecisionItem:
    return DDQNDecisionItem(
        parcel_id=parcel_id,
        state=_state(frame=frame, value=value),
        action=action,
    )


def _state(*, frame: str, value: float) -> EncodedDecisionState:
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
