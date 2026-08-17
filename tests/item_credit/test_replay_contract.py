"""Regression tests for the batch-shared DDQN replay and optimizer contract."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as functional

from config import DDQNConfig
from env.Domain import ParcelAction
from flta.DDQN import (
    DDQNDecisionItem,
    DDQNReplayBatch,
    EncodedDecisionState,
    PrivateDDQNAgent,
)
from utility import double_dqn_target as real_double_dqn_target


def test_replay_batch_is_one_shared_transition_envelope() -> None:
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
        items=(first, second),
        reward_amount=-0.25,
        next_state=future,
        done=False,
        raw_local_cost_total=2.0,
        raw_cross_payment_total=0.5,
        raw_lost_fare_total=0.0,
    )

    assert batch.items == (first, second)
    assert batch.reward_amount == pytest.approx(-0.25)
    assert batch.next_state == future
    assert batch.done is False
    assert batch.raw_opportunity_loss_total == pytest.approx(-2.5)
    # The item-owned transition topology was removed by the refactor.
    assert not hasattr(batch, "transitions")


def test_terminal_batch_requires_no_next_state() -> None:
    item = _item(parcel_id="parcel-1", frame="frame-1", value=0.1)
    batch = DDQNReplayBatch(
        platform_id="P1",
        decision_frame_id="frame-1",
        behavior_federated_round_id=0,
        behavior_federated_model_version=0,
        items=(item,),
        reward_amount=0.0,
        next_state=None,
        done=True,
    )

    assert batch.done is True
    assert batch.next_state is None


def test_optimizer_uses_one_shared_target_per_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """§29 C: two batches -> two targets, batch-mean then equal-weight loss."""

    config = replace(
        DDQNConfig(),
        batch_size=2,
        warmup_transitions=2,
        replay_capacity=4,
        hidden_dims=(4,),
    )
    agent = _agent(config)
    scale = 20.0
    batch1 = _batch(
        frame="frame-1",
        values=(0.1, 0.2),
        reward=-3.0 / scale,
        raw_local_cost_total=3.0,
    )
    batch2 = _batch(
        frame="frame-2",
        values=(0.3,),
        reward=-10.0 / scale,
        raw_local_cost_total=10.0,
    )
    agent.remember_batches((batch1, batch2))

    predicted_by_parcel = _predicted_by_parcel(agent, (batch1, batch2))

    spy, captured = _spy_factory()
    monkeypatch.setattr("flta.DDQN.double_dqn_target", spy)
    stats = agent.optimize()

    assert stats is not None
    # The reward tensor is per physical batch, not per parcel item.
    assert captured["reward"].shape == (2,)
    assert captured["targets"].shape == (2,)

    # Ground-truth sampled order comes from the per-batch reward tensor.
    rewards = captured["reward"].tolist()
    batch_by_reward = {batch.reward_amount: batch for batch in (batch1, batch2)}
    sampled = tuple(_match_batch(value, batch_by_reward) for value in rewards)

    # The shared target is broadcast across each batch's items.
    counts = torch.tensor([len(batch.items) for batch in sampled])
    item_targets = captured["targets"].repeat_interleave(counts)
    assert item_targets.shape == (3,)
    # Each batch's items all receive that batch's single shared target.
    offset = 0
    for index, batch in enumerate(sampled):
        chunk = item_targets[offset : offset + len(batch.items)]
        assert torch.all(chunk == captured["targets"][index])
        offset += len(batch.items)
    # The two-item batch's two items are bitwise identical.
    two_item_index = next(
        index for index, batch in enumerate(sampled) if len(batch.items) == 2
    )
    two_item_offset = int(counts[:two_item_index].sum())
    assert torch.equal(
        item_targets[two_item_offset],
        item_targets[two_item_offset + 1],
    )

    predicted = torch.stack(
        [predicted_by_parcel[item.parcel_id] for batch in sampled for item in batch.items]
    )
    expected = _expected_loss_from_predicted(predicted, sampled, captured["targets"])
    assert stats.loss_amount == pytest.approx(float(expected), abs=1e-6)
    assert stats.mean_target_amount == pytest.approx(
        float(captured["targets"].mean()), abs=1e-6
    )


def test_swapping_item_order_does_not_change_batch_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """§29 D: shared target is invariant to in-batch parcel order."""

    config = replace(
        DDQNConfig(),
        batch_size=2,
        warmup_transitions=2,
        replay_capacity=4,
        hidden_dims=(4,),
    )
    agent_a = _agent(config)
    agent_b = _agent(config)
    scale = 20.0
    first = _item(
        parcel_id="frame-1-0",
        frame="frame-1",
        value=0.1,
        action=ParcelAction.LOCAL,
    )
    second = _item(
        parcel_id="frame-1-1",
        frame="frame-1",
        value=0.2,
        action=ParcelAction.RELEASE,
    )
    future = _state(frame="frame-1-next", value=0.9)
    batch1_a = _batch_from_items(
        frame="frame-1",
        items=(first, second),
        reward=-3.0 / scale,
        next_state=future,
    )
    batch1_b = _batch_from_items(
        frame="frame-1",
        items=(second, first),
        reward=-3.0 / scale,
        next_state=future,
    )
    batch2 = _batch(
        frame="frame-2",
        values=(0.3,),
        reward=-10.0 / scale,
        raw_local_cost_total=10.0,
    )
    agent_a.remember_batches((batch1_a, batch2))
    agent_b.remember_batches((batch1_b, batch2))

    spy_a, captured_a = _spy_factory()
    spy_b, captured_b = _spy_factory()
    monkeypatch.setattr("flta.DDQN.double_dqn_target", spy_a)
    agent_a.optimize()
    monkeypatch.setattr("flta.DDQN.double_dqn_target", spy_b)
    agent_b.optimize()

    assert captured_a["reward"].shape == (2,)
    assert captured_b["reward"].shape == (2,)
    # Identical seeding -> identical networks -> bitwise identical targets,
    # regardless of the item order inside batch 1.
    assert torch.equal(captured_a["targets"], captured_b["targets"])
    counts = torch.tensor([2, 1])
    item_targets = captured_a["targets"].repeat_interleave(counts)
    assert torch.equal(item_targets[0], item_targets[1])


def _spy_factory() -> tuple[object, dict[str, torch.Tensor]]:
    captured: dict[str, torch.Tensor] = {}

    def spy(
        *,
        reward: torch.Tensor,
        done: torch.Tensor,
        gamma: float,
        online_next_q: torch.Tensor,
        target_next_q: torch.Tensor,
        next_action_mask: torch.Tensor,
    ) -> torch.Tensor:
        captured["reward"] = reward.detach().cpu()
        result = real_double_dqn_target(
            reward=reward,
            done=done,
            gamma=gamma,
            online_next_q=online_next_q,
            target_next_q=target_next_q,
            next_action_mask=next_action_mask,
        )
        captured["targets"] = result.detach().cpu()
        return result

    return spy, captured


def _expected_loss_from_predicted(
    predicted: torch.Tensor,
    batches: tuple[DDQNReplayBatch, ...],
    batch_targets: torch.Tensor,
) -> torch.Tensor:
    counts = torch.tensor([len(batch.items) for batch in batches])
    item_targets = batch_targets.repeat_interleave(counts)
    item_losses = functional.smooth_l1_loss(
        predicted,
        item_targets,
        reduction="none",
    )
    offsets: list[tuple[int, int]] = []
    offset = 0
    for batch in batches:
        offsets.append((offset, len(batch.items)))
        offset += len(batch.items)
    per_batch = torch.stack(
        [item_losses[start : start + size].mean() for start, size in offsets]
    )
    return per_batch.mean()


def _predicted_by_parcel(
    agent: PrivateDDQNAgent,
    batches: tuple[DDQNReplayBatch, ...],
) -> dict[str, torch.Tensor]:
    items = tuple(item for batch in batches for item in batch.items)
    local = torch.tensor(
        [item.state.local_observation for item in items],
        dtype=torch.float32,
    )
    history = torch.empty((len(items), 0), dtype=torch.float32)
    embedding = torch.tensor(
        [item.state.federated_embedding for item in items],
        dtype=torch.float32,
    )
    actions = torch.tensor(
        [int(item.action) for item in items],
        dtype=torch.long,
    )
    with torch.no_grad():
        q_values = agent.online_network(local, history, embedding)
    predicted = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
    return {
        item.parcel_id: predicted[index].detach().cpu()
        for index, item in enumerate(items)
    }


def _match_batch(
    reward_value: float,
    batch_by_reward: dict[float, DDQNReplayBatch],
) -> DDQNReplayBatch:
    for reward_amount, batch in batch_by_reward.items():
        if abs(reward_value - reward_amount) < 1e-6:
            return batch
    raise AssertionError(f"unexpected reward value: {reward_value!r}")


def _agent(config: DDQNConfig) -> PrivateDDQNAgent:
    return PrivateDDQNAgent(
        platform_id="P1",
        config=config,
        initialization_seed=1,
        exploration_seed=2,
        replay_seed=3,
    )


def _batch(
    *,
    frame: str,
    values: tuple[float, ...],
    reward: float,
    raw_local_cost_total: float = 0.0,
) -> DDQNReplayBatch:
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
    return _batch_from_items(
        frame=frame,
        items=items,
        reward=reward,
        next_state=future,
        raw_local_cost_total=raw_local_cost_total,
    )


def _batch_from_items(
    *,
    frame: str,
    items: tuple[DDQNDecisionItem, ...],
    reward: float,
    next_state: EncodedDecisionState,
    raw_local_cost_total: float = 0.0,
) -> DDQNReplayBatch:
    return DDQNReplayBatch(
        platform_id="P1",
        decision_frame_id=frame,
        behavior_federated_round_id=0,
        behavior_federated_model_version=0,
        items=items,
        reward_amount=reward,
        next_state=next_state,
        done=False,
        raw_local_cost_total=raw_local_cost_total,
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
