from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from config import DDQNConfig, ExperimentConfig
from env.Domain import (
    BoundaryTransitionAdjustment,
    DecisionOutcome,
    DecisionOutcomeCode,
    ParcelAction,
    ReleaseResolution,
)
from flta.DDQN import (
    DDQNDecisionItem,
    DDQNReplayBatch,
    DDQNTransition,
    EncodedDecisionState,
    ParcelTransitionAssembler,
    PrivateDDQNAgent,
    PrivateQNetwork,
    ReplayBuffer,
)
from utility import double_dqn_target


_MISSING = object()


def _config(**changes: object) -> DDQNConfig:
    base = DDQNConfig(
        local_feature_dim=4,
        release_history_dim=2,
        federated_embedding_dim=3,
        hidden_dims=(8,),
        gamma=0.5,
        learning_rate=1e-2,
        batch_size=2,
        replay_capacity=20,
        warmup_transitions=0,
        epsilon_start=0.0,
        epsilon_end=0.0,
        epsilon_decay_steps=10,
        target_sync_interval_steps=2,
        gradient_clip_norm=5.0,
        max_replay_version_age=1,
    )
    return replace(base, **changes)


def _state(
    *,
    platform_id: str = "P1",
    value: float = 0.0,
    action_mask: tuple[bool, bool, bool] = (True, True, True),
    frame_id: str = "frame-1",
    time_s: int = 0,
    round_id: int = 0,
    model_version: int = 0,
) -> EncodedDecisionState:
    return EncodedDecisionState(
        platform_id=platform_id,
        local_observation=(value,) * 4,
        own_release_history=(value,) * 2,
        federated_embedding=(value,) * 3,
        action_mask=action_mask,
        environment_time_s=time_s,
        decision_frame_id=frame_id,
        behavior_federated_round_id=round_id,
        behavior_federated_model_version=model_version,
    )


def _transition(
    *,
    platform_id: str = "P1",
    parcel_id: str = "parcel-1",
    value: float = 0.0,
    reward: float = 1.0,
    action: ParcelAction = ParcelAction.WAIT,
    done: bool = False,
    model_version: int = 0,
) -> DDQNTransition:
    next_mask = (False, False, False) if done else (True, True, True)
    return DDQNTransition(
        platform_id=platform_id,
        parcel_id=parcel_id,
        local_observation=(value,) * 4,
        own_release_history=(value,) * 2,
        federated_embedding=(value,) * 3,
        action=action,
        reward_amount=reward,
        next_local_observation=(value + 1.0,) * 4,
        next_own_release_history=(value + 1.0,) * 2,
        next_federated_embedding=(value + 1.0,) * 3,
        done=done,
        action_mask=(True, True, True),
        next_action_mask=next_mask,
        environment_time_s=0,
        decision_frame_id="frame-1",
        behavior_federated_round_id=0,
        behavior_federated_model_version=model_version,
    )


def _item(
    *,
    parcel_id: str = "parcel-1",
    value: float = 0.0,
    action: ParcelAction = ParcelAction.WAIT,
    state: EncodedDecisionState | None = None,
) -> DDQNDecisionItem:
    return DDQNDecisionItem(
        parcel_id=parcel_id,
        state=state or _state(value=value),
        action=action,
    )


def _replay_batch(
    *,
    platform_id: str = "P1",
    frame_id: str = "frame-1",
    reward: float = 1.0,
    done: bool = False,
    items: tuple[DDQNDecisionItem, ...] | None = None,
    next_state: EncodedDecisionState | None = None,
    model_version: int = 0,
) -> DDQNReplayBatch:
    copied_items = items or (_item(),)
    return DDQNReplayBatch(
        platform_id=platform_id,
        decision_frame_id=frame_id,
        behavior_federated_round_id=0,
        behavior_federated_model_version=model_version,
        items=copied_items,
        reward_amount=reward,
        next_state=(
            None
            if done
            else next_state
            or _state(
                platform_id=platform_id,
                value=1.0,
                frame_id="frame-2",
                time_s=20,
                model_version=model_version,
            )
        ),
        done=done,
    )


def test_active_federated_behavior_version_is_read_only() -> None:
    agent = PrivateDDQNAgent(
        platform_id="P1",
        config=_config(),
        initialization_seed=1,
        exploration_seed=2,
        replay_seed=3,
    )

    agent.activate_federated_version(
        federated_round_id=2,
        federated_model_version=3,
    )

    assert agent.active_federated_round_id == 2
    assert agent.active_federated_model_version == 3


def _agent(
    *,
    platform_id: str = "P1",
    config: DDQNConfig | None = None,
    seed_offset: int = 0,
) -> PrivateDDQNAgent:
    return PrivateDDQNAgent(
        platform_id=platform_id,
        config=config or _config(),
        initialization_seed=11 + seed_offset,
        exploration_seed=22 + seed_offset,
        replay_seed=33 + seed_offset,
        device="cpu",
    )


def _parameters(module: torch.nn.Module) -> tuple[torch.Tensor, ...]:
    return tuple(
        parameter.detach().clone() for parameter in module.parameters()
    )


def _assert_parameters_equal(
    first: tuple[torch.Tensor, ...],
    second: tuple[torch.Tensor, ...],
) -> None:
    assert len(first) == len(second)
    assert all(
        torch.equal(left, right)
        for left, right in zip(first, second, strict=True)
    )


def test_q_network_has_exactly_three_outputs() -> None:
    network = PrivateQNetwork(_config())

    output = network(
        torch.zeros((5, 4)),
        torch.zeros((5, 2)),
        torch.zeros((5, 3)),
    )

    assert output.shape == (5, 3)


def test_double_dqn_target_matches_manual_legal_action_calculation() -> None:
    next_online_q = torch.tensor(
        ((1.0, 100.0, 2.0), (9.0, 4.0, 3.0)),
        requires_grad=True,
    )
    next_target_q = torch.tensor(
        ((10.0, 20.0, 30.0), (7.0, 8.0, 9.0)),
        requires_grad=True,
    )
    rewards = torch.tensor((1.0, 5.0))
    dones = torch.tensor((False, True))
    masks = torch.tensor(
        ((True, False, True), (False, False, False))
    )

    targets = double_dqn_target(
        reward=rewards,
        done=dones,
        gamma=0.5,
        online_next_q=next_online_q,
        target_next_q=next_target_q,
        next_action_mask=masks,
    )

    assert torch.equal(targets, torch.tensor((16.0, 5.0)))
    assert targets.requires_grad is False


def test_target_network_has_no_gradient_and_legal_argmax_masks_actions() -> None:
    agent = _agent(
        config=_config(
            epsilon_start=0.0,
            epsilon_end=0.0,
        )
    )
    with torch.no_grad():
        for parameter in agent.online_network.parameters():
            parameter.zero_()
        agent.online_network.output_layer.bias.copy_(
            torch.tensor((1.0, 100.0, 2.0))
        )

    action = agent.select_action(
        local_observation=(0.0,) * 4,
        own_release_history=(0.0,) * 2,
        federated_embedding=(0.0,) * 3,
        action_mask=(True, False, True),
        explore=False,
    )

    assert action is ParcelAction.RELEASE
    assert all(
        parameter.requires_grad is False and parameter.grad is None
        for parameter in agent.target_network.parameters()
    )


def test_batch_action_selection_matches_serial_and_uses_one_forward() -> None:
    batch_agent = _agent()
    serial_agent = _agent(seed_offset=99)
    serial_agent.load_checkpoint_state(batch_agent.checkpoint_state())
    states = (
        _state(value=0.0),
        _state(value=0.5, action_mask=(True, False, True)),
        _state(value=1.0, action_mask=(False, True, True)),
    )
    forward_calls = 0

    def count_forward(
        _module: torch.nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        _output: torch.Tensor,
    ) -> None:
        nonlocal forward_calls
        forward_calls += 1

    handle = batch_agent.online_network.register_forward_hook(
        count_forward
    )
    try:
        batched = batch_agent.select_actions_batch(
            states,
            explore=False,
        )
    finally:
        handle.remove()
    serial = tuple(
        serial_agent.select_action(
            local_observation=state.local_observation,
            own_release_history=state.own_release_history,
            federated_embedding=state.federated_embedding,
            action_mask=state.action_mask,
            explore=False,
        )
        for state in states
    )

    assert batched == serial
    assert forward_calls == 1


def test_batch_exploration_consumes_the_same_per_item_rng_stream_as_serial() -> None:
    config = _config(
        epsilon_start=0.8,
        epsilon_end=0.2,
        epsilon_decay_steps=20,
    )
    batch_agent = _agent(config=config)
    serial_agent = _agent(config=config, seed_offset=99)
    serial_agent.load_checkpoint_state(batch_agent.checkpoint_state())
    states = tuple(
        _state(
            value=index / 10,
            action_mask=(True, index % 2 == 0, True),
        )
        for index in range(8)
    )

    batched = batch_agent.select_actions_batch(states, explore=True)
    serial = tuple(
        serial_agent.select_action(
            local_observation=state.local_observation,
            own_release_history=state.own_release_history,
            federated_embedding=state.federated_embedding,
            action_mask=state.action_mask,
            explore=True,
        )
        for state in states
    )

    assert batched == serial
    assert batch_agent.environment_steps == serial_agent.environment_steps
    assert (
        batch_agent.exploration_rng.bit_generator.state
        == serial_agent.exploration_rng.bit_generator.state
    )


def test_replay_is_platform_private_and_rejects_foreign_batch() -> None:
    p1 = ReplayBuffer(
        platform_id="P1",
        capacity=4,
        seed=1,
    )
    p2 = ReplayBuffer(
        platform_id="P2",
        capacity=4,
        seed=2,
    )

    p1.append(_replay_batch())

    assert len(p1) == 1
    assert len(p2) == 0
    with pytest.raises(ValueError, match="platform"):
        p2.append(_replay_batch())


def test_replay_batch_requires_common_behavior_and_terminal_contract() -> None:
    with pytest.raises(ValueError, match="must share platform, frame, and version"):
        _replay_batch(
            items=(
                _item(parcel_id="p-1"),
                _item(
                    parcel_id="p-2",
                    state=_state(frame_id="other-frame"),
                ),
            ),
        )
    with pytest.raises(ValueError, match="terminal replay batch"):
        DDQNReplayBatch(
            platform_id="P1",
            decision_frame_id="frame-1",
            behavior_federated_round_id=0,
            behavior_federated_model_version=0,
            items=(_item(),),
            reward_amount=0.0,
            next_state=_state(frame_id="frame-2"),
            done=True,
        )
    with pytest.raises(ValueError, match="nonterminal replay batch requires"):
        DDQNReplayBatch(
            platform_id="P1",
            decision_frame_id="frame-1",
            behavior_federated_round_id=0,
            behavior_federated_model_version=0,
            items=(_item(),),
            reward_amount=0.0,
            next_state=None,
            done=False,
        )


def test_next_state_may_use_the_next_batch_federated_version() -> None:
    batch = _replay_batch(
        next_state=_state(
            frame_id="frame-2",
            round_id=1,
            model_version=1,
        ),
    )

    assert batch.next_state is not None
    assert batch.next_state.behavior_federated_model_version == 1


def test_optimize_weights_completed_batches_equally_not_items() -> None:
    agent = _agent(config=_config(batch_size=2, warmup_transitions=0))
    with torch.no_grad():
        for parameter in agent.online_network.parameters():
            parameter.zero_()
        for parameter in agent.target_network.parameters():
            parameter.zero_()
    agent.remember_batches(
        (
            _replay_batch(
                done=True,
                reward=2.0,
                items=(
                    _item(parcel_id="p-1"),
                    _item(parcel_id="p-2"),
                ),
            ),
            _replay_batch(
                frame_id="frame-2",
                done=True,
                reward=4.0,
                items=(
                    _item(
                        parcel_id="p-3",
                        state=_state(frame_id="frame-2"),
                    ),
                ),
            ),
        )
    )

    stats = agent.optimize()

    assert stats is not None
    # Huber(0, 2)=1.5 and Huber(0, 4)=3.5; batch means are then averaged.
    assert stats.loss_amount == pytest.approx(2.5)
    assert stats.mean_target_amount == pytest.approx(3.0)


def test_agents_have_no_network_optimizer_replay_or_rng_alias() -> None:
    config = _config()
    p1 = _agent(platform_id="P1", config=config)
    p2 = _agent(platform_id="P2", config=config, seed_offset=100)

    assert p1.online_network is not p2.online_network
    assert p1.target_network is not p2.target_network
    assert p1.optimizer is not p2.optimizer
    assert p1.replay is not p2.replay
    assert p1.exploration_rng is not p2.exploration_rng
    assert p1.replay.rng is not p2.replay.rng
    assert all(
        left is not right
        for left, right in zip(
            p1.online_network.parameters(),
            p2.online_network.parameters(),
            strict=True,
        )
    )


def test_p1_update_cannot_change_p2_or_cross_value_parameters() -> None:
    p1 = _agent(platform_id="P1")
    p2 = _agent(platform_id="P2", seed_offset=100)
    cross_value = torch.nn.Linear(3, 2)
    p2_before = _parameters(p2.online_network)
    cross_before = _parameters(cross_value)
    for index in range(4):
        p1.remember_batch(
            _replay_batch(
                items=(_item(parcel_id=f"p-{index}", value=float(index)),),
            )
        )

    stats = p1.optimize()

    assert stats is not None
    _assert_parameters_equal(
        p2_before,
        _parameters(p2.online_network),
    )
    _assert_parameters_equal(cross_before, _parameters(cross_value))
    ddqn_before_cross_update = _parameters(p1.online_network)
    optimizer = torch.optim.SGD(cross_value.parameters(), lr=0.1)
    optimizer.zero_grad(set_to_none=True)
    cross_value(torch.ones((1, 3))).sum().backward()
    optimizer.step()
    _assert_parameters_equal(
        ddqn_before_cross_update,
        _parameters(p1.online_network),
    )


@pytest.mark.parametrize(
    ("action", "outcome_code"),
    (
        (ParcelAction.WAIT, DecisionOutcomeCode.WAIT_CONTINUES),
        (ParcelAction.RELEASE, DecisionOutcomeCode.RELEASE_PENDING),
    ),
)
def test_wait_and_release_no_winner_remain_nonterminal(
    action: ParcelAction,
    outcome_code: DecisionOutcomeCode,
) -> None:
    assembler = ParcelTransitionAssembler(platform_id="P1")
    assembler.begin(
        parcel_id="parcel-1",
        state=_state(),
        action=action,
    )

    transition = assembler.resolve(
        outcome=DecisionOutcome(
            parcel_id="parcel-1",
            origin_platform_id="P1",
            action=action,
            outcome_code=outcome_code,
            reward_amount=0.0,
            done=False,
        ),
        next_state=_state(
            value=1.0,
            frame_id="frame-2",
            time_s=20,
        ),
    )

    assert transition.action is action
    assert transition.done is False


@pytest.mark.parametrize(
    ("action", "outcome_code"),
    (
        (ParcelAction.LOCAL, DecisionOutcomeCode.LOCAL_COMMITTED),
        (
            ParcelAction.RELEASE,
            DecisionOutcomeCode.CROSS_SERVICE_COMPLETED,
        ),
    ),
)
def test_assignment_outcomes_are_terminal(
    action: ParcelAction,
    outcome_code: DecisionOutcomeCode,
) -> None:
    assembler = ParcelTransitionAssembler(platform_id="P1")
    assembler.begin(
        parcel_id="parcel-1",
        state=_state(),
        action=action,
    )

    transition = assembler.resolve(
        outcome=DecisionOutcome(
            parcel_id="parcel-1",
            origin_platform_id="P1",
            action=action,
            outcome_code=outcome_code,
            reward_amount=3.0,
            done=True,
        ),
        next_state=_state(
            value=1.0,
            action_mask=(False, False, False),
            frame_id="frame-2",
            time_s=20,
        ),
    )

    assert transition.done is True
    assert transition.reward_amount == 3.0


def test_release_transition_waits_for_cross_service_completion() -> None:
    assembler = ParcelTransitionAssembler(platform_id="P1")
    assembler.begin(
        parcel_id="parcel-1",
        state=_state(),
        action=ParcelAction.RELEASE,
    )
    assert assembler.pending_count == 1
    transition = assembler.preview_resolve_release(
        resolution=ReleaseResolution(
            parcel_id="parcel-1",
            origin_platform_id="P1",
            outcome_code=DecisionOutcomeCode.CROSS_SERVICE_COMPLETED,
            reward_amount=3.0,
            resolved_time_s=40,
            assignment_id="assignment-1",
        ),
        next_state=_state(
            value=1.0,
            action_mask=(False, False, False),
            frame_id="frame-3",
            time_s=40,
        ),
    )
    assembler.commit_resolutions(("parcel-1",))

    assert transition.action is ParcelAction.RELEASE
    assert transition.done is True
    assert transition.reward_amount == 3.0
    assert assembler.pending_count == 0


@pytest.mark.parametrize(
    ("action", "adjustment_code", "penalty"),
    (
        (ParcelAction.WAIT, DecisionOutcomeCode.EXPIRED, -10.0),
    ),
)
def test_boundary_penalty_backfills_original_action_without_fake_action(
    action: ParcelAction,
    adjustment_code: DecisionOutcomeCode,
    penalty: float,
) -> None:
    assembler = ParcelTransitionAssembler(platform_id="P1")
    assembler.begin(
        parcel_id="parcel-1",
        state=_state(),
        action=action,
    )

    transition = assembler.resolve(
        outcome=DecisionOutcome(
            parcel_id="parcel-1",
            origin_platform_id="P1",
            action=action,
            outcome_code=(
                DecisionOutcomeCode.WAIT_CONTINUES
                if action is ParcelAction.WAIT
                else DecisionOutcomeCode.RELEASE_PENDING
            ),
            reward_amount=1.0,
            done=False,
        ),
        adjustment=BoundaryTransitionAdjustment(
            parcel_id="parcel-1",
            origin_platform_id="P1",
            outcome_code=adjustment_code,
            reward_adjustment_amount=penalty,
            done=True,
        ),
        next_state=_state(
            value=1.0,
            action_mask=(False, False, False),
            frame_id="frame-2",
            time_s=20,
        ),
    )

    assert transition.action is action
    assert transition.done is True
    assert transition.reward_amount == pytest.approx(1.0 + penalty)
    assert assembler.pending_count == 0


def test_replay_keeps_frozen_embedding_and_prunes_old_versions() -> None:
    replay = ReplayBuffer(
        platform_id="P1",
        capacity=4,
        seed=3,
    )
    mutable_embedding = [1.0, 2.0, 3.0]
    batch = _replay_batch(
        items=(
            _item(
                state=replace(
                    _state(),
                    federated_embedding=mutable_embedding,  # type: ignore[arg-type]
                )
            ),
        ),
    )
    replay.append(batch)
    replay.append(
        _replay_batch(
            items=(
                _item(
                    parcel_id="new",
                    state=_state(model_version=2),
                ),
            ),
            model_version=2,
        )
    )
    mutable_embedding[0] = 999.0

    replay.discard_older_than(1)
    sampled = replay.sample(1)[0]

    assert len(replay) == 1
    assert sampled.items[0].parcel_id == "new"
    assert sampled.items[0].state.federated_embedding == (0.0, 0.0, 0.0)


def test_target_sync_occurs_only_on_configured_optimization_step() -> None:
    agent = _agent(config=_config(target_sync_interval_steps=2))
    for index in range(4):
        agent.remember_batch(
            _replay_batch(
                items=(_item(parcel_id=f"p-{index}", value=float(index)),),
            )
        )
    initial_target = _parameters(agent.target_network)

    first = agent.optimize()
    target_after_first = _parameters(agent.target_network)
    second = agent.optimize()

    assert first is not None and first.target_synced is False
    _assert_parameters_equal(initial_target, target_after_first)
    assert second is not None and second.target_synced is True
    _assert_parameters_equal(
        _parameters(agent.online_network),
        _parameters(agent.target_network),
    )


def test_fixed_seeds_reproduce_actions_updates_and_checkpoint(
    tmp_path: Path,
) -> None:
    config = _config(
        epsilon_start=1.0,
        epsilon_end=1.0,
    )
    first = _agent(config=config)
    second = _agent(config=config)
    first_actions = tuple(
        first.select_action(
            local_observation=(0.0,) * 4,
            own_release_history=(0.0,) * 2,
            federated_embedding=(0.0,) * 3,
            action_mask=(True, True, True),
            explore=True,
        )
        for _ in range(8)
    )
    second_actions = tuple(
        second.select_action(
            local_observation=(0.0,) * 4,
            own_release_history=(0.0,) * 2,
            federated_embedding=(0.0,) * 3,
            action_mask=(True, True, True),
            explore=True,
        )
        for _ in range(8)
    )
    for index in range(4):
        item = _replay_batch(
            items=(_item(parcel_id=f"p-{index}", value=float(index)),),
        )
        first.remember_batch(item)
        second.remember_batch(item)

    first_stats = first.optimize()
    second_stats = second.optimize()
    checkpoint = tmp_path / "p1-ddqn.pt"
    assert first.checkpoint_state()["schema_version"] == 2
    first.save_checkpoint(checkpoint)
    restored = _agent(config=config, seed_offset=999)
    restored.load_checkpoint(checkpoint)

    assert first_actions == second_actions
    assert first_stats == second_stats
    _assert_parameters_equal(
        _parameters(first.online_network),
        _parameters(second.online_network),
    )
    _assert_parameters_equal(
        _parameters(first.online_network),
        _parameters(restored.online_network),
    )
    assert restored.optimization_steps == first.optimization_steps
    assert restored.environment_steps == first.environment_steps
    assert len(restored.replay) == len(first.replay)


@pytest.mark.parametrize(
    "invalid_schema_version",
    (_MISSING, True, 0, 1, 3),
    ids=("missing", "bool", "zero", "old", "unknown"),
)
def test_ddqn_checkpoint_schema_is_rejected_before_state_mutation(
    invalid_schema_version: object,
) -> None:
    source = _agent()
    source.remember_batch(_replay_batch())
    source.select_action(
        local_observation=(0.0,) * 4,
        own_release_history=(0.0,) * 2,
        federated_embedding=(0.0,) * 3,
        action_mask=(True, True, True),
        explore=True,
    )
    source.activate_federated_version(
        federated_round_id=7,
        federated_model_version=8,
    )
    state = source.checkpoint_state()
    if invalid_schema_version is _MISSING:
        del state["schema_version"]
    else:
        state["schema_version"] = invalid_schema_version

    target = _agent(seed_offset=999)
    online_before = _parameters(target.online_network)
    target_before = _parameters(target.target_network)
    rng_before = str(target.exploration_rng.bit_generator.state)

    with pytest.raises(ValueError, match="checkpoint schema"):
        target.load_checkpoint_state(state)

    _assert_parameters_equal(
        online_before,
        _parameters(target.online_network),
    )
    _assert_parameters_equal(
        target_before,
        _parameters(target.target_network),
    )
    assert str(target.exploration_rng.bit_generator.state) == rng_before
    assert target.environment_steps == 0
    assert target.optimization_steps == 0
    assert target.active_federated_round_id == 0
    assert target.active_federated_model_version == 0
    assert len(target.replay) == 0


def test_from_experiment_config_uses_separate_seed_domains() -> None:
    config = replace(
        ExperimentConfig(),
        ddqn=_config(),
    )

    p1 = PrivateDDQNAgent.from_experiment_config(
        platform_id="P1",
        experiment_config=config,
        device="cpu",
    )
    p2 = PrivateDDQNAgent.from_experiment_config(
        platform_id="P2",
        experiment_config=config,
        device="cpu",
    )

    assert not np.array_equal(
        next(p1.online_network.parameters()).detach().numpy(),
        next(p2.online_network.parameters()).detach().numpy(),
    )
