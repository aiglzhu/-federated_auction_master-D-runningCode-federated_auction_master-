"""Regression coverage for WAIT under the platform ordered return."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from config import DDQNConfig, synthetic_experiment_config
from env.Domain import ParcelAction
from flta.DDQN import (
    DDQNDecisionItem,
    EncodedDecisionState,
    PrivateDDQNAgent,
)
from training.Experiment import ExperimentMethod, build_experiment_runtime
from training.Trainer import _PendingDDQNBatch


def test_repeated_waits_chain_through_ordered_tails() -> None:
    first = _item("parcel-a", "frame-1", ParcelAction.WAIT, 0.1)
    second = _item("parcel-a", "frame-2", ParcelAction.WAIT, 0.2)
    third = _state("frame-3", 0.3)

    first_batch = _pending(first)
    first_batch.resolve_tail(
        next_state=second.state,
        next_parcel_id="parcel-a",
        done=False,
    )
    second_batch = _pending(second)
    second_batch.resolve_tail(
        next_state=third,
        next_parcel_id="parcel-a",
        done=False,
    )

    first_transition = first_batch.finalize(normalization_scale=10.0).transitions[
        0
    ]
    second_transition = second_batch.finalize(
        normalization_scale=10.0
    ).transitions[0]
    # WAIT owns no same-parcel special successor: every batch tail points at
    # the next nonempty platform batch, and the physical span is discounted.
    assert first_transition.successor_parcel_id == "parcel-a"
    assert second_transition.successor_parcel_id == "parcel-a"
    assert first_transition.next_state == second.state
    assert second_transition.next_state == third
    assert first_transition.bootstrap_steps == 1
    assert second_transition.bootstrap_steps == 1


def test_real_training_replay_uses_ordered_return_successors(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLTA_PROFILE", "1")
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    runtime = build_experiment_runtime(
        config=config,
        method=ExperimentMethod.FLTA,
    )
    try:
        trainer = runtime.trainer
        assert trainer is not None
        assert runtime.flta is not None
        trainer.run_episode(seed=config.master_seed, explore=True, learning=True)
        waits = tuple(
            transition
            for agent in runtime.ddqn_agents.values()
            for batch in agent.replay.state_dict()["storage"]
            if batch is not None
            for transition in batch.transitions
            if transition.item.action is ParcelAction.WAIT
            and not transition.done
        )
        assert waits
        # WAIT has no parcel-ID special case: every nonterminal transition
        # carries an ordered successor, and same-frame hops are undiscounted.
        assert all(
            transition.successor_parcel_id is not None
            for transition in waits
        )
        assert all(
            transition.bootstrap_steps == 0
            for transition in waits
            if transition.next_state is not None
            and transition.next_state.decision_frame_id
            == transition.item.state.decision_frame_id
        )
        profile = trainer.performance_profile
        counts = profile["counts"]
        assert counts["decision_batches"] > 0
        assert counts["state_encodings"] == counts["action_selections"]
        assert counts.get("bootstrap_state_encodings", 0) == 0
        assert counts["replay_batches_completed"] >= 0
        assert counts.get("q_argmax", 0) >= 0
        assert counts.get("cpu_conversions", 0) >= 0
        assert profile["timings_ms"]["trainer_step"] >= 0.0
    finally:
        runtime.close()


def test_bootstrap_state_encoding_does_not_advance_rng_clock_or_environment(
    tmp_path,
) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    runtime = build_experiment_runtime(
        config=config,
        method=ExperimentMethod.FLTA,
    )
    try:
        trainer = runtime.trainer
        assert trainer is not None
        assert runtime.flta is not None
        trainer.start_episode(seed=config.master_seed, explore=True, learning=True)
        observations = runtime.environment.observe()
        histories = trainer._require_active_histories()
        builds = trainer._build_contexts(
            observations=observations,
            release_histories={
                platform_id: histories[platform_id].snapshot()
                for platform_id in config.platform_ids
            },
        )
        rng_before = {
            platform_id: str(
                runtime.ddqn_agents[platform_id]
                .exploration_rng.bit_generator.state
            )
            for platform_id in config.platform_ids
        }
        clock_before = {
            platform_id: runtime.ddqn_agents[platform_id].environment_steps
            for platform_id in config.platform_ids
        }
        world_revision_before = runtime.environment.world_revision
        for platform_id in config.platform_ids:
            states = runtime.flta.policy_for(platform_id).encode_states(
                builds[platform_id].context
            )
        assert rng_before == {
            platform_id: str(
                runtime.ddqn_agents[platform_id]
                .exploration_rng.bit_generator.state
            )
            for platform_id in config.platform_ids
        }
        assert clock_before == {
            platform_id: runtime.ddqn_agents[platform_id].environment_steps
            for platform_id in config.platform_ids
        }
        assert runtime.environment.world_revision == world_revision_before
        while not runtime.environment.done:
            trainer.step()
        trainer.finish_episode()
    finally:
        runtime.close()


def test_wait_prior_changes_training_behavior_only() -> None:
    config = replace(
        DDQNConfig(),
        hidden_dims=(8,),
        epsilon_start=0.0,
        epsilon_end=0.0,
        wait_optimistic_prior_cost_amount=0.0,
        wait_optimistic_prior_decay_batches=10,
    )
    agent = PrivateDDQNAgent(
        platform_id="P1",
        config=config,
        initialization_seed=1,
        exploration_seed=2,
        replay_seed=3,
    )
    with torch.no_grad():
        for parameter in agent.online_network.parameters():
            parameter.zero_()
        agent.online_network.output_layer.bias.copy_(
            torch.tensor((-0.1, -1.0, -0.2))
        )
    state = _state(
        "frame-1",
        0.1,
        local_observation=(0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
    )
    with torch.no_grad():
        raw_before = agent.online_network(
            torch.tensor((state.local_observation,)),
            torch.empty((1, 0)),
            torch.tensor((state.federated_embedding,)),
        ).clone()
    action = agent.select_action(
        local_observation=state.local_observation,
        own_release_history=state.own_release_history,
        federated_embedding=state.federated_embedding,
        action_mask=state.action_mask,
        explore=True,
    )
    evaluation_action = agent.select_action(
        local_observation=state.local_observation,
        own_release_history=state.own_release_history,
        federated_embedding=state.federated_embedding,
        action_mask=state.action_mask,
        explore=False,
    )
    with torch.no_grad():
        raw_after = agent.online_network(
            torch.tensor((state.local_observation,)),
            torch.empty((1, 0)),
            torch.tensor((state.federated_embedding,)),
        ).clone()

    assert action is ParcelAction.WAIT
    assert evaluation_action is ParcelAction.LOCAL
    assert torch.equal(raw_before, raw_after)
    diagnostics = agent.wait_prior_diagnostics
    assert diagnostics["wait_prior_applied_count"] == 1
    assert diagnostics["wait_prior_action_flip_count"] == 1
    assert diagnostics["mean_wait_prior_weight"] == pytest.approx(1.0)


def test_wait_prior_decay_and_checkpoint_restore_are_clocked_by_batches() -> None:
    config = replace(
        DDQNConfig(),
        wait_optimistic_prior_decay_batches=2,
    )
    agent = PrivateDDQNAgent(
        platform_id="P1",
        config=config,
        initialization_seed=1,
        exploration_seed=2,
        replay_seed=3,
    )
    assert agent.wait_optimistic_prior_weight == pytest.approx(1.0)
    for _ in range(2):
        agent.select_action(
            local_observation=(0.0,) * config.local_feature_dim,
            own_release_history=(),
            federated_embedding=(0.0,) * config.federated_embedding_dim,
            action_mask=(True, True, True),
            explore=True,
        )
    assert agent.wait_optimistic_prior_weight == pytest.approx(0.0)
    checkpoint = agent.checkpoint_state()
    restored = PrivateDDQNAgent(
        platform_id="P1",
        config=config,
        initialization_seed=99,
        exploration_seed=98,
        replay_seed=97,
    )
    restored.load_checkpoint_state(checkpoint)
    assert restored.wait_optimistic_prior_weight == pytest.approx(0.0)
    assert restored.local_value_reference == pytest.approx(
        agent.local_value_reference
    )


def test_wait_prior_uses_the_maximum_configured_cold_start_amount() -> None:
    config = replace(
        DDQNConfig(),
        wait_optimistic_prior_cold_start_amount=12.0,
        warmup_transitions=10,
    )
    agent = PrivateDDQNAgent(
        platform_id="P1",
        config=config,
        initialization_seed=1,
        exploration_seed=2,
        replay_seed=3,
    )

    assert agent.local_value_reference == pytest.approx(12.0 / 20.0)


def _pending(item: DDQNDecisionItem) -> _PendingDDQNBatch:
    return _PendingDDQNBatch(
        platform_id="P1",
        decision_frame_id=item.state.decision_frame_id,
        behavior_federated_round_id=0,
        behavior_federated_model_version=0,
        items=(item,),
        raw_item_economic_amounts=[0.0],
        raw_item_action_penalty_amounts=[0.0],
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


def _state(
    frame: str,
    value: float,
    *,
    local_observation: tuple[float, ...] | None = None,
) -> EncodedDecisionState:
    return EncodedDecisionState(
        platform_id="P1",
        local_observation=(value,) * 6
        if local_observation is None
        else local_observation,
        own_release_history=(),
        federated_embedding=(value,),
        action_mask=(True, True, True),
        environment_time_s=0,
        decision_frame_id=frame,
        behavior_federated_round_id=0,
        behavior_federated_model_version=0,
    )
