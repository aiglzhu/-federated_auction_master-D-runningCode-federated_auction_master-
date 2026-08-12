from __future__ import annotations

import pytest
import torch

from config import DDQNConfig
from env.Domain import (
    CandidateAction,
    CandidateParticipationObservation,
    DecisionFrameRef,
    FrozenFederatedEmbedding,
    PublicParcelDescriptor,
    ServingAssignmentReceipt,
)
from flta.CandidateDDQN import CandidateDDQNAgent


def _config() -> DDQNConfig:
    return DDQNConfig(
        local_feature_dim=6,
        release_history_dim=3,
        federated_embedding_dim=2,
        hidden_dims=(8,),
        batch_size=1,
        replay_capacity=8,
        warmup_transitions=0,
        epsilon_start=1.0,
        epsilon_end=1.0,
        epsilon_decay_steps=10,
        target_sync_interval_steps=1,
    )


def _frame(frame_id: str = "frame-1") -> DecisionFrameRef:
    return DecisionFrameRef(
        environment_id="env-1",
        episode_id="episode-1",
        decision_frame_id=frame_id,
        current_time_s=100,
    )


def _observation(
    token: str,
    *,
    platform_id: str = "P2",
) -> CandidateParticipationObservation:
    return CandidateParticipationObservation(
        frame=_frame(),
        platform_id=platform_id,
        public_descriptor=PublicParcelDescriptor(
            parcel_token=token,
            obfuscated_region_id="R1",
            fare_amount=12.0,
            decision_frame_id="frame-1",
        ),
        total_available_vehicle_count=2,
        regional_available_vehicle_count=1,
    )


def _agent(
    platform_id: str = "P2",
    *,
    federated_client: object | None = None,
) -> CandidateDDQNAgent:
    return CandidateDDQNAgent(
        platform_id=platform_id,
        config=_config(),
        simulation_end_time_s=1_000,
        fleet_size=4,
        fare_scale=12.0,
        federated_input_dim=14,
        initialization_seed=11,
        exploration_seed=12,
        replay_seed=13,
        federated_client=federated_client,
    )


def test_candidate_action_mask_and_replay_are_platform_private() -> None:
    p2 = _agent("P2")
    p3 = _agent("P3")
    for agent in (p2, p3):
        agent.begin_episode(
            environment_id="env-1",
            episode_id="episode-1",
            explore=False,
            federated_round_id=0,
            federated_model_version=0,
        )

    assert p2.select_action(
        state=p2.encode_observation(_observation("lot-1")),
        action_mask=(True, False),
    ) is CandidateAction.SKIP
    assert p2.select_action(
        state=p2.encode_observation(_observation("lot-1")),
        action_mask=(False, True),
    ) is CandidateAction.BID

    records = p2.record_behavior_batch(
        (_observation("lot-1"),),
        (CandidateAction.SKIP,),
    )
    transitions = p2.attribute_terminal_transitions(
        records=records,
        serving_receipts=(),
    )
    p2.remember_batch(transitions)

    assert len(p2.replay) == 1
    assert len(p3.replay) == 0
    assert p2.online_network.output_layer.out_features == 2


def test_only_winning_bid_receives_serving_utility_and_is_idempotent() -> None:
    agent = _agent()
    agent.begin_episode(
        environment_id="env-1",
        episode_id="episode-1",
        explore=False,
        federated_round_id=0,
        federated_model_version=0,
    )
    observations = tuple(
        _observation(token)
        for token in ("skip", "loser", "winner")
    )
    records = agent.record_behavior_batch(
        observations,
        (
            CandidateAction.SKIP,
            CandidateAction.BID,
            CandidateAction.BID,
        ),
    )
    receipt = ServingAssignmentReceipt(
        assignment_id="assignment-1",
        parcel_token="winner",
        serving_platform_id="P2",
        vehicle_id="P2-EV1",
        winner_utility_amount=3.5,
        cooperation_fee_amount=5.0,
        committed_time_s=100,
    )

    transitions = agent.attribute_terminal_transitions(
        records=records,
        serving_receipts=(receipt,),
    )
    agent.remember_batch(transitions)
    agent.remember_batch(transitions)

    assert tuple(item.reward_amount for item in transitions) == (
        0.0,
        0.0,
        3.5,
    )
    assert transitions[-1].assignment_id == "assignment-1"
    assert len(agent.replay) == 3


def test_candidate_checkpoint_round_trips_replay_and_rng() -> None:
    first = _agent()
    first.begin_episode(
        environment_id="env-1",
        episode_id="episode-1",
        explore=False,
        federated_round_id=0,
        federated_model_version=0,
    )
    records = first.record_behavior_batch(
        (_observation("lot-1"),),
        (CandidateAction.SKIP,),
    )
    first.remember_batch(
        first.attribute_terminal_transitions(
            records=records,
            serving_receipts=(),
        )
    )
    first.end_episode("episode-1")
    checkpoint = first.checkpoint_state()
    restored = _agent()
    restored.load_checkpoint_state(checkpoint)

    assert restored.checkpoint_state()["replay"] == checkpoint["replay"]
    assert (
        restored.exploration_rng.bit_generator.state
        == first.exploration_rng.bit_generator.state
    )
    assert torch.equal(
        restored.online_network.output_layer.weight,
        first.online_network.output_layer.weight,
    )


def test_candidate_policy_uses_only_safe_local_and_locked_fl_embedding() -> None:
    class _Client:
        platform_id = "P2"
        active_round_id = 2
        active_model_version = 3

        def knowledge_embeddings(
            self,
            features: dict[str, tuple[float, ...]],
        ) -> dict[str, FrozenFederatedEmbedding]:
            assert tuple(features) == ("lot-1",)
            assert len(features["lot-1"]) == 14
            return {
                "lot-1": FrozenFederatedEmbedding(
                    federated_round_id=2,
                    federated_model_version=3,
                    values=(0.25, 0.75),
                )
            }

    agent = _agent(federated_client=_Client())
    agent.begin_episode(
        environment_id="env-1",
        episode_id="episode-1",
        explore=False,
        federated_round_id=2,
        federated_model_version=3,
    )

    (decision,) = agent.decide_batch((_observation("lot-1"),))
    state = agent.encoded_state_for(
        decision_frame_id="frame-1",
        parcel_token="lot-1",
    )

    assert decision.action in {CandidateAction.SKIP, CandidateAction.BID}
    assert state.federated_embedding == (0.25, 0.75)
    assert state.local_observation[:4] == pytest.approx(
        (1.0, 0.1, 0.5, 0.5)
    )
    assert not hasattr(state, "foreign_location")
