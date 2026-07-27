from __future__ import annotations

from dataclasses import replace
from math import sqrt

import pytest
import torch

from config import DDQNConfig, FederatedConfig
from flta.DDQN import PrivateDDQNAgent
from flta.FederatedLearning import (
    CrossValueOutcomeSample,
    FederatedClient,
    FederatedClientUpdate,
    FederatedServer,
    neutral_federated_embedding,
)
from utility import adaptive_fusion_weight


def _config(*, enabled: bool = True) -> FederatedConfig:
    return FederatedConfig(
        enabled=enabled,
        participant_platform_ids=("P1", "P2"),
        round_interval_episodes=1,
        local_epochs=2,
        shared_input_dim=2,
        shared_hidden_dims=(3,),
        shared_embedding_dim=2,
        learning_rate=0.05,
        fusion_beta=2.0,
        fusion_delta=0.25,
        pairwise_mask_provider_name="test-only",
    )


def _federation(
    *,
    enabled: bool = True,
) -> tuple[FederatedServer, dict[str, FederatedClient]]:
    config = _config(enabled=enabled)
    server = FederatedServer(
        config=config,
        initialization_seed=11,
    )
    initial = server.snapshot()
    clients = {
        platform_id: FederatedClient(
            platform_id=platform_id,
            config=config,
            initial_broadcast=initial,
            initialization_seed=20 + index,
        )
        for index, platform_id in enumerate(
            config.participant_platform_ids
        )
    }
    return server, clients


def _sample(
    platform_id: str,
    *,
    features: tuple[float, float] = (0.2, 0.8),
    matched: bool = True,
    origin_utility: float = 0.4,
) -> CrossValueOutcomeSample:
    return CrossValueOutcomeSample(
        platform_id=platform_id,
        authorized_features=features,
        matched=matched,
        normalized_origin_utility=origin_utility,
        normalized_clearing_payment=0.3,
        normalized_waiting_delay=0.1,
        normalized_cross_return=0.5,
        normalized_policy_change=0.2,
    )


def _clone_state(
    state: dict[str, torch.Tensor] | object,
) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().clone()
        for name, tensor in dict(state).items()  # type: ignore[arg-type]
    }


def _assert_state_equal(
    left: dict[str, torch.Tensor] | object,
    right: dict[str, torch.Tensor] | object,
) -> None:
    left_state = dict(left)  # type: ignore[arg-type]
    right_state = dict(right)  # type: ignore[arg-type]
    assert left_state.keys() == right_state.keys()
    assert all(
        torch.equal(left_state[name], right_state[name])
        for name in left_state
    )


def _state_distance(
    left: dict[str, torch.Tensor] | object,
    right: dict[str, torch.Tensor] | object,
) -> float:
    left_state = dict(left)  # type: ignore[arg-type]
    right_state = dict(right)  # type: ignore[arg-type]
    squared = sum(
        float(
            torch.sum(
                (left_state[name] - right_state[name]).double().square()
            )
        )
        for name in left_state
    )
    return sqrt(squared)


def test_clients_own_distinct_models_heads_optimizers_and_local_updates() -> None:
    server, clients = _federation()
    p1 = clients["P1"]
    p2 = clients["P2"]

    assert p1.behavior_network is not p2.behavior_network
    assert p1.behavior_network.shared_backbone is not (
        p2.behavior_network.shared_backbone
    )
    assert p1.behavior_network.private_calibration_head is not (
        p2.behavior_network.private_calibration_head
    )
    assert p1.optimizer is not p2.optimizer
    assert all(
        left is not right
        for left, right in zip(
            p1.behavior_network.parameters(),
            p2.behavior_network.parameters(),
            strict=True,
        )
    )

    p2_shared_before = _clone_state(
        p2.behavior_network.shared_state_dict()
    )
    p2_private_before = _clone_state(
        p2.behavior_network.private_state_dict()
    )
    round_spec = server.begin_round()
    assert round_spec is not None
    p1.prepare_round(round_spec)
    p2.prepare_round(round_spec)
    p1.train_local((_sample("P1"),))
    p2.train_local(())

    _assert_state_equal(
        p2.behavior_network.shared_state_dict(),
        p2_shared_before,
    )
    _assert_state_equal(
        p2.behavior_network.private_state_dict(),
        p2_private_before,
    )


def test_weighted_global_delta_and_personalized_fusion_match_manual_math() -> None:
    server, clients = _federation()
    base = server.snapshot()
    round_spec = server.begin_round()
    assert round_spec is not None

    samples = {
        "P1": (
            _sample("P1", origin_utility=0.8),
            _sample(
                "P1",
                features=(0.9, 0.1),
                matched=False,
                origin_utility=-0.2,
            ),
        ),
        "P2": (_sample("P2", origin_utility=0.1),),
    }
    updates = []
    pretraining_states = {}
    private_before = {}
    private_local_end = {}
    embeddings_before = {}
    for platform_id, client in clients.items():
        pretraining_states[platform_id] = _clone_state(
            client.behavior_network.shared_state_dict()
        )
        private_before[platform_id] = _clone_state(
            client.behavior_network.private_state_dict()
        )
        embeddings_before[platform_id] = client.knowledge_embedding(
            (0.4, 0.6)
        )
        client.prepare_round(round_spec)
        client.train_local(samples[platform_id])
        assert client._working_network is not None
        private_local_end[platform_id] = _clone_state(
            client._working_network.private_state_dict()
        )
        updates.append(client.build_update())

    broadcast = server.aggregate(tuple(reversed(updates)))
    total_samples = sum(update.sample_count for update in updates)
    for name, base_tensor in base.shared_state.items():
        expected_delta = sum(
            (
                update.weighted_shared_delta[name]
                for update in updates
            ),
            torch.zeros_like(base_tensor),
        ) / total_samples
        assert torch.allclose(
            broadcast.shared_state[name],
            base_tensor + expected_delta,
        )
    assert broadcast.model_version == base.model_version + 1

    for platform_id, client in clients.items():
        update = next(
            item for item in updates
            if item.platform_id == platform_id
        )
        local_end = {
            name: (
                base.shared_state[name]
                + update.weighted_shared_delta[name]
                / update.sample_count
            )
            for name in base.shared_state
        }
        expected_distance = _state_distance(
            pretraining_states[platform_id],
            base.shared_state,
        )
        expected_alpha = adaptive_fusion_weight(
            expected_distance,
            beta=_config().fusion_beta,
            delta=_config().fusion_delta,
        )

        stats = client.accept_broadcast(broadcast)
        assert stats.pretraining_parameter_distance == pytest.approx(
            expected_distance
        )
        assert stats.global_fusion_weight == pytest.approx(expected_alpha)
        assert client.has_pending_activation
        _assert_state_equal(
            client.behavior_network.shared_state_dict(),
            pretraining_states[platform_id],
        )
        assert client.knowledge_embedding(
            (0.4, 0.6)
        ) == embeddings_before[platform_id]
        client.activate_pending()
        for name in local_end:
            expected = (
                (1.0 - expected_alpha) * local_end[name]
                + expected_alpha * broadcast.shared_state[name]
            )
            assert torch.allclose(
                client.behavior_network.shared_state_dict()[name],
                expected,
            )
        assert any(
            not torch.equal(
                client.behavior_network.private_state_dict()[name],
                private_before[platform_id][name],
            )
            for name in private_before[platform_id]
        )
        _assert_state_equal(
            client.behavior_network.private_state_dict(),
            private_local_end[platform_id],
        )
        assert client.active_round_id == broadcast.round_id
        assert client.active_model_version == broadcast.model_version
        assert client.knowledge_embedding(
            (0.4, 0.6)
        ).federated_model_version == broadcast.model_version


def test_fusion_distance_uses_pretraining_personalized_and_current_global() -> None:
    server, clients = _federation()

    first_spec = server.begin_round()
    assert first_spec is not None
    first_updates = []
    for platform_id, client in clients.items():
        client.prepare_round(first_spec)
        client.train_local(
            (
                _sample(
                    platform_id,
                    origin_utility=(
                        0.8 if platform_id == "P1" else -0.8
                    ),
                ),
            )
        )
        first_updates.append(client.build_update())
    first_broadcast = server.aggregate(tuple(first_updates))
    for client in clients.values():
        client.accept_broadcast(first_broadcast)
        client.activate_pending()

    p1 = clients["P1"]
    personalized_before = _clone_state(
        p1.behavior_network.shared_state_dict()
    )
    global_before = server.snapshot()
    expected_distance = _state_distance(
        personalized_before,
        global_before.shared_state,
    )
    second_spec = server.begin_round()
    assert second_spec is not None
    second_updates = []
    second_local_end = {}
    for platform_id, client in clients.items():
        client.prepare_round(second_spec)
        client.train_local(
            (
                _sample(
                    platform_id,
                    features=(0.95, 0.05),
                    origin_utility=0.95,
                ),
            )
        )
        assert client._working_network is not None
        second_local_end[platform_id] = _clone_state(
            client._working_network.shared_state_dict()
        )
        second_updates.append(client.build_update())
    p1_update = next(
        update
        for update in second_updates
        if update.platform_id == "P1"
    )
    for name in global_before.shared_state:
        expected_weighted_delta = (
            second_local_end["P1"][name]
            - global_before.shared_state[name]
        ) * p1_update.sample_count
        assert torch.allclose(
            p1_update.weighted_shared_delta[name],
            expected_weighted_delta,
        )
    assert any(
        not torch.allclose(
            p1_update.weighted_shared_delta[name]
            / p1_update.sample_count,
            second_local_end["P1"][name]
            - personalized_before[name],
        )
        for name in global_before.shared_state
    )
    second_broadcast = server.aggregate(tuple(second_updates))

    stats = p1.accept_broadcast(second_broadcast)

    assert expected_distance > 0
    assert stats.pretraining_parameter_distance == pytest.approx(
        expected_distance
    )


def test_all_zero_sample_round_is_model_noop_without_version_increment() -> None:
    server, clients = _federation()
    before = server.snapshot()
    before_clients = {
        platform_id: _clone_state(
            client.behavior_network.shared_state_dict()
        )
        for platform_id, client in clients.items()
    }
    round_spec = server.begin_round()
    assert round_spec is not None
    updates = []
    for client in clients.values():
        client.prepare_round(round_spec)
        stats = client.train_local(())
        assert stats.sample_count == 0
        updates.append(client.build_update())

    broadcast = server.aggregate(tuple(updates))

    assert broadcast.round_id == before.round_id + 1
    assert broadcast.model_version == before.model_version
    _assert_state_equal(broadcast.shared_state, before.shared_state)
    for platform_id, client in clients.items():
        fusion = client.accept_broadcast(broadcast)
        assert fusion.model_updated is False
        assert not client.has_pending_activation
        _assert_state_equal(
            client.behavior_network.shared_state_dict(),
            before_clients[platform_id],
        )
        assert client.active_round_id == broadcast.round_id
        assert client.active_model_version == before.model_version


def test_server_rejects_missing_duplicate_stale_and_future_updates() -> None:
    server, clients = _federation()
    round_spec = server.begin_round()
    assert round_spec is not None
    updates = []
    for platform_id, client in clients.items():
        client.prepare_round(round_spec)
        client.train_local((_sample(platform_id),))
        updates.append(client.build_update())

    with pytest.raises(ValueError, match="participant"):
        server.aggregate((updates[0],))
    with pytest.raises(ValueError, match="duplicate"):
        server.aggregate((updates[0], updates[0]))
    with pytest.raises(ValueError, match="base model version"):
        server.aggregate(
            (
                replace(
                    updates[0],
                    base_model_version=(
                        updates[0].base_model_version + 1
                    ),
                ),
                updates[1],
            )
        )
    with pytest.raises(ValueError, match="round"):
        server.aggregate(
            (
                replace(
                    updates[0],
                    round_id=updates[0].round_id + 1,
                ),
                updates[1],
            )
        )

    broadcast = server.aggregate(tuple(updates))
    assert broadcast.model_version == 1
    with pytest.raises(RuntimeError, match="active round"):
        server.aggregate(tuple(updates))


def test_server_rejects_nonshared_shape_dtype_and_subclass_payloads() -> None:
    server, clients = _federation()
    round_spec = server.begin_round()
    assert round_spec is not None
    updates = []
    for platform_id, client in clients.items():
        client.prepare_round(round_spec)
        client.train_local((_sample(platform_id),))
        updates.append(client.build_update())
    first = updates[0]
    first_name = next(iter(first.weighted_shared_delta))

    extra_key = dict(first.weighted_shared_delta)
    extra_key["private_calibration_head.weight"] = torch.zeros(1)
    with pytest.raises(ValueError, match="keys"):
        server.aggregate(
            (
                replace(first, weighted_shared_delta=extra_key),
                updates[1],
            )
        )

    wrong_shape = dict(first.weighted_shared_delta)
    wrong_shape[first_name] = torch.zeros(
        first.weighted_shared_delta[first_name].numel() + 1,
        dtype=first.weighted_shared_delta[first_name].dtype,
    )
    with pytest.raises(ValueError, match="shape"):
        server.aggregate(
            (
                replace(first, weighted_shared_delta=wrong_shape),
                updates[1],
            )
        )

    wrong_dtype = dict(first.weighted_shared_delta)
    wrong_dtype[first_name] = wrong_dtype[first_name].double()
    with pytest.raises(ValueError, match="dtype"):
        server.aggregate(
            (
                replace(first, weighted_shared_delta=wrong_dtype),
                updates[1],
            )
        )

    class LeakyClientUpdate(FederatedClientUpdate):
        pass

    leaky = LeakyClientUpdate(
        platform_id=first.platform_id,
        round_id=first.round_id,
        base_model_version=first.base_model_version,
        sample_count=first.sample_count,
        weighted_shared_delta=first.weighted_shared_delta,
    )
    object.__setattr__(leaky, "raw_transition", {"secret": "private"})
    with pytest.raises(TypeError, match="only client update"):
        server.aggregate((leaky, updates[1]))

    forged = object.__new__(FederatedClientUpdate)
    object.__setattr__(forged, "platform_id", first.platform_id)
    object.__setattr__(forged, "round_id", first.round_id)
    object.__setattr__(
        forged,
        "base_model_version",
        first.base_model_version,
    )
    object.__setattr__(forged, "sample_count", first.sample_count)
    object.__setattr__(
        forged,
        "weighted_shared_delta",
        dict(first.weighted_shared_delta),
    )
    with pytest.raises(TypeError, match="FrozenTensorMap"):
        server.aggregate((forged, updates[1]))

    object.__setattr__(
        forged,
        "weighted_shared_delta",
        first.weighted_shared_delta,
    )
    object.__setattr__(forged, "sample_count", True)
    with pytest.raises(ValueError, match="sample_count"):
        server.aggregate((forged, updates[1]))

    assert server.aggregate(tuple(updates)).model_version == 1


def test_client_rejects_forged_version_and_false_noop_broadcasts() -> None:
    server, clients = _federation()
    round_spec = server.begin_round()
    assert round_spec is not None
    updates = []
    for client in clients.values():
        client.prepare_round(round_spec)
        client.train_local(())
        updates.append(client.build_update())
    server.aggregate(tuple(updates))
    canonical = server.snapshot()
    p1 = clients["P1"]

    forged_version = replace(canonical)
    object.__setattr__(forged_version, "model_version", 999)
    with pytest.raises(ValueError, match="model version"):
        p1.accept_broadcast(forged_version)

    changed_state = dict(canonical.shared_state)
    first_name = next(iter(changed_state))
    changed_state[first_name] = changed_state[first_name] + 1.0
    false_noop = replace(canonical, shared_state=changed_state)
    with pytest.raises(ValueError, match="no-op broadcast changed"):
        p1.accept_broadcast(false_noop)

    forged_nested = replace(canonical)
    object.__setattr__(
        forged_nested,
        "shared_state",
        dict(canonical.shared_state),
    )
    with pytest.raises(TypeError, match="FrozenTensorMap"):
        p1.accept_broadcast(forged_nested)

    accepted = p1.accept_broadcast(canonical)
    assert accepted.model_updated is False
    assert p1.active_round_id == canonical.round_id


def test_failed_local_input_validation_does_not_poison_round_retry() -> None:
    server, clients = _federation()
    round_spec = server.begin_round()
    assert round_spec is not None
    client = clients["P1"]
    client.prepare_round(round_spec)
    bad_sample = _sample("P1")
    object.__setattr__(
        bad_sample,
        "authorized_features",
        (1e300, 0.5),
    )

    with pytest.raises(ValueError, match="float32"):
        client.train_local((bad_sample,))

    stats = client.train_local((_sample("P1"),))
    update = client.build_update()
    assert stats.sample_count == 1
    assert update.sample_count == 1


def test_federation_never_changes_private_ddqn_parameters() -> None:
    server, clients = _federation()
    ddqn_config = DDQNConfig(
        local_feature_dim=2,
        release_history_dim=2,
        federated_embedding_dim=2,
        hidden_dims=(4,),
        batch_size=1,
        replay_capacity=2,
        warmup_transitions=0,
    )
    ddqn_agents = {
        platform_id: PrivateDDQNAgent(
            platform_id=platform_id,
            config=ddqn_config,
            initialization_seed=100 + index,
            exploration_seed=200 + index,
            replay_seed=300 + index,
        )
        for index, platform_id in enumerate(("P1", "P2"))
    }
    q_before = {
        platform_id: _clone_state(agent.online_network.state_dict())
        for platform_id, agent in ddqn_agents.items()
    }
    target_before = {
        platform_id: _clone_state(agent.target_network.state_dict())
        for platform_id, agent in ddqn_agents.items()
    }

    round_spec = server.begin_round()
    assert round_spec is not None
    updates = []
    for platform_id, client in clients.items():
        client.prepare_round(round_spec)
        client.train_local((_sample(platform_id),))
        updates.append(client.build_update())
    broadcast = server.aggregate(tuple(updates))
    for client in clients.values():
        client.accept_broadcast(broadcast)
        client.activate_pending()

    for platform_id, agent in ddqn_agents.items():
        _assert_state_equal(agent.online_network.state_dict(), q_before[platform_id])
        _assert_state_equal(
            agent.target_network.state_dict(),
            target_before[platform_id],
        )
    assert all(
        "private" not in name and "head" not in name
        for name in broadcast.shared_state
    )


def test_broadcast_models_have_equal_values_without_object_alias() -> None:
    server, clients = _federation()
    round_spec = server.begin_round()
    assert round_spec is not None
    updates = []
    for platform_id, client in clients.items():
        client.prepare_round(round_spec)
        client.train_local(())
        updates.append(client.build_update())
    broadcast = server.aggregate(tuple(updates))
    for client in clients.values():
        client.accept_broadcast(broadcast)
        assert not client.has_pending_activation

    p1_params = tuple(
        clients["P1"].behavior_network.shared_backbone.parameters()
    )
    p2_params = tuple(
        clients["P2"].behavior_network.shared_backbone.parameters()
    )
    assert all(
        torch.equal(left, right)
        for left, right in zip(p1_params, p2_params, strict=True)
    )
    assert all(
        left is not right
        and left.data_ptr() != right.data_ptr()
        for left, right in zip(p1_params, p2_params, strict=True)
    )


def test_knowledge_embedding_is_frozen_versioned_and_validates_features() -> None:
    server, clients = _federation()
    client = clients["P1"]
    snapshot = server.snapshot()
    first_name = next(iter(snapshot.shared_state))
    external_tensor = snapshot.shared_state[first_name]
    external_tensor.add_(10_000)

    embedding = client.knowledge_embedding((0.25, 0.75))

    assert not torch.equal(
        external_tensor,
        server.snapshot().shared_state[first_name],
    )
    assert embedding.federated_round_id == 0
    assert embedding.federated_model_version == 0
    assert len(embedding.values) == _config().shared_embedding_dim
    assert all(isinstance(value, float) for value in embedding.values)
    with pytest.raises(ValueError, match="feature dimension"):
        client.knowledge_embedding((0.25,))


def test_disabled_federation_keeps_version_zero_and_local_clients_isolated() -> None:
    server, clients = _federation(enabled=False)
    before = {
        platform_id: _clone_state(
            client.behavior_network.shared_state_dict()
        )
        for platform_id, client in clients.items()
    }

    assert server.begin_round() is None
    assert server.current_round_id == 0
    assert server.model_version == 0
    neutral = neutral_federated_embedding(_config(enabled=False))
    assert neutral.federated_round_id == 0
    assert neutral.federated_model_version == 0
    assert neutral.values == (0.0,) * _config().shared_embedding_dim
    for platform_id, client in clients.items():
        _assert_state_equal(
            client.behavior_network.shared_state_dict(),
            before[platform_id],
        )
        client_embedding = client.knowledge_embedding((0.1, 0.2))
        assert client_embedding.federated_model_version == 0
        assert client_embedding.values == neutral.values
