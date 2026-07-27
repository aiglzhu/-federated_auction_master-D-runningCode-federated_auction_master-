from __future__ import annotations

from dataclasses import asdict, fields, replace
import json
from math import sqrt
import pickle

import pytest
import torch

from config import DDQNConfig, FederatedConfig
from flta.DDQN import PrivateDDQNAgent
from flta.FederatedLearning import (
    CrossValueOutcomeSample,
    FederatedClient,
    FederatedClientUpdate,
    FederatedContributionReadiness,
    FederatedServer,
    FederatedUploadAuthorization,
    MaskedFederatedClientUpdate,
    neutral_federated_embedding,
)
from flta.Privacy import HMACPairwiseKeyProvider
from utility import adaptive_fusion_weight


def _config(
    *,
    enabled: bool = True,
    secure_aggregation_enabled: bool = False,
    participant_platform_ids: tuple[str, ...] = ("P1", "P2"),
    secure_quantization_scale: int = 1_000_000_000,
) -> FederatedConfig:
    return FederatedConfig(
        enabled=enabled,
        secure_aggregation_enabled=secure_aggregation_enabled,
        participant_platform_ids=participant_platform_ids,
        round_interval_episodes=1,
        local_epochs=2,
        shared_input_dim=2,
        shared_hidden_dims=(3,),
        shared_embedding_dim=2,
        learning_rate=0.05,
        fusion_beta=2.0,
        fusion_delta=0.25,
        secure_quantization_scale=secure_quantization_scale,
        pairwise_mask_provider_name="test-only",
    )


def _federation(
    *,
    enabled: bool = True,
    secure_aggregation_enabled: bool = False,
    participant_platform_ids: tuple[str, ...] = ("P1", "P2"),
    secure_quantization_scale: int = 1_000_000_000,
) -> tuple[FederatedServer, dict[str, FederatedClient]]:
    config = _config(
        enabled=enabled,
        secure_aggregation_enabled=secure_aggregation_enabled,
        participant_platform_ids=participant_platform_ids,
        secure_quantization_scale=secure_quantization_scale,
    )
    server = FederatedServer(
        config=config,
        initialization_seed=11,
    )
    initial = server.snapshot()
    providers = (
        _pairwise_providers(config.participant_platform_ids)
        if secure_aggregation_enabled
        else {}
    )
    clients = {
        platform_id: FederatedClient(
            platform_id=platform_id,
            config=config,
            initial_broadcast=initial,
            initialization_seed=20 + index,
            pairwise_key_provider=providers.get(platform_id),
        )
        for index, platform_id in enumerate(
            config.participant_platform_ids
        )
    }
    return server, clients


def _pairwise_providers(
    platform_ids: tuple[str, ...],
) -> dict[str, HMACPairwiseKeyProvider]:
    pair_secrets = {
        (left, right): (
            f"test-secret:{left}:{right}".encode("utf-8") * 8
        )[:32]
        for index, left in enumerate(platform_ids)
        for right in platform_ids[index + 1 :]
    }
    return {
        platform_id: HMACPairwiseKeyProvider(
            platform_id=platform_id,
            provider_name="test-only",
            shared_secrets_by_peer_id={
                peer_id: pair_secrets[
                    tuple(sorted((platform_id, peer_id)))
                ]
                for peer_id in platform_ids
                if peer_id != platform_id
            },
        )
        for platform_id in platform_ids
    }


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


def _authorize_secure_uploads(
    server: FederatedServer,
    clients: dict[str, FederatedClient],
) -> FederatedUploadAuthorization:
    return server.authorize_upload(
        tuple(
            client.declare_readiness()
            for client in clients.values()
        )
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
        round_nonce=first.round_nonce,
        sample_count=first.sample_count,
        weighted_shared_delta=first.weighted_shared_delta,
    )
    object.__setattr__(leaky, "raw_transition", {"secret": "private"})
    with pytest.raises(TypeError, match="only .*client update"):
        server.aggregate((leaky, updates[1]))

    forged = object.__new__(FederatedClientUpdate)
    object.__setattr__(forged, "platform_id", first.platform_id)
    object.__setattr__(forged, "round_id", first.round_id)
    object.__setattr__(
        forged,
        "base_model_version",
        first.base_model_version,
    )
    object.__setattr__(forged, "round_nonce", first.round_nonce)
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


def test_knowledge_embeddings_vectorize_and_preserve_parcel_identity() -> None:
    _, clients = _federation()
    client = clients["P1"]

    batch = client.knowledge_embeddings(
        {
            "parcel-b": (0.75, 0.25),
            "parcel-a": (0.25, 0.75),
        }
    )

    assert tuple(batch) == ("parcel-a", "parcel-b")
    assert batch["parcel-a"] == client.knowledge_embedding((0.25, 0.75))
    assert batch["parcel-b"] == client.knowledge_embedding((0.75, 0.25))
    with pytest.raises(TypeError):
        batch["parcel-c"] = batch["parcel-a"]  # type: ignore[index]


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


def test_pairwise_provider_derives_same_domain_separated_private_mask() -> None:
    providers = _pairwise_providers(("P1", "P2"))

    p1_mask = providers["P1"].derive_mask(
        peer_platform_id="P2",
        round_id=1,
        base_model_version=0,
        round_nonce="nonce-a",
        quantization_scale=1_000_000_000,
        tensor_name="0.weight",
        shape=(3, 2),
        dtype="torch.int64",
    )
    p2_mask = providers["P2"].derive_mask(
        peer_platform_id="P1",
        round_id=1,
        base_model_version=0,
        round_nonce="nonce-a",
        quantization_scale=1_000_000_000,
        tensor_name="0.weight",
        shape=(3, 2),
        dtype="torch.int64",
    )
    next_round = providers["P1"].derive_mask(
        peer_platform_id="P2",
        round_id=2,
        base_model_version=0,
        round_nonce="nonce-a",
        quantization_scale=1_000_000_000,
        tensor_name="0.weight",
        shape=(3, 2),
        dtype="torch.int64",
    )
    next_tensor = providers["P1"].derive_mask(
        peer_platform_id="P2",
        round_id=1,
        base_model_version=0,
        round_nonce="nonce-a",
        quantization_scale=1_000_000_000,
        tensor_name="2.weight",
        shape=(3, 2),
        dtype="torch.int64",
    )
    next_scale = providers["P1"].derive_mask(
        peer_platform_id="P2",
        round_id=1,
        base_model_version=0,
        round_nonce="nonce-a",
        quantization_scale=100_000_000,
        tensor_name="0.weight",
        shape=(3, 2),
        dtype="torch.int64",
    )

    assert torch.equal(p1_mask, p2_mask)
    assert p1_mask.dtype == torch.int64
    assert bool(torch.any(torch.abs(p1_mask) > 1_000_000))
    assert not torch.equal(p1_mask, next_round)
    assert not torch.equal(p1_mask, next_tensor)
    assert not torch.equal(p1_mask, next_scale)
    assert "secret" not in repr(providers["P1"]).lower()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(providers["P1"])


def test_default_round_nonce_is_unique_across_server_runs() -> None:
    config = _config(secure_aggregation_enabled=True)
    first = FederatedServer(config=config, initialization_seed=11)
    second = FederatedServer(config=config, initialization_seed=11)

    first_spec = first.begin_round()
    second_spec = second.begin_round()

    assert first_spec is not None
    assert second_spec is not None
    assert first_spec.round_nonce != second_spec.round_nonce


def test_client_rejects_forged_round_spec_and_scale_mismatch() -> None:
    server, clients = _federation(secure_aggregation_enabled=True)
    round_spec = server.begin_round()
    assert round_spec is not None
    forged = replace(
        round_spec,
        upload_authorization_commitment="0" * 64,
    )

    with pytest.raises(ValueError, match="server signature"):
        clients["P1"].prepare_round(forged)

    server_config = _config(secure_aggregation_enabled=True)
    initial = server.snapshot()
    mismatched_config = replace(
        server_config,
        secure_quantization_scale=100_000_000,
    )
    mismatched_client = FederatedClient(
        platform_id="P1",
        config=mismatched_config,
        initial_broadcast=initial,
        initialization_seed=91,
        pairwise_key_provider=_pairwise_providers(
            server_config.participant_platform_ids
        )["P1"],
    )
    with pytest.raises(ValueError, match="quantization scale"):
        mismatched_client.prepare_round(round_spec)


def test_masked_weighted_updates_cancel_and_match_cleartext_aggregate() -> None:
    server, clients = _federation(secure_aggregation_enabled=True)
    base = server.snapshot()
    round_spec = server.begin_round()
    assert round_spec is not None
    samples = {
        "P1": (_sample("P1", origin_utility=0.8),),
        "P2": (
            _sample("P2", origin_utility=-0.2),
            _sample(
                "P2",
                features=(0.8, 0.2),
                matched=False,
            ),
        ),
    }
    raw_weighted = {}
    updates = {}
    for platform_id, client in clients.items():
        client.prepare_round(round_spec)
        client.train_local(samples[platform_id])
        assert client._working_network is not None
        raw_weighted[platform_id] = {
            name: (
                client._working_network.shared_state_dict()[name]
                - base.shared_state[name]
            )
            * len(samples[platform_id])
            for name in base.shared_state
        }
    authorization = _authorize_secure_uploads(server, clients)
    scale = _config(
        secure_aggregation_enabled=True
    ).secure_quantization_scale
    encoded_weighted = {
        platform_id: {
            name: torch.round(tensor.double() * scale).to(torch.int64)
            for name, tensor in payload.items()
        }
        for platform_id, payload in raw_weighted.items()
    }
    for platform_id, client in clients.items():
        update = client.build_update(authorization)
        assert isinstance(update, MaskedFederatedClientUpdate)
        updates[platform_id] = update

    for name in base.shared_state:
        aggregate_encoded = (
            updates["P1"].masked_weighted_shared_delta[name]
            + updates["P2"].masked_weighted_shared_delta[name]
        )
        expected_encoded = (
            encoded_weighted["P1"][name]
            + encoded_weighted["P2"][name]
        )
        assert torch.equal(aggregate_encoded, expected_encoded)
    assert any(
        not torch.equal(
            updates["P1"].masked_weighted_shared_delta[name],
            encoded_weighted["P1"][name],
        )
        for name in base.shared_state
    )

    broadcast = server.aggregate(tuple(updates.values()))
    total_samples = sum(len(items) for items in samples.values())
    for name in base.shared_state:
        expected = base.shared_state[name] + sum(
            (
                raw_weighted[platform_id][name]
                for platform_id in ("P1", "P2")
            ),
            torch.zeros_like(base.shared_state[name]),
        ) / total_samples
        assert torch.allclose(
            broadcast.shared_state[name],
            expected,
            atol=2e-6,
        )


def test_zero_sample_participants_still_mask_and_global_is_noop() -> None:
    server, clients = _federation(secure_aggregation_enabled=True)
    before = server.snapshot()
    round_spec = server.begin_round()
    assert round_spec is not None
    updates = []
    for client in clients.values():
        client.prepare_round(round_spec)
        client.train_local(())
    authorization = _authorize_secure_uploads(server, clients)
    for client in clients.values():
        update = client.build_update(authorization)
        assert isinstance(update, MaskedFederatedClientUpdate)
        updates.append(update)

    assert any(
        bool(
            torch.count_nonzero(
                updates[0].masked_weighted_shared_delta[name]
            )
        )
        for name in before.shared_state
    )
    for name in before.shared_state:
        assert torch.allclose(
            sum(
                (
                    update.masked_weighted_shared_delta[name]
                    for update in updates
                ),
                torch.zeros_like(before.shared_state[name]),
            ),
            torch.zeros_like(before.shared_state[name]),
            atol=0,
        )

    broadcast = server.aggregate(tuple(updates))
    assert broadcast.model_updated is False
    assert broadcast.model_version == before.model_version
    _assert_state_equal(broadcast.shared_state, before.shared_state)


def test_three_client_canonical_signs_cancel_every_pairwise_mask() -> None:
    platform_ids = ("P1", "P2", "P3")
    server, clients = _federation(
        secure_aggregation_enabled=True,
        participant_platform_ids=platform_ids,
    )
    providers = _pairwise_providers(platform_ids)
    round_spec = server.begin_round()
    assert round_spec is not None
    updates = {}
    for platform_id, client in clients.items():
        client.prepare_round(round_spec)
        client.train_local(())
    authorization = _authorize_secure_uploads(server, clients)
    for platform_id, client in clients.items():
        update = client.build_update(authorization)
        assert isinstance(update, MaskedFederatedClientUpdate)
        updates[platform_id] = update

    first_name = next(iter(server.snapshot().shared_state))
    reference = server.snapshot().shared_state[first_name]
    for platform_id in platform_ids:
        expected = torch.zeros_like(reference, dtype=torch.int64)
        for peer_platform_id in platform_ids:
            if peer_platform_id == platform_id:
                continue
            pairwise_mask = providers[platform_id].derive_mask(
                peer_platform_id=peer_platform_id,
                round_id=round_spec.round_id,
                    base_model_version=round_spec.base_model_version,
                    round_nonce=round_spec.round_nonce,
                    quantization_scale=round_spec.quantization_scale,
                tensor_name=first_name,
                shape=tuple(reference.shape),
                dtype="torch.int64",
            )
            expected = (
                expected + pairwise_mask
                if peer_platform_id < platform_id
                else expected - pairwise_mask
            )
        assert torch.equal(
            updates[platform_id].masked_weighted_shared_delta[
                first_name
            ],
            expected,
        )
    assert torch.equal(
        sum(
            (
                updates[platform_id].masked_weighted_shared_delta[
                    first_name
                ]
                for platform_id in platform_ids
            ),
            torch.zeros_like(reference, dtype=torch.int64),
        ),
        torch.zeros_like(reference, dtype=torch.int64),
    )


def test_secure_round_rejects_single_nonzero_contributor() -> None:
    server, clients = _federation(secure_aggregation_enabled=True)
    round_spec = server.begin_round()
    assert round_spec is not None
    for platform_id, client in clients.items():
        client.prepare_round(round_spec)
        client.train_local(
            (_sample(platform_id),)
            if platform_id == "P1"
            else ()
        )

    with pytest.raises(ValueError, match="too few nonzero"):
        _authorize_secure_uploads(server, clients)

    assert server.current_round_id == 0
    assert server.model_version == 0
    for client in clients.values():
        with pytest.raises(RuntimeError, match="authorization"):
            client.build_update()
        client.abort_round(round_spec)


def test_secure_upload_requires_complete_preflight_before_mask_derivation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mask_calls: list[tuple[str, str]] = []
    original_derive_mask = HMACPairwiseKeyProvider.derive_mask

    def derive_mask_spy(
        provider: HMACPairwiseKeyProvider,
        **kwargs: object,
    ) -> torch.Tensor:
        mask_calls.append(
            (
                provider.platform_id,
                str(kwargs["peer_platform_id"]),
            )
        )
        return original_derive_mask(provider, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        HMACPairwiseKeyProvider,
        "derive_mask",
        derive_mask_spy,
    )
    server, clients = _federation(secure_aggregation_enabled=True)
    round_spec = server.begin_round()
    assert round_spec is not None
    for platform_id, client in clients.items():
        client.prepare_round(round_spec)
        client.train_local((_sample(platform_id),))

    with pytest.raises(RuntimeError, match="preflight"):
        clients["P1"].build_update()
    assert mask_calls == []

    readiness = clients["P1"].declare_readiness()
    assert isinstance(readiness, FederatedContributionReadiness)
    forged_authorization = FederatedUploadAuthorization(
        schema_version=1,
        round_id=round_spec.round_id,
        base_model_version=round_spec.base_model_version,
        round_nonce=round_spec.round_nonce,
        quantization_scale=round_spec.quantization_scale,
        participant_platform_ids=round_spec.participant_platform_ids,
        upload_token=b"forged-upload-token".ljust(32, b"!"),
    )
    with pytest.raises(ValueError, match="not issued"):
        clients["P1"].build_update(forged_authorization)
    assert mask_calls == []
    with pytest.raises(ValueError, match="participant"):
        server.authorize_upload((readiness,))
    assert mask_calls == []
    for client in clients.values():
        client.abort_round(round_spec)


def test_secure_preflight_schema_and_sample_counts_bind_the_upload() -> None:
    server, clients = _federation(secure_aggregation_enabled=True)
    round_spec = server.begin_round()
    assert round_spec is not None
    for platform_id, client in clients.items():
        client.prepare_round(round_spec)
        client.train_local((_sample(platform_id),))
    readiness = tuple(
        client.declare_readiness() for client in clients.values()
    )
    with pytest.raises(ValueError, match="schema version"):
        replace(readiness[0], schema_version=True)
    with pytest.raises(ValueError, match="non-negative integer"):
        replace(readiness[0], sample_count=True)

    authorization = server.authorize_upload(readiness)
    with pytest.raises(ValueError, match="authorization"):
        clients["P1"].build_update(
            replace(
                authorization,
                round_nonce=f"{round_spec.round_nonce}-forged",
            )
        )
    updates = tuple(
        client.build_update(authorization)
        for client in clients.values()
    )
    forged = replace(
        updates[0],
        sample_count=updates[0].sample_count + 1,
    )

    with pytest.raises(ValueError, match="sample counts"):
        server.aggregate((forged, updates[1]))
    assert server.current_round_id == 0
    assert server.model_version == 0


def test_secure_encoding_overflow_fails_before_pairwise_prg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_mask_derivation(
        provider: HMACPairwiseKeyProvider,
        **kwargs: object,
    ) -> torch.Tensor:
        del provider, kwargs
        pytest.fail("pairwise PRG ran before secure encoding succeeded")

    monkeypatch.setattr(
        HMACPairwiseKeyProvider,
        "derive_mask",
        forbidden_mask_derivation,
    )
    server, clients = _federation(
        secure_aggregation_enabled=True,
        secure_quantization_scale=10**30,
    )
    round_spec = server.begin_round()
    assert round_spec is not None
    for platform_id, client in clients.items():
        client.prepare_round(round_spec)
        client.train_local((_sample(platform_id),))
    authorization = _authorize_secure_uploads(server, clients)

    with pytest.raises(OverflowError, match="int64 ring bound"):
        clients["P1"].build_update(authorization)

    server.abort_round(round_spec)
    for client in clients.values():
        client.abort_round(round_spec)


def test_mismatched_pairwise_provisioning_aborts_zero_sample_round() -> None:
    config = _config(secure_aggregation_enabled=True)
    server = FederatedServer(config=config, initialization_seed=11)
    initial = server.snapshot()
    providers = _pairwise_providers(config.participant_platform_ids)
    providers["P2"] = HMACPairwiseKeyProvider(
        platform_id="P2",
        provider_name="test-only",
        shared_secrets_by_peer_id={"P1": b"wrong-secret" * 4},
    )
    clients = {
        platform_id: FederatedClient(
            platform_id=platform_id,
            config=config,
            initial_broadcast=initial,
            initialization_seed=20 + index,
            pairwise_key_provider=providers[platform_id],
        )
        for index, platform_id in enumerate(
            config.participant_platform_ids
        )
    }
    round_spec = server.begin_round()
    assert round_spec is not None
    updates = []
    for client in clients.values():
        client.prepare_round(round_spec)
        client.train_local(())
    authorization = _authorize_secure_uploads(server, clients)
    for client in clients.values():
        updates.append(client.build_update(authorization))

    with pytest.raises(ValueError, match="masks did not cancel"):
        server.aggregate(tuple(updates))

    assert server.current_round_id == 0
    assert server.model_version == 0


def test_missing_masked_participant_aborts_and_retry_uses_new_masks() -> None:
    server, clients = _federation(secure_aggregation_enabled=True)
    first_spec = server.begin_round()
    assert first_spec is not None
    first_updates = []
    for client in clients.values():
        client.prepare_round(first_spec)
        client.train_local(())
    first_authorization = _authorize_secure_uploads(server, clients)
    for client in clients.values():
        first_updates.append(client.build_update(first_authorization))
    first_name = next(
        iter(first_updates[0].masked_weighted_shared_delta)
    )
    first_mask = first_updates[0].masked_weighted_shared_delta[
        first_name
    ]

    with pytest.raises(ValueError, match="participant"):
        server.aggregate((first_updates[0],))
    assert server.current_round_id == 0
    assert server.model_version == 0
    for client in clients.values():
        client.abort_round(first_spec)
        behavior_parameters = tuple(
            client.behavior_network.parameters()
        )
        optimizer_parameters = tuple(
            parameter
            for group in client.optimizer.param_groups
            for parameter in group["params"]
        )
        assert all(
            optimizer_parameter is behavior_parameter
            for optimizer_parameter, behavior_parameter in zip(
                optimizer_parameters,
                behavior_parameters,
                strict=True,
            )
        )

    second_spec = server.begin_round()
    assert second_spec is not None
    assert second_spec.round_id == first_spec.round_id
    assert second_spec.round_nonce != first_spec.round_nonce
    second_updates = []
    for client in clients.values():
        client.prepare_round(second_spec)
        client.train_local(())
    clients["P1"].declare_readiness()
    with pytest.raises(ValueError, match="authorization"):
        clients["P1"].build_update(first_authorization)
    second_authorization = _authorize_secure_uploads(server, clients)
    for client in clients.values():
        second_updates.append(client.build_update(second_authorization))

    assert not torch.equal(
        first_mask,
        second_updates[0].masked_weighted_shared_delta[first_name],
    )
    with pytest.raises(ValueError, match="round nonce"):
        server.aggregate(tuple(first_updates))
    for client in clients.values():
        client.abort_round(second_spec)

    third_spec = server.begin_round()
    assert third_spec is not None
    assert third_spec.round_id == first_spec.round_id
    assert third_spec.round_nonce not in {
        first_spec.round_nonce,
        second_spec.round_nonce,
    }
    third_updates = []
    for client in clients.values():
        client.prepare_round(third_spec)
        client.train_local(())
    third_authorization = _authorize_secure_uploads(server, clients)
    for client in clients.values():
        third_updates.append(client.build_update(third_authorization))
    assert server.aggregate(tuple(third_updates)).model_updated is False


@pytest.mark.parametrize(
    "invalid_kind",
    ("shape", "dtype", "version", "scale"),
)
def test_invalid_masked_payload_aborts_entire_attempt(
    invalid_kind: str,
) -> None:
    server, clients = _federation(secure_aggregation_enabled=True)
    round_spec = server.begin_round()
    assert round_spec is not None
    updates = []
    for platform_id, client in clients.items():
        client.prepare_round(round_spec)
        client.train_local((_sample(platform_id),))
    authorization = _authorize_secure_uploads(server, clients)
    for client in clients.values():
        updates.append(client.build_update(authorization))
    first = updates[0]
    assert isinstance(first, MaskedFederatedClientUpdate)
    if invalid_kind == "version":
        invalid = replace(
            first,
            base_model_version=first.base_model_version + 1,
        )
        expected_error = "base model version"
    elif invalid_kind == "scale":
        invalid = replace(
            first,
            quantization_scale=first.quantization_scale + 1,
        )
        expected_error = "quantization scale"
    else:
        payload = dict(first.masked_weighted_shared_delta)
        first_name = next(iter(payload))
        if invalid_kind == "shape":
            payload[first_name] = torch.zeros(
                payload[first_name].numel() + 1,
                dtype=payload[first_name].dtype,
            )
            expected_error = "shape"
        else:
            payload[first_name] = payload[first_name].double()
            expected_error = "FrozenIntegerTensorMap"
        if invalid_kind == "dtype":
            invalid = replace(first)
            object.__setattr__(
                invalid,
                "masked_weighted_shared_delta",
                payload,
            )
        else:
            invalid = replace(
                first,
                masked_weighted_shared_delta=payload,
            )

    with pytest.raises((TypeError, ValueError), match=expected_error):
        server.aggregate((invalid, updates[1]))

    assert server.current_round_id == 0
    assert server.model_version == 0
    with pytest.raises(RuntimeError, match="active round"):
        server.aggregate(tuple(updates))


def test_masked_server_schema_and_runtime_objects_expose_no_keys() -> None:
    config = _config(secure_aggregation_enabled=True)
    providers = _pairwise_providers(config.participant_platform_ids)
    server, clients = _federation(secure_aggregation_enabled=True)
    round_spec = server.begin_round()
    assert round_spec is not None
    client = clients["P1"]
    for platform_id, participant in clients.items():
        participant.prepare_round(round_spec)
        participant.train_local((_sample(platform_id),))
    authorization = _authorize_secure_uploads(server, clients)
    update = client.build_update(authorization)
    assert isinstance(update, MaskedFederatedClientUpdate)
    with pytest.raises(ValueError, match="schema version"):
        replace(update, schema_version=True)
    with pytest.raises(ValueError, match="at least two"):
        replace(
            config,
            secure_min_contributors=1,
        ).validate()

    serialized_config = json.dumps(asdict(config), sort_keys=True)
    server_text = repr(vars(server))
    update_text = repr(update)
    forbidden = (
        "shared_secret",
        "pair_secret",
        "key_material",
        "raw_delta",
        "raw_transition",
    )
    assert tuple(
        field.name for field in fields(MaskedFederatedClientUpdate)
    ) == (
        "schema_version",
        "platform_id",
        "round_id",
        "base_model_version",
        "round_nonce",
        "quantization_scale",
        "sample_count",
        "masked_weighted_shared_delta",
    )
    assert tuple(
        field.name for field in fields(FederatedContributionReadiness)
    ) == (
        "schema_version",
        "platform_id",
        "round_id",
        "base_model_version",
        "round_nonce",
        "quantization_scale",
        "sample_count",
    )
    assert tuple(
        field.name for field in fields(FederatedUploadAuthorization)
    ) == (
        "schema_version",
        "round_id",
        "base_model_version",
        "round_nonce",
        "quantization_scale",
        "participant_platform_ids",
        "upload_token",
    )
    assert "upload_token" not in repr(authorization)
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(authorization)
    with pytest.raises(TypeError, match="explicit quiescent checkpoints"):
        pickle.dumps(server)
    for text in (serialized_config, server_text, update_text):
        assert all(item not in text.lower() for item in forbidden)
    assert not hasattr(server, "derive_mask")
    assert all(
        not hasattr(server, name)
        for name in ("pairwise_key_provider", "_pairwise_key_provider")
    )
    assert "test-secret" not in repr(providers["P1"])


def test_resume_from_preupload_checkpoint_never_reuses_exposed_mask_nonce() -> None:
    config = _config(secure_aggregation_enabled=True)
    providers = _pairwise_providers(config.participant_platform_ids)
    server, clients = _federation(secure_aggregation_enabled=True)
    old_initial = server.snapshot()
    server_checkpoint = server.quiescent_checkpoint_state()
    client_checkpoints = {
        platform_id: client.quiescent_checkpoint_state()
        for platform_id, client in clients.items()
    }

    exposed_spec = server.begin_round()
    assert exposed_spec is not None
    for platform_id, client in clients.items():
        client.prepare_round(exposed_spec)
        client.train_local((_sample(platform_id),))
    authorization = _authorize_secure_uploads(server, clients)
    exposed_updates = tuple(
        client.build_update(authorization)
        for client in clients.values()
    )
    assert all(
        isinstance(update, MaskedFederatedClientUpdate)
        for update in exposed_updates
    )

    resumed_server = FederatedServer.resume_from_quiescent_checkpoint(
        config=config,
        initialization_seed=101,
        checkpoint=server_checkpoint,
    )
    resumed_initial = resumed_server.snapshot()
    assert resumed_initial.round_authorization_public_key != (
        old_initial.round_authorization_public_key
    )
    resumed_clients = {
        platform_id: FederatedClient.resume_from_quiescent_checkpoint(
            config=config,
            initial_broadcast=resumed_initial,
            initialization_seed=200 + index,
            pairwise_key_provider=providers[platform_id],
            checkpoint=client_checkpoints[platform_id],
        )
        for index, platform_id in enumerate(
            config.participant_platform_ids
        )
    }

    retried_spec = resumed_server.begin_round()
    assert retried_spec is not None
    assert retried_spec.round_id == exposed_spec.round_id
    assert retried_spec.base_model_version == (
        exposed_spec.base_model_version
    )
    assert retried_spec.round_nonce != exposed_spec.round_nonce
    for client in resumed_clients.values():
        client.prepare_round(retried_spec)


def test_quiescent_checkpoint_rejects_an_active_federated_round() -> None:
    server, clients = _federation(secure_aggregation_enabled=True)
    round_spec = server.begin_round()
    assert round_spec is not None
    for platform_id, client in clients.items():
        client.prepare_round(round_spec)
        client.train_local((_sample(platform_id),))

    with pytest.raises(RuntimeError, match="active federated round"):
        server.quiescent_checkpoint_state()
    for client in clients.values():
        with pytest.raises(
            RuntimeError,
            match="active federated round",
        ):
            client.quiescent_checkpoint_state()
    _authorize_secure_uploads(server, clients)
    with pytest.raises(RuntimeError, match="active federated round"):
        server.quiescent_checkpoint_state()


def test_server_resume_preserves_model_but_rotates_runtime_security() -> None:
    server, clients = _federation()
    old_public_key = (
        server.snapshot().round_authorization_public_key
    )
    round_spec = server.begin_round()
    assert round_spec is not None
    for platform_id, client in clients.items():
        client.prepare_round(round_spec)
        client.train_local((_sample(platform_id),))
    updates = tuple(
        client.build_update() for client in clients.values()
    )
    broadcast = server.aggregate(updates)
    for client in clients.values():
        client.accept_broadcast(broadcast)
    old_global_state = _clone_state(broadcast.shared_state)

    checkpoint = server.quiescent_checkpoint_state()
    checkpoint = pickle.loads(pickle.dumps(checkpoint))
    resumed = FederatedServer.resume_from_quiescent_checkpoint(
        config=_config(),
        initialization_seed=999,
        checkpoint=checkpoint,
    )
    resumed_snapshot = resumed.snapshot()

    assert resumed.current_round_id == server.current_round_id
    assert resumed.model_version == server.model_version
    _assert_state_equal(
        resumed_snapshot.shared_state,
        old_global_state,
    )
    assert (
        resumed_snapshot.round_authorization_public_key
        != old_public_key
    )
    next_spec = resumed.begin_round()
    assert next_spec is not None
    assert all(
        not next_spec.round_nonce.startswith(
            f"{audit.execution_nonce}:"
        )
        for audit in checkpoint.execution_audits
    )
    assert {
        round_spec.round_nonce,
    }.issubset(
        {
            nonce
            for audit in checkpoint.execution_audits
            for nonce in audit.consumed_round_nonces
        }
    )


def test_client_resume_preserves_personalized_pending_and_optimizer_state() -> None:
    server, clients = _federation()
    round_spec = server.begin_round()
    assert round_spec is not None
    for platform_id, client in clients.items():
        client.prepare_round(round_spec)
        client.train_local((_sample(platform_id),))
    broadcast = server.aggregate(
        tuple(
            client.build_update() for client in clients.values()
        )
    )
    for client in clients.values():
        client.accept_broadcast(broadcast)
        assert client.has_pending_activation

    server_checkpoint = server.quiescent_checkpoint_state()
    client_checkpoints = {
        platform_id: pickle.loads(
            pickle.dumps(client.quiescent_checkpoint_state())
        )
        for platform_id, client in clients.items()
    }
    resumed_server = FederatedServer.resume_from_quiescent_checkpoint(
        config=_config(),
        initialization_seed=101,
        checkpoint=server_checkpoint,
    )
    resumed_clients = {
        platform_id: FederatedClient.resume_from_quiescent_checkpoint(
            config=_config(),
            initial_broadcast=resumed_server.snapshot(),
            initialization_seed=201 + index,
            checkpoint=client_checkpoints[platform_id],
        )
        for index, platform_id in enumerate(clients)
    }

    for platform_id, resumed_client in resumed_clients.items():
        checkpoint = client_checkpoints[platform_id]
        assert resumed_client.has_pending_activation
        assert (
            resumed_client.active_round_id
            == checkpoint.active_round_id
        )
        assert (
            resumed_client.active_model_version
            == checkpoint.active_model_version
        )
        assert set(checkpoint.consumed_round_nonces).issubset(
            set(
                resumed_client.quiescent_checkpoint_state()
                .consumed_round_nonces
            )
        )
        resumed_client.activate_pending()
        assert checkpoint.pending_network_state is not None
        _assert_state_equal(
            resumed_client.behavior_network.state_dict(),
            checkpoint.pending_network_state,
        )
        _assert_nested_equal(
            resumed_client.optimizer.state_dict(),
            checkpoint.optimizer_state,
        )

    next_spec = resumed_server.begin_round()
    assert next_spec is not None
    for client in resumed_clients.values():
        client.prepare_round(next_spec)


def _assert_nested_equal(left: object, right: object) -> None:
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor)
        assert torch.equal(left, right)
        return
    if isinstance(left, dict):
        assert isinstance(right, dict)
        assert left.keys() == right.keys()
        for key in left:
            _assert_nested_equal(left[key], right[key])
        return
    if isinstance(left, (tuple, list)):
        assert isinstance(right, type(left))
        assert len(left) == len(right)
        for left_item, right_item in zip(left, right, strict=True):
            _assert_nested_equal(left_item, right_item)
        return
    assert left == right
