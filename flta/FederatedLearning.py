"""Platform-private cross-value learning and synchronous federation."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite, sqrt
from types import MappingProxyType
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional

from config import FederatedConfig
from env.Domain import FrozenFederatedEmbedding
from utility import adaptive_fusion_weight, federated_sample_weight


_CROSS_VALUE_OUTPUT_DIM = 6


class FrozenTensorMap(Mapping[str, torch.Tensor]):
    """Read-only tensor mapping whose reads return detached copies."""

    __slots__ = ("_values",)

    def __init__(self, values: Mapping[str, torch.Tensor]) -> None:
        copied: dict[str, torch.Tensor] = {}
        for name, tensor in values.items():
            if not isinstance(name, str) or not name:
                raise ValueError("federated tensor names must be non-empty")
            if not isinstance(tensor, torch.Tensor):
                raise TypeError("federated payload values must be tensors")
            detached = tensor.detach().cpu().clone().contiguous()
            if not torch.is_floating_point(detached):
                raise TypeError("federated tensors must use a floating dtype")
            if not bool(torch.isfinite(detached).all()):
                raise ValueError("federated tensors must be finite")
            copied[name] = detached
        if not copied:
            raise ValueError("federated tensor mapping cannot be empty")
        self._values = MappingProxyType(dict(sorted(copied.items())))

    def __getitem__(self, name: str) -> torch.Tensor:
        return self._values[name].clone()

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        schema = {
            name: (tuple(tensor.shape), str(tensor.dtype))
            for name, tensor in self._values.items()
        }
        return f"FrozenTensorMap(schema={schema!r})"


@dataclass(frozen=True, slots=True, kw_only=True)
class CrossValueOutcomeSample:
    """One platform's private RELEASE outcome with authorized features."""

    platform_id: str
    authorized_features: tuple[float, ...]
    matched: bool
    normalized_origin_utility: float
    normalized_clearing_payment: float
    normalized_waiting_delay: float
    normalized_cross_return: float
    normalized_policy_change: float

    def __post_init__(self) -> None:
        _require_id("platform_id", self.platform_id)
        features = tuple(float(value) for value in self.authorized_features)
        if not features or any(not isfinite(value) for value in features):
            raise ValueError("authorized_features must contain finite values")
        _validated_float32_values(
            features,
            name="authorized feature",
        )
        object.__setattr__(self, "authorized_features", features)
        if not isinstance(self.matched, bool):
            raise ValueError("matched must be bool")
        for name in (
            "normalized_origin_utility",
            "normalized_clearing_payment",
            "normalized_waiting_delay",
            "normalized_cross_return",
            "normalized_policy_change",
        ):
            if not isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        _validated_float32_values(
            self.target_values(),
            name="cross-value target",
        )

    def target_values(self) -> tuple[float, ...]:
        return (
            float(self.matched),
            float(self.normalized_origin_utility),
            float(self.normalized_clearing_payment),
            float(self.normalized_waiting_delay),
            float(self.normalized_cross_return),
            float(self.normalized_policy_change),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class LocalCrossValueTrainingStats:
    round_id: int
    sample_count: int
    completed_epochs: int
    mean_loss_amount: float

    def __post_init__(self) -> None:
        _require_nonnegative_int("round_id", self.round_id)
        _require_nonnegative_int("sample_count", self.sample_count)
        _require_nonnegative_int("completed_epochs", self.completed_epochs)
        if not isfinite(float(self.mean_loss_amount)):
            raise ValueError("mean_loss_amount must be finite")


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedRoundSpec:
    round_id: int
    base_model_version: int
    participant_platform_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_positive_int("round_id", self.round_id)
        _require_nonnegative_int(
            "base_model_version",
            self.base_model_version,
        )
        participants = _validated_participants(
            self.participant_platform_ids
        )
        object.__setattr__(
            self,
            "participant_platform_ids",
            participants,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedClientUpdate:
    """Task-17 cleartext weighted delta; Task 18 masks this payload."""

    platform_id: str
    round_id: int
    base_model_version: int
    sample_count: int
    weighted_shared_delta: Mapping[str, torch.Tensor]

    def __post_init__(self) -> None:
        _require_id("platform_id", self.platform_id)
        _require_positive_int("round_id", self.round_id)
        _require_nonnegative_int(
            "base_model_version",
            self.base_model_version,
        )
        _require_nonnegative_int("sample_count", self.sample_count)
        object.__setattr__(
            self,
            "weighted_shared_delta",
            FrozenTensorMap(self.weighted_shared_delta),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedBroadcast:
    round_id: int
    base_model_version: int
    model_version: int
    participant_platform_ids: tuple[str, ...]
    total_sample_count: int
    model_updated: bool
    shared_state: Mapping[str, torch.Tensor]

    def __post_init__(self) -> None:
        _require_nonnegative_int("round_id", self.round_id)
        _require_nonnegative_int(
            "base_model_version",
            self.base_model_version,
        )
        _require_nonnegative_int("model_version", self.model_version)
        _require_nonnegative_int(
            "total_sample_count",
            self.total_sample_count,
        )
        participants = _validated_participants(
            self.participant_platform_ids
        )
        object.__setattr__(
            self,
            "participant_platform_ids",
            participants,
        )
        if not isinstance(self.model_updated, bool):
            raise ValueError("model_updated must be bool")
        if self.model_updated:
            if (
                self.total_sample_count == 0
                or self.model_version != self.base_model_version + 1
            ):
                raise ValueError(
                    "updated broadcast requires samples and next version"
                )
        elif (
            self.total_sample_count != 0
            or self.model_version != self.base_model_version
        ):
            raise ValueError(
                "no-op broadcast must retain its base model version"
            )
        object.__setattr__(
            self,
            "shared_state",
            FrozenTensorMap(self.shared_state),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedFusionStats:
    round_id: int
    base_model_version: int
    model_version: int
    local_sample_count: int
    pretraining_parameter_distance: float
    global_fusion_weight: float
    model_updated: bool

    def __post_init__(self) -> None:
        _require_positive_int("round_id", self.round_id)
        _require_nonnegative_int(
            "base_model_version",
            self.base_model_version,
        )
        _require_nonnegative_int("model_version", self.model_version)
        _require_nonnegative_int(
            "local_sample_count",
            self.local_sample_count,
        )
        if (
            not isfinite(float(self.pretraining_parameter_distance))
            or self.pretraining_parameter_distance < 0
        ):
            raise ValueError(
                "pretraining_parameter_distance must be non-negative"
            )
        if (
            not isfinite(float(self.global_fusion_weight))
            or not 0 <= self.global_fusion_weight <= 1
        ):
            raise ValueError("global_fusion_weight must be in [0, 1]")
        if not isinstance(self.model_updated, bool):
            raise ValueError("model_updated must be bool")


class CrossValueNetwork(nn.Module):
    """Shared latent encoder with a platform-private outcome head."""

    def __init__(self, config: FederatedConfig) -> None:
        super().__init__()
        config.validate()
        self.shared_backbone = _build_shared_backbone(config)
        self.private_calibration_head = nn.Linear(
            config.shared_embedding_dim,
            _CROSS_VALUE_OUTPUT_DIM,
        )

    def encode(self, authorized_features: torch.Tensor) -> torch.Tensor:
        return self.shared_backbone(authorized_features)

    def forward(self, authorized_features: torch.Tensor) -> torch.Tensor:
        return self.private_calibration_head(
            self.encode(authorized_features)
        )

    def shared_state_dict(self) -> FrozenTensorMap:
        return FrozenTensorMap(self.shared_backbone.state_dict())

    def private_state_dict(self) -> FrozenTensorMap:
        return FrozenTensorMap(
            self.private_calibration_head.state_dict()
        )

    def load_shared_state(
        self,
        state: Mapping[str, torch.Tensor],
    ) -> None:
        expected = self.shared_state_dict()
        _validate_tensor_schema(
            state,
            expected,
            context="shared model",
        )
        self.shared_backbone.load_state_dict(
            {
                name: state[name].to(
                    device=next(self.parameters()).device,
                )
                for name in expected
            },
            strict=True,
        )


class FederatedServer:
    """Synchronous server that owns only the shared backbone state."""

    def __init__(
        self,
        *,
        config: FederatedConfig,
        initialization_seed: int,
    ) -> None:
        config.validate()
        _require_nonnegative_int(
            "initialization_seed",
            initialization_seed,
        )
        self._config = config
        self._participant_platform_ids = tuple(
            config.participant_platform_ids
        )
        self._global_shared_state = _initialized_shared_state(
            config=config,
            seed=initialization_seed,
        )
        self._current_round_id = 0
        self._model_version = 0
        self._active_round: FederatedRoundSpec | None = None

    @property
    def current_round_id(self) -> int:
        return self._current_round_id

    @property
    def model_version(self) -> int:
        return self._model_version

    def snapshot(self) -> FederatedBroadcast:
        return FederatedBroadcast(
            round_id=self._current_round_id,
            base_model_version=self._model_version,
            model_version=self._model_version,
            participant_platform_ids=self._participant_platform_ids,
            total_sample_count=0,
            model_updated=False,
            shared_state=self._global_shared_state,
        )

    def begin_round(self) -> FederatedRoundSpec | None:
        if not self._config.enabled:
            return None
        if self._active_round is not None:
            raise RuntimeError("federated server already has an active round")
        spec = FederatedRoundSpec(
            round_id=self._current_round_id + 1,
            base_model_version=self._model_version,
            participant_platform_ids=self._participant_platform_ids,
        )
        self._active_round = spec
        return spec

    def aggregate(
        self,
        updates: tuple[FederatedClientUpdate, ...],
    ) -> FederatedBroadcast:
        spec = self._active_round
        if spec is None:
            raise RuntimeError("federated server has no active round")
        copied = tuple(updates)
        if any(
            type(update) is not FederatedClientUpdate
            for update in copied
        ):
            raise TypeError(
                "federated server accepts only client update records"
            )
        for update in copied:
            _validate_client_update_boundary(update)
        platform_ids = tuple(
            update.platform_id for update in copied
        )
        if len(set(platform_ids)) != len(platform_ids):
            raise ValueError("federated round contains a duplicate update")
        if set(platform_ids) != set(spec.participant_platform_ids):
            raise ValueError(
                "federated update participant set is incomplete or extra"
            )
        ordered = tuple(
            sorted(copied, key=lambda update: update.platform_id)
        )
        for update in ordered:
            if update.round_id != spec.round_id:
                raise ValueError(
                    "federated update has a stale or future round"
                )
            if update.base_model_version != spec.base_model_version:
                raise ValueError(
                    "federated update has a stale or future base model version"
                )
            _validate_tensor_schema(
                update.weighted_shared_delta,
                self._global_shared_state,
                context="client update",
            )
        total_sample_count = sum(
            update.sample_count for update in ordered
        )
        if total_sample_count == 0:
            self._current_round_id = spec.round_id
            self._active_round = None
            return FederatedBroadcast(
                round_id=spec.round_id,
                base_model_version=spec.base_model_version,
                model_version=spec.base_model_version,
                participant_platform_ids=spec.participant_platform_ids,
                total_sample_count=0,
                model_updated=False,
                shared_state=self._global_shared_state,
            )

        new_state: dict[str, torch.Tensor] = {}
        for name in self._global_shared_state:
            aggregate_delta = torch.zeros_like(
                self._global_shared_state[name]
            )
            for update in ordered:
                if update.sample_count == 0:
                    continue
                normalized_weight = federated_sample_weight(
                    update.sample_count,
                    total_sample_count,
                )
                aggregate_delta.add_(
                    update.weighted_shared_delta[name]
                    * (
                        normalized_weight
                        / update.sample_count
                    )
                )
            new_state[name] = (
                self._global_shared_state[name] + aggregate_delta
            )

        self._global_shared_state = FrozenTensorMap(new_state)
        self._current_round_id = spec.round_id
        self._model_version += 1
        self._active_round = None
        return FederatedBroadcast(
            round_id=spec.round_id,
            base_model_version=spec.base_model_version,
            model_version=self._model_version,
            participant_platform_ids=spec.participant_platform_ids,
            total_sample_count=total_sample_count,
            model_updated=True,
            shared_state=self._global_shared_state,
        )


class FederatedClient:
    """One platform's isolated active, working, and staged cross-value models."""

    def __init__(
        self,
        *,
        platform_id: str,
        config: FederatedConfig,
        initial_broadcast: FederatedBroadcast,
        initialization_seed: int,
        device: str | torch.device = "cpu",
    ) -> None:
        _require_id("platform_id", platform_id)
        config.validate()
        _require_nonnegative_int(
            "initialization_seed",
            initialization_seed,
        )
        if type(initial_broadcast) is not FederatedBroadcast:
            raise TypeError(
                "initial_broadcast must be a FederatedBroadcast"
            )
        _validate_broadcast_boundary(initial_broadcast)
        participants = tuple(config.participant_platform_ids)
        if (
            platform_id not in participants
            or initial_broadcast.participant_platform_ids
            != participants
        ):
            raise ValueError(
                "client identity or initial broadcast participant set differs"
            )
        self.platform_id = platform_id
        self._config = config
        self._device = torch.device(device)
        self._behavior_network = _initialized_network(
            config=config,
            seed=initialization_seed,
            device=self._device,
        )
        self._behavior_network.load_shared_state(
            initial_broadcast.shared_state
        )
        self._optimizer = self._new_optimizer(self._behavior_network)
        self._global_reference = _clone_broadcast(initial_broadcast)
        self._active_round_id = initial_broadcast.round_id
        self._active_model_version = initial_broadcast.model_version
        self._active_spec: FederatedRoundSpec | None = None
        self._working_network: CrossValueNetwork | None = None
        self._pretraining_personalized_state: FrozenTensorMap | None = None
        self._base_global_state: FrozenTensorMap | None = None
        self._round_trained = False
        self._update_built = False
        self._local_sample_count = 0
        self._pending_network: CrossValueNetwork | None = None
        self._pending_round_id: int | None = None
        self._pending_model_version: int | None = None

    @property
    def behavior_network(self) -> CrossValueNetwork:
        return self._behavior_network

    @property
    def optimizer(self) -> torch.optim.Optimizer:
        return self._optimizer

    @property
    def active_round_id(self) -> int:
        return self._active_round_id

    @property
    def active_model_version(self) -> int:
        return self._active_model_version

    @property
    def has_pending_activation(self) -> bool:
        return self._pending_network is not None

    def prepare_round(self, spec: FederatedRoundSpec) -> None:
        if not self._config.enabled:
            raise RuntimeError("federation is disabled")
        if self._active_spec is not None:
            raise RuntimeError("client already has an active round")
        if self._pending_network is not None:
            raise RuntimeError(
                "pending federated model must activate before another round"
            )
        if type(spec) is not FederatedRoundSpec:
            raise TypeError("spec must be a FederatedRoundSpec")
        if (
            spec.participant_platform_ids
            != tuple(self._config.participant_platform_ids)
            or self.platform_id not in spec.participant_platform_ids
        ):
            raise ValueError("federated round participant set differs")
        if spec.round_id != self._global_reference.round_id + 1:
            raise ValueError("client received a stale or future round")
        if (
            spec.base_model_version
            != self._global_reference.model_version
        ):
            raise ValueError(
                "client received a stale or future base model version"
            )

        working = deepcopy(self._behavior_network).to(self._device)
        optimizer_state = deepcopy(self._optimizer.state_dict())
        self._optimizer = self._new_optimizer(working)
        self._optimizer.load_state_dict(optimizer_state)
        self._active_spec = spec
        self._working_network = working
        self._pretraining_personalized_state = (
            self._behavior_network.shared_state_dict()
        )
        self._base_global_state = FrozenTensorMap(
            self._global_reference.shared_state
        )
        self._round_trained = False
        self._update_built = False
        self._local_sample_count = 0

    def train_local(
        self,
        samples: Iterable[CrossValueOutcomeSample],
    ) -> LocalCrossValueTrainingStats:
        spec, working = self._require_open_round()
        if self._round_trained:
            raise RuntimeError("client already trained in this round")
        if self._update_built:
            raise RuntimeError("cannot train after building an update")
        copied = tuple(samples)
        if any(
            not isinstance(sample, CrossValueOutcomeSample)
            for sample in copied
        ):
            raise TypeError(
                "local cross-value samples have an invalid type"
            )
        for sample in copied:
            if sample.platform_id != self.platform_id:
                raise ValueError("cross-value sample belongs to another platform")
            self._validate_features(sample.authorized_features)
            _validated_float32_values(
                sample.target_values(),
                name="cross-value target",
            )
        if not copied:
            stats = LocalCrossValueTrainingStats(
                round_id=spec.round_id,
                sample_count=0,
                completed_epochs=0,
                mean_loss_amount=0.0,
            )
            self._round_trained = True
            self._local_sample_count = 0
            return stats

        feature_tensor = torch.tensor(
            tuple(sample.authorized_features for sample in copied),
            dtype=torch.float32,
            device=self._device,
        )
        target_tensor = torch.tensor(
            tuple(sample.target_values() for sample in copied),
            dtype=torch.float32,
            device=self._device,
        )
        trial_network = deepcopy(working).to(self._device)
        trial_optimizer = self._new_optimizer(trial_network)
        trial_optimizer.load_state_dict(
            deepcopy(self._optimizer.state_dict())
        )
        losses: list[float] = []
        trial_network.train()
        for _ in range(self._config.local_epochs):
            predictions = trial_network(feature_tensor)
            matched_loss = functional.binary_cross_entropy_with_logits(
                predictions[:, 0],
                target_tensor[:, 0],
            )
            continuous_loss = functional.smooth_l1_loss(
                predictions[:, 1:],
                target_tensor[:, 1:],
            )
            loss = matched_loss + continuous_loss
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(
                    "cross-value local loss became non-finite"
                )
            trial_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            trial_optimizer.step()
            _validate_network_finite(trial_network)
            _validate_optimizer_finite(trial_optimizer)
            losses.append(float(loss.detach().cpu()))
        stats = LocalCrossValueTrainingStats(
            round_id=spec.round_id,
            sample_count=len(copied),
            completed_epochs=self._config.local_epochs,
            mean_loss_amount=sum(losses) / len(losses),
        )
        self._working_network = trial_network
        self._optimizer = trial_optimizer
        self._round_trained = True
        self._local_sample_count = len(copied)
        return stats

    def build_update(self) -> FederatedClientUpdate:
        spec, working = self._require_open_round()
        if not self._round_trained:
            raise RuntimeError("client must finish local training first")
        if self._update_built:
            raise RuntimeError("client already built its round update")
        if self._base_global_state is None:
            raise AssertionError("client lost its global round reference")
        local_end = working.shared_state_dict()
        weighted_delta = {
            name: (
                local_end[name] - self._base_global_state[name]
            ) * self._local_sample_count
            for name in self._base_global_state
        }
        update = FederatedClientUpdate(
            platform_id=self.platform_id,
            round_id=spec.round_id,
            base_model_version=spec.base_model_version,
            sample_count=self._local_sample_count,
            weighted_shared_delta=weighted_delta,
        )
        self._update_built = True
        return update

    def accept_broadcast(
        self,
        broadcast: FederatedBroadcast,
    ) -> FederatedFusionStats:
        spec, working = self._require_open_round()
        if not self._update_built:
            raise RuntimeError("client must build its update first")
        if type(broadcast) is not FederatedBroadcast:
            raise TypeError("broadcast must be a FederatedBroadcast")
        _validate_broadcast_boundary(broadcast)
        if (
            broadcast.participant_platform_ids
            != spec.participant_platform_ids
        ):
            raise ValueError("broadcast participant set differs")
        if broadcast.round_id != spec.round_id:
            raise ValueError("broadcast has a stale or future round")
        if broadcast.base_model_version != spec.base_model_version:
            raise ValueError(
                "broadcast has a stale or future base model version"
            )
        if self._base_global_state is None:
            raise AssertionError("client lost its global round reference")
        _validate_tensor_schema(
            broadcast.shared_state,
            self._base_global_state,
            context="broadcast",
        )
        if broadcast.total_sample_count < self._local_sample_count:
            raise ValueError(
                "broadcast total sample count is below this client count"
            )
        if not broadcast.model_updated and self._local_sample_count:
            raise ValueError(
                "a no-op broadcast contradicts a nonzero client update"
            )
        if self._pretraining_personalized_state is None:
            raise AssertionError("client lost its personalized round start")
        distance = _parameter_distance(
            self._pretraining_personalized_state,
            self._base_global_state,
        )

        if not broadcast.model_updated:
            if any(
                not torch.equal(
                    broadcast.shared_state[name],
                    self._base_global_state[name],
                )
                for name in self._base_global_state
            ):
                raise ValueError(
                    "no-op broadcast changed the shared model"
                )
            canonical_broadcast = _clone_broadcast(broadcast)
            self._global_reference = canonical_broadcast
            self._active_round_id = broadcast.round_id
            optimizer_state = deepcopy(self._optimizer.state_dict())
            self._optimizer = self._new_optimizer(
                self._behavior_network
            )
            self._optimizer.load_state_dict(optimizer_state)
            self._clear_open_round()
            return FederatedFusionStats(
                round_id=broadcast.round_id,
                base_model_version=broadcast.base_model_version,
                model_version=broadcast.model_version,
                local_sample_count=0,
                pretraining_parameter_distance=distance,
                global_fusion_weight=0.0,
                model_updated=False,
            )

        fusion_weight = adaptive_fusion_weight(
            distance,
            beta=self._config.fusion_beta,
            delta=self._config.fusion_delta,
        )
        local_end = working.shared_state_dict()
        fused_state = {
            name: (
                (1.0 - fusion_weight) * local_end[name]
                + fusion_weight * broadcast.shared_state[name]
            )
            for name in local_end
        }
        working.load_shared_state(fused_state)
        self._pending_network = working
        self._pending_round_id = broadcast.round_id
        self._pending_model_version = broadcast.model_version
        self._global_reference = _clone_broadcast(broadcast)
        self._clear_open_round()
        return FederatedFusionStats(
            round_id=broadcast.round_id,
            base_model_version=broadcast.base_model_version,
            model_version=broadcast.model_version,
            local_sample_count=self._local_sample_count,
            pretraining_parameter_distance=distance,
            global_fusion_weight=fusion_weight,
            model_updated=True,
        )

    def activate_pending(self) -> None:
        if (
            self._pending_network is None
            or self._pending_round_id is None
            or self._pending_model_version is None
        ):
            raise RuntimeError("client has no pending federated model")
        self._behavior_network = self._pending_network
        self._active_round_id = self._pending_round_id
        self._active_model_version = self._pending_model_version
        self._pending_network = None
        self._pending_round_id = None
        self._pending_model_version = None

    def knowledge_embedding(
        self,
        authorized_features: tuple[float, ...],
    ) -> FrozenFederatedEmbedding:
        features = self._validate_features(authorized_features)
        if not self._config.enabled:
            return neutral_federated_embedding(self._config)
        tensor = torch.tensor(
            (features,),
            dtype=torch.float32,
            device=self._device,
        )
        self._behavior_network.eval()
        with torch.no_grad():
            values = (
                self._behavior_network.encode(tensor)
                .squeeze(0)
                .detach()
                .cpu()
            )
        return FrozenFederatedEmbedding(
            federated_round_id=self._active_round_id,
            federated_model_version=self._active_model_version,
            values=tuple(float(value) for value in values),
        )

    def _validate_features(
        self,
        features: tuple[float, ...],
    ) -> tuple[float, ...]:
        copied = tuple(float(value) for value in features)
        if len(copied) != self._config.shared_input_dim:
            raise ValueError(
                "authorized feature dimension differs from configuration"
            )
        if any(not isfinite(value) for value in copied):
            raise ValueError("authorized features must be finite")
        _validated_float32_values(
            copied,
            name="authorized feature",
        )
        return copied

    def _new_optimizer(
        self,
        network: CrossValueNetwork,
    ) -> torch.optim.Optimizer:
        return torch.optim.Adam(
            network.parameters(),
            lr=self._config.learning_rate,
        )

    def _require_open_round(
        self,
    ) -> tuple[FederatedRoundSpec, CrossValueNetwork]:
        if self._active_spec is None or self._working_network is None:
            raise RuntimeError("client has no active federated round")
        return self._active_spec, self._working_network

    def _clear_open_round(self) -> None:
        self._active_spec = None
        self._working_network = None
        self._pretraining_personalized_state = None
        self._base_global_state = None
        self._round_trained = False
        self._update_built = False


def neutral_federated_embedding(
    config: FederatedConfig,
) -> FrozenFederatedEmbedding:
    """Return the no-FL embedding used by independent-DDQN ablations."""
    config.validate()
    return FrozenFederatedEmbedding(
        federated_round_id=0,
        federated_model_version=0,
        values=(0.0,) * config.shared_embedding_dim,
    )


def _initialized_network(
    *,
    config: FederatedConfig,
    seed: int,
    device: torch.device,
) -> CrossValueNetwork:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        network = CrossValueNetwork(config)
    return network.to(device)


def _initialized_shared_state(
    *,
    config: FederatedConfig,
    seed: int,
) -> FrozenTensorMap:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        backbone = _build_shared_backbone(config)
    return FrozenTensorMap(backbone.state_dict())


def _build_shared_backbone(
    config: FederatedConfig,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous_dim = config.shared_input_dim
    for output_dim in (
        *config.shared_hidden_dims,
        config.shared_embedding_dim,
    ):
        layers.extend(
            (
                nn.Linear(previous_dim, output_dim),
                nn.ReLU(),
            )
        )
        previous_dim = output_dim
    return nn.Sequential(*layers)


def _parameter_distance(
    left: Mapping[str, torch.Tensor],
    right: Mapping[str, torch.Tensor],
) -> float:
    _validate_tensor_schema(left, right, context="distance")
    squared_distance = sum(
        float(
            torch.sum(
                (left[name] - right[name]).double().square()
            )
        )
        for name in sorted(left)
    )
    return sqrt(squared_distance)


def _validate_tensor_schema(
    received: Mapping[str, torch.Tensor],
    expected: Mapping[str, torch.Tensor],
    *,
    context: str,
) -> None:
    if set(received) != set(expected):
        raise ValueError(f"{context} tensor keys differ")
    for name in expected:
        tensor = received[name]
        reference = expected[name]
        if tensor.shape != reference.shape:
            raise ValueError(f"{context} tensor shape differs")
        if tensor.dtype != reference.dtype:
            raise ValueError(f"{context} tensor dtype differs")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{context} tensors must be finite")


def _validate_client_update_boundary(
    update: FederatedClientUpdate,
) -> None:
    try:
        _require_id("update platform_id", update.platform_id)
        _require_positive_int("update round_id", update.round_id)
        _require_nonnegative_int(
            "update base_model_version",
            update.base_model_version,
        )
        _require_nonnegative_int(
            "update sample_count",
            update.sample_count,
        )
        weighted_delta = update.weighted_shared_delta
    except AttributeError as error:
        raise TypeError("client update record is incomplete") from error
    if type(weighted_delta) is not FrozenTensorMap:
        raise TypeError(
            "client update tensor payload must be FrozenTensorMap"
        )


def _validate_broadcast_boundary(
    broadcast: FederatedBroadcast,
) -> None:
    try:
        _require_nonnegative_int(
            "broadcast round_id",
            broadcast.round_id,
        )
        _require_nonnegative_int(
            "broadcast base_model_version",
            broadcast.base_model_version,
        )
        _require_nonnegative_int(
            "broadcast model_version",
            broadcast.model_version,
        )
        _require_nonnegative_int(
            "broadcast total_sample_count",
            broadcast.total_sample_count,
        )
        participants = broadcast.participant_platform_ids
        model_updated = broadcast.model_updated
        shared_state = broadcast.shared_state
    except AttributeError as error:
        raise TypeError("federated broadcast record is incomplete") from error
    if participants != _validated_participants(participants):
        raise ValueError("broadcast participant schema is not canonical")
    if not isinstance(model_updated, bool):
        raise ValueError("broadcast model_updated must be bool")
    if model_updated:
        if (
            broadcast.total_sample_count == 0
            or broadcast.model_version
            != broadcast.base_model_version + 1
        ):
            raise ValueError(
                "updated broadcast has inconsistent model version"
            )
    elif (
        broadcast.total_sample_count != 0
        or broadcast.model_version
        != broadcast.base_model_version
    ):
        raise ValueError(
            "no-op broadcast has inconsistent model version"
        )
    if type(shared_state) is not FrozenTensorMap:
        raise TypeError(
            "broadcast tensor payload must be FrozenTensorMap"
        )


def _clone_broadcast(
    broadcast: FederatedBroadcast,
) -> FederatedBroadcast:
    return FederatedBroadcast(
        round_id=broadcast.round_id,
        base_model_version=broadcast.base_model_version,
        model_version=broadcast.model_version,
        participant_platform_ids=broadcast.participant_platform_ids,
        total_sample_count=broadcast.total_sample_count,
        model_updated=broadcast.model_updated,
        shared_state=broadcast.shared_state,
    )


def _validated_float32_values(
    values: Iterable[float],
    *,
    name: str,
) -> tuple[float, ...]:
    copied = tuple(float(value) for value in values)
    tensor = torch.tensor(copied, dtype=torch.float32)
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} must be representable as float32")
    return copied


def _validate_network_finite(network: nn.Module) -> None:
    if any(
        not bool(torch.isfinite(parameter).all())
        for parameter in network.parameters()
    ):
        raise FloatingPointError(
            "cross-value network parameters became non-finite"
        )


def _validate_optimizer_finite(
    optimizer: torch.optim.Optimizer,
) -> None:
    for state in optimizer.state.values():
        for value in state.values():
            if (
                isinstance(value, torch.Tensor)
                and not bool(torch.isfinite(value).all())
            ):
                raise FloatingPointError(
                    "cross-value optimizer state became non-finite"
                )


def _validated_participants(
    platform_ids: Iterable[str],
) -> tuple[str, ...]:
    copied = tuple(platform_ids)
    if (
        not copied
        or len(set(copied)) != len(copied)
        or any(not isinstance(item, str) or not item for item in copied)
    ):
        raise ValueError(
            "federated participants must be unique and non-empty"
        )
    return copied


def _require_id(name: str, value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")


def _require_nonnegative_int(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _require_positive_int(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
