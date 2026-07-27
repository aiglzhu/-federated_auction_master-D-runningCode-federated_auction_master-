"""Platform-private cross-value learning and synchronous federation."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite, sqrt
import secrets
from types import MappingProxyType
from typing import Iterable

import torch
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from torch import nn
from torch.nn import functional

from config import FederatedConfig
from env.Domain import FrozenFederatedEmbedding
from flta.Privacy import PairwiseKeyProvider
from utility import adaptive_fusion_weight, federated_sample_weight


_CROSS_VALUE_OUTPUT_DIM = 6
_MASKED_UPDATE_SCHEMA_VERSION = 1
_READINESS_SCHEMA_VERSION = 1
_UPLOAD_AUTHORIZATION_SCHEMA_VERSION = 1
_QUIESCENT_CHECKPOINT_SCHEMA_VERSION = 1
_UPLOAD_AUTHORIZATION_DOMAIN = "fl-upload-auth-v1"
_ROUND_SPEC_SIGNATURE_DOMAIN = "fl-round-spec-v1"
_UPLOAD_TOKEN_BYTES = 32
_ED25519_PUBLIC_KEY_BYTES = 32
_ED25519_SIGNATURE_BYTES = 64
_RING_DTYPE = torch.int64


class _RuntimeUploadToken:
    """Redacted, non-serializable preflight capability held by the server."""

    __slots__ = ("__value",)

    def __init__(self, value: bytes) -> None:
        if type(value) is not bytes or len(value) != _UPLOAD_TOKEN_BYTES:
            raise ValueError("runtime upload token has an invalid size")
        self.__value = bytes(value)

    def reveal(self) -> bytes:
        return bytes(self.__value)

    def __repr__(self) -> str:
        return "<runtime-upload-token>"

    def __reduce_ex__(self, protocol: int) -> object:
        del protocol
        raise TypeError("runtime upload tokens cannot be serialized")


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


class FrozenIntegerTensorMap(Mapping[str, torch.Tensor]):
    """Read-only int64 ring payload whose reads return detached copies."""

    __slots__ = ("_values",)

    def __init__(self, values: Mapping[str, torch.Tensor]) -> None:
        copied: dict[str, torch.Tensor] = {}
        for name, tensor in values.items():
            if not isinstance(name, str) or not name:
                raise ValueError("federated tensor names must be non-empty")
            if not isinstance(tensor, torch.Tensor):
                raise TypeError("federated payload values must be tensors")
            detached = tensor.detach().cpu().clone().contiguous()
            if detached.dtype != _RING_DTYPE:
                raise TypeError(
                    "secure federated payload tensors must use torch.int64"
                )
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
        return f"FrozenIntegerTensorMap(schema={schema!r})"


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
    round_nonce: str
    quantization_scale: int
    upload_authorization_commitment: str
    participant_platform_ids: tuple[str, ...]
    server_signature: bytes = field(repr=False)

    def __post_init__(self) -> None:
        _require_positive_int("round_id", self.round_id)
        _require_nonnegative_int(
            "base_model_version",
            self.base_model_version,
        )
        _require_id("round_nonce", self.round_nonce)
        _require_positive_int(
            "quantization_scale",
            self.quantization_scale,
        )
        _require_sha256_hex(
            "upload_authorization_commitment",
            self.upload_authorization_commitment,
        )
        participants = _validated_participants(
            self.participant_platform_ids
        )
        object.__setattr__(
            self,
            "participant_platform_ids",
            participants,
        )
        _require_fixed_bytes(
            "server_signature",
            self.server_signature,
            size=_ED25519_SIGNATURE_BYTES,
        )
        object.__setattr__(
            self,
            "server_signature",
            bytes(self.server_signature),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedContributionReadiness:
    """Public preflight metadata sent before any masked tensor is created."""

    schema_version: int
    platform_id: str
    round_id: int
    base_model_version: int
    round_nonce: str
    quantization_scale: int
    sample_count: int

    def __post_init__(self) -> None:
        if (
            type(self.schema_version) is not int
            or self.schema_version != _READINESS_SCHEMA_VERSION
        ):
            raise ValueError("unsupported readiness schema version")
        _require_id("platform_id", self.platform_id)
        _require_positive_int("round_id", self.round_id)
        _require_nonnegative_int(
            "base_model_version",
            self.base_model_version,
        )
        _require_id("round_nonce", self.round_nonce)
        _require_positive_int(
            "quantization_scale",
            self.quantization_scale,
        )
        _require_nonnegative_int("sample_count", self.sample_count)


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedUploadAuthorization:
    """Count-free authorization proving that secure preflight passed."""

    schema_version: int
    round_id: int
    base_model_version: int
    round_nonce: str
    quantization_scale: int
    participant_platform_ids: tuple[str, ...]
    upload_token: bytes = field(repr=False)

    def __post_init__(self) -> None:
        if (
            type(self.schema_version) is not int
            or self.schema_version
            != _UPLOAD_AUTHORIZATION_SCHEMA_VERSION
        ):
            raise ValueError(
                "unsupported upload authorization schema version"
            )
        _require_positive_int("round_id", self.round_id)
        _require_nonnegative_int(
            "base_model_version",
            self.base_model_version,
        )
        _require_id("round_nonce", self.round_nonce)
        _require_positive_int(
            "quantization_scale",
            self.quantization_scale,
        )
        participants = _validated_participants(
            self.participant_platform_ids
        )
        object.__setattr__(
            self,
            "participant_platform_ids",
            participants,
        )
        if (
            type(self.upload_token) is not bytes
            or len(self.upload_token) != _UPLOAD_TOKEN_BYTES
        ):
            raise ValueError("upload authorization token has an invalid size")
        object.__setattr__(self, "upload_token", bytes(self.upload_token))

    def __reduce_ex__(self, protocol: int) -> object:
        del protocol
        raise TypeError("upload authorizations cannot be serialized")


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedClientUpdate:
    """Task-17 cleartext weighted delta; Task 18 masks this payload."""

    platform_id: str
    round_id: int
    base_model_version: int
    round_nonce: str
    sample_count: int
    weighted_shared_delta: Mapping[str, torch.Tensor]

    def __post_init__(self) -> None:
        _require_id("platform_id", self.platform_id)
        _require_positive_int("round_id", self.round_id)
        _require_nonnegative_int(
            "base_model_version",
            self.base_model_version,
        )
        _require_id("round_nonce", self.round_nonce)
        _require_nonnegative_int("sample_count", self.sample_count)
        object.__setattr__(
            self,
            "weighted_shared_delta",
            FrozenTensorMap(self.weighted_shared_delta),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class MaskedFederatedClientUpdate:
    """Server-facing int64-ring update protected by pairwise PRG masks."""

    schema_version: int
    platform_id: str
    round_id: int
    base_model_version: int
    round_nonce: str
    quantization_scale: int
    sample_count: int
    masked_weighted_shared_delta: Mapping[str, torch.Tensor]

    def __post_init__(self) -> None:
        if (
            type(self.schema_version) is not int
            or self.schema_version != _MASKED_UPDATE_SCHEMA_VERSION
        ):
            raise ValueError("unsupported masked update schema version")
        _require_id("platform_id", self.platform_id)
        _require_positive_int("round_id", self.round_id)
        _require_nonnegative_int(
            "base_model_version",
            self.base_model_version,
        )
        _require_id("round_nonce", self.round_nonce)
        _require_positive_int(
            "quantization_scale",
            self.quantization_scale,
        )
        _require_nonnegative_int("sample_count", self.sample_count)
        object.__setattr__(
            self,
            "masked_weighted_shared_delta",
            FrozenIntegerTensorMap(self.masked_weighted_shared_delta),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedBroadcast:
    round_id: int
    base_model_version: int
    model_version: int
    round_nonce: str
    round_authorization_public_key: bytes = field(repr=False)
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
        _require_id("round_nonce", self.round_nonce)
        _require_fixed_bytes(
            "round_authorization_public_key",
            self.round_authorization_public_key,
            size=_ED25519_PUBLIC_KEY_BYTES,
        )
        object.__setattr__(
            self,
            "round_authorization_public_key",
            bytes(self.round_authorization_public_key),
        )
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


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedExecutionAudit:
    """Public nonce history from one retired server execution."""

    execution_nonce: str
    attempt_counter: int
    consumed_round_nonces: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_id("execution_nonce", self.execution_nonce)
        _require_nonnegative_int(
            "attempt_counter",
            self.attempt_counter,
        )
        consumed = tuple(self.consumed_round_nonces)
        if len(set(consumed)) != len(consumed):
            raise ValueError("execution audit reuses a round nonce")
        expected = tuple(
            f"{self.execution_nonce}:{attempt:016x}"
            for attempt in range(1, self.attempt_counter + 1)
        )
        if consumed != expected:
            raise ValueError(
                "execution audit does not match its attempt counter"
            )
        object.__setattr__(
            self,
            "consumed_round_nonces",
            consumed,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedServerCheckpoint:
    """Serializable numeric state from a quiescent federated server."""

    schema_version: int
    config: FederatedConfig
    global_shared_state: dict[str, torch.Tensor] = field(repr=False)
    current_round_id: int
    model_version: int
    last_committed_round_nonce: str
    execution_audits: tuple[FederatedExecutionAudit, ...]

    def __post_init__(self) -> None:
        if (
            type(self.schema_version) is not int
            or self.schema_version
            != _QUIESCENT_CHECKPOINT_SCHEMA_VERSION
        ):
            raise ValueError(
                "unsupported federated server checkpoint schema"
            )
        if not isinstance(self.config, FederatedConfig):
            raise TypeError(
                "federated server checkpoint config is invalid"
            )
        self.config.validate()
        _require_nonnegative_int(
            "current_round_id",
            self.current_round_id,
        )
        _require_nonnegative_int(
            "model_version",
            self.model_version,
        )
        if self.model_version > self.current_round_id:
            raise ValueError(
                "federated checkpoint model version exceeds round"
            )
        _require_id(
            "last_committed_round_nonce",
            self.last_committed_round_nonce,
        )
        object.__setattr__(
            self,
            "global_shared_state",
            _checkpoint_tensor_state(self.global_shared_state),
        )
        audits = tuple(self.execution_audits)
        if any(
            not isinstance(audit, FederatedExecutionAudit)
            for audit in audits
        ):
            raise TypeError(
                "federated execution audit has an invalid type"
            )
        execution_nonces = tuple(
            audit.execution_nonce for audit in audits
        )
        if len(set(execution_nonces)) != len(execution_nonces):
            raise ValueError(
                "federated checkpoint reuses an execution nonce"
            )
        consumed = tuple(
            nonce
            for audit in audits
            for nonce in audit.consumed_round_nonces
        )
        if len(set(consumed)) != len(consumed):
            raise ValueError(
                "federated checkpoint reuses a consumed round nonce"
            )
        if (
            self.current_round_id > 0
            and self.last_committed_round_nonce not in consumed
        ):
            raise ValueError(
                "last committed nonce is absent from execution audit"
            )
        object.__setattr__(self, "execution_audits", audits)


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedClientCheckpoint:
    """Serializable personalized client state at an episode boundary."""

    schema_version: int
    config: FederatedConfig
    platform_id: str
    behavior_network_state: dict[str, torch.Tensor] = field(
        repr=False
    )
    optimizer_state: dict[str, object] = field(repr=False)
    active_round_id: int
    active_model_version: int
    pending_network_state: dict[str, torch.Tensor] | None = field(
        repr=False
    )
    pending_round_id: int | None
    pending_model_version: int | None
    global_round_id: int
    global_model_version: int
    global_round_nonce: str
    global_shared_state: dict[str, torch.Tensor] = field(repr=False)
    retired_round_authorization_public_key: bytes = field(repr=False)
    consumed_round_nonces: tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            type(self.schema_version) is not int
            or self.schema_version
            != _QUIESCENT_CHECKPOINT_SCHEMA_VERSION
        ):
            raise ValueError(
                "unsupported federated client checkpoint schema"
            )
        if not isinstance(self.config, FederatedConfig):
            raise TypeError(
                "federated client checkpoint config is invalid"
            )
        self.config.validate()
        _require_id("platform_id", self.platform_id)
        if self.platform_id not in self.config.participant_platform_ids:
            raise ValueError(
                "checkpoint client is not a configured participant"
            )
        for name in (
            "active_round_id",
            "active_model_version",
            "global_round_id",
            "global_model_version",
        ):
            _require_nonnegative_int(name, getattr(self, name))
        if (
            self.active_round_id > self.global_round_id
            or self.active_model_version > self.global_model_version
        ):
            raise ValueError(
                "client behavior version exceeds its global reference"
            )
        _require_id("global_round_nonce", self.global_round_nonce)
        _require_fixed_bytes(
            "retired_round_authorization_public_key",
            self.retired_round_authorization_public_key,
            size=_ED25519_PUBLIC_KEY_BYTES,
        )
        object.__setattr__(
            self,
            "retired_round_authorization_public_key",
            bytes(self.retired_round_authorization_public_key),
        )
        object.__setattr__(
            self,
            "behavior_network_state",
            _checkpoint_tensor_state(self.behavior_network_state),
        )
        object.__setattr__(
            self,
            "global_shared_state",
            _checkpoint_tensor_state(self.global_shared_state),
        )
        object.__setattr__(
            self,
            "optimizer_state",
            deepcopy(dict(self.optimizer_state)),
        )
        pending_values = (
            self.pending_network_state,
            self.pending_round_id,
            self.pending_model_version,
        )
        if all(value is None for value in pending_values):
            if (
                self.active_round_id != self.global_round_id
                or self.active_model_version
                != self.global_model_version
            ):
                raise ValueError(
                    "client without pending state lags global reference"
                )
        elif any(value is None for value in pending_values):
            raise ValueError(
                "pending client checkpoint state is incomplete"
            )
        else:
            assert self.pending_network_state is not None
            assert self.pending_round_id is not None
            assert self.pending_model_version is not None
            if (
                self.pending_round_id != self.global_round_id
                or self.pending_model_version
                != self.global_model_version
            ):
                raise ValueError(
                    "pending client version differs from global reference"
                )
            object.__setattr__(
                self,
                "pending_network_state",
                _checkpoint_tensor_state(
                    self.pending_network_state
                ),
            )
        consumed = tuple(self.consumed_round_nonces)
        if (
            not consumed
            or len(set(consumed)) != len(consumed)
            or any(
                not isinstance(nonce, str) or not nonce
                for nonce in consumed
            )
        ):
            raise ValueError(
                "client consumed nonce audit is invalid"
            )
        if self.global_round_nonce not in consumed:
            raise ValueError(
                "global reference nonce is absent from client audit"
            )
        object.__setattr__(
            self,
            "consumed_round_nonces",
            consumed,
        )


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
        self._round_signing_key = Ed25519PrivateKey.generate()
        self._round_authorization_public_key = (
            self._round_signing_key.public_key().public_bytes(
                encoding=serialization.Encoding.Raw,
                format=serialization.PublicFormat.Raw,
            )
        )
        self._retired_execution_audits: tuple[
            FederatedExecutionAudit,
            ...,
        ] = ()
        self._execution_nonce = secrets.token_hex(32)
        self._attempt_counter = 0
        self._consumed_round_nonces: list[str] = []
        self._current_round_id = 0
        self._last_committed_round_nonce = "initial"
        self._model_version = 0
        self._active_round: FederatedRoundSpec | None = None
        self._active_upload_token: _RuntimeUploadToken | None = None
        self._authorized_sample_counts: (
            tuple[tuple[str, int], ...] | None
        ) = None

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
            round_nonce=self._last_committed_round_nonce,
            round_authorization_public_key=(
                self._round_authorization_public_key
            ),
            participant_platform_ids=self._participant_platform_ids,
            total_sample_count=0,
            model_updated=False,
            shared_state=self._global_shared_state,
        )

    def quiescent_checkpoint_state(
        self,
    ) -> FederatedServerCheckpoint:
        """Copy numeric state without serializing runtime capabilities."""
        if (
            self._active_round is not None
            or self._active_upload_token is not None
            or self._authorized_sample_counts is not None
        ):
            raise RuntimeError(
                "cannot checkpoint an active federated round"
            )
        current_audit = FederatedExecutionAudit(
            execution_nonce=self._execution_nonce,
            attempt_counter=self._attempt_counter,
            consumed_round_nonces=tuple(
                self._consumed_round_nonces
            ),
        )
        return FederatedServerCheckpoint(
            schema_version=_QUIESCENT_CHECKPOINT_SCHEMA_VERSION,
            config=self._config,
            global_shared_state=_checkpoint_tensor_state(
                self._global_shared_state
            ),
            current_round_id=self._current_round_id,
            model_version=self._model_version,
            last_committed_round_nonce=(
                self._last_committed_round_nonce
            ),
            execution_audits=(
                *self._retired_execution_audits,
                current_audit,
            ),
        )

    @classmethod
    def resume_from_quiescent_checkpoint(
        cls,
        *,
        config: FederatedConfig,
        initialization_seed: int,
        checkpoint: FederatedServerCheckpoint,
    ) -> FederatedServer:
        """Restore numeric state into a fresh server security epoch."""
        if type(checkpoint) is not FederatedServerCheckpoint:
            raise TypeError(
                "checkpoint must be FederatedServerCheckpoint"
            )
        if checkpoint.config != config:
            raise ValueError(
                "federated server checkpoint config differs"
            )
        resumed = cls(
            config=config,
            initialization_seed=initialization_seed,
        )
        _validate_tensor_schema(
            checkpoint.global_shared_state,
            resumed._global_shared_state,
            context="federated server checkpoint",
        )
        resumed._global_shared_state = FrozenTensorMap(
            checkpoint.global_shared_state
        )
        resumed._current_round_id = checkpoint.current_round_id
        resumed._model_version = checkpoint.model_version
        resumed._last_committed_round_nonce = (
            checkpoint.last_committed_round_nonce
        )
        resumed._retired_execution_audits = tuple(
            checkpoint.execution_audits
        )
        return resumed

    def begin_round(self) -> FederatedRoundSpec | None:
        if not self._config.enabled:
            return None
        if self._active_round is not None:
            raise RuntimeError("federated server already has an active round")
        self._attempt_counter += 1
        round_nonce = (
            f"{self._execution_nonce}:{self._attempt_counter:016x}"
        )
        upload_token = _RuntimeUploadToken(
            secrets.token_bytes(_UPLOAD_TOKEN_BYTES)
        )
        upload_commitment = _upload_authorization_commitment(
            upload_token=upload_token.reveal(),
            round_id=self._current_round_id + 1,
            base_model_version=self._model_version,
            round_nonce=round_nonce,
            quantization_scale=(
                self._config.secure_quantization_scale
            ),
            participant_platform_ids=self._participant_platform_ids,
        )
        signature = self._round_signing_key.sign(
            _round_spec_signature_payload(
                round_id=self._current_round_id + 1,
                base_model_version=self._model_version,
                round_nonce=round_nonce,
                quantization_scale=(
                    self._config.secure_quantization_scale
                ),
                upload_authorization_commitment=upload_commitment,
                participant_platform_ids=self._participant_platform_ids,
            )
        )
        spec = FederatedRoundSpec(
            round_id=self._current_round_id + 1,
            base_model_version=self._model_version,
            round_nonce=round_nonce,
            quantization_scale=self._config.secure_quantization_scale,
            upload_authorization_commitment=upload_commitment,
            participant_platform_ids=self._participant_platform_ids,
            server_signature=signature,
        )
        self._active_round = spec
        self._active_upload_token = upload_token
        self._consumed_round_nonces.append(round_nonce)
        return spec

    def authorize_upload(
        self,
        readiness: tuple[FederatedContributionReadiness, ...],
    ) -> FederatedUploadAuthorization:
        """Authorize mask creation only after a complete public preflight."""
        if not self._config.secure_aggregation_enabled:
            raise RuntimeError(
                "secure upload preflight is disabled in cleartext mode"
            )
        spec = self._active_round
        if spec is None:
            raise RuntimeError("federated server has no active round")
        if self._authorized_sample_counts is not None:
            raise RuntimeError("secure upload was already authorized")
        copied = tuple(readiness)
        try:
            return self._authorize_active_round(
                spec=spec,
                readiness=copied,
            )
        except Exception:
            if self._active_round is spec:
                self._active_round = None
            self._active_upload_token = None
            self._authorized_sample_counts = None
            raise

    def aggregate(
        self,
        updates: tuple[
            FederatedClientUpdate | MaskedFederatedClientUpdate,
            ...,
        ],
    ) -> FederatedBroadcast:
        spec = self._active_round
        if spec is None:
            raise RuntimeError("federated server has no active round")
        copied = tuple(updates)
        try:
            return self._aggregate_active_round(
                spec=spec,
                updates=copied,
            )
        except Exception:
            if (
                self._config.secure_aggregation_enabled
                and self._active_round is spec
            ):
                self._active_round = None
            self._active_upload_token = None
            self._authorized_sample_counts = None
            raise

    def abort_round(self, spec: FederatedRoundSpec) -> None:
        """Consume the active attempt so its future mask domain is unique."""
        active_spec = self._active_round
        if active_spec is None:
            raise RuntimeError("federated server has no active round")
        if type(spec) is not FederatedRoundSpec or spec != active_spec:
            raise ValueError("server abort spec differs from active attempt")
        self._active_round = None
        self._active_upload_token = None
        self._authorized_sample_counts = None

    def _authorize_active_round(
        self,
        *,
        spec: FederatedRoundSpec,
        readiness: tuple[FederatedContributionReadiness, ...],
    ) -> FederatedUploadAuthorization:
        if any(
            type(item) is not FederatedContributionReadiness
            for item in readiness
        ):
            raise TypeError(
                "secure preflight accepts only readiness records"
            )
        for item in readiness:
            _validate_readiness_boundary(item)
        platform_ids = tuple(item.platform_id for item in readiness)
        if len(set(platform_ids)) != len(platform_ids):
            raise ValueError(
                "secure preflight contains a duplicate participant"
            )
        if set(platform_ids) != set(spec.participant_platform_ids):
            raise ValueError(
                "secure preflight participant set is incomplete or extra"
            )
        ordered = tuple(
            sorted(readiness, key=lambda item: item.platform_id)
        )
        for item in ordered:
            if item.round_id != spec.round_id:
                raise ValueError(
                    "secure preflight has a stale or future round"
                )
            if item.base_model_version != spec.base_model_version:
                raise ValueError(
                    "secure preflight has a stale or future base model version"
                )
            if item.round_nonce != spec.round_nonce:
                raise ValueError(
                    "secure preflight has a stale or future round nonce"
                )
            if item.quantization_scale != spec.quantization_scale:
                raise ValueError(
                    "secure preflight quantization scale differs"
                )
        total_sample_count = sum(item.sample_count for item in ordered)
        nonzero_contributor_count = sum(
            item.sample_count > 0 for item in ordered
        )
        if (
            total_sample_count > 0
            and nonzero_contributor_count
            < self._config.secure_min_contributors
        ):
            raise ValueError(
                "secure preflight has too few nonzero contributors"
            )
        self._authorized_sample_counts = tuple(
            (item.platform_id, item.sample_count)
            for item in ordered
        )
        upload_token = self._active_upload_token
        if upload_token is None:
            raise AssertionError("server lost its upload authorization token")
        authorization = FederatedUploadAuthorization(
            schema_version=_UPLOAD_AUTHORIZATION_SCHEMA_VERSION,
            round_id=spec.round_id,
            base_model_version=spec.base_model_version,
            round_nonce=spec.round_nonce,
            quantization_scale=spec.quantization_scale,
            participant_platform_ids=spec.participant_platform_ids,
            upload_token=upload_token.reveal(),
        )
        self._active_upload_token = None
        return authorization

    def _aggregate_active_round(
        self,
        *,
        spec: FederatedRoundSpec,
        updates: tuple[
            FederatedClientUpdate | MaskedFederatedClientUpdate,
            ...,
        ],
    ) -> FederatedBroadcast:
        if (
            self._config.secure_aggregation_enabled
            and self._authorized_sample_counts is None
        ):
            raise RuntimeError(
                "secure upload preflight authorization is required"
            )
        expected_type = (
            MaskedFederatedClientUpdate
            if self._config.secure_aggregation_enabled
            else FederatedClientUpdate
        )
        if any(type(update) is not expected_type for update in updates):
            mode = (
                "masked"
                if self._config.secure_aggregation_enabled
                else "cleartext"
            )
            raise TypeError(
                f"federated server accepts only {mode} client updates"
            )
        for update in updates:
            if type(update) is MaskedFederatedClientUpdate:
                _validate_masked_update_boundary(update)
            else:
                _validate_client_update_boundary(update)
        platform_ids = tuple(
            update.platform_id for update in updates
        )
        if len(set(platform_ids)) != len(platform_ids):
            raise ValueError("federated round contains a duplicate update")
        if set(platform_ids) != set(spec.participant_platform_ids):
            raise ValueError(
                "federated update participant set is incomplete or extra"
            )
        ordered = tuple(
            sorted(updates, key=lambda update: update.platform_id)
        )
        if (
            self._config.secure_aggregation_enabled
            and tuple(
                (update.platform_id, update.sample_count)
                for update in ordered
            )
            != self._authorized_sample_counts
        ):
            raise ValueError(
                "secure update sample counts differ from preflight"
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
            if update.round_nonce != spec.round_nonce:
                raise ValueError(
                    "federated update has a stale or future round nonce"
                )
            if (
                type(update) is MaskedFederatedClientUpdate
                and update.quantization_scale != spec.quantization_scale
            ):
                raise ValueError(
                    "masked update quantization scale differs"
                )
            payload = _update_tensor_payload(update)
            if type(update) is MaskedFederatedClientUpdate:
                _validate_masked_tensor_schema(
                    payload,
                    self._global_shared_state,
                    context="masked client update",
                )
            else:
                _validate_tensor_schema(
                    payload,
                    self._global_shared_state,
                    context="client update",
                )
        total_sample_count = sum(
            update.sample_count for update in ordered
        )
        nonzero_contributor_count = sum(
            update.sample_count > 0 for update in ordered
        )
        if total_sample_count == 0:
            for name in self._global_shared_state:
                aggregate_mask = sum(
                    (
                        _update_tensor_payload(update)[name]
                        for update in ordered
                    ),
                    torch.zeros_like(
                        self._global_shared_state[name],
                        dtype=(
                            _RING_DTYPE
                            if self._config.secure_aggregation_enabled
                            else self._global_shared_state[name].dtype
                        ),
                    ),
                )
                if self._config.secure_aggregation_enabled:
                    masks_cancel = torch.equal(
                        aggregate_mask,
                        torch.zeros_like(aggregate_mask),
                    )
                else:
                    masks_cancel = torch.allclose(
                        aggregate_mask,
                        torch.zeros_like(aggregate_mask),
                        rtol=0.0,
                        atol=1e-6,
                    )
                if not masks_cancel:
                    raise ValueError(
                        "zero-sample pairwise masks did not cancel"
                    )
            self._current_round_id = spec.round_id
            self._last_committed_round_nonce = spec.round_nonce
            self._active_round = None
            self._active_upload_token = None
            self._authorized_sample_counts = None
            return FederatedBroadcast(
                round_id=spec.round_id,
                base_model_version=spec.base_model_version,
                model_version=spec.base_model_version,
                round_nonce=spec.round_nonce,
                round_authorization_public_key=(
                    self._round_authorization_public_key
                ),
                participant_platform_ids=spec.participant_platform_ids,
                total_sample_count=0,
                model_updated=False,
                shared_state=self._global_shared_state,
            )
        if (
            self._config.secure_aggregation_enabled
            and nonzero_contributor_count
            < self._config.secure_min_contributors
        ):
            raise ValueError(
                "secure aggregation has too few nonzero contributors"
            )

        new_state: dict[str, torch.Tensor] = {}
        for name in self._global_shared_state:
            reference = self._global_shared_state[name]
            aggregate_payload = torch.zeros_like(
                reference,
                dtype=(
                    _RING_DTYPE
                    if self._config.secure_aggregation_enabled
                    else reference.dtype
                ),
            )
            for update in ordered:
                aggregate_payload.add_(
                    _update_tensor_payload(update)[name]
                )
            if self._config.secure_aggregation_enabled:
                aggregate_delta = (
                    aggregate_payload.to(torch.float64)
                    / self._config.secure_quantization_scale
                    * federated_sample_weight(1, total_sample_count)
                ).to(reference.dtype)
            else:
                aggregate_delta = aggregate_payload * (
                    federated_sample_weight(1, total_sample_count)
                )
            new_state[name] = (
                reference + aggregate_delta
            )

        self._global_shared_state = FrozenTensorMap(new_state)
        self._current_round_id = spec.round_id
        self._last_committed_round_nonce = spec.round_nonce
        self._model_version += 1
        self._active_round = None
        self._active_upload_token = None
        self._authorized_sample_counts = None
        return FederatedBroadcast(
            round_id=spec.round_id,
            base_model_version=spec.base_model_version,
            model_version=self._model_version,
            round_nonce=spec.round_nonce,
            round_authorization_public_key=(
                self._round_authorization_public_key
            ),
            participant_platform_ids=spec.participant_platform_ids,
            total_sample_count=total_sample_count,
            model_updated=True,
            shared_state=self._global_shared_state,
        )

    def __reduce_ex__(self, protocol: int) -> object:
        del protocol
        raise TypeError(
            "federated servers require explicit quiescent checkpoints"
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
        pairwise_key_provider: PairwiseKeyProvider | None = None,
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
        if config.enabled and config.secure_aggregation_enabled:
            if pairwise_key_provider is None:
                raise ValueError(
                    "secure aggregation requires a pairwise key provider"
                )
            if (
                getattr(pairwise_key_provider, "platform_id", None)
                != platform_id
                or getattr(
                    pairwise_key_provider,
                    "provider_name",
                    None,
                )
                != config.pairwise_mask_provider_name
            ):
                raise ValueError(
                    "pairwise key provider identity or name differs"
                )
        elif pairwise_key_provider is not None:
            raise ValueError(
                "pairwise key provider is only allowed in secure mode"
            )
        self.platform_id = platform_id
        self._config = config
        self._pairwise_key_provider = pairwise_key_provider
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
        self._round_authorization_public_key = bytes(
            initial_broadcast.round_authorization_public_key
        )
        self._round_verification_key = Ed25519PublicKey.from_public_bytes(
            self._round_authorization_public_key
        )
        self._active_round_id = initial_broadcast.round_id
        self._active_model_version = initial_broadcast.model_version
        self._consumed_round_nonces = {
            initial_broadcast.round_nonce
        }
        self._active_spec: FederatedRoundSpec | None = None
        self._working_network: CrossValueNetwork | None = None
        self._pretraining_personalized_state: FrozenTensorMap | None = None
        self._base_global_state: FrozenTensorMap | None = None
        self._round_trained = False
        self._readiness_declared = False
        self._update_built = False
        self._local_sample_count = 0
        self._pre_round_optimizer_state: dict[str, object] | None = None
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
    def federation_enabled(self) -> bool:
        return self._config.enabled

    @property
    def secure_aggregation_enabled(self) -> bool:
        return self._config.secure_aggregation_enabled

    @property
    def active_round_id(self) -> int:
        return self._active_round_id

    @property
    def active_model_version(self) -> int:
        return self._active_model_version

    @property
    def has_pending_activation(self) -> bool:
        return self._pending_network is not None

    @property
    def pending_round_id(self) -> int | None:
        return self._pending_round_id

    @property
    def pending_model_version(self) -> int | None:
        return self._pending_model_version

    def quiescent_checkpoint_state(
        self,
    ) -> FederatedClientCheckpoint:
        """Copy personalized numeric state outside a federated attempt."""
        if (
            self._active_spec is not None
            or self._working_network is not None
            or self._pretraining_personalized_state is not None
            or self._base_global_state is not None
            or self._pre_round_optimizer_state is not None
        ):
            raise RuntimeError(
                "cannot checkpoint an active federated round"
            )
        pending_state = (
            None
            if self._pending_network is None
            else _checkpoint_tensor_state(
                self._pending_network.state_dict()
            )
        )
        return FederatedClientCheckpoint(
            schema_version=_QUIESCENT_CHECKPOINT_SCHEMA_VERSION,
            config=self._config,
            platform_id=self.platform_id,
            behavior_network_state=_checkpoint_tensor_state(
                self._behavior_network.state_dict()
            ),
            optimizer_state=deepcopy(self._optimizer.state_dict()),
            active_round_id=self._active_round_id,
            active_model_version=self._active_model_version,
            pending_network_state=pending_state,
            pending_round_id=self._pending_round_id,
            pending_model_version=self._pending_model_version,
            global_round_id=self._global_reference.round_id,
            global_model_version=self._global_reference.model_version,
            global_round_nonce=self._global_reference.round_nonce,
            global_shared_state=_checkpoint_tensor_state(
                self._global_reference.shared_state
            ),
            retired_round_authorization_public_key=(
                self._round_authorization_public_key
            ),
            consumed_round_nonces=tuple(
                sorted(self._consumed_round_nonces)
            ),
        )

    @classmethod
    def resume_from_quiescent_checkpoint(
        cls,
        *,
        config: FederatedConfig,
        initial_broadcast: FederatedBroadcast,
        initialization_seed: int,
        checkpoint: FederatedClientCheckpoint,
        pairwise_key_provider: PairwiseKeyProvider | None = None,
        device: str | torch.device = "cpu",
    ) -> FederatedClient:
        """Load client numerics while binding a fresh server verifier."""
        if type(checkpoint) is not FederatedClientCheckpoint:
            raise TypeError(
                "checkpoint must be FederatedClientCheckpoint"
            )
        if checkpoint.config != config:
            raise ValueError(
                "federated client checkpoint config differs"
            )
        if type(initial_broadcast) is not FederatedBroadcast:
            raise TypeError(
                "initial_broadcast must be a FederatedBroadcast"
            )
        _validate_broadcast_boundary(initial_broadcast)
        if (
            initial_broadcast.model_updated
            or initial_broadcast.total_sample_count != 0
            or initial_broadcast.base_model_version
            != initial_broadcast.model_version
        ):
            raise ValueError(
                "client resume requires a quiescent server snapshot"
            )
        if (
            initial_broadcast.round_id
            != checkpoint.global_round_id
            or initial_broadcast.model_version
            != checkpoint.global_model_version
            or initial_broadcast.round_nonce
            != checkpoint.global_round_nonce
        ):
            raise ValueError(
                "resumed server snapshot differs from client checkpoint"
            )
        if (
            initial_broadcast.round_authorization_public_key
            == checkpoint.retired_round_authorization_public_key
        ):
            raise ValueError(
                "client resume requires a fresh server verifier"
            )
        _validate_tensor_schema(
            checkpoint.global_shared_state,
            initial_broadcast.shared_state,
            context="resumed server snapshot",
        )
        if any(
            not torch.equal(
                checkpoint.global_shared_state[name],
                initial_broadcast.shared_state[name],
            )
            for name in checkpoint.global_shared_state
        ):
            raise ValueError(
                "resumed server model differs from client checkpoint"
            )

        resumed = cls(
            platform_id=checkpoint.platform_id,
            config=config,
            initial_broadcast=initial_broadcast,
            initialization_seed=initialization_seed,
            pairwise_key_provider=pairwise_key_provider,
            device=device,
        )
        _load_network_checkpoint(
            resumed._behavior_network,
            checkpoint.behavior_network_state,
            context="client behavior checkpoint",
        )
        if checkpoint.pending_network_state is None:
            resumed._pending_network = None
        else:
            pending = _initialized_network(
                config=config,
                seed=initialization_seed,
                device=resumed._device,
            )
            _load_network_checkpoint(
                pending,
                checkpoint.pending_network_state,
                context="client pending checkpoint",
            )
            resumed._pending_network = pending
        resumed._active_round_id = checkpoint.active_round_id
        resumed._active_model_version = (
            checkpoint.active_model_version
        )
        resumed._pending_round_id = checkpoint.pending_round_id
        resumed._pending_model_version = (
            checkpoint.pending_model_version
        )
        optimizer_network = (
            resumed._pending_network
            if resumed._pending_network is not None
            else resumed._behavior_network
        )
        resumed._optimizer = resumed._new_optimizer(optimizer_network)
        resumed._optimizer.load_state_dict(
            deepcopy(checkpoint.optimizer_state)
        )
        _validate_optimizer_finite(resumed._optimizer)
        resumed._global_reference = _clone_broadcast(
            initial_broadcast
        )
        resumed._round_authorization_public_key = bytes(
            initial_broadcast.round_authorization_public_key
        )
        resumed._round_verification_key = (
            Ed25519PublicKey.from_public_bytes(
                resumed._round_authorization_public_key
            )
        )
        resumed._consumed_round_nonces = set(
            checkpoint.consumed_round_nonces
        )
        resumed._consumed_round_nonces.add(
            initial_broadcast.round_nonce
        )
        return resumed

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
        try:
            self._round_verification_key.verify(
                spec.server_signature,
                _round_spec_signature_payload(
                    round_id=spec.round_id,
                    base_model_version=spec.base_model_version,
                    round_nonce=spec.round_nonce,
                    quantization_scale=spec.quantization_scale,
                    upload_authorization_commitment=(
                        spec.upload_authorization_commitment
                    ),
                    participant_platform_ids=(
                        spec.participant_platform_ids
                    ),
                ),
            )
        except InvalidSignature as error:
            raise ValueError(
                "federated round spec has an invalid server signature"
            ) from error
        if (
            spec.participant_platform_ids
            != tuple(self._config.participant_platform_ids)
            or self.platform_id not in spec.participant_platform_ids
        ):
            raise ValueError("federated round participant set differs")
        if (
            spec.quantization_scale
            != self._config.secure_quantization_scale
        ):
            raise ValueError(
                "federated round quantization scale differs"
            )
        if spec.round_id != self._global_reference.round_id + 1:
            raise ValueError("client received a stale or future round")
        if spec.round_nonce in self._consumed_round_nonces:
            raise ValueError("client received a reused round nonce")
        if (
            spec.base_model_version
            != self._global_reference.model_version
        ):
            raise ValueError(
                "client received a stale or future base model version"
            )

        working = deepcopy(self._behavior_network).to(self._device)
        optimizer_state = deepcopy(self._optimizer.state_dict())
        self._pre_round_optimizer_state = deepcopy(optimizer_state)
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
        self._readiness_declared = False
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

    def declare_readiness(self) -> FederatedContributionReadiness:
        """Expose only round metadata and sample count for a trainer barrier."""
        spec, _ = self._require_open_round()
        if not self._round_trained:
            raise RuntimeError("client must finish local training first")
        if self._update_built:
            raise RuntimeError(
                "client cannot declare readiness after building an update"
            )
        self._readiness_declared = True
        return FederatedContributionReadiness(
            schema_version=_READINESS_SCHEMA_VERSION,
            platform_id=self.platform_id,
            round_id=spec.round_id,
            base_model_version=spec.base_model_version,
            round_nonce=spec.round_nonce,
            quantization_scale=spec.quantization_scale,
            sample_count=self._local_sample_count,
        )

    def build_update(
        self,
        authorization: FederatedUploadAuthorization | None = None,
    ) -> FederatedClientUpdate | MaskedFederatedClientUpdate:
        spec, working = self._require_open_round()
        if not self._round_trained:
            raise RuntimeError("client must finish local training first")
        if self._update_built:
            raise RuntimeError("client already built its round update")
        if self._config.secure_aggregation_enabled:
            if not self._readiness_declared:
                raise RuntimeError(
                    "secure upload preflight readiness is required"
                )
            if type(authorization) is not FederatedUploadAuthorization:
                raise RuntimeError(
                    "secure upload preflight authorization is required"
                )
            _validate_upload_authorization_boundary(authorization)
            if (
                authorization.round_id != spec.round_id
                or authorization.base_model_version
                != spec.base_model_version
                or authorization.round_nonce != spec.round_nonce
                or authorization.quantization_scale
                != spec.quantization_scale
                or authorization.participant_platform_ids
                != spec.participant_platform_ids
            ):
                raise ValueError(
                    "upload authorization differs from active round"
                )
            expected_commitment = _upload_authorization_commitment(
                upload_token=authorization.upload_token,
                round_id=authorization.round_id,
                base_model_version=authorization.base_model_version,
                round_nonce=authorization.round_nonce,
                quantization_scale=authorization.quantization_scale,
                participant_platform_ids=(
                    authorization.participant_platform_ids
                ),
            )
            if not secrets.compare_digest(
                expected_commitment,
                spec.upload_authorization_commitment,
            ):
                raise ValueError(
                    "upload authorization was not issued for this round"
                )
        elif authorization is not None:
            raise ValueError(
                "upload authorization is only valid in secure mode"
            )
        if self._base_global_state is None:
            raise AssertionError("client lost its global round reference")
        local_end = working.shared_state_dict()
        weighted_delta = {
            name: (
                local_end[name] - self._base_global_state[name]
            ) * self._local_sample_count
            for name in self._base_global_state
        }
        if self._config.secure_aggregation_enabled:
            encoded_weighted_delta = _encode_weighted_delta(
                weighted_delta,
                quantization_scale=spec.quantization_scale,
                participant_count=len(spec.participant_platform_ids),
            )
            update: (
                FederatedClientUpdate
                | MaskedFederatedClientUpdate
            ) = MaskedFederatedClientUpdate(
                schema_version=_MASKED_UPDATE_SCHEMA_VERSION,
                platform_id=self.platform_id,
                round_id=spec.round_id,
                base_model_version=spec.base_model_version,
                round_nonce=spec.round_nonce,
                quantization_scale=spec.quantization_scale,
                sample_count=self._local_sample_count,
                masked_weighted_shared_delta=self._mask_weighted_delta(
                    encoded_weighted_delta=encoded_weighted_delta,
                    spec=spec,
                ),
            )
        else:
            update = FederatedClientUpdate(
                platform_id=self.platform_id,
                round_id=spec.round_id,
                base_model_version=spec.base_model_version,
                round_nonce=spec.round_nonce,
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
        if broadcast.round_nonce != spec.round_nonce:
            raise ValueError(
                "broadcast has a stale or future round nonce"
            )
        if (
            broadcast.round_authorization_public_key
            != self._round_authorization_public_key
        ):
            raise ValueError(
                "broadcast round authorization public key differs"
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
            self._consumed_round_nonces.add(broadcast.round_nonce)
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
        self._consumed_round_nonces.add(broadcast.round_nonce)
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

    def abort_round(self, spec: FederatedRoundSpec) -> None:
        """Discard an aborted attempt and permanently consume its mask domain."""
        active_spec, _ = self._require_open_round()
        if type(spec) is not FederatedRoundSpec or spec != active_spec:
            raise ValueError("client abort spec differs from active attempt")
        if self._pre_round_optimizer_state is None:
            raise AssertionError("client lost its pre-round optimizer state")
        self._optimizer = self._new_optimizer(
            self._behavior_network
        )
        self._optimizer.load_state_dict(
            deepcopy(self._pre_round_optimizer_state)
        )
        self._consumed_round_nonces.add(spec.round_nonce)
        self._clear_open_round()

    def knowledge_embedding(
        self,
        authorized_features: tuple[float, ...],
    ) -> FrozenFederatedEmbedding:
        return self.knowledge_embeddings(
            {"single": authorized_features}
        )["single"]

    def knowledge_embeddings(
        self,
        authorized_features_by_parcel_id: Mapping[
            str,
            tuple[float, ...],
        ],
    ) -> Mapping[str, FrozenFederatedEmbedding]:
        """Encode a parcel batch in one vectorized network forward pass."""
        features_by_parcel_id = {
            parcel_id: self._validate_features(features)
            for parcel_id, features in sorted(
                authorized_features_by_parcel_id.items()
            )
        }
        for parcel_id in features_by_parcel_id:
            _require_id("parcel_id", parcel_id)
        if not features_by_parcel_id:
            return MappingProxyType({})
        if not self._config.enabled:
            neutral = neutral_federated_embedding(self._config)
            return MappingProxyType(
                {
                    parcel_id: neutral
                    for parcel_id in features_by_parcel_id
                }
            )
        tensor = torch.tensor(
            tuple(features_by_parcel_id.values()),
            dtype=torch.float32,
            device=self._device,
        )
        self._behavior_network.eval()
        with torch.no_grad():
            encoded = (
                self._behavior_network.encode(tensor)
                .detach()
                .cpu()
            )
        return MappingProxyType(
            {
                parcel_id: FrozenFederatedEmbedding(
                    federated_round_id=self._active_round_id,
                    federated_model_version=(
                        self._active_model_version
                    ),
                    values=tuple(float(value) for value in row),
                )
                for parcel_id, row in zip(
                    features_by_parcel_id,
                    encoded,
                    strict=True,
                )
            }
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

    def _mask_weighted_delta(
        self,
        *,
        encoded_weighted_delta: Mapping[str, torch.Tensor],
        spec: FederatedRoundSpec,
    ) -> FrozenIntegerTensorMap:
        provider = self._pairwise_key_provider
        if provider is None:
            raise AssertionError(
                "secure client lost its pairwise key provider"
        )
        masked_payload: dict[str, torch.Tensor] = {}
        for tensor_name in sorted(encoded_weighted_delta):
            encoded_tensor = encoded_weighted_delta[tensor_name]
            masked_tensor = encoded_tensor.clone()
            for peer_platform_id in spec.participant_platform_ids:
                if peer_platform_id == self.platform_id:
                    continue
                pairwise_mask = provider.derive_mask(
                    peer_platform_id=peer_platform_id,
                    round_id=spec.round_id,
                    base_model_version=spec.base_model_version,
                    round_nonce=spec.round_nonce,
                    quantization_scale=spec.quantization_scale,
                    tensor_name=tensor_name,
                    shape=tuple(encoded_tensor.shape),
                    dtype=str(encoded_tensor.dtype),
                )
                if (
                    not isinstance(pairwise_mask, torch.Tensor)
                    or pairwise_mask.device.type != "cpu"
                    or pairwise_mask.shape != encoded_tensor.shape
                    or pairwise_mask.dtype != _RING_DTYPE
                ):
                    raise ValueError(
                        "pairwise provider returned an invalid mask"
                    )
                if peer_platform_id < self.platform_id:
                    masked_tensor = masked_tensor + pairwise_mask
                else:
                    masked_tensor = masked_tensor - pairwise_mask
            masked_payload[tensor_name] = masked_tensor
        return FrozenIntegerTensorMap(masked_payload)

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
        self._readiness_declared = False
        self._update_built = False
        self._pre_round_optimizer_state = None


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


def _checkpoint_tensor_state(
    state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Return a finite, CPU-only tensor state safe for serialization."""
    frozen = FrozenTensorMap(state)
    return {name: frozen[name] for name in frozen}


def _load_network_checkpoint(
    network: CrossValueNetwork,
    state: Mapping[str, torch.Tensor],
    *,
    context: str,
) -> None:
    expected = network.state_dict()
    _validate_tensor_schema(state, expected, context=context)
    network.load_state_dict(
        {
            name: state[name].to(
                device=next(network.parameters()).device
            )
            for name in expected
        },
        strict=True,
    )
    _validate_network_finite(network)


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


def _validate_masked_tensor_schema(
    received: Mapping[str, torch.Tensor],
    expected: Mapping[str, torch.Tensor],
    *,
    context: str,
) -> None:
    if set(received) != set(expected):
        raise ValueError(f"{context} tensor keys differ")
    for name in expected:
        tensor = received[name]
        if tensor.shape != expected[name].shape:
            raise ValueError(f"{context} tensor shape differs")
        if tensor.dtype != _RING_DTYPE:
            raise ValueError(f"{context} tensor dtype differs")


def _encode_weighted_delta(
    weighted_delta: Mapping[str, torch.Tensor],
    *,
    quantization_scale: int,
    participant_count: int,
) -> FrozenIntegerTensorMap:
    _require_positive_int("quantization_scale", quantization_scale)
    _require_positive_int("participant_count", participant_count)
    per_client_abs_limit = ((1 << 62) - 1) // participant_count
    try:
        scale_amount = float(quantization_scale)
    except OverflowError as error:
        raise OverflowError(
            "quantization scale exceeds the secure int64 ring bound"
        ) from error
    encoded: dict[str, torch.Tensor] = {}
    for name, tensor in weighted_delta.items():
        scaled = (
            tensor.detach().cpu().to(torch.float64)
            * scale_amount
        )
        if not bool(torch.isfinite(scaled).all()):
            raise FloatingPointError(
                "weighted delta cannot be represented for secure encoding"
            )
        rounded = torch.round(scaled)
        if bool(torch.any(torch.abs(rounded) > per_client_abs_limit)):
            raise OverflowError(
                "weighted delta exceeds the secure int64 ring bound"
            )
        encoded[name] = rounded.to(_RING_DTYPE)
    return FrozenIntegerTensorMap(encoded)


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
        _require_id("update round_nonce", update.round_nonce)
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


def _validate_readiness_boundary(
    readiness: FederatedContributionReadiness,
) -> None:
    try:
        if (
            type(readiness.schema_version) is not int
            or readiness.schema_version != _READINESS_SCHEMA_VERSION
        ):
            raise ValueError("unsupported readiness schema version")
        _require_id("readiness platform_id", readiness.platform_id)
        _require_positive_int("readiness round_id", readiness.round_id)
        _require_nonnegative_int(
            "readiness base_model_version",
            readiness.base_model_version,
        )
        _require_id("readiness round_nonce", readiness.round_nonce)
        _require_positive_int(
            "readiness quantization_scale",
            readiness.quantization_scale,
        )
        _require_nonnegative_int(
            "readiness sample_count",
            readiness.sample_count,
        )
    except AttributeError as error:
        raise TypeError("readiness record is incomplete") from error


def _validate_upload_authorization_boundary(
    authorization: FederatedUploadAuthorization,
) -> None:
    try:
        if (
            type(authorization.schema_version) is not int
            or authorization.schema_version
            != _UPLOAD_AUTHORIZATION_SCHEMA_VERSION
        ):
            raise ValueError(
                "unsupported upload authorization schema version"
            )
        _require_positive_int(
            "authorization round_id",
            authorization.round_id,
        )
        _require_nonnegative_int(
            "authorization base_model_version",
            authorization.base_model_version,
        )
        _require_id(
            "authorization round_nonce",
            authorization.round_nonce,
        )
        _require_positive_int(
            "authorization quantization_scale",
            authorization.quantization_scale,
        )
        participants = authorization.participant_platform_ids
        upload_token = authorization.upload_token
    except AttributeError as error:
        raise TypeError(
            "upload authorization record is incomplete"
        ) from error
    if participants != _validated_participants(participants):
        raise ValueError(
            "upload authorization participant schema is not canonical"
        )
    if (
        type(upload_token) is not bytes
        or len(upload_token) != _UPLOAD_TOKEN_BYTES
    ):
        raise ValueError("upload authorization token has an invalid size")


def _validate_masked_update_boundary(
    update: MaskedFederatedClientUpdate,
) -> None:
    try:
        if (
            type(update.schema_version) is not int
            or update.schema_version != _MASKED_UPDATE_SCHEMA_VERSION
        ):
            raise ValueError(
                "unsupported masked update schema version"
            )
        _require_id("update platform_id", update.platform_id)
        _require_positive_int("update round_id", update.round_id)
        _require_nonnegative_int(
            "update base_model_version",
            update.base_model_version,
        )
        _require_id("update round_nonce", update.round_nonce)
        _require_positive_int(
            "update quantization_scale",
            update.quantization_scale,
        )
        _require_nonnegative_int(
            "update sample_count",
            update.sample_count,
        )
        masked_payload = update.masked_weighted_shared_delta
    except AttributeError as error:
        raise TypeError("masked client update record is incomplete") from error
    if type(masked_payload) is not FrozenIntegerTensorMap:
        raise TypeError(
            "masked client tensor payload must be FrozenIntegerTensorMap"
        )


def _update_tensor_payload(
    update: FederatedClientUpdate | MaskedFederatedClientUpdate,
) -> Mapping[str, torch.Tensor]:
    if type(update) is FederatedClientUpdate:
        return update.weighted_shared_delta
    if type(update) is MaskedFederatedClientUpdate:
        return update.masked_weighted_shared_delta
    raise TypeError("unsupported federated client update type")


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
        _require_id("broadcast round_nonce", broadcast.round_nonce)
        _require_fixed_bytes(
            "broadcast round_authorization_public_key",
            broadcast.round_authorization_public_key,
            size=_ED25519_PUBLIC_KEY_BYTES,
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
        round_nonce=broadcast.round_nonce,
        round_authorization_public_key=(
            broadcast.round_authorization_public_key
        ),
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


def _upload_authorization_commitment(
    *,
    upload_token: bytes,
    round_id: int,
    base_model_version: int,
    round_nonce: str,
    quantization_scale: int,
    participant_platform_ids: tuple[str, ...],
) -> str:
    if (
        type(upload_token) is not bytes
        or len(upload_token) != _UPLOAD_TOKEN_BYTES
    ):
        raise ValueError("upload token has an invalid size")
    _require_positive_int("round_id", round_id)
    _require_nonnegative_int("base_model_version", base_model_version)
    _require_id("round_nonce", round_nonce)
    _require_positive_int("quantization_scale", quantization_scale)
    participants = _validated_participants(participant_platform_ids)
    parts = (
        _UPLOAD_AUTHORIZATION_DOMAIN.encode("utf-8"),
        upload_token,
        str(round_id).encode("utf-8"),
        str(base_model_version).encode("utf-8"),
        round_nonce.encode("utf-8"),
        str(quantization_scale).encode("utf-8"),
        *(
            platform_id.encode("utf-8")
            for platform_id in participants
        ),
    )
    encoded = b"".join(
        len(part).to_bytes(4, "big") + part
        for part in parts
    )
    return sha256(encoded).hexdigest()


def _round_spec_signature_payload(
    *,
    round_id: int,
    base_model_version: int,
    round_nonce: str,
    quantization_scale: int,
    upload_authorization_commitment: str,
    participant_platform_ids: tuple[str, ...],
) -> bytes:
    _require_positive_int("round_id", round_id)
    _require_nonnegative_int("base_model_version", base_model_version)
    _require_id("round_nonce", round_nonce)
    _require_positive_int("quantization_scale", quantization_scale)
    _require_sha256_hex(
        "upload_authorization_commitment",
        upload_authorization_commitment,
    )
    participants = _validated_participants(participant_platform_ids)
    parts = (
        _ROUND_SPEC_SIGNATURE_DOMAIN.encode("utf-8"),
        str(round_id).encode("utf-8"),
        str(base_model_version).encode("utf-8"),
        round_nonce.encode("utf-8"),
        str(quantization_scale).encode("utf-8"),
        upload_authorization_commitment.encode("utf-8"),
        *(
            platform_id.encode("utf-8")
            for platform_id in participants
        ),
    )
    return b"".join(
        len(part).to_bytes(4, "big") + part
        for part in parts
    )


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


def _require_sha256_hex(name: str, value: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or value.lower() != value
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


def _require_fixed_bytes(name: str, value: bytes, *, size: int) -> None:
    if type(value) is not bytes or len(value) != size:
        raise ValueError(f"{name} must contain exactly {size} bytes")


def _require_nonnegative_int(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _require_positive_int(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
