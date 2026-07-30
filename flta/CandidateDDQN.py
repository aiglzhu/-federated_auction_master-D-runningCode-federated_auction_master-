"""Platform-private two-action DDQN for candidate BID/SKIP decisions."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from math import isfinite
from types import MappingProxyType
from typing import Any, Mapping, Protocol

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from config import DDQNConfig, ExperimentConfig, SeedDomain
from env.Domain import (
    CandidateAction,
    CandidateParticipationDecision,
    CandidateParticipationObservation,
    CandidateParticipationRecord,
    DecisionFrameRef,
    FrozenFederatedEmbedding,
    ServingAssignmentReceipt,
)
from flta.FederatedFeatures import (
    TaskFederatedFeatureInput,
    TaskRole,
)


_ACTION_BY_INDEX = (CandidateAction.SKIP, CandidateAction.BID)
_INDEX_BY_ACTION = {
    action: index for index, action in enumerate(_ACTION_BY_INDEX)
}
_CHECKPOINT_SCHEMA_VERSION = 1


class CandidateFederatedClient(Protocol):
    platform_id: str
    active_round_id: int
    active_model_version: int

    def knowledge_embeddings(
        self,
        authorized_features_by_parcel_id: Mapping[
            str, tuple[float, ...]
        ],
    ) -> Mapping[str, FrozenFederatedEmbedding]: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class EncodedCandidateState:
    platform_id: str
    parcel_token: str
    local_observation: tuple[float, ...]
    own_history: tuple[float, ...]
    federated_embedding: tuple[float, ...]
    action_mask: tuple[bool, bool]
    environment_time_s: int
    decision_frame_id: str
    behavior_federated_round_id: int
    behavior_federated_model_version: int

    def __post_init__(self) -> None:
        _require_id("platform_id", self.platform_id)
        _require_id("parcel_token", self.parcel_token)
        _require_id("decision_frame_id", self.decision_frame_id)
        for name in (
            "local_observation",
            "own_history",
            "federated_embedding",
        ):
            values = tuple(float(value) for value in getattr(self, name))
            if not values or any(not isfinite(value) for value in values):
                raise ValueError(f"{name} must contain finite values")
            object.__setattr__(self, name, values)
        object.__setattr__(
            self,
            "action_mask",
            _validated_action_mask(self.action_mask),
        )
        _require_nonnegative_int(
            "environment_time_s", self.environment_time_s
        )
        _require_nonnegative_int(
            "behavior_federated_round_id",
            self.behavior_federated_round_id,
        )
        _require_nonnegative_int(
            "behavior_federated_model_version",
            self.behavior_federated_model_version,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class CandidateDDQNTransition:
    transition_id: str
    platform_id: str
    parcel_token: str
    assignment_id: str | None
    local_observation: tuple[float, ...]
    own_history: tuple[float, ...]
    federated_embedding: tuple[float, ...]
    action: CandidateAction
    reward_amount: float
    action_mask: tuple[bool, bool]
    environment_time_s: int
    decision_frame_id: str
    behavior_federated_round_id: int
    behavior_federated_model_version: int
    done: bool = True

    def __post_init__(self) -> None:
        _require_id("transition_id", self.transition_id)
        _require_id("platform_id", self.platform_id)
        _require_id("parcel_token", self.parcel_token)
        _require_id("decision_frame_id", self.decision_frame_id)
        if self.assignment_id is not None:
            _require_id("assignment_id", self.assignment_id)
        for name in (
            "local_observation",
            "own_history",
            "federated_embedding",
        ):
            values = tuple(float(value) for value in getattr(self, name))
            if not values or any(not isfinite(value) for value in values):
                raise ValueError(f"{name} must contain finite values")
            object.__setattr__(self, name, values)
        if not isinstance(self.action, CandidateAction):
            raise ValueError("action must be a CandidateAction")
        if not isfinite(float(self.reward_amount)):
            raise ValueError("reward_amount must be finite")
        mask = _validated_action_mask(self.action_mask)
        if not mask[_INDEX_BY_ACTION[self.action]]:
            raise ValueError("transition action is masked")
        object.__setattr__(self, "action_mask", mask)
        if self.done is not True:
            raise ValueError("candidate lot transitions must be terminal")
        _require_nonnegative_int(
            "environment_time_s", self.environment_time_s
        )
        _require_nonnegative_int(
            "behavior_federated_round_id",
            self.behavior_federated_round_id,
        )
        _require_nonnegative_int(
            "behavior_federated_model_version",
            self.behavior_federated_model_version,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class CandidateUpdateStats:
    optimization_step: int
    loss_amount: float
    mean_target_amount: float
    target_synced: bool


class CandidateQNetwork(nn.Module):
    def __init__(self, config: DDQNConfig) -> None:
        super().__init__()
        input_dimension = (
            config.local_feature_dim
            + config.release_history_dim
            + config.federated_embedding_dim
        )
        layers: list[nn.Module] = []
        previous = input_dimension
        for hidden in config.hidden_dims:
            layers.extend((nn.Linear(previous, hidden), nn.ReLU()))
            previous = hidden
        self.hidden_layers = nn.Sequential(*layers)
        self.output_layer = nn.Linear(previous, len(_ACTION_BY_INDEX))

    def forward(
        self,
        local_observation: torch.Tensor,
        own_history: torch.Tensor,
        federated_embedding: torch.Tensor,
    ) -> torch.Tensor:
        values = torch.cat(
            (
                local_observation,
                own_history,
                federated_embedding.detach(),
            ),
            dim=-1,
        )
        return self.output_layer(self.hidden_layers(values))


class CandidateReplayBuffer:
    __slots__ = (
        "_capacity",
        "_cursor",
        "_platform_id",
        "_rng",
        "_seen",
        "_size",
        "_storage",
    )

    def __init__(
        self,
        *,
        platform_id: str,
        capacity: int,
        seed: int,
    ) -> None:
        self._platform_id = platform_id
        self._capacity = capacity
        self._storage: list[CandidateDDQNTransition | None] = (
            [None] * capacity
        )
        self._cursor = 0
        self._size = 0
        self._seen: dict[str, CandidateDDQNTransition] = {}
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self._size

    def append(self, transition: CandidateDDQNTransition) -> None:
        if transition.platform_id != self._platform_id:
            raise ValueError("candidate transition belongs to another platform")
        previous = self._seen.get(transition.transition_id)
        if previous is not None:
            if previous != transition:
                raise ValueError(
                    "conflicting candidate transition identity"
                )
            return
        replaced = self._storage[self._cursor]
        if replaced is not None:
            self._seen.pop(replaced.transition_id, None)
        self._storage[self._cursor] = transition
        self._seen[transition.transition_id] = transition
        self._cursor = (self._cursor + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)

    def sample(
        self, batch_size: int
    ) -> tuple[CandidateDDQNTransition, ...]:
        if batch_size <= 0 or batch_size > self._size:
            raise ValueError("invalid candidate replay batch size")
        positions = self._rng.choice(
            self._size, size=batch_size, replace=False
        )
        result: list[CandidateDDQNTransition] = []
        for position in np.atleast_1d(positions):
            item = self._storage[int(position)]
            if item is None:
                raise AssertionError("candidate replay contains an empty slot")
            result.append(item)
        return tuple(result)

    def state_dict(self) -> dict[str, Any]:
        return {
            "platform_id": self._platform_id,
            "capacity": self._capacity,
            "storage": tuple(self._storage),
            "cursor": self._cursor,
            "size": self._size,
            "rng_state": deepcopy(self._rng.bit_generator.state),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if (
            state.get("platform_id") != self._platform_id
            or state.get("capacity") != self._capacity
        ):
            raise ValueError("candidate replay checkpoint identity differs")
        storage = list(state["storage"])
        if len(storage) != self._capacity:
            raise ValueError("candidate replay storage length differs")
        self._storage = storage
        self._cursor = int(state["cursor"])
        self._size = int(state["size"])
        self._seen = {
            item.transition_id: item
            for item in storage
            if item is not None
        }
        self._rng.bit_generator.state = deepcopy(state["rng_state"])


class CandidateDDQNAgent:
    """Independent candidate policy, learner, replay, optimizer, and RNG."""

    __slots__ = (
        "_active_episode",
        "_active_federated_model_version",
        "_active_federated_round_id",
        "_config",
        "_device",
        "_environment_steps",
        "_exploration_rng",
        "_federated_client",
        "_federated_input_dim",
        "_fare_scale",
        "_fleet_size",
        "_last_frame",
        "_last_records",
        "_last_states",
        "_optimization_steps",
        "_replay",
        "_simulation_end_time_s",
        "online_network",
        "optimizer",
        "platform_id",
        "target_network",
    )

    def __init__(
        self,
        *,
        platform_id: str,
        config: DDQNConfig,
        simulation_end_time_s: int,
        fleet_size: int,
        fare_scale: float,
        federated_input_dim: int,
        initialization_seed: int,
        exploration_seed: int,
        replay_seed: int,
        federated_client: CandidateFederatedClient | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        _require_id("platform_id", platform_id)
        config.validate()
        for name, value in (
            ("simulation_end_time_s", simulation_end_time_s),
            ("fleet_size", fleet_size),
            ("federated_input_dim", federated_input_dim),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be positive")
        if not isfinite(float(fare_scale)) or fare_scale <= 0:
            raise ValueError("fare_scale must be positive and finite")
        if (
            federated_client is not None
            and federated_client.platform_id != platform_id
        ):
            raise ValueError("candidate FL client belongs to another platform")
        self.platform_id = platform_id
        self._config = config
        self._simulation_end_time_s = simulation_end_time_s
        self._fleet_size = fleet_size
        self._fare_scale = float(fare_scale)
        self._federated_input_dim = federated_input_dim
        self._federated_client = federated_client
        self._device = torch.device(device)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(initialization_seed)
            self.online_network = CandidateQNetwork(config).to(self._device)
        self.target_network = deepcopy(self.online_network).to(self._device)
        self.target_network.requires_grad_(False)
        self.target_network.eval()
        self.optimizer = torch.optim.Adam(
            self.online_network.parameters(),
            lr=config.learning_rate,
        )
        self._replay = CandidateReplayBuffer(
            platform_id=platform_id,
            capacity=config.replay_capacity,
            seed=replay_seed,
        )
        self._exploration_rng = np.random.default_rng(exploration_seed)
        self._environment_steps = 0
        self._optimization_steps = 0
        self._active_federated_round_id = 0
        self._active_federated_model_version = 0
        self._active_episode: tuple[str, str, bool] | None = None
        self._last_frame = None
        self._last_states: Mapping[str, EncodedCandidateState] = (
            MappingProxyType({})
        )
        self._last_records: tuple[CandidateParticipationRecord, ...] = ()

    @classmethod
    def from_experiment_config(
        cls,
        *,
        platform_id: str,
        experiment_config: ExperimentConfig,
        federated_client: CandidateFederatedClient | None = None,
        device: str | torch.device = "cpu",
    ) -> CandidateDDQNAgent:
        return cls(
            platform_id=platform_id,
            config=experiment_config.ddqn,
            simulation_end_time_s=experiment_config.simulation.end_time_s,
            fleet_size=experiment_config.ev.for_platform(
                platform_id
            ).vehicles_per_platform,
            fare_scale=experiment_config.parcel.pickup_fare_amount,
            federated_input_dim=(
                experiment_config.federated.shared_input_dim
            ),
            initialization_seed=experiment_config.derive_seed(
                SeedDomain.DDQN_INIT,
                platform_id,
                stream_index=1,
            ),
            exploration_seed=experiment_config.derive_seed(
                SeedDomain.DDQN_EXPLORATION,
                platform_id,
                stream_index=1,
            ),
            replay_seed=experiment_config.derive_seed(
                SeedDomain.DDQN_REPLAY,
                platform_id,
                stream_index=1,
            ),
            federated_client=federated_client,
            device=device,
        )

    @property
    def replay(self) -> CandidateReplayBuffer:
        return self._replay

    @property
    def exploration_rng(self) -> np.random.Generator:
        return self._exploration_rng

    @property
    def active_federated_round_id(self) -> int:
        return self._active_federated_round_id

    @property
    def active_federated_model_version(self) -> int:
        return self._active_federated_model_version

    @property
    def epsilon(self) -> float:
        fraction = min(
            1.0,
            self._environment_steps
            / self._config.epsilon_decay_steps,
        )
        return (
            self._config.epsilon_start
            + fraction
            * (
                self._config.epsilon_end
                - self._config.epsilon_start
            )
        )

    def begin_episode(
        self,
        *,
        environment_id: str,
        episode_id: str,
        explore: bool,
        federated_round_id: int,
        federated_model_version: int,
    ) -> None:
        if self._active_episode is not None:
            raise RuntimeError("candidate episode is already active")
        _require_id("environment_id", environment_id)
        _require_id("episode_id", episode_id)
        if not isinstance(explore, bool):
            raise ValueError("explore must be bool")
        client = self._federated_client
        if client is not None and (
            client.active_round_id != federated_round_id
            or client.active_model_version != federated_model_version
        ):
            raise ValueError("candidate FL client differs from behavior lock")
        self._active_federated_round_id = federated_round_id
        self._active_federated_model_version = federated_model_version
        self._active_episode = (environment_id, episode_id, explore)
        self._last_frame = None
        self._last_states = MappingProxyType({})
        self._last_records = ()

    def end_episode(self, episode_id: str) -> None:
        if self._active_episode is None:
            raise RuntimeError("candidate episode is not active")
        if self._active_episode[1] != episode_id:
            raise ValueError("candidate episode identity differs")
        self._active_episode = None
        self._last_frame = None
        self._last_states = MappingProxyType({})
        self._last_records = ()

    def encode_observation(
        self,
        observation: CandidateParticipationObservation,
    ) -> EncodedCandidateState:
        return self._encode_batch((observation,))[0]

    def select_action(
        self,
        *,
        state: EncodedCandidateState,
        action_mask: tuple[bool, bool] | None = None,
    ) -> CandidateAction:
        mask = _validated_action_mask(
            state.action_mask if action_mask is None else action_mask
        )
        legal = np.flatnonzero(np.asarray(mask, dtype=np.bool_))
        if legal.size == 0:
            raise ValueError("candidate action mask has no legal action")
        explore = self._require_active_episode()[2]
        if explore:
            self._environment_steps += 1
        if explore and self._exploration_rng.random() < self.epsilon:
            index = int(
                legal[
                    int(self._exploration_rng.integers(0, legal.size))
                ]
            )
            return _ACTION_BY_INDEX[index]
        with torch.no_grad():
            values = self.online_network(
                _feature_tensor(
                    state.local_observation, device=self._device
                ),
                _feature_tensor(state.own_history, device=self._device),
                _feature_tensor(
                    state.federated_embedding, device=self._device
                ),
            )[0]
            mask_tensor = torch.tensor(
                mask, dtype=torch.bool, device=self._device
            )
            index = int(
                values.masked_fill(~mask_tensor, -torch.inf)
                .argmax()
                .item()
            )
        return _ACTION_BY_INDEX[index]

    def decide_batch(
        self,
        observations: tuple[
            CandidateParticipationObservation, ...
        ],
    ) -> tuple[CandidateParticipationDecision, ...]:
        copied = tuple(observations)
        states = self._encode_batch(copied)
        actions = tuple(
            self.select_action(state=state) for state in states
        )
        records = self.record_behavior_batch(copied, actions)
        return tuple(record.decision for record in records)

    def record_behavior_batch(
        self,
        observations: tuple[
            CandidateParticipationObservation, ...
        ],
        actions: tuple[CandidateAction, ...],
    ) -> tuple[CandidateParticipationRecord, ...]:
        copied = tuple(observations)
        copied_actions = tuple(actions)
        if len(copied) != len(copied_actions):
            raise ValueError("candidate observation/action batch differs")
        states = self._encode_batch(copied)
        records = tuple(
            CandidateParticipationRecord(
                observation=observation,
                decision=CandidateParticipationDecision(
                    frame=observation.frame,
                    platform_id=self.platform_id,
                    parcel_token=(
                        observation.public_descriptor.parcel_token
                    ),
                    action=action,
                ),
            )
            for observation, action in zip(
                copied, copied_actions, strict=True
            )
        )
        frames = {record.observation.frame for record in records}
        if len(frames) > 1:
            raise ValueError("candidate behavior batch mixes frames")
        self._last_frame = next(iter(frames), None)
        self._last_states = MappingProxyType(
            {
                state.parcel_token: state
                for state in states
            }
        )
        self._last_records = records
        return records

    def decision_records_for(
        self,
        frame: DecisionFrameRef,
    ) -> tuple[CandidateParticipationRecord, ...]:
        if self._last_frame is None:
            return ()
        if frame == self._last_frame:
            return self._last_records
        if (
            frame.environment_id == self._last_frame.environment_id
            and frame.episode_id == self._last_frame.episode_id
            and frame.current_time_s > self._last_frame.current_time_s
        ):
            return ()
        raise ValueError(
            "candidate decision records belong to another frame"
        )

    def encoded_state_for(
        self,
        *,
        decision_frame_id: str,
        parcel_token: str,
    ) -> EncodedCandidateState:
        if (
            self._last_frame is None
            or self._last_frame.decision_frame_id != decision_frame_id
        ):
            raise ValueError("candidate state belongs to another frame")
        try:
            return self._last_states[parcel_token]
        except KeyError as error:
            raise KeyError("candidate state has no parcel token") from error

    def attribute_terminal_transitions(
        self,
        *,
        records: tuple[CandidateParticipationRecord, ...],
        serving_receipts: tuple[ServingAssignmentReceipt, ...],
    ) -> tuple[CandidateDDQNTransition, ...]:
        records_by_token = {
            record.decision.parcel_token: record
            for record in records
        }
        if len(records_by_token) != len(records):
            raise ValueError("duplicate candidate decision record")
        receipts_by_token: dict[str, ServingAssignmentReceipt] = {}
        assignment_ids: set[str] = set()
        for receipt in serving_receipts:
            if receipt.serving_platform_id != self.platform_id:
                raise ValueError(
                    "serving receipt belongs to another platform"
                )
            if (
                receipt.parcel_token in receipts_by_token
                or receipt.assignment_id in assignment_ids
            ):
                raise ValueError("duplicate candidate serving receipt")
            record = records_by_token.get(receipt.parcel_token)
            if (
                record is None
                or record.decision.action is not CandidateAction.BID
            ):
                raise ValueError(
                    "serving receipt has no matching BID decision"
                )
            receipts_by_token[receipt.parcel_token] = receipt
            assignment_ids.add(receipt.assignment_id)
        transitions: list[CandidateDDQNTransition] = []
        for record in records:
            decision = record.decision
            state = self.encoded_state_for(
                decision_frame_id=decision.frame.decision_frame_id,
                parcel_token=decision.parcel_token,
            )
            receipt = receipts_by_token.get(decision.parcel_token)
            assignment_id = (
                None if receipt is None else receipt.assignment_id
            )
            transition_id = (
                assignment_id
                or (
                    f"{decision.frame.episode_id}:"
                    f"{decision.frame.decision_frame_id}:"
                    f"{decision.parcel_token}"
                )
            )
            transitions.append(
                CandidateDDQNTransition(
                    transition_id=transition_id,
                    platform_id=self.platform_id,
                    parcel_token=decision.parcel_token,
                    assignment_id=assignment_id,
                    local_observation=state.local_observation,
                    own_history=state.own_history,
                    federated_embedding=state.federated_embedding,
                    action=decision.action,
                    reward_amount=(
                        0.0
                        if receipt is None
                        else receipt.winner_utility_amount
                    ),
                    action_mask=state.action_mask,
                    environment_time_s=state.environment_time_s,
                    decision_frame_id=state.decision_frame_id,
                    behavior_federated_round_id=(
                        state.behavior_federated_round_id
                    ),
                    behavior_federated_model_version=(
                        state.behavior_federated_model_version
                    ),
                )
            )
        return tuple(transitions)

    def remember_batch(
        self,
        transitions: tuple[CandidateDDQNTransition, ...],
    ) -> None:
        copied = tuple(transitions)
        for transition in copied:
            self.validate_transition(transition)
        for transition in copied:
            self._replay.append(transition)

    def validate_transition(
        self, transition: CandidateDDQNTransition
    ) -> None:
        if (
            not isinstance(transition, CandidateDDQNTransition)
            or transition.platform_id != self.platform_id
        ):
            raise ValueError(
                "candidate transition belongs to another platform"
            )
        if (
            len(transition.local_observation)
            != self._config.local_feature_dim
            or len(transition.own_history)
            != self._config.release_history_dim
            or len(transition.federated_embedding)
            != self._config.federated_embedding_dim
        ):
            raise ValueError("candidate transition dimensions differ")

    def optimize(self) -> CandidateUpdateStats | None:
        minimum = max(
            self._config.batch_size,
            self._config.warmup_transitions,
        )
        if len(self._replay) < minimum:
            return None
        batch = self._replay.sample(self._config.batch_size)
        local = _batch_tensor(
            (item.local_observation for item in batch),
            device=self._device,
        )
        history = _batch_tensor(
            (item.own_history for item in batch),
            device=self._device,
        )
        embedding = _batch_tensor(
            (item.federated_embedding for item in batch),
            device=self._device,
        )
        actions = torch.tensor(
            [_INDEX_BY_ACTION[item.action] for item in batch],
            dtype=torch.long,
            device=self._device,
        )
        rewards = torch.tensor(
            [item.reward_amount for item in batch],
            dtype=torch.float32,
            device=self._device,
        )
        predicted = self.online_network(
            local, history, embedding
        ).gather(1, actions.unsqueeze(1)).squeeze(1)
        # Every released lot is one-shot. The Double-DQN bootstrap is exactly
        # zero for these terminal samples; online still selects and target
        # still evaluates when a future nonterminal contract is introduced.
        with torch.no_grad():
            next_online = self.online_network(local, history, embedding)
            next_actions = next_online.argmax(dim=1)
            next_target = self.target_network(
                local, history, embedding
            ).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            targets = rewards + 0.0 * next_target
        loss = functional.smooth_l1_loss(predicted, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.online_network.parameters(),
            self._config.gradient_clip_norm,
        )
        self.optimizer.step()
        self._optimization_steps += 1
        synced = (
            self._optimization_steps
            % self._config.target_sync_interval_steps
            == 0
        )
        if synced:
            self.target_network.load_state_dict(
                self.online_network.state_dict()
            )
        return CandidateUpdateStats(
            optimization_step=self._optimization_steps,
            loss_amount=float(loss.detach().item()),
            mean_target_amount=float(targets.mean().item()),
            target_synced=synced,
        )

    def checkpoint_state(self) -> dict[str, Any]:
        if self._active_episode is not None:
            raise RuntimeError(
                "candidate checkpoint requires an episode boundary"
            )
        return {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "platform_id": self.platform_id,
            "config": asdict(self._config),
            "online_network": self.online_network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "replay": self._replay.state_dict(),
            "exploration_rng_state": deepcopy(
                self._exploration_rng.bit_generator.state
            ),
            "environment_steps": self._environment_steps,
            "optimization_steps": self._optimization_steps,
            "active_federated_round_id": (
                self._active_federated_round_id
            ),
            "active_federated_model_version": (
                self._active_federated_model_version
            ),
        }

    def validate_checkpoint_state(self, state: Mapping[str, Any]) -> None:
        if (
            state.get("schema_version") != _CHECKPOINT_SCHEMA_VERSION
            or state.get("platform_id") != self.platform_id
            or state.get("config") != asdict(self._config)
        ):
            raise ValueError("candidate checkpoint identity differs")

    def load_checkpoint_state(self, state: Mapping[str, Any]) -> None:
        self.validate_checkpoint_state(state)
        self.online_network.load_state_dict(state["online_network"])
        self.target_network.load_state_dict(state["target_network"])
        self.target_network.requires_grad_(False)
        self.target_network.eval()
        self.optimizer.load_state_dict(state["optimizer"])
        self._replay.load_state_dict(state["replay"])
        self._exploration_rng.bit_generator.state = deepcopy(
            state["exploration_rng_state"]
        )
        self._environment_steps = int(state["environment_steps"])
        self._optimization_steps = int(state["optimization_steps"])
        self._active_federated_round_id = int(
            state["active_federated_round_id"]
        )
        self._active_federated_model_version = int(
            state["active_federated_model_version"]
        )

    def _encode_batch(
        self,
        observations: tuple[
            CandidateParticipationObservation, ...
        ],
    ) -> tuple[EncodedCandidateState, ...]:
        active = self._require_active_episode()
        copied = tuple(observations)
        if not copied:
            return ()
        frames = {observation.frame for observation in copied}
        if (
            len(frames) != 1
            or any(
                observation.platform_id != self.platform_id
                or observation.frame.environment_id != active[0]
                or observation.frame.episode_id != active[1]
                for observation in copied
            )
        ):
            raise ValueError(
                "candidate observations mix platform or episode"
            )
        locals_by_token = {
            observation.public_descriptor.parcel_token: (
                self._local_features(observation)
            )
            for observation in copied
        }
        client = self._federated_client
        if client is None:
            embeddings = {
                token: tuple(
                    0.0
                    for _ in range(
                        self._config.federated_embedding_dim
                    )
                )
                for token in locals_by_token
            }
        else:
            encoded = client.knowledge_embeddings(
                {
                    observation.public_descriptor.parcel_token: (
                        TaskFederatedFeatureInput(
                            role=TaskRole.CANDIDATE,
                            normalized_deadline_slack=None,
                            local_feasible_ev_ratio=_unit_interval(
                                observation.regional_available_vehicle_count
                                / observation.total_available_vehicle_count
                            ),
                            normalized_local_min_incremental_distance=None,
                            normalized_local_min_incremental_time=None,
                            own_similar_history_success_rate=None,
                            normalized_own_similar_history_return=None,
                        ).encode(
                            self._federated_input_dim
                        )
                    )
                    for observation in copied
                }
            )
            if frozenset(encoded) != frozenset(locals_by_token):
                raise ValueError(
                    "candidate FL embeddings do not cover the batch"
                )
            embeddings = {}
            for token, embedding in encoded.items():
                if (
                    embedding.federated_round_id
                    != self._active_federated_round_id
                    or embedding.federated_model_version
                    != self._active_federated_model_version
                    or len(embedding.values)
                    != self._config.federated_embedding_dim
                ):
                    raise ValueError(
                        "candidate FL embedding differs from behavior lock"
                    )
                embeddings[token] = embedding.values
        return tuple(
            EncodedCandidateState(
                platform_id=self.platform_id,
                parcel_token=(
                    observation.public_descriptor.parcel_token
                ),
                local_observation=locals_by_token[
                    observation.public_descriptor.parcel_token
                ],
                own_history=tuple(
                    0.0
                    for _ in range(
                        self._config.release_history_dim
                    )
                ),
                federated_embedding=embeddings[
                    observation.public_descriptor.parcel_token
                ],
                action_mask=(True, True),
                environment_time_s=observation.frame.current_time_s,
                decision_frame_id=(
                    observation.frame.decision_frame_id
                ),
                behavior_federated_round_id=(
                    self._active_federated_round_id
                ),
                behavior_federated_model_version=(
                    self._active_federated_model_version
                ),
            )
            for observation in copied
        )

    def _local_features(
        self,
        observation: CandidateParticipationObservation,
    ) -> tuple[float, ...]:
        regional_fraction = (
            observation.regional_available_vehicle_count
            / observation.total_available_vehicle_count
        )
        base = (
            _unit_interval(
                observation.public_descriptor.fare_amount
                / self._fare_scale
            ),
            _unit_interval(
                observation.frame.current_time_s
                / self._simulation_end_time_s
            ),
            _unit_interval(
                observation.total_available_vehicle_count
                / self._fleet_size
            ),
            _unit_interval(regional_fraction),
        )
        return _pad_or_trim(base, self._config.local_feature_dim)

    def _require_active_episode(self) -> tuple[str, str, bool]:
        if self._active_episode is None:
            raise RuntimeError("candidate episode is not active")
        return self._active_episode


def _feature_tensor(
    values: tuple[float, ...],
    *,
    device: torch.device,
) -> torch.Tensor:
    return torch.tensor(
        (values,), dtype=torch.float32, device=device
    )


def _batch_tensor(
    rows: Any,
    *,
    device: torch.device,
) -> torch.Tensor:
    array = np.asarray(tuple(rows), dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("candidate features must form a dense matrix")
    return torch.from_numpy(array).to(device=device)


def _pad_or_trim(
    values: tuple[float, ...],
    dimension: int,
) -> tuple[float, ...]:
    copied = tuple(float(value) for value in values)
    return (
        copied[:dimension]
        if len(copied) >= dimension
        else (*copied, *(0.0 for _ in range(dimension - len(copied))))
    )


def _unit_interval(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _validated_action_mask(
    mask: tuple[bool, bool],
) -> tuple[bool, bool]:
    copied = tuple(mask)
    if len(copied) != 2 or any(
        not isinstance(value, bool) for value in copied
    ):
        raise ValueError("candidate action mask must contain two bools")
    return copied  # type: ignore[return-value]


def _require_id(name: str, value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")


def _require_nonnegative_int(name: str, value: int) -> None:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 0
    ):
        raise ValueError(f"{name} must be non-negative")
