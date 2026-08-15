"""Platform-private three-action Double DQN and frozen replay contracts."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from math import fsum, isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as functional

from artifact_schema import DDQN_CHECKPOINT_SCHEMA_VERSION
from config import DDQNConfig, ExperimentConfig, SeedDomain
from env.Domain import (
    BoundaryTransitionAdjustment,
    DecisionOutcome,
    ParcelAction,
    ReleaseResolution,
)
from performance import PerformanceProfiler
from utility import double_dqn_target


_ACTION_COUNT = len(ParcelAction)


@dataclass(frozen=True, slots=True, kw_only=True)
class EncodedDecisionState:
    """Behavior-time policy input with a frozen federated version.

    Production policy state is split as ``(6 local, 0 history, 1 scalar)``.
    The history field remains in this immutable replay contract so RELEASE
    evidence can stay auditable without becoming a Q-network input.
    """

    platform_id: str
    local_observation: tuple[float, ...]
    own_release_history: tuple[float, ...]
    federated_embedding: tuple[float, ...]
    action_mask: tuple[bool, bool, bool]
    environment_time_s: int
    decision_frame_id: str
    behavior_federated_round_id: int
    behavior_federated_model_version: int

    def __post_init__(self) -> None:
        _require_id("platform_id", self.platform_id)
        _require_id("decision_frame_id", self.decision_frame_id)
        for name in (
            "local_observation",
            "own_release_history",
            "federated_embedding",
        ):
            values = tuple(float(value) for value in getattr(self, name))
            if (
                (name != "own_release_history" and not values)
                or any(not isfinite(value) for value in values)
            ):
                raise ValueError(f"{name} must contain finite values")
            object.__setattr__(self, name, values)
        object.__setattr__(
            self,
            "action_mask",
            _validated_action_mask(self.action_mask),
        )
        _require_nonnegative_int(
            "environment_time_s",
            self.environment_time_s,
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
class DDQNDecisionItem:
    """One parcel's immutable action within a synchronized decision batch."""

    parcel_id: str
    state: EncodedDecisionState
    action: ParcelAction

    def __post_init__(self) -> None:
        _require_id("parcel_id", self.parcel_id)
        if type(self.state) is not EncodedDecisionState:
            raise TypeError("state must be an EncodedDecisionState")
        if not isinstance(self.action, ParcelAction):
            raise ValueError("action must be a ParcelAction")
        if not self.state.action_mask[int(self.action)]:
            raise ValueError("decision item action must be legal")


@dataclass(frozen=True, slots=True, kw_only=True)
class DDQNItemTransition:
    """One parcel-level TD target inside a physical replay batch.

    ``raw_item_economic_amount`` is the decision's direct economic attribution.
    ``raw_action_penalty_amount`` is a decision-attributable WAIT, conflict,
    expiry, or terminal penalty and is deliberately kept out of economic PnL.
    ``successor_parcel_id`` audits which parcel owns the successor.  In
    particular, a nonterminal WAIT transition must point back to the same
    parcel rather than inheriting the physical batch order.
    """

    item: DDQNDecisionItem
    reward_amount: float
    next_state: EncodedDecisionState | None
    done: bool
    raw_item_economic_amount: float = 0.0
    raw_action_penalty_amount: float = 0.0
    successor_parcel_id: str | None = None
    bootstrap_steps: int = 0

    def __post_init__(self) -> None:
        if type(self.item) is not DDQNDecisionItem:
            raise TypeError("item transition requires a DDQNDecisionItem")
        for name in (
            "reward_amount",
            "raw_item_economic_amount",
            "raw_action_penalty_amount",
        ):
            if not isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        if not isinstance(self.done, bool):
            raise ValueError("done must be bool")
        if (
            type(self.bootstrap_steps) is not int
            or self.bootstrap_steps < 0
        ):
            raise ValueError("bootstrap_steps must be a non-negative int")
        if self.done:
            if self.next_state is not None:
                raise ValueError("terminal item transition must not have next_state")
            if self.successor_parcel_id is not None:
                raise ValueError(
                    "terminal item transition must not have successor_parcel_id"
                )
        else:
            if type(self.next_state) is not EncodedDecisionState:
                raise ValueError(
                    "nonterminal item transition requires next_state"
                )
            if self.next_state.platform_id != self.item.state.platform_id:
                raise ValueError("item transition next_state contradicts platform")
            if not any(self.next_state.action_mask):
                raise ValueError(
                    "nonterminal item transition requires a legal next action"
                )
            if not isinstance(self.successor_parcel_id, str) or not self.successor_parcel_id:
                raise ValueError(
                    "nonterminal item transition requires successor_parcel_id"
                )
            if (
                self.item.action is ParcelAction.WAIT
                and self.successor_parcel_id != self.item.parcel_id
            ):
                raise ValueError(
                    "WAIT successor must belong to the same parcel"
                )


@dataclass(frozen=True, slots=True, kw_only=True)
class DDQNReplayBatch:
    """One physical synchronized platform replay envelope.

    The envelope is the replay sampling and loss-weighting unit.  Every
    contained transition retains its own reward and successor; the physical
    parcel order is audit metadata, not a universal successor relation.
    """

    platform_id: str
    decision_frame_id: str
    behavior_federated_round_id: int
    behavior_federated_model_version: int
    transitions: tuple[DDQNItemTransition, ...]
    physical_span_steps: int = 1
    empty_frame_count: int = 0

    def __post_init__(self) -> None:
        _require_id("platform_id", self.platform_id)
        _require_id("decision_frame_id", self.decision_frame_id)
        _require_nonnegative_int(
            "behavior_federated_round_id",
            self.behavior_federated_round_id,
        )
        _require_nonnegative_int(
            "behavior_federated_model_version",
            self.behavior_federated_model_version,
        )
        transitions = tuple(self.transitions)
        if not transitions:
            raise ValueError("replay batch must contain at least one transition")
        if any(type(item) is not DDQNItemTransition for item in transitions):
            raise TypeError("replay batch transitions must be DDQNItemTransition")
        items = tuple(transition.item for transition in transitions)
        parcel_ids = tuple(item.parcel_id for item in items)
        if len(set(parcel_ids)) != len(parcel_ids):
            raise ValueError("replay batch cannot repeat a parcel")
        for item in items:
            state = item.state
            if (
                state.platform_id != self.platform_id
                or state.decision_frame_id != self.decision_frame_id
                or state.behavior_federated_round_id
                != self.behavior_federated_round_id
                or state.behavior_federated_model_version
                != self.behavior_federated_model_version
            ):
                raise ValueError(
                    "replay batch items must share platform, frame, and version"
                )
        for index, transition in enumerate(transitions[:-1]):
            if (
                transition.done
                or transition.item.action is ParcelAction.WAIT
                or transition.next_state is None
                or transition.next_state.decision_frame_id
                != self.decision_frame_id
            ):
                continue
            expected_successor = transitions[index + 1].item.parcel_id
            if transition.successor_parcel_id != expected_successor:
                raise ValueError(
                    "same-frame non-WAIT successor must follow ordered return"
                )
        if (
            type(self.physical_span_steps) is not int
            or self.physical_span_steps <= 0
        ):
            raise ValueError("physical_span_steps must be positive int")
        _require_nonnegative_int("empty_frame_count", self.empty_frame_count)
        if self.empty_frame_count >= self.physical_span_steps:
            raise ValueError(
                "empty_frame_count must leave one decision frame"
            )
        object.__setattr__(self, "transitions", transitions)

    @property
    def items(self) -> tuple[DDQNDecisionItem, ...]:
        """Ordered items retained for audit and physical-batch accounting."""

        return tuple(transition.item for transition in self.transitions)

    @property
    def reward_amount(self) -> float:
        """Aggregate normalized reward for audit; learning stays item-level."""

        return fsum(transition.reward_amount for transition in self.transitions)

    @property
    def raw_economic_total(self) -> float:
        """Aggregate raw economics for interval-conservation audits."""

        return fsum(
            transition.raw_item_economic_amount
            for transition in self.transitions
        )

    @property
    def raw_action_penalty_total(self) -> float:
        """Decision-attributable penalties excluded from platform PnL."""

        return fsum(
            transition.raw_action_penalty_amount
            for transition in self.transitions
        )

    @property
    def raw_learning_reward_total(self) -> float:
        """Unnormalized reward represented by this replay batch."""

        return self.raw_economic_total + self.raw_action_penalty_total

    @property
    def next_state(self) -> EncodedDecisionState | None:
        """Tail successor retained for audit; learning uses each successor."""

        return self.transitions[-1].next_state

    @property
    def done(self) -> bool:
        """Whether the tail, rather than an individual parcel, ends the episode."""

        return self.transitions[-1].done


@dataclass(frozen=True, slots=True, kw_only=True)
class DDQNTransition:
    """One immutable parcel-decision transition stored exactly as observed."""

    platform_id: str
    parcel_id: str
    local_observation: tuple[float, ...]
    own_release_history: tuple[float, ...]
    federated_embedding: tuple[float, ...]
    action: ParcelAction
    reward_amount: float
    next_local_observation: tuple[float, ...]
    next_own_release_history: tuple[float, ...]
    next_federated_embedding: tuple[float, ...]
    done: bool
    action_mask: tuple[bool, bool, bool]
    next_action_mask: tuple[bool, bool, bool]
    environment_time_s: int
    decision_frame_id: str
    behavior_federated_round_id: int
    behavior_federated_model_version: int

    def __post_init__(self) -> None:
        _require_id("platform_id", self.platform_id)
        _require_id("parcel_id", self.parcel_id)
        _require_id("decision_frame_id", self.decision_frame_id)
        for name in (
            "local_observation",
            "own_release_history",
            "federated_embedding",
            "next_local_observation",
            "next_own_release_history",
            "next_federated_embedding",
        ):
            values = tuple(float(value) for value in getattr(self, name))
            if (
                (
                    name
                    not in {
                        "own_release_history",
                        "next_own_release_history",
                    }
                    and not values
                )
                or any(not isfinite(value) for value in values)
            ):
                raise ValueError(f"{name} must contain finite values")
            object.__setattr__(self, name, values)
        if not isinstance(self.action, ParcelAction):
            raise ValueError("action must be a ParcelAction")
        if not isfinite(float(self.reward_amount)):
            raise ValueError("reward_amount must be finite")
        if not isinstance(self.done, bool):
            raise ValueError("done must be bool")
        action_mask = _validated_action_mask(self.action_mask)
        next_action_mask = _validated_action_mask(self.next_action_mask)
        if not any(action_mask) or not action_mask[int(self.action)]:
            raise ValueError("transition action must be legal")
        if not self.done and not any(next_action_mask):
            raise ValueError(
                "nonterminal transition requires a legal next action"
            )
        object.__setattr__(self, "action_mask", action_mask)
        object.__setattr__(self, "next_action_mask", next_action_mask)
        _require_nonnegative_int(
            "environment_time_s",
            self.environment_time_s,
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
class DDQNUpdateStats:
    optimization_step: int
    loss_amount: float
    mean_target_amount: float
    gradient_norm: float
    target_synced: bool

    def __post_init__(self) -> None:
        _require_nonnegative_int(
            "optimization_step",
            self.optimization_step,
        )
        for name in (
            "loss_amount",
            "mean_target_amount",
            "gradient_norm",
        ):
            if not isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        if not isinstance(self.target_synced, bool):
            raise ValueError("target_synced must be bool")


class PrivateQNetwork(nn.Module):
    """Private MLP Q head over local, history, and frozen FL features."""

    def __init__(self, config: DDQNConfig) -> None:
        super().__init__()
        config.validate()
        input_dim = (
            config.local_feature_dim
            + config.release_history_dim
            + config.federated_embedding_dim
        )
        layers: list[nn.Module] = []
        previous_dim = input_dim
        for hidden_dim in config.hidden_dims:
            layers.extend(
                (
                    nn.Linear(previous_dim, hidden_dim),
                    nn.ReLU(),
                )
            )
            previous_dim = hidden_dim
        self.hidden_layers = nn.Sequential(*layers)
        self.output_layer = nn.Linear(previous_dim, _ACTION_COUNT)

    def forward(
        self,
        local_observation: torch.Tensor,
        own_release_history: torch.Tensor,
        federated_embedding: torch.Tensor,
    ) -> torch.Tensor:
        features = torch.cat(
            (
                local_observation,
                own_release_history,
                federated_embedding.detach(),
            ),
            dim=-1,
        )
        return self.output_layer(self.hidden_layers(features))


class ReplayBuffer:
    """O(1) batch-ring writes with a platform-private deterministic sampler."""

    __slots__ = (
        "_capacity",
        "_cursor",
        "_platform_id",
        "_rng",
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
        _require_id("platform_id", platform_id)
        if capacity <= 0:
            raise ValueError("replay capacity must be positive")
        _require_nonnegative_int("seed", seed)
        self._platform_id = platform_id
        self._capacity = capacity
        self._storage: list[DDQNReplayBatch | None] = [None] * capacity
        self._cursor = 0
        self._size = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self._size

    @property
    def rng(self) -> np.random.Generator:
        return self._rng

    def append(self, batch: DDQNReplayBatch) -> None:
        if type(batch) is not DDQNReplayBatch:
            raise TypeError("replay entry must be a DDQNReplayBatch")
        if batch.platform_id != self._platform_id:
            raise ValueError("replay batch belongs to another platform")
        self._storage[self._cursor] = batch
        self._cursor = (self._cursor + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)

    def sample(self, batch_size: int) -> tuple[DDQNReplayBatch, ...]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if batch_size > self._size:
            raise ValueError("not enough replay entries")
        positions = self._rng.choice(
            self._size,
            size=batch_size,
            replace=False,
        )
        sampled: list[DDQNReplayBatch] = []
        for position in np.atleast_1d(positions):
            item = self._storage[int(position)]
            if item is None:
                raise AssertionError("replay ring contains an empty live slot")
            sampled.append(item)
        return tuple(sampled)

    def discard_older_than(self, minimum_model_version: int) -> None:
        _require_nonnegative_int(
            "minimum_model_version",
            minimum_model_version,
        )
        kept = tuple(
            item
            for item in self._ordered_items()
            if item.behavior_federated_model_version
            >= minimum_model_version
        )
        self._storage = [None] * self._capacity
        self._cursor = 0
        self._size = 0
        for item in kept:
            self.append(item)

    def max_model_version_age(self, active_model_version: int) -> int:
        """Return the oldest retained behavior-version distance."""

        _require_nonnegative_int(
            "active_model_version",
            active_model_version,
        )
        if self._size == 0:
            return 0
        return max(
            active_model_version - item.behavior_federated_model_version
            for item in self._ordered_items()
        )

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
            raise ValueError("replay checkpoint identity differs")
        storage = list(state["storage"])
        if len(storage) != self._capacity or any(
            item is not None
            and (
                type(item) is not DDQNReplayBatch
                or item.platform_id != self._platform_id
            )
            for item in storage
        ):
            raise ValueError("invalid replay checkpoint storage")
        cursor = int(state["cursor"])
        size = int(state["size"])
        if (
            not 0 <= cursor < self._capacity
            or not 0 <= size <= self._capacity
        ):
            raise ValueError("invalid replay checkpoint cursor")
        self._storage = storage
        self._cursor = cursor
        self._size = size
        self._rng.bit_generator.state = deepcopy(state["rng_state"])

    def _ordered_items(self) -> tuple[DDQNReplayBatch, ...]:
        if self._size == 0:
            return ()
        start = (
            0 if self._size < self._capacity else self._cursor
        )
        ordered: list[DDQNReplayBatch] = []
        for offset in range(self._size):
            item = self._storage[(start + offset) % self._capacity]
            if item is None:
                raise AssertionError("replay ring contains an empty live slot")
            ordered.append(item)
        return tuple(ordered)


@dataclass(frozen=True, slots=True, kw_only=True)
class _PendingDecision:
    parcel_id: str
    state: EncodedDecisionState
    action: ParcelAction


class ParcelTransitionAssembler:
    """Resolve environment outcomes into transitions without fake actions."""

    __slots__ = ("_pending_by_parcel_id", "_platform_id")

    def __init__(self, *, platform_id: str) -> None:
        _require_id("platform_id", platform_id)
        self._platform_id = platform_id
        self._pending_by_parcel_id: dict[str, _PendingDecision] = {}

    @property
    def pending_count(self) -> int:
        return len(self._pending_by_parcel_id)

    def pending_state(self, parcel_id: str) -> EncodedDecisionState:
        """Return the frozen behavior state for one unresolved decision."""

        try:
            return self._pending_by_parcel_id[parcel_id].state
        except KeyError as error:
            raise ValueError("release resolution has no pending decision") from error

    def begin(
        self,
        *,
        parcel_id: str,
        state: EncodedDecisionState,
        action: ParcelAction,
    ) -> None:
        _require_id("parcel_id", parcel_id)
        if state.platform_id != self._platform_id:
            raise ValueError("decision state belongs to another platform")
        if not isinstance(action, ParcelAction):
            raise ValueError("action must be a ParcelAction")
        if not state.action_mask[int(action)]:
            raise ValueError("pending decision action is illegal")
        if parcel_id in self._pending_by_parcel_id:
            raise ValueError("parcel already has a pending decision")
        self._pending_by_parcel_id[parcel_id] = _PendingDecision(
            parcel_id=parcel_id,
            state=state,
            action=action,
        )

    def resolve(
        self,
        *,
        outcome: DecisionOutcome,
        next_state: EncodedDecisionState,
        adjustment: BoundaryTransitionAdjustment | None = None,
    ) -> DDQNTransition:
        transition = self.preview_resolve(
            outcome=outcome,
            next_state=next_state,
            adjustment=adjustment,
        )
        self.commit_resolutions((outcome.parcel_id,))
        return transition

    def preview_resolve(
        self,
        *,
        outcome: DecisionOutcome,
        next_state: EncodedDecisionState,
        adjustment: BoundaryTransitionAdjustment | None = None,
    ) -> DDQNTransition:
        """Build one transition without consuming its pending decision."""

        try:
            pending = self._pending_by_parcel_id[outcome.parcel_id]
        except KeyError as error:
            raise ValueError("outcome has no pending decision") from error
        if (
            outcome.origin_platform_id != self._platform_id
            or outcome.action is not pending.action
            or next_state.platform_id != self._platform_id
        ):
            raise ValueError("outcome or next state contradicts pending decision")
        if (
            next_state.behavior_federated_round_id
            != pending.state.behavior_federated_round_id
            or next_state.behavior_federated_model_version
            != pending.state.behavior_federated_model_version
        ):
            raise ValueError(
                "one transition cannot mix federated behavior versions"
            )
        reward_amount = outcome.reward_amount
        done = outcome.done
        if adjustment is not None:
            if (
                outcome.done
                or adjustment.parcel_id != pending.parcel_id
                or adjustment.origin_platform_id != self._platform_id
            ):
                raise ValueError(
                    "boundary adjustment contradicts pending outcome"
                )
            reward_amount = fsum(
                (
                    reward_amount,
                    adjustment.reward_adjustment_amount,
                )
            )
            done = True
        transition = DDQNTransition(
            platform_id=self._platform_id,
            parcel_id=pending.parcel_id,
            local_observation=pending.state.local_observation,
            own_release_history=pending.state.own_release_history,
            federated_embedding=pending.state.federated_embedding,
            action=pending.action,
            reward_amount=reward_amount,
            next_local_observation=next_state.local_observation,
            next_own_release_history=next_state.own_release_history,
            next_federated_embedding=next_state.federated_embedding,
            done=done,
            action_mask=pending.state.action_mask,
            next_action_mask=next_state.action_mask,
            environment_time_s=pending.state.environment_time_s,
            decision_frame_id=pending.state.decision_frame_id,
            behavior_federated_round_id=(
                pending.state.behavior_federated_round_id
            ),
            behavior_federated_model_version=(
                pending.state.behavior_federated_model_version
            ),
        )
        return transition

    def preview_resolve_release(
        self,
        *,
        resolution: ReleaseResolution,
        next_state: EncodedDecisionState,
    ) -> DDQNTransition:
        """Resolve a RELEASE retained across auction and service batches."""

        try:
            pending = self._pending_by_parcel_id[resolution.parcel_id]
        except KeyError as error:
            raise ValueError("release resolution has no pending decision") from error
        if (
            pending.action is not ParcelAction.RELEASE
            or resolution.origin_platform_id != self._platform_id
        ):
            raise ValueError("release resolution contradicts pending decision")
        return self.preview_resolve(
            outcome=DecisionOutcome(
                parcel_id=resolution.parcel_id,
                origin_platform_id=resolution.origin_platform_id,
                action=ParcelAction.RELEASE,
                outcome_code=resolution.outcome_code,
                reward_amount=resolution.reward_amount,
                done=True,
            ),
            next_state=next_state,
        )

    def commit_resolutions(
        self,
        parcel_ids: tuple[str, ...],
    ) -> None:
        """Atomically consume a previously previewed parcel set."""

        copied = tuple(parcel_ids)
        if len(set(copied)) != len(copied):
            raise ValueError("resolution commit contains a duplicate parcel")
        missing = tuple(
            parcel_id
            for parcel_id in copied
            if parcel_id not in self._pending_by_parcel_id
        )
        if missing:
            raise ValueError(
                f"resolution commit has no pending decision: {missing!r}"
            )
        for parcel_id in copied:
            del self._pending_by_parcel_id[parcel_id]


class PrivateDDQNAgent:
    """One platform's fully isolated DDQN learner."""

    __slots__ = (
        "_active_federated_model_version",
        "_active_federated_round_id",
        "_config",
        "_device",
        "_active_decision_batch",
        "_environment_steps",
        "_exploration_rng",
        "_local_reference_ema",
        "_local_reference_count",
        "_optimization_steps",
        "_profiler",
        "_replay",
        "_wait_prior_diagnostics",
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
        initialization_seed: int,
        exploration_seed: int,
        replay_seed: int,
        device: str | torch.device = "cpu",
    ) -> None:
        _require_id("platform_id", platform_id)
        config.validate()
        for name, seed in (
            ("initialization_seed", initialization_seed),
            ("exploration_seed", exploration_seed),
            ("replay_seed", replay_seed),
        ):
            _require_nonnegative_int(name, seed)
        self.platform_id = platform_id
        self._config = config
        self._device = torch.device(device)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(initialization_seed)
            self.online_network = PrivateQNetwork(config).to(self._device)
        self.target_network = deepcopy(self.online_network).to(self._device)
        self.target_network.requires_grad_(False)
        self.target_network.eval()
        self.optimizer = torch.optim.Adam(
            self.online_network.parameters(),
            lr=config.learning_rate,
        )
        self._replay = ReplayBuffer(
            platform_id=platform_id,
            capacity=config.replay_capacity,
            seed=replay_seed,
        )
        self._exploration_rng = np.random.default_rng(exploration_seed)
        self._environment_steps = 0
        self._active_decision_batch: tuple[bool, float] | None = None
        self._local_reference_ema: float | None = None
        self._local_reference_count = 0
        self._wait_prior_diagnostics: dict[str, float | int] = {}
        self.reset_wait_prior_diagnostics()
        self._optimization_steps = 0
        self._profiler = PerformanceProfiler()
        self._active_federated_round_id = 0
        self._active_federated_model_version = 0

    @classmethod
    def from_experiment_config(
        cls,
        *,
        platform_id: str,
        experiment_config: ExperimentConfig,
        device: str | torch.device = "cpu",
    ) -> PrivateDDQNAgent:
        return cls(
            platform_id=platform_id,
            config=experiment_config.ddqn,
            initialization_seed=experiment_config.derive_seed(
                SeedDomain.DDQN_INIT,
                platform_id,
            ),
            exploration_seed=experiment_config.derive_seed(
                SeedDomain.DDQN_EXPLORATION,
                platform_id,
            ),
            replay_seed=experiment_config.derive_seed(
                SeedDomain.DDQN_REPLAY,
                platform_id,
            ),
            device=device,
        )

    @property
    def replay(self) -> ReplayBuffer:
        return self._replay

    @property
    def exploration_rng(self) -> np.random.Generator:
        return self._exploration_rng

    @property
    def environment_steps(self) -> int:
        return self._environment_steps

    @property
    def optimization_steps(self) -> int:
        return self._optimization_steps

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
            / self._config.effective_epsilon_decay_batches,
        )
        return (
            self._config.epsilon_start
            + fraction
            * (
                self._config.epsilon_end
                - self._config.epsilon_start
            )
        )

    @property
    def exploration_batch_count(self) -> int:
        """Nonempty behavior-batch count used by the main epsilon clock."""

        return self._environment_steps

    @property
    def wait_optimistic_prior_weight(self) -> float:
        """Return the independent prior weight at the current batch clock."""

        if not self._config.wait_optimistic_prior_enabled:
            return 0.0
        fraction = min(
            1.0,
            self._environment_steps
            / self._config.wait_optimistic_prior_decay_batches,
        )
        return self._config.wait_optimistic_prior_start_weight + fraction * (
            self._config.wait_optimistic_prior_end_weight
            - self._config.wait_optimistic_prior_start_weight
        )

    @property
    def local_value_reference(self) -> float:
        """Return the rolling LOCAL direct value in normalized Q units."""

        if self._local_reference_ema is not None:
            return self._local_reference_ema
        # The synthetic anchor is only a cold-start aid.  Once replay has
        # reached the configured warm-up boundary without observing a LOCAL
        # attribution, stop inventing a persistent value reference and let
        # the learned WAIT value stand on its own.
        if len(self._replay) >= max(1, self._config.warmup_transitions):
            return 0.0
        return (
            self._config.wait_optimistic_prior_cold_start_amount
            / self._config.reward_normalization_scale
        )

    @property
    def wait_prior_diagnostics(self) -> Mapping[str, float | int]:
        """Return bounded behavior-prior diagnostics for the current episode."""

        diagnostics = dict(self._wait_prior_diagnostics)
        applied = int(diagnostics["wait_prior_applied_count"])
        diagnostics["mean_raw_q_wait"] = (
            float(diagnostics["raw_q_wait_sum"]) / applied
            if applied
            else 0.0
        )
        diagnostics["mean_behavior_q_wait"] = (
            float(diagnostics["behavior_q_wait_sum"]) / applied
            if applied
            else 0.0
        )
        diagnostics["mean_wait_prior_anchor"] = (
            float(diagnostics["wait_prior_anchor_sum"]) / applied
            if applied
            else 0.0
        )
        diagnostics["mean_wait_prior_weight"] = (
            float(diagnostics["wait_prior_weight_sum"]) / applied
            if applied
            else 0.0
        )
        for key in (
            "raw_q_wait_sum",
            "behavior_q_wait_sum",
            "wait_prior_anchor_sum",
            "wait_prior_weight_sum",
        ):
            diagnostics.pop(key, None)
        local_count = int(diagnostics["wait_to_local_count"])
        release_count = int(diagnostics["wait_to_release_count"])
        selected_count = int(diagnostics["wait_selected_count"])
        diagnostics["wait_to_local_rate"] = (
            local_count / selected_count if selected_count else 0.0
        )
        diagnostics["wait_to_release_rate"] = (
            release_count / selected_count if selected_count else 0.0
        )
        diagnostics["mean_wait_count_before_local"] = (
            float(diagnostics["wait_count_before_local_sum"]) / local_count
            if local_count
            else 0.0
        )
        diagnostics["mean_wait_count_before_release"] = (
            float(diagnostics["wait_count_before_release_sum"])
            / release_count
            if release_count
            else 0.0
        )
        diagnostics.pop("wait_count_before_local_sum", None)
        diagnostics.pop("wait_count_before_release_sum", None)
        return diagnostics

    def reset_wait_prior_diagnostics(self) -> None:
        self._wait_prior_diagnostics = {
            "raw_q_wait_sum": 0.0,
            "behavior_q_wait_sum": 0.0,
            "wait_prior_anchor_sum": 0.0,
            "wait_prior_weight_sum": 0.0,
            "wait_prior_applied_count": 0,
            "wait_prior_action_flip_count": 0,
            "wait_local_feasible_count": 0,
            "wait_local_infeasible_count": 0,
            "wait_selected_count": 0,
            "wait_to_local_count": 0,
            "wait_to_release_count": 0,
            "wait_count_before_local_sum": 0.0,
            "wait_count_before_release_sum": 0.0,
        }

    def attach_performance_profiler(
        self,
        profiler: PerformanceProfiler,
    ) -> None:
        """Share the FLTA runtime's opt-in profiler with this learner."""

        if not isinstance(profiler, PerformanceProfiler):
            raise TypeError("profiler must be a PerformanceProfiler")
        self._profiler = profiler

    def begin_decision_batch(self, *, explore: bool) -> None:
        """Freeze epsilon for one nonempty physical platform decision batch."""

        if not isinstance(explore, bool):
            raise TypeError("explore must be bool")
        if self._active_decision_batch is not None:
            raise RuntimeError("a DDQN decision batch is already active")
        self._active_decision_batch = (explore, self.epsilon)

    def finish_decision_batch(self, *, completed: bool) -> None:
        """Commit a completed physical batch without touching evaluation state."""

        active = self._active_decision_batch
        if active is None:
            raise RuntimeError("no DDQN decision batch is active")
        self._active_decision_batch = None
        explore, _ = active
        if (
            completed
            and explore
            and self._config.epsilon_schedule_unit == "nonempty_batch"
        ):
            self._environment_steps += 1

    def _batch_epsilon(self) -> float:
        active = self._active_decision_batch
        return self.epsilon if active is None else active[1]

    def _advance_decision_clock(self, *, explore: bool) -> None:
        if explore and self._config.epsilon_schedule_unit == "decision":
            self._environment_steps += 1

    def select_action(
        self,
        *,
        local_observation: tuple[float, ...],
        own_release_history: tuple[float, ...],
        federated_embedding: tuple[float, ...],
        action_mask: tuple[bool, bool, bool],
        explore: bool,
    ) -> ParcelAction:
        owns_batch = self._active_decision_batch is None
        if owns_batch:
            self.begin_decision_batch(explore=explore)
        completed = False
        try:
            self._validate_feature_dimensions(
                local_observation=local_observation,
                own_release_history=own_release_history,
                federated_embedding=federated_embedding,
            )
            mask = _validated_action_mask(action_mask)
            legal_actions = np.flatnonzero(np.asarray(mask, dtype=np.bool_))
            if legal_actions.size == 0:
                raise ValueError("at least one action must be legal")
            epsilon = self._batch_epsilon()
            if explore and self._exploration_rng.random() < epsilon:
                action = ParcelAction(
                    int(
                        legal_actions[
                            int(
                                self._exploration_rng.integers(
                                    0,
                                    legal_actions.size,
                                )
                            )
                        ]
                    )
                )
            else:
                with torch.no_grad():
                    q_values = self.online_network(
                        _feature_tensor(local_observation, device=self._device),
                        _feature_tensor(own_release_history, device=self._device),
                        _feature_tensor(federated_embedding, device=self._device),
                    )[0]
                    behavior_q_values = self._behavior_q_values(
                        q_values,
                        state=EncodedDecisionState(
                            platform_id=self.platform_id,
                            local_observation=local_observation,
                            own_release_history=own_release_history,
                            federated_embedding=federated_embedding,
                            action_mask=mask,
                            environment_time_s=0,
                            decision_frame_id="selection",
                            behavior_federated_round_id=0,
                            behavior_federated_model_version=0,
                        ),
                        explore=explore,
                    )
                    action = self._masked_argmax(
                        behavior_q_values,
                        mask,
                    )
            if explore and action is ParcelAction.WAIT:
                self._wait_prior_diagnostics["wait_selected_count"] += 1
            self._advance_decision_clock(explore=explore)
            completed = True
            return action
        finally:
            if owns_batch:
                self.finish_decision_batch(completed=completed)

    def select_actions_batch(
        self,
        states: tuple[EncodedDecisionState, ...],
        *,
        explore: bool,
    ) -> tuple[ParcelAction, ...]:
        """Select one platform's frame actions with at most one Q forward."""

        copied = tuple(states)
        if not copied:
            return ()
        owns_batch = self._active_decision_batch is None
        if owns_batch:
            self.begin_decision_batch(explore=explore)
        completed = False
        try:
            result = self._select_actions_batch_active(copied, explore=explore)
            completed = True
            return result
        finally:
            if owns_batch:
                self.finish_decision_batch(completed=completed)

    def _select_actions_batch_active(
        self,
        copied: tuple[EncodedDecisionState, ...],
        *,
        explore: bool,
    ) -> tuple[ParcelAction, ...]:
        """Select while a caller-owned physical decision batch is active."""

        masks: list[tuple[bool, bool, bool]] = []
        selected: list[ParcelAction | None] = [None] * len(copied)
        greedy_indices: list[int] = []
        prior_weights: list[float] = [0.0] * len(copied)
        for index, state in enumerate(copied):
            if (
                type(state) is not EncodedDecisionState
                or state.platform_id != self.platform_id
            ):
                raise ValueError(
                    "batched decision state belongs to another platform"
                )
            self._validate_feature_dimensions(
                local_observation=state.local_observation,
                own_release_history=state.own_release_history,
                federated_embedding=state.federated_embedding,
            )
            mask = _validated_action_mask(state.action_mask)
            masks.append(mask)
            legal_actions = np.flatnonzero(
                np.asarray(mask, dtype=np.bool_)
            )
            if legal_actions.size == 0:
                raise ValueError("at least one action must be legal")
            epsilon = self._batch_epsilon()
            if (
                explore
                and self._exploration_rng.random() < epsilon
            ):
                action_index = int(
                    legal_actions[
                        int(
                            self._exploration_rng.integers(
                                0,
                                legal_actions.size,
                            )
                        )
                    ]
                )
                selected[index] = ParcelAction(action_index)
            else:
                greedy_indices.append(index)
                prior_weights[index] = (
                    self.wait_optimistic_prior_weight
                    if explore
                    else 0.0
                )
            self._advance_decision_clock(explore=explore)

        if greedy_indices:
            with torch.no_grad():
                q_values = self.online_network(
                    _batch_tensor(
                        (
                            copied[index].local_observation
                            for index in greedy_indices
                        ),
                        device=self._device,
                    ),
                    _batch_tensor(
                        (
                            copied[index].own_release_history
                            for index in greedy_indices
                        ),
                        device=self._device,
                    ),
                    _batch_tensor(
                        (
                            copied[index].federated_embedding
                            for index in greedy_indices
                        ),
                        device=self._device,
                    ),
                )
                mask_tensor = torch.as_tensor(
                    tuple(masks[index] for index in greedy_indices),
                    dtype=torch.bool,
                    device=q_values.device,
                )
                behavior_q_values = q_values
                wait_index = int(ParcelAction.WAIT)
                local_index = int(ParcelAction.LOCAL)
                wait_legal = mask_tensor[:, wait_index]
                weights = torch.as_tensor(
                    tuple(prior_weights[index] for index in greedy_indices),
                    dtype=q_values.dtype,
                    device=q_values.device,
                )
                prior_rows = wait_legal & (weights > 0.0)
                if bool(prior_rows.any()):
                    local_references = torch.as_tensor(
                        tuple(
                            self._local_reference_for_state(copied[index])
                            for index in greedy_indices
                        ),
                        dtype=q_values.dtype,
                        device=q_values.device,
                    )
                    raw_wait = q_values[:, wait_index]
                    anchors = local_references - (
                        self._config.wait_optimistic_prior_cost_amount
                        / self._config.reward_normalization_scale
                    )
                    adjusted_wait = raw_wait + weights * torch.relu(
                        anchors - raw_wait
                    )
                    behavior_q_values = q_values.clone()
                    behavior_q_values[:, wait_index] = torch.where(
                        prior_rows,
                        adjusted_wait,
                        raw_wait,
                    )
                    raw_masked = q_values.masked_fill(
                        ~mask_tensor,
                        -torch.inf,
                    )
                    behavior_masked = behavior_q_values.masked_fill(
                        ~mask_tensor,
                        -torch.inf,
                    )
                    raw_actions = raw_masked.argmax(dim=1)
                    behavior_actions = behavior_masked.argmax(dim=1)
                    prior_values = torch.stack(
                        (
                            raw_wait[prior_rows].sum(),
                            adjusted_wait[prior_rows].sum(),
                            anchors[prior_rows].sum(),
                            weights[prior_rows].sum(),
                            (prior_rows & mask_tensor[:, local_index]).sum(),
                            (prior_rows & ~mask_tensor[:, local_index]).sum(),
                            prior_rows.sum(),
                            (raw_actions[prior_rows]
                             != behavior_actions[prior_rows]).sum(),
                        )
                    ).detach().cpu().tolist()
                    diagnostics = self._wait_prior_diagnostics
                    diagnostics["raw_q_wait_sum"] += prior_values[0]
                    diagnostics["behavior_q_wait_sum"] += prior_values[1]
                    diagnostics["wait_prior_anchor_sum"] += prior_values[2]
                    diagnostics["wait_prior_weight_sum"] += prior_values[3]
                    diagnostics["wait_local_feasible_count"] += int(
                        prior_values[4]
                    )
                    diagnostics["wait_local_infeasible_count"] += int(
                        prior_values[5]
                    )
                    diagnostics["wait_prior_applied_count"] += int(
                        prior_values[6]
                    )
                    diagnostics["wait_prior_action_flip_count"] += int(
                        prior_values[7]
                    )
                action_indices = (
                    behavior_q_values.masked_fill(
                        ~mask_tensor,
                        -torch.inf,
                    )
                    .argmax(dim=1)
                    .detach()
                    .cpu()
                    .tolist()
                )
            for index, action_index in zip(
                greedy_indices,
                action_indices,
                strict=True,
            ):
                selected[index] = ParcelAction(int(action_index))

        if any(action is None for action in selected):
            raise AssertionError("batched action selection is incomplete")
        result = tuple(
            action
            for action in selected
            if action is not None
        )
        if explore:
            self._wait_prior_diagnostics["wait_selected_count"] += sum(
                action is ParcelAction.WAIT for action in result
            )
        return result

    def _masked_argmax(
        self,
        q_values: torch.Tensor,
        action_mask: tuple[bool, bool, bool],
    ) -> ParcelAction:
        self._profiler.count("q_argmax")
        mask_tensor = torch.tensor(
            action_mask,
            dtype=torch.bool,
            device=q_values.device,
        )
        return ParcelAction(
            int(q_values.masked_fill(~mask_tensor, -torch.inf).argmax().item())
        )

    def _behavior_q_values(
        self,
        q_values: torch.Tensor,
        *,
        state: EncodedDecisionState,
        explore: bool,
    ) -> torch.Tensor:
        """Apply only the temporary behavior prior, never changing network Q."""

        weight = self.wait_optimistic_prior_weight
        if (
            not explore
            or weight <= 0.0
            or not state.action_mask[int(ParcelAction.WAIT)]
        ):
            return q_values
        self._profiler.count("cpu_conversions")
        raw_wait = float(q_values[int(ParcelAction.WAIT)].detach().item())
        local_feasible = state.action_mask[int(ParcelAction.LOCAL)]
        self._wait_prior_diagnostics[
            "wait_local_feasible_count" if local_feasible
            else "wait_local_infeasible_count"
        ] += 1
        local_reference = self._local_reference_for_state(state)
        anchor = local_reference - (
            self._config.wait_optimistic_prior_cost_amount
            / self._config.reward_normalization_scale
        )
        behavior_wait = raw_wait + weight * max(0.0, anchor - raw_wait)
        adjusted = q_values.clone()
        adjusted[int(ParcelAction.WAIT)] = behavior_wait
        mask = state.action_mask
        raw_action = self._masked_argmax(q_values, mask)
        behavior_action = self._masked_argmax(adjusted, mask)
        diagnostics = self._wait_prior_diagnostics
        diagnostics["raw_q_wait_sum"] += raw_wait
        diagnostics["behavior_q_wait_sum"] += behavior_wait
        diagnostics["wait_prior_anchor_sum"] += anchor
        diagnostics["wait_prior_weight_sum"] += weight
        diagnostics["wait_prior_applied_count"] += 1
        if raw_action is not behavior_action:
            diagnostics["wait_prior_action_flip_count"] += 1
        return adjusted

    def _local_reference_for_state(
        self,
        state: EncodedDecisionState,
    ) -> float:
        if (
            state.action_mask[int(ParcelAction.LOCAL)]
            and len(state.local_observation) > 5
        ):
            return max(
                0.0,
                state.local_observation[5]
                * self._config.fare_normalization_scale
                / self._config.reward_normalization_scale,
            )
        return self.local_value_reference

    def record_wait_outcome(
        self,
        *,
        action: ParcelAction,
        wait_count: int,
    ) -> None:
        if action not in {ParcelAction.LOCAL, ParcelAction.RELEASE}:
            return
        if type(wait_count) is not int or wait_count <= 0:
            raise ValueError("wait_count must be a positive int")
        if action is ParcelAction.LOCAL:
            self._wait_prior_diagnostics["wait_to_local_count"] += 1
            self._wait_prior_diagnostics[
                "wait_count_before_local_sum"
            ] += wait_count
        else:
            self._wait_prior_diagnostics["wait_to_release_count"] += 1
            self._wait_prior_diagnostics[
                "wait_count_before_release_sum"
            ] += wait_count

    def remember_batch(self, batch: DDQNReplayBatch) -> None:
        """Admit one completed physical decision batch."""

        self.validate_replay_batch(batch)
        self._update_local_reference(batch)
        self._replay.append(batch)

    def remember_batches(
        self,
        batches: tuple[DDQNReplayBatch, ...],
    ) -> None:
        """Atomically admit completed batches after complete validation."""

        copied = tuple(batches)
        for batch in copied:
            self.validate_replay_batch(batch)
        for batch in copied:
            self._update_local_reference(batch)
            self._replay.append(batch)

    def _update_local_reference(self, batch: DDQNReplayBatch) -> None:
        alpha = self._config.wait_optimistic_prior_local_reference_ema_alpha
        for transition in batch.transitions:
            if transition.item.action is not ParcelAction.LOCAL:
                continue
            value = max(
                0.0,
                transition.raw_item_economic_amount
                / self._config.reward_normalization_scale,
            )
            if self._local_reference_ema is None:
                self._local_reference_ema = value
            else:
                self._local_reference_ema = (
                    alpha * value
                    + (1.0 - alpha) * self._local_reference_ema
                )
            self._local_reference_count += 1

    def validate_replay_batch(self, batch: DDQNReplayBatch) -> None:
        """Validate one replay batch without changing learner state."""

        if type(batch) is not DDQNReplayBatch:
            raise TypeError("batch must be a DDQNReplayBatch")
        if batch.platform_id != self.platform_id:
            raise ValueError("replay batch belongs to another platform")
        if (
            batch.behavior_federated_round_id
            != self._active_federated_round_id
            or batch.behavior_federated_model_version
            != self._active_federated_model_version
        ):
            raise ValueError("replay batch uses an inactive behavior version")
        for transition in batch.transitions:
            item = transition.item
            self._validate_feature_dimensions(
                local_observation=item.state.local_observation,
                own_release_history=item.state.own_release_history,
                federated_embedding=item.state.federated_embedding,
            )
            if transition.next_state is not None:
                self._validate_feature_dimensions(
                    local_observation=transition.next_state.local_observation,
                    own_release_history=(
                        transition.next_state.own_release_history
                    ),
                    federated_embedding=(
                        transition.next_state.federated_embedding
                    ),
                )

    def activate_federated_version(
        self,
        *,
        federated_round_id: int,
        federated_model_version: int,
    ) -> None:
        _require_nonnegative_int(
            "federated_round_id",
            federated_round_id,
        )
        _require_nonnegative_int(
            "federated_model_version",
            federated_model_version,
        )
        if (
            federated_round_id < self._active_federated_round_id
            or federated_model_version
            < self._active_federated_model_version
        ):
            raise ValueError("federated behavior version cannot move backward")
        self._active_federated_round_id = federated_round_id
        self._active_federated_model_version = (
            federated_model_version
        )
        self._replay.discard_older_than(
            max(
                0,
                federated_model_version
                - self._config.max_replay_version_age,
            )
        )

    def optimize(self) -> DDQNUpdateStats | None:
        minimum_size = max(
            self._config.batch_size,
            self._config.warmup_transitions,
        )
        if len(self._replay) < minimum_size:
            return None
        batches = self._replay.sample(self._config.batch_size)
        transitions = tuple(
            transition
            for batch in batches
            for transition in batch.transitions
        )
        items = tuple(transition.item for transition in transitions)
        local = _batch_tensor(
            (item.state.local_observation for item in items),
            device=self._device,
        )
        history = _batch_tensor(
            (item.state.own_release_history for item in items),
            device=self._device,
        )
        embedding = _batch_tensor(
            (item.state.federated_embedding for item in items),
            device=self._device,
        )
        # Terminal items do not own a successor. Their arbitrary feature
        # placeholder is masked out by ``done`` before the target is used.
        successor_states = tuple(
            transition.next_state
            if transition.next_state is not None
            else transition.item.state
            for transition in transitions
        )
        next_local = _batch_tensor(
            (state.local_observation for state in successor_states),
            device=self._device,
        )
        next_history = _batch_tensor(
            (state.own_release_history for state in successor_states),
            device=self._device,
        )
        next_embedding = _batch_tensor(
            (state.federated_embedding for state in successor_states),
            device=self._device,
        )
        actions = torch.tensor(
            [int(item.action) for item in items],
            dtype=torch.long,
            device=self._device,
        )
        rewards = torch.tensor(
            [transition.reward_amount for transition in transitions],
            dtype=torch.float32,
            device=self._device,
        )
        dones = torch.tensor(
            [transition.done for transition in transitions],
            dtype=torch.bool,
            device=self._device,
        )
        next_masks = torch.tensor(
            [
                (False, False, False)
                if transition.next_state is None
                else transition.next_state.action_mask
                for transition in transitions
            ],
            dtype=torch.bool,
            device=self._device,
        )

        predicted = self.online_network(
            local,
            history,
            embedding,
        ).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_online_q = self.online_network(
                next_local,
                next_history,
                next_embedding,
            )
            next_target_q = self.target_network(
                next_local,
                next_history,
                next_embedding,
            )
            bootstrap_steps = torch.tensor(
                [
                    transition.bootstrap_steps
                    for batch in batches
                    for transition in batch.transitions
                ],
                dtype=torch.long,
                device=self._device,
            )
            item_targets = double_dqn_target(
                reward=rewards,
                done=dones,
                gamma=self._config.gamma,
                bootstrap_steps=bootstrap_steps,
                online_next_q=next_online_q,
                target_next_q=next_target_q,
                next_action_mask=next_masks,
            )
        item_losses = functional.smooth_l1_loss(
            predicted,
            item_targets,
            reduction="none",
        )
        per_batch_losses = torch.stack(
            tuple(
                item_losses[offset : offset + len(batch.items)].mean()
                for offset, batch in _batch_offsets(batches)
            )
        )
        loss = per_batch_losses.mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            self.online_network.parameters(),
            self._config.gradient_clip_norm,
        )
        self.optimizer.step()
        self._optimization_steps += 1
        target_synced = (
            self._optimization_steps
            % self._config.target_sync_interval_steps
            == 0
        )
        if target_synced:
            self.sync_target()
        return DDQNUpdateStats(
            optimization_step=self._optimization_steps,
            loss_amount=float(loss.detach().item()),
            mean_target_amount=float(
                torch.stack(
                    tuple(
                        item_targets[offset : offset + len(batch.items)].mean()
                        for offset, batch in _batch_offsets(batches)
                    )
                ).mean().item()
            ),
            gradient_norm=float(gradient_norm),
            target_synced=target_synced,
        )

    def sync_target(self) -> None:
        self.target_network.load_state_dict(
            self.online_network.state_dict()
        )
        self.target_network.requires_grad_(False)
        self.target_network.eval()

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            "schema_version": DDQN_CHECKPOINT_SCHEMA_VERSION,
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
            "local_reference_ema": self._local_reference_ema,
            "local_reference_count": self._local_reference_count,
        }

    def save_checkpoint(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with NamedTemporaryFile(
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary_path = Path(stream.name)
            torch.save(self.checkpoint_state(), temporary_path)
            os.replace(temporary_path, path)
        finally:
            if (
                temporary_path is not None
                and temporary_path.exists()
            ):
                temporary_path.unlink()

    def load_checkpoint(self, path: Path) -> None:
        state = torch.load(
            Path(path),
            map_location=self._device,
            weights_only=False,
        )
        self.load_checkpoint_state(state)

    def load_checkpoint_state(self, state: Mapping[str, Any]) -> None:
        """Restore an already-loaded private checkpoint mapping."""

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
        self._local_reference_ema = (
            None
            if state["local_reference_ema"] is None
            else float(state["local_reference_ema"])
        )
        self._local_reference_count = int(state["local_reference_count"])

    def validate_checkpoint_state(
        self,
        state: Mapping[str, Any],
    ) -> None:
        """Validate checkpoint identity without mutating agent state."""

        schema_version = state.get("schema_version")
        if (
            type(schema_version) is not int
            or schema_version != DDQN_CHECKPOINT_SCHEMA_VERSION
        ):
            raise ValueError("unsupported DDQN checkpoint schema")
        if (
            state.get("platform_id") != self.platform_id
            or state.get("config") != asdict(self._config)
        ):
            raise ValueError("DDQN checkpoint identity or config differs")
        local_reference = state.get("local_reference_ema")
        if local_reference is not None and (
            not isinstance(local_reference, (float, int))
            or not isfinite(float(local_reference))
            or float(local_reference) < 0.0
        ):
            raise ValueError("DDQN checkpoint local reference is invalid")
        local_reference_count = state.get("local_reference_count")
        if (
            type(local_reference_count) is not int
            or local_reference_count < 0
        ):
            raise ValueError("DDQN checkpoint local reference count is invalid")

    def _validate_feature_dimensions(
        self,
        *,
        local_observation: tuple[float, ...],
        own_release_history: tuple[float, ...],
        federated_embedding: tuple[float, ...],
    ) -> None:
        for name, values, expected_dim in (
            (
                "local_observation",
                local_observation,
                self._config.local_feature_dim,
            ),
            (
                "own_release_history",
                own_release_history,
                self._config.release_history_dim,
            ),
            (
                "federated_embedding",
                federated_embedding,
                self._config.federated_embedding_dim,
            ),
        ):
            if (
                len(values) != expected_dim
                or any(not isfinite(float(value)) for value in values)
            ):
                raise ValueError(
                    f"{name} must contain {expected_dim} finite values"
                )


def _feature_tensor(
    values: tuple[float, ...],
    *,
    device: torch.device,
) -> torch.Tensor:
    return torch.tensor(
        (values,),
        dtype=torch.float32,
        device=device,
    )


def _batch_tensor(
    values: Any,
    *,
    device: torch.device,
) -> torch.Tensor:
    array = np.asarray(tuple(values), dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("batched features must form a dense matrix")
    return torch.from_numpy(array).to(device=device)


def _batch_offsets(
    batches: tuple[DDQNReplayBatch, ...],
) -> tuple[tuple[int, DDQNReplayBatch], ...]:
    """Return contiguous flattened-item offsets for sampled replay batches."""

    offset = 0
    result: list[tuple[int, DDQNReplayBatch]] = []
    for batch in batches:
        result.append((offset, batch))
        offset += len(batch.items)
    return tuple(result)


def _validated_action_mask(
    action_mask: Any,
) -> tuple[bool, bool, bool]:
    values = tuple(action_mask)
    if len(values) != _ACTION_COUNT or any(
        not isinstance(value, (bool, np.bool_))
        for value in values
    ):
        raise ValueError("action mask must contain three booleans")
    return tuple(bool(value) for value in values)  # type: ignore[return-value]


def _require_id(name: str, value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")


def _require_nonnegative_int(name: str, value: int) -> None:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 0
    ):
        raise ValueError(f"{name} must be a non-negative integer")
