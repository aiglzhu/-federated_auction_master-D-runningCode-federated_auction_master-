"""Synchronous DDQN and federated-training barriers.

The environment owns physical state and advances its clock exactly once.
This module owns only behavior evidence, replay transitions, private release
history, and episode-boundary learning.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol, TextIO

import torch

from artifact_schema import (
    DATA_SPLIT_MANIFEST_SCHEMA_VERSION,
    MECHANISM_LINEAGE,
    PROFIT_REPORT_SCHEMA_VERSION,
    TRAINER_MANIFEST_SCHEMA_VERSION,
    behavior_versions,
    legacy_checkpoint_rejection_message,
    source_control_provenance,
)
from config import (
    ConfigSource,
    ExperimentConfig,
    ResolvedExperimentConfig,
    SeedDomain,
)
from env.Domain import (
    DecisionFrameRef,
    DecisionOutcomeCode,
    JointStepResult,
    OriginAssignmentReceipt,
    OwnReleaseHistorySnapshot,
    ParcelAction,
    PlatformActionBatch,
    PlatformProfitBreakdown,
    PlatformObservation,
    ReleaseResolution,
)
from env.Environment import Environment, EnvironmentCheckpoint
from flta.DDQN import (
    DDQNDecisionItem,
    DDQNItemTransition,
    DDQNReplayBatch,
    DDQNUpdateStats,
    EncodedDecisionState,
    PrivateDDQNAgent,
)
from flta.FLTA import FLTA, FLTAContextBuild
from flta.FederatedLearning import (
    CrossValueOutcomeSample,
    FederatedClient,
    FederatedClientCheckpoint,
    FederatedFusionStats,
    FederatedServer,
    FederatedServerCheckpoint,
    LocalCrossValueTrainingStats,
)
from training.utils.ProgressUtils import (
    JsonlEventLogger,
    StageReporter,
    TensorBoardMetricLogger,
    TerminalProgress,
)
from performance import PerformanceProfiler
from training.utils.MetricPlotUtils import (
    PlatformMetricValues,
    TrainingMetricArtifactManager,
)
from utility import (
    add_platform_profit_breakdowns,
    economic_profit_delta,
    economic_profit_from_breakdown,
    normalize_decision_reward,
    normalize_elapsed_delay,
    platform_profit_breakdown,
    platform_profit_total,
    release_policy_change,
)


_RELEASE_HISTORY_SCHEMA_VERSION = 1
_RELEASE_HISTORY_BASE_FEATURE_COUNT = 8
_TRAINER_CHECKPOINT_SCHEMA_VERSION = 7
_DEPRECATED_PROFIT_ALIASES = MappingProxyType(
    {
        "platform_profit_totals": "economic_profit_totals",
        "platform_profit_breakdowns": "economic_profit_components",
        "platform_reward_totals": "decision_outcome_score_totals",
    }
)


@dataclass(frozen=True, slots=True, kw_only=True)
class ReleaseDecisionEvidence:
    """Behavior-time private facts retained for one explicit RELEASE."""

    frame: DecisionFrameRef
    platform_id: str
    parcel_id: str
    arrival_time_s: int
    authorized_features: tuple[float, ...] | None

    def __post_init__(self) -> None:
        _require_id("platform_id", self.platform_id)
        _require_id("parcel_id", self.parcel_id)
        _require_nonnegative_int("arrival_time_s", self.arrival_time_s)
        if self.arrival_time_s > self.frame.current_time_s:
            raise ValueError("release evidence precedes parcel arrival")
        if self.authorized_features is not None:
            values = tuple(
                float(value) for value in self.authorized_features
            )
            if not values or any(not isfinite(value) for value in values):
                raise ValueError(
                    "authorized_features must contain finite values"
                )
            object.__setattr__(self, "authorized_features", values)


@dataclass(slots=True, kw_only=True)
class _PendingDDQNBatch:
    """One physical cohort with item-owned successors and delayed credit."""

    platform_id: str
    decision_frame_id: str
    behavior_federated_round_id: int
    behavior_federated_model_version: int
    items: tuple[DDQNDecisionItem, ...]
    raw_item_economic_amounts: list[float | None]
    raw_item_action_penalty_amounts: list[float]
    physical_span_steps: int
    empty_frame_count: int
    successor_states: list[EncodedDecisionState | None] = field(
        init=False
    )
    successor_parcel_ids: list[str | None] = field(init=False)
    successor_dones: list[bool] = field(init=False)
    successor_bootstrap_steps: list[int] = field(init=False)
    successor_resolved: list[bool] = field(init=False)

    def __post_init__(self) -> None:
        if len(self.raw_item_economic_amounts) != len(self.items):
            raise ValueError("pending item economics must match items")
        if len(self.raw_item_action_penalty_amounts) != len(self.items):
            raise ValueError("pending item penalties must match items")
        if any(
            not isfinite(amount)
            for amount in self.raw_item_action_penalty_amounts
        ):
            raise ValueError("pending item penalties must be finite")
        if not self.items:
            raise ValueError("pending cohort must contain items")
        self.successor_states = [None] * len(self.items)
        self.successor_parcel_ids = [None] * len(self.items)
        self.successor_dones = [False] * len(self.items)
        self.successor_bootstrap_steps = [0] * len(self.items)
        self.successor_resolved = [False] * len(self.items)
        for index in range(len(self.items) - 1):
            if self.items[index].action is ParcelAction.WAIT:
                continue
            self.successor_states[index] = self.items[index + 1].state
            self.successor_parcel_ids[index] = self.items[index + 1].parcel_id
            self.successor_resolved[index] = True

    def advance_empty_frame(self) -> None:
        """Extend a non-WAIT tail across an empty physical frame."""

        self.physical_span_steps += 1
        self.empty_frame_count += 1

    def resolve_item(self, *, parcel_id: str, amount: float) -> None:
        if not isfinite(amount):
            raise ValueError("item economic amount must be finite")
        for index, item in enumerate(self.items):
            if item.parcel_id == parcel_id:
                if self.raw_item_economic_amounts[index] is not None:
                    raise ValueError("item economic credit was already resolved")
                self.raw_item_economic_amounts[index] = amount
                return
        raise KeyError("economic attribution parcel is not in cohort")

    def resolve_wait_successor(
        self,
        *,
        parcel_id: str,
        next_state: EncodedDecisionState | None,
        done: bool,
    ) -> None:
        try:
            index = next(
                index
                for index, item in enumerate(self.items)
                if item.parcel_id == parcel_id
                and item.action is ParcelAction.WAIT
            )
        except StopIteration as error:
            raise KeyError("WAIT parcel is not in cohort") from error
        if self.successor_resolved[index]:
            raise ValueError("WAIT successor was already resolved")
        if done != (next_state is None):
            raise ValueError("terminal WAIT successor must omit state")
        self.successor_states[index] = next_state
        self.successor_parcel_ids[index] = None if done else parcel_id
        self.successor_dones[index] = done
        self.successor_bootstrap_steps[index] = 0 if done else 1
        self.successor_resolved[index] = True

    def resolve_tail(
        self,
        *,
        next_state: EncodedDecisionState | None,
        next_parcel_id: str | None,
        done: bool,
    ) -> None:
        index = len(self.items) - 1
        if self.items[index].action is ParcelAction.WAIT:
            raise ValueError("WAIT tail must resolve through same-parcel successor")
        if self.successor_resolved[index]:
            raise ValueError("cohort tail successor was already resolved")
        if done != (next_state is None) or done != (next_parcel_id is None):
            raise ValueError("terminal tail must omit successor metadata")
        self.successor_states[index] = next_state
        self.successor_parcel_ids[index] = next_parcel_id
        self.successor_dones[index] = done
        self.successor_bootstrap_steps[index] = (
            0 if done else self.physical_span_steps
        )
        self.successor_resolved[index] = True

    @property
    def ready(self) -> bool:
        return (
            all(self.successor_resolved)
            and all(amount is not None for amount in self.raw_item_economic_amounts)
        )

    def finalize(
        self,
        *,
        normalization_scale: float,
    ) -> DDQNReplayBatch:
        if not self.ready:
            raise RuntimeError("cannot finalize unresolved DDQN cohort")
        transitions = tuple(
            DDQNItemTransition(
                item=item,
                reward_amount=normalize_decision_reward(
                    float(self.raw_item_economic_amounts[index])
                    + self.raw_item_action_penalty_amounts[index],
                    normalization_scale,
                ),
                next_state=self.successor_states[index],
                done=self.successor_dones[index],
                raw_item_economic_amount=float(
                    self.raw_item_economic_amounts[index]
                ),
                raw_action_penalty_amount=(
                    self.raw_item_action_penalty_amounts[index]
                ),
                successor_parcel_id=self.successor_parcel_ids[index],
                bootstrap_steps=self.successor_bootstrap_steps[index],
            )
            for index, item in enumerate(self.items)
        )
        return DDQNReplayBatch(
            platform_id=self.platform_id,
            decision_frame_id=self.decision_frame_id,
            behavior_federated_round_id=(
                self.behavior_federated_round_id
            ),
            behavior_federated_model_version=(
                self.behavior_federated_model_version
            ),
            transitions=transitions,
            physical_span_steps=self.physical_span_steps,
            empty_frame_count=self.empty_frame_count,
        )


@dataclass(slots=True)
class _PendingDDQNCohorts:
    """Per-platform delayed-credit queue with explicit WAIT continuations."""

    cohorts: list[_PendingDDQNBatch] = field(default_factory=list)
    open_tail: _PendingDDQNBatch | None = None
    pending_wait_by_parcel_id: dict[str, _PendingDDQNBatch] = field(
        default_factory=dict
    )
    wait_streak_by_parcel_id: dict[str, int] = field(default_factory=dict)
    release_items_by_parcel_id: dict[str, _PendingDDQNBatch] = field(
        default_factory=dict
    )
    attributed_release_assignment_ids_by_parcel: dict[str, str] = field(
        default_factory=dict
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class OwnReleaseOutcomeRecord:
    """One origin platform's private result for its own RELEASE action."""

    platform_id: str
    decision_frame_id: str
    parcel_id: str
    outcome_code: DecisionOutcomeCode
    matched: bool
    normalized_origin_utility: float
    normalized_cooperation_fee: float
    normalized_waiting_delay: float
    normalized_cross_return: float
    normalized_policy_change: float

    def __post_init__(self) -> None:
        _require_id("platform_id", self.platform_id)
        _require_id("decision_frame_id", self.decision_frame_id)
        _require_id("parcel_id", self.parcel_id)
        if self.outcome_code not in {
            DecisionOutcomeCode.CROSS_SERVICE_COMPLETED,
            DecisionOutcomeCode.RELEASE_EXPIRED,
        }:
            raise ValueError("record requires an explicit RELEASE outcome")
        if self.matched is not (
            self.outcome_code
            is DecisionOutcomeCode.CROSS_SERVICE_COMPLETED
        ):
            raise ValueError("matched flag contradicts RELEASE outcome")
        for name in (
            "normalized_origin_utility",
            "normalized_cooperation_fee",
            "normalized_waiting_delay",
            "normalized_cross_return",
            "normalized_policy_change",
        ):
            if not isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        if self.normalized_waiting_delay < 0:
            raise ValueError("normalized_waiting_delay must be non-negative")


@dataclass(frozen=True, slots=True, kw_only=True)
class OwnReleaseHistoryPreview:
    """Immutable candidate ledger state produced before a frame commit."""

    platform_id: str
    base_revision: int
    next_revision: int
    base_records: tuple[OwnReleaseOutcomeRecord, ...]
    appended_records: tuple[OwnReleaseOutcomeRecord, ...]
    next_records: tuple[OwnReleaseOutcomeRecord, ...]
    next_snapshot: OwnReleaseHistorySnapshot

    def __post_init__(self) -> None:
        _require_id("platform_id", self.platform_id)
        _require_nonnegative_int("base_revision", self.base_revision)
        if self.next_revision != self.base_revision + 1:
            raise ValueError("history preview must advance one revision")
        for name in (
            "base_records",
            "appended_records",
            "next_records",
        ):
            values = tuple(getattr(self, name))
            if any(
                not isinstance(item, OwnReleaseOutcomeRecord)
                or item.platform_id != self.platform_id
                for item in values
            ):
                raise ValueError(
                    f"{name} contains another platform's record"
                )
            object.__setattr__(self, name, values)
        if self.next_snapshot.platform_id != self.platform_id:
            raise ValueError("history preview snapshot platform differs")


@dataclass(frozen=True, slots=True, kw_only=True)
class OwnReleaseHistoryCheckpoint:
    """Serializable state for one platform-private rolling ledger."""

    platform_id: str
    feature_dimension: int
    window_size: int
    reward_normalization_scale: float
    waiting_delay_normalization_s: int
    revision: int
    records: tuple[OwnReleaseOutcomeRecord, ...]

    def __post_init__(self) -> None:
        _require_id("platform_id", self.platform_id)
        _require_nonnegative_int(
            "feature_dimension",
            self.feature_dimension,
        )
        _require_positive_int("window_size", self.window_size)
        _require_positive_int(
            "waiting_delay_normalization_s",
            self.waiting_delay_normalization_s,
        )
        _require_nonnegative_int("revision", self.revision)
        if (
            not isfinite(float(self.reward_normalization_scale))
            or self.reward_normalization_scale <= 0
        ):
            raise ValueError(
                "reward_normalization_scale must be positive and finite"
            )
        copied = tuple(self.records)
        if (
            len(copied) > self.window_size
            or any(
                not isinstance(record, OwnReleaseOutcomeRecord)
                or record.platform_id != self.platform_id
                for record in copied
            )
        ):
            raise ValueError("release history checkpoint records differ")
        object.__setattr__(self, "records", copied)


class OwnReleaseHistoryLedger:
    """Per-platform rolling RELEASE ledger with preview/commit semantics."""

    __slots__ = (
        "_feature_dimension",
        "_platform_id",
        "_records",
        "_revision",
        "_reward_normalization_scale",
        "_waiting_delay_normalization_s",
        "_window_size",
    )

    def __init__(
        self,
        *,
        platform_id: str,
        feature_dimension: int,
        window_size: int,
        reward_normalization_scale: float,
        waiting_delay_normalization_s: int,
    ) -> None:
        _require_id("platform_id", platform_id)
        _require_nonnegative_int("feature_dimension", feature_dimension)
        _require_positive_int("window_size", window_size)
        if (
            not isfinite(float(reward_normalization_scale))
            or reward_normalization_scale <= 0
        ):
            raise ValueError(
                "reward_normalization_scale must be positive and finite"
            )
        _require_positive_int(
            "waiting_delay_normalization_s",
            waiting_delay_normalization_s,
        )
        self._platform_id = platform_id
        self._feature_dimension = feature_dimension
        self._window_size = window_size
        self._reward_normalization_scale = float(
            reward_normalization_scale
        )
        self._waiting_delay_normalization_s = (
            waiting_delay_normalization_s
        )
        self._records: tuple[OwnReleaseOutcomeRecord, ...] = ()
        self._revision = 0

    @property
    def platform_id(self) -> str:
        return self._platform_id

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def records(self) -> tuple[OwnReleaseOutcomeRecord, ...]:
        return self._records

    def snapshot(self) -> OwnReleaseHistorySnapshot:
        return self._snapshot_for(self._records)

    def checkpoint_state(self) -> OwnReleaseHistoryCheckpoint:
        return OwnReleaseHistoryCheckpoint(
            platform_id=self._platform_id,
            feature_dimension=self._feature_dimension,
            window_size=self._window_size,
            reward_normalization_scale=(
                self._reward_normalization_scale
            ),
            waiting_delay_normalization_s=(
                self._waiting_delay_normalization_s
            ),
            revision=self._revision,
            records=self._records,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: OwnReleaseHistoryCheckpoint,
    ) -> OwnReleaseHistoryLedger:
        if type(checkpoint) is not OwnReleaseHistoryCheckpoint:
            raise TypeError(
                "checkpoint must be OwnReleaseHistoryCheckpoint"
            )
        ledger = cls(
            platform_id=checkpoint.platform_id,
            feature_dimension=checkpoint.feature_dimension,
            window_size=checkpoint.window_size,
            reward_normalization_scale=(
                checkpoint.reward_normalization_scale
            ),
            waiting_delay_normalization_s=(
                checkpoint.waiting_delay_normalization_s
            ),
        )
        ledger._revision = checkpoint.revision
        ledger._records = checkpoint.records
        return ledger

    def fork(self) -> OwnReleaseHistoryLedger:
        return self.from_checkpoint(self.checkpoint_state())

    def preview(
        self,
        *,
        release_evidence: tuple[ReleaseDecisionEvidence, ...],
        release_resolutions: tuple[ReleaseResolution, ...],
        origin_assignment_receipts: tuple[
            OriginAssignmentReceipt,
            ...,
        ],
        next_time_s: int,
    ) -> OwnReleaseHistoryPreview:
        """Validate one frame and derive H_(t+1) without mutating H_t."""
        _require_nonnegative_int("next_time_s", next_time_s)
        evidence_by_parcel_id = {
            item.parcel_id: item
            for item in release_evidence
        }
        if len(evidence_by_parcel_id) != len(release_evidence):
            raise ValueError("duplicate RELEASE evidence")
        for item in evidence_by_parcel_id.values():
            if item.platform_id != self._platform_id:
                raise ValueError(
                    "RELEASE evidence belongs to another platform"
                )
            if next_time_s < item.frame.current_time_s:
                raise ValueError("next time precedes RELEASE frame")

        resolutions_by_parcel_id = {
            item.parcel_id: item
            for item in release_resolutions
        }
        if len(resolutions_by_parcel_id) != len(release_resolutions):
            raise ValueError("duplicate RELEASE resolution")
        if frozenset(resolutions_by_parcel_id) != frozenset(
            evidence_by_parcel_id
        ):
            raise ValueError(
                "RELEASE resolutions must exactly match behavior evidence"
            )

        receipts_by_parcel_id: dict[
            str,
            OriginAssignmentReceipt,
        ] = {}
        release_ids = frozenset(evidence_by_parcel_id)
        for receipt in origin_assignment_receipts:
            if receipt.parcel_id not in release_ids:
                continue
            if receipt.parcel_id in receipts_by_parcel_id:
                raise ValueError("RELEASE parcel has duplicate receipts")
            receipts_by_parcel_id[receipt.parcel_id] = receipt

        appended: list[OwnReleaseOutcomeRecord] = []
        previous_cross_return = (
            sum(
                record.normalized_cross_return
                for record in self._records
            )
            / len(self._records)
            if self._records
            else 0.0
        )
        for parcel_id in sorted(evidence_by_parcel_id):
            evidence = evidence_by_parcel_id[parcel_id]
            resolution = resolutions_by_parcel_id[parcel_id]
            receipt = receipts_by_parcel_id.get(parcel_id)
            if resolution.origin_platform_id != self._platform_id:
                raise ValueError(
                    "RELEASE resolution belongs to another platform"
                )
            if (
                resolution.outcome_code
                is DecisionOutcomeCode.CROSS_SERVICE_COMPLETED
            ):
                if (
                    receipt is None
                    or receipt.outcome_code
                    is not DecisionOutcomeCode.CROSS_SERVICE_COMPLETED
                    or receipt.cooperation_fee_amount is None
                ):
                    raise ValueError(
                        "completed RELEASE requires one cross receipt"
                    )
                if not isclose(
                    resolution.reward_amount,
                    receipt.origin_utility_amount,
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                ):
                    raise ValueError(
                        "RELEASE reward and origin receipt differ"
                    )
                resolved_time_s = resolution.resolved_time_s
                if receipt.committed_time_s != resolved_time_s:
                    raise ValueError("RELEASE receipt time differs from resolution")
                origin_utility = receipt.origin_utility_amount
                cooperation_fee = receipt.cooperation_fee_amount
                matched = True
            elif resolution.outcome_code is DecisionOutcomeCode.RELEASE_EXPIRED:
                if receipt is not None:
                    raise ValueError(
                        "expired RELEASE cannot have an origin receipt"
                    )
                if not isclose(
                    resolution.reward_amount,
                    0.0,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ):
                    raise ValueError(
                        "expired RELEASE must have zero reward"
                    )
                resolved_time_s = resolution.resolved_time_s
                origin_utility = 0.0
                cooperation_fee = 0.0
                matched = False
            else:
                raise ValueError(
                    "unexpected outcome code for RELEASE action"
                )
            if resolved_time_s < evidence.arrival_time_s:
                raise ValueError(
                    "RELEASE resolution precedes parcel arrival"
                )
            normalized_cross_return = normalize_decision_reward(
                resolution.reward_amount,
                self._reward_normalization_scale,
            )
            appended.append(
                OwnReleaseOutcomeRecord(
                    platform_id=self._platform_id,
                    decision_frame_id=(
                        evidence.frame.decision_frame_id
                    ),
                    parcel_id=parcel_id,
                    outcome_code=resolution.outcome_code,
                    matched=matched,
                    normalized_origin_utility=(
                        normalize_decision_reward(
                            origin_utility,
                            self._reward_normalization_scale,
                        )
                    ),
                    normalized_cooperation_fee=(
                        normalize_decision_reward(
                            cooperation_fee,
                            self._reward_normalization_scale,
                        )
                    ),
                    normalized_waiting_delay=(
                        normalize_elapsed_delay(
                            arrival_time_s=evidence.arrival_time_s,
                            observation_time_s=resolved_time_s,
                            normalization_window_s=(
                                self._waiting_delay_normalization_s
                            ),
                        )
                    ),
                    normalized_cross_return=(
                        normalized_cross_return
                    ),
                    normalized_policy_change=release_policy_change(
                        normalized_cross_return=(
                            normalized_cross_return
                        ),
                        previous_normalized_cross_return=(
                            previous_cross_return
                        ),
                    ),
                )
            )

        next_records = (
            self._records + tuple(appended)
        )[-self._window_size :]
        return OwnReleaseHistoryPreview(
            platform_id=self._platform_id,
            base_revision=self._revision,
            next_revision=self._revision + 1,
            base_records=self._records,
            appended_records=tuple(appended),
            next_records=next_records,
            next_snapshot=self._snapshot_for(next_records),
        )

    def commit(self, preview: OwnReleaseHistoryPreview) -> None:
        """Commit a previously validated preview without recalculation."""
        if (
            not isinstance(preview, OwnReleaseHistoryPreview)
            or preview.platform_id != self._platform_id
        ):
            raise ValueError(
                "history preview belongs to another platform"
            )
        if (
            preview.base_revision != self._revision
            or preview.base_records != self._records
        ):
            raise ValueError("history preview is stale")
        self._records = preview.next_records
        self._revision = preview.next_revision

    def _snapshot_for(
        self,
        records: tuple[OwnReleaseOutcomeRecord, ...],
    ) -> OwnReleaseHistorySnapshot:
        if records:
            count = len(records)
            base_features = (
                count / self._window_size,
                sum(record.matched for record in records) / count,
                sum(
                    record.normalized_origin_utility
                    for record in records
                )
                / count,
                sum(
                    record.normalized_cooperation_fee
                    for record in records
                )
                / count,
                sum(
                    record.normalized_waiting_delay
                    for record in records
                )
                / count,
                sum(
                    record.normalized_cross_return
                    for record in records
                )
                / count,
                sum(
                    record.outcome_code
                    is DecisionOutcomeCode.RELEASE_EXPIRED
                    for record in records
                )
                / count,
                0.0,
            )
        else:
            base_features = (0.0,) * (
                _RELEASE_HISTORY_BASE_FEATURE_COUNT
            )
        features = (
            base_features
            + (0.0,) * self._feature_dimension
        )[: self._feature_dimension]
        return OwnReleaseHistorySnapshot(
            platform_id=self._platform_id,
            schema_version=_RELEASE_HISTORY_SCHEMA_VERSION,
            normalized_features=features,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingAuditSnapshot:
    """Bounded run audit for action, settlement, clock, and lifecycle coverage."""

    episode_count: int
    joint_step_count: int
    clock_advance_count: int
    federation_attempt_count: int
    federation_commit_count: int
    action_counts: Mapping[str, int]
    outcome_counts: Mapping[str, int]
    lifecycle_counts: Mapping[str, int]

    def __post_init__(self) -> None:
        for name in (
            "episode_count",
            "joint_step_count",
            "clock_advance_count",
            "federation_attempt_count",
            "federation_commit_count",
        ):
            _require_nonnegative_int(name, getattr(self, name))
        if self.clock_advance_count != self.joint_step_count:
            raise ValueError(
                "audit requires exactly one clock advance per joint step"
            )
        if self.federation_commit_count > self.federation_attempt_count:
            raise ValueError(
                "federation commits exceed attempts"
            )
        for name in (
            "action_counts",
            "outcome_counts",
            "lifecycle_counts",
        ):
            counts = dict(sorted(getattr(self, name).items()))
            if any(
                not isinstance(key, str)
                or not key
                or not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
                for key, value in counts.items()
            ):
                raise ValueError(f"{name} contains an invalid count")
            object.__setattr__(
                self,
                name,
                MappingProxyType(counts),
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_count": self.episode_count,
            "joint_step_count": self.joint_step_count,
            "clock_advance_count": self.clock_advance_count,
            "federation_attempt_count": (
                self.federation_attempt_count
            ),
            "federation_commit_count": self.federation_commit_count,
            "action_counts": dict(self.action_counts),
            "outcome_counts": dict(self.outcome_counts),
            "lifecycle_counts": dict(self.lifecycle_counts),
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingStepResult:
    """One globally synchronized decision/settlement/update result."""

    joint_result: JointStepResult
    action_batches: Mapping[str, PlatformActionBatch]
    replay_batches_by_platform: Mapping[
        str,
        tuple[DDQNReplayBatch, ...],
    ]
    update_stats_by_platform: Mapping[
        str,
        DDQNUpdateStats | None,
    ]
    monitoring_metrics_by_platform: Mapping[
        str,
        PlatformMetricValues,
    ]

    def __post_init__(self) -> None:
        platform_ids = frozenset(self.joint_result.platform_results)
        for name in (
            "action_batches",
            "replay_batches_by_platform",
            "update_stats_by_platform",
            "monitoring_metrics_by_platform",
        ):
            values = dict(getattr(self, name))
            if frozenset(values) != platform_ids:
                raise ValueError(
                    f"{name} does not cover every platform"
                )
            object.__setattr__(
                self,
                name,
                MappingProxyType(dict(sorted(values.items()))),
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class FederationRoundResult:
    """Episode-boundary federation outcome."""

    round_id: int
    committed: bool
    reason: str
    sample_counts: Mapping[str, int]
    local_training_stats: Mapping[
        str,
        LocalCrossValueTrainingStats,
    ]
    fusion_stats: Mapping[str, FederatedFusionStats]
    model_version: int

    def __post_init__(self) -> None:
        _require_positive_int("round_id", self.round_id)
        if not isinstance(self.committed, bool):
            raise ValueError("committed must be bool")
        _require_id("reason", self.reason)
        _require_nonnegative_int("model_version", self.model_version)
        counts = dict(sorted(self.sample_counts.items()))
        if any(
            not isinstance(platform_id, str)
            or not platform_id
            or not isinstance(count, int)
            or isinstance(count, bool)
            or count < 0
            for platform_id, count in counts.items()
        ):
            raise ValueError("federation sample counts are invalid")
        object.__setattr__(
            self,
            "sample_counts",
            MappingProxyType(counts),
        )
        for name in ("local_training_stats", "fusion_stats"):
            object.__setattr__(
                self,
                name,
                MappingProxyType(
                    dict(sorted(getattr(self, name).items()))
                ),
            )


def _freeze_finite_totals(
    name: str,
    values: Mapping[str, float],
) -> Mapping[str, float]:
    totals = {
        platform_id: float(value)
        for platform_id, value in sorted(values.items())
    }
    if any(
        not isinstance(platform_id, str)
        or not platform_id
        or not isfinite(value)
        for platform_id, value in totals.items()
    ):
        raise ValueError(f"{name} must contain finite platform totals")
    return MappingProxyType(totals)


def _shared_agent_metric(
    agents: Mapping[str, PrivateDDQNAgent],
    name: str,
) -> int | None:
    """Return a common mock/real agent metric when it is observable."""

    values = [getattr(agent, name, None) for agent in agents.values()]
    if not values or any(type(value) is not int for value in values):
        return None
    return min(values)


def _freeze_profit_breakdowns(
    values: Mapping[str, PlatformProfitBreakdown],
) -> Mapping[str, PlatformProfitBreakdown]:
    breakdowns = dict(sorted(values.items()))
    if any(
        not isinstance(platform_id, str)
        or not platform_id
        or type(breakdown) is not PlatformProfitBreakdown
        for platform_id, breakdown in breakdowns.items()
    ):
        raise ValueError(
            "platform_profit_breakdowns must contain typed breakdowns"
        )
    return MappingProxyType(breakdowns)


def _freeze_monitoring_metrics(
    values: Mapping[str, PlatformMetricValues],
    *,
    platform_ids: tuple[str, ...],
) -> Mapping[str, PlatformMetricValues]:
    metrics = dict(sorted(values.items()))
    if tuple(metrics) != tuple(sorted(platform_ids)) or any(
        type(value) is not PlatformMetricValues
        for value in metrics.values()
    ):
        raise ValueError(
            "monitoring metrics must cover every platform with typed values"
        )
    return MappingProxyType(metrics)


def _zero_profit_breakdowns(
    platform_ids: tuple[str, ...],
) -> dict[str, PlatformProfitBreakdown]:
    return {
        platform_id: PlatformProfitBreakdown()
        for platform_id in platform_ids
    }


def _profit_report_payload(
    *,
    platform_profit_totals: Mapping[str, float],
    platform_profit_breakdowns: Mapping[
        str,
        PlatformProfitBreakdown,
    ],
    decision_outcome_score_totals: Mapping[str, float],
) -> dict[str, Any]:
    return {
        "profit_report_schema_version": PROFIT_REPORT_SCHEMA_VERSION,
        "economic_profit_totals": dict(platform_profit_totals),
        "economic_profit_components": {
            platform_id: economic_profit_from_breakdown(breakdown).to_dict()
            for platform_id, breakdown
            in platform_profit_breakdowns.items()
        },
        "decision_outcome_score_totals": dict(decision_outcome_score_totals),
        # Compatibility aliases remain readable for one schema generation;
        # canonical consumers must use the three fields above.
        "platform_profit_totals": dict(platform_profit_totals),
        "platform_profit_breakdowns": {
            platform_id: breakdown.to_dict()
            for platform_id, breakdown
            in platform_profit_breakdowns.items()
        },
        "decision_outcome_score_totals": dict(decision_outcome_score_totals),
        "platform_reward_totals": dict(decision_outcome_score_totals),
        "deprecated_aliases": dict(_DEPRECATED_PROFIT_ALIASES),
    }


@dataclass(frozen=True, slots=True, kw_only=True)
class EpisodeTrainingResult:
    """Summary of one complete environment episode."""

    episode_id: str
    learning: bool
    global_step_count: int
    clock_advance_count: int
    platform_profit_totals: Mapping[str, float]
    platform_profit_breakdowns: Mapping[
        str,
        PlatformProfitBreakdown,
    ]
    decision_outcome_score_totals: Mapping[str, float]
    monitoring_metrics_by_platform: Mapping[
        str,
        PlatformMetricValues,
    ]
    final_federated_round_id: int
    final_federated_model_version: int
    federation_result: FederationRoundResult | None
    non_action_platform_profit_totals: Mapping[str, float]
    finalized_own_action_credit_totals: Mapping[str, float]
    finalized_normalized_replay_reward_totals: Mapping[str, float]
    economic_reconciliation_errors: Mapping[str, float]
    action_counts_by_platform: Mapping[str, Mapping[str, int]]
    finalized_empty_frame_counts: Mapping[str, int]
    ddqn_update_stats_by_platform: Mapping[str, DDQNUpdateStats | None]
    evaluation_step_metrics: tuple[
        Mapping[str, PlatformMetricValues], ...
    ] = ()
    cooperation_metrics: Mapping[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        _require_id("episode_id", self.episode_id)
        if not isinstance(self.learning, bool):
            raise ValueError("learning must be bool")
        _require_nonnegative_int(
            "global_step_count",
            self.global_step_count,
        )
        _require_nonnegative_int(
            "clock_advance_count",
            self.clock_advance_count,
        )
        _require_nonnegative_int(
            "final_federated_round_id",
            self.final_federated_round_id,
        )
        _require_nonnegative_int(
            "final_federated_model_version",
            self.final_federated_model_version,
        )
        profits = _freeze_finite_totals(
            "platform_profit_totals",
            self.platform_profit_totals,
        )
        breakdowns = _freeze_profit_breakdowns(
            self.platform_profit_breakdowns
        )
        rewards = _freeze_finite_totals(
            "decision_outcome_score_totals",
            self.decision_outcome_score_totals,
        )
        if not (
            profits.keys()
            == breakdowns.keys()
            == rewards.keys()
        ):
            raise ValueError(
                "episode profit and reward participant sets differ"
            )
        for platform_id, total in profits.items():
            if not isclose(
                total,
                platform_profit_total(breakdowns[platform_id]),
                rel_tol=1e-12,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    "episode platform profit total differs from breakdown"
                )
        non_action = _freeze_finite_totals(
            "non_action_platform_profit_totals",
            self.non_action_platform_profit_totals,
        )
        finalized_own_action = _freeze_finite_totals(
            "finalized_own_action_credit_totals",
            self.finalized_own_action_credit_totals,
        )
        finalized_normalized = _freeze_finite_totals(
            "finalized_normalized_replay_reward_totals",
            self.finalized_normalized_replay_reward_totals,
        )
        reconciliation_errors = _freeze_finite_totals(
            "economic_reconciliation_errors",
            self.economic_reconciliation_errors,
        )
        action_counts = {
            platform_id: {
                action.name: int(
                    self.action_counts_by_platform[platform_id].get(
                        action.name,
                        0,
                    )
                )
                for action in ParcelAction
            }
            for platform_id in profits
        }
        if (
            frozenset(self.action_counts_by_platform) != profits.keys()
            or any(
                count < 0
                for counts in action_counts.values()
                for count in counts.values()
            )
        ):
            raise ValueError("episode action counts are invalid")
        empty_frame_counts = {
            platform_id: int(value)
            for platform_id, value
            in self.finalized_empty_frame_counts.items()
        }
        if (
            empty_frame_counts.keys() != profits.keys()
            or any(value < 0 for value in empty_frame_counts.values())
        ):
            raise ValueError("episode empty-frame counts are invalid")
        update_stats = dict(self.ddqn_update_stats_by_platform)
        if (
            update_stats.keys() != profits.keys()
            or any(
                value is not None and type(value) is not DDQNUpdateStats
                for value in update_stats.values()
            )
        ):
            raise ValueError("episode DDQN update stats are invalid")
        if not (
            profits.keys()
            == non_action.keys()
            == finalized_own_action.keys()
            == finalized_normalized.keys()
            == reconciliation_errors.keys()
        ):
            raise ValueError("episode reconciliation participant sets differ")
        for platform_id, total in profits.items():
            expected = fsum(
                (
                    non_action[platform_id],
                    finalized_own_action[platform_id],
                )
            )
            error = total - expected
            if not isclose(
                reconciliation_errors[platform_id],
                error,
                rel_tol=1e-12,
                abs_tol=1e-9,
            ) or not isclose(error, 0.0, rel_tol=1e-12, abs_tol=1e-9):
                raise ValueError("episode economic reconciliation failed")
        monitoring = _freeze_monitoring_metrics(
            self.monitoring_metrics_by_platform,
            platform_ids=tuple(profits),
        )
        step_metrics = tuple(
            _freeze_monitoring_metrics(
                values,
                platform_ids=tuple(profits),
            )
            for values in self.evaluation_step_metrics
        )
        if self.learning and step_metrics:
            raise ValueError(
                "learning episode cannot retain evaluation step metrics"
            )
        if not self.learning and len(step_metrics) != self.global_step_count:
            raise ValueError(
                "evaluation step metrics must cover every physical step"
            )
        object.__setattr__(
            self,
            "platform_profit_totals",
            profits,
        )
        object.__setattr__(
            self,
            "platform_profit_breakdowns",
            breakdowns,
        )
        object.__setattr__(
            self,
            "decision_outcome_score_totals",
            rewards,
        )
        object.__setattr__(
            self,
            "non_action_platform_profit_totals",
            non_action,
        )
        object.__setattr__(
            self,
            "finalized_own_action_credit_totals",
            finalized_own_action,
        )
        object.__setattr__(
            self,
            "finalized_normalized_replay_reward_totals",
            finalized_normalized,
        )
        object.__setattr__(
            self,
            "economic_reconciliation_errors",
            reconciliation_errors,
        )
        object.__setattr__(
            self,
            "action_counts_by_platform",
            MappingProxyType(action_counts),
        )
        object.__setattr__(
            self,
            "finalized_empty_frame_counts",
            MappingProxyType(empty_frame_counts),
        )
        object.__setattr__(
            self,
            "ddqn_update_stats_by_platform",
            MappingProxyType(dict(sorted(update_stats.items()))),
        )
        object.__setattr__(
            self,
            "monitoring_metrics_by_platform",
            monitoring,
        )
        object.__setattr__(
            self,
            "evaluation_step_metrics",
            step_metrics,
        )
        cooperation = json.loads(
            json.dumps(
                dict(self.cooperation_metrics),
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        object.__setattr__(
            self,
            "cooperation_metrics",
            MappingProxyType(cooperation),
        )

    @property
    def platform_reward_totals(self) -> Mapping[str, float]:
        """Deprecated alias for action-attributable rewards."""
        return self.decision_outcome_score_totals

    def profit_report_dict(self) -> dict[str, Any]:
        payload = _profit_report_payload(
            platform_profit_totals=self.platform_profit_totals,
            platform_profit_breakdowns=(
                self.platform_profit_breakdowns
            ),
            decision_outcome_score_totals=self.decision_outcome_score_totals,
        )
        payload["economic_reconciliation"] = {
            "non_action_platform_profit_totals": dict(
                self.non_action_platform_profit_totals
            ),
            "finalized_own_action_credit_totals": dict(
                self.finalized_own_action_credit_totals
            ),
            "finalized_normalized_replay_reward_totals": dict(
                self.finalized_normalized_replay_reward_totals
            ),
            "errors": dict(self.economic_reconciliation_errors),
        }
        return payload

    def monitoring_metrics_dict(self) -> dict[str, Any]:
        return {
            platform_id: values.to_dict()
            for platform_id, values
            in self.monitoring_metrics_by_platform.items()
        }

    def telemetry_dict(
        self,
        *,
        agents: Mapping[str, PrivateDDQNAgent],
    ) -> dict[str, Any]:
        """Return per-platform learner facts without reusing reward names."""

        if (
            frozenset(agents) != frozenset(self.platform_profit_totals)
        ):
            raise ValueError("episode telemetry must cover every platform")
        action_mix: dict[str, dict[str, int | float]] = {}
        learner: dict[str, dict[str, int | float | bool | None]] = {}
        for platform_id in sorted(self.platform_profit_totals):
            metrics = self.monitoring_metrics_by_platform[platform_id]
            action_counts = self.action_counts_by_platform[platform_id]
            release_count = action_counts[ParcelAction.RELEASE.name]
            decision_count = sum(action_counts.values())
            agent = agents[platform_id]
            wait_prior_diagnostics = getattr(
                agent,
                "wait_prior_diagnostics",
                {},
            )
            if not isinstance(wait_prior_diagnostics, Mapping):
                wait_prior_diagnostics = {}
            update = self.ddqn_update_stats_by_platform[platform_id]
            action_mix[platform_id] = {
                "local_count": action_counts[ParcelAction.LOCAL.name],
                "wait_count": action_counts[ParcelAction.WAIT.name],
                "release_count": release_count,
                "decision_count": decision_count,
                "release_rate": (
                    0.0
                    if decision_count == 0
                    else release_count / decision_count
                ),
            }
            replay = getattr(agent, "replay", None)
            active_model_version = getattr(
                agent, "active_federated_model_version", None
            )
            replay_age = getattr(replay, "max_model_version_age", None)
            learner[platform_id] = {
                "epsilon": getattr(agent, "epsilon", None),
                "exploration_batch_count": getattr(
                    agent, "exploration_batch_count", None
                ),
                "replay_size": None if replay is None else len(replay),
                "replay_version_age": (
                    None
                    if replay is None or active_model_version is None
                    or not callable(replay_age)
                    else replay_age(active_model_version)
                ),
                "optimization_step": getattr(
                    agent, "optimization_steps", None
                ),
                "loss": None if update is None else update.loss_amount,
                "mean_target": (
                    None if update is None else update.mean_target_amount
                ),
                "gradient_norm": (
                    None if update is None else update.gradient_norm
                ),
                "target_synced": (
                    False if update is None else update.target_synced
                ),
                "wait_prior": dict(wait_prior_diagnostics),
            }
        return {
            "action_mix": action_mix,
            "ddqn": learner,
            "federated": {
                "active_round_id": _shared_agent_metric(
                    agents, "active_federated_round_id"
                ),
                "active_model_version": _shared_agent_metric(
                    agents, "active_federated_model_version"
                ),
                "pending_activation": self.federation_result is not None,
                "pending_model_version": (
                    None
                    if self.federation_result is None
                    else self.final_federated_model_version
                ),
                "sample_counts": (
                    {}
                    if self.federation_result is None
                    else dict(self.federation_result.sample_counts)
                ),
            },
            "economic_interval": {
                "own_action_credit_totals": dict(
                    self.finalized_own_action_credit_totals
                ),
                "non_action_platform_profit_totals": dict(
                    self.non_action_platform_profit_totals
                ),
                "empty_frame_counts": dict(
                    self.finalized_empty_frame_counts
                ),
                "reconciliation_errors": dict(
                    self.economic_reconciliation_errors
                ),
            },
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingRunResult:
    """O(1)-memory summary for a complete configured training run."""

    training_episodes_run: int
    evaluation_episodes_run: int
    completed_training_episodes: int
    platform_profit_totals: Mapping[str, float]
    platform_profit_breakdowns: Mapping[
        str,
        PlatformProfitBreakdown,
    ]
    decision_outcome_score_totals: Mapping[str, float]
    last_training_episode: EpisodeTrainingResult | None
    last_evaluation_episode: EpisodeTrainingResult | None
    checkpoint_paths: tuple[Path, ...]
    manifest_path: Path

    def __post_init__(self) -> None:
        _require_nonnegative_int(
            "training_episodes_run",
            self.training_episodes_run,
        )
        _require_nonnegative_int(
            "evaluation_episodes_run",
            self.evaluation_episodes_run,
        )
        _require_nonnegative_int(
            "completed_training_episodes",
            self.completed_training_episodes,
        )
        if (
            self.last_training_episode is not None
            and not self.last_training_episode.learning
        ):
            raise ValueError(
                "last training episode is not a learning episode"
            )
        if (
            self.last_evaluation_episode is not None
            and self.last_evaluation_episode.learning
        ):
            raise ValueError(
                "last evaluation episode is a learning episode"
            )
        profits = _freeze_finite_totals(
            "platform_profit_totals",
            self.platform_profit_totals,
        )
        breakdowns = _freeze_profit_breakdowns(
            self.platform_profit_breakdowns
        )
        rewards = _freeze_finite_totals(
            "decision_outcome_score_totals",
            self.decision_outcome_score_totals,
        )
        if not (
            profits.keys()
            == breakdowns.keys()
            == rewards.keys()
        ):
            raise ValueError(
                "run profit and reward participant sets differ"
            )
        for platform_id, total in profits.items():
            if not isclose(
                total,
                platform_profit_total(breakdowns[platform_id]),
                rel_tol=1e-12,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    "run platform profit total differs from breakdown"
                )
        object.__setattr__(self, "platform_profit_totals", profits)
        object.__setattr__(
            self,
            "platform_profit_breakdowns",
            breakdowns,
        )
        object.__setattr__(self, "decision_outcome_score_totals", rewards)
        object.__setattr__(
            self,
            "checkpoint_paths",
            tuple(Path(path) for path in self.checkpoint_paths),
        )
        object.__setattr__(
            self,
            "manifest_path",
            Path(self.manifest_path),
        )

    @property
    def platform_reward_totals(self) -> Mapping[str, float]:
        """Deprecated alias for action-attributable rewards."""
        return self.decision_outcome_score_totals

    def profit_report_dict(self) -> dict[str, Any]:
        return _profit_report_payload(
            platform_profit_totals=self.platform_profit_totals,
            platform_profit_breakdowns=(
                self.platform_profit_breakdowns
            ),
            decision_outcome_score_totals=self.decision_outcome_score_totals,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainerCheckpoint:
    """Quiescent, private trainer state saved between episodes."""

    schema_version: int
    config_fingerprint: str
    completed_training_episodes: int
    global_training_steps: int
    environment: EnvironmentCheckpoint
    ddqn_states_by_platform: Mapping[str, Mapping[str, Any]]
    release_histories_by_platform: Mapping[
        str,
        OwnReleaseHistoryCheckpoint,
    ]
    cross_samples_by_platform: Mapping[
        str,
        tuple[CrossValueOutcomeSample, ...],
    ]
    federated_server: FederatedServerCheckpoint | None
    federated_clients_by_platform: Mapping[
        str,
        FederatedClientCheckpoint,
    ]
    mechanism_lineage: str = MECHANISM_LINEAGE

    def __post_init__(self) -> None:
        _validate_trainer_checkpoint_schema(self.schema_version)
        _validate_trainer_checkpoint_lineage(self.mechanism_lineage)
        _require_sha256("config_fingerprint", self.config_fingerprint)
        _require_nonnegative_int(
            "completed_training_episodes",
            self.completed_training_episodes,
        )
        _require_nonnegative_int(
            "global_training_steps",
            self.global_training_steps,
        )
        histories = dict(
            sorted(self.release_histories_by_platform.items())
        )
        samples = {
            platform_id: tuple(values)
            for platform_id, values
            in sorted(self.cross_samples_by_platform.items())
        }
        ddqn = {
            platform_id: deepcopy(dict(state))
            for platform_id, state
            in sorted(self.ddqn_states_by_platform.items())
        }
        clients = dict(
            sorted(self.federated_clients_by_platform.items())
        )
        platform_sets = {
            frozenset(histories),
            frozenset(samples),
            frozenset(ddqn),
        }
        if len(platform_sets) != 1:
            raise ValueError(
                "trainer checkpoint platform sets differ"
            )
        if self.federated_server is None:
            if clients or any(samples.values()):
                raise ValueError(
                    "non-federated checkpoint contains FL state"
                )
        elif frozenset(clients) != frozenset(histories):
            raise ValueError(
                "federated checkpoint client set differs"
            )
        object.__setattr__(
            self,
            "release_histories_by_platform",
            histories,
        )
        object.__setattr__(
            self,
            "cross_samples_by_platform",
            samples,
        )
        object.__setattr__(
            self,
            "ddqn_states_by_platform",
            ddqn,
        )
        object.__setattr__(
            self,
            "federated_clients_by_platform",
            clients,
        )


class ValidationEpisodeRunner(Protocol):
    """Run one evaluation episode on state detached from the trainer."""

    def __call__(
        self,
        checkpoint: TrainerCheckpoint,
        seed: int,
    ) -> EpisodeTrainingResult: ...


class MultiPlatformTrainer:
    """Coordinate N private DDQNs around one atomic environment step."""

    __slots__ = (
        "_active_episode_id",
        "_active_histories",
        "_active_learning",
        "_agents",
        "_audit_action_counts",
        "_audit_clock_advance_count",
        "_audit_episode_count",
        "_audit_federation_attempt_count",
        "_audit_federation_commit_count",
        "_audit_joint_step_count",
        "_audit_lifecycle_counts",
        "_audit_outcome_counts",
        "_completed_training_episodes",
        "_config",
        "_config_resolution",
        "_context_executor",
        "_cross_samples",
        "_data_splits_manifest",
        "_environment",
        "_episode_decision_outcome_score_totals",
        "_episode_action_counts",
        "_episode_finalized_empty_frame_counts",
        "_episode_ddqn_update_stats",
        "_episode_finalized_raw_action_penalty_totals",
        "_episode_finalized_normalized_replay_reward_totals",
        "_episode_finalized_own_action_credit_totals",
        "_episode_monitoring_metrics",
        "_episode_non_action_platform_profit",
        "_episode_profit_breakdowns",
        "_episode_start_clock_advances",
        "_episode_step_count",
        "_evaluation_step_metrics",
        "_federated_clients",
        "_federated_server",
        "_flta",
        "_global_training_steps",
        "_histories",
        "_is_closed",
        "_platform_ids",
        "_profiler",
        "_pending_ddqn_batches",
        "_pending_release_evidence",
        "_stage_reporter",
        "_validation_runner",
    )

    def __init__(
        self,
        *,
        config: ExperimentConfig,
        environment: Environment,
        flta: FLTA,
        ddqn_agents: Mapping[str, PrivateDDQNAgent],
        federated_server: FederatedServer | None = None,
        federated_clients: Mapping[str, FederatedClient] | None = None,
        config_resolution: ResolvedExperimentConfig | None = None,
        data_splits_manifest: Mapping[str, Any] | None = None,
        validation_runner: ValidationEpisodeRunner | None = None,
        stage_reporter: StageReporter | None = None,
    ) -> None:
        config.validate()
        resolution = (
            ResolvedExperimentConfig(
                config=config,
                source=ConfigSource(kind="programmatic"),
            )
            if config_resolution is None
            else config_resolution
        )
        resolution.validate()
        if resolution.config != config:
            raise ValueError(
                "config resolution does not describe the trainer config"
            )
        platform_ids = tuple(config.platform_ids)
        agents = _validated_platform_mapping(
            "DDQN agents",
            ddqn_agents,
            platform_ids,
        )
        for platform_id, agent in agents.items():
            if getattr(agent, "platform_id", None) != platform_id:
                raise ValueError(
                    "DDQN agent key and identity differ"
                )
        clients = _validated_platform_mapping(
            "federated clients",
            federated_clients or {},
            (
                platform_ids
                if config.flta_mode.federation_enabled
                else ()
            ),
        )
        if config.flta_mode.federation_enabled:
            if federated_server is None:
                raise ValueError(
                    "federated mode requires one server"
                )
            for platform_id, client in clients.items():
                if getattr(client, "platform_id", None) != platform_id:
                    raise ValueError(
                        "federated client key and identity differ"
                    )
        elif federated_server is not None or clients:
            raise ValueError(
                "no-FL mode cannot receive federation components"
            )
        if flta.episode_active:
            raise ValueError(
                "trainer requires an inactive FLTA instance"
            )
        if validation_runner is not None and not callable(
            validation_runner
        ):
            raise TypeError("validation_runner must be callable")
        if (
            stage_reporter is not None
            and not isinstance(stage_reporter, StageReporter)
        ):
            raise TypeError(
                "stage_reporter must be a StageReporter"
            )
        self._config = config
        self._config_resolution = resolution
        self._data_splits_manifest = _freeze_data_splits_manifest(
            data_splits_manifest
        )
        self._environment = environment
        self._flta = flta
        self._profiler = getattr(
            flta,
            "performance_profiler",
            PerformanceProfiler.from_environment(),
        )
        self._platform_ids = platform_ids
        self._context_executor = None
        self._is_closed = False
        self._agents = agents
        self._validation_runner = validation_runner
        self._stage_reporter = stage_reporter
        self._federated_server = federated_server
        self._federated_clients = clients
        self._histories = {
            platform_id: OwnReleaseHistoryLedger(
                platform_id=platform_id,
                feature_dimension=config.ddqn.release_history_dim,
                window_size=(
                    config.ddqn.release_history_window_size
                ),
                reward_normalization_scale=(
                    config.parcel.fare_normalization_scale
                ),
                waiting_delay_normalization_s=(
                    config.parcel.pickup_deadline_max_s
                ),
            )
            for platform_id in platform_ids
        }
        self._cross_samples = {
            platform_id: deque()
            for platform_id in platform_ids
        }
        self._completed_training_episodes = 0
        self._global_training_steps = 0
        self._audit_episode_count = 0
        self._audit_joint_step_count = 0
        self._audit_clock_advance_count = 0
        self._audit_federation_attempt_count = 0
        self._audit_federation_commit_count = 0
        self._audit_action_counts = {
            action.name: 0 for action in ParcelAction
        }
        self._audit_outcome_counts = {
            outcome.value: 0 for outcome in DecisionOutcomeCode
        }
        self._audit_lifecycle_counts = {
            "pickup_collected": 0,
            "pickup_unloaded": 0,
            "dropoff_delivered": 0,
            "station_return_started": 0,
            "expired_pickup": 0,
            "local_assignment": 0,
            "cross_assignment": 0,
        }
        self._active_episode_id: str | None = None
        self._active_learning = False
        self._active_histories: Mapping[
            str,
            OwnReleaseHistoryLedger,
        ] | None = None
        self._pending_release_evidence: Mapping[
            str,
            dict[str, ReleaseDecisionEvidence],
        ] | None = None
        self._pending_ddqn_batches: dict[
            str,
            _PendingDDQNCohorts,
        ] | None = None
        self._episode_step_count = 0
        self._episode_start_clock_advances = 0
        self._episode_decision_outcome_score_totals = {
            platform_id: 0.0 for platform_id in platform_ids
        }
        self._episode_action_counts = {
            platform_id: {action.name: 0 for action in ParcelAction}
            for platform_id in platform_ids
        }
        self._episode_finalized_empty_frame_counts = {
            platform_id: 0 for platform_id in platform_ids
        }
        self._episode_ddqn_update_stats = {
            platform_id: None for platform_id in platform_ids
        }
        self._episode_finalized_own_action_credit_totals = {
            platform_id: 0.0 for platform_id in platform_ids
        }
        self._episode_finalized_raw_action_penalty_totals = {
            platform_id: 0.0 for platform_id in platform_ids
        }
        self._episode_finalized_normalized_replay_reward_totals = {
            platform_id: 0.0 for platform_id in platform_ids
        }
        self._episode_monitoring_metrics = {
            platform_id: PlatformMetricValues.zero()
            for platform_id in platform_ids
        }
        self._episode_non_action_platform_profit = {
            platform_id: 0.0 for platform_id in platform_ids
        }
        self._evaluation_step_metrics: list[
            Mapping[str, PlatformMetricValues]
        ] = []
        self._episode_profit_breakdowns = _zero_profit_breakdowns(
            platform_ids
        )
        if config.training.cpu_workers > 1:
            self._context_executor = ThreadPoolExecutor(
                max_workers=min(
                    config.training.cpu_workers,
                    len(platform_ids),
                ),
                thread_name_prefix="flta-context",
            )

    @property
    def completed_training_episodes(self) -> int:
        return self._completed_training_episodes

    @property
    def global_training_steps(self) -> int:
        return self._global_training_steps

    @property
    def performance_profile(self) -> Mapping[str, object]:
        """Return opt-in counters for the current trainer runtime."""

        return self._profiler.snapshot()

    @property
    def audit_snapshot(self) -> TrainingAuditSnapshot:
        return TrainingAuditSnapshot(
            episode_count=self._audit_episode_count,
            joint_step_count=self._audit_joint_step_count,
            clock_advance_count=self._audit_clock_advance_count,
            federation_attempt_count=(
                self._audit_federation_attempt_count
            ),
            federation_commit_count=(
                self._audit_federation_commit_count
            ),
            action_counts=self._audit_action_counts,
            outcome_counts=self._audit_outcome_counts,
            lifecycle_counts=self._audit_lifecycle_counts,
        )

    @property
    def episode_active(self) -> bool:
        return self._active_episode_id is not None

    def close(self) -> None:
        """Release trainer-owned worker threads exactly once."""
        if self._is_closed:
            return
        self._is_closed = True
        executor = self._context_executor
        self._context_executor = None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        close_environment = getattr(self._environment, "close", None)
        if callable(close_environment):
            close_environment()

    def release_history(
        self,
        platform_id: str,
    ) -> OwnReleaseHistorySnapshot:
        return self._history_for(platform_id).snapshot()

    def cross_sample_count(self, platform_id: str) -> int:
        try:
            return len(self._cross_samples[platform_id])
        except KeyError as error:
            raise KeyError(
                f"unknown platform {platform_id!r}"
            ) from error

    def train(
        self,
        *,
        progress_stream: TextIO | None = None,
        event_log_path: Path | None = None,
        manifest_path: Path | None = None,
        checkpoint_dir: Path | None = None,
        tensorboard_log_dir: Path | None = None,
        plot_dir: Path | None = None,
    ) -> TrainingRunResult:
        """Run the configured schedule behind one terminal progress line."""

        if self.episode_active or self._flta.episode_active:
            raise RuntimeError(
                "cannot start training during an active episode"
            )
        target_episodes = self._config.training.total_episodes
        if self._completed_training_episodes > target_episodes:
            raise ValueError(
                "checkpoint already exceeds configured total episodes"
            )
        remaining = (
            target_episodes - self._completed_training_episodes
        )
        log_target = (
            self._config.paths.training_log_path
            if event_log_path is None
            else Path(event_log_path)
        )
        manifest_target = (
            self._config.paths.manifest_dir / "training_manifest.json"
            if manifest_path is None
            else Path(manifest_path)
        )
        checkpoint_root = (
            self._config.paths.checkpoint_dir
            if checkpoint_dir is None
            else Path(checkpoint_dir)
        )
        tensorboard_target = (
            self._config.paths.tensorboard_log_dir
            if tensorboard_log_dir is None
            else Path(tensorboard_log_dir)
        )
        plot_target = (
            self._config.paths.output_root / "plots"
            if plot_dir is None
            else Path(plot_dir)
        )
        metric_artifacts = (
            TrainingMetricArtifactManager(
                output_dir=plot_target,
                platform_ids=self._platform_ids,
                purge_after_episode=(
                    self._completed_training_episodes
                ),
            )
            if self._config.training.plot_enabled
            else None
        )
        training_episodes_run = 0
        evaluation_episodes_run = 0
        last_training: EpisodeTrainingResult | None = None
        last_evaluation: EpisodeTrainingResult | None = None
        last_evaluation_panel: Mapping[str, Any] | None = None
        selection_candidates: list[Mapping[str, Any]] = []
        checkpoint_paths: list[Path] = []
        run_profit_breakdowns = _zero_profit_breakdowns(
            self._platform_ids
        )
        run_decision_outcome_score_totals = {
            platform_id: 0.0
            for platform_id in self._platform_ids
        }

        with JsonlEventLogger(log_target) as event_log:
            with (
                TensorBoardMetricLogger(
                    log_dir=tensorboard_target,
                    enabled=(
                        self._config.training.tensorboard_enabled
                    ),
                    flush_secs=(
                        self._config.training.tensorboard_flush_secs
                    ),
                    purge_step=(
                        self._completed_training_episodes + 1
                    ),
                ) as tensorboard,
                TerminalProgress(
                    total=remaining,
                    enabled=self._config.progress.enabled,
                    min_interval_s=(
                        self._config.progress.min_interval_s
                    ),
                    description="training",
                    stream=progress_stream,
                ) as progress,
            ):
                event_log.emit(
                    "training_started",
                    completed_episodes=(
                        self._completed_training_episodes
                    ),
                    target_episodes=target_episodes,
                )
                try:
                    while (
                        self._completed_training_episodes
                        < target_episodes
                    ):
                        stream_index = (
                            self._completed_training_episodes
                        )
                        last_training = self.run_episode(
                            seed=self._config.derive_seed(
                                SeedDomain.TRAIN_SHUFFLE,
                                stream_index=stream_index,
                            ),
                            explore=True,
                            learning=True,
                        )
                        training_episodes_run += 1
                        should_flush_plots = False
                        for platform_id in self._platform_ids:
                            run_profit_breakdowns[platform_id] = (
                                add_platform_profit_breakdowns(
                                    run_profit_breakdowns[platform_id],
                                    last_training
                                    .platform_profit_breakdowns[
                                        platform_id
                                    ],
                                )
                            )
                            run_decision_outcome_score_totals[platform_id] = (
                                fsum(
                                    (
                                        run_decision_outcome_score_totals[
                                            platform_id
                                        ],
                                        last_training
                                        .decision_outcome_score_totals[
                                            platform_id
                                        ],
                                    )
                                )
                            )
                        event_log.emit(
                            "episode_completed",
                            episode=(
                                self._completed_training_episodes
                            ),
                            episode_id=last_training.episode_id,
                            global_steps=(
                                last_training.global_step_count
                            ),
                            **last_training.profit_report_dict(),
                            cooperation_metrics=dict(
                                last_training.cooperation_metrics
                            ),
                            monitoring_metrics=(
                                last_training.monitoring_metrics_dict()
                            ),
                            telemetry=last_training.telemetry_dict(
                                agents=self._agents
                            ),
                            federated_round_id=(
                                last_training.final_federated_round_id
                            ),
                            federated_model_version=(
                                last_training
                                .final_federated_model_version
                            ),
                        )
                        tensorboard.log_training_episode(
                            episode=(
                                self._completed_training_episodes
                            ),
                            global_steps=self._global_training_steps,
                            platform_profit_totals=(
                                last_training
                                .platform_profit_totals
                            ),
                            platform_profit_breakdowns=(
                                last_training
                                .platform_profit_breakdowns
                            ),
                            decision_outcome_score_totals=(
                                last_training.decision_outcome_score_totals
                            ),
                            federated_model_version=(
                                last_training
                                .final_federated_model_version
                            ),
                            cooperation_metrics=(
                                last_training.cooperation_metrics
                            ),
                            monitoring_metrics_by_platform=(
                                last_training
                                .monitoring_metrics_by_platform
                            ),
                            telemetry=last_training.telemetry_dict(
                                agents=self._agents
                            ),
                        )
                        if metric_artifacts is not None:
                            metric_artifacts.record_training_episode(
                                episode=self._completed_training_episodes,
                                metrics_by_platform=(
                                    last_training
                                    .monitoring_metrics_by_platform
                                ),
                            )

                        if (
                            self._completed_training_episodes
                            % (
                                self._config.training
                                .evaluation_interval_episodes
                            )
                            == 0
                        ):
                            checkpoint = deepcopy(self.checkpoint_state())
                            evaluation_rows: list[Mapping[str, Any]] = []
                            for seed_index in (
                                self._config.training.evaluation_seed_indices
                            ):
                                evaluation_seed = self._config.derive_seed(
                                    SeedDomain.EVALUATION,
                                    stream_index=seed_index,
                                )
                                if self._validation_runner is None:
                                    result = self.run_episode(
                                        seed=evaluation_seed,
                                        explore=False,
                                        learning=False,
                                    )
                                else:
                                    result = self._validation_runner(
                                        checkpoint,
                                        evaluation_seed,
                                    )
                                if (
                                    type(result) is not EpisodeTrainingResult
                                    or result.learning
                                ):
                                    raise TypeError(
                                        "validation runner must return "
                                        "a non-learning episode result"
                                    )
                                economic_profit = fsum(
                                    result.platform_profit_totals.values()
                                )
                                evaluation_rows.append(
                                    {
                                        "seed_index": seed_index,
                                        "seed": evaluation_seed,
                                        "economic_profit": economic_profit,
                                    }
                                )
                                last_evaluation = result
                            evaluation_episodes_run += len(evaluation_rows)
                            values = tuple(
                                float(row["economic_profit"])
                                for row in evaluation_rows
                            )
                            mean = fsum(values) / len(values)
                            std = (
                                0.0
                                if len(values) == 1
                                else (
                                    fsum((value - mean) ** 2 for value in values)
                                    / len(values)
                                )
                                ** 0.5
                            )
                            last_evaluation_panel = {
                                "panel_id": self._config.training.evaluation_panel_id,
                                "rows": evaluation_rows,
                                "economic_profit_mean": mean,
                                "economic_profit_std": std,
                            }
                            if (
                                self._completed_training_episodes
                                % self._config.training.checkpoint_interval_episodes
                                == 0
                            ):
                                selection_candidates.append(
                                    {
                                        "checkpoint_episode": (
                                            self._completed_training_episodes
                                        ),
                                        "checkpoint_path": str(
                                            checkpoint_root
                                            / "trainer-episode-"
                                            f"{self._completed_training_episodes:06d}.pt"
                                        ),
                                        "economic_profit_mean": mean,
                                    }
                                )
                            event_log.emit(
                                "evaluation_completed",
                                after_episode=(
                                    self._completed_training_episodes
                                ),
                                episode_id=(
                                    last_evaluation.episode_id
                                ),
                                **last_evaluation.profit_report_dict(),
                                cooperation_metrics=dict(
                                    last_evaluation.cooperation_metrics
                                ),
                                monitoring_metrics=(
                                    last_evaluation
                                    .monitoring_metrics_dict()
                                ),
                                evaluation_panel=last_evaluation_panel,
                            )
                            for step_index, step_metrics in enumerate(
                                last_evaluation.evaluation_step_metrics
                            ):
                                event_log.emit(
                                    "evaluation_step_completed",
                                    after_episode=(
                                        self._completed_training_episodes
                                    ),
                                    step=step_index,
                                    monitoring_metrics={
                                        platform_id: values.to_dict()
                                        for platform_id, values
                                        in step_metrics.items()
                                    },
                                )
                            tensorboard.log_evaluation_episode(
                                after_episode=(
                                    self
                                    ._completed_training_episodes
                                ),
                                platform_profit_totals=(
                                    last_evaluation
                                    .platform_profit_totals
                                ),
                                platform_profit_breakdowns=(
                                    last_evaluation
                                    .platform_profit_breakdowns
                                ),
                                decision_outcome_score_totals=(
                                    last_evaluation.decision_outcome_score_totals
                                ),
                                cooperation_metrics=(
                                    last_evaluation.cooperation_metrics
                                ),
                                monitoring_metrics_by_platform=(
                                    last_evaluation
                                    .monitoring_metrics_by_platform
                                ),
                            )
                            tensorboard.log_evaluation_steps(
                                after_episode=(
                                    self._completed_training_episodes
                                ),
                                steps=(
                                    last_evaluation
                                    .evaluation_step_metrics
                                ),
                            )
                            if metric_artifacts is not None:
                                metric_artifacts.record_evaluation_episode(
                                    after_episode=(
                                        self._completed_training_episodes
                                    ),
                                    steps=(
                                        last_evaluation
                                        .evaluation_step_metrics
                                    ),
                                    smoothing_window=(
                                        self._config.training
                                        .plot_smoothing_window
                                    ),
                                )
                                should_flush_plots = True

                        if (
                            self._completed_training_episodes
                            % (
                                self._config.training
                                .checkpoint_interval_episodes
                            )
                            == 0
                        ):
                            checkpoint_path = checkpoint_root / (
                                "trainer-episode-"
                                f"{self._completed_training_episodes:06d}.pt"
                            )
                            self.save_checkpoint(checkpoint_path)
                            checkpoint_paths.append(checkpoint_path)
                            event_log.emit(
                                "checkpoint_saved",
                                episode=(
                                    self._completed_training_episodes
                                ),
                                path=str(checkpoint_path),
                            )
                            should_flush_plots = True

                        if (
                            should_flush_plots
                            and metric_artifacts is not None
                        ):
                            metric_artifacts.flush_training(
                                smoothing_window=(
                                    self._config.training
                                    .plot_smoothing_window
                                )
                            )

                        progress.advance(
                            postfix={
                                "episode": (
                                    self._completed_training_episodes
                                ),
                                "fl_version": (
                                    last_training
                                    .final_federated_model_version
                                ),
                                "decision_outcome_score": round(
                                    fsum(
                                        last_training
                                        .decision_outcome_score_totals.values()
                                    ),
                                    4,
                                ),
                            }
                        )
                except Exception as error:
                    event_log.emit(
                        "training_failed",
                        completed_episodes=(
                            self._completed_training_episodes
                        ),
                        error_type=type(error).__name__,
                    )
                    raise
                run_profit_totals = {
                    platform_id: platform_profit_total(
                        run_profit_breakdowns[platform_id]
                    )
                    for platform_id in self._platform_ids
                }
                run_profit_report = _profit_report_payload(
                    platform_profit_totals=run_profit_totals,
                    platform_profit_breakdowns=run_profit_breakdowns,
                    decision_outcome_score_totals=run_decision_outcome_score_totals,
                )
                if last_training is not None:
                    run_profit_report[
                        "last_training_economic_reconciliation"
                    ] = last_training.profit_report_dict()[
                        "economic_reconciliation"
                    ]
                if last_evaluation_panel is not None:
                    run_profit_report["evaluation_panel"] = (
                        last_evaluation_panel
                    )
                if selection_candidates:
                    best = min(
                        selection_candidates,
                        key=lambda candidate: (
                            -float(candidate["economic_profit_mean"]),
                            int(candidate["checkpoint_episode"]),
                        ),
                    )
                    selection = {
                        "master_seed": self._config.master_seed,
                        "config_hash": self._config.snapshot_fingerprint(),
                        "panel_id": self._config.training.evaluation_panel_id,
                        "selection_metric": "economic_profit_mean",
                        "selection_value": best["economic_profit_mean"],
                        "tie_rule": "earliest_checkpoint_episode",
                        "best_checkpoint_path": best["checkpoint_path"],
                        "candidates": selection_candidates,
                    }
                    run_profit_report["model_selection"] = selection
                    selection_target = manifest_target.with_name(
                        "selection-manifest.json"
                    )
                    selection_target.parent.mkdir(parents=True, exist_ok=True)
                    selection_target.write_text(
                        json.dumps(
                            selection,
                            ensure_ascii=False,
                            sort_keys=True,
                            indent=2,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                if (
                    metric_artifacts is not None
                    and training_episodes_run > 0
                ):
                    metric_artifacts.flush_training(
                        smoothing_window=(
                            self._config.training
                            .plot_smoothing_window
                        )
                    )
                self.write_manifest(
                    manifest_target,
                    profit_report=run_profit_report,
                )
                event_log.emit(
                    "training_completed",
                    completed_episodes=(
                        self._completed_training_episodes
                    ),
                    manifest_path=str(manifest_target),
                    **run_profit_report,
                )
        run_profit_totals = {
            platform_id: platform_profit_total(
                run_profit_breakdowns[platform_id]
            )
            for platform_id in self._platform_ids
        }
        return TrainingRunResult(
            training_episodes_run=training_episodes_run,
            evaluation_episodes_run=evaluation_episodes_run,
            completed_training_episodes=(
                self._completed_training_episodes
            ),
            platform_profit_totals=run_profit_totals,
            platform_profit_breakdowns=run_profit_breakdowns,
            decision_outcome_score_totals=run_decision_outcome_score_totals,
            last_training_episode=last_training,
            last_evaluation_episode=last_evaluation,
            checkpoint_paths=tuple(checkpoint_paths),
            manifest_path=manifest_target,
        )

    def start_episode(
        self,
        *,
        seed: int | None = None,
        explore: bool,
        learning: bool,
    ) -> Mapping[str, PlatformObservation]:
        if self.episode_active or self._flta.episode_active:
            raise RuntimeError("a trainer episode is already active")
        if not isinstance(explore, bool) or not isinstance(learning, bool):
            raise ValueError("explore and learning must be bool")
        observations = self._environment.reset(seed)
        _validate_observation_barrier(
            observations,
            self._platform_ids,
        )
        frame = next(iter(observations.values())).frame
        self._flta.begin_episode(
            environment_id=frame.environment_id,
            episode_id=frame.episode_id,
            explore=explore,
        )
        self._active_episode_id = frame.episode_id
        self._active_learning = learning
        for agent in self._agents.values():
            reset_diagnostics = getattr(
                agent,
                "reset_wait_prior_diagnostics",
                None,
            )
            if callable(reset_diagnostics):
                reset_diagnostics()
        self._active_histories = (
            self._histories
            if learning
            else {
                platform_id: ledger.fork()
                for platform_id, ledger in self._histories.items()
            }
        )
        self._pending_release_evidence = {
            platform_id: {} for platform_id in self._platform_ids
        }
        self._pending_ddqn_batches = {
            platform_id: _PendingDDQNCohorts()
            for platform_id in self._platform_ids
        }
        self._episode_step_count = 0
        self._episode_start_clock_advances = (
            self._environment.clock_advance_count
        )
        self._episode_decision_outcome_score_totals = {
            platform_id: 0.0
            for platform_id in self._platform_ids
        }
        self._episode_action_counts = {
            platform_id: {action.name: 0 for action in ParcelAction}
            for platform_id in self._platform_ids
        }
        self._episode_finalized_empty_frame_counts = {
            platform_id: 0 for platform_id in self._platform_ids
        }
        self._episode_ddqn_update_stats = {
            platform_id: None for platform_id in self._platform_ids
        }
        self._episode_finalized_own_action_credit_totals = {
            platform_id: 0.0
            for platform_id in self._platform_ids
        }
        self._episode_finalized_raw_action_penalty_totals = {
            platform_id: 0.0
            for platform_id in self._platform_ids
        }
        self._episode_finalized_normalized_replay_reward_totals = {
            platform_id: 0.0
            for platform_id in self._platform_ids
        }
        self._episode_monitoring_metrics = {
            platform_id: PlatformMetricValues.zero()
            for platform_id in self._platform_ids
        }
        self._episode_non_action_platform_profit = {
            platform_id: 0.0
            for platform_id in self._platform_ids
        }
        self._evaluation_step_metrics = []
        self._episode_profit_breakdowns = _zero_profit_breakdowns(
            self._platform_ids
        )
        return observations

    def step(self) -> TrainingStepResult:
        """Run one physical step and optionally measure its wall time."""

        with self._profiler.measure("trainer_step"):
            return self._step_impl()

    def _step_impl(self) -> TrainingStepResult:
        """Collect all actions, settle once, then enqueue and optimize."""

        self._profiler.count("trainer_steps")
        episode_id = self._require_active_episode()
        histories = self._require_active_histories()
        observations = self._environment.observe()
        frame = _validate_observation_barrier(
            observations,
            self._platform_ids,
        )
        world_revision_before = self._environment.world_revision
        builds = self._build_contexts(
            observations=observations,
            release_histories={
                platform_id: histories[platform_id].snapshot()
                for platform_id in self._platform_ids
            },
        )
        self._validate_context_barrier(builds, frame)
        action_batches = self._run_platform_tasks(
            lambda platform_id: self._flta.policy_for(
                platform_id
            ).decide(builds[platform_id].context)
        )
        self._validate_action_barrier(
            action_batches=action_batches,
            observations=observations,
            frame=frame,
        )
        if self._environment.world_revision != world_revision_before:
            raise RuntimeError(
                "action collection mutated the environment world"
            )
        current_states = {
            platform_id: {
                decision.parcel_id: self._flta.policy_for(
                    platform_id
                ).encoded_state_for(
                    decision_frame_id=frame.decision_frame_id,
                    parcel_id=decision.parcel_id,
                )
                for decision in action_batches[
                    platform_id
                ].decisions
            }
            for platform_id in self._platform_ids
        }
        release_evidence = self._release_evidence(
            builds=builds,
            observations=observations,
            action_batches=action_batches,
        )
        pending_release_evidence = self._require_pending_release_evidence()
        next_pending_release_evidence = {
            platform_id: dict(pending_release_evidence[platform_id])
            for platform_id in self._platform_ids
        }
        completed_replay_batches = self._resolve_pending_ddqn_batches(
            current_states=current_states,
            action_batches=action_batches,
        )
        for platform_id in self._platform_ids:
            for evidence in release_evidence[platform_id]:
                if evidence.parcel_id in next_pending_release_evidence[
                    platform_id
                ]:
                    raise ValueError("RELEASE evidence is already pending")
                next_pending_release_evidence[platform_id][
                    evidence.parcel_id
                ] = evidence

        joint_result = self._environment.step(action_batches)
        if joint_result.frame != frame:
            raise RuntimeError(
                "environment settled a different decision frame"
            )
        if self._environment.clock_advance_count != (
            self._episode_start_clock_advances
            + self._episode_step_count
            + 1
        ):
            raise RuntimeError(
                "one trainer step must advance the global clock once"
            )

        resolved_evidence: dict[
            str,
            tuple[ReleaseDecisionEvidence, ...],
        ] = {}
        for platform_id in self._platform_ids:
            resolutions = joint_result.platform_results[
                platform_id
            ].release_resolutions
            resolution_ids = tuple(resolution.parcel_id for resolution in resolutions)
            if len(set(resolution_ids)) != len(resolution_ids):
                raise ValueError("environment emitted duplicate RELEASE resolution")
            try:
                resolved_evidence[platform_id] = tuple(
                    next_pending_release_evidence[platform_id][parcel_id]
                    for parcel_id in resolution_ids
                )
            except KeyError as error:
                raise ValueError(
                    "RELEASE resolution has no behavior evidence"
                ) from error

        previews = {
            platform_id: histories[platform_id].preview(
                release_evidence=resolved_evidence[platform_id],
                release_resolutions=joint_result.platform_results[
                    platform_id
                ].release_resolutions,
                origin_assignment_receipts=(
                    joint_result.platform_results[
                        platform_id
                    ].origin_assignment_receipts
                ),
                next_time_s=(
                    joint_result.platform_results[
                        platform_id
                    ].next_observation.frame.current_time_s
                ),
            )
            for platform_id in self._platform_ids
        }
        _validate_observation_barrier(
            {
                platform_id: joint_result.platform_results[
                    platform_id
                ].next_observation
                for platform_id in self._platform_ids
            },
            self._platform_ids,
        )
        replay_batches = self._advance_ddqn_batches(
            action_batches=action_batches,
            current_states=current_states,
            joint_result=joint_result,
            completed=completed_replay_batches,
        )
        samples = self._preview_cross_samples(
            release_evidence=resolved_evidence,
            previews=previews,
        )
        for platform_id in self._platform_ids:
            for replay_batch in replay_batches[platform_id]:
                self._agents[platform_id].validate_replay_batch(
                    replay_batch
                )

        for platform_id in self._platform_ids:
            histories[platform_id].commit(previews[platform_id])
            for evidence in resolved_evidence[platform_id]:
                del next_pending_release_evidence[platform_id][
                    evidence.parcel_id
                ]
        self._pending_release_evidence = next_pending_release_evidence
        update_stats: dict[str, DDQNUpdateStats | None] = {
            platform_id: None for platform_id in self._platform_ids
        }
        if self._active_learning:
            for platform_id in self._platform_ids:
                self._agents[platform_id].remember_batches(
                    replay_batches[platform_id]
                )
            for platform_id in self._platform_ids:
                self._cross_samples[platform_id].extend(
                    samples[platform_id]
                )
            def optimize_platform(
                platform_id: str,
            ) -> DDQNUpdateStats | None:
                return self._agents[platform_id].optimize()

            optimized = self._run_platform_tasks(optimize_platform)
            for platform_id in self._platform_ids:
                update_stats[platform_id] = optimized[platform_id]
                if update_stats[platform_id] is not None:
                    self._episode_ddqn_update_stats[platform_id] = (
                        update_stats[platform_id]
                    )
            self._global_training_steps += 1

        monitoring_metrics: dict[str, PlatformMetricValues] = {}
        for platform_id in self._platform_ids:
            platform_result = joint_result.platform_results[platform_id]
            step_decision_outcome_score = fsum(
                (
                    *(
                        outcome.reward_amount
                        for outcome in platform_result.decision_outcomes
                    ),
                    *(
                        adjustment.reward_adjustment_amount
                        for adjustment in platform_result.boundary_adjustments
                    ),
                    *(
                        resolution.reward_amount
                        for resolution in platform_result.release_resolutions
                    ),
                )
            )
            self._episode_decision_outcome_score_totals[platform_id] = fsum(
                (
                    self._episode_decision_outcome_score_totals[platform_id],
                    step_decision_outcome_score,
                )
            )
            ledger_delta = joint_result.platform_results[
                platform_id
            ].ledger_delta
            step_breakdown = platform_profit_breakdown(ledger_delta)
            decisions = action_batches[platform_id].decisions
            step_metrics = PlatformMetricValues(
                decision_outcome_score=step_decision_outcome_score,
                platform_profit=platform_profit_total(step_breakdown),
                decision_count=len(decisions),
                release_count=sum(
                    decision.action is ParcelAction.RELEASE
                    for decision in decisions
                ),
                local_utility_amount=(
                    step_breakdown.local_utility_amount
                ),
                origin_cross_utility_amount=(
                    step_breakdown.origin_cross_utility_amount
                ),
                serving_cross_utility_amount=(
                    step_breakdown.serving_cross_utility_amount
                ),
                dropoff_operational_utility_amount=(
                    step_breakdown.dropoff_operational_utility_amount
                ),
            )
            monitoring_metrics[platform_id] = step_metrics
            self._episode_monitoring_metrics[platform_id] = (
                self._episode_monitoring_metrics[platform_id]
                + step_metrics
            )
            for decision in decisions:
                self._episode_action_counts[platform_id][
                    decision.action.name
                ] += 1
            self._episode_profit_breakdowns[platform_id] = (
                add_platform_profit_breakdowns(
                    self._episode_profit_breakdowns[platform_id],
                    step_breakdown,
                )
            )
        self._episode_step_count += 1
        if (
            joint_result.done
            and joint_result.platform_results[
                self._platform_ids[0]
            ].next_observation.frame.episode_id
            != episode_id
        ):
            raise RuntimeError(
                "terminal next observation changed episode identity"
            )
        step_result = TrainingStepResult(
            joint_result=joint_result,
            action_batches=action_batches,
            replay_batches_by_platform=replay_batches,
            update_stats_by_platform=update_stats,
            monitoring_metrics_by_platform=monitoring_metrics,
        )
        for batch in step_result.action_batches.values():
            for decision in batch.decisions:
                self._audit_action_counts[
                    decision.action.name
                ] += 1
        for platform_result in (
            step_result.joint_result.platform_results.values()
        ):
            for outcome in platform_result.decision_outcomes:
                self._audit_outcome_counts[
                    outcome.outcome_code.value
                ] += 1
            for resolution in platform_result.release_resolutions:
                self._audit_outcome_counts[
                    resolution.outcome_code.value
                ] += 1
        self._audit_joint_step_count += 1
        self._audit_clock_advance_count += 1
        if not self._active_learning:
            self._evaluation_step_metrics.append(
                step_result.monitoring_metrics_by_platform
            )
        return step_result

    def run_episode(
        self,
        *,
        seed: int | None = None,
        explore: bool = True,
        learning: bool = True,
    ) -> EpisodeTrainingResult:
        self.start_episode(
            seed=seed,
            explore=explore,
            learning=learning,
        )
        while not self._environment.done:
            if (
                self._config.training.max_steps_per_episode
                is not None
                and self._episode_step_count
                >= self._config.training.max_steps_per_episode
            ):
                raise RuntimeError(
                    "max_steps_per_episode reached before terminal"
                )
            self.step()
        return self.finish_episode()

    def finish_episode(self) -> EpisodeTrainingResult:
        episode_id = self._require_active_episode()
        if not self._environment.done:
            raise RuntimeError(
                "cannot finish a nonterminal environment episode"
            )
        pending_evidence = self._require_pending_release_evidence()
        pending_ddqn = self._require_pending_ddqn_batches()
        if (
            any(
                pending_evidence[platform_id]
                for platform_id in self._platform_ids
            )
            or any(
                pending_ddqn[platform_id].cohorts
                or pending_ddqn[platform_id].open_tail is not None
                or pending_ddqn[platform_id].pending_wait_by_parcel_id
                or pending_ddqn[platform_id].wait_streak_by_parcel_id
                or pending_ddqn[platform_id].release_items_by_parcel_id
                or pending_ddqn[
                    platform_id
                ].attributed_release_assignment_ids_by_parcel
                for platform_id in self._platform_ids
            )
        ):
            raise RuntimeError("terminal episode retained an unresolved decision")
        learning = self._active_learning
        behavior_lock = self._flta.behavior_lock
        self._flta.end_episode(episode_id=episode_id)
        self._active_episode_id = None
        self._active_histories = None
        self._pending_release_evidence = None
        self._pending_ddqn_batches = None
        self._active_learning = False
        federation_result: FederationRoundResult | None = None
        if learning:
            self._completed_training_episodes += 1
            if (
                self._config.flta_mode.federation_enabled
                and self._completed_training_episodes
                % self._config.federated.round_interval_episodes
                == 0
            ):
                federation_result = self.run_federation_round()
        platform_profit_totals = {
            platform_id: platform_profit_total(
                self._episode_profit_breakdowns[platform_id]
            )
            for platform_id in self._platform_ids
        }
        reconciliation_errors = {
            platform_id: platform_profit_totals[platform_id] - fsum(
                (
                    self._episode_non_action_platform_profit[
                        platform_id
                    ],
                    self._episode_finalized_own_action_credit_totals[
                        platform_id
                    ],
                )
            )
            for platform_id in self._platform_ids
        }
        for platform_id in self._platform_ids:
            if not isclose(
                fsum(
                    (
                        self._episode_finalized_own_action_credit_totals[
                            platform_id
                        ],
                        self._episode_finalized_raw_action_penalty_totals[
                            platform_id
                        ],
                    )
                ),
                self._config.reward.normalization_scale
                * self._episode_finalized_normalized_replay_reward_totals[
                    platform_id
                ],
                rel_tol=1e-12,
                abs_tol=1e-9,
            ):
                raise RuntimeError(
                    "normalized replay reward differs from economics plus "
                    "decision penalties"
                )
        result = EpisodeTrainingResult(
            episode_id=episode_id,
            learning=learning,
            global_step_count=self._episode_step_count,
            clock_advance_count=(
                self._environment.clock_advance_count
                - self._episode_start_clock_advances
            ),
            platform_profit_totals=platform_profit_totals,
            platform_profit_breakdowns=(
                self._episode_profit_breakdowns
            ),
            decision_outcome_score_totals=(
                self._episode_decision_outcome_score_totals
            ),
            monitoring_metrics_by_platform=(
                self._episode_monitoring_metrics
            ),
            final_federated_round_id=(
                (
                    self._federated_server.current_round_id
                    if self._federated_server is not None
                    else 0
                )
                if federation_result is not None
                else behavior_lock.federated_round_id
            ),
            final_federated_model_version=(
                (
                    self._federated_server.model_version
                    if self._federated_server is not None
                    else 0
                )
                if federation_result is not None
                else behavior_lock.federated_model_version
            ),
            federation_result=federation_result,
            non_action_platform_profit_totals=(
                self._episode_non_action_platform_profit
            ),
            finalized_own_action_credit_totals=(
                self._episode_finalized_own_action_credit_totals
            ),
            finalized_normalized_replay_reward_totals=(
                self._episode_finalized_normalized_replay_reward_totals
            ),
            economic_reconciliation_errors=reconciliation_errors,
            action_counts_by_platform=self._episode_action_counts,
            finalized_empty_frame_counts=(
                self._episode_finalized_empty_frame_counts
            ),
            ddqn_update_stats_by_platform=(
                self._episode_ddqn_update_stats
            ),
            evaluation_step_metrics=tuple(
                self._evaluation_step_metrics
            ),
            cooperation_metrics=_cooperation_metrics(
                self._environment
            ),
        )
        metrics = self._environment.metrics
        if frozenset(metrics.ledger_totals_by_platform) != frozenset(
            self._platform_ids
        ):
            raise RuntimeError(
                "environment profit metrics omit a platform"
            )
        for platform_id in self._platform_ids:
            metric_breakdown = metrics.platform_profit_breakdowns[
                platform_id
            ]
            if (
                metric_breakdown
                != result.platform_profit_breakdowns[platform_id]
                or not isclose(
                    metrics.ledger_totals_by_platform[platform_id],
                    result.platform_profit_totals[platform_id],
                    rel_tol=1e-12,
                    abs_tol=1e-9,
                )
            ):
                raise RuntimeError(
                    "trainer profit report differs from environment ledger"
                )
        self._audit_episode_count += 1
        for name, value in (
            ("pickup_collected", metrics.pickup_collected_count),
            ("pickup_unloaded", metrics.pickup_unloaded_count),
            ("dropoff_delivered", metrics.dropoff_delivered_count),
            (
                "station_return_started",
                metrics.station_return_started_count,
            ),
            ("expired_pickup", metrics.expired_pickup_count),
            ("local_assignment", metrics.local_assignment_count),
            ("cross_assignment", metrics.cross_assignment_count),
        ):
            self._audit_lifecycle_counts[name] += value
        return result

    def run_federation_round(self) -> FederationRoundResult:
        """Run one synchronous round without advancing environment time."""

        scope = (
            nullcontext()
            if self._stage_reporter is None
            else self._stage_reporter.stage(
                "federation_round",
                after_episode=self._completed_training_episodes,
            )
        )
        with scope:
            return self._run_federation_round()

    def _run_federation_round(self) -> FederationRoundResult:
        if self.episode_active or self._flta.episode_active:
            raise RuntimeError(
                "federation is only allowed between episodes"
            )
        server = self._federated_server
        if server is None or not self._config.flta_mode.federation_enabled:
            raise RuntimeError("federation is disabled")
        clock_before = self._environment.clock_advance_count
        spec = server.begin_round()
        if spec is None:
            raise RuntimeError("enabled server did not begin a round")
        self._audit_federation_attempt_count += 1
        sample_snapshots = {
            platform_id: tuple(self._cross_samples[platform_id])
            for platform_id in self._platform_ids
        }
        local_stats: dict[
            str,
            LocalCrossValueTrainingStats,
        ] = {}
        try:
            for platform_id in self._platform_ids:
                self._federated_clients[
                    platform_id
                ].prepare_round(spec)
            trained = self._run_platform_tasks(
                lambda platform_id: self._federated_clients[
                    platform_id
                ].train_local(sample_snapshots[platform_id])
            )
            local_stats = {
                platform_id: trained[platform_id]
                for platform_id in self._platform_ids
            }
            readiness = tuple(
                self._federated_clients[
                    platform_id
                ].declare_readiness()
                for platform_id in self._platform_ids
            )
            sample_counts = {
                item.platform_id: item.sample_count
                for item in readiness
            }
            total_samples = sum(sample_counts.values())
            nonzero_contributors = sum(
                count > 0 for count in sample_counts.values()
            )
            if (
                self._config.federated.secure_aggregation_enabled
                and total_samples > 0
                and nonzero_contributors
                < self._config.federated.secure_min_contributors
            ):
                server.abort_round(spec)
                for platform_id in self._platform_ids:
                    self._federated_clients[
                        platform_id
                    ].abort_round(spec)
                if self._environment.clock_advance_count != clock_before:
                    raise RuntimeError(
                        "aborted federation advanced the environment clock"
                    )
                return FederationRoundResult(
                    round_id=spec.round_id,
                    committed=False,
                    reason="insufficient_contributors",
                    sample_counts=sample_counts,
                    local_training_stats=local_stats,
                    fusion_stats={},
                    model_version=server.model_version,
                )
            authorization = (
                server.authorize_upload(readiness)
                if self._config.federated.secure_aggregation_enabled
                else None
            )
            updates = tuple(
                self._federated_clients[
                    platform_id
                ].build_update(authorization)
                for platform_id in self._platform_ids
            )
            broadcast = server.aggregate(updates)
            fusion_stats = {
                platform_id: self._federated_clients[
                    platform_id
                ].accept_broadcast(broadcast)
                for platform_id in self._platform_ids
            }
        except Exception:
            self._abort_federation_attempt(spec)
            raise
        if self._environment.clock_advance_count != clock_before:
            raise RuntimeError(
                "federation advanced the environment clock"
            )
        for platform_id in self._platform_ids:
            self._cross_samples[platform_id].clear()
        self._audit_federation_commit_count += 1
        return FederationRoundResult(
            round_id=spec.round_id,
            committed=True,
            reason="committed",
            sample_counts=sample_counts,
            local_training_stats=local_stats,
            fusion_stats=fusion_stats,
            model_version=broadcast.model_version,
        )

    def manifest(
        self,
        *,
        profit_report: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        """Return JSON-safe configuration, seed, and model audit metadata."""

        seed_audit = {
            f"{domain.value}:{platform_id or 'GLOBAL'}": (
                self._config.derive_seed(domain, platform_id)
            )
            for domain in SeedDomain
            for platform_id in (None, *self._platform_ids)
        }
        resolved_config_fingerprint = (
            self._config.snapshot_fingerprint()
        )
        payload: dict[str, Any] = {
            "schema_version": TRAINER_MANIFEST_SCHEMA_VERSION,
            "config_fingerprint": resolved_config_fingerprint,
            "resolved_config_fingerprint": resolved_config_fingerprint,
            "config_resolution": (
                self._config_resolution.to_manifest_dict()
            ),
            "data_splits": _thaw_json_value(
                self._data_splits_manifest
            ),
            "behavior_versions": behavior_versions(),
            "source_control": source_control_provenance(),
            "checkpoint_config_fingerprint": (
                self._config.checkpoint_fingerprint()
            ),
            "config": self._config.to_snapshot_dict(),
            "platform_ids": list(self._platform_ids),
            "seed_audit": dict(sorted(seed_audit.items())),
            "completed_training_episodes": (
                self._completed_training_episodes
            ),
            "global_training_steps": self._global_training_steps,
            "federated_round_id": (
                self._federated_server.current_round_id
                if self._federated_server is not None
                else 0
            ),
            "federated_model_version": (
                self._federated_server.model_version
                if self._federated_server is not None
                else 0
            ),
            "process_audit": self.audit_snapshot.to_dict(),
        }
        if profit_report is not None:
            payload["execution"] = json.loads(
                json.dumps(
                    dict(profit_report),
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        payload["manifest_fingerprint"] = sha256(
            serialized.encode("utf-8")
        ).hexdigest()
        return MappingProxyType(payload)

    def write_manifest(
        self,
        path: Path,
        *,
        profit_report: Mapping[str, Any] | None = None,
    ) -> Path:
        """Atomically write the current reproducibility manifest."""

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(
            dict(self.manifest(profit_report=profit_report)),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
        temporary: Path | None = None
        try:
            with NamedTemporaryFile(
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                mode="w",
                encoding="utf-8",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                stream.write(serialized)
                stream.write("\n")
            temporary.replace(target)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
        return target

    def checkpoint_state(self) -> TrainerCheckpoint:
        """Capture state only at a fully quiescent episode boundary."""

        if self.episode_active or self._flta.episode_active:
            raise RuntimeError(
                "trainer checkpoint requires an episode boundary"
            )
        server_checkpoint = (
            None
            if self._federated_server is None
            else self._federated_server.quiescent_checkpoint_state()
        )
        client_checkpoints = (
            {}
            if self._federated_server is None
            else {
                platform_id: self._federated_clients[
                    platform_id
                ].quiescent_checkpoint_state()
                for platform_id in self._platform_ids
            }
        )
        return TrainerCheckpoint(
            schema_version=_TRAINER_CHECKPOINT_SCHEMA_VERSION,
            config_fingerprint=(
                self._config.checkpoint_fingerprint()
            ),
            completed_training_episodes=(
                self._completed_training_episodes
            ),
            global_training_steps=self._global_training_steps,
            environment=(
                self._environment.quiescent_checkpoint_state()
            ),
            ddqn_states_by_platform={
                platform_id: self._agents[
                    platform_id
                ].checkpoint_state()
                for platform_id in self._platform_ids
            },
            release_histories_by_platform={
                platform_id: self._histories[
                    platform_id
                ].checkpoint_state()
                for platform_id in self._platform_ids
            },
            cross_samples_by_platform={
                platform_id: tuple(
                    self._cross_samples[platform_id]
                )
                for platform_id in self._platform_ids
            },
            federated_server=server_checkpoint,
            federated_clients_by_platform=client_checkpoints,
            mechanism_lineage=MECHANISM_LINEAGE,
        )

    def save_checkpoint(self, path: Path) -> None:
        target = Path(path)
        scope = (
            nullcontext()
            if self._stage_reporter is None
            else self._stage_reporter.stage(
                "checkpoint_save",
                path=str(target),
            )
        )
        with scope:
            checkpoint = self.checkpoint_state()
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary: Path | None = None
            try:
                with NamedTemporaryFile(
                    dir=target.parent,
                    prefix=f".{target.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as stream:
                    temporary = Path(stream.name)
                torch.save(checkpoint, temporary)
                temporary.replace(target)
            finally:
                if (
                    temporary is not None
                    and temporary.exists()
                ):
                    temporary.unlink()

    def load_checkpoint_state(
        self,
        checkpoint: TrainerCheckpoint,
        *,
        federation_already_resumed: bool = False,
    ) -> None:
        """Restore trainer-local state into fresh runtime components."""

        if type(checkpoint) is not TrainerCheckpoint:
            raise TypeError("checkpoint must be TrainerCheckpoint")
        _validate_trainer_checkpoint_schema(
            checkpoint.schema_version
        )
        _validate_trainer_checkpoint_lineage(
            getattr(checkpoint, "mechanism_lineage", None)
        )
        if self.episode_active or self._flta.episode_active:
            raise RuntimeError(
                "cannot load a checkpoint during an episode"
            )
        if checkpoint.config_fingerprint not in (
            self._config.checkpoint_compatible_fingerprints()
        ):
            raise ValueError("trainer checkpoint config differs")
        if frozenset(
            checkpoint.ddqn_states_by_platform
        ) != frozenset(self._platform_ids):
            raise ValueError(
                "trainer checkpoint participant set differs"
            )
        for platform_id in self._platform_ids:
            self._agents[platform_id].validate_checkpoint_state(
                checkpoint.ddqn_states_by_platform[platform_id]
            )
        if self._config.flta_mode.federation_enabled:
            if (
                not federation_already_resumed
                or checkpoint.federated_server is None
            ):
                raise ValueError(
                    "federated checkpoint requires fresh resumed components"
                )
            assert self._federated_server is not None
            server_snapshot = self._federated_server.snapshot()
            saved_clients = (
                checkpoint.federated_clients_by_platform
            )
            if (
                server_snapshot.round_id
                != checkpoint.federated_server.current_round_id
                or server_snapshot.model_version
                != checkpoint.federated_server.model_version
                or not _tensor_mappings_equal(
                    server_snapshot.shared_state,
                    checkpoint.federated_server.global_shared_state,
                )
                or server_snapshot.round_authorization_public_key
                in {
                    client.retired_round_authorization_public_key
                    for client in saved_clients.values()
                }
            ):
                raise ValueError(
                    "federation components were not safely resumed"
                )
            for platform_id in self._platform_ids:
                current = self._federated_clients[
                    platform_id
                ].quiescent_checkpoint_state()
                saved = saved_clients[platform_id]
                if (
                    current.active_round_id != saved.active_round_id
                    or current.active_model_version
                    != saved.active_model_version
                    or current.pending_round_id != saved.pending_round_id
                    or current.pending_model_version
                    != saved.pending_model_version
                    or current.global_round_id != saved.global_round_id
                    or current.global_model_version
                    != saved.global_model_version
                    or current.retired_round_authorization_public_key
                    != server_snapshot.round_authorization_public_key
                    or not _tensor_mappings_equal(
                        current.behavior_network_state,
                        saved.behavior_network_state,
                    )
                    or not _optional_tensor_mappings_equal(
                        current.pending_network_state,
                        saved.pending_network_state,
                    )
                    or not _nested_values_equal(
                        current.optimizer_state,
                        saved.optimizer_state,
                    )
                ):
                    raise ValueError(
                        "federated client checkpoint was not restored exactly"
                    )
        elif checkpoint.federated_server is not None:
            raise ValueError(
                "no-FL trainer cannot load federated state"
            )
        self._environment.load_quiescent_checkpoint_state(
            checkpoint.environment
        )
        for platform_id in self._platform_ids:
            self._agents[platform_id].load_checkpoint_state(
                checkpoint.ddqn_states_by_platform[platform_id]
            )
        self._histories = {
            platform_id: OwnReleaseHistoryLedger.from_checkpoint(
                checkpoint.release_histories_by_platform[
                    platform_id
                ]
            )
            for platform_id in self._platform_ids
        }
        self._cross_samples = {
            platform_id: deque(
                checkpoint.cross_samples_by_platform[platform_id]
            )
            for platform_id in self._platform_ids
        }
        self._completed_training_episodes = (
            checkpoint.completed_training_episodes
        )
        self._global_training_steps = (
            checkpoint.global_training_steps
        )

    @staticmethod
    def load_checkpoint_file(path: Path) -> TrainerCheckpoint:
        checkpoint = torch.load(
            Path(path),
            map_location="cpu",
            weights_only=False,
        )
        if type(checkpoint) is not TrainerCheckpoint:
            raise TypeError(
                "file does not contain a TrainerCheckpoint"
            )
        _validate_trainer_checkpoint_schema(
            checkpoint.schema_version
        )
        _validate_trainer_checkpoint_lineage(
            getattr(checkpoint, "mechanism_lineage", None)
        )
        return checkpoint

    @staticmethod
    def resume_federation_components(
        *,
        config: ExperimentConfig,
        checkpoint: TrainerCheckpoint,
        pairwise_key_providers: Mapping[str, Any] | None = None,
        device: str | torch.device = "cpu",
    ) -> tuple[FederatedServer, Mapping[str, FederatedClient]]:
        """Create a fresh security epoch around checkpointed numerics."""

        if checkpoint.federated_server is None:
            raise ValueError(
                "trainer checkpoint has no federation state"
            )
        providers = pairwise_key_providers or {}
        expected_provider_ids = (
            frozenset(config.platform_ids)
            if config.federated.secure_aggregation_enabled
            else frozenset()
        )
        if frozenset(providers) != expected_provider_ids:
            raise ValueError(
                "pairwise provider participant set differs"
            )
        server = FederatedServer.resume_from_quiescent_checkpoint(
            config=config.federated,
            initialization_seed=config.derive_seed(
                SeedDomain.FEDERATED_INIT
            ),
            checkpoint=checkpoint.federated_server,
        )
        initial = server.snapshot()
        clients = {
            platform_id: FederatedClient.resume_from_quiescent_checkpoint(
                config=config.federated,
                initial_broadcast=initial,
                initialization_seed=config.derive_seed(
                    SeedDomain.FEDERATED_INIT,
                    platform_id,
                ),
                checkpoint=(
                    checkpoint.federated_clients_by_platform[
                        platform_id
                    ]
                ),
                pairwise_key_provider=providers.get(platform_id),
                device=device,
            )
            for platform_id in config.platform_ids
        }
        return server, MappingProxyType(clients)

    def _validate_context_barrier(
        self,
        builds: Mapping[str, FLTAContextBuild],
        frame: DecisionFrameRef,
    ) -> None:
        if frozenset(builds) != frozenset(self._platform_ids):
            raise ValueError(
                "policy contexts do not cover every platform"
            )
        versions = {
            (
                build.context.federated_knowledge.federated_round_id,
                build.context.federated_knowledge.federated_model_version,
            )
            for build in builds.values()
        }
        lock = self._flta.behavior_lock
        if versions != {
            (
                lock.federated_round_id,
                lock.federated_model_version,
            )
        }:
            raise ValueError(
                "policy contexts mix federated behavior versions"
            )
        if any(
            build.context.raw_environment_observation.frame != frame
            for build in builds.values()
        ):
            raise ValueError(
                "policy contexts mix decision frames"
            )

    def _build_contexts(
        self,
        *,
        observations: Mapping[str, PlatformObservation],
        release_histories: Mapping[
            str,
            OwnReleaseHistorySnapshot,
        ],
    ) -> dict[str, FLTAContextBuild]:
        """Build platform-private contexts with deterministic result order."""
        if self._is_closed:
            raise RuntimeError("trainer is closed")
        if (
            tuple(observations) != self._platform_ids
            or tuple(release_histories) != self._platform_ids
        ):
            raise ValueError(
                "context inputs must follow canonical platform order"
            )
        return self._run_platform_tasks(
            lambda platform_id: self._flta.build_context_with_evidence(
                observation=observations[platform_id],
                own_release_history=release_histories[platform_id],
            )
        )

    def _run_platform_tasks(
        self,
        task: Callable[[str], Any],
    ) -> dict[str, Any]:
        """Run independent platform work and return canonical-order results."""
        if self._is_closed:
            raise RuntimeError("trainer is closed")
        executor = self._context_executor
        if executor is None:
            return {
                platform_id: task(platform_id)
                for platform_id in self._platform_ids
            }

        futures = {
            platform_id: executor.submit(task, platform_id)
            for platform_id in self._platform_ids
        }
        try:
            platform_by_future = {
                future: platform_id
                for platform_id, future in futures.items()
            }
            completed: dict[str, Any] = {}
            for future in as_completed(futures.values()):
                completed[platform_by_future[future]] = future.result()
            return {
                platform_id: completed[platform_id]
                for platform_id in self._platform_ids
            }
        except BaseException:
            for future in futures.values():
                future.cancel()
            raise

    def _validate_action_barrier(
        self,
        *,
        action_batches: Mapping[str, PlatformActionBatch],
        observations: Mapping[str, PlatformObservation],
        frame: DecisionFrameRef,
    ) -> None:
        if frozenset(action_batches) != frozenset(self._platform_ids):
            raise ValueError(
                "action barrier does not cover every platform"
            )
        for platform_id in self._platform_ids:
            batch = action_batches[platform_id]
            expected_ids = frozenset(
                pickup.parcel_id
                for pickup in observations[
                    platform_id
                ].waiting_pickups
            )
            actual_ids = tuple(
                decision.parcel_id
                for decision in batch.decisions
            )
            if (
                batch.platform_id != platform_id
                or batch.frame != frame
                or len(set(actual_ids)) != len(actual_ids)
                or frozenset(actual_ids) != expected_ids
            ):
                raise ValueError(
                    "platform action batch contradicts frozen observation"
                )

    def _release_evidence(
        self,
        *,
        builds: Mapping[str, FLTAContextBuild],
        observations: Mapping[str, PlatformObservation],
        action_batches: Mapping[str, PlatformActionBatch],
    ) -> Mapping[str, tuple[ReleaseDecisionEvidence, ...]]:
        evidence: dict[
            str,
            tuple[ReleaseDecisionEvidence, ...],
        ] = {}
        for platform_id in self._platform_ids:
            pickups = {
                pickup.parcel_id: pickup
                for pickup in observations[
                    platform_id
                ].waiting_pickups
            }
            authorized = (
                builds[
                    platform_id
                ].authorized_features_by_parcel_id
            )
            values: list[ReleaseDecisionEvidence] = []
            for decision in action_batches[
                platform_id
            ].decisions:
                if decision.action is not ParcelAction.RELEASE:
                    continue
                feature_record = authorized.get(decision.parcel_id)
                values.append(
                    ReleaseDecisionEvidence(
                        frame=action_batches[platform_id].frame,
                        platform_id=platform_id,
                        parcel_id=decision.parcel_id,
                        arrival_time_s=pickups[
                            decision.parcel_id
                        ].arrival_time_s,
                        authorized_features=(
                            feature_record.values
                            if feature_record is not None
                            else None
                        ),
                    )
                )
            evidence[platform_id] = tuple(values)
        return MappingProxyType(evidence)

    def _resolve_pending_ddqn_batches(
        self,
        *,
        current_states: Mapping[
            str,
            Mapping[str, EncodedDecisionState],
        ],
        action_batches: Mapping[str, PlatformActionBatch],
    ) -> Mapping[str, tuple[DDQNReplayBatch, ...]]:
        """Resolve WAIT and physical-tail successors from real behavior states.

        The current decision batch is the only authoritative successor-state
        source.  Re-encoding the complete frame here would rebuild the
        sequential route shadow a second time and could produce a state that
        was never presented to the behavior policy.
        """

        pending = self._require_pending_ddqn_batches()
        completed: dict[str, tuple[DDQNReplayBatch, ...]] = {}
        for platform_id in self._platform_ids:
            decisions = action_batches[platform_id].decisions
            cohorts = pending[platform_id]
            next_actions = {
                decision.parcel_id: decision.action
                for decision in decisions
            }
            for parcel_id, wait_batch in tuple(
                cohorts.pending_wait_by_parcel_id.items()
            ):
                next_state = current_states[platform_id].get(parcel_id)
                next_action = next_actions.get(parcel_id)
                wait_count = cohorts.wait_streak_by_parcel_id.get(
                    parcel_id,
                    1,
                )
                if next_action in {ParcelAction.LOCAL, ParcelAction.RELEASE}:
                    record_wait_outcome = getattr(
                        self._agents[platform_id],
                        "record_wait_outcome",
                        None,
                    )
                    if callable(record_wait_outcome):
                        record_wait_outcome(
                            action=next_action,
                            wait_count=wait_count,
                        )
                    del cohorts.wait_streak_by_parcel_id[parcel_id]
                elif next_state is None:
                    cohorts.wait_streak_by_parcel_id.pop(parcel_id, None)
                wait_batch.resolve_wait_successor(
                    parcel_id=parcel_id,
                    next_state=next_state,
                    done=next_state is None,
                )
                del cohorts.pending_wait_by_parcel_id[parcel_id]
            open_tail = cohorts.open_tail
            if open_tail is not None and decisions:
                first_parcel_id = decisions[0].parcel_id
                try:
                    next_state = current_states[platform_id][first_parcel_id]
                except KeyError as error:
                    raise ValueError(
                        "next nonempty batch has no first behavior state"
                    ) from error
                open_tail.resolve_tail(
                    next_state=next_state,
                    next_parcel_id=first_parcel_id,
                    done=False,
                )
                cohorts.open_tail = None
            completed[platform_id] = self._finalize_ready_ddqn_cohorts(
                platform_id=platform_id,
                cohorts=cohorts,
            )
        return MappingProxyType(completed)

    def _advance_ddqn_batches(
        self,
        *,
        action_batches: Mapping[str, PlatformActionBatch],
        current_states: Mapping[
            str,
            Mapping[str, EncodedDecisionState],
        ],
        joint_result: JointStepResult,
        completed: Mapping[str, tuple[DDQNReplayBatch, ...]],
    ) -> Mapping[str, tuple[DDQNReplayBatch, ...]]:
        """Resolve own-action credit and book non-action platform profit."""

        pending = self._require_pending_ddqn_batches()
        output: dict[str, tuple[DDQNReplayBatch, ...]] = {}
        for platform_id in self._platform_ids:
            built = list(completed[platform_id])
            decisions = action_batches[platform_id].decisions
            platform_result = joint_result.platform_results[platform_id]
            economic_delta = economic_profit_delta(
                platform_result.ledger_delta
            )
            economic_total = economic_delta.total
            cohorts = pending[platform_id]
            if decisions:
                if cohorts.open_tail is not None:
                    raise AssertionError(
                        "nonempty batch did not resolve its predecessor"
                    )
                states = current_states[platform_id]
                items = tuple(
                    DDQNDecisionItem(
                        parcel_id=decision.parcel_id,
                        state=states[decision.parcel_id],
                        action=decision.action,
                    )
                    for decision in decisions
                )
                outcomes_by_parcel = {
                    outcome.parcel_id: outcome
                    for outcome in platform_result.decision_outcomes
                    if outcome.parcel_id
                    in {decision.parcel_id for decision in decisions}
                }
                if len(outcomes_by_parcel) != len(decisions):
                    raise RuntimeError(
                        "every current DDQN item requires one decision outcome"
                    )
                adjustments_by_parcel = {
                    adjustment.parcel_id: adjustment
                    for adjustment in platform_result.boundary_adjustments
                    if adjustment.parcel_id
                    in {decision.parcel_id for decision in decisions}
                }
                raw_item_action_penalty_amounts: list[float] = []
                penalty_outcomes = {
                    DecisionOutcomeCode.WAIT_CONTINUES,
                    DecisionOutcomeCode.LOCAL_RESOURCE_CONFLICT,
                    DecisionOutcomeCode.RELEASE_EXPIRED,
                    DecisionOutcomeCode.TERMINAL_UNSERVED,
                }
                for decision in decisions:
                    outcome = outcomes_by_parcel[decision.parcel_id]
                    if outcome.action is not decision.action:
                        raise RuntimeError(
                            "decision outcome action contradicts DDQN item"
                        )
                    penalty_amount = 0.0
                    if outcome.outcome_code in penalty_outcomes:
                        penalty_amount = outcome.reward_amount
                    elif not isclose(
                        outcome.reward_amount,
                        0.0,
                        rel_tol=0.0,
                        abs_tol=1e-12,
                    ):
                        raise RuntimeError(
                            "economic outcome reward must use typed item attribution"
                        )
                    adjustment = adjustments_by_parcel.get(
                        decision.parcel_id
                    )
                    if adjustment is not None:
                        penalty_amount = fsum(
                            (
                                penalty_amount,
                                adjustment.reward_adjustment_amount,
                            )
                        )
                    raw_item_action_penalty_amounts.append(penalty_amount)
                first_state = items[0].state
                current = _PendingDDQNBatch(
                    platform_id=platform_id,
                    decision_frame_id=(
                        action_batches[platform_id].frame.decision_frame_id
                    ),
                    behavior_federated_round_id=(
                        first_state.behavior_federated_round_id
                    ),
                    behavior_federated_model_version=(
                        first_state.behavior_federated_model_version
                    ),
                    items=items,
                    raw_item_economic_amounts=[
                        None
                        if item.action in {
                            ParcelAction.LOCAL,
                            ParcelAction.RELEASE,
                        }
                        else 0.0
                        for item in items
                    ],
                    raw_item_action_penalty_amounts=(
                        raw_item_action_penalty_amounts
                    ),
                    physical_span_steps=1,
                    empty_frame_count=0,
                )
                cohorts.cohorts.append(current)
                for item in items:
                    if item.action is ParcelAction.RELEASE:
                        if (
                            item.parcel_id in cohorts.release_items_by_parcel_id
                            or item.parcel_id
                            in cohorts.attributed_release_assignment_ids_by_parcel
                        ):
                            raise ValueError("RELEASE item credit is already pending")
                        cohorts.release_items_by_parcel_id[item.parcel_id] = current
                    elif item.action is ParcelAction.WAIT:
                        if item.parcel_id in cohorts.pending_wait_by_parcel_id:
                            raise ValueError("WAIT item successor is already pending")
                        cohorts.pending_wait_by_parcel_id[item.parcel_id] = current
                        cohorts.wait_streak_by_parcel_id[item.parcel_id] = (
                            cohorts.wait_streak_by_parcel_id.get(
                                item.parcel_id,
                                0,
                            )
                            + 1
                        )
                tail = current
            else:
                tail = cohorts.open_tail

            attributed_total = 0.0
            for attribution in platform_result.item_economic_attributions:
                attributed_total = fsum(
                    (
                        attributed_total,
                        attribution.raw_item_economic_reward_amount,
                    )
                )
                if attribution.action is ParcelAction.LOCAL:
                    if not decisions:
                        raise RuntimeError("LOCAL attribution lacks current cohort")
                    current.resolve_item(
                        parcel_id=attribution.parcel_id,
                        amount=attribution.raw_item_economic_reward_amount,
                    )
                elif attribution.action is ParcelAction.RELEASE:
                    try:
                        release_batch = cohorts.release_items_by_parcel_id[
                            attribution.parcel_id
                        ]
                    except KeyError as error:
                        raise RuntimeError(
                            "RELEASE attribution lacks pending item"
                        ) from error
                    release_batch.resolve_item(
                        parcel_id=attribution.parcel_id,
                        amount=attribution.raw_item_economic_reward_amount,
                    )
                    del cohorts.release_items_by_parcel_id[attribution.parcel_id]
                    if (
                        attribution.parcel_id
                        in cohorts.attributed_release_assignment_ids_by_parcel
                    ):
                        raise RuntimeError(
                            "RELEASE attribution was emitted more than once"
                        )
                    cohorts.attributed_release_assignment_ids_by_parcel[
                        attribution.parcel_id
                    ] = attribution.assignment_id
                else:
                    raise AssertionError("settlement emitted unsupported item action")

            if decisions:
                for item, amount in zip(
                    current.items,
                    current.raw_item_economic_amounts,
                    strict=True,
                ):
                    if item.action is ParcelAction.LOCAL and amount is None:
                        current.resolve_item(parcel_id=item.parcel_id, amount=0.0)

            for resolution in platform_result.release_resolutions:
                release_batch = cohorts.release_items_by_parcel_id.get(
                    resolution.parcel_id
                )
                if release_batch is None:
                    attributed_assignment_id = (
                        cohorts.attributed_release_assignment_ids_by_parcel.get(
                            resolution.parcel_id
                        )
                    )
                    if attributed_assignment_id is None:
                        raise RuntimeError(
                            "RELEASE resolution lacks pending economic credit"
                        )
                    if (
                        resolution.assignment_id is not None
                        and resolution.assignment_id != attributed_assignment_id
                    ):
                        raise RuntimeError(
                            "RELEASE resolution assignment contradicts attribution"
                        )
                    del cohorts.attributed_release_assignment_ids_by_parcel[
                        resolution.parcel_id
                    ]
                    continue
                if (
                    resolution.outcome_code
                    is DecisionOutcomeCode.CROSS_SERVICE_COMPLETED
                ):
                    raise RuntimeError(
                        "completed RELEASE lacks direct economic attribution"
                    )
                release_batch.resolve_item(
                    parcel_id=resolution.parcel_id,
                    amount=0.0,
                )
                del cohorts.release_items_by_parcel_id[resolution.parcel_id]

            expected_non_action_profit = fsum(
                (
                    economic_delta.serving_cross_utility,
                    economic_delta.dropoff_operational_utility,
                )
            )
            residual = economic_total - attributed_total
            if not isclose(
                residual,
                expected_non_action_profit,
                rel_tol=1e-12,
                abs_tol=1e-9,
            ):
                raise RuntimeError(
                    "economic ledger contains an unclassified item credit"
                )
            self._episode_non_action_platform_profit[platform_id] = fsum(
                (
                    self._episode_non_action_platform_profit[platform_id],
                    expected_non_action_profit,
                )
            )
            if tail is not None and not decisions:
                tail.advance_empty_frame()
            if joint_result.done:
                for parcel_id, wait_batch in tuple(
                    cohorts.pending_wait_by_parcel_id.items()
                ):
                    wait_batch.resolve_wait_successor(
                        parcel_id=parcel_id,
                        next_state=None,
                        done=True,
                    )
                    del cohorts.pending_wait_by_parcel_id[parcel_id]
                    cohorts.wait_streak_by_parcel_id.pop(parcel_id, None)
                if (
                    tail is not None
                    and tail.items[-1].action is not ParcelAction.WAIT
                ):
                    tail.resolve_tail(
                        next_state=None,
                        next_parcel_id=None,
                        done=True,
                    )
                    cohorts.open_tail = None
                for parcel_id, release_batch in tuple(
                    cohorts.release_items_by_parcel_id.items()
                ):
                    release_batch.resolve_item(parcel_id=parcel_id, amount=0.0)
                    del cohorts.release_items_by_parcel_id[parcel_id]
                if cohorts.attributed_release_assignment_ids_by_parcel:
                    raise RuntimeError(
                        "terminal episode retained attributed RELEASE lifecycle"
                    )
            elif decisions:
                cohorts.open_tail = (
                    current
                    if current.items[-1].action is not ParcelAction.WAIT
                    else None
                )
            built.extend(
                self._finalize_ready_ddqn_cohorts(
                    platform_id=platform_id,
                    cohorts=cohorts,
                )
            )
            output[platform_id] = tuple(built)
            self._profiler.count(
                "replay_batches_completed",
                len(output[platform_id]),
            )
            self._episode_finalized_own_action_credit_totals[platform_id] = (
                fsum(
                    (
                        self._episode_finalized_own_action_credit_totals[
                            platform_id
                        ],
                        *(
                            batch.raw_economic_total
                            for batch in built
                        ),
                    )
                )
            )
            self._episode_finalized_raw_action_penalty_totals[platform_id] = (
                fsum(
                    (
                        self._episode_finalized_raw_action_penalty_totals[
                            platform_id
                        ],
                        *(
                            batch.raw_action_penalty_total
                            for batch in built
                        ),
                    )
                )
            )
            self._episode_finalized_normalized_replay_reward_totals[
                platform_id
            ] = fsum(
                (
                    self._episode_finalized_normalized_replay_reward_totals[
                        platform_id
                    ],
                    *(batch.reward_amount for batch in built),
                )
            )
            self._episode_finalized_empty_frame_counts[platform_id] += sum(
                batch.empty_frame_count for batch in built
            )
        return MappingProxyType(output)

    def _finalize_ready_ddqn_cohorts(
        self,
        *,
        platform_id: str,
        cohorts: _PendingDDQNCohorts,
    ) -> tuple[DDQNReplayBatch, ...]:
        ready: list[DDQNReplayBatch] = []
        retained: list[_PendingDDQNBatch] = []
        for cohort in cohorts.cohorts:
            if cohort.platform_id != platform_id:
                raise AssertionError("pending DDQN cohort belongs to another platform")
            if cohort.ready:
                ready.append(
                    cohort.finalize(
                        normalization_scale=self._config.reward.normalization_scale
                    )
                )
            else:
                retained.append(cohort)
        cohorts.cohorts = retained
        return tuple(ready)

    def _preview_cross_samples(
        self,
        *,
        release_evidence: Mapping[
            str,
            tuple[ReleaseDecisionEvidence, ...],
        ],
        previews: Mapping[str, OwnReleaseHistoryPreview],
    ) -> Mapping[str, tuple[CrossValueOutcomeSample, ...]]:
        if not self._config.flta_mode.federation_enabled:
            return MappingProxyType(
                {
                    platform_id: ()
                    for platform_id in self._platform_ids
                }
            )
        samples: dict[
            str,
            tuple[CrossValueOutcomeSample, ...],
        ] = {}
        for platform_id in self._platform_ids:
            evidence = {
                item.parcel_id: item
                for item in release_evidence[platform_id]
            }
            values: list[CrossValueOutcomeSample] = []
            for record in previews[
                platform_id
            ].appended_records:
                features = evidence[
                    record.parcel_id
                ].authorized_features
                if features is None:
                    raise AssertionError(
                        "federated RELEASE lost authorized features"
                    )
                values.append(
                    CrossValueOutcomeSample(
                        platform_id=platform_id,
                        authorized_features=features,
                        normalized_origin_utility=(
                            record.normalized_origin_utility
                        ),
                    )
                )
            samples[platform_id] = tuple(values)
        return MappingProxyType(samples)

    def _abort_federation_attempt(self, spec: Any) -> None:
        server = self._federated_server
        if server is not None:
            try:
                server.abort_round(spec)
            except RuntimeError:
                pass
        for client in self._federated_clients.values():
            try:
                client.abort_round(spec)
            except RuntimeError:
                pass

    def _history_for(
        self,
        platform_id: str,
    ) -> OwnReleaseHistoryLedger:
        try:
            return self._histories[platform_id]
        except KeyError as error:
            raise KeyError(
                f"unknown platform {platform_id!r}"
            ) from error

    def _require_active_episode(self) -> str:
        if self._active_episode_id is None:
            raise RuntimeError("trainer has no active episode")
        return self._active_episode_id

    def _require_active_histories(
        self,
    ) -> Mapping[str, OwnReleaseHistoryLedger]:
        if self._active_histories is None:
            raise RuntimeError("trainer has no active history view")
        return self._active_histories

    def _require_pending_release_evidence(
        self,
    ) -> Mapping[str, dict[str, ReleaseDecisionEvidence]]:
        if self._pending_release_evidence is None:
            raise RuntimeError("trainer has no active RELEASE evidence")
        return self._pending_release_evidence

    def _require_pending_ddqn_batches(
        self,
    ) -> dict[str, _PendingDDQNCohorts]:
        if self._pending_ddqn_batches is None:
            raise RuntimeError("trainer has no active DDQN batches")
        return self._pending_ddqn_batches


def _validate_observation_barrier(
    observations: Mapping[str, PlatformObservation],
    platform_ids: tuple[str, ...],
) -> DecisionFrameRef:
    if frozenset(observations) != frozenset(platform_ids):
        raise ValueError(
            "observation barrier does not cover every platform"
        )
    frames = {
        observation.frame for observation in observations.values()
    }
    if len(frames) != 1:
        raise ValueError("platform observations mix decision frames")
    frame = next(iter(frames))
    for platform_id in platform_ids:
        if observations[platform_id].platform_id != platform_id:
            raise ValueError(
                "observation key and platform identity differ"
            )
    return frame


def _freeze_data_splits_manifest(
    manifest: Mapping[str, Any] | None,
) -> Mapping[str, Any]:
    if manifest is None:
        return MappingProxyType({"status": "not_configured"})
    if not isinstance(manifest, Mapping):
        raise TypeError("data splits manifest must be a mapping")
    schema_version = manifest.get("schema_version")
    if (
        type(schema_version) is not int
        or schema_version != DATA_SPLIT_MANIFEST_SCHEMA_VERSION
    ):
        raise ValueError("unsupported data split manifest schema")
    frozen = _freeze_json_value(manifest)
    if not isinstance(frozen, Mapping):
        raise AssertionError("frozen data splits manifest is not a mapping")
    return frozen


def _freeze_json_value(value: Any) -> Any:
    if value is None or type(value) in {bool, int, str}:
        return value
    if type(value) is float:
        if not isfinite(value):
            raise ValueError(
                "data splits manifest values must be JSON-safe and finite"
            )
        return value
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise TypeError(
                "data splits manifest mappings require string keys"
            )
        return MappingProxyType(
            {
                key: _freeze_json_value(value[key])
                for key in sorted(value)
            }
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json_value(item) for item in value)
    raise TypeError("data splits manifest values must be JSON-safe")


def _thaw_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _thaw_json_value(item)
            for key, item in value.items()
        }
    if isinstance(value, tuple):
        return [_thaw_json_value(item) for item in value]
    return value


def _validated_platform_mapping(
    name: str,
    values: Mapping[str, Any],
    expected_ids: tuple[str, ...],
) -> Mapping[str, Any]:
    copied = dict(values)
    if frozenset(copied) != frozenset(expected_ids):
        raise ValueError(f"{name} participant set differs")
    return MappingProxyType(
        {
            platform_id: copied[platform_id]
            for platform_id in expected_ids
        }
    )


def _tensor_mappings_equal(
    left: Mapping[str, torch.Tensor],
    right: Mapping[str, torch.Tensor],
) -> bool:
    return (
        left.keys() == right.keys()
        and all(
            _tensors_equal(left[name], right[name])
            for name in left
        )
    )


def _optional_tensor_mappings_equal(
    left: Mapping[str, torch.Tensor] | None,
    right: Mapping[str, torch.Tensor] | None,
) -> bool:
    if left is None or right is None:
        return left is right
    return _tensor_mappings_equal(left, right)


def _nested_values_equal(left: object, right: object) -> bool:
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and _tensors_equal(left, right)
    if isinstance(left, Mapping):
        return (
            isinstance(right, Mapping)
            and left.keys() == right.keys()
            and all(
                _nested_values_equal(left[key], right[key])
                for key in left
            )
        )
    if isinstance(left, (tuple, list)):
        return (
            isinstance(right, type(left))
            and len(left) == len(right)
            and all(
                _nested_values_equal(a, b)
                for a, b in zip(left, right, strict=True)
            )
        )
    return bool(left == right)


def _tensors_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Compare checkpoint tensors exactly, independent of storage device."""
    return (
        left.shape == right.shape
        and left.dtype == right.dtype
        and left.layout == right.layout
        and torch.equal(
            left.detach().to(device="cpu"),
            right.detach().to(device="cpu"),
        )
    )


def _cooperation_metrics(environment: object) -> Mapping[str, Any]:
    snapshot = getattr(environment, "serving_quality", None)
    serializer = getattr(snapshot, "to_dict", None)
    if not callable(serializer):
        return {}
    payload = serializer()
    if not isinstance(payload, Mapping):
        raise TypeError(
            "serving quality serializer must return a mapping"
        )
    return payload


def _validate_trainer_checkpoint_schema(
    schema_version: object,
) -> None:
    if (
        type(schema_version) is not int
        or schema_version != _TRAINER_CHECKPOINT_SCHEMA_VERSION
    ):
        raise ValueError("unsupported trainer checkpoint schema")


def _validate_trainer_checkpoint_lineage(lineage: object) -> None:
    if lineage != MECHANISM_LINEAGE:
        raise ValueError(
            legacy_checkpoint_rejection_message("trainer", lineage)
        )


def _require_sha256(name: str, value: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")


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


def _require_positive_int(name: str, value: int) -> None:
    _require_nonnegative_int(name, value)
    if value == 0:
        raise ValueError(f"{name} must be positive")
