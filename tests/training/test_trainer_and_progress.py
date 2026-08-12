from __future__ import annotations

import ast
from contextlib import nullcontext
from dataclasses import fields, replace
import io
import json
from math import fsum
from pathlib import Path
import threading
from types import MappingProxyType
from typing import Mapping

import pytest
import torch

from config import DDQNConfig, ExperimentConfig, FLTAMode, SeedDomain
from env.Domain import (
    DecisionFrameRef,
    DecisionOutcome,
    DecisionOutcomeCode,
    FrozenFederatedEmbedding,
    FrozenFederatedKnowledgeBatch,
    GeoPoint,
    OriginAssignmentReceipt,
    OwnReleaseHistorySnapshot,
    ParcelAction,
    ParcelDecisionObservation,
    ParcelStatus,
    PlatformLedgerDelta,
    PlatformObservation,
    PlatformProfitBreakdown,
    PlatformStepResult,
    PolicyDecisionContext,
    ReleaseResolution,
    JointStepResult,
)
from env.Environment import Environment, EnvironmentCheckpoint
from env.utils.MetricUtils import MetricSnapshot
from flta.FLTA import (
    AuthorizedFederatedFeatures,
    FLTA,
    FLTABehaviorLock,
    FLTAContextBuild,
    FLTAEnvironmentServices,
    FLTAPlatformPolicy,
)
from flta.DDQN import (
    DDQNDecisionItem,
    DDQNReplayBatch,
    EncodedDecisionState,
    ParcelTransitionAssembler,
    PrivateDDQNAgent,
)
from flta.Auction import StaticServingQualityProvider
from flta.FederatedLearning import (
    CrossValueOutcomeSample,
    FederatedClient,
    FederatedServer,
)
from flta.Privacy import HMACPairwiseKeyProvider
from training.Trainer import (
    EpisodeTrainingResult,
    MultiPlatformTrainer,
    OwnReleaseHistoryLedger,
    ReleaseDecisionEvidence,
    TrainerCheckpoint,
    _nested_values_equal,
)
from training.utils.ProgressUtils import (
    JsonlEventLogger,
    StageReporter,
    TerminalProgress,
)
from training.utils.MetricPlotUtils import PlatformMetricValues
from utility import platform_profit_total


_MISSING = object()


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is required for cross-device checkpoint comparison",
)
def test_nested_checkpoint_values_compare_exactly_across_devices() -> None:
    cpu = torch.tensor((1.0, 2.0), device="cpu")
    cuda = cpu.to("cuda")

    assert _nested_values_equal(
        {"optimizer": (cuda,)},
        {"optimizer": (cpu,)},
    )


def test_release_history_preview_is_immutable_until_commit() -> None:
    ledger = OwnReleaseHistoryLedger(
        platform_id="P1",
        feature_dimension=8,
        window_size=2,
        reward_normalization_scale=10.0,
        waiting_delay_normalization_s=20,
    )
    frame = DecisionFrameRef(
        environment_id="env-1",
        episode_id="episode-1",
        decision_frame_id="frame-1",
        current_time_s=0,
    )
    evidence = ReleaseDecisionEvidence(
        frame=frame,
        platform_id="P1",
        parcel_id="parcel-1",
        arrival_time_s=0,
        authorized_features=(0.25, 0.75),
    )
    resolution = ReleaseResolution(
        parcel_id="parcel-1",
        origin_platform_id="P1",
        outcome_code=DecisionOutcomeCode.CROSS_SERVICE_COMPLETED,
        reward_amount=3.0,
        resolved_time_s=10,
        assignment_id="assignment-1",
    )
    receipt = OriginAssignmentReceipt(
        assignment_id="assignment-1",
        parcel_id="parcel-1",
        outcome_code=DecisionOutcomeCode.CROSS_SERVICE_COMPLETED,
        origin_utility_amount=3.0,
        cooperation_fee_amount=2.0,
        committed_time_s=10,
    )

    preview = ledger.preview(
        release_evidence=(evidence,),
        release_resolutions=(resolution,),
        origin_assignment_receipts=(receipt,),
        next_time_s=20,
    )

    assert ledger.revision == 0
    assert ledger.records == ()
    assert ledger.snapshot().normalized_features == (0.0,) * 8
    assert preview.appended_records[0].matched is True
    assert preview.appended_records[0].normalized_cross_return == 0.3


    assert preview.appended_records[0].normalized_policy_change == 0.3
    assert preview.next_snapshot.normalized_features == pytest.approx(
        (0.5, 1.0, 0.3, 0.2, 0.5, 0.3, 0.0, 0.0)
    )

    expired = ledger.preview(
        release_evidence=(
            ReleaseDecisionEvidence(
                frame=frame,
                platform_id="P1",
                parcel_id="parcel-2",
                arrival_time_s=0,
                authorized_features=(0.25, 0.75),
            ),
        ),
        release_resolutions=(
            ReleaseResolution(
                parcel_id="parcel-2",
                origin_platform_id="P1",
                outcome_code=DecisionOutcomeCode.RELEASE_EXPIRED,
                reward_amount=0.0,
                resolved_time_s=10,
            ),
        ),
        origin_assignment_receipts=(),
        next_time_s=20,
    )
    expired_record = expired.appended_records[0]
    assert expired_record.matched is False
    assert expired_record.normalized_origin_utility == 0.0
    assert expired_record.normalized_cooperation_fee == 0.0
    assert expired_record.normalized_cross_return == 0.0

    ledger.commit(preview)

    assert ledger.revision == 1
    assert ledger.records == preview.next_records
    assert ledger.snapshot() == preview.next_snapshot


def test_release_history_can_be_audit_only_with_zero_state_features() -> None:
    ledger = OwnReleaseHistoryLedger(
        platform_id="P1",
        feature_dimension=0,
        window_size=2,
        reward_normalization_scale=10.0,
        waiting_delay_normalization_s=20,
    )

    assert ledger.snapshot().normalized_features == ()
    restored = OwnReleaseHistoryLedger.from_checkpoint(
        ledger.checkpoint_state()
    )
    assert restored.snapshot().normalized_features == ()


class _DecisionAgent:
    def __init__(self) -> None:
        self.platform_id = "P1"
        self.active_federated_round_id = 3
        self.active_federated_model_version = 5
        self.select_calls = 0

    def select_action(self, **_: object) -> ParcelAction:
        self.select_calls += 1
        return ParcelAction.WAIT


class _LocalEncoder:
    platform_id = "P1"

    def encode(
        self,
        *,
        pickup: ParcelDecisionObservation,
        observation: PlatformObservation,
    ) -> tuple[float, ...]:
        del observation
        return (float(len(pickup.parcel_id)), 1.0)

    def local_action_feasible(self, **_: object) -> bool:
        return False


def _observation(
    *,
    frame_id: str = "frame-1",
    current_time_s: int = 10,
) -> PlatformObservation:
    frame = DecisionFrameRef(
        environment_id="env-1",
        episode_id="episode-1",
        decision_frame_id=frame_id,
        current_time_s=current_time_s,
    )
    pickup = ParcelDecisionObservation(
        parcel_id="parcel-1",
        origin_platform_id="P1",
        road_node_id="node-1",
        location=GeoPoint(longitude_deg=104.0, latitude_deg=30.7),
        region_id="R1",
        arrival_time_s=0,
        deadline_s=100,
        fare_amount=10.0,
        status=ParcelStatus.WAITING,
    )
    return PlatformObservation(
        frame=frame,
        platform_id="P1",
        waiting_pickups=(pickup,),
        vehicles=(),
        station_queues=(),
    )


def _context() -> PolicyDecisionContext:
    observation = _observation()
    return PolicyDecisionContext(
        raw_environment_observation=observation,
        own_release_history=OwnReleaseHistorySnapshot(
            platform_id="P1",
            schema_version=1,
            normalized_features=(),
        ),
        federated_knowledge=FrozenFederatedKnowledgeBatch(
            frame=observation.frame,
            platform_id="P1",
            federated_round_id=3,
            federated_model_version=5,
            embeddings_by_parcel_id={
                "parcel-1": FrozenFederatedEmbedding(
                    federated_round_id=3,
                    federated_model_version=5,
                    values=(0.6,),
                )
            },
        ),
    )


def test_policy_encode_states_is_pure_and_decide_reuses_it() -> None:
    agent = _DecisionAgent()
    policy = FLTAPlatformPolicy(
        platform_id="P1",
        agent=agent,
        encoder=_LocalEncoder(),
        step_size_s=20,
    )
    policy._activate(
        FLTABehaviorLock(
            environment_id="env-1",
            episode_id="episode-1",
            federated_round_id=3,
            federated_model_version=5,
            explore=True,
        )
    )
    context = _context()

    states = policy.encode_states(context)

    assert agent.select_calls == 0
    assert states["parcel-1"].local_observation == (8.0, 1.0)
    assert states["parcel-1"].own_release_history == ()
    assert states["parcel-1"].federated_embedding == (0.6,)

    batch = policy.decide(context)

    assert agent.select_calls == 1
    assert batch.decisions[0].action is ParcelAction.WAIT
    assert (
        policy.encoded_state_for(
            decision_frame_id="frame-1",
            parcel_id="parcel-1",
        )
        == states["parcel-1"]
    )


class _AuthorizedEncoder:
    platform_id = "P1"

    def encode(self, **_: object) -> tuple[float, ...]:
        return tuple(float(index) for index in range(4))


class _KnowledgeClient:
    platform_id = "P1"
    active_round_id = 3
    active_model_version = 5

    def knowledge_embeddings(
        self,
        authorized_features_by_parcel_id: Mapping[
            str,
            tuple[float, ...],
        ],
    ) -> Mapping[str, FrozenFederatedEmbedding]:
        return {
            parcel_id: FrozenFederatedEmbedding(
                federated_round_id=3,
                federated_model_version=5,
                values=(features[0],),
            )
            for parcel_id, features
            in authorized_features_by_parcel_id.items()
        }


def test_context_build_returns_exact_authorized_feature_evidence() -> None:
    config = ExperimentConfig()
    lock = FLTABehaviorLock(
        environment_id="env-1",
        episode_id="episode-1",
        federated_round_id=3,
        federated_model_version=5,
        explore=True,
    )
    flta = object.__new__(FLTA)
    flta._config = config
    flta._active_lock = lock
    flta._policies = MappingProxyType({"P1": object()})
    flta._authorized_feature_encoders = MappingProxyType(
        {"P1": _AuthorizedEncoder()}
    )
    flta._federated_clients = MappingProxyType(
        {"P1": _KnowledgeClient()}
    )
    observation = _observation()
    history = OwnReleaseHistorySnapshot(
        platform_id="P1",
        schema_version=1,
        normalized_features=(0.0,) * config.ddqn.release_history_dim,
    )

    built = flta.build_context_with_evidence(
        observation=observation,
        own_release_history=history,
    )

    assert isinstance(built, FLTAContextBuild)
    evidence = built.authorized_features_by_parcel_id["parcel-1"]
    assert isinstance(evidence, AuthorizedFederatedFeatures)
    assert evidence.frame == observation.frame
    assert evidence.values == tuple(float(index) for index in range(4))
    assert (
        built.context.federated_knowledge
        .embedding_for("parcel-1")
        .values
        == (0.0,)
    )


def _encoded_state(
    *,
    value: float,
    frame_id: str,
    action_mask: tuple[bool, bool, bool] = (True, True, True),
) -> EncodedDecisionState:
    return EncodedDecisionState(
        platform_id="P1",
        local_observation=(value, value),
        own_release_history=(value, value),
        federated_embedding=(value,),
        action_mask=action_mask,
        environment_time_s=int(value),
        decision_frame_id=frame_id,
        behavior_federated_round_id=3,
        behavior_federated_model_version=5,
    )


def test_transition_preview_does_not_consume_pending_decision() -> None:
    assembler = ParcelTransitionAssembler(platform_id="P1")
    assembler.begin(
        parcel_id="parcel-1",
        state=_encoded_state(value=0.0, frame_id="frame-1"),
        action=ParcelAction.WAIT,
    )
    outcome = DecisionOutcome(
        parcel_id="parcel-1",
        origin_platform_id="P1",
        action=ParcelAction.WAIT,
        outcome_code=DecisionOutcomeCode.WAIT_CONTINUES,
        reward_amount=0.0,
        done=False,
    )

    transition = assembler.preview_resolve(
        outcome=outcome,
        next_state=_encoded_state(value=1.0, frame_id="frame-2"),
    )

    assert transition.next_local_observation == (1.0, 1.0)
    assert assembler.pending_count == 1

    assembler.commit_resolutions(("parcel-1",))

    assert assembler.pending_count == 0


def _ddqn_config() -> DDQNConfig:
    return DDQNConfig(
        local_feature_dim=2,
        release_history_dim=2,
        release_history_window_size=4,
        federated_embedding_dim=1,
        hidden_dims=(4,),
        batch_size=2,
        replay_capacity=8,
        warmup_transitions=0,
        epsilon_start=0.0,
        epsilon_end=0.0,
        epsilon_decay_steps=10,
        target_sync_interval_steps=2,
    )


def _replay_batch(
    parcel_id: str,
    *,
    frame_id: str,
    state: EncodedDecisionState | None = None,
) -> DDQNReplayBatch:
    behavior_state = state or _encoded_state(
        value=0.0,
        frame_id=frame_id,
    )
    return DDQNReplayBatch(
        platform_id="P1",
        decision_frame_id=frame_id,
        behavior_federated_round_id=3,
        behavior_federated_model_version=5,
        items=(
            DDQNDecisionItem(
                parcel_id=parcel_id,
                state=behavior_state,
                action=ParcelAction.WAIT,
            ),
        ),
        reward_amount=0.0,
        next_state=_encoded_state(value=1.0, frame_id="next-frame"),
        done=False,
    )


def test_agent_validates_entire_batch_before_replay_mutation() -> None:
    agent = PrivateDDQNAgent(
        platform_id="P1",
        config=_ddqn_config(),
        initialization_seed=1,
        exploration_seed=2,
        replay_seed=3,
    )
    agent.activate_federated_version(
        federated_round_id=3,
        federated_model_version=5,
    )
    valid = _replay_batch("parcel-1", frame_id="frame-1")
    invalid = _replay_batch(
        "parcel-2",
        frame_id="frame-2",
        state=replace(
            _encoded_state(value=0.0, frame_id="frame-2"),
            local_observation=(1.0,),
        ),
    )

    with pytest.raises(ValueError, match="local_observation"):
        agent.remember_batches((valid, invalid))

    assert len(agent.replay) == 0

    agent.remember_batches(
        (
            valid,
            _replay_batch("parcel-2", frame_id="frame-2"),
        )
    )

    assert len(agent.replay) == 2


class _TrainerAgent:
    def __init__(
        self,
        platform_id: str,
        events: list[str],
    ) -> None:
        self.platform_id = platform_id
        self.active_federated_round_id = 0
        self.active_federated_model_version = 0
        self.events = events
        self.remembered: tuple[DDQNReplayBatch, ...] = ()
        self.selected_inputs: list[dict[str, object]] = []
        self.parameter_revision = 0
        self.selection_parameter_revisions: list[int] = []
        self.action_thread_ids: list[int] = []
        self.optimize_thread_ids: list[int] = []
        self.action_barrier: threading.Barrier | None = None
        self.optimize_barrier: threading.Barrier | None = None

    def activate_federated_version(
        self,
        *,
        federated_round_id: int,
        federated_model_version: int,
    ) -> None:
        self.active_federated_round_id = federated_round_id
        self.active_federated_model_version = (
            federated_model_version
        )

    def select_action(self, **values: object) -> ParcelAction:
        if self.action_barrier is not None:
            self.action_barrier.wait(timeout=3)
        self.action_thread_ids.append(threading.get_ident())
        self.events.append(f"select:{self.platform_id}")
        self.selected_inputs.append(dict(values))
        self.selection_parameter_revisions.append(
            self.parameter_revision
        )
        return ParcelAction.WAIT

    def validate_replay_batch(
        self,
        batch: DDQNReplayBatch,
    ) -> None:
        assert batch.platform_id == self.platform_id
        self.events.append(f"validate:{self.platform_id}")

    def remember_batches(
        self,
        batches: tuple[DDQNReplayBatch, ...],
    ) -> None:
        self.events.append(f"remember:{self.platform_id}")
        self.remembered = (*self.remembered, *batches)

    def optimize(self) -> None:
        if self.optimize_barrier is not None:
            self.optimize_barrier.wait(timeout=3)
        self.optimize_thread_ids.append(threading.get_ident())
        self.events.append(f"optimize:{self.platform_id}")
        self.parameter_revision += 1

    def checkpoint_state(self) -> dict[str, object]:
        return {
            "schema_version": 3,
            "platform_id": self.platform_id,
            "remembered": self.remembered,
            "active_round_id": self.active_federated_round_id,
            "active_model_version": (
                self.active_federated_model_version
            ),
        }

    def validate_checkpoint_state(
        self,
        state: Mapping[str, object],
    ) -> None:
        schema_version = state.get("schema_version")
        if type(schema_version) is not int or schema_version != 3:
            raise ValueError("unsupported DDQN checkpoint schema")
        if state.get("platform_id") != self.platform_id:
            raise ValueError("DDQN checkpoint identity differs")

    def load_checkpoint_state(
        self,
        state: Mapping[str, object],
    ) -> None:
        self.validate_checkpoint_state(state)
        self.remembered = tuple(state["remembered"])  # type: ignore[arg-type]
        self.active_federated_round_id = int(
            state["active_round_id"]  # type: ignore[arg-type]
        )
        self.active_federated_model_version = int(
            state["active_model_version"]  # type: ignore[arg-type]
        )


class _TrainerEncoder:
    def __init__(self, platform_id: str) -> None:
        self.platform_id = platform_id

    def encode(self, **_: object) -> tuple[float, ...]:
        return (0.25, 0.75)

    def local_action_feasible(self, **_: object) -> bool:
        return False


class _Matcher:
    def __init__(self, platform_id: str) -> None:
        self.platform_id = platform_id

    def plan(self, *_: object) -> tuple[object, ...]:
        return ()


class _Sanitizer:
    def __init__(
        self,
        platform_id: str,
        registry: object,
        *,
        location_privacy_mode: str = "region_only",
    ) -> None:
        self.platform_id = platform_id
        self.location_privacy_mode = location_privacy_mode
        self.token_registry = registry
        self.global_region_ids = frozenset(("R1",))

    def sanitize(self, _: object) -> tuple[object, ...]:
        return ()


class _Bidder:
    def __init__(
        self,
        platform_id: str,
        registry: object,
        *,
        bid_privacy_mode: str = "identity",
    ) -> None:
        self.platform_id = platform_id
        self.bid_privacy_mode = bid_privacy_mode
        self.token_registry = registry
        self.supported_region_ids = frozenset(("R1",))
        self.enabled = True

    def build_intents(
        self,
        *_: object,
    ) -> tuple[object, ...]:
        return ()


class _Auction:
    def settle(self, *_: object) -> tuple[object, ...]:
        return ()


class _Quality:
    def reset(self) -> _Quality:
        return self

    def snapshot(self) -> object:
        return object()

    def advance(self, **_: object) -> _Quality:
        return self


class _OneStepEnvironment:
    def __init__(
        self,
        platform_ids: tuple[str, ...],
        events: list[str],
        *,
        terminal_after_steps: int = 1,
        terminal_reward_amount: float = -10.0,
        parcel_count: int = 1,
        serving_profit_by_platform: Mapping[str, float] | None = None,
        economic_profit_by_platform_and_step: Mapping[
            str, tuple[float, ...]
        ] | None = None,
        decision_presence_by_frame: tuple[bool, ...] | None = None,
        config_fingerprint: str = "0" * 64,
        compatible_config_fingerprints: frozenset[str] | None = None,
    ) -> None:
        self._platform_ids = platform_ids
        self._events = events
        self._episode_counter = 0
        self._observations: Mapping[str, PlatformObservation] = {}
        self.clock_advance_count = 0
        self.world_revision = 0
        self.done = False
        self.step_calls = 0
        self._terminal_after_steps = terminal_after_steps
        self._terminal_reward_amount = float(terminal_reward_amount)
        self._parcel_count = parcel_count
        self._serving_profit_by_platform = {
            platform_id: float(
                (serving_profit_by_platform or {}).get(platform_id, 0.0)
            )
            for platform_id in platform_ids
        }
        self._economic_profit_by_platform_and_step = {
            platform_id: tuple(
                float(value)
                for value in (economic_profit_by_platform_and_step or {}).get(
                    platform_id,
                    (),
                )
            )
            for platform_id in platform_ids
        }
        self._decision_presence_by_frame = (
            decision_presence_by_frame
            if decision_presence_by_frame is not None
            else (True,) * terminal_after_steps
        )
        self._profit_breakdowns = {
            platform_id: PlatformProfitBreakdown()
            for platform_id in platform_ids
        }
        self._config_fingerprint = config_fingerprint
        self._compatible_config_fingerprints = (
            compatible_config_fingerprints
            if compatible_config_fingerprints is not None
            else frozenset((config_fingerprint,))
        )

    def reset(
        self,
        seed: int | None = None,
    ) -> Mapping[str, PlatformObservation]:
        del seed
        self._episode_counter += 1
        self.clock_advance_count = 0
        self.world_revision = 0
        self.done = False
        self._profit_breakdowns = {
            platform_id: PlatformProfitBreakdown()
            for platform_id in self._platform_ids
        }
        frame = DecisionFrameRef(
            environment_id="trainer-env",
            episode_id=f"episode-{self._episode_counter}",
            decision_frame_id="frame-0",
            current_time_s=0,
        )
        self._pickup_templates = {
            platform_id: tuple(
                ParcelDecisionObservation(
                    parcel_id=(
                        f"{platform_id}-parcel"
                        if self._parcel_count == 1
                        else f"{platform_id}-parcel-{index}"
                    ),
                    origin_platform_id=platform_id,
                    road_node_id="node-1",
                    location=GeoPoint(
                        longitude_deg=104.0,
                        latitude_deg=30.7,
                    ),
                    region_id="R1",
                    arrival_time_s=0,
                    deadline_s=100,
                    fare_amount=10.0,
                    status=ParcelStatus.WAITING,
                )
                for index in range(1, self._parcel_count + 1)
            )
            for platform_id in self._platform_ids
        }
        self._observations = {
            platform_id: PlatformObservation(
                frame=frame,
                platform_id=platform_id,
                waiting_pickups=(
                    self._pickup_templates[platform_id]
                    if self._decision_presence_by_frame[0]
                    else ()
                ),
                vehicles=(),
                station_queues=(),
            )
            for platform_id in self._platform_ids
        }
        return MappingProxyType(dict(self._observations))

    def observe(self) -> Mapping[str, PlatformObservation]:
        return self._observations

    @property
    def metrics(self) -> MetricSnapshot:
        return MetricSnapshot(
            pickup_collected_count=0,
            pickup_unloaded_count=0,
            dropoff_delivered_count=0,
            station_return_started_count=0,
            expired_pickup_count=0,
            local_assignment_count=0,
            cross_assignment_count=0,
            ledger_totals_by_platform={
                platform_id: platform_profit_total(breakdown)
                for platform_id, breakdown
                in self._profit_breakdowns.items()
            },
            platform_profit_breakdowns=self._profit_breakdowns,
        )

    def quiescent_checkpoint_state(self) -> EnvironmentCheckpoint:
        if self._observations and not self.done:
            raise RuntimeError(
                "environment checkpoint requires an episode boundary"
            )
        return EnvironmentCheckpoint(
            schema_version=4,
            environment_id="trainer-env",
            config_fingerprint=self._config_fingerprint,
            episode_counter=self._episode_counter,
        )

    def load_quiescent_checkpoint_state(
        self,
        checkpoint: EnvironmentCheckpoint,
    ) -> None:
        if self._observations:
            raise RuntimeError("environment was already reset")
        assert checkpoint.environment_id == "trainer-env"
        assert (
            checkpoint.config_fingerprint
            in self._compatible_config_fingerprints
        )
        self._episode_counter = checkpoint.episode_counter

    def step(
        self,
        actions: Mapping[str, object],
    ) -> JointStepResult:
        self._events.append("environment:step")
        self.step_calls += 1
        settled = next(iter(self._observations.values())).frame
        terminal = self.step_calls >= self._terminal_after_steps
        next_frame = replace(
            settled,
            decision_frame_id=f"frame-{self.step_calls}",
            current_time_s=20 * self.step_calls,
        )
        platform_results = {}
        for platform_id in self._platform_ids:
            batch = actions[platform_id]
            next_observation = PlatformObservation(
                frame=next_frame,
                platform_id=platform_id,
                waiting_pickups=(
                    ()
                    if terminal
                    else self._waiting_pickups(
                        platform_id=platform_id,
                        frame_index=self.step_calls,
                    )
                ),
                vehicles=(),
                station_queues=(),
            )
            ledger_delta = PlatformLedgerDelta(
                platform_id=platform_id,
                serving_cross_utility_amount=(
                    self._economic_profit_for_step(platform_id)
                ),
                terminal_unserved_penalty_amount=(
                    self._terminal_reward_amount
                    if terminal
                    else 0.0
                ),
            )
            previous_breakdown = self._profit_breakdowns[platform_id]
            delta_breakdown = PlatformProfitBreakdown(
                serving_cross_utility_amount=(
                    ledger_delta.serving_cross_utility_amount
                ),
                terminal_unserved_penalty_amount=(
                    ledger_delta.terminal_unserved_penalty_amount
                ),
            )
            self._profit_breakdowns[platform_id] = (
                PlatformProfitBreakdown(
                    **{
                        name: fsum(
                            (
                                previous_breakdown.to_dict()[name],
                                delta_breakdown.to_dict()[name],
                            )
                        )
                        for name in previous_breakdown.to_dict()
                    }
                )
            )
            platform_results[platform_id] = PlatformStepResult(
                platform_id=platform_id,
                next_observation=next_observation,
                decision_outcomes=tuple(
                    DecisionOutcome(
                        parcel_id=decision.parcel_id,
                        origin_platform_id=platform_id,
                        action=decision.action,
                        outcome_code=(
                            DecisionOutcomeCode.TERMINAL_UNSERVED
                            if terminal
                            else DecisionOutcomeCode.WAIT_CONTINUES
                        ),
                        reward_amount=(
                            self._terminal_reward_amount
                            if terminal
                            else 0.0
                        ),
                        done=terminal,
                    )
                    for decision in batch.decisions  # type: ignore[attr-defined]
                ),
                boundary_adjustments=(),
                origin_assignment_receipts=(),
                serving_assignment_receipts=(),
                ledger_delta=ledger_delta,
                done=terminal,
            )
        self._observations = MappingProxyType(
            {
                platform_id: result.next_observation
                for platform_id, result in platform_results.items()
            }
        )
        self.clock_advance_count += 1
        self.world_revision += 1
        self.done = terminal
        return JointStepResult(
            frame=settled,
            platform_results=platform_results,
            done=terminal,
        )

    def _waiting_pickups(
        self,
        *,
        platform_id: str,
        frame_index: int,
    ) -> tuple[ParcelDecisionObservation, ...]:
        if not self._decision_presence_by_frame[frame_index]:
            return ()
        return self._pickup_templates[platform_id]

    def _economic_profit_for_step(self, platform_id: str) -> float:
        values = self._economic_profit_by_platform_and_step[platform_id]
        if values:
            return values[self.step_calls - 1]
        return self._serving_profit_by_platform[platform_id]


def _trainer_stack(
    *,
    terminal_after_steps: int = 1,
    terminal_reward_amount: float = -10.0,
    parcel_count: int = 1,
    serving_profit_by_platform: Mapping[str, float] | None = None,
    economic_profit_by_platform_and_step: Mapping[
        str, tuple[float, ...]
    ] | None = None,
    decision_presence_by_frame: tuple[bool, ...] | None = None,
    total_episodes: int = 1,
    checkpoint_interval_episodes: int = 50,
    evaluation_interval_episodes: int = 50,
    tensorboard_enabled: bool = False,
    plot_enabled: bool = False,
    cpu_workers: int = 1,
    platform_num: int = 2,
    data_splits_manifest: Mapping[str, object] | None = None,
    validation_runner: object | None = None,
) -> tuple[
    MultiPlatformTrainer,
    _OneStepEnvironment,
    dict[str, _TrainerAgent],
    list[str],
]:
    base = ExperimentConfig()
    mode = FLTAMode.REGION_NON_DP_NO_FL
    config = replace(
        base,
        flta_mode=mode,
        regions=replace(base.regions, region_count=1),
        privacy=replace(base.privacy, location_landmark_count=1),
        simulation=replace(base.simulation, platform_num=platform_num),
        dataset=replace(
            base.dataset,
            active_regions_per_platform=1,
        ),
        ddqn=replace(
            base.ddqn,
            local_feature_dim=2,
            release_history_dim=2,
            federated_embedding_dim=1,
        ),
        federated=replace(
            base.federated,
            enabled=False,
            secure_aggregation_enabled=False,
            participant_platform_ids=tuple(
                f"P{index}"
                for index in range(1, platform_num + 1)
            ),
            shared_embedding_dim=1,
        ),
        training=replace(
            base.training,
            total_episodes=total_episodes,
            checkpoint_interval_episodes=(
                checkpoint_interval_episodes
            ),
            evaluation_interval_episodes=(
                evaluation_interval_episodes
            ),
            tensorboard_enabled=tensorboard_enabled,
            plot_enabled=plot_enabled,
            cpu_workers=cpu_workers,
        ),
    )
    config.validate()
    events: list[str] = []
    agents = {
        platform_id: _TrainerAgent(platform_id, events)
        for platform_id in config.platform_ids
    }
    registries = {
        platform_id: object()
        for platform_id in config.platform_ids
    }
    services = FLTAEnvironmentServices(
        mode=mode,
        platform_ids=config.platform_ids,
        global_region_ids=frozenset(("R1",)),
        local_matchers={
            platform_id: _Matcher(platform_id)
            for platform_id in config.platform_ids
        },
        release_sanitizers={
            platform_id: _Sanitizer(
                platform_id,
                registries[platform_id],
            )
            for platform_id in config.platform_ids
        },
        cross_bidders={
            platform_id: _Bidder(
                platform_id,
                registries[platform_id],
            )
            for platform_id in config.platform_ids
        },
        auctioneer=_Auction(),
        serving_quality_provider=_Quality(),
    )
    flta = FLTA(
        config=config,
        ddqn_agents=agents,
        local_observation_encoders={
            platform_id: _TrainerEncoder(platform_id)
            for platform_id in config.platform_ids
        },
        authorized_feature_encoders={},
        federated_clients={},
        environment_services=services,
    )
    environment = _OneStepEnvironment(
        config.platform_ids,
        events,
        terminal_after_steps=terminal_after_steps,
        terminal_reward_amount=terminal_reward_amount,
        parcel_count=parcel_count,
        serving_profit_by_platform=serving_profit_by_platform,
        economic_profit_by_platform_and_step=(
            economic_profit_by_platform_and_step
        ),
        decision_presence_by_frame=decision_presence_by_frame,
        config_fingerprint=config.checkpoint_fingerprint(),
        compatible_config_fingerprints=(
            config.checkpoint_compatible_fingerprints()
        ),
    )
    trainer = MultiPlatformTrainer(
        config=config,
        environment=environment,  # type: ignore[arg-type]
        flta=flta,
        ddqn_agents=agents,  # type: ignore[arg-type]
        data_splits_manifest=data_splits_manifest,
        validation_runner=validation_runner,  # type: ignore[arg-type]
    )
    return trainer, environment, agents, events


@pytest.mark.parametrize("platform_num", (2, 4))
def test_parallel_platform_workers_preserve_same_seed_episode_results(
    platform_num: int,
) -> None:
    serial, _, serial_agents, _ = _trainer_stack(
        terminal_after_steps=2,
        cpu_workers=1,
        platform_num=platform_num,
    )
    parallel, _, parallel_agents, _ = _trainer_stack(
        terminal_after_steps=2,
        cpu_workers=platform_num,
        platform_num=platform_num,
    )

    serial_result = serial.run_episode(
        seed=101,
        explore=False,
        learning=True,
    )
    parallel_result = parallel.run_episode(
        seed=101,
        explore=False,
        learning=True,
    )

    assert serial_result == parallel_result
    assert {
        platform_id: agent.remembered
        for platform_id, agent in serial_agents.items()
    } == {
        platform_id: agent.remembered
        for platform_id, agent in parallel_agents.items()
    }
    assert {
        platform_id: (
            agent.selected_inputs,
            agent.parameter_revision,
        )
        for platform_id, agent in serial_agents.items()
    } == {
        platform_id: (
            agent.selected_inputs,
            agent.parameter_revision,
        )
        for platform_id, agent in parallel_agents.items()
    }
    assert serial._context_executor is None
    assert parallel._context_executor is not None
    parallel.close()
    parallel.close()
    assert parallel._context_executor is None


def test_parallel_decisions_and_ddqn_updates_use_distinct_workers() -> None:
    trainer, _, agents, _ = _trainer_stack(
        cpu_workers=4,
        platform_num=4,
    )
    action_barrier = threading.Barrier(4)
    optimize_barrier = threading.Barrier(4)
    for agent in agents.values():
        agent.action_barrier = action_barrier
        agent.optimize_barrier = optimize_barrier

    trainer.run_episode(seed=109, explore=False, learning=True)

    owner_thread_id = threading.get_ident()
    assert {
        thread_id
        for agent in agents.values()
        for thread_id in agent.action_thread_ids
    } == {
        thread_id
        for agent in agents.values()
        for thread_id in agent.optimize_thread_ids
    }
    assert len(
        {
            thread_id
            for agent in agents.values()
            for thread_id in agent.action_thread_ids
        }
    ) == 4
    assert all(
        thread_id != owner_thread_id
        for agent in agents.values()
        for thread_id in (
            *agent.action_thread_ids,
            *agent.optimize_thread_ids,
        )
    )
    trainer.close()


def test_parallel_task_error_propagates_and_close_releases_workers() -> None:
    trainer, _, _, _ = _trainer_stack(cpu_workers=2)
    started = threading.Event()
    release = threading.Event()

    def task(platform_id: str) -> str:
        if platform_id == "P1":
            started.set()
            release.wait(timeout=3)
            return platform_id
        assert started.wait(timeout=3)
        raise RuntimeError("parallel task failed")

    with pytest.raises(RuntimeError, match="parallel task failed"):
        trainer._run_platform_tasks(task)

    release.set()
    trainer.close()
    assert trainer._context_executor is None
    with pytest.raises(RuntimeError, match="trainer is closed"):
        trainer._run_platform_tasks(lambda platform_id: platform_id)


def test_trainer_close_releases_environment_workers_when_supported() -> None:
    trainer, environment, _, _ = _trainer_stack(cpu_workers=2)
    close_count = 0

    def close_environment() -> None:
        nonlocal close_count
        close_count += 1

    environment.close = close_environment  # type: ignore[attr-defined]
    trainer.close()
    trainer.close()

    assert close_count == 1


def test_trainer_collects_all_actions_then_steps_once_and_enqueues_all() -> None:
    trainer, environment, agents, events = _trainer_stack()

    result = trainer.run_episode(
        seed=7,
        explore=True,
        learning=True,
    )

    assert environment.step_calls == 1
    assert result.clock_advance_count == 1
    assert result.global_step_count == 1
    assert result.platform_profit_totals == {
        "P1": pytest.approx(0.0),
        "P2": pytest.approx(0.0),
    }
    assert result.action_reward_totals == {
        "P1": pytest.approx(-10.0),
        "P2": pytest.approx(-10.0),
    }
    assert result.platform_reward_totals == result.action_reward_totals
    report = result.profit_report_dict()
    assert report["economic_profit_totals"] == {
        "P1": pytest.approx(0.0),
        "P2": pytest.approx(0.0),
    }
    assert report["decision_outcome_score_totals"] == {
        "P1": pytest.approx(-10.0),
        "P2": pytest.approx(-10.0),
    }
    telemetry = result.telemetry_dict(agents=agents)
    assert telemetry["action_mix"]["P1"] == {
        "local_count": 0,
        "wait_count": 1,
        "release_count": 0,
        "decision_count": 1,
        "release_rate": 0.0,
    }
    assert report["economic_profit_totals"]["P1"] != (
        report["decision_outcome_score_totals"]["P1"]
    )
    assert {
        platform_id: breakdown.to_dict()
        for platform_id, breakdown
        in result.platform_profit_breakdowns.items()
    } == {
        "P1": {
            "local_utility_amount": 0.0,
            "origin_cross_utility_amount": 0.0,
            "serving_cross_utility_amount": 0.0,
            "dropoff_operational_utility_amount": 0.0,
            "expiry_penalty_amount": 0.0,
            "conflict_penalty_amount": 0.0,
            "terminal_unserved_penalty_amount": -10.0,
        },
        "P2": {
            "local_utility_amount": 0.0,
            "origin_cross_utility_amount": 0.0,
            "serving_cross_utility_amount": 0.0,
            "dropoff_operational_utility_amount": 0.0,
            "expiry_penalty_amount": 0.0,
            "conflict_penalty_amount": 0.0,
            "terminal_unserved_penalty_amount": -10.0,
        },
    }
    assert all(
        len(agent.remembered) == 1
        for agent in agents.values()
    )
    assert events == [
        "select:P1",
        "select:P2",
        "environment:step",
        "validate:P1",
        "validate:P2",
        "remember:P1",
        "remember:P2",
        "optimize:P1",
        "optimize:P2",
    ]
    assert all(
        batch.done
        and batch.next_state is None
        and batch.reward_amount == pytest.approx(0.0)
        and len(batch.items) == 1
        for agent in agents.values()
        for batch in agent.remembered
    )
    assert all(
        agent.selection_parameter_revisions == [0]
        and agent.parameter_revision == 1
        for agent in agents.values()
    )


def test_trainer_stores_one_ordered_replay_record_per_physical_batch() -> None:
    trainer, _, agents, _ = _trainer_stack(
        terminal_reward_amount=0.0,
        parcel_count=2,
        serving_profit_by_platform={"P1": 4.0, "P2": 2.0},
    )

    trainer.run_episode(seed=7, explore=False, learning=True)

    for platform_id, expected_reward in (("P1", 0.2), ("P2", 0.1)):
        assert len(agents[platform_id].remembered) == 1
        replay_batch = agents[platform_id].remembered[0]
        assert tuple(item.parcel_id for item in replay_batch.items) == (
            f"{platform_id}-parcel-1",
            f"{platform_id}-parcel-2",
        )
        assert replay_batch.reward_amount == pytest.approx(expected_reward)
        assert replay_batch.done
        assert replay_batch.next_state is None


def test_serving_profit_enters_the_paper_batch_reward() -> None:
    control, _, control_agents, control_events = _trainer_stack(
        terminal_reward_amount=0.0,
    )
    serving, _, serving_agents, serving_events = _trainer_stack(
        terminal_reward_amount=0.0,
        serving_profit_by_platform={"P2": 3.0},
    )

    control_result = control.run_episode(
        seed=7,
        explore=False,
        learning=True,
    )
    serving_result = serving.run_episode(
        seed=7,
        explore=False,
        learning=True,
    )

    assert control_result.platform_profit_totals == {
        "P1": 0.0,
        "P2": 0.0,
    }
    assert serving_result.platform_profit_totals == {
        "P1": 0.0,
        "P2": 3.0,
    }
    assert (
        serving_result.platform_profit_breakdowns[
            "P2"
        ].serving_cross_utility_amount
        == 3.0
    )
    assert (
        serving_result.action_reward_totals
        == control_result.action_reward_totals
        == {"P1": 0.0, "P2": 0.0}
    )
    assert serving_result.platform_reward_totals == (
        serving_result.action_reward_totals
    )
    assert serving_agents["P1"].remembered == control_agents["P1"].remembered
    assert serving_agents["P2"].remembered[0].reward_amount == pytest.approx(
        3.0 / 20.0
    )
    assert control_agents["P2"].remembered[0].reward_amount == 0.0
    assert {
        platform_id: agent.selected_inputs
        for platform_id, agent in serving_agents.items()
    } == {
        platform_id: agent.selected_inputs
        for platform_id, agent in control_agents.items()
    }
    assert serving_events == control_events
    assert serving.global_training_steps == control.global_training_steps
    assert serving.audit_snapshot == control.audit_snapshot
    assert {
        platform_id: agent.parameter_revision
        for platform_id, agent in serving_agents.items()
    } == {
        platform_id: agent.parameter_revision
        for platform_id, agent in control_agents.items()
    }


def test_trainer_exposes_bounded_action_clock_and_outcome_audit() -> None:
    trainer, _, _, _ = _trainer_stack()

    trainer.run_episode(
        seed=7,
        explore=True,
        learning=True,
    )
    audit = trainer.audit_snapshot

    assert audit.episode_count == 1
    assert audit.joint_step_count == 1
    assert audit.clock_advance_count == 1
    assert audit.action_counts == {
        "LOCAL": 0,
        "RELEASE": 0,
        "WAIT": 2,
    }
    assert audit.outcome_counts["terminal_unserved"] == 2
    assert audit.federation_attempt_count == 0
    assert audit.federation_commit_count == 0
    assert trainer.manifest()["process_audit"] == audit.to_dict()


def test_environment_has_no_federated_knowledge_or_model_state() -> None:
    environment_slots = set(Environment.__slots__)

    assert environment_slots.isdisjoint(
        {
            "_federated_embedding",
            "_federated_round_id",
            "_federated_model_version",
            "_federated_server",
            "_federated_clients",
            "_knowledge_embedding",
        }
    )


def test_evaluation_does_not_mutate_replay_or_persistent_history() -> None:
    trainer, _, agents, _ = _trainer_stack()
    history_before = {
        platform_id: trainer.release_history(platform_id)
        for platform_id in agents
    }

    trainer.run_episode(
        seed=9,
        explore=False,
        learning=False,
    )

    assert all(not agent.remembered for agent in agents.values())
    assert {
        platform_id: trainer.release_history(platform_id)
        for platform_id in agents
    } == history_before
    assert trainer.completed_training_episodes == 0


def test_nonterminal_next_state_equals_the_next_actual_action_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_synthetic_bootstrap(
        *_: object,
        **__: object,
    ) -> Mapping[str, EncodedDecisionState]:
        raise AssertionError("trainer must wait for the real next action state")

    monkeypatch.setattr(
        FLTAPlatformPolicy,
        "encode_states",
        reject_synthetic_bootstrap,
    )
    trainer, _, agents, _ = _trainer_stack(
        terminal_after_steps=2,
    )

    trainer.start_episode(
        seed=11,
        explore=False,
        learning=True,
    )
    first_step = trainer.step()

    assert all(
        not first_step.replay_batches_by_platform[platform_id]
        for platform_id in agents
    )
    assert all(
        batch is not None
        for batch in trainer._require_pending_ddqn_batches().values()
    )

    second_step = trainer.step()

    for agent in agents.values():
        first_batch = agent.remembered[0]
        assert first_batch.next_state is not None
        second_action_input = agent.selected_inputs[1]
        assert (
            first_batch.next_state.local_observation
            == second_action_input["local_observation"]
        )
        assert (
            first_batch.next_state.own_release_history
            == second_action_input["own_release_history"]
        )
        assert (
            first_batch.next_state.federated_embedding
            == second_action_input["federated_embedding"]
        )
        assert (
            first_batch.behavior_federated_model_version
            == agent.active_federated_model_version
            == 0
        )
    assert all(
        len(second_step.replay_batches_by_platform[platform_id]) == 2
        for platform_id in agents
    )
    assert all(
        batch is None
        for batch in trainer._require_pending_ddqn_batches().values()
    )
    trainer.finish_episode()


def test_pending_interval_retains_empty_frame_economic_profit() -> None:
    trainer, _, agents, _ = _trainer_stack(
        terminal_after_steps=3,
        decision_presence_by_frame=(True, False, True),
        economic_profit_by_platform_and_step={
            "P1": (1.0, 4.0, 2.0),
            "P2": (0.0, 0.0, 0.0),
        },
    )

    result = trainer.run_episode(seed=11, explore=False, learning=True)

    p1_batches = agents["P1"].remembered
    assert [batch.reward_amount for batch in p1_batches] == pytest.approx(
        (5.0 / 20.0, 2.0 / 20.0)
    )
    assert p1_batches[0].next_state is not None
    assert p1_batches[0].done is False
    assert p1_batches[1].next_state is None
    assert p1_batches[1].done is True
    assert result.platform_profit_totals["P1"] == pytest.approx(7.0)


def test_episode_reconciliation_covers_predecision_empty_and_terminal() -> None:
    trainer, _, agents, _ = _trainer_stack(
        terminal_after_steps=3,
        decision_presence_by_frame=(False, True, False),
        economic_profit_by_platform_and_step={
            "P1": (3.0, 2.0, 4.0),
            "P2": (0.0, 0.0, 0.0),
        },
    )

    result = trainer.run_episode(seed=11, explore=False, learning=True)

    p1_replay_total = sum(
        batch.reward_amount * trainer._config.reward.normalization_scale
        for batch in agents["P1"].remembered
    )
    assert p1_replay_total == pytest.approx(6.0)
    assert (
        trainer._episode_predecision_uncontrolled_profit["P1"]
        == pytest.approx(3.0)
    )
    assert result.finalized_raw_interval_totals["P1"] == pytest.approx(6.0)
    assert (
        result.finalized_normalized_replay_reward_totals["P1"]
        == pytest.approx(6.0 / 20.0)
    )
    assert result.economic_reconciliation_errors == pytest.approx(
        {"P1": 0.0, "P2": 0.0}
    )
    assert result.platform_profit_totals["P1"] == pytest.approx(9.0)


def test_trainer_rejects_mixed_context_versions_before_any_action() -> None:
    trainer, _, agents, _ = _trainer_stack()
    observations = trainer.start_episode(
        seed=13,
        explore=False,
        learning=True,
    )
    builds = {
        platform_id: trainer._flta.build_context_with_evidence(
            observation=observation,
            own_release_history=trainer.release_history(
                platform_id
            ),
        )
        for platform_id, observation in observations.items()
    }
    p2 = builds["P2"]
    old_knowledge = p2.context.federated_knowledge
    bad_knowledge = FrozenFederatedKnowledgeBatch(
        frame=old_knowledge.frame,
        platform_id="P2",
        federated_round_id=0,
        federated_model_version=1,
        embeddings_by_parcel_id={
            parcel_id: FrozenFederatedEmbedding(
                federated_round_id=0,
                federated_model_version=1,
                values=embedding.values,
            )
            for parcel_id, embedding
            in old_knowledge.embeddings_by_parcel_id.items()
        },
    )
    builds["P2"] = FLTAContextBuild(
        context=PolicyDecisionContext(
            raw_environment_observation=(
                p2.context.raw_environment_observation
            ),
            own_release_history=p2.context.own_release_history,
            federated_knowledge=bad_knowledge,
        ),
        authorized_features_by_parcel_id={},
    )

    with pytest.raises(ValueError, match="mix federated"):
        trainer._validate_context_barrier(
            builds,
            next(iter(observations.values())).frame,
        )

    assert all(not agent.selected_inputs for agent in agents.values())


class _FederatedFeatureEncoder:
    def __init__(self, platform_id: str) -> None:
        self.platform_id = platform_id

    def encode(self, **_: object) -> tuple[float, ...]:
        return (0.2, 0.8)


def _pairwise_providers(
    platform_ids: tuple[str, ...],
) -> dict[str, HMACPairwiseKeyProvider]:
    shared = b"trainer-test-shared-secret".ljust(32, b"!")
    return {
        platform_id: HMACPairwiseKeyProvider(
            platform_id=platform_id,
            provider_name="trainer-test",
            shared_secrets_by_peer_id={
                peer_id: shared
                for peer_id in platform_ids
                if peer_id != platform_id
            },
        )
        for platform_id in platform_ids
    }


def _federated_trainer_stack(
    *,
    secure_aggregation_enabled: bool = True,
    cpu_workers: int = 1,
) -> tuple[
    MultiPlatformTrainer,
    _OneStepEnvironment,
    dict[str, _TrainerAgent],
    dict[str, FederatedClient],
    dict[str, HMACPairwiseKeyProvider],
]:
    base = ExperimentConfig()
    mode = (
        FLTAMode.PRIVATE_DP_FL_MASKED
        if secure_aggregation_enabled
        else FLTAMode.PRIVATE_DP_FL_CLEAR
    )
    config = replace(
        base,
        flta_mode=mode,
        regions=replace(base.regions, region_count=1),
        privacy=replace(base.privacy, location_landmark_count=1),
        simulation=replace(base.simulation, platform_num=2),
        dataset=replace(
            base.dataset,
            active_regions_per_platform=1,
        ),
        ddqn=replace(
            base.ddqn,
            local_feature_dim=2,
            release_history_dim=2,
            federated_embedding_dim=1,
        ),
        federated=replace(
            base.federated,
            enabled=True,
            secure_aggregation_enabled=secure_aggregation_enabled,
            participant_platform_ids=("P1", "P2"),
            round_interval_episodes=1,
            local_epochs=1,
            shared_input_dim=2,
            shared_hidden_dims=(3,),
            shared_embedding_dim=1,
            secure_min_contributors=2,
            pairwise_mask_provider_name="trainer-test",
        ),
        training=replace(base.training, cpu_workers=cpu_workers),
    )
    config.validate()
    events: list[str] = []
    agents = {
        platform_id: _TrainerAgent(platform_id, events)
        for platform_id in config.platform_ids
    }
    providers = (
        _pairwise_providers(config.platform_ids)
        if secure_aggregation_enabled
        else {}
    )
    server = FederatedServer(
        config=config.federated,
        initialization_seed=1,
    )
    initial = server.snapshot()
    clients = {
        platform_id: FederatedClient(
            platform_id=platform_id,
            config=config.federated,
            initial_broadcast=initial,
            initialization_seed=10 + index,
            pairwise_key_provider=providers.get(platform_id),
        )
        for index, platform_id in enumerate(config.platform_ids)
    }
    registries = {
        platform_id: object()
        for platform_id in config.platform_ids
    }
    services = FLTAEnvironmentServices(
        mode=mode,
        platform_ids=config.platform_ids,
        global_region_ids=frozenset(("R1",)),
        local_matchers={
            platform_id: _Matcher(platform_id)
            for platform_id in config.platform_ids
        },
        release_sanitizers={
            platform_id: _Sanitizer(
                platform_id,
                registries[platform_id],
                location_privacy_mode="obfuscated",
            )
            for platform_id in config.platform_ids
        },
        cross_bidders={
            platform_id: _Bidder(
                platform_id,
                registries[platform_id],
                bid_privacy_mode="dp",
            )
            for platform_id in config.platform_ids
        },
        auctioneer=_Auction(),
        serving_quality_provider=_Quality(),
    )
    flta = FLTA(
        config=config,
        ddqn_agents=agents,
        local_observation_encoders={
            platform_id: _TrainerEncoder(platform_id)
            for platform_id in config.platform_ids
        },
        authorized_feature_encoders={
            platform_id: _FederatedFeatureEncoder(platform_id)
            for platform_id in config.platform_ids
        },
        federated_clients=clients,
        environment_services=services,
    )
    environment = _OneStepEnvironment(
        config.platform_ids,
        events,
        config_fingerprint=config.checkpoint_fingerprint(),
    )
    trainer = MultiPlatformTrainer(
        config=config,
        environment=environment,  # type: ignore[arg-type]
        flta=flta,
        ddqn_agents=agents,  # type: ignore[arg-type]
        federated_server=server,
        federated_clients=clients,
    )
    return trainer, environment, agents, clients, providers


def _cross_sample(platform_id: str) -> CrossValueOutcomeSample:
    return CrossValueOutcomeSample(
        platform_id=platform_id,
        authorized_features=(0.2, 0.8),
        normalized_origin_utility=0.4,
    )


def test_federation_contributor_barrier_aborts_before_mask_and_keeps_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trainer, environment, _, _, _ = _federated_trainer_stack()
    trainer._cross_samples["P1"].append(_cross_sample("P1"))
    mask_calls = 0
    original = HMACPairwiseKeyProvider.derive_mask

    def derive_spy(
        provider: HMACPairwiseKeyProvider,
        **kwargs: object,
    ) -> object:
        nonlocal mask_calls
        mask_calls += 1
        return original(provider, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        HMACPairwiseKeyProvider,
        "derive_mask",
        derive_spy,
    )

    result = trainer.run_federation_round()

    assert result.committed is False
    assert result.reason == "insufficient_contributors"
    assert result.sample_counts == {"P1": 1, "P2": 0}
    assert mask_calls == 0
    assert trainer.cross_sample_count("P1") == 1
    assert trainer.cross_sample_count("P2") == 0
    assert environment.clock_advance_count == 0


def test_cleartext_ablation_still_uses_readiness_barrier() -> None:
    trainer, environment, _, _, _ = _federated_trainer_stack(
        secure_aggregation_enabled=False,
    )
    trainer._cross_samples["P1"].append(_cross_sample("P1"))

    result = trainer.run_federation_round()

    assert result.committed is True
    assert result.sample_counts == {"P1": 1, "P2": 0}
    assert result.model_version == 1
    assert environment.clock_advance_count == 0


def test_parallel_federated_local_training_uses_platform_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trainer, _, _, clients, _ = _federated_trainer_stack(
        secure_aggregation_enabled=False,
        cpu_workers=2,
    )
    for platform_id in ("P1", "P2"):
        trainer._cross_samples[platform_id].append(
            _cross_sample(platform_id)
        )
    barrier = threading.Barrier(2)
    thread_ids: list[int] = []
    for client in clients.values():
        original = client.train_local

        def train_local(
            samples: tuple[CrossValueOutcomeSample, ...],
            *,
            original: object = original,
        ) -> object:
            barrier.wait(timeout=3)
            thread_ids.append(threading.get_ident())
            return original(samples)  # type: ignore[operator]

        monkeypatch.setattr(client, "train_local", train_local)

    result = trainer.run_federation_round()

    assert result.committed is True
    assert len(set(thread_ids)) == 2
    trainer.close()


def test_successful_federation_is_clock_free_and_activates_next_episode() -> None:
    trainer, environment, agents, clients, _ = (
        _federated_trainer_stack()
    )
    for platform_id in ("P1", "P2"):
        trainer._cross_samples[platform_id].append(
            _cross_sample(platform_id)
        )

    result = trainer.run_federation_round()

    assert result.committed is True
    assert result.model_version == 1
    assert environment.clock_advance_count == 0
    assert all(
        client.active_model_version == 0
        and client.pending_model_version == 1
        for client in clients.values()
    )
    assert all(
        trainer.cross_sample_count(platform_id) == 0
        for platform_id in ("P1", "P2")
    )

    trainer.start_episode(
        seed=17,
        explore=False,
        learning=True,
    )

    assert all(
        client.active_model_version == 1
        and not client.has_pending_activation
        for client in clients.values()
    )
    assert all(
        agent.active_federated_model_version == 1
        for agent in agents.values()
    )


def test_configured_federation_runs_only_after_episode_terminal() -> None:
    trainer, environment, _, _, _ = _federated_trainer_stack()
    for platform_id in ("P1", "P2"):
        trainer._cross_samples[platform_id].append(
            _cross_sample(platform_id)
        )

    episode = trainer.run_episode(
        seed=31,
        explore=False,
        learning=True,
    )

    assert episode.federation_result is not None
    assert episode.federation_result.committed is True
    assert episode.clock_advance_count == 1
    assert environment.clock_advance_count == 1
    assert trainer.episode_active is False


def test_trainer_checkpoint_round_trip_restores_next_episode_sequence(
    tmp_path: Path,
) -> None:
    trainer, _, agents, _ = _trainer_stack()
    trainer.run_episode(seed=19, learning=True, explore=False)
    checkpoint_path = tmp_path / "trainer.pt"

    trainer.save_checkpoint(checkpoint_path)
    checkpoint = trainer.load_checkpoint_file(checkpoint_path)

    assert isinstance(checkpoint, TrainerCheckpoint)
    assert checkpoint.completed_training_episodes == 1
    assert checkpoint.global_training_steps == 1
    fresh, _, fresh_agents, _ = _trainer_stack()
    fresh.load_checkpoint_state(checkpoint)
    observations = fresh.start_episode(
        seed=23,
        learning=True,
        explore=False,
    )

    assert fresh.completed_training_episodes == 1
    assert fresh.global_training_steps == 1
    assert {
        observation.frame.episode_id
        for observation in observations.values()
    } == {"episode-2"}
    assert {
        platform_id: len(agent.remembered)
        for platform_id, agent in fresh_agents.items()
    } == {
        platform_id: len(agent.remembered)
        for platform_id, agent in agents.items()
    }


@pytest.mark.parametrize(
    "invalid_schema_version",
    (True, 3),
    ids=("bool", "unknown"),
)
def test_trainer_checkpoint_revalidates_schema_before_state_mutation(
    invalid_schema_version: object,
) -> None:
    source, _, _, _ = _trainer_stack()
    source.run_episode(seed=19, learning=True, explore=False)
    checkpoint = source.checkpoint_state()
    object.__setattr__(
        checkpoint,
        "schema_version",
        invalid_schema_version,
    )
    fresh, _, fresh_agents, _ = _trainer_stack()

    with pytest.raises(ValueError, match="trainer checkpoint schema"):
        fresh.load_checkpoint_state(checkpoint)

    assert fresh.completed_training_episodes == 0
    assert fresh.global_training_steps == 0
    assert all(not agent.remembered for agent in fresh_agents.values())


def test_trainer_checkpoint_rejects_legacy_lineage_before_state_mutation() -> None:
    source, _, _, _ = _trainer_stack()
    source.run_episode(seed=19, learning=True, explore=False)
    checkpoint = source.checkpoint_state()
    object.__setattr__(checkpoint, "mechanism_lineage", "legacy")
    fresh, _, fresh_agents, _ = _trainer_stack()

    with pytest.raises(
        ValueError,
        match="legacy checkpoint-config version 2; target version 3; start a new run",
    ):
        fresh.load_checkpoint_state(checkpoint)

    assert fresh.completed_training_episodes == 0
    assert fresh.global_training_steps == 0
    assert all(not agent.remembered for agent in fresh_agents.values())


def test_trainer_checkpoint_file_rejects_missing_legacy_lineage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trainer, _, _, _ = _trainer_stack()
    checkpoint = trainer.checkpoint_state()
    object.__delattr__(checkpoint, "mechanism_lineage")
    target = tmp_path / "legacy-trainer.pt"
    monkeypatch.setattr(
        "training.Trainer.torch.load",
        lambda *_args, **_kwargs: checkpoint,
    )

    with pytest.raises(
        ValueError,
        match="legacy checkpoint-config version 2; target version 3; start a new run",
    ):
        MultiPlatformTrainer.load_checkpoint_file(target)


@pytest.mark.parametrize(
    "invalid_schema_version",
    (True, 3),
    ids=("bool", "unknown"),
)
def test_trainer_checkpoint_file_revalidates_deserialized_schema(
    tmp_path: Path,
    invalid_schema_version: object,
) -> None:
    trainer, _, _, _ = _trainer_stack()
    checkpoint = trainer.checkpoint_state()
    object.__setattr__(
        checkpoint,
        "schema_version",
        invalid_schema_version,
    )
    target = tmp_path / "invalid-trainer.pt"
    torch.save(checkpoint, target)

    with pytest.raises(ValueError, match="trainer checkpoint schema"):
        MultiPlatformTrainer.load_checkpoint_file(target)


@pytest.mark.parametrize(
    "invalid_schema_version",
    (_MISSING, True, 0, 3),
    ids=("missing", "bool", "zero", "unknown"),
)
def test_trainer_preflights_nested_ddqn_schema_before_any_restore(
    invalid_schema_version: object,
) -> None:
    source, _, _, _ = _trainer_stack()
    source.run_episode(seed=19, learning=True, explore=False)
    checkpoint = source.checkpoint_state()
    ddqn_states = {
        platform_id: dict(state)
        for platform_id, state
        in checkpoint.ddqn_states_by_platform.items()
    }
    if invalid_schema_version is _MISSING:
        del ddqn_states["P2"]["schema_version"]
    else:
        ddqn_states["P2"]["schema_version"] = invalid_schema_version
    object.__setattr__(
        checkpoint,
        "ddqn_states_by_platform",
        ddqn_states,
    )

    fresh, environment, agents, _ = _trainer_stack()
    environment_before = environment.quiescent_checkpoint_state()
    agents_before = {
        platform_id: agent.checkpoint_state()
        for platform_id, agent in agents.items()
    }
    histories_before = {
        platform_id: history.checkpoint_state()
        for platform_id, history in fresh._histories.items()
    }
    cross_samples_before = {
        platform_id: tuple(samples)
        for platform_id, samples in fresh._cross_samples.items()
    }

    with pytest.raises(ValueError, match="DDQN checkpoint schema"):
        fresh.load_checkpoint_state(checkpoint)

    assert environment.quiescent_checkpoint_state() == environment_before
    assert {
        platform_id: agent.checkpoint_state()
        for platform_id, agent in agents.items()
    } == agents_before
    assert {
        platform_id: history.checkpoint_state()
        for platform_id, history in fresh._histories.items()
    } == histories_before
    assert {
        platform_id: tuple(samples)
        for platform_id, samples in fresh._cross_samples.items()
    } == cross_samples_before
    assert fresh.completed_training_episodes == 0
    assert fresh.global_training_steps == 0


def test_trainer_checkpoint_allows_monitoring_toggle() -> None:
    source, _, _, _ = _trainer_stack(
        tensorboard_enabled=False,
    )
    source.run_episode(seed=19, learning=True, explore=False)
    checkpoint = source.checkpoint_state()
    resumed, _, _, _ = _trainer_stack(
        tensorboard_enabled=True,
    )

    resumed.load_checkpoint_state(checkpoint)

    assert resumed.completed_training_episodes == 1
    assert resumed.global_training_steps == 1

    legacy_fingerprint = source.manifest()["config_fingerprint"]
    legacy_checkpoint = replace(
        checkpoint,
        config_fingerprint=legacy_fingerprint,
        environment=replace(
            checkpoint.environment,
            config_fingerprint=legacy_fingerprint,
        ),
    )
    legacy_resumed, _, _, _ = _trainer_stack(
        tensorboard_enabled=True,
    )

    with pytest.raises(ValueError, match="trainer checkpoint config differs"):
        legacy_resumed.load_checkpoint_state(legacy_checkpoint)

    assert legacy_resumed.completed_training_episodes == 0
    assert legacy_resumed.global_training_steps == 0


def test_trainer_checkpoint_is_rejected_during_an_episode() -> None:
    trainer, _, _, _ = _trainer_stack()
    trainer.start_episode(
        seed=29,
        learning=True,
        explore=False,
    )

    with pytest.raises(RuntimeError, match="episode boundary"):
        trainer.checkpoint_state()


def test_manifest_has_complete_deterministic_seed_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provenance = {
        "commit": "a" * 40,
        "dirty": True,
    }
    monkeypatch.setattr(
        "training.Trainer.source_control_provenance",
        lambda: dict(provenance),
    )
    trainer, _, _, _ = _trainer_stack()

    first = trainer.manifest()
    second = trainer.manifest()

    assert first == second
    resolved_config_fingerprint = trainer._config.snapshot_fingerprint()
    assert first["schema_version"] == 5
    assert first["config_fingerprint"] == resolved_config_fingerprint
    assert (
        first["resolved_config_fingerprint"]
        == resolved_config_fingerprint
    )
    assert first["behavior_versions"] == {
        "mechanism_lineage": "update-0811-staged",
        "auction_mechanism": "versioned-auction-v2",
        "reward_schema": 2,
        "profit_report_schema": 2,
        "authorized_fl_feature_schema": 2,
        "ddqn_checkpoint_schema": 3,
        "data_split_manifest_schema": 1,
        "experiment_manifest_schema": 7,
        "trainer_manifest_schema": 6,
    }
    assert first["source_control"] == provenance
    assert first["config_resolution"] == {
        "schema_version": 1,
        "source": {
            "kind": "programmatic",
            "content_sha256": None,
        },
        "overrides": [],
        "resolved_config_fingerprint": resolved_config_fingerprint,
        "resolved_config": trainer._config.to_snapshot_dict(),
        "derived": {"total_parcels": 250},
    }
    assert first["data_splits"] == {"status": "not_configured"}
    assert len(first["manifest_fingerprint"]) == 64
    assert len(first["seed_audit"]) == len(tuple(SeedDomain)) * 3
    serialized = str(first).lower()
    assert "private_key" not in serialized
    assert "shared_secret" not in serialized
    target = trainer.write_manifest(tmp_path / "manifest.json")
    assert target.read_text(encoding="utf-8").endswith("\n")
    assert '"seed_audit"' in target.read_text(encoding="utf-8")


def test_trainer_manifest_deeply_freezes_configured_data_splits() -> None:
    data_splits: dict[str, object] = {
        "schema_version": 1,
        "algorithm_version": "source-files-first-semantic-guard-v1",
        "active_role": "train",
        "splits": {
            "train": {
                "source_ids": ["order_20161101"],
                "partition_fingerprint": "a" * 64,
            }
        },
        "overlap_audit": {
            "source_id_overlap_count": 0,
            "canonical_id_overlap_count": 0,
            "semantic_id_overlap_count": 0,
        },
        "fingerprint": "b" * 64,
    }
    expected = json.loads(json.dumps(data_splits))
    trainer, _, _, _ = _trainer_stack(
        data_splits_manifest=data_splits,
    )

    first = trainer.manifest()
    data_splits["active_role"] = "test"
    splits = data_splits["splits"]
    assert isinstance(splits, dict)
    train = splits["train"]
    assert isinstance(train, dict)
    source_ids = train["source_ids"]
    assert isinstance(source_ids, list)
    source_ids.append("mutated-by-caller")
    first_data_splits = first["data_splits"]
    assert isinstance(first_data_splits, dict)
    first_data_splits["active_role"] = "validation"

    second = trainer.manifest()

    assert second["data_splits"] == expected
    assert "data_splits" not in {
        field.name for field in fields(TrainerCheckpoint)
    }


@pytest.mark.parametrize(
    ("data_splits", "error"),
    (
        ({"schema_version": 2}, "data split manifest schema"),
        (
            {"schema_version": 1, "invalid": float("nan")},
            "JSON-safe",
        ),
        (
            {"schema_version": 1, "invalid": {"not-a-string-key": {1: 2}}},
            "string keys",
        ),
    ),
)
def test_trainer_rejects_invalid_data_split_manifests(
    data_splits: Mapping[str, object],
    error: str,
) -> None:
    with pytest.raises((TypeError, ValueError), match=error):
        _trainer_stack(data_splits_manifest=data_splits)


def test_trainer_federation_resume_rotates_security_epoch(
    tmp_path: Path,
) -> None:
    trainer, _, _, _, _ = _federated_trainer_stack()
    old_server = trainer._federated_server
    assert old_server is not None
    old_public_key = (
        old_server.snapshot().round_authorization_public_key
    )
    checkpoint = trainer.checkpoint_state()
    checkpoint_path = tmp_path / "federated-trainer.pt"
    trainer.save_checkpoint(checkpoint_path)

    resumed_server, resumed_clients = (
        MultiPlatformTrainer.resume_federation_components(
            config=trainer._config,
            checkpoint=checkpoint,
            pairwise_key_providers=_pairwise_providers(
                trainer._config.platform_ids
            ),
        )
    )

    assert (
        resumed_server.snapshot().round_authorization_public_key
        != old_public_key
    )
    assert set(resumed_clients) == {"P1", "P2"}
    checkpoint_bytes = checkpoint_path.read_bytes()
    assert b"trainer-test-shared-secret" not in checkpoint_bytes

    template, fresh_environment, fresh_agents, _, _ = (
        _federated_trainer_stack()
    )
    resumed_flta = FLTA(
        config=trainer._config,
        ddqn_agents=fresh_agents,
        local_observation_encoders={
            platform_id: _TrainerEncoder(platform_id)
            for platform_id in trainer._config.platform_ids
        },
        authorized_feature_encoders={
            platform_id: _FederatedFeatureEncoder(platform_id)
            for platform_id in trainer._config.platform_ids
        },
        federated_clients=resumed_clients,
        environment_services=template._flta.environment_services,
    )
    resumed_trainer = MultiPlatformTrainer(
        config=trainer._config,
        environment=fresh_environment,  # type: ignore[arg-type]
        flta=resumed_flta,
        ddqn_agents=fresh_agents,  # type: ignore[arg-type]
        federated_server=resumed_server,
        federated_clients=resumed_clients,
    )

    resumed_trainer.load_checkpoint_state(
        checkpoint,
        federation_already_resumed=True,
    )

    assert resumed_trainer.completed_training_episodes == 0
    exposed = old_server.begin_round()
    retried = resumed_server.begin_round()
    assert exposed is not None and retried is not None
    assert exposed.round_id == retried.round_id
    assert exposed.round_nonce != retried.round_nonce


class _TTYBuffer(io.StringIO):
    def isatty(self) -> bool:
        return True


class _NonTTYBuffer(io.StringIO):
    def isatty(self) -> bool:
        return False


class _FakeBar:
    created = 0
    instances: list[_FakeBar] = []

    def __init__(self, **_: object) -> None:
        type(self).created += 1
        type(self).instances.append(self)
        self.updates: list[int] = []
        self.refresh_count = 0
        self.closed = False
        self.postfixes: list[dict[str, object]] = []

    def update(self, amount: int) -> None:
        self.updates.append(amount)

    def set_postfix(
        self,
        values: Mapping[str, object],
        *,
        refresh: bool,
    ) -> None:
        assert refresh is False
        self.postfixes.append(dict(values))

    def refresh(self) -> None:
        self.refresh_count += 1

    def close(self) -> None:
        self.closed = True


def test_one_training_run_constructs_exactly_one_tqdm(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import training.utils.ProgressUtils as progress_module

    _FakeBar.created = 0
    _FakeBar.instances = []
    monkeypatch.setattr(progress_module, "tqdm", _FakeBar)
    trainer, environment, _, _ = _trainer_stack(
        total_episodes=3,
    )

    run = trainer.train(
        progress_stream=_TTYBuffer(),
        event_log_path=tmp_path / "training.jsonl",
        manifest_path=tmp_path / "manifest.json",
    )

    assert _FakeBar.created == 1
    assert sum(_FakeBar.instances[0].updates) == 3
    assert run.training_episodes_run == 3
    assert environment.step_calls == 3


def test_training_uses_detached_validation_runner_without_reusing_train_world(
    tmp_path: Path,
) -> None:
    validation_calls: list[tuple[TrainerCheckpoint, int]] = []
    validation_environments: list[_OneStepEnvironment] = []

    def run_validation(
        checkpoint: TrainerCheckpoint,
        seed: int,
    ) -> EpisodeTrainingResult:
        validation_calls.append((checkpoint, seed))
        detached, environment, _, _ = _trainer_stack()
        validation_environments.append(environment)
        return detached.run_episode(
            seed=seed,
            explore=False,
            learning=False,
        )

    trainer, train_environment, _, _ = _trainer_stack(
        total_episodes=2,
        checkpoint_interval_episodes=50,
        evaluation_interval_episodes=1,
        validation_runner=run_validation,
    )

    run = trainer.train(
        progress_stream=_NonTTYBuffer(),
        event_log_path=tmp_path / "training.jsonl",
        manifest_path=tmp_path / "manifest.json",
    )

    assert run.evaluation_episodes_run == 6
    assert len(validation_calls) == 6
    assert train_environment.step_calls == 2
    assert all(environment.step_calls == 1 for environment in validation_environments)
    assert trainer.audit_snapshot.episode_count == 2
    assert tuple(
        checkpoint.completed_training_episodes
        for checkpoint, _ in validation_calls
    ) == (1, 1, 1, 2, 2, 2)
    expected_panel = tuple(
        trainer._config.derive_seed(SeedDomain.EVALUATION, stream_index=index)
        for index in (0, 1, 2)
    )
    assert tuple(seed for _, seed in validation_calls) == expected_panel * 2


def test_training_schedule_reuses_bar_for_eval_and_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import training.utils.ProgressUtils as progress_module

    _FakeBar.created = 0
    _FakeBar.instances = []
    monkeypatch.setattr(progress_module, "tqdm", _FakeBar)
    trainer, environment, _, _ = _trainer_stack(
        total_episodes=2,
        checkpoint_interval_episodes=1,
        evaluation_interval_episodes=1,
    )
    log_path = tmp_path / "events.jsonl"

    run = trainer.train(
        progress_stream=_TTYBuffer(),
        event_log_path=log_path,
        manifest_path=tmp_path / "manifest.json",
        checkpoint_dir=tmp_path / "checkpoints",
    )

    assert _FakeBar.created == 1
    assert environment.step_calls == 4
    assert run.training_episodes_run == 2
    assert run.evaluation_episodes_run == 2
    assert len(run.checkpoint_paths) == 2
    records = tuple(
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
    )
    events = tuple(record["event"] for record in records)
    assert events.count("episode_completed") == 2
    assert events.count("evaluation_completed") == 2
    assert events.count("checkpoint_saved") == 2
    assert run.platform_profit_totals == {
        "P1": pytest.approx(-20.0),
        "P2": pytest.approx(-20.0),
    }
    assert run.action_reward_totals == run.platform_profit_totals
    assert run.platform_reward_totals == run.action_reward_totals
    completed = next(
        record
        for record in reversed(records)
        if record["event"] == "training_completed"
    )
    assert completed["platform_profit_totals"] == {
        "P1": -20.0,
        "P2": -20.0,
    }
    assert completed["action_reward_totals"] == {
        "P1": -20.0,
        "P2": -20.0,
    }
    assert completed["platform_reward_totals"] == (
        completed["action_reward_totals"]
    )
    assert completed["deprecated_aliases"] == {
        "platform_reward_totals": "action_reward_totals"
    }
    manifest = json.loads(
        run.manifest_path.read_text(encoding="utf-8")
    )
    assert manifest["schema_version"] == 5
    assert manifest["execution"]["platform_profit_totals"] == (
        completed["platform_profit_totals"]
    )
    assert manifest["execution"]["platform_profit_breakdowns"] == (
        completed["platform_profit_breakdowns"]
    )
    assert manifest["execution"]["action_reward_totals"] == (
        completed["action_reward_totals"]
    )


def test_only_progress_utils_imports_tqdm_and_components_do_not_print() -> None:
    project_root = Path(__file__).resolve().parents[2]
    imported_tqdm: list[Path] = []
    forbidden_calls: list[tuple[Path, int, str]] = []
    for package in ("env", "flta", "baseline", "training"):
        for path in (project_root / package).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    if any(alias.name == "tqdm" for alias in node.names):
                        imported_tqdm.append(path)
                elif isinstance(node, ast.ImportFrom):
                    if node.module == "tqdm":
                        imported_tqdm.append(path)
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id == "print":
                        forbidden_calls.append((path, node.lineno, "print"))
                    if (
                        isinstance(node.func, ast.Attribute)
                        and node.func.attr in {"write", "StreamHandler"}
                        and (
                            isinstance(node.func.value, ast.Name)
                            and node.func.value.id in {"tqdm", "logging"}
                        )
                    ):
                        forbidden_calls.append(
                            (path, node.lineno, node.func.attr)
                        )

    assert set(imported_tqdm) == {
        project_root / "training/utils/ProgressUtils.py"
    }
    assert forbidden_calls == []


def test_tty_updates_use_carriage_return_without_per_update_newline() -> None:
    stream = _TTYBuffer()
    progress = TerminalProgress(
        total=2,
        enabled=True,
        min_interval_s=0.0,
        stream=stream,
    )

    progress.advance(postfix={"episode": 1})
    progress.advance(postfix={"episode": 2})
    before_close = stream.getvalue()
    progress.close()

    assert "\r" in before_close
    assert "\n" not in before_close


def test_non_tty_disables_live_bar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import training.utils.ProgressUtils as progress_module

    def forbidden_tqdm(**_: object) -> object:
        raise AssertionError("non-TTY output must not construct tqdm")

    monkeypatch.setattr(progress_module, "tqdm", forbidden_tqdm)

    with TerminalProgress(
        total=2,
        enabled=True,
        min_interval_s=0.0,
        stream=_NonTTYBuffer(),
    ) as progress:
        progress.advance()
        progress.advance()

    assert progress.current == 2


def test_stage_reporter_uses_tqdm_write_mode_and_preserves_jsonl(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import training.utils.ProgressUtils as progress_module

    stream = _TTYBuffer()
    log_path = tmp_path / "stages.jsonl"
    times = iter((10.0, 10.25))
    write_mode_streams: list[object] = []

    def capture_external_write_mode(*, file: object) -> object:
        write_mode_streams.append(file)
        return nullcontext()

    monkeypatch.setattr(
        progress_module.tqdm,
        "external_write_mode",
        capture_external_write_mode,
    )

    with JsonlEventLogger(log_path) as event_log:
        reporter = StageReporter(
            enabled=True,
            stream=stream,
            event_log=event_log,
            clock=lambda: next(times),
        )
        with reporter.stage("graph_load", nodes=3):
            pass

    lines = stream.getvalue().splitlines()
    records = tuple(
        json.loads(line)
        for line in log_path.read_text(
            encoding="utf-8"
        ).splitlines()
    )
    assert lines[0].startswith("[START] graph_load")
    assert lines[1].startswith("[DONE] graph_load elapsed_s=0.250000")
    assert write_mode_streams == [stream, stream]
    assert tuple(record["status"] for record in records) == (
        "start",
        "done",
    )
    assert all(record["stage_id"] == "graph_load" for record in records)


def test_exception_path_final_refreshes_and_closes_bar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import training.utils.ProgressUtils as progress_module

    _FakeBar.created = 0
    _FakeBar.instances = []
    monkeypatch.setattr(progress_module, "tqdm", _FakeBar)

    with pytest.raises(RuntimeError, match="boom"):
        with TerminalProgress(
            total=2,
            enabled=True,
            min_interval_s=10.0,
            stream=_TTYBuffer(),
        ) as progress:
            progress.advance()
            raise RuntimeError("boom")

    bar = _FakeBar.instances[0]
    assert bar.refresh_count >= 1
    assert bar.closed is True
    assert bar.postfixes[-1]["status"] == "failed"


def test_progress_min_interval_uses_monotonic_throttling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import training.utils.ProgressUtils as progress_module

    _FakeBar.created = 0
    _FakeBar.instances = []
    monkeypatch.setattr(progress_module, "tqdm", _FakeBar)
    times = iter((0.0, 0.1, 0.3, 0.3))

    progress = TerminalProgress(
        total=3,
        enabled=True,
        min_interval_s=0.2,
        stream=_TTYBuffer(),
        clock=lambda: next(times),
    )
    progress.advance()
    progress.advance()
    progress.advance()
    progress.close()

    assert _FakeBar.instances[0].updates == [1, 2]


def test_jsonl_event_logger_writes_details_without_console_handler(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "events.jsonl"

    with JsonlEventLogger(log_path) as logger:
        logger.emit("episode_completed", episode=1, reward=2.5)
        logger.emit("checkpoint_saved", path="checkpoint.pt")

    records = tuple(
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
    )
    assert records == (
        {
            "episode": 1,
            "event": "episode_completed",
            "reward": 2.5,
        },
        {
            "event": "checkpoint_saved",
            "path": "checkpoint.pt",
        },
    )


class _FakeSummaryWriter:
    def __init__(self) -> None:
        self.scalars: list[tuple[str, float, int]] = []
        self.flush_count = 0
        self.closed = False

    def add_scalar(
        self,
        tag: str,
        scalar_value: float,
        global_step: int,
    ) -> None:
        self.scalars.append(
            (tag, float(scalar_value), global_step)
        )

    def flush(self) -> None:
        self.flush_count += 1

    def close(self) -> None:
        self.closed = True


def test_tensorboard_logger_is_lazy_when_disabled(
    tmp_path: Path,
) -> None:
    import training.utils.ProgressUtils as progress_module

    logger_type = getattr(
        progress_module,
        "TensorBoardMetricLogger",
        None,
    )
    assert logger_type is not None

    def forbidden_writer_factory(**_: object) -> object:
        raise AssertionError(
            "disabled TensorBoard must not construct a writer"
        )

    with logger_type(
        log_dir=tmp_path / "tensorboard",
        enabled=False,
        flush_secs=10,
        purge_step=1,
        writer_factory=forbidden_writer_factory,
    ) as logger:
        logger.log_training_episode(
            episode=1,
            global_steps=3,
            platform_profit_totals={"P1": 1.0, "P2": 2.0},
            platform_profit_breakdowns={
                "P1": PlatformProfitBreakdown(
                    local_utility_amount=1.0
                ),
                "P2": PlatformProfitBreakdown(
                    serving_cross_utility_amount=2.0
                ),
            },
            action_reward_totals={"P1": 0.5, "P2": 1.5},
            federated_model_version=4,
        )

    assert not (tmp_path / "tensorboard").exists()


def test_tensorboard_logger_writes_stable_episode_tags(
    tmp_path: Path,
) -> None:
    import training.utils.ProgressUtils as progress_module

    logger_type = getattr(
        progress_module,
        "TensorBoardMetricLogger",
        None,
    )
    assert logger_type is not None
    writer = _FakeSummaryWriter()
    factory_calls: list[dict[str, object]] = []

    def writer_factory(**kwargs: object) -> _FakeSummaryWriter:
        factory_calls.append(dict(kwargs))
        return writer

    train_metrics = {
        "P1": PlatformMetricValues(
            action_reward=3.0,
            platform_profit=3.5,
            decision_count=4,
            release_count=1,
            local_utility_amount=2.0,
            origin_cross_utility_amount=1.5,
            serving_cross_utility_amount=0.0,
            dropoff_operational_utility_amount=0.0,
        ),
        "P2": PlatformMetricValues(
            action_reward=-2.0,
            platform_profit=-1.0,
            decision_count=2,
            release_count=2,
            local_utility_amount=0.0,
            origin_cross_utility_amount=0.0,
            serving_cross_utility_amount=0.0,
            dropoff_operational_utility_amount=0.0,
        ),
    }
    eval_metrics = {
        "P1": PlatformMetricValues(
            action_reward=4.0,
            platform_profit=4.0,
            decision_count=2,
            release_count=1,
            local_utility_amount=3.0,
            origin_cross_utility_amount=1.0,
            serving_cross_utility_amount=0.0,
            dropoff_operational_utility_amount=0.0,
        ),
        "P2": PlatformMetricValues(
            action_reward=0.0,
            platform_profit=2.0,
            decision_count=1,
            release_count=0,
            local_utility_amount=0.0,
            origin_cross_utility_amount=0.0,
            serving_cross_utility_amount=2.0,
            dropoff_operational_utility_amount=0.0,
        ),
    }

    with logger_type(
        log_dir=tmp_path / "tensorboard",
        enabled=True,
        flush_secs=7,
        purge_step=2,
        writer_factory=writer_factory,
    ) as logger:
        logger.log_training_episode(
            episode=2,
            global_steps=11,
            platform_profit_totals={"P2": 0.0, "P1": 3.5},
            platform_profit_breakdowns={
                "P1": PlatformProfitBreakdown(
                    local_utility_amount=3.5
                ),
                "P2": PlatformProfitBreakdown(
                    expiry_penalty_amount=-1.0
                ),
            },
            action_reward_totals={"P2": -2.0, "P1": 3.0},
            federated_model_version=5,
            monitoring_metrics_by_platform=train_metrics,
            telemetry={
                "action_mix": {
                    "P1": {
                        "local_count": 2,
                        "wait_count": 1,
                        "release_count": 1,
                        "decision_count": 4,
                        "release_rate": 0.25,
                    }
                },
                "ddqn": {
                    "P1": {
                        "epsilon": 0.5,
                        "exploration_counter": 7,
                        "replay_size": 4,
                        "replay_version_age": 0,
                        "optimization_step": 3,
                        "loss": 0.2,
                        "mean_target": 0.3,
                        "gradient_norm": 0.4,
                        "target_synced": True,
                    }
                },
                "federated": {
                    "active_model_version": 5,
                    "pending_activation": False,
                    "sample_counts": {"P1": 2},
                },
                "economic_interval": {
                    "raw_totals": {"P1": 3.5},
                    "empty_frame_counts": {"P1": 1},
                    "reconciliation_errors": {"P1": 0.0},
                },
            },
        )
        logger.log_evaluation_episode(
            after_episode=2,
            platform_profit_totals={"P2": 2.0, "P1": 4.0},
            platform_profit_breakdowns={
                "P1": PlatformProfitBreakdown(
                    local_utility_amount=4.0
                ),
                "P2": PlatformProfitBreakdown(
                    serving_cross_utility_amount=2.0
                ),
            },
            action_reward_totals={"P2": 0.0, "P1": 4.0},
            monitoring_metrics_by_platform=eval_metrics,
        )
        logger.log_evaluation_steps(
            after_episode=2,
            steps=(train_metrics, eval_metrics),
        )

    assert factory_calls == [
        {
            "log_dir": str(tmp_path / "tensorboard"),
            "flush_secs": 7,
            "purge_step": 2,
        }
    ]
    scalars = {
        (tag, step): value
        for tag, value, step in writer.scalars
    }
    assert scalars[("train/economic_profit/total", 2)] == 3.5
    assert scalars[("train/economic_profit/P1", 2)] == 3.5
    assert scalars[("train/economic_profit/P2", 2)] == 0.0
    assert scalars[
        (
            "train/economic_profit_component/"
            "local_utility_amount/P1",
            2,
        )
    ] == 3.5
    assert scalars[
        (
            "train/economic_profit_component/"
            "expiry_penalty_amount/P2",
            2,
        )
    ] == -1.0
    assert scalars[("train/decision_outcome_score/total", 2)] == 1.0
    assert scalars[("train/decision_outcome_score/P1", 2)] == 3.0
    assert scalars[("train/decision_outcome_score/P2", 2)] == -2.0
    assert scalars[("train/global_steps", 2)] == 11.0
    assert scalars[("train/federated/active_model_version", 2)] == 5.0
    assert scalars[("eval/economic_profit/total", 2)] == 6.0
    assert scalars[
        (
            "eval/economic_profit_component/"
            "serving_cross_utility_amount/P2",
            2,
        )
    ] == 2.0
    assert scalars[("eval/decision_outcome_score/total", 2)] == 4.0
    assert scalars[("train/release_action_rate/P1", 2)] == 0.25
    assert scalars[("train/release_action_rate/ALL", 2)] == 0.5
    assert scalars[("train/origin_cross_revenue_share/P1", 2)] == (
        1.5 / 3.5
    )
    step_prefix = "eval_step/after_episode_000002"
    assert scalars[(f"{step_prefix}/release_action_rate/ALL", 1)] == (
        1.0 / 3.0
    )
    assert scalars[(f"{step_prefix}/decision_outcome_score_increment/ALL", 1)] == 4.0
    assert scalars[(f"{step_prefix}/decision_outcome_score_cumulative/ALL", 1)] == 5.0
    assert scalars[(f"{step_prefix}/economic_profit_cumulative/ALL", 1)] == 8.5
    assert scalars[("train/ddqn/epsilon/P1", 2)] == 0.5
    assert scalars[("train/economic_interval/reconciliation_errors/P1", 2)] == 0.0
    assert not any("action_reward" in tag for tag, _, _ in writer.scalars)
    assert writer.flush_count == 1
    assert writer.closed is True


def test_trainer_writes_real_tensorboard_event_file(
    tmp_path: Path,
) -> None:
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    trainer, _, _, _ = _trainer_stack(
        total_episodes=1,
        evaluation_interval_episodes=1,
        tensorboard_enabled=True,
    )
    log_dir = tmp_path / "tensorboard"

    trainer.train(
        progress_stream=_NonTTYBuffer(),
        event_log_path=tmp_path / "training.jsonl",
        manifest_path=tmp_path / "manifest.json",
        tensorboard_log_dir=log_dir,
    )

    event_files = tuple(log_dir.glob("events.out.tfevents.*"))
    assert len(event_files) == 1
    accumulator = EventAccumulator(str(log_dir))
    accumulator.Reload()
    scalar_tags = set(accumulator.Tags()["scalars"])
    assert {
        "eval/action_reward/P1",
        "eval/action_reward/P2",
        "eval/action_reward_total",
        "eval/platform_profit/P1",
        "eval/platform_profit/P2",
        "eval/platform_profit_total",
        "train/federated_model_version",
        "train/global_steps",
        "train/action_reward/P1",
        "train/action_reward/P2",
        "train/action_reward_total",
        "train/platform_profit/P1",
        "train/platform_profit/P2",
        "train/platform_profit_total",
        "train/release_action_rate/ALL",
        "train/origin_cross_revenue_share/P1",
        "train/cross_economy_revenue_share/P2",
        "eval/release_action_rate/ALL",
        "eval_step/after_episode_000001/action_reward_increment/ALL",
        "eval_step/after_episode_000001/platform_profit_cumulative/P1",
    }.issubset(scalar_tags)
    assert not any("/reward" in tag for tag in scalar_tags)


def test_trainer_writes_plot_artifacts_at_completed_evaluation(
    tmp_path: Path,
) -> None:
    trainer, _, _, _ = _trainer_stack(
        total_episodes=1,
        evaluation_interval_episodes=1,
        plot_enabled=True,
    )
    plot_dir = tmp_path / "plots"

    trainer.train(
        progress_stream=_NonTTYBuffer(),
        event_log_path=tmp_path / "training.jsonl",
        manifest_path=tmp_path / "manifest.json",
        tensorboard_log_dir=tmp_path / "tensorboard",
        plot_dir=plot_dir,
    )

    assert (plot_dir / "train_episode_metrics.csv").is_file()
    assert (plot_dir / "train_action_reward_by_episode.png").is_file()
    assert (
        plot_dir / "eval_after_episode_000001_step_metrics.csv"
    ).is_file()
    assert (
        plot_dir
        / "eval_after_episode_000001_cross_economy_revenue_share_by_step.png"
    ).is_file()


def test_tensorboard_resume_purges_metrics_after_checkpoint(
    tmp_path: Path,
) -> None:
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    log_dir = tmp_path / "tensorboard"
    trainer, _, _, _ = _trainer_stack(
        total_episodes=2,
        checkpoint_interval_episodes=1,
        tensorboard_enabled=True,
    )
    first = trainer.train(
        progress_stream=_NonTTYBuffer(),
        event_log_path=tmp_path / "first.jsonl",
        manifest_path=tmp_path / "first-manifest.json",
        checkpoint_dir=tmp_path / "first-checkpoints",
        tensorboard_log_dir=log_dir,
    )
    checkpoint = trainer.load_checkpoint_file(
        first.checkpoint_paths[0]
    )
    resumed, _, _, _ = _trainer_stack(
        total_episodes=2,
        checkpoint_interval_episodes=1,
        tensorboard_enabled=True,
    )
    resumed.load_checkpoint_state(checkpoint)

    resumed.train(
        progress_stream=_NonTTYBuffer(),
        event_log_path=tmp_path / "resumed.jsonl",
        manifest_path=tmp_path / "resumed-manifest.json",
        checkpoint_dir=tmp_path / "resumed-checkpoints",
        tensorboard_log_dir=log_dir,
    )

    accumulator = EventAccumulator(str(log_dir))
    accumulator.Reload()
    reward_points = accumulator.Scalars("train/action_reward_total")
    assert [point.step for point in reward_points] == [1, 2]
