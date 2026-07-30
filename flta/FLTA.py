"""Thin orchestration for private DDQN, FL knowledge, and auction services.

This module owns episode/version barriers and dependency wiring only.  It does
not advance the environment, calculate bids, sanitize locations, settle an
auction, or train a federated round.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite
from types import MappingProxyType
from typing import Mapping, Protocol

from config import AuctionMechanism, ExperimentConfig, FLTAMode
from env.Domain import (
    Auctioneer,
    CrossBidder,
    DecisionFrameRef,
    FrozenFederatedEmbedding,
    FrozenFederatedKnowledgeBatch,
    LocalMatcher,
    OwnReleaseHistorySnapshot,
    ParcelAction,
    ParcelDecision,
    ParcelDecisionObservation,
    PickupPlanningRequest,
    PlatformActionBatch,
    PlatformObservation,
    PolicyDecisionContext,
    ReleaseSanitizer,
    RouteInsertionOption,
    ServingQualityTracker,
    VehicleSnapshot,
    VehicleStatus,
)
from flta.DDQN import EncodedDecisionState
from flta.CandidateDDQN import CandidateDDQNAgent
from flta.FederatedLearning import neutral_federated_embedding
from flta.FederatedFeatures import (
    TaskFederatedFeatureInput,
    TaskRole,
)
from env.utils.GraphUtils import RoadNetwork
from env.utils.RouteUtils import InsertionPlanner, RouteProjector


_ALL_ACTIONS = (True, True, True)


class DDQNDecisionAgent(Protocol):
    """Minimum private-agent surface used by the orchestration layer."""

    platform_id: str

    @property
    def active_federated_round_id(self) -> int: ...

    @property
    def active_federated_model_version(self) -> int: ...

    def activate_federated_version(
        self,
        *,
        federated_round_id: int,
        federated_model_version: int,
    ) -> None: ...

    def select_action(
        self,
        *,
        local_observation: tuple[float, ...],
        own_release_history: tuple[float, ...],
        federated_embedding: tuple[float, ...],
        action_mask: tuple[bool, bool, bool],
        explore: bool,
    ) -> ParcelAction: ...


class LocalObservationEncoder(Protocol):
    """Platform-private raw-observation encoder injected by the experiment."""

    platform_id: str

    def encode(
        self,
        *,
        pickup: ParcelDecisionObservation,
        observation: PlatformObservation,
    ) -> tuple[float, ...]: ...


class AuthorizedFederatedFeatureEncoder(Protocol):
    """Client-local encoder with no all-platform input surface."""

    platform_id: str

    def encode(
        self,
        *,
        pickup: ParcelDecisionObservation,
        observation: PlatformObservation,
        own_release_history: OwnReleaseHistorySnapshot,
    ) -> tuple[float, ...]: ...


class FederatedKnowledgeClient(Protocol):
    """Minimum personalized cross-value client surface."""

    platform_id: str

    @property
    def federation_enabled(self) -> bool: ...

    @property
    def secure_aggregation_enabled(self) -> bool: ...

    @property
    def active_round_id(self) -> int: ...

    @property
    def active_model_version(self) -> int: ...

    @property
    def has_pending_activation(self) -> bool: ...

    @property
    def pending_round_id(self) -> int | None: ...

    @property
    def pending_model_version(self) -> int | None: ...

    def activate_pending(self) -> None: ...

    def knowledge_embeddings(
        self,
        authorized_features_by_parcel_id: Mapping[
            str,
            tuple[float, ...],
        ],
    ) -> Mapping[str, FrozenFederatedEmbedding]: ...


class ConfiguredLocalObservationEncoder:
    """Route-aware local-state encoder using one private platform snapshot."""

    __slots__ = (
        "_config",
        "_planner",
        "_projector",
        "_route_cache_frame_id",
        "_route_features_by_parcel_id",
        "_road_node_ids",
        "platform_id",
    )

    _BASE_FEATURE_COUNT = 20

    def __init__(
        self,
        *,
        platform_id: str,
        config: ExperimentConfig,
        road_network: RoadNetwork,
    ) -> None:
        _require_id("platform_id", platform_id)
        config.validate()
        if platform_id not in config.platform_ids:
            raise ValueError("local encoder platform is not configured")
        if config.ddqn.local_feature_dim < self._BASE_FEATURE_COUNT:
            raise ValueError(
                "DDQN local_feature_dim is smaller than the production "
                "feature schema"
            )
        self.platform_id = platform_id
        self._config = config
        self._planner = InsertionPlanner(
            road_network,
            insertion_candidate_limit=(
                config.routing.insertion_candidate_limit
            ),
        )
        self._projector = RouteProjector(road_network)
        self._road_node_ids = road_network.node_id_set
        self._route_cache_frame_id: str | None = None
        self._route_features_by_parcel_id: dict[
            str, tuple[float, float, float, float, float, float]
        ] = {}

    def encode(
        self,
        *,
        pickup: ParcelDecisionObservation,
        observation: PlatformObservation,
    ) -> tuple[float, ...]:
        _validate_private_inputs(
            platform_id=self.platform_id,
            pickup=pickup,
            observation=observation,
        )
        time_features = _parcel_time_features(
            pickup=pickup,
            observation=observation,
            config=self._config,
        )
        vehicles = observation.vehicles
        fleet = self._config.ev.for_platform(self.platform_id)
        vehicle_count = len(vehicles)
        idle_fraction = _fraction(
            sum(
                vehicle.status is VehicleStatus.IDLE
                for vehicle in vehicles
            ),
            vehicle_count,
        )
        returning_fraction = _fraction(
            sum(
                vehicle.status is VehicleStatus.RETURNING
                for vehicle in vehicles
            ),
            vehicle_count,
        )
        mean_load_fraction = _mean(
            tuple(
                vehicle.load_count / vehicle.max_capacity
                for vehicle in vehicles
            )
        )
        mean_spare_fraction = _mean(
            tuple(
                (
                    vehicle.max_capacity - vehicle.load_count
                )
                / vehicle.max_capacity
                for vehicle in vehicles
            )
        )
        mean_route_size = _mean(
            tuple(
                float(len(vehicle.route_stops))
                for vehicle in vehicles
            )
        )
        queue_total = sum(
            queue.queued_dropoff_count
            for queue in observation.station_queues
        )
        nonempty_queue_fraction = _fraction(
            sum(
                queue.queued_dropoff_count > 0
                for queue in observation.station_queues
            ),
            len(observation.station_queues),
        )
        route_features = self._route_features(
            pickup=pickup,
            observation=observation,
        )
        base = (
            *time_features,
            _normalized_pickup_fare(pickup, self._config),
            pickup.capacity_units / fleet.vehicle_capacity,
            len(observation.waiting_pickups)
            / max(
                1,
                self._config.dataset.pickup_count_per_platform,
            ),
            vehicle_count
            / fleet.vehicles_per_platform,
            idle_fraction,
            returning_fraction,
            mean_load_fraction,
            mean_spare_fraction,
            mean_route_size,
            queue_total
            / max(
                1,
                self._config.dataset.dropoff_count_per_platform,
            ),
            nonempty_queue_fraction,
            *route_features,
        )
        return _pad_features(
            base,
            self._config.ddqn.local_feature_dim,
            name="local observation",
        )

    def _route_features(
        self,
        *,
        pickup: ParcelDecisionObservation,
        observation: PlatformObservation,
    ) -> tuple[float, float, float, float, float, float]:
        frame_id = observation.frame.decision_frame_id
        if frame_id != self._route_cache_frame_id:
            self._route_cache_frame_id = frame_id
            self._route_features_by_parcel_id.clear()
        cached = self._route_features_by_parcel_id.get(
            pickup.parcel_id
        )
        if cached is not None:
            return cached
        if pickup.road_node_id not in self._road_node_ids:
            raise ValueError("pickup road node is outside the road network")
        ranked_vehicles: list[
            tuple[float, str, VehicleSnapshot]
        ] = []
        for vehicle in observation.vehicles:
            if (
                vehicle.current_road_node_id
                not in self._road_node_ids
                or any(
                    stop.road_node_id not in self._road_node_ids
                    for stop in vehicle.route_stops
                )
            ):
                continue
            distance_km = (
                self._projector.current_to_node_distance_km(
                    vehicle=vehicle,
                    target_node_id=pickup.road_node_id,
                )
            )
            if distance_km is not None:
                ranked_vehicles.append(
                    (
                        distance_km,
                        vehicle.vehicle_id,
                        vehicle,
                    )
                )
        ranked_vehicles.sort(key=lambda item: (item[0], item[1]))
        candidate_vehicles = tuple(
            item[2]
            for item in ranked_vehicles[
                : self._config.routing.candidate_ev_limit
            ]
        )
        request = PickupPlanningRequest(
            parcel_id=pickup.parcel_id,
            origin_platform_id=pickup.origin_platform_id,
            road_node_id=pickup.road_node_id,
            arrival_time_s=pickup.arrival_time_s,
            deadline_s=pickup.deadline_s,
            capacity_units=pickup.capacity_units,
        )
        best_option: RouteInsertionOption | None = None
        feasible_vehicle_count = 0
        for vehicle in candidate_vehicles:
            vehicle_options = self._planner.enumerate_feasible(
                parcel=request,
                vehicle=vehicle,
                current_time_s=(
                    observation.frame.current_time_s
                ),
            )
            if not vehicle_options:
                continue
            feasible_vehicle_count += 1
            vehicle_best = min(
                vehicle_options,
                key=_insertion_priority,
            )
            if (
                best_option is None
                or _insertion_priority(vehicle_best)
                < _insertion_priority(best_option)
            ):
                best_option = vehicle_best
        distance_scale = self._config.ev.for_platform(
            self.platform_id
        ).service_radius_km
        deadline_scale = self._config.parcel.pickup_deadline_max_s
        features = (
            float(bool(ranked_vehicles)),
            (
                ranked_vehicles[0][0] / distance_scale
                if ranked_vehicles
                else 0.0
            ),
            _fraction(
                feasible_vehicle_count,
                len(observation.vehicles),
            ),
            float(best_option is not None),
            (
                best_option.extra_distance_km / distance_scale
                if best_option is not None
                else 0.0
            ),
            (
                (
                    pickup.deadline_s
                    - best_option.projected_pickup_time_s
                )
                / deadline_scale
                if best_option is not None
                else 0.0
            ),
        )
        self._route_features_by_parcel_id[
            pickup.parcel_id
        ] = features
        return features


class ConfiguredAuthorizedFeatureEncoder:
    """Non-location FL inputs from own state/history only.

    Region information is deliberately omitted here so policy inference does
    not consume or publish a location-obfuscation query for WAIT/LOCAL.  A
    future region-aware encoder must implement the same private interface.
    """

    __slots__ = ("_config", "_local_encoder", "platform_id")

    _BASE_FEATURE_COUNT = 14

    def __init__(
        self,
        *,
        platform_id: str,
        config: ExperimentConfig,
        local_encoder: ConfiguredLocalObservationEncoder | None = None,
    ) -> None:
        _require_id("platform_id", platform_id)
        config.validate()
        if platform_id not in config.platform_ids:
            raise ValueError(
                "authorized feature encoder platform is not configured"
            )
        if (
            config.federated.shared_input_dim
            < self._BASE_FEATURE_COUNT
        ):
            raise ValueError(
                "federated shared_input_dim is smaller than the production "
                "feature schema"
            )
        self.platform_id = platform_id
        self._config = config
        self._local_encoder = local_encoder

    def encode(
        self,
        *,
        pickup: ParcelDecisionObservation,
        observation: PlatformObservation,
        own_release_history: OwnReleaseHistorySnapshot,
    ) -> tuple[float, ...]:
        _validate_private_inputs(
            platform_id=self.platform_id,
            pickup=pickup,
            observation=observation,
        )
        if own_release_history.platform_id != self.platform_id:
            raise ValueError(
                "authorized feature input identities differ"
            )
        if (
            len(own_release_history.normalized_features)
            != self._config.ddqn.release_history_dim
        ):
            raise ValueError(
                "release history dimension differs from configuration"
            )
        route_features = (
            None
            if self._local_encoder is None
            else self._local_encoder._route_features(
                pickup=pickup,
                observation=observation,
            )
        )
        bucket_size = (
            self._config.federated.authorized_time_bucket_size_s
        )
        bucket_time_s = self._config.simulation.start_time_s + (
            (
                observation.frame.current_time_s
                - self._config.simulation.start_time_s
            )
            // bucket_size
            * bucket_size
        )
        history = own_release_history.normalized_features
        return TaskFederatedFeatureInput(
            role=TaskRole.ORIGIN,
            normalized_deadline_slack=_unit_interval(
                (pickup.deadline_s - bucket_time_s)
                / self._config.parcel.pickup_deadline_max_s
            ),
            local_feasible_ev_ratio=(
                None
                if route_features is None
                else _unit_interval(route_features[2])
            ),
            normalized_local_min_incremental_distance=(
                None
                if route_features is None
                else _unit_interval(route_features[4])
            ),
            normalized_local_min_incremental_time=(
                None
                if route_features is None
                else _unit_interval(
                    route_features[4]
                    * self._config.ev.for_platform(
                        self.platform_id
                    ).service_radius_km
                    / self._config.ev.for_platform(
                        self.platform_id
                    ).speed_km_per_s
                    / self._config.parcel.pickup_deadline_max_s
                )
            ),
            own_similar_history_success_rate=(
                _unit_interval(history[1])
                if len(history) > 1
                else None
            ),
            normalized_own_similar_history_return=(
                _unit_interval(0.5 + 0.5 * history[5])
                if len(history) > 5
                else None
            ),
        ).encode(
            self._config.federated.shared_input_dim
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class AuthorizedFederatedFeatures:
    """Client-local, parcel-bound features allowed into cross-value learning."""

    frame: DecisionFrameRef
    platform_id: str
    parcel_id: str
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        _require_id("platform_id", self.platform_id)
        _require_id("parcel_id", self.parcel_id)
        copied = tuple(float(value) for value in self.values)
        if not copied or any(not isfinite(value) for value in copied):
            raise ValueError(
                "authorized federated features must be finite and non-empty"
            )
        object.__setattr__(self, "values", copied)


@dataclass(frozen=True, slots=True, kw_only=True)
class FLTAContextBuild:
    """Policy context plus exact client-local FL training evidence."""

    context: PolicyDecisionContext
    authorized_features_by_parcel_id: Mapping[
        str,
        AuthorizedFederatedFeatures,
    ]

    def __post_init__(self) -> None:
        observation = self.context.raw_environment_observation
        copied: dict[str, AuthorizedFederatedFeatures] = {}
        for parcel_id, evidence in sorted(
            self.authorized_features_by_parcel_id.items()
        ):
            _require_id("parcel_id", parcel_id)
            if (
                not isinstance(evidence, AuthorizedFederatedFeatures)
                or evidence.parcel_id != parcel_id
                or evidence.platform_id != observation.platform_id
                or evidence.frame != observation.frame
            ):
                raise ValueError(
                    "authorized evidence contradicts policy context"
                )
            copied[parcel_id] = evidence
        waiting_ids = frozenset(
            pickup.parcel_id
            for pickup in observation.waiting_pickups
        )
        if copied and frozenset(copied) != waiting_ids:
            raise ValueError(
                "authorized evidence must cover every waiting pickup"
            )
        object.__setattr__(
            self,
            "authorized_features_by_parcel_id",
            MappingProxyType(copied),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class FLTABehaviorLock:
    """Behavior model version frozen for one complete episode."""

    environment_id: str
    episode_id: str
    federated_round_id: int
    federated_model_version: int
    explore: bool

    def __post_init__(self) -> None:
        _require_id("environment_id", self.environment_id)
        _require_id("episode_id", self.episode_id)
        _require_nonnegative_int(
            "federated_round_id",
            self.federated_round_id,
        )
        _require_nonnegative_int(
            "federated_model_version",
            self.federated_model_version,
        )
        if not isinstance(self.explore, bool):
            raise ValueError("explore must be bool")


@dataclass(frozen=True, slots=True, kw_only=True)
class FLTAEnvironmentServices:
    """Complete mode-checked service bundle consumed by ``Environment``."""

    mode: FLTAMode
    platform_ids: tuple[str, ...]
    global_region_ids: frozenset[str]
    local_matchers: Mapping[str, LocalMatcher]
    release_sanitizers: Mapping[str, ReleaseSanitizer]
    cross_bidders: Mapping[str, CrossBidder]
    auctioneer: Auctioneer
    serving_quality_tracker: ServingQualityTracker

    def __post_init__(self) -> None:
        if not isinstance(self.mode, FLTAMode):
            raise ValueError("environment service mode must be a FLTAMode")
        platform_ids = tuple(self.platform_ids)
        if (
            not platform_ids
            or len(set(platform_ids)) != len(platform_ids)
        ):
            raise ValueError(
                "environment services require unique platform IDs"
            )
        for platform_id in platform_ids:
            _require_id("platform_id", platform_id)
        object.__setattr__(self, "platform_ids", platform_ids)
        global_region_ids = frozenset(self.global_region_ids)
        if not global_region_ids:
            raise ValueError(
                "environment services require global Region IDs"
            )
        for region_id in global_region_ids:
            _require_id("region_id", region_id)
        object.__setattr__(
            self,
            "global_region_ids",
            global_region_ids,
        )
        local_matchers = _freeze_platform_components(
            "local matchers",
            self.local_matchers,
            platform_ids,
        )
        release_sanitizers = _freeze_platform_components(
            "release sanitizers",
            self.release_sanitizers,
            platform_ids,
        )
        cross_bidders = _freeze_platform_components(
            "cross bidders",
            self.cross_bidders,
            platform_ids,
        )
        for platform_id in platform_ids:
            _require_callable(
                "local matcher",
                local_matchers[platform_id],
                "plan",
            )
            sanitizer = release_sanitizers[platform_id]
            bidder = cross_bidders[platform_id]
            _require_callable(
                "release sanitizer",
                sanitizer,
                "sanitize",
            )
            _require_callable(
                "cross bidder",
                bidder,
                "build_intents",
            )
            if (
                getattr(sanitizer, "location_privacy_mode", None)
                != self.mode.location_privacy_mode
            ):
                raise ValueError(
                    "release sanitizer location privacy mode differs "
                    "from FLTA mode"
                )
            if (
                self.mode.location_privacy_mode == "region_only"
                and getattr(
                    sanitizer,
                    "global_region_ids",
                    None,
                )
                != global_region_ids
            ):
                raise ValueError(
                    "region-only sanitizer must cover every global Region"
                )
            if (
                getattr(bidder, "bid_privacy_mode", None)
                != self.mode.bid_privacy_mode
            ):
                raise ValueError(
                    "cross bidder privacy mode differs from FLTA mode"
                )
            if getattr(bidder, "enabled", None) is not True:
                raise ValueError(
                    "every FLTA mode requires an enabled cross bidder"
                )
            if (
                getattr(bidder, "supported_region_ids", None)
                != global_region_ids
            ):
                raise ValueError(
                    "every cross bidder must cover every global Region"
                )
            sanitizer_registry = getattr(
                sanitizer,
                "token_registry",
                None,
            )
            if (
                sanitizer_registry is None
                or sanitizer_registry
                is not getattr(bidder, "token_registry", None)
            ):
                raise ValueError(
                    "origin sanitizer and bidder must share one token registry"
                )
        sanitizer_registries = tuple(
            id(
                getattr(
                    release_sanitizers[platform_id],
                    "token_registry",
                )
            )
            for platform_id in platform_ids
        )
        if len(set(sanitizer_registries)) != len(sanitizer_registries):
            raise ValueError(
                "platforms cannot share a private token registry"
            )
        _require_callable("auctioneer", self.auctioneer, "settle")
        for method_name in ("reset", "snapshot", "advance"):
            _require_callable(
                "serving quality tracker",
                self.serving_quality_tracker,
                method_name,
            )
        object.__setattr__(self, "local_matchers", local_matchers)
        object.__setattr__(
            self,
            "release_sanitizers",
            release_sanitizers,
        )
        object.__setattr__(self, "cross_bidders", cross_bidders)

    def environment_kwargs(self) -> dict[str, object]:
        """Return the exact service arguments expected by ``Environment``."""
        return {
            "local_matchers": self.local_matchers,
            "release_sanitizers": self.release_sanitizers,
            "cross_bidders": self.cross_bidders,
            "auctioneer": self.auctioneer,
            "serving_quality_tracker": self.serving_quality_tracker,
        }


class FLTAPlatformPolicy:
    """One platform's private behavior policy under an episode lock."""

    __slots__ = (
        "_active_lock",
        "_agent",
        "_encoder",
        "_last_decision_frame_id",
        "_last_states_by_parcel_id",
        "platform_id",
    )

    def __init__(
        self,
        *,
        platform_id: str,
        agent: DDQNDecisionAgent,
        encoder: LocalObservationEncoder,
    ) -> None:
        _require_id("platform_id", platform_id)
        if (
            getattr(agent, "platform_id", None) != platform_id
            or getattr(encoder, "platform_id", None) != platform_id
        ):
            raise ValueError(
                "FLTA policy dependencies belong to another platform"
            )
        self.platform_id = platform_id
        self._agent = agent
        self._encoder = encoder
        self._active_lock: FLTABehaviorLock | None = None
        self._last_decision_frame_id: str | None = None
        self._last_states_by_parcel_id: Mapping[
            str,
            EncodedDecisionState,
        ] = MappingProxyType({})

    def decide(
        self,
        context: PolicyDecisionContext,
    ) -> PlatformActionBatch:
        lock = self._require_context_lock(context)
        observation = context.raw_environment_observation
        states = self.encode_states(context)
        ordered_states = tuple(states.items())
        batch_selector = getattr(
            self._agent,
            "select_actions_batch",
            None,
        )
        if callable(batch_selector):
            actions = tuple(
                batch_selector(
                    tuple(state for _, state in ordered_states),
                    explore=lock.explore,
                )
            )
            if (
                len(actions) != len(ordered_states)
                or any(
                    not isinstance(action, ParcelAction)
                    for action in actions
                )
            ):
                raise TypeError(
                    "DDQN batch selector returned invalid actions"
                )
        else:
            actions = tuple(
                self._agent.select_action(
                    local_observation=state.local_observation,
                    own_release_history=state.own_release_history,
                    federated_embedding=state.federated_embedding,
                    action_mask=state.action_mask,
                    explore=lock.explore,
                )
                for _, state in ordered_states
            )
        decisions: list[ParcelDecision] = []
        for (parcel_id, _), action in zip(
            ordered_states,
            actions,
            strict=True,
        ):
            if not isinstance(action, ParcelAction):
                raise TypeError("DDQN agent returned an invalid action")
            decisions.append(
                ParcelDecision(
                    parcel_id=parcel_id,
                    action=action,
                )
            )
        self._last_decision_frame_id = (
            observation.frame.decision_frame_id
        )
        self._last_states_by_parcel_id = MappingProxyType(
            dict(states)
        )
        return PlatformActionBatch(
            frame=observation.frame,
            platform_id=self.platform_id,
            decisions=tuple(decisions),
        )

    def encode_states(
        self,
        context: PolicyDecisionContext,
    ) -> Mapping[str, EncodedDecisionState]:
        """Purely encode a frame without selecting actions or consuming RNG."""
        lock = self._require_context_lock(context)
        observation = context.raw_environment_observation
        states: dict[str, EncodedDecisionState] = {}
        for pickup in sorted(
            observation.waiting_pickups,
            key=lambda item: (
                item.deadline_s,
                item.arrival_time_s,
                item.parcel_id,
            ),
        ):
            local_observation = tuple(
                float(value)
                for value in self._encoder.encode(
                    pickup=pickup,
                    observation=observation,
                )
            )
            embedding = (
                context.federated_knowledge.embedding_for(
                    pickup.parcel_id
                )
            )
            states[pickup.parcel_id] = EncodedDecisionState(
                platform_id=self.platform_id,
                local_observation=local_observation,
                own_release_history=(
                    context.own_release_history.normalized_features
                ),
                federated_embedding=embedding.values,
                action_mask=_ALL_ACTIONS,
                environment_time_s=observation.frame.current_time_s,
                decision_frame_id=(
                    observation.frame.decision_frame_id
                ),
                behavior_federated_round_id=(
                    lock.federated_round_id
                ),
                behavior_federated_model_version=(
                    lock.federated_model_version
                ),
            )
        return MappingProxyType(states)

    def encoded_state_for(
        self,
        *,
        decision_frame_id: str,
        parcel_id: str,
    ) -> EncodedDecisionState:
        """Expose frozen behavior evidence to the synchronous trainer."""
        if decision_frame_id != self._last_decision_frame_id:
            raise ValueError("encoded state belongs to another frame")
        try:
            return self._last_states_by_parcel_id[parcel_id]
        except KeyError as error:
            raise KeyError(
                f"no encoded state for parcel {parcel_id!r}"
            ) from error

    def _activate(self, lock: FLTABehaviorLock) -> None:
        if self._active_lock is not None:
            raise RuntimeError("FLTA policy episode is already active")
        self._active_lock = lock
        self._last_decision_frame_id = None
        self._last_states_by_parcel_id = MappingProxyType({})

    def _deactivate(self, episode_id: str) -> None:
        if (
            self._active_lock is None
            or self._active_lock.episode_id != episode_id
        ):
            raise ValueError("FLTA policy episode identity differs")
        self._active_lock = None
        self._last_decision_frame_id = None
        self._last_states_by_parcel_id = MappingProxyType({})

    def _require_context_lock(
        self,
        context: PolicyDecisionContext,
    ) -> FLTABehaviorLock:
        lock = self._active_lock
        if lock is None:
            raise RuntimeError("FLTA policy has no active episode")
        observation = context.raw_environment_observation
        knowledge = context.federated_knowledge
        if (
            context.platform_id != self.platform_id
            or observation.frame.environment_id != lock.environment_id
            or observation.frame.episode_id != lock.episode_id
        ):
            raise ValueError("policy context is outside the episode lock")
        if (
            knowledge.federated_round_id
            != lock.federated_round_id
            or knowledge.federated_model_version
            != lock.federated_model_version
        ):
            raise ValueError(
                "policy context uses another federated behavior version"
            )
        return lock


class FLTA:
    """Own all private policies and synchronize episode behavior versions."""

    __slots__ = (
        "_active_lock",
        "_authorized_feature_encoders",
        "_candidate_agents",
        "_config",
        "_ddqn_agents",
        "_environment_services",
        "_federated_clients",
        "_policies",
    )

    def __init__(
        self,
        *,
        config: ExperimentConfig,
        ddqn_agents: Mapping[str, DDQNDecisionAgent],
        local_observation_encoders: Mapping[
            str,
            LocalObservationEncoder,
        ],
        authorized_feature_encoders: Mapping[
            str,
            AuthorizedFederatedFeatureEncoder,
        ],
        federated_clients: Mapping[
            str,
            FederatedKnowledgeClient,
        ],
        environment_services: FLTAEnvironmentServices,
        candidate_agents: Mapping[
            str, CandidateDDQNAgent
        ] | None = None,
    ) -> None:
        config.validate()
        platform_ids = config.platform_ids
        if (
            environment_services.mode is not config.flta_mode
            or environment_services.platform_ids != platform_ids
            or len(environment_services.global_region_ids)
            != config.regions.region_count
        ):
            raise ValueError(
                "FLTA environment services differ from configuration"
            )
        agents = _freeze_platform_components(
            "DDQN agents",
            ddqn_agents,
            platform_ids,
        )
        candidate_enabled = (
            config.auction.mechanism
            is AuctionMechanism.CONTRIBUTION_AWARE_V1
        )
        supplied_candidate_agents = candidate_agents or {}
        if candidate_enabled:
            candidates = _freeze_platform_components(
                "candidate DDQN agents",
                supplied_candidate_agents,
                platform_ids,
            )
        else:
            if supplied_candidate_agents:
                raise ValueError(
                    "paper baseline cannot receive candidate DDQN agents"
                )
            candidates = MappingProxyType({})
        encoders = _freeze_platform_components(
            "local observation encoders",
            local_observation_encoders,
            platform_ids,
        )
        if config.flta_mode.federation_enabled:
            authorized_encoders = _freeze_platform_components(
                "authorized federated feature encoders",
                authorized_feature_encoders,
                platform_ids,
            )
            clients = _freeze_platform_components(
                "federated clients",
                federated_clients,
                platform_ids,
            )
            for client in clients.values():
                if (
                    getattr(client, "federation_enabled", None)
                    is not True
                    or getattr(
                        client,
                        "secure_aggregation_enabled",
                        None,
                    )
                    is not (
                        config.flta_mode
                        .secure_aggregation_enabled
                    )
                ):
                    raise ValueError(
                        "federated client capability differs "
                        "from FLTA mode"
                    )
        else:
            if federated_clients or authorized_feature_encoders:
                raise ValueError(
                    "no-FL mode cannot receive federated components"
                )
            clients = MappingProxyType({})
            authorized_encoders = MappingProxyType({})
        self._config = config
        self._ddqn_agents = agents
        self._candidate_agents = candidates
        self._authorized_feature_encoders = authorized_encoders
        self._federated_clients = clients
        self._environment_services = environment_services
        self._policies = MappingProxyType(
            {
                platform_id: FLTAPlatformPolicy(
                    platform_id=platform_id,
                    agent=agents[platform_id],
                    encoder=encoders[platform_id],
                )
                for platform_id in platform_ids
            }
        )
        self._active_lock: FLTABehaviorLock | None = None

    @property
    def environment_services(self) -> FLTAEnvironmentServices:
        return self._environment_services

    @property
    def episode_active(self) -> bool:
        return self._active_lock is not None

    @property
    def behavior_lock(self) -> FLTABehaviorLock:
        if self._active_lock is None:
            raise RuntimeError("FLTA has no active episode")
        return self._active_lock

    def policy_for(self, platform_id: str) -> FLTAPlatformPolicy:
        try:
            return self._policies[platform_id]
        except KeyError as error:
            raise KeyError(f"unknown platform {platform_id!r}") from error

    @property
    def candidate_agents(
        self,
    ) -> Mapping[str, CandidateDDQNAgent]:
        return self._candidate_agents

    def begin_episode(
        self,
        *,
        environment_id: str,
        episode_id: str,
        explore: bool,
    ) -> FLTABehaviorLock:
        if self._active_lock is not None:
            raise RuntimeError("an FLTA episode is already active")
        _require_id("environment_id", environment_id)
        _require_id("episode_id", episode_id)
        if not isinstance(explore, bool):
            raise ValueError("explore must be bool")
        round_id, model_version = self._prepare_behavior_version()
        lock = FLTABehaviorLock(
            environment_id=environment_id,
            episode_id=episode_id,
            federated_round_id=round_id,
            federated_model_version=model_version,
            explore=explore,
        )
        for agent in self._ddqn_agents.values():
            agent.activate_federated_version(
                federated_round_id=round_id,
                federated_model_version=model_version,
            )
        for agent in self._candidate_agents.values():
            agent.begin_episode(
                environment_id=environment_id,
                episode_id=episode_id,
                explore=explore,
                federated_round_id=round_id,
                federated_model_version=model_version,
            )
        for policy in self._policies.values():
            policy._activate(lock)
        self._active_lock = lock
        return lock

    def build_context(
        self,
        *,
        observation: PlatformObservation,
        own_release_history: OwnReleaseHistorySnapshot,
    ) -> PolicyDecisionContext:
        return self.build_context_with_evidence(
            observation=observation,
            own_release_history=own_release_history,
        ).context

    def build_context_with_evidence(
        self,
        *,
        observation: PlatformObservation,
        own_release_history: OwnReleaseHistorySnapshot,
    ) -> FLTAContextBuild:
        """Build a context and retain its exact authorized FL inputs."""
        lock = self.behavior_lock
        if (
            observation.platform_id not in self._policies
            or observation.frame.environment_id != lock.environment_id
            or observation.frame.episode_id != lock.episode_id
        ):
            raise ValueError("observation is outside the active episode")
        if own_release_history.platform_id != observation.platform_id:
            raise ValueError(
                "release history and observation identities differ"
            )
        if (
            len(own_release_history.normalized_features)
            != self._config.ddqn.release_history_dim
        ):
            raise ValueError(
                "release history dimension differs from configuration"
            )
        pickup_ids = frozenset(
            pickup.parcel_id for pickup in observation.waiting_pickups
        )
        embeddings: dict[str, FrozenFederatedEmbedding] = {}
        feature_records: dict[str, AuthorizedFederatedFeatures] = {}
        if self._config.flta_mode.federation_enabled:
            encoder = self._authorized_feature_encoders[
                observation.platform_id
            ]
            feature_records = {
                pickup.parcel_id: AuthorizedFederatedFeatures(
                    frame=observation.frame,
                    platform_id=observation.platform_id,
                    parcel_id=pickup.parcel_id,
                    values=encoder.encode(
                        pickup=pickup,
                        observation=observation,
                        own_release_history=own_release_history,
                    ),
                )
                for pickup in sorted(
                    observation.waiting_pickups,
                    key=lambda item: item.parcel_id,
                )
            }
            client = self._federated_clients[
                observation.platform_id
            ]
            if (
                client.active_round_id != lock.federated_round_id
                or client.active_model_version
                != lock.federated_model_version
            ):
                raise RuntimeError(
                    "federated client version changed during episode"
                )
            for feature_record in feature_records.values():
                if (
                    len(feature_record.values)
                    != self._config.federated.shared_input_dim
                ):
                    raise ValueError(
                        "authorized feature dimension differs "
                        "from configuration"
                    )
            encoded_batch = client.knowledge_embeddings(
                {
                    parcel_id: record.values
                    for parcel_id, record in feature_records.items()
                }
            )
            if frozenset(encoded_batch) != pickup_ids:
                raise ValueError(
                    "federated client returned a mismatched parcel batch"
                )
            for parcel_id, embedding in encoded_batch.items():
                self._validate_embedding(embedding, lock)
                embeddings[parcel_id] = embedding
        else:
            neutral = neutral_federated_embedding(
                self._config.federated
            )
            embeddings = {
                parcel_id: neutral for parcel_id in sorted(pickup_ids)
            }
        knowledge = FrozenFederatedKnowledgeBatch(
            frame=observation.frame,
            platform_id=observation.platform_id,
            federated_round_id=lock.federated_round_id,
            federated_model_version=lock.federated_model_version,
            embeddings_by_parcel_id=embeddings,
        )
        return FLTAContextBuild(
            context=PolicyDecisionContext(
                raw_environment_observation=observation,
                own_release_history=own_release_history,
                federated_knowledge=knowledge,
            ),
            authorized_features_by_parcel_id=feature_records,
        )

    def end_episode(self, *, episode_id: str) -> None:
        lock = self.behavior_lock
        if lock.episode_id != episode_id:
            raise ValueError("episode identity differs")
        for policy in self._policies.values():
            policy._deactivate(episode_id)
        for agent in self._candidate_agents.values():
            agent.end_episode(episode_id)
        self._active_lock = None

    def _prepare_behavior_version(self) -> tuple[int, int]:
        if not self._config.flta_mode.federation_enabled:
            self._validate_agent_target(0, 0)
            return (0, 0)
        clients = tuple(self._federated_clients.values())
        pending_flags = tuple(
            client.has_pending_activation for client in clients
        )
        if any(pending_flags) and not all(pending_flags):
            raise ValueError(
                "federated pending activation is not platform-atomic"
            )
        if all(pending_flags):
            pending_versions = {
                (
                    getattr(client, "pending_round_id", None),
                    getattr(client, "pending_model_version", None),
                )
                for client in clients
            }
            if (
                len(pending_versions) != 1
                or None in next(iter(pending_versions))
            ):
                raise ValueError(
                    "federated clients do not share one pending version"
                )
            target_round_id, target_model_version = next(
                iter(pending_versions)
            )
            assert target_round_id is not None
            assert target_model_version is not None
            self._validate_agent_target(
                target_round_id,
                target_model_version,
            )
            for client in clients:
                client.activate_pending()
        active_versions = {
            (client.active_round_id, client.active_model_version)
            for client in clients
        }
        if len(active_versions) != 1:
            raise ValueError(
                "federated clients must share the same active version"
            )
        round_id, model_version = next(iter(active_versions))
        self._validate_agent_target(round_id, model_version)
        return (round_id, model_version)

    def _validate_agent_target(
        self,
        round_id: int,
        model_version: int,
    ) -> None:
        for agent in self._ddqn_agents.values():
            if (
                agent.active_federated_round_id > round_id
                or agent.active_federated_model_version > model_version
            ):
                raise ValueError(
                    "DDQN behavior version cannot move backward"
                )

    def _validate_embedding(
        self,
        embedding: FrozenFederatedEmbedding,
        lock: FLTABehaviorLock,
    ) -> None:
        if (
            embedding.federated_round_id
            != lock.federated_round_id
            or embedding.federated_model_version
            != lock.federated_model_version
            or len(embedding.values)
            != self._config.ddqn.federated_embedding_dim
        ):
            raise ValueError(
                "federated embedding differs from behavior lock/config"
            )


def _freeze_platform_components(
    name: str,
    components: Mapping[str, object],
    platform_ids: tuple[str, ...],
) -> Mapping[str, object]:
    expected = frozenset(platform_ids)
    if frozenset(components) != expected:
        raise ValueError(f"{name} must cover exactly all platforms")
    copied = {
        platform_id: components[platform_id]
        for platform_id in platform_ids
    }
    for platform_id, component in copied.items():
        if getattr(component, "platform_id", None) != platform_id:
            raise ValueError(f"{name} key and component identity differ")
    if len({id(component) for component in copied.values()}) != len(copied):
        raise ValueError(f"{name} cannot alias components across platforms")
    return MappingProxyType(copied)


def _insertion_priority(
    option: RouteInsertionOption,
) -> tuple[float, float, str, int]:
    return (
        option.extra_distance_km,
        option.projected_pickup_time_s,
        option.vehicle_id,
        option.insertion_index,
    )


def _require_callable(
    component_name: str,
    component: object,
    method_name: str,
) -> None:
    if not callable(getattr(component, method_name, None)):
        raise TypeError(
            f"{component_name} must implement {method_name}()"
        )


def _validate_private_inputs(
    *,
    platform_id: str,
    pickup: ParcelDecisionObservation,
    observation: PlatformObservation,
) -> None:
    if (
        observation.platform_id != platform_id
        or pickup.origin_platform_id != platform_id
    ):
        raise ValueError("private feature input identities differ")


def _parcel_time_features(
    *,
    pickup: ParcelDecisionObservation,
    observation: PlatformObservation,
    config: ExperimentConfig,
) -> tuple[float, float, float]:
    current_time_s = observation.frame.current_time_s
    current_progress = _current_time_feature(observation, config)
    if (
        pickup.arrival_time_s > current_time_s
        or pickup.deadline_s < current_time_s
    ):
        raise ValueError(
            "feature encoder received a future or expired pickup"
        )
    horizon_s = (
        config.simulation.end_time_s
        - config.simulation.start_time_s
    )
    return (
        current_progress,
        (pickup.deadline_s - current_time_s) / horizon_s,
        (current_time_s - pickup.arrival_time_s) / horizon_s,
    )


def _current_time_feature(
    observation: PlatformObservation,
    config: ExperimentConfig,
) -> float:
    current_time_s = observation.frame.current_time_s
    if not (
        config.simulation.start_time_s
        <= current_time_s
        <= config.simulation.end_time_s
    ):
        raise ValueError("observation time is outside simulation horizon")
    return (
        current_time_s - config.simulation.start_time_s
    ) / (
        config.simulation.end_time_s
        - config.simulation.start_time_s
    )


def _normalized_pickup_fare(
    pickup: ParcelDecisionObservation,
    config: ExperimentConfig,
) -> float:
    fare_scale = config.parcel.pickup_fare_amount
    if fare_scale == 0:
        if pickup.fare_amount != 0:
            raise ValueError(
                "nonzero pickup fare has no configured normalization scale"
            )
        return 0.0
    return pickup.fare_amount / fare_scale


def _authorized_time_bucket(
    observation: PlatformObservation,
    config: ExperimentConfig,
) -> float:
    _current_time_feature(observation, config)
    elapsed_s = (
        observation.frame.current_time_s
        - config.simulation.start_time_s
    )
    horizon_s = (
        config.simulation.end_time_s
        - config.simulation.start_time_s
    )
    bucket_size_s = (
        config.federated.authorized_time_bucket_size_s
    )
    bucket_count = (
        horizon_s + bucket_size_s - 1
    ) // bucket_size_s
    return (elapsed_s // bucket_size_s) / bucket_count


def _fraction(numerator: int, denominator: int) -> float:
    return 0.0 if denominator == 0 else numerator / denominator


def _unit_interval(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _mean(values: tuple[float, ...]) -> float:
    return 0.0 if not values else fsum(values) / len(values)


def _pad_features(
    base: tuple[float, ...],
    target_dimension: int,
    *,
    name: str,
) -> tuple[float, ...]:
    copied = tuple(float(value) for value in base)
    if (
        len(copied) > target_dimension
        or any(not isfinite(value) for value in copied)
    ):
        raise ValueError(
            f"{name} does not fit its configured finite schema"
        )
    return copied + (0.0,) * (target_dimension - len(copied))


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
