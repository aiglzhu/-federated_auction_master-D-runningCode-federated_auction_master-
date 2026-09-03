"""Thin orchestration for private DDQN, FL knowledge, and auction services.

This module owns episode/version barriers and dependency wiring only.  It does
not advance the environment, calculate bids, sanitize locations, settle an
auction, or train a federated round.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from types import MappingProxyType
from typing import Mapping, Protocol

from config import ExperimentConfig, FLTAMode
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
    ParcelStatus,
    PickupPlanningRequest,
    PlatformActionBatch,
    PlatformObservation,
    PolicyDecisionContext,
    ReleaseSanitizer,
    RouteInsertionOption,
    ServingQualityProvider,
    VehicleSnapshot,
)
from flta.DDQN import EncodedDecisionState
from flta.FederatedLearning import neutral_federated_embedding
from env.utils.GraphUtils import RoadNetwork
from env.utils.RouteUtils import InsertionPlanner
from performance import PerformanceProfiler
from utility import local_net_utility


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

    def local_action_feasible(
        self,
        *,
        pickup: ParcelDecisionObservation,
        observation: PlatformObservation,
    ) -> bool: ...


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
    """Build the six private non-federated DDQN attributes.

    Exact resource-contention features are intentionally produced by a
    per-frame sequential planner, not by an order-independent batch encoder.
    """

    __slots__ = (
        "_config",
        "_planner",
        "_road_node_ids",
        "platform_id",
    )

    _FEATURE_COUNT = 6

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
        if config.ddqn.local_feature_dim != self._FEATURE_COUNT:
            raise ValueError(
                "production DDQN local_feature_dim must be exactly six"
            )
        self.platform_id = platform_id
        self._config = config
        self._planner = InsertionPlanner(
            road_network,
            insertion_candidate_limit=(
                config.routing.insertion_candidate_limit
            ),
            shortcut_mode=config.routing.shortcut_mode,
            shortcut_candidate_ev_limit=(
                config.routing.shortcut_candidate_ev_limit
            ),
            shortcut_rescue_ev_limit=(
                config.routing.shortcut_rescue_ev_limit
            ),
        )
        self._road_node_ids = road_network.node_id_set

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
        return _fallback_local_features(
            pickup=pickup,
            observation=observation,
            config=self._config,
        )

    def local_action_feasible(
        self,
        *,
        pickup: ParcelDecisionObservation,
        observation: PlatformObservation,
    ) -> bool:
        """Whether one own EV has an exact feasible pickup insertion."""
        _validate_private_inputs(
            platform_id=self.platform_id,
            pickup=pickup,
            observation=observation,
        )
        if pickup.road_node_id not in self._road_node_ids:
            return False
        return bool(
            self.begin_sequential_batch(observation).options_for(
                pickup.parcel_id
            )
        )

    def begin_sequential_batch(
        self,
        observation: PlatformObservation,
        *,
        profiler: PerformanceProfiler | None = None,
    ) -> _SequentialDecisionBatch:
        """Create a private shadow planner for one fixed physical frame."""
        _validate_platform_observation(self.platform_id, observation)
        return _SequentialDecisionBatch(
            config=self._config,
            planner=self._planner,
            platform_id=self.platform_id,
            road_node_ids=self._road_node_ids,
            observation=observation,
            profiler=profiler,
        )


class _SequentialDecisionBatch:
    """Private, mutable planning shadow for one physical decision frame.

    It mutates only copied ``VehicleSnapshot`` records.  The environment clock
    and its vehicles are never advanced while policy actions are sequenced.
    """

    __slots__ = (
        "_config",
        "_edges_by_parcel_id",
        "_observation",
        "_pending_by_parcel_id",
        "_profiler",
        "_planner",
        "_rescue_consumed_by_parcel_id",
        "_road_node_ids",
        "_vehicles_by_id",
        "platform_id",
    )

    def __init__(
        self,
        *,
        config: ExperimentConfig,
        planner: InsertionPlanner,
        platform_id: str,
        road_node_ids: frozenset[str],
        observation: PlatformObservation,
        profiler: PerformanceProfiler | None = None,
    ) -> None:
        self.platform_id = platform_id
        self._config = config
        self._planner = planner
        self._road_node_ids = road_node_ids
        self._observation = observation
        self._profiler = profiler or PerformanceProfiler()
        self._pending_by_parcel_id = {
            pickup.parcel_id: pickup
            for pickup in observation.waiting_pickups
        }
        self._vehicles_by_id = {
            vehicle.vehicle_id: vehicle
            for vehicle in observation.vehicles
        }
        self._rescue_consumed_by_parcel_id: set[str] = set()
        self._edges_by_parcel_id = {}
        for parcel_id, pickup in self._pending_by_parcel_id.items():
            options, rescue_evaluated = self._options_for_pickup(pickup)
            self._edges_by_parcel_id[parcel_id] = options
            if rescue_evaluated:
                self._rescue_consumed_by_parcel_id.add(parcel_id)

    @property
    def has_pending(self) -> bool:
        return bool(self._pending_by_parcel_id)

    def next_pickup(self) -> ParcelDecisionObservation:
        """Next decision item under the value-first shadow ordering.

        Every LOCAL-feasible pending parcel (exact insertion edges exist in
        the current shadow) is sequenced before infeasible ones.  Feasible
        parcels order by descending fare, then deadline, then arrival, then
        id; infeasible ones order by deadline only.  Feasibility is read
        dynamically here because each ``apply`` refreshes the shadow edges.
        """
        if not self._pending_by_parcel_id:
            raise RuntimeError("sequential batch has no pending pickup")
        feasible = [
            pickup
            for parcel_id, pickup in self._pending_by_parcel_id.items()
            if self._edges_by_parcel_id[parcel_id]
        ]
        if feasible:
            return min(feasible, key=_value_first_pickup_order_key)
        return min(
            self._pending_by_parcel_id.values(),
            key=_pickup_order_key,
        )

    def options_for(
        self,
        parcel_id: str,
    ) -> Mapping[str, RouteInsertionOption]:
        try:
            return MappingProxyType(
                dict(self._edges_by_parcel_id[parcel_id])
            )
        except KeyError as error:
            raise KeyError(f"unknown pending parcel {parcel_id!r}") from error

    def local_features_for(
        self,
        pickup: ParcelDecisionObservation,
    ) -> tuple[float, float, float, float, float, float]:
        self._require_pending(pickup)
        component_parcels, component_vehicle_ids = (
            self._component_for(pickup.parcel_id)
        )
        urgencies = tuple(
            _pickup_urgency(
                self._pending_by_parcel_id[parcel_id],
                self._observation,
                self._config,
            )
            for parcel_id in component_parcels
        )
        mean_urgency = sum(urgencies) / len(urgencies)
        assignment_capacity = sum(
            _vehicle_assignment_capacity(
                self._vehicles_by_id[vehicle_id],
                pickup.capacity_units,
            )
            for vehicle_id in component_vehicle_ids
        )
        demand = len(component_parcels)
        # The shadow planner already enumerated these exact private options.
        # Reading their best marginal utility must not plan or query routes.
        options = self._edges_by_parcel_id[pickup.parcel_id]
        best_option = (
            min(options.values(), key=_insertion_priority)
            if options
            else None
        )
        return (
            _current_time_feature(self._observation, self._config),
            _normalized_pickup_fare(pickup, self._config),
            _pickup_urgency(pickup, self._observation, self._config),
            mean_urgency,
            demand / (demand + assignment_capacity),
            _normalized_local_marginal_net_utility(
                pickup=pickup,
                option=best_option,
                config=self._config,
            ),
        )

    def action_mask_for(
        self,
        pickup: ParcelDecisionObservation,
        *,
        step_size_s: int,
    ) -> tuple[bool, bool, bool]:
        self._require_pending(pickup)
        current_time_s = self._observation.frame.current_time_s
        is_unexpired = pickup.deadline_s >= current_time_s
        wait_horizon_s = (
            step_size_s
            * self._config.parcel.wait_mask_advance_steps
        )
        return (
            is_unexpired
            and bool(self._edges_by_parcel_id[pickup.parcel_id]),
            is_unexpired and pickup.deadline_s >= current_time_s + wait_horizon_s,
            is_unexpired,
        )

    def apply(
        self,
        *,
        pickup: ParcelDecisionObservation,
        action: ParcelAction,
    ) -> None:
        self._require_pending(pickup)
        if action is ParcelAction.LOCAL:
            options = self._edges_by_parcel_id[pickup.parcel_id]
            if not options:
                raise ValueError("LOCAL has no exact feasible insertion")
            best_option = min(options.values(), key=_insertion_priority)
            current_vehicle = self._vehicles_by_id[best_option.vehicle_id]
            if best_option.base_route_version != current_vehicle.route_version:
                raise RuntimeError("shadow insertion route version is stale")
            self._vehicles_by_id[best_option.vehicle_id] = replace(
                current_vehicle,
                route_version=current_vehicle.route_version + 1,
                route_stops=best_option.proposed_route_stops,
            )
            del self._pending_by_parcel_id[pickup.parcel_id]
            del self._edges_by_parcel_id[pickup.parcel_id]
            self._refresh_edges_for_vehicle(best_option.vehicle_id)
            return
        if action in {ParcelAction.WAIT, ParcelAction.RELEASE}:
            del self._pending_by_parcel_id[pickup.parcel_id]
            del self._edges_by_parcel_id[pickup.parcel_id]
            return
        raise TypeError("unknown parcel action")

    def _options_for_pickup(
        self,
        pickup: ParcelDecisionObservation,
    ) -> tuple[dict[str, RouteInsertionOption], bool]:
        if pickup.road_node_id not in self._road_node_ids:
            return {}, False
        vehicles = tuple(
            vehicle
            for vehicle in self._vehicles_by_id.values()
            if (
                vehicle.current_road_node_id in self._road_node_ids
                and all(
                    stop.road_node_id in self._road_node_ids
                    for stop in vehicle.route_stops
                )
            )
        )
        request = PickupPlanningRequest(
            parcel_id=pickup.parcel_id,
            origin_platform_id=pickup.origin_platform_id,
            road_node_id=pickup.road_node_id,
            arrival_time_s=pickup.arrival_time_s,
            deadline_s=pickup.deadline_s,
            capacity_units=pickup.capacity_units,
        )
        self._profiler.count("route_planning")
        search = self._planner._search_feasible_insertions(
            parcel=request,
            vehicles=vehicles,
            current_time_s=self._observation.frame.current_time_s,
        )
        best_by_vehicle: dict[str, RouteInsertionOption] = {}
        for option in search.options:
            current = best_by_vehicle.get(option.vehicle_id)
            if (
                current is None
                or _insertion_priority(option) < _insertion_priority(current)
            ):
                best_by_vehicle[option.vehicle_id] = option
        return best_by_vehicle, search.rescue_evaluated

    def _best_option(
        self,
        *,
        pickup: ParcelDecisionObservation,
        vehicle: VehicleSnapshot,
    ) -> RouteInsertionOption | None:
        if (
            pickup.road_node_id not in self._road_node_ids
            or vehicle.current_road_node_id not in self._road_node_ids
            or any(
                stop.road_node_id not in self._road_node_ids
                for stop in vehicle.route_stops
            )
        ):
            return None
        request = PickupPlanningRequest(
            parcel_id=pickup.parcel_id,
            origin_platform_id=pickup.origin_platform_id,
            road_node_id=pickup.road_node_id,
            arrival_time_s=pickup.arrival_time_s,
            deadline_s=pickup.deadline_s,
            capacity_units=pickup.capacity_units,
        )
        self._profiler.count("route_planning")
        options = self._planner.feasible_insertions(
            parcel=request,
            vehicles=(vehicle,),
            current_time_s=self._observation.frame.current_time_s,
        )
        return min(options, key=_insertion_priority) if options else None

    def _refresh_edges_for_vehicle(self, vehicle_id: str) -> None:
        vehicle = self._vehicles_by_id[vehicle_id]
        for parcel_id, pickup in self._pending_by_parcel_id.items():
            options = self._edges_by_parcel_id[parcel_id]
            if vehicle_id not in options:
                continue
            option = self._best_option(pickup=pickup, vehicle=vehicle)
            if option is None:
                options.pop(vehicle_id, None)
            else:
                options[vehicle_id] = option
            if (
                not options
                and parcel_id not in self._rescue_consumed_by_parcel_id
            ):
                self._rescue_consumed_by_parcel_id.add(parcel_id)
                refreshed_options, _ = self._options_for_pickup(pickup)
                self._edges_by_parcel_id[parcel_id] = refreshed_options

    def _component_for(
        self,
        parcel_id: str,
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        parcel_ids = {parcel_id}
        vehicle_ids: set[str] = set()
        changed = True
        while changed:
            changed = False
            for current_parcel_id in tuple(parcel_ids):
                for vehicle_id in self._edges_by_parcel_id[
                    current_parcel_id
                ]:
                    if vehicle_id not in vehicle_ids:
                        vehicle_ids.add(vehicle_id)
                        changed = True
            for current_parcel_id, options in self._edges_by_parcel_id.items():
                if (
                    current_parcel_id not in parcel_ids
                    and vehicle_ids.intersection(options)
                ):
                    parcel_ids.add(current_parcel_id)
                    changed = True
        return (
            tuple(sorted(parcel_ids)),
            tuple(sorted(vehicle_ids)),
        )

    def _require_pending(
        self,
        pickup: ParcelDecisionObservation,
    ) -> None:
        if self._pending_by_parcel_id.get(pickup.parcel_id) != pickup:
            raise ValueError("pickup is not pending in this sequential batch")


class ConfiguredAuthorizedFeatureEncoder:
    """The four authorized inputs of the scalar cross-value estimator."""

    __slots__ = ("_config", "_region_value_by_id", "platform_id")

    _FEATURE_COUNT = 4

    def __init__(
        self,
        *,
        platform_id: str,
        config: ExperimentConfig,
        global_region_ids: tuple[str, ...] | None = None,
    ) -> None:
        _require_id("platform_id", platform_id)
        config.validate()
        if platform_id not in config.platform_ids:
            raise ValueError(
                "authorized feature encoder platform is not configured"
            )
        if config.federated.shared_input_dim != self._FEATURE_COUNT:
            raise ValueError(
                "production federated shared_input_dim must be exactly four"
            )
        self.platform_id = platform_id
        self._config = config
        region_ids = tuple(
            sorted(
                (
                    global_region_ids
                    if global_region_ids is not None
                    else tuple(
                        f"R{index}"
                        for index in range(
                            1,
                            config.regions.region_count + 1,
                        )
                    )
                ),
                key=_stable_region_sort_key,
            )
        )
        if (
            len(region_ids) != config.regions.region_count
            or len(set(region_ids)) != len(region_ids)
            or any(not region_id for region_id in region_ids)
        ):
            raise ValueError(
                "authorized encoder requires the shared global Region IDs"
            )
        denominator = max(1, len(region_ids) - 1)
        self._region_value_by_id = MappingProxyType(
            {
                region_id: index / denominator
                for index, region_id in enumerate(region_ids)
            }
        )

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
        if pickup.region_id not in self._region_value_by_id:
            raise ValueError("pickup Region is outside the shared Region set")
        del own_release_history
        return (
            self._region_value_by_id[pickup.region_id],
            _current_time_feature(observation, self._config),
            _normalized_pickup_fare(pickup, self._config),
            _pickup_urgency(pickup, observation, self._config),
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
    serving_quality_provider: ServingQualityProvider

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
        _require_callable(
            "serving quality provider",
            self.serving_quality_provider,
            "snapshot",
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
            "serving_quality_provider": self.serving_quality_provider,
        }


class FLTAPlatformPolicy:
    """One platform's private behavior policy under an episode lock."""

    __slots__ = (
        "_active_lock",
        "_agent",
        "_encoder",
        "_last_decision_frame_id",
        "_last_states_by_parcel_id",
        "_profiler",
        "_step_size_s",
        "_wait_mask_advance_steps",
        "platform_id",
    )

    def __init__(
        self,
        *,
        platform_id: str,
        agent: DDQNDecisionAgent,
        encoder: LocalObservationEncoder,
        step_size_s: int,
        wait_mask_advance_steps: int,
        profiler: PerformanceProfiler | None = None,
    ) -> None:
        _require_id("platform_id", platform_id)
        if (
            getattr(agent, "platform_id", None) != platform_id
            or getattr(encoder, "platform_id", None) != platform_id
        ):
            raise ValueError(
                "FLTA policy dependencies belong to another platform"
            )
        if (
            not isinstance(step_size_s, int)
            or isinstance(step_size_s, bool)
            or step_size_s <= 0
        ):
            raise ValueError("step_size_s must be a positive integer")
        if (
            not isinstance(wait_mask_advance_steps, int)
            or isinstance(wait_mask_advance_steps, bool)
            or wait_mask_advance_steps <= 0
        ):
            raise ValueError(
                "wait_mask_advance_steps must be a positive integer"
            )
        self.platform_id = platform_id
        self._agent = agent
        self._encoder = encoder
        self._profiler = profiler or PerformanceProfiler()
        self._step_size_s = step_size_s
        self._wait_mask_advance_steps = wait_mask_advance_steps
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
        self._profiler.count("decision_batches")
        observation = context.raw_environment_observation
        sequential = self._begin_sequential_batch(observation)
        if isinstance(sequential, _SequentialDecisionBatch):
            self._profiler.count("sequential_batches")
        decisions: list[ParcelDecision] = []
        states: dict[str, EncodedDecisionState] = {}
        batch_started = False
        if observation.waiting_pickups:
            begin_batch = getattr(self._agent, "begin_decision_batch", None)
            if callable(begin_batch):
                begin_batch(explore=lock.explore)
                batch_started = True
        if isinstance(sequential, _SequentialDecisionBatch):
            while sequential.has_pending:
                pickup = sequential.next_pickup()
                self._profiler.count("state_encodings")
                state = self._state_for(
                    pickup=pickup,
                    context=context,
                    lock=lock,
                    local_observation=sequential.local_features_for(pickup),
                    action_mask=sequential.action_mask_for(
                        pickup,
                        step_size_s=self._step_size_s,
                    ),
                )
                self._profiler.count("action_selections")
                action = self._select_action(state, explore=lock.explore)
                states[pickup.parcel_id] = state
                decisions.append(
                    ParcelDecision(parcel_id=pickup.parcel_id, action=action)
                )
                sequential.apply(pickup=pickup, action=action)
        else:
            # Third-party test encoders cannot expose exact shadow routes.
            # They still receive one action at a time with their real local
            # feasibility predicate; no optimistic all-true action mask exists.
            for pickup in sorted(
                observation.waiting_pickups,
                key=_pickup_order_key,
            ):
                self._profiler.count("state_encodings")
                state = self._state_for(
                    pickup=pickup,
                    context=context,
                    lock=lock,
                    local_observation=tuple(
                        float(value)
                        for value in self._encoder.encode(
                            pickup=pickup,
                            observation=observation,
                        )
                    ),
                    action_mask=self._action_mask(
                        pickup=pickup,
                        observation=observation,
                    ),
                )
                self._profiler.count("action_selections")
                action = self._select_action(state, explore=lock.explore)
                states[pickup.parcel_id] = state
                decisions.append(
                    ParcelDecision(parcel_id=pickup.parcel_id, action=action)
                )
        self._last_decision_frame_id = (
            observation.frame.decision_frame_id
        )
        self._last_states_by_parcel_id = MappingProxyType(
            states
        )
        if batch_started:
            self._agent.finish_decision_batch(completed=True)
        return PlatformActionBatch(
            frame=observation.frame,
            platform_id=self.platform_id,
            decisions=tuple(decisions),
        )

    def _state_for(
        self,
        *,
        pickup: ParcelDecisionObservation,
        context: PolicyDecisionContext,
        lock: FLTABehaviorLock,
        local_observation: tuple[float, ...],
        action_mask: tuple[bool, bool, bool],
    ) -> EncodedDecisionState:
        if not any(action_mask):
            raise ValueError(
                "waiting parcel has no feasible DDQN action: "
                f"{pickup.parcel_id!r}"
            )
        embedding = context.federated_knowledge.embedding_for(
            pickup.parcel_id
        )
        return EncodedDecisionState(
            platform_id=self.platform_id,
            local_observation=local_observation,
            own_release_history=(),
            federated_embedding=embedding.values,
            action_mask=action_mask,
            environment_time_s=(
                context.raw_environment_observation.frame.current_time_s
            ),
            decision_frame_id=(
                context.raw_environment_observation.frame.decision_frame_id
            ),
            behavior_federated_round_id=lock.federated_round_id,
            behavior_federated_model_version=(
                lock.federated_model_version
            ),
        )

    def _begin_sequential_batch(
        self,
        observation: PlatformObservation,
    ) -> object | None:
        factory = getattr(self._encoder, "begin_sequential_batch", None)
        if not callable(factory):
            return None
        if isinstance(self._encoder, ConfiguredLocalObservationEncoder):
            return factory(observation, profiler=self._profiler)
        return factory(observation)

    def _select_action(
        self,
        state: EncodedDecisionState,
        *,
        explore: bool,
    ) -> ParcelAction:
        action = self._agent.select_action(
            local_observation=state.local_observation,
            own_release_history=state.own_release_history,
            federated_embedding=state.federated_embedding,
            action_mask=state.action_mask,
            explore=explore,
        )
        if (
            not isinstance(action, ParcelAction)
            or not state.action_mask[int(action)]
        ):
            raise ValueError("DDQN agent selected an illegal action")
        return action

    def _action_mask(
        self,
        *,
        pickup: ParcelDecisionObservation,
        observation: PlatformObservation,
    ) -> tuple[bool, bool, bool]:
        """Build one private, frozen-frame action-feasibility mask."""
        is_waiting = pickup.status is ParcelStatus.WAITING
        current_time_s = observation.frame.current_time_s
        is_unexpired = (
            is_waiting and pickup.deadline_s >= current_time_s
        )
        wait_horizon_s = (
            self._step_size_s * self._wait_mask_advance_steps
        )
        survives_wait_horizon = (
            is_unexpired
            and pickup.deadline_s >= current_time_s + wait_horizon_s
        )
        return (
            is_unexpired
            and self._encoder.local_action_feasible(
                pickup=pickup,
                observation=observation,
            ),
            survives_wait_horizon,
            is_unexpired,
        )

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
        "_config",
        "_ddqn_agents",
        "_environment_services",
        "_federated_clients",
        "_policies",
        "_profiler",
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
        profiler: PerformanceProfiler | None = None,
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
        self._authorized_feature_encoders = authorized_encoders
        self._federated_clients = clients
        self._environment_services = environment_services
        self._profiler = profiler or PerformanceProfiler.from_environment()
        for agent in agents.values():
            attach_profiler = getattr(
                agent,
                "attach_performance_profiler",
                None,
            )
            if callable(attach_profiler):
                attach_profiler(self._profiler)
        self._policies = MappingProxyType(
            {
                platform_id: FLTAPlatformPolicy(
                    platform_id=platform_id,
                    agent=agents[platform_id],
                    encoder=encoders[platform_id],
                    step_size_s=config.simulation.step_size_s,
                    wait_mask_advance_steps=(
                        config.parcel.wait_mask_advance_steps
                    ),
                    profiler=self._profiler,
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
    def performance_profiler(self) -> PerformanceProfiler:
        """Return the profiler shared by all platform policies."""

        return self._profiler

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


def _fallback_local_features(
    *,
    pickup: ParcelDecisionObservation,
    observation: PlatformObservation,
    config: ExperimentConfig,
) -> tuple[float, float, float, float, float, float]:
    """Minimal standalone encoding used outside a sequential decision call."""
    urgency = _pickup_urgency(pickup, observation, config)
    return (
        _current_time_feature(observation, config),
        _normalized_pickup_fare(pickup, config),
        urgency,
        urgency,
        1.0,
        # Standalone encoders have no sequential cached route evidence.
        # The LOCAL action mask remains the sole feasibility authority.
        0.0,
    )


def _normalized_local_marginal_net_utility(
    *,
    pickup: ParcelDecisionObservation,
    option: RouteInsertionOption | None,
    config: ExperimentConfig,
) -> float:
    """Encode cached best LOCAL net utility without new route planning."""

    if option is None:
        return 0.0
    net_utility = local_net_utility(
        pickup.fare_amount,
        option.extra_distance_km,
        config.reward.travel_cost_per_km,
    )
    normalized = net_utility / config.parcel.fare_normalization_scale
    return min(1.0, max(-1.0, normalized))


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
    fare_scale = config.parcel.fare_normalization_scale
    if fare_scale == 0:
        if pickup.fare_amount != 0:
            raise ValueError(
                "nonzero pickup fare has no configured normalization scale"
            )
        return 0.0
    return _unit_interval(pickup.fare_amount / fare_scale)


def _unit_interval(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _pickup_urgency(
    pickup: ParcelDecisionObservation,
    observation: PlatformObservation,
    config: ExperimentConfig,
) -> float:
    current_time_s = observation.frame.current_time_s
    if (
        pickup.arrival_time_s > current_time_s
        or pickup.deadline_s < current_time_s
    ):
        raise ValueError("feature encoder received a future or expired pickup")
    return 1.0 - _unit_interval(
        (pickup.deadline_s - current_time_s)
        / config.parcel.pickup_deadline_max_s
    )


def _vehicle_assignment_capacity(
    vehicle: VehicleSnapshot,
    parcel_capacity_units: int,
) -> int:
    if parcel_capacity_units <= 0:
        raise ValueError("parcel capacity units must be positive")
    current_load = vehicle.load_count
    peak_load = current_load
    for stop in vehicle.route_stops:
        current_load += stop.load_delta
        peak_load = max(peak_load, current_load)
    return max(0, vehicle.max_capacity - peak_load) // parcel_capacity_units


def _pickup_order_key(
    pickup: ParcelDecisionObservation,
) -> tuple[int, int, str]:
    return (pickup.deadline_s, pickup.arrival_time_s, pickup.parcel_id)


def _value_first_pickup_order_key(
    pickup: ParcelDecisionObservation,
) -> tuple[float, int, int, str]:
    return (
        -pickup.fare_amount,
        pickup.deadline_s,
        pickup.arrival_time_s,
        pickup.parcel_id,
    )


def _validate_platform_observation(
    platform_id: str,
    observation: PlatformObservation,
) -> None:
    if observation.platform_id != platform_id:
        raise ValueError("private feature input identities differ")


def _stable_region_sort_key(region_id: str) -> tuple[str, int, str]:
    prefix = region_id.rstrip("0123456789")
    suffix = region_id[len(prefix) :]
    return (prefix, int(suffix) if suffix else -1, region_id)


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
