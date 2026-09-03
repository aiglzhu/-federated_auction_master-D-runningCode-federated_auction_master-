"""Pluggable non-learning baseline components for the common environment.

The classes in this module deliberately stop at the domain protocols.  They
choose actions, local route insertions, and opaque cross-platform offers; the
environment remains responsible for validation, settlement, movement, and
completion accounting.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from hashlib import blake2b
import random
from math import isfinite
from time import perf_counter
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from env.Domain import (
    CandidateIntentBundle,
    CandidatePrivateReceipt,
    CrossBidder,
    DecisionFrameRef,
    LocalAssignmentProposal,
    LocalMatcher,
    OpaqueAuctionAward,
    OpaqueAuctionLot,
    ParcelAction,
    ParcelDecision,
    ParcelDecisionObservation,
    PlatformActionBatch,
    PlatformLocalActionView,
    PlatformPlanningSnapshot,
    PolicyDecisionContext,
    PublicParcelDescriptor,
    PickupPlanningRequest,
    RouteInsertionOption,
    RoutePlanningService,
    SealedBidIntent,
    ServingQualitySnapshot,
    StopType,
    VehicleSnapshot,
    VehicleStatus,
    VerifiedSealedIntent,
)
from env.utils.GraphUtils import RegionIndex, RoadNetwork, StationIndex
from env.utils.RouteUtils import RoutePlanningServiceImpl
from utility import local_net_utility


class BaselineMethod(str, Enum):
    """Names accepted by :func:`build_baseline_components`."""

    LOCALSUM = "localsum"
    CAPA = "capa"
    RL_CAPA = "rl-capa"
    MRA = "mra"
    IMPGTA = "impgta"
    FED_LTD = "fed-ltd"
    FLTA = "flta"

    @classmethod
    def parse(cls, value: "BaselineMethod | str") -> "BaselineMethod":
        if isinstance(value, cls):
            return value
        normalized = str(value).strip().lower().replace("_", "-")
        aliases = {
            "local-sum": cls.LOCALSUM,
            "localsum": cls.LOCALSUM,
            "rlcapa": cls.RL_CAPA,
            "rl-capa": cls.RL_CAPA,
            "capa": cls.CAPA,
            "fedltd": cls.FED_LTD,
            "fed-ltd": cls.FED_LTD,
        }
        if normalized in aliases:
            return aliases[normalized]
        try:
            return cls(normalized)
        except ValueError as error:
            raise ValueError(f"unknown baseline method: {value!r}") from error


@dataclass(frozen=True, slots=True)
class BaselineConfig:
    """Small method configuration independent of the global experiment config."""

    utility_balance_gamma: float = 0.5
    omega: float = 0.7
    local_payment_ratio: float = 0.2
    sharing_rate: float = 0.3
    mra_base_price: float = 2.0
    mra_sharing_rate: float = 0.5
    mra_alpha: float = 0.5
    mra_beta: float = 0.5
    future_horizon_s: int = 300
    future_weight: float = 0.8
    future_accuracy: float = 0.8
    future_noise_ratio: float = 0.1
    travel_cost_per_km: float = 0.05
    random_seed: int = 0
    insertion_candidate_limit: int | None = None
    shortcut_mode: str = "exact"
    shortcut_candidate_ev_limit: int | None = 64
    shortcut_rescue_ev_limit: int | None = 128

    def __post_init__(self) -> None:
        for name in (
            "utility_balance_gamma",
            "omega",
            "local_payment_ratio",
            "sharing_rate",
            "mra_alpha",
            "mra_beta",
            "future_weight",
            "future_accuracy",
            "future_noise_ratio",
            "travel_cost_per_km",
        ):
            value = float(getattr(self, name))
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.utility_balance_gamma > 1.0:
            raise ValueError("utility_balance_gamma must be in [0, 1]")
        if self.future_horizon_s < 0:
            raise ValueError("future_horizon_s must be non-negative")
        if self.random_seed < 0:
            raise ValueError("random_seed must be non-negative")
        if self.insertion_candidate_limit is not None and self.insertion_candidate_limit <= 0:
            raise ValueError("insertion_candidate_limit must be positive")
        if self.shortcut_mode not in {"exact", "balanced-shortcut-v1"}:
            raise ValueError(
                "shortcut_mode must be 'exact' or 'balanced-shortcut-v1'"
            )
        for name, value in (
            ("shortcut_candidate_ev_limit", self.shortcut_candidate_ev_limit),
            ("shortcut_rescue_ev_limit", self.shortcut_rescue_ev_limit),
        ):
            if value is not None and (
                type(value) is not int
                or value <= 0
            ):
                raise ValueError(
                    f"{name} must be a positive integer or null"
                )
        if (
            self.shortcut_candidate_ev_limit is not None
            and self.shortcut_rescue_ev_limit is not None
            and self.shortcut_rescue_ev_limit < self.shortcut_candidate_ev_limit
        ):
            raise ValueError(
                "shortcut_rescue_ev_limit must be at least "
                "shortcut_candidate_ev_limit"
            )


@dataclass(frozen=True, slots=True)
class _Edge:
    parcel_id: str
    request: PickupPlanningRequest
    option: RouteInsertionOption
    score: float
    bid: float = 0.0


@dataclass(frozen=True, slots=True)
class _BatchPlan:
    frame: DecisionFrameRef
    selected_ids: frozenset[str]
    proposals: tuple[LocalAssignmentProposal, ...]


class _PlanCache:
    __slots__ = ("_plan",)

    def __init__(self) -> None:
        self._plan: _BatchPlan | None = None

    def put(self, plan: _BatchPlan) -> None:
        self._plan = plan

    def get(self, frame: DecisionFrameRef, parcel_ids: Iterable[str]) -> _BatchPlan | None:
        plan = self._plan
        if plan is None or plan.frame != frame:
            return None
        if frozenset(parcel_ids) != plan.selected_ids:
            return None
        return plan

    def get_for_frame(self, frame: DecisionFrameRef) -> _BatchPlan | None:
        plan = self._plan
        if plan is None or plan.frame != frame:
            return None
        return plan

    def clear(self) -> None:
        self._plan = None


def _config_value(config: Any, path: str, default: Any) -> Any:
    value = config
    for part in path.split("."):
        value = getattr(value, part, None)
        if value is None:
            return default
    return value


def _method_config(config: Any, *, seed: int = 0) -> BaselineConfig:
    auction = _config_value(config, "auction", None)
    reward = _config_value(config, "reward", None)
    routing = _config_value(config, "routing", None)
    return BaselineConfig(
        utility_balance_gamma=float(
            _config_value(config, "baseline_utility_balance_gamma", 0.5)
        ),
        omega=float(_config_value(config, "baseline_omega", 0.7)),
        local_payment_ratio=float(
            _config_value(config, "baseline_local_payment_ratio", 0.2)
        ),
        sharing_rate=float(
            getattr(auction, "sharing_rate", 0.3)
            if auction is not None
            else _config_value(config, "sharing_rate", 0.3)
        ),
        travel_cost_per_km=float(
            getattr(reward, "travel_cost_per_km", 0.05)
            if reward is not None
            else _config_value(config, "travel_cost_per_km", 0.05)
        ),
        random_seed=int(seed),
        insertion_candidate_limit=(
            getattr(routing, "insertion_candidate_limit", None)
            if routing is not None
            else None
        ),
        shortcut_mode=_config_value(
            config,
            "routing.shortcut_mode",
            "exact",
        ),
        shortcut_candidate_ev_limit=_config_value(
            config,
            "routing.shortcut_candidate_ev_limit",
            64,
        ),
        shortcut_rescue_ev_limit=_config_value(
            config,
            "routing.shortcut_rescue_ev_limit",
            128,
        ),
    )


def _pickup_priority(request: PickupPlanningRequest) -> tuple[int, int, str]:
    return (request.deadline_s, request.arrival_time_s, request.parcel_id)


def _option_priority(option: RouteInsertionOption) -> tuple[float, float, str, int]:
    return (
        option.extra_distance_km,
        option.projected_pickup_time_s,
        option.vehicle_id,
        option.insertion_index,
    )


def _available_vehicle_ids(
    state: PlatformPlanningSnapshot,
    *,
    excluded_vehicle_ids: Iterable[str] = (),
) -> frozenset[str]:
    excluded = frozenset(excluded_vehicle_ids)
    return frozenset(
        vehicle.vehicle_id
        for vehicle in state.vehicles
        if (
            vehicle.vehicle_id not in excluded
            and vehicle.status is not VehicleStatus.RETURNING
            and vehicle.load_count < vehicle.max_capacity
        )
    )


def _has_known_route_nodes(
    vehicle: VehicleSnapshot,
    road_node_ids: frozenset[str],
) -> bool:
    """Whether policy-visible route facts can be passed to the planner."""
    return (
        vehicle.current_road_node_id in road_node_ids
        and all(stop.road_node_id in road_node_ids for stop in vehicle.route_stops)
    )


def _request_from_observation(item: ParcelDecisionObservation) -> PickupPlanningRequest:
    return PickupPlanningRequest(
        parcel_id=item.parcel_id,
        origin_platform_id=item.origin_platform_id,
        road_node_id=item.road_node_id,
        arrival_time_s=item.arrival_time_s,
        deadline_s=item.deadline_s,
        capacity_units=item.capacity_units,
    )


def _shadow_after(
    state: PlatformPlanningSnapshot,
    option: RouteInsertionOption,
) -> PlatformPlanningSnapshot:
    return replace(
        state,
        vehicles=tuple(
            replace(
                vehicle,
                status=VehicleStatus.EN_ROUTE,
                route_stops=option.proposed_route_stops,
                route_version=vehicle.route_version + 1,
            )
            if vehicle.vehicle_id == option.vehicle_id
            else vehicle
            for vehicle in state.vehicles
        ),
    )


def _proposal(
    *,
    frame: DecisionFrameRef,
    platform_id: str,
    request: PickupPlanningRequest,
    option: RouteInsertionOption,
    method: BaselineMethod,
) -> LocalAssignmentProposal:
    return LocalAssignmentProposal(
        proposal_token=(
            f"baseline:{method.value}:{frame.decision_frame_id}:"
            f"{platform_id}:{request.parcel_id}"
        ),
        frame=frame,
        platform_id=platform_id,
        parcel_id=request.parcel_id,
        vehicle_id=option.vehicle_id,
        insertion=option,
    )


class _LocalAlgorithm:
    """Shared local planner used by both the policy and the matcher."""

    __slots__ = (
        "method",
        "platform_id",
        "config",
        "road_network",
        "station_index",
        "cache",
        "future_parcels",
        "_threshold_sum",
        "_threshold_count",
        "_fare_by_parcel",
        "last_decision_time_s",
        "last_match_time_s",
    )

    def __init__(
        self,
        *,
        method: BaselineMethod,
        platform_id: str,
        road_network: RoadNetwork,
        config: BaselineConfig,
        station_index: StationIndex | None = None,
        future_parcels: Sequence[Any] = (),
    ) -> None:
        self.method = method
        self.platform_id = platform_id
        self.config = config
        self.road_network = road_network
        self.station_index = station_index
        self.cache = _PlanCache()
        self.future_parcels = tuple(future_parcels)
        self._threshold_sum = 0.0
        self._threshold_count = 0
        self._fare_by_parcel: dict[str, float] = {}
        self.last_decision_time_s = 0.0
        self.last_match_time_s = 0.0

    def decide(self, context: PolicyDecisionContext) -> PlatformActionBatch:
        started = perf_counter()
        self.last_match_time_s = 0.0
        observation = context.raw_environment_observation
        if observation.platform_id != self.platform_id:
            raise ValueError("baseline policy received another platform")
        self._fare_by_parcel = {
            item.parcel_id: float(item.fare_amount)
            for item in observation.waiting_pickups
        }
        requests = tuple(
            _request_from_observation(item)
            for item in sorted(observation.waiting_pickups, key=lambda item: (
                item.deadline_s,
                item.arrival_time_s,
                item.parcel_id,
            ))
        )
        planning = RoutePlanningServiceImpl(
            self.platform_id,
            self.road_network,
            insertion_candidate_limit=self.config.insertion_candidate_limit,
            shortcut_mode=self.config.shortcut_mode,
            shortcut_candidate_ev_limit=self.config.shortcut_candidate_ev_limit,
            shortcut_rescue_ev_limit=self.config.shortcut_rescue_ev_limit,
        )
        state = PlatformPlanningSnapshot(
            frame=observation.frame,
            platform_id=self.platform_id,
            vehicles=tuple(
                vehicle
                for vehicle in observation.vehicles
                if _has_known_route_nodes(
                    vehicle,
                    self.road_network.node_id_set,
                )
            ),
        )
        plan = self.plan(requests, state, planning)
        self.cache.put(plan)
        selected = plan.selected_ids
        unmatched_action = (
            ParcelAction.WAIT
            if self.method is BaselineMethod.LOCALSUM
            else ParcelAction.RELEASE
        )
        decisions = tuple(
            ParcelDecision(
                parcel_id=request.parcel_id,
                action=(
                    ParcelAction.LOCAL
                    if request.parcel_id in selected
                    else unmatched_action
                ),
            )
            for request in requests
        )
        batch = PlatformActionBatch(
            frame=observation.frame,
            platform_id=self.platform_id,
            decisions=decisions,
        )
        self.last_decision_time_s = max(0.0, perf_counter() - started)
        return batch

    def plan(
        self,
        requests: Sequence[PickupPlanningRequest],
        state: PlatformPlanningSnapshot,
        planning: RoutePlanningService,
    ) -> _BatchPlan:
        if state.platform_id != self.platform_id or planning.platform_id != self.platform_id:
            raise ValueError("baseline planner received a foreign platform")
        ordered = tuple(sorted(requests, key=_pickup_priority))
        if self.method is BaselineMethod.LOCALSUM:
            proposals = self._localsum(ordered, state, planning)
        elif self.method in {BaselineMethod.CAPA, BaselineMethod.RL_CAPA}:
            proposals = self._capa(ordered, state, planning)
        elif self.method is BaselineMethod.MRA:
            proposals = self._mra(ordered, state, planning)
        elif self.method is BaselineMethod.IMPGTA:
            proposals = self._impgta(ordered, state, planning)
        elif self.method is BaselineMethod.FED_LTD:
            proposals = self._fed_ltd(ordered, state, planning)
        else:
            raise ValueError(f"unsupported local baseline method: {self.method.value}")
        return _BatchPlan(
            frame=state.frame,
            selected_ids=frozenset(item.parcel_id for item in proposals),
            proposals=tuple(proposals),
        )

    def plan_for_matcher(
        self,
        local_actions: PlatformLocalActionView,
        state: PlatformPlanningSnapshot,
        planning: RoutePlanningService,
    ) -> tuple[LocalAssignmentProposal, ...]:
        started = perf_counter()
        cached = self.cache.get(
            local_actions.frame,
            (item.parcel_id for item in local_actions.local_pickups),
        )
        if cached is not None:
            proposals = cached.proposals
        else:
            plan = self.plan(local_actions.local_pickups, state, planning)
            self.cache.put(plan)
            proposals = plan.proposals
        self.last_match_time_s = max(0.0, perf_counter() - started)
        return proposals

    def local_vehicle_ids_for_frame(
        self,
        frame: DecisionFrameRef,
    ) -> frozenset[str]:
        """Return EVs reserved by this algorithm's local plan in ``frame``."""
        plan = self.cache.get_for_frame(frame)
        if plan is None:
            return frozenset()
        return frozenset(proposal.vehicle_id for proposal in plan.proposals)

    def _fare(self, request: PickupPlanningRequest) -> float:
        """Use observation fare when available without adding it to routing facts."""
        return request_fare(
            request,
            (),
            fare_by_parcel=self._fare_by_parcel,
        )

    def _available_options(
        self,
        request: PickupPlanningRequest,
        state: PlatformPlanningSnapshot,
        planning: RoutePlanningService,
    ) -> tuple[RouteInsertionOption, ...]:
        available_vehicle_ids = _available_vehicle_ids(state)
        return tuple(
            option
            for option in planning.feasible_insertions(request, state)
            if option.vehicle_id in available_vehicle_ids
        )

    def _capa_distance_km(
        self,
        source_node_id: str,
        target_node_id: str,
        distance_cache: dict[tuple[str, str], float],
    ) -> float:
        key = (source_node_id, target_node_id)
        distance = distance_cache.get(key)
        if distance is None:
            distance = (
                self.road_network.shortest_distance_m(
                    source_node_id,
                    target_node_id,
                )
                / 1000.0
            )
            if not isfinite(distance):
                raise ValueError(
                    "CAPA route segment is unreachable: "
                    f"{source_node_id}->{target_node_id}"
                )
            distance_cache[key] = distance
        return distance

    def _capa_pair_components(
        self,
        request: PickupPlanningRequest,
        option: RouteInsertionOption,
        vehicle: VehicleSnapshot,
        distance_cache: dict[tuple[str, str], float],
    ) -> tuple[float, float]:
        """Return CAPA Eq.6's capacity and best-insertion detour ratios.

        The reference CAPA utility is intentionally independent of fare,
        payment, or local net profit.  ``RouteInsertionOption`` already
        identifies the exact insertion selected by the private planner; the
        original route segment is recovered from the immutable planning
        snapshot to compute ``base / (pickup detour)``.
        """
        capacity_ratio = 1.0 - (
            (vehicle.load_count + request.capacity_units) / vehicle.max_capacity
        )

        route_nodes = [
            vehicle.current_road_node_id,
            *(stop.road_node_id for stop in vehicle.route_stops),
        ]
        if (
            not vehicle.route_stops
            or vehicle.route_stops[-1].stop_type is not StopType.STATION_RETURN
        ):
            if self.station_index is None:
                raise ValueError(
                    "CAPA requires prepared.station_index for its return endpoint"
                )
            return_endpoint = self.station_index.nearest_station(
                route_nodes[-1],
            ).road_node_id
            route_nodes.append(return_endpoint)
        insertion_index = option.insertion_index
        if not 0 <= insertion_index < len(route_nodes) - 1:
            raise ValueError(
                "CAPA insertion index has no corresponding route segment"
            )

        start = route_nodes[insertion_index]
        end = route_nodes[insertion_index + 1]
        base_distance_km = self._capa_distance_km(
            start,
            end,
            distance_cache,
        )
        detour_distance_km = (
            self._capa_distance_km(start, request.road_node_id, distance_cache)
            + self._capa_distance_km(
                request.road_node_id,
                end,
                distance_cache,
            )
        )
        detour_ratio = (
            1.0
            if detour_distance_km <= 0.0
            else base_distance_km / detour_distance_km
        )
        return capacity_ratio, detour_ratio

    def _capa_pair_utility(
        self,
        request: PickupPlanningRequest,
        option: RouteInsertionOption,
        vehicle: VehicleSnapshot,
        distance_cache: dict[tuple[str, str], float],
    ) -> float:
        """Compute CAPA Eq.6 for one feasible EV-task pair."""
        capacity_ratio, detour_ratio = self._capa_pair_components(
            request,
            option,
            vehicle,
            distance_cache,
        )
        return (
            self.config.utility_balance_gamma * capacity_ratio
            + (1.0 - self.config.utility_balance_gamma) * detour_ratio
        )

    def _localsum(
        self,
        requests: Sequence[PickupPlanningRequest],
        state: PlatformPlanningSnapshot,
        planning: RoutePlanningService,
    ) -> tuple[LocalAssignmentProposal, ...]:
        shadow = state
        proposals: list[LocalAssignmentProposal] = []
        for request in requests:
            option = min(
                self._available_options(request, shadow, planning),
                key=_option_priority,
                default=None,
            )
            if option is None:
                continue
            proposals.append(
                _proposal(
                    frame=state.frame,
                    platform_id=self.platform_id,
                    request=request,
                    option=option,
                    method=self.method,
                )
            )
            shadow = _shadow_after(shadow, option)
        return tuple(proposals)

    def _capa(
        self,
        requests: Sequence[PickupPlanningRequest],
        state: PlatformPlanningSnapshot,
        planning: RoutePlanningService,
    ) -> tuple[LocalAssignmentProposal, ...]:
        vehicles_by_id = {
            vehicle.vehicle_id: vehicle
            for vehicle in state.vehicles
        }
        distance_cache: dict[tuple[str, str], float] = {}
        all_scores: list[float] = []
        best_by_request: dict[
            str,
            tuple[PickupPlanningRequest, RouteInsertionOption, float],
        ] = {}
        for request in requests:
            for option in self._available_options(request, state, planning):
                vehicle = vehicles_by_id.get(option.vehicle_id)
                if vehicle is None:
                    raise ValueError(
                        "CAPA option names a vehicle absent from planning state"
                    )
                score = self._capa_pair_utility(
                    request,
                    option,
                    vehicle,
                    distance_cache,
                )
                all_scores.append(score)
                current = best_by_request.get(request.parcel_id)
                if (
                    current is None
                    or score > current[2]
                    or (
                        _close(score, current[2])
                        and _option_priority(option) < _option_priority(current[1])
                    )
                ):
                    best_by_request[request.parcel_id] = (
                        request,
                        option,
                        score,
                    )
        self._threshold_sum += float(sum(all_scores))
        self._threshold_count += len(all_scores)
        threshold = (
            float("inf")
            if self._threshold_count == 0
            else self.config.omega
            * self._threshold_sum
            / self._threshold_count
        )
        shadow = state
        shadow_vehicles_by_id = vehicles_by_id
        proposals: list[LocalAssignmentProposal] = []
        for request in requests:
            fixed = best_by_request.get(request.parcel_id)
            if fixed is None:
                continue
            _, fixed_option, fixed_score = fixed
            if fixed_score < threshold:
                continue
            vehicle = shadow_vehicles_by_id.get(fixed_option.vehicle_id)
            if vehicle is None:
                continue
            options = tuple(
                option
                for option in self._available_options(request, shadow, planning)
                if option.vehicle_id == fixed_option.vehicle_id
            )
            if not options:
                continue
            option = min(
                options,
                key=lambda candidate: (
                    -self._capa_pair_utility(
                        request,
                        candidate,
                        vehicle,
                        distance_cache,
                    ),
                    *_option_priority(candidate),
                ),
            )
            proposals.append(
                _proposal(
                    frame=state.frame,
                    platform_id=self.platform_id,
                    request=request,
                    option=option,
                    method=self.method,
                )
            )
            shadow = _shadow_after(shadow, option)
            shadow_vehicles_by_id = {
                item.vehicle_id: item for item in shadow.vehicles
            }
        return tuple(proposals)

    def _mra(
        self,
        requests: Sequence[PickupPlanningRequest],
        state: PlatformPlanningSnapshot,
        planning: RoutePlanningService,
    ) -> tuple[LocalAssignmentProposal, ...]:
        remaining = list(requests)
        shadow = state
        proposals: list[LocalAssignmentProposal] = []
        while remaining:
            edges = self._mra_edges(remaining, shadow, planning)
            if not edges:
                break
            min_task = {
                parcel_id: min(
                    edge.bid
                    for edge in edges
                    if edge.parcel_id == parcel_id
                )
                for parcel_id in {edge.parcel_id for edge in edges}
            }
            round_edges = sorted(
                (
                    edge
                    for edge in edges
                    if _close(edge.bid, min_task[edge.parcel_id])
                ),
                key=lambda edge: (
                    edge.bid,
                    _pickup_priority(edge.request),
                    edge.option.vehicle_id,
                    edge.option.insertion_index,
                ),
            )
            used_tasks: set[str] = set()
            used_vehicles: set[str] = set()
            committed = []
            for edge in round_edges:
                if (
                    edge.parcel_id in used_tasks
                    or edge.option.vehicle_id in used_vehicles
                ):
                    continue
                used_tasks.add(edge.parcel_id)
                used_vehicles.add(edge.option.vehicle_id)
                committed.append(edge)
            if not committed:
                break
            for edge in committed:
                proposals.append(
                    _proposal(
                        frame=state.frame,
                        platform_id=self.platform_id,
                        request=edge.request,
                        option=edge.option,
                        method=self.method,
                    )
                )
            remaining = [request for request in remaining if request.parcel_id not in used_tasks]
            for edge in committed:
                shadow = _shadow_after(shadow, edge.option)
        return tuple(proposals)

    def _mra_edges(
        self,
        requests: Sequence[PickupPlanningRequest],
        state: PlatformPlanningSnapshot,
        planning: RoutePlanningService,
    ) -> tuple[_Edge, ...]:
        edges: list[_Edge] = []
        remaining_by_vehicle = {
            vehicle.vehicle_id: max(1, vehicle.max_capacity - vehicle.load_count)
            for vehicle in state.vehicles
        }
        for request in requests:
            options = self._available_options(request, state, planning)
            feasible_count = len(options)
            for option in options:
                remaining_capacity = remaining_by_vehicle.get(option.vehicle_id, 1)
                capacity_term = 1.0 - request.capacity_units / remaining_capacity
                detour_term = 1.0 / (1.0 + max(0.0, option.extra_distance_km))
                fare = self._fare(request)
                if feasible_count <= 1:
                    # With no competing feasible EV, use the reference
                    # singleton bid instead of manufacturing a quality
                    # distinction from an empty candidate set.
                    bid = self.config.mra_base_price + (
                        self.config.mra_sharing_rate * fare
                    )
                else:
                    bid = self.config.mra_base_price + (
                        self.config.mra_alpha * capacity_term
                        + self.config.mra_beta * detour_term
                    ) * self.config.mra_sharing_rate * fare
                edges.append(
                    _Edge(
                        parcel_id=request.parcel_id,
                        request=request,
                        option=option,
                        score=local_net_utility(
                            fare,
                            option.extra_distance_km,
                            self.config.travel_cost_per_km,
                        ),
                        bid=bid,
                    )
                )
        return tuple(edges)

    def _impgta(
        self,
        requests: Sequence[PickupPlanningRequest],
        state: PlatformPlanningSnapshot,
        planning: RoutePlanningService,
    ) -> tuple[LocalAssignmentProposal, ...]:
        gated = tuple(
            request
            for request in requests
            if self._future_gate(request, state)
        )
        return self._localsum(gated, state, planning)

    def _future_gate(
        self,
        request: PickupPlanningRequest,
        state: PlatformPlanningSnapshot,
    ) -> bool:
        future = []
        for item in self.future_parcels:
            item_id = str(getattr(item, "parcel_id", getattr(item, "id", "")))
            if item_id == request.parcel_id:
                continue
            arrival = int(getattr(item, "arrival_time_s", getattr(item, "arrival_s", 0)))
            if state.frame.current_time_s < arrival <= state.frame.current_time_s + self.config.future_horizon_s:
                future.append(item)
        rng = random.Random(
            _stable_seed(
                self.config.random_seed,
                self.platform_id,
                state.frame.decision_frame_id,
                request.parcel_id,
            )
        )
        visible = [item for item in future if rng.random() <= self.config.future_accuracy]
        future_weight = sum(
            float(getattr(item, "capacity_units", getattr(item, "weight", 1)))
            for item in visible
        ) * self.config.future_weight
        if visible and self.config.future_noise_ratio:
            future_weight *= 1.0 + rng.uniform(
                -self.config.future_noise_ratio,
                self.config.future_noise_ratio,
            )
        available_capacity = sum(
            max(0, vehicle.max_capacity - vehicle.load_count)
            for vehicle in state.vehicles
            if vehicle.status is not VehicleStatus.RETURNING
        )
        future_fares = [
            float(getattr(item, "fare_amount", getattr(item, "fare", 0.0)))
            for item in visible
        ]
        mean_future_fare = (
            sum(future_fares) / len(future_fares)
            if future_fares
            else float("inf")
        )
        return (
            available_capacity > future_weight
            or self._fare(request) >= mean_future_fare
        )

    def _fed_ltd(
        self,
        requests: Sequence[PickupPlanningRequest],
        state: PlatformPlanningSnapshot,
        planning: RoutePlanningService,
    ) -> tuple[LocalAssignmentProposal, ...]:
        available_vehicle_ids = _available_vehicle_ids(state)
        vehicles = tuple(
            sorted(
                (
                    vehicle
                    for vehicle in state.vehicles
                    if vehicle.vehicle_id in available_vehicle_ids
                ),
                key=lambda vehicle: vehicle.vehicle_id,
            )
        )
        if not requests or not vehicles:
            return ()
        vehicle_index = {
            vehicle.vehicle_id: column
            for column, vehicle in enumerate(vehicles)
        }
        options: dict[tuple[int, int], RouteInsertionOption] = {}
        row_indices: list[int] = []
        col_indices: list[int] = []
        edge_costs: list[float] = []
        utility_by_edge: dict[tuple[int, int], float] = {}
        for row, request in enumerate(requests):
            feasible = self._available_options(request, state, planning)
            candidates_by_vehicle: dict[str, RouteInsertionOption] = {}
            for option in feasible:
                current = candidates_by_vehicle.get(option.vehicle_id)
                if current is None or _option_priority(option) < _option_priority(current):
                    candidates_by_vehicle[option.vehicle_id] = option
            for vehicle_id, option in candidates_by_vehicle.items():
                col = vehicle_index.get(vehicle_id)
                if col is None:
                    continue
                utility = local_net_utility(
                    self._fare(request),
                    option.extra_distance_km,
                    self.config.travel_cost_per_km,
                )
                if utility <= 0.0:
                    continue
                options[(row, col)] = option
                utility_by_edge[(row, col)] = utility
                row_indices.append(row)
                col_indices.append(col)
        # Every request receives one private dummy edge, but the matrix stays
        # sparse: memory is O(requests + feasible pairs), not O(requests*EVs).
        real_edges = tuple(utility_by_edge)
        max_utility = max(
            (utility_by_edge[edge] for edge in real_edges),
            default=0.0,
        )
        dummy_cost = max_utility + 1.0
        edge_costs.extend(
            max_utility - utility_by_edge[edge] + 1.0
            for edge in real_edges
        )
        row_indices.extend(range(len(requests)))
        col_indices.extend(len(vehicles) + row for row in range(len(requests)))
        edge_costs.extend([dummy_cost] * len(requests))
        matrix = csr_matrix(
            (edge_costs, (row_indices, col_indices)),
            shape=(len(requests), len(vehicles) + len(requests)),
            dtype=float,
        )
        matched_rows, matched_cols = min_weight_full_bipartite_matching(matrix)
        selected: list[LocalAssignmentProposal] = []
        for row, col in zip(matched_rows, matched_cols, strict=True):
            option = options.get((int(row), int(col)))
            if option is None:
                continue
            selected.append(
                _proposal(
                    frame=state.frame,
                    platform_id=self.platform_id,
                    request=requests[int(row)],
                    option=option,
                    method=self.method,
                )
            )
        request_by_id = {
            request.parcel_id: request
            for request in requests
        }
        selected.sort(
            key=lambda proposal: _pickup_priority(
                request_by_id[proposal.parcel_id]
            )
        )
        return tuple(selected)


class BaselineBatchPolicy:
    """Policy adapter that emits a complete LOCAL/WAIT/RELEASE action batch."""

    __slots__ = ("_algorithm", "platform_id")

    def __init__(self, algorithm: _LocalAlgorithm) -> None:
        self._algorithm = algorithm
        self.platform_id = algorithm.platform_id

    def decide(self, context: PolicyDecisionContext) -> PlatformActionBatch:
        return self._algorithm.decide(context)

    @property
    def last_decision_time_s(self) -> float:
        """Wall-clock time for the latest policy-side local planning call."""
        return self._algorithm.last_decision_time_s

    @property
    def batch_processing_time_s(self) -> float:
        """Policy plus local matcher time for the latest batch."""
        return (
            self._algorithm.last_decision_time_s
            + self._algorithm.last_match_time_s
        )


class BaselineLocalMatcher(LocalMatcher):
    """Local matcher adapter backed by the same algorithm as its policy."""

    __slots__ = ("_algorithm", "platform_id")

    def __init__(self, algorithm: _LocalAlgorithm) -> None:
        self._algorithm = algorithm
        self.platform_id = algorithm.platform_id

    @property
    def last_match_time_s(self) -> float:
        """Wall-clock time for the latest local matcher call."""
        return self._algorithm.last_match_time_s

    @property
    def batch_processing_time_s(self) -> float:
        """Policy plus local matcher time for the latest batch."""
        return (
            self._algorithm.last_decision_time_s
            + self._algorithm.last_match_time_s
        )

    def plan(
        self,
        local_actions: PlatformLocalActionView,
        own_shadow_state: PlatformPlanningSnapshot,
        planning: RoutePlanningService,
    ) -> tuple[LocalAssignmentProposal, ...]:
        if (
            local_actions.platform_id != self.platform_id
            or own_shadow_state.platform_id != self.platform_id
            or planning.platform_id != self.platform_id
            or local_actions.frame != own_shadow_state.frame
        ):
            raise ValueError("baseline matcher received foreign state")
        return self._algorithm.plan_for_matcher(
            local_actions,
            own_shadow_state,
            planning,
        )


class RegionalPriorityCrossBidder(CrossBidder):
    """Privacy-preserving bidder backed by region-scoped EV handles.

    ``pool-random`` and ``residual-random`` publish one opaque platform bundle
    whose private receipt contains the region's EV handles.  The environment
    samples one handle from the global pool before private feasibility
    validation.
    The legacy ``all``/``first-random`` modes remain available for the
    auction-backed paths.
    """

    __slots__ = (
        "platform_id",
        "_region_index",
        "_sharing_rate",
        "_seed",
        "_candidate_mode",
        "_query_index",
        "_token_registry",
        "_local_algorithm",
    )

    def __init__(
        self,
        *,
        platform_id: str,
        region_index: RegionIndex,
        sharing_rate: float = 0.3,
        seed: int = 0,
        candidate_mode: str = "all",
        token_registry: Any | None = None,
        local_algorithm: _LocalAlgorithm | None = None,
    ) -> None:
        self.platform_id = platform_id
        self._region_index = region_index
        self._sharing_rate = float(sharing_rate)
        self._seed = int(seed)
        self._candidate_mode = candidate_mode
        self._query_index = 0
        self._token_registry = token_registry
        self._local_algorithm = local_algorithm
        if not 0.0 <= self._sharing_rate <= 1.0:
            raise ValueError("sharing_rate must be in [0, 1]")
        if candidate_mode not in {
            "all",
            "first-random",
            "pool-random",
            "residual-random",
        }:
            raise ValueError("unknown candidate mode")

    @property
    def candidate_mode(self) -> str:
        """Private construction mode used by the environment seam."""
        return self._candidate_mode

    @property
    def cross_selection_mode(self) -> str:
        """Whether the environment must make one global random draw."""
        if self._candidate_mode in {"pool-random", "residual-random"}:
            return "random-single"
        return "auction"

    def build_intents(
        self,
        public_snapshot: Any,
        own_planning_state: PlatformPlanningSnapshot,
    ) -> tuple[CandidateIntentBundle, ...]:
        if own_planning_state.platform_id != self.platform_id:
            raise ValueError("bidder received foreign planning state")
        locally_reserved = (
            self._local_algorithm.local_vehicle_ids_for_frame(
                own_planning_state.frame
            )
            if self._local_algorithm is not None
            else frozenset()
        )
        if self._candidate_mode == "pool-random":
            # Sampling must see every current same-Region EV handle.  Status,
            # capacity, route, and cost are private validation facts and must
            # not pre-filter the uniform draw.
            available = tuple(
                sorted(
                    own_planning_state.vehicles,
                    key=lambda item: item.vehicle_id,
                )
            )
        else:
            available = tuple(
                vehicle
                for vehicle in sorted(
                    own_planning_state.vehicles,
                    key=lambda item: item.vehicle_id,
                )
                if (
                    vehicle.vehicle_id not in locally_reserved
                    and vehicle.status is not VehicleStatus.RETURNING
                    and vehicle.load_count < vehicle.max_capacity
                )
            )
        by_region: dict[str, tuple[str, ...]] = {}
        vehicles_by_region: dict[str, list[VehicleSnapshot]] = {}
        for vehicle in available:
            region_id = self._vehicle_region(vehicle)
            if region_id is not None:
                vehicles_by_region.setdefault(region_id, []).append(vehicle)
        by_region = {
            region_id: tuple(vehicle.vehicle_id for vehicle in vehicles)
            for region_id, vehicles in vehicles_by_region.items()
        }
        bundles: list[CandidateIntentBundle] = []
        for descriptor in sorted(public_snapshot.descriptors, key=lambda item: item.parcel_token):
            if self._token_registry is not None and self._token_registry.owns(descriptor.parcel_token):
                continue
            candidate_ids = by_region.get(descriptor.obfuscated_region_id, ())
            candidates = vehicles_by_region.get(
                descriptor.obfuscated_region_id, ()
            )
            if not candidates:
                continue
            if self._candidate_mode == "first-random":
                rng = random.Random(
                    _stable_seed(self._seed, self.platform_id, descriptor.parcel_token)
                )
                rng.shuffle(candidates)
                candidates = candidates[:1]
            payment = float(descriptor.fare_amount) * self._sharing_rate
            if payment <= 0.0:
                continue
            candidate_groups = (
                (candidate_ids,)
                if self._candidate_mode in {"pool-random", "residual-random"}
                else (tuple(candidates),)
            )
            for candidate_group in candidate_groups:
                intent_token = _opaque_id(
                    "baseline-intent",
                    self.platform_id,
                    descriptor.parcel_token,
                    str(self._query_index),
                )
                self._query_index += 1
                if self._candidate_mode in {"pool-random", "residual-random"}:
                    offer = payment
                else:
                    count = len(by_region.get(descriptor.obfuscated_region_id, ()))
                    # Lower offers win in the shared reverse auction.  This
                    # legacy encoding is never used by random fixed-payment
                    # strategies.
                    epsilon = payment / (1000.0 * (count + 1))
                    offer = max(payment - epsilon * count, payment * 0.5)
                bundles.append(
                    CandidateIntentBundle(
                        server_payload=SealedBidIntent(
                            intent_token=intent_token,
                            parcel_token=descriptor.parcel_token,
                            bidder_platform_id=self.platform_id,
                            privacy_query_id=f"baseline-query:{intent_token}",
                            decision_frame_id=descriptor.decision_frame_id,
                            frozen_offer_amount=offer,
                        ),
                        private_receipt=CandidatePrivateReceipt(
                            intent_token=intent_token,
                            bidder_platform_id=self.platform_id,
                            true_potential_component=0.0,
                            true_beta=0.0,
                            private_candidate_vehicle_ids=(
                                candidate_group
                                if self._candidate_mode
                                in {"pool-random", "residual-random"}
                                else tuple(
                                    vehicle.vehicle_id
                                    for vehicle in candidate_group
                                )
                            ),
                        ),
                    )
                )
        return tuple(bundles)

    def _vehicle_region(self, vehicle: VehicleSnapshot) -> str | None:
        region_id = self._region_index.region_id_for_point(vehicle.current_location)
        if region_id is not None:
            return region_id
        return self._region_index.region_id_for_node_or_none(vehicle.current_road_node_id)


class FixedPaymentRegionalAuctioneer:
    """Select the lowest encoded regional offer and pay sharing_rate * fare."""

    __slots__ = ("sharing_rate", "seed")

    def __init__(self, *, sharing_rate: float = 0.3, seed: int = 0) -> None:
        self.sharing_rate = float(sharing_rate)
        self.seed = int(seed)

    def settle(
        self,
        lots: tuple[OpaqueAuctionLot, ...],
        verified_opaque_intents: tuple[VerifiedSealedIntent, ...],
        serving_quality: ServingQualitySnapshot,
    ) -> tuple[OpaqueAuctionAward, ...]:
        del serving_quality
        lots_by_token = {lot.parcel_token: lot for lot in lots}
        grouped: dict[str, list[VerifiedSealedIntent]] = {}
        for intent in verified_opaque_intents:
            grouped.setdefault(intent.server_payload.parcel_token, []).append(intent)
        awards: list[OpaqueAuctionAward] = []
        for token in sorted(lots_by_token):
            candidates = sorted(
                grouped.get(token, ()),
                key=lambda item: (
                    item.server_payload.frozen_offer_amount,
                    item.server_payload.intent_token,
                ),
            )
            if not candidates:
                continue
            min_offer = candidates[0].server_payload.frozen_offer_amount
            tied = [
                item
                for item in candidates
                if item.server_payload.frozen_offer_amount == min_offer
            ]
            rng = random.Random(_stable_seed(self.seed, token))
            winner = tied[rng.randrange(len(tied))].server_payload
            payment = lots_by_token[token].fare_amount * self.sharing_rate
            if payment <= 0.0 or winner.frozen_offer_amount is None:
                continue
            if winner.frozen_offer_amount > payment:
                continue
            awards.append(
                OpaqueAuctionAward(
                    parcel_token=token,
                    winner_intent_token=winner.intent_token,
                    winner_platform_id=winner.bidder_platform_id,
                    payment_amount=payment,
                    winner_bid_amount=winner.frozen_offer_amount,
                    valid_bidder_count=len(candidates),
                    decision_frame_id=lots_by_token[token].decision_frame_id,
                )
            )
        return tuple(awards)


class SeededRandomFixedPaymentAuctioneer(FixedPaymentRegionalAuctioneer):
    """Fed-LTD fixed-payment adapter after the global EV draw."""

    def settle(
        self,
        lots: tuple[OpaqueAuctionLot, ...],
        verified_opaque_intents: tuple[VerifiedSealedIntent, ...],
        serving_quality: ServingQualitySnapshot,
    ) -> tuple[OpaqueAuctionAward, ...]:
        # The environment has already made the one global EV draw.  Reuse
        # the fixed-payment contract without another candidate selection.
        return super().settle(lots, verified_opaque_intents, serving_quality)


@dataclass(frozen=True, slots=True)
class BaselineComponents:
    """Objects needed to plug one baseline into the common Environment."""

    method: BaselineMethod
    policies: Mapping[str, BaselineBatchPolicy]
    local_matchers: Mapping[str, BaselineLocalMatcher]
    cross_bidders: Mapping[str, CrossBidder]
    auctioneer: Any | None
    release_sanitizers: Mapping[str, Any] | None = None
    serving_quality_provider: Any | None = None
    reuse_existing_cross_components: bool = False

    def environment_kwargs(self) -> dict[str, Any]:
        """Return the exact keyword set accepted by ``Environment.from_prepared``."""
        if self.release_sanitizers is None:
            raise ValueError(
                "release_sanitizers were not supplied; pass the existing "
                "privacy components when reusing a cross mechanism"
            )
        if self.auctioneer is None:
            raise ValueError(
                "auctioneer was not supplied; pass the existing auctioneer "
                "when reusing a cross mechanism"
            )
        if self.serving_quality_provider is None:
            raise ValueError("serving_quality_provider was not supplied")
        return {
            "local_matchers": self.local_matchers,
            "release_sanitizers": self.release_sanitizers,
            "cross_bidders": self.cross_bidders,
            "auctioneer": self.auctioneer,
            "serving_quality_provider": self.serving_quality_provider,
        }

    @property
    def batch_processing_time_s_by_platform(self) -> Mapping[str, float]:
        """Latest policy+matcher wall-clock time, exposed for BPT reporting."""
        return MappingProxyType(
            {
                platform_id: policy.batch_processing_time_s
                for platform_id, policy in self.policies.items()
            }
        )


def build_baseline_components(
    method: BaselineMethod | str,
    config: Any,
    prepared: Any,
    *,
    future_parcels_by_platform: Mapping[str, Iterable[Any]] | None = None,
    random_seed: int | None = None,
    release_sanitizers: Mapping[str, Any] | None = None,
    serving_quality_provider: Any | None = None,
    existing_cross_bidders: Mapping[str, CrossBidder] | None = None,
    existing_auctioneer: Any | None = None,
) -> BaselineComponents:
    """Build policy, local matcher, and cross components for one method.

    ``prepared`` is the same immutable object passed to ``Environment``.  The
    privacy sanitizer and serving-quality provider may be passed through from
    the normal FLTA builder.  For non-CAPA methods, deterministic region-only
    defaults are created when they are omitted; CAPA deliberately keeps the
    caller's PaperCrossBidder/PaperAuctioneer contract when supplied.
    """

    resolved = BaselineMethod.parse(method)
    if resolved is BaselineMethod.FLTA:
        raise ValueError("FLTA is not a baseline component")
    platform_ids = tuple(getattr(config, "platform_ids", ()))
    if not platform_ids:
        platform_ids = tuple(getattr(prepared, "platform_ids", ()))
    if not platform_ids:
        partition = getattr(prepared, "task_partition", None)
        manifest = getattr(partition, "manifest", None)
        platform_ids = tuple(getattr(manifest, "platform_ids", ()))
    if not platform_ids:
        raise ValueError("config or prepared must provide platform_ids")
    road_network = getattr(prepared, "road_network", None)
    region_index = getattr(prepared, "region_index", None)
    station_index = getattr(prepared, "station_index", None)
    if road_network is None:
        raise ValueError("prepared must provide road_network")
    baseline_config = _method_config(
        config,
        seed=int(getattr(config, "master_seed", 0) if random_seed is None else random_seed),
    )
    future = future_parcels_by_platform or {}
    algorithms = {
        platform_id: _LocalAlgorithm(
            method=resolved,
            platform_id=platform_id,
            road_network=road_network,
            config=baseline_config,
            station_index=(
                station_index
                if resolved in {BaselineMethod.CAPA, BaselineMethod.RL_CAPA}
                else None
            ),
            future_parcels=tuple(future.get(platform_id, ())),
        )
        for platform_id in platform_ids
    }
    policies = MappingProxyType(
        {platform_id: BaselineBatchPolicy(algorithm) for platform_id, algorithm in algorithms.items()}
    )
    matchers = MappingProxyType(
        {platform_id: BaselineLocalMatcher(algorithm) for platform_id, algorithm in algorithms.items()}
    )
    is_capa = resolved in {BaselineMethod.CAPA, BaselineMethod.RL_CAPA}
    sanitizers = (
        MappingProxyType(dict(release_sanitizers))
        if release_sanitizers is not None
        else (
            None
            if is_capa
            else _build_default_release_sanitizers(
                platform_ids=platform_ids,
                region_index=region_index,
                seed=baseline_config.random_seed,
            )
        )
    )
    quality_provider = (
        serving_quality_provider
        if serving_quality_provider is not None
        else _build_default_serving_quality_provider(
            platform_ids=platform_ids,
            config=config,
        )
    )
    if is_capa:
        return BaselineComponents(
            method=resolved,
            policies=policies,
            local_matchers=matchers,
            cross_bidders=MappingProxyType(
                dict(existing_cross_bidders or {})
            ),
            auctioneer=existing_auctioneer,
            release_sanitizers=sanitizers,
            serving_quality_provider=quality_provider,
            reuse_existing_cross_components=True,
        )
    if region_index is None:
        raise ValueError("prepared must provide region_index for cross baselines")
    candidate_mode = (
        "residual-random"
        if resolved is BaselineMethod.FED_LTD
        else (
            "pool-random"
            if resolved in {BaselineMethod.MRA, BaselineMethod.IMPGTA}
            else "all"
        )
    )
    bidders = MappingProxyType(
        {
            platform_id: RegionalPriorityCrossBidder(
                platform_id=platform_id,
                region_index=region_index,
                sharing_rate=baseline_config.sharing_rate,
                seed=baseline_config.random_seed,
                candidate_mode=candidate_mode,
                local_algorithm=(
                    algorithms[platform_id]
                    if resolved is BaselineMethod.FED_LTD
                    else None
                ),
                token_registry=(
                    getattr(
                        sanitizers.get(platform_id) if sanitizers is not None else None,
                        "token_registry",
                        None,
                    )
                ),
            )
            for platform_id in platform_ids
        }
    )
    auctioneer = (
        SeededRandomFixedPaymentAuctioneer(
            sharing_rate=baseline_config.sharing_rate,
            seed=baseline_config.random_seed,
        )
        if resolved is BaselineMethod.FED_LTD
        else FixedPaymentRegionalAuctioneer(
            sharing_rate=baseline_config.sharing_rate,
            seed=baseline_config.random_seed,
        )
    )
    return BaselineComponents(
        method=resolved,
        policies=policies,
        local_matchers=matchers,
        cross_bidders=bidders,
        auctioneer=auctioneer,
        release_sanitizers=sanitizers,
        serving_quality_provider=quality_provider,
    )


def _build_default_release_sanitizers(
    *,
    platform_ids: Sequence[str],
    region_index: RegionIndex | None,
    seed: int,
) -> Mapping[str, Any]:
    """Build a private, deterministic region-only sanitizer for ablations."""
    if region_index is None:
        raise ValueError("prepared must provide region_index for release sanitization")
    global_region_ids = frozenset(
        region.region_id for region in region_index.regions
    )
    sanitizers: dict[str, Any] = {}
    for platform_id in platform_ids:
        sanitizers[platform_id] = _BaselineRegionReleaseSanitizer(
            platform_id=platform_id,
            global_region_ids=global_region_ids,
            seed=seed,
        )
    return MappingProxyType(sanitizers)


def _build_default_serving_quality_provider(
    *,
    platform_ids: Sequence[str],
    config: Any,
) -> Any:
    """Use configured static quality when available, otherwise neutral quality."""
    auction = getattr(config, "auction", None)
    score = float(getattr(auction, "static_service_quality", 0.5))
    return _BaselineServingQualityProvider(
        platform_ids=platform_ids,
        static_service_quality=score,
    )


class _BaselineTokenRegistry:
    """Small private token registry used by the default non-FL sanitizer."""

    __slots__ = ("platform_id", "_tokens")

    def __init__(self, platform_id: str) -> None:
        self.platform_id = platform_id
        self._tokens: set[str] = set()

    def register(self, token: str) -> None:
        if token in self._tokens:
            raise ValueError("duplicate baseline parcel token")
        self._tokens.add(token)

    def owns(self, token: str) -> bool:
        return token in self._tokens


class _BaselineRegionReleaseSanitizer:
    """Region-only release adapter with no dependency on the FL privacy stack."""

    __slots__ = (
        "platform_id",
        "_global_region_ids",
        "_seed",
        "_query_counts",
        "_token_registry",
    )

    def __init__(
        self,
        *,
        platform_id: str,
        global_region_ids: frozenset[str],
        seed: int,
    ) -> None:
        self.platform_id = platform_id
        self._global_region_ids = global_region_ids
        self._seed = seed
        self._query_counts: dict[tuple[str, str], int] = {}
        self._token_registry = _BaselineTokenRegistry(platform_id)

    @property
    def token_registry(self) -> _BaselineTokenRegistry:
        return self._token_registry

    def sanitize(self, own_release_view: Any) -> tuple[PublicParcelDescriptor, ...]:
        if own_release_view.platform_id != self.platform_id:
            raise ValueError("baseline sanitizer received foreign platform")
        descriptors: list[PublicParcelDescriptor] = []
        for parcel in sorted(own_release_view.parcels, key=lambda item: item.parcel_id):
            if parcel.region_id not in self._global_region_ids:
                raise ValueError("baseline sanitizer received unknown region")
            key = (own_release_view.frame.episode_id, parcel.parcel_id)
            query_index = self._query_counts.get(key, 0)
            self._query_counts[key] = query_index + 1
            token = _opaque_id(
                "baseline-release",
                str(self._seed),
                self.platform_id,
                own_release_view.frame.episode_id,
                own_release_view.frame.decision_frame_id,
                parcel.parcel_id,
                str(query_index),
            )
            self._token_registry.register(token)
            descriptors.append(
                PublicParcelDescriptor(
                    parcel_token=token,
                    obfuscated_region_id=parcel.region_id,
                    fare_amount=parcel.fare_amount,
                    decision_frame_id=own_release_view.frame.decision_frame_id,
                )
            )
        return tuple(descriptors)


class _BaselineServingQualityProvider:
    """Immutable quality snapshot used when no configured provider is passed."""

    __slots__ = ("_snapshot",)

    def __init__(self, *, platform_ids: Sequence[str], static_service_quality: float) -> None:
        self._snapshot = ServingQualitySnapshot(
            ledger_version=0,
            scores_by_platform_id={
                platform_id: static_service_quality for platform_id in platform_ids
            },
            service_reliability_by_platform_id={
                platform_id: static_service_quality for platform_id in platform_ids
            },
        )

    def snapshot(self) -> ServingQualitySnapshot:
        return self._snapshot


def request_fare(
    request: PickupPlanningRequest,
    requests: Sequence[PickupPlanningRequest] = (),
    *,
    fare_by_parcel: Mapping[str, float] | None = None,
) -> float:
    """Return fare attached to a planning request when available.

    ``PickupPlanningRequest`` intentionally omits fare to keep routing private.
    Policy-side callers pass the observation-derived ``fare_by_parcel`` map;
    pure routing-protocol callers have no fare and therefore use the neutral
    unit fallback.
    """
    if fare_by_parcel is not None:
        value = fare_by_parcel.get(request.parcel_id)
        if value is not None:
            return float(value)
    fare = getattr(request, "fare_amount", None)
    if fare is not None:
        return float(fare)
    for item in requests:
        if item.parcel_id == request.parcel_id:
            value = getattr(item, "fare_amount", None)
            if value is not None:
                return float(value)
    return 1.0


def _close(left: float, right: float) -> bool:
    return abs(float(left) - float(right)) <= 1.0e-12


def _stable_seed(*parts: object) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(blake2b(payload, digest_size=8).digest(), "big")


def _opaque_id(*parts: str) -> str:
    return "baseline-" + blake2b("|".join(parts).encode("utf-8"), digest_size=12).hexdigest()


__all__ = (
    "BaselineBatchPolicy",
    "BaselineComponents",
    "BaselineConfig",
    "BaselineLocalMatcher",
    "BaselineMethod",
    "FixedPaymentRegionalAuctioneer",
    "RegionalPriorityCrossBidder",
    "SeededRandomFixedPaymentAuctioneer",
    "build_baseline_components",
    "request_fare",
)
