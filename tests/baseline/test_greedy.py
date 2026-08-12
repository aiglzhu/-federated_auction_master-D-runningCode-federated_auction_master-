from __future__ import annotations

from dataclasses import replace

import networkx as nx
import numpy as np
import pytest

from baseline.Greedy import (
    GreedyLocalMatcher,
    GreedyParcelPolicy,
    build_neutral_greedy_context,
)
from config import (
    EVConfig,
    ExperimentConfig,
    GreedyConfig,
    SimulationConfig,
)
from env.Domain import (
    DecisionOutcomeCode,
    DecisionFrameRef,
    GeoPoint,
    Parcel,
    ParcelAction,
    ParcelDecisionObservation,
    ParcelStatus,
    ParcelType,
    PickupPlanningRequest,
    PlatformLocalActionView,
    PlatformObservation,
    PlatformPlanningSnapshot,
    RouteInsertionOption,
    RouteStop,
    SanitizedPublicSnapshot,
    Station,
    StationQueueSnapshot,
    StopType,
    VehicleSnapshot,
    VehicleStatus,
)
from env.Environment import Environment
from env.utils.GraphUtils import RoadNetwork, StationIndex
from env.utils.GraphUtils import Region, RegionIndex
from env.utils.TaskUtils import PlatformTaskDataset
from flta.Auction import PaperAuctioneer, StaticServingQualityProvider
from flta.Privacy import (
    DeadlineAwareLocationObfuscator,
    HMACPrivateRandomProvider,
    L2LSH,
    LaplaceBidMechanism,
    PaperCrossBidder,
    PaperReleaseSanitizer,
    PrivacyAccountant,
    PrivateParcelTokenRegistry,
    RegionLandmark,
    RegionSignatureIndex,
    RegionSignatureVerifier,
)


@pytest.fixture
def road_network() -> RoadNetwork:
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(
        (
            ("station_west", {"x": 0.0, "y": 0.0}),
            ("dropoff", {"x": 1.0, "y": 0.0}),
            ("pickup", {"x": 2.0, "y": 0.0}),
            ("isolated", {"x": 4.0, "y": 4.0}),
        )
    )
    graph.add_edge(
        "station_west",
        "dropoff",
        length_m=100.0,
    )
    graph.add_edge("dropoff", "pickup", length_m=200.0)
    return RoadNetwork(graph, source_cache_size=8)


@pytest.fixture
def frame() -> DecisionFrameRef:
    return DecisionFrameRef(
        environment_id="env-1",
        episode_id="episode-1",
        decision_frame_id="frame-1",
        current_time_s=0,
    )


def _point(node_id: str) -> GeoPoint:
    coordinates = {
        "station_west": (0.0, 0.0),
        "pickup": (2.0, 0.0),
        "isolated": (4.0, 4.0),
    }
    longitude, latitude = coordinates[node_id]
    return GeoPoint(
        longitude_deg=longitude,
        latitude_deg=latitude,
    )


def _vehicle(
    platform_id: str = "P1",
    *,
    vehicle_id: str | None = None,
) -> VehicleSnapshot:
    return VehicleSnapshot(
        vehicle_id=vehicle_id or f"{platform_id}-EV1",
        platform_id=platform_id,
        current_road_node_id="station_west",
        current_location=_point("station_west"),
        status=VehicleStatus.IDLE,
        max_capacity=2,
        speed_km_per_s=0.01,
        service_radius_km=10.0,
        load_count=0,
        route_version=0,
        route_stops=(),
        onboard_parcel_ids=(),
        active_leg_target_stop_id=None,
        active_leg_remaining_distance_km=0.0,
    )


def _pickup_observation(
    parcel_id: str,
    *,
    road_node_id: str = "pickup",
    deadline_s: int = 500,
    fare_amount: float = 10.0,
) -> ParcelDecisionObservation:
    return ParcelDecisionObservation(
        parcel_id=parcel_id,
        origin_platform_id="P1",
        road_node_id=road_node_id,
        location=_point(road_node_id),
        region_id="R1",
        arrival_time_s=0,
        deadline_s=deadline_s,
        fare_amount=fare_amount,
        status=ParcelStatus.WAITING,
    )


def _observation(
    frame: DecisionFrameRef,
    *,
    pickups: tuple[ParcelDecisionObservation, ...],
) -> PlatformObservation:
    return PlatformObservation(
        frame=frame,
        platform_id="P1",
        waiting_pickups=pickups,
        vehicles=(_vehicle(),),
        station_queues=(
            StationQueueSnapshot(
                station_id="S1",
                platform_id="P1",
                queued_dropoff_count=0,
            ),
        ),
    )


def test_positive_feasible_local_net_utility_selects_local(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
) -> None:
    config = ExperimentConfig()
    policy = GreedyParcelPolicy(
        platform_id="P1",
        road_network=road_network,
        greedy_config=config.greedy,
        routing_config=replace(
            config.routing,
            candidate_ev_limit=1,
        ),
        travel_cost_per_km=config.reward.travel_cost_per_km,
    )
    observation = _observation(
        frame,
        pickups=(_pickup_observation("pickup-1"),),
    )

    batch = policy.decide(
        build_neutral_greedy_context(
            observation=observation,
            config=config,
        )
    )

    assert batch.platform_id == "P1"
    assert batch.frame == frame
    assert tuple(
        (decision.parcel_id, decision.action)
        for decision in batch.decisions
    ) == (("pickup-1", ParcelAction.LOCAL),)


def test_infeasible_local_uses_configured_slack_threshold_for_wait_or_release(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
) -> None:
    config = replace(
        ExperimentConfig(),
        greedy=GreedyConfig(
            min_local_net_utility_amount=0.0,
            release_deadline_slack_threshold_s=100,
        ),
    )
    policy = GreedyParcelPolicy(
        platform_id="P1",
        road_network=road_network,
        greedy_config=config.greedy,
        routing_config=replace(
            config.routing,
            candidate_ev_limit=1,
        ),
        travel_cost_per_km=config.reward.travel_cost_per_km,
    )
    observation = _observation(
        frame,
        pickups=(
            _pickup_observation(
                "wait",
                road_node_id="isolated",
                deadline_s=500,
            ),
            _pickup_observation(
                "release",
                road_node_id="isolated",
                deadline_s=100,
            ),
        ),
    )

    batch = policy.decide(
        build_neutral_greedy_context(
            observation=observation,
            config=config,
        )
    )

    assert tuple(
        (decision.parcel_id, decision.action)
        for decision in batch.decisions
    ) == (
        ("release", ParcelAction.RELEASE),
        ("wait", ParcelAction.WAIT),
    )


def test_non_positive_local_utility_does_not_select_local(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
) -> None:
    config = replace(
        ExperimentConfig(),
        greedy=GreedyConfig(
            min_local_net_utility_amount=0.0,
            release_deadline_slack_threshold_s=100,
        ),
    )
    policy = GreedyParcelPolicy(
        platform_id="P1",
        road_network=road_network,
        greedy_config=config.greedy,
        routing_config=replace(
            config.routing,
            candidate_ev_limit=1,
        ),
        travel_cost_per_km=100.0,
    )
    observation = _observation(
        frame,
        pickups=(
            _pickup_observation(
                "unprofitable",
                deadline_s=500,
                fare_amount=0.0,
            ),
        ),
    )

    batch = policy.decide(
        build_neutral_greedy_context(
            observation=observation,
            config=config,
        )
    )

    assert batch.decisions[0].action is ParcelAction.WAIT


class _PlanningSpy:
    platform_id = "P1"

    def __init__(
        self,
        options_by_parcel_id: dict[
            str,
            tuple[RouteInsertionOption, ...],
        ],
    ) -> None:
        self.options_by_parcel_id = options_by_parcel_id
        self.calls: list[
            tuple[str, PlatformPlanningSnapshot]
        ] = []

    def feasible_insertions(
        self,
        parcel: PickupPlanningRequest,
        own_planning_state: PlatformPlanningSnapshot,
    ) -> tuple[RouteInsertionOption, ...]:
        self.calls.append((parcel.parcel_id, own_planning_state))
        return self.options_by_parcel_id.get(parcel.parcel_id, ())


def _request(
    parcel_id: str,
    *,
    deadline_s: int,
) -> PickupPlanningRequest:
    return PickupPlanningRequest(
        parcel_id=parcel_id,
        origin_platform_id="P1",
        road_node_id="pickup",
        arrival_time_s=0,
        deadline_s=deadline_s,
        capacity_units=1,
    )


def _option(
    parcel_id: str,
    *,
    vehicle_id: str,
    extra_distance_km: float,
) -> RouteInsertionOption:
    stop = RouteStop(
        stop_id=f"pickup:{parcel_id}:{vehicle_id}",
        stop_type=StopType.PICKUP,
        road_node_id="pickup",
        parcel_id=parcel_id,
        station_id=None,
        deadline_s=500,
        load_delta=1,
    )
    return RouteInsertionOption(
        parcel_id=parcel_id,
        vehicle_id=vehicle_id,
        insertion_index=0,
        extra_distance_km=extra_distance_km,
        projected_pickup_time_s=30.0,
        base_route_version=0,
        proposed_route_stops=(stop,),
        projected_arrival_times_s=(30.0,),
        projected_load_counts=(1,),
    )


def test_local_matcher_uses_injected_planning_and_stable_tie_breaks(
    frame: DecisionFrameRef,
) -> None:
    vehicles = (
        _vehicle(vehicle_id="P1-EV1"),
        _vehicle(vehicle_id="P1-EV2"),
    )
    planning_state = PlatformPlanningSnapshot(
        frame=frame,
        platform_id="P1",
        vehicles=vehicles,
    )
    urgent = _request("urgent", deadline_s=100)
    later = _request("later", deadline_s=500)
    planning = _PlanningSpy(
        {
            "urgent": (
                _option(
                    "urgent",
                    vehicle_id="P1-EV2",
                    extra_distance_km=0.2,
                ),
                _option(
                    "urgent",
                    vehicle_id="P1-EV1",
                    extra_distance_km=0.2,
                ),
            ),
            "later": (),
        }
    )
    matcher = GreedyLocalMatcher(platform_id="P1")

    proposals = matcher.plan(
        PlatformLocalActionView(
            frame=frame,
            platform_id="P1",
            local_pickups=(later, urgent),
        ),
        planning_state,
        planning,
    )

    assert tuple(item.parcel_id for item in proposals) == ("urgent",)
    assert proposals[0].vehicle_id == "P1-EV1"
    assert tuple(item[0] for item in planning.calls) == (
        "urgent",
        "later",
    )
    later_shadow = planning.calls[1][1]
    updated_vehicle = next(
        vehicle
        for vehicle in later_shadow.vehicles
        if vehicle.vehicle_id == "P1-EV1"
    )
    assert updated_vehicle.route_version == 1
    assert updated_vehicle.route_stops == (
        proposals[0].insertion.proposed_route_stops
    )
    assert not hasattr(matcher, "environment")


def test_neutral_context_and_policy_are_deterministic_and_platform_private(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
) -> None:
    config = ExperimentConfig()
    observation = _observation(
        frame,
        pickups=(_pickup_observation("pickup-1"),),
    )
    context = build_neutral_greedy_context(
        observation=observation,
        config=config,
    )
    policy = GreedyParcelPolicy(
        platform_id="P1",
        road_network=road_network,
        greedy_config=config.greedy,
        routing_config=replace(
            config.routing,
            candidate_ev_limit=1,
        ),
        travel_cost_per_km=config.reward.travel_cost_per_km,
    )

    assert all(
        set(embedding.values) == {0.0}
        for embedding in (
            context.federated_knowledge.embeddings_by_parcel_id.values()
        )
    )
    assert context.own_release_history.normalized_features == ()
    assert policy.decide(context) == policy.decide(context)
    assert not hasattr(policy, "environment")
    assert not hasattr(policy, "other_platform_states")


class _NoReleaseSanitizer:
    def __init__(self, platform_id: str) -> None:
        self.platform_id = platform_id

    def sanitize(self, own_release_view: object) -> tuple[object, ...]:
        del own_release_view
        return ()


class _NoCrossBidder:
    def __init__(self, platform_id: str) -> None:
        self.platform_id = platform_id

    def build_intents(
        self,
        public_snapshot: SanitizedPublicSnapshot,
        own_planning_state: PlatformPlanningSnapshot,
    ) -> tuple[object, ...]:
        del public_snapshot, own_planning_state
        return ()


class _NoAuction:
    def settle(self, *args: object) -> tuple[object, ...]:
        del args
        raise AssertionError("local-only greedy integration cannot auction")


def test_greedy_policy_and_matcher_run_through_common_environment(
    road_network: RoadNetwork,
) -> None:
    config = replace(
        ExperimentConfig(),
        simulation=SimulationConfig(
            platform_num=2,
            start_time_s=0,
            end_time_s=60,
            step_size_s=20,
        ),
        ev=EVConfig(
            vehicles_per_platform=1,
            speed_km_per_s=0.01,
            vehicle_capacity=2,
            service_radius_km=10.0,
            dropoff_load_target=1,
        ),
        routing=replace(
            ExperimentConfig().routing,
            candidate_ev_limit=1,
        ),
    )
    pickup = Parcel(
        parcel_id="pickup-1",
        parcel_type=ParcelType.PICKUP,
        origin_platform_id="P1",
        road_node_id="pickup",
        location=_point("pickup"),
        region_id="R1",
        arrival_time_s=0,
        deadline_s=100,
        fare_amount=10.0,
        dispatch_station_id=None,
    )
    station_index = StationIndex(
        stations=(
            Station(
                station_id="S1",
                region_id="R1",
                road_node_id="station_west",
                location=_point("station_west"),
            ),
        ),
        road_network=road_network,
    )
    policies = {
        platform_id: GreedyParcelPolicy(
            platform_id=platform_id,
            road_network=road_network,
            greedy_config=config.greedy,
            routing_config=config.routing,
            travel_cost_per_km=config.reward.travel_cost_per_km,
        )
        for platform_id in config.platform_ids
    }
    environment = Environment.from_components(
        config=config,
        road_network=road_network,
        station_index=station_index,
        platform_datasets={
            "P1": PlatformTaskDataset(
                platform_id="P1",
                pickup_parcels=(pickup,),
                dropoff_parcels=(),
                active_region_ids=frozenset({"R1"}),
            ),
            "P2": PlatformTaskDataset(
                platform_id="P2",
                pickup_parcels=(),
                dropoff_parcels=(),
                active_region_ids=frozenset({"R1"}),
            ),
        },
        initial_vehicles={
            platform_id: (_vehicle(platform_id),)
            for platform_id in config.platform_ids
        },
        local_matchers={
            platform_id: GreedyLocalMatcher(
                platform_id=platform_id
            )
            for platform_id in config.platform_ids
        },
        release_sanitizers={
            platform_id: _NoReleaseSanitizer(platform_id)
            for platform_id in config.platform_ids
        },
        cross_bidders={
            platform_id: _NoCrossBidder(platform_id)
            for platform_id in config.platform_ids
        },
        auctioneer=_NoAuction(),
        serving_quality_provider=StaticServingQualityProvider.from_config(
            platform_ids=config.platform_ids,
            config=config.auction,
        ),
        environment_id="greedy-integration",
    )
    observations = environment.reset(seed=1)
    actions = {
        platform_id: policies[platform_id].decide(
            build_neutral_greedy_context(
                observation=observations[platform_id],
                config=config,
            )
        )
        for platform_id in config.platform_ids
    }

    result = environment.step(actions)

    assert result.platform_results[
        "P1"
    ].decision_outcomes[0].outcome_code is (
        DecisionOutcomeCode.LOCAL_COMMITTED
    )
    assert result.platform_results["P2"].decision_outcomes == ()


def test_greedy_cross_loop_uses_production_paper_privacy_and_auction(
    road_network: RoadNetwork,
) -> None:
    config = replace(
        ExperimentConfig(),
        simulation=SimulationConfig(
            platform_num=2,
            start_time_s=0,
            end_time_s=60,
            step_size_s=20,
        ),
        greedy=replace(
            ExperimentConfig().greedy,
            release_deadline_slack_threshold_s=100,
        ),
        ev=EVConfig(
            vehicles_per_platform=1,
            speed_km_per_s=0.01,
            vehicle_capacity=2,
            service_radius_km=10.0,
            dropoff_load_target=1,
        ),
        routing=replace(
            ExperimentConfig().routing,
            candidate_ev_limit=1,
        ),
    )
    pickup = Parcel(
        parcel_id="cross-pickup",
        parcel_type=ParcelType.PICKUP,
        origin_platform_id="P1",
        road_node_id="pickup",
        location=_point("pickup"),
        region_id="R1",
        arrival_time_s=0,
        deadline_s=100,
        fare_amount=10.0,
        dispatch_station_id=None,
    )
    station_index = StationIndex(
        stations=(
            Station(
                station_id="S1",
                region_id="R1",
                road_node_id="station_west",
                location=_point("station_west"),
            ),
        ),
        road_network=road_network,
    )
    region_index = RegionIndex(
        regions=(
            Region(
                region_id="R1",
                node_ids=frozenset(road_network.node_ids),
            ),
        ),
        graph_node_ids=road_network.node_ids,
    )
    signature_index = RegionSignatureIndex(
        lsh=L2LSH(
            projections=np.asarray(
                ((1.0, 0.0),),
                dtype=np.float64,
            ),
            offsets=np.asarray((0.0,), dtype=np.float64),
            bucket_width=100.0,
        ),
        landmarks=(
            RegionLandmark(
                region_id="R1",
                location=_point("station_west"),
            ),
        ),
    )
    registries: dict[str, PrivateParcelTokenRegistry] = {}
    sanitizers: dict[str, PaperReleaseSanitizer] = {}
    bidders: dict[str, PaperCrossBidder] = {}
    accountants: dict[str, PrivacyAccountant] = {}
    for index, platform_id in enumerate(config.platform_ids, start=1):
        provider = HMACPrivateRandomProvider(
            bytes((index,)) * 32
        )
        registry = PrivateParcelTokenRegistry(
            platform_id=platform_id
        )
        accountant = PrivacyAccountant(platform_id=platform_id)
        registries[platform_id] = registry
        accountants[platform_id] = accountant
        sanitizers[platform_id] = PaperReleaseSanitizer(
            platform_id=platform_id,
            obfuscator=DeadlineAwareLocationObfuscator(
                signature_index=signature_index,
                random_provider=provider,
                time_threshold_s=120,
                max_travel_speed_km_per_s=3.0,
            ),
            submission_verifier=RegionSignatureVerifier(
                signature_index
            ),
            token_registry=registry,
            random_provider=provider,
        )
        bidders[platform_id] = PaperCrossBidder(
            platform_id=platform_id,
            supported_region_ids=frozenset(("R1",)),
            region_index=region_index,
            auction_config=config.auction,
            laplace_mechanism=LaplaceBidMechanism(
                platform_id=platform_id,
                config=config.privacy,
                random_provider=provider,
                accountant=accountant,
            ),
            own_token_registry=registry,
        )
    policies = {
        platform_id: GreedyParcelPolicy(
            platform_id=platform_id,
            road_network=road_network,
            greedy_config=config.greedy,
            routing_config=config.routing,
            travel_cost_per_km=config.reward.travel_cost_per_km,
        )
        for platform_id in config.platform_ids
    }
    environment = Environment.from_components(
        config=config,
        road_network=road_network,
        station_index=station_index,
        platform_datasets={
            "P1": PlatformTaskDataset(
                platform_id="P1",
                pickup_parcels=(pickup,),
                dropoff_parcels=(),
                active_region_ids=frozenset(("R1",)),
            ),
            "P2": PlatformTaskDataset(
                platform_id="P2",
                pickup_parcels=(),
                dropoff_parcels=(),
                active_region_ids=frozenset(("R1",)),
            ),
        },
        initial_vehicles={
            "P1": (
                replace(
                    _vehicle("P1"),
                    current_road_node_id="isolated",
                    current_location=_point("isolated"),
                ),
            ),
            "P2": (_vehicle("P2"),),
        },
        local_matchers={
            platform_id: GreedyLocalMatcher(
                platform_id=platform_id
            )
            for platform_id in config.platform_ids
        },
        release_sanitizers=sanitizers,
        cross_bidders=bidders,
        auctioneer=PaperAuctioneer(config=config.auction),
        serving_quality_provider=StaticServingQualityProvider.from_config(
            platform_ids=config.platform_ids,
            config=config.auction,
        ),
        environment_id="paper-greedy-cross-loop",
    )
    observations = environment.reset(seed=7)

    first = environment.step(
        {
            platform_id: policies[platform_id].decide(
                build_neutral_greedy_context(
                    observation=observations[platform_id],
                    config=config,
                )
            )
            for platform_id in config.platform_ids
        }
    )

    assert first.platform_results[
        "P1"
    ].decision_outcomes[0].outcome_code is (
        DecisionOutcomeCode.RELEASE_PENDING
    )
    assert first.platform_results["P2"].serving_assignment_receipts == ()
    assert accountants["P1"].snapshot().intent_count == 0
    assert accountants["P2"].snapshot().intent_count == 1
    assert environment.serving_quality.scores_by_platform_id["P2"] == 0.0

    second = environment.step(
        {
            platform_id: policies[platform_id].decide(
                build_neutral_greedy_context(
                    observation=(
                        first.platform_results[
                            platform_id
                        ].next_observation
                    ),
                    config=config,
                )
            )
            for platform_id in config.platform_ids
        }
    )

    assert second.platform_results["P1"].decision_outcomes == ()
    assert len(second.platform_results["P1"].release_resolutions) == 1
    assert len(second.platform_results["P2"].serving_assignment_receipts) == 1
    assert environment.serving_quality.scores_by_platform_id["P2"] == 1.0
    assert environment.serving_quality.ledger_version == 2
