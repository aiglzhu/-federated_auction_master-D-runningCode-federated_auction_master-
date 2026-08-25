from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import networkx as nx
import pytest

from baseline.Methods import (
    BaselineConfig,
    BaselineMethod,
    FixedPaymentRegionalAuctioneer,
    RegionalPriorityCrossBidder,
    SeededRandomFixedPaymentAuctioneer,
    _LocalAlgorithm,
    _request_from_observation,
    build_baseline_components,
)
from env.Domain import (
    DecisionFrameRef,
    FrozenFederatedEmbedding,
    FrozenFederatedKnowledgeBatch,
    GeoPoint,
    OwnReleaseHistorySnapshot,
    ParcelAction,
    ParcelDecision,
    ParcelDecisionObservation,
    ParcelStatus,
    PlatformObservation,
    RouteStop,
    ServingQualitySnapshot,
    StationQueueSnapshot,
    Station,
    VehicleSnapshot,
    VehicleStatus,
    VerifiedSealedIntent,
    OpaqueAuctionLot,
    PickupPlanningRequest,
    PlatformPlanningSnapshot,
    PublicParcelDescriptor,
    SealedBidIntent,
    SanitizedPublicSnapshot,
    StopType,
    RouteInsertionOption,
)
from env.utils.GraphUtils import Region, RegionIndex, RoadNetwork, StationIndex
from env.utils.RouteUtils import RoutePlanningServiceImpl


def _network() -> tuple[RoadNetwork, RegionIndex]:
    graph = nx.MultiDiGraph()
    graph.add_node("station", x=0.0, y=0.0)
    graph.add_node("pickup", x=1.0, y=0.0)
    graph.add_edge("station", "pickup", length_m=100.0)
    graph.add_edge("pickup", "station", length_m=100.0)
    road_network = RoadNetwork(graph, source_cache_size=8)
    regions = RegionIndex(
        regions=(
            Region(
                region_id="R1",
                node_ids=frozenset({"station", "pickup"}),
                bounds=(-1.0, -1.0, 2.0, 1.0),
            ),
        ),
        graph_node_ids=road_network.node_id_set,
    )
    return road_network, regions


def _frame(number: int = 1) -> DecisionFrameRef:
    return DecisionFrameRef(
        environment_id="env-1",
        episode_id="episode-1",
        decision_frame_id=f"frame-{number}",
        current_time_s=0,
    )


def _vehicle(
    capacity: int = 1,
    *,
    vehicle_id: str = "P1-EV1",
    current_road_node_id: str = "station",
    status: VehicleStatus = VehicleStatus.IDLE,
    load_count: int = 0,
    route_stops: tuple[RouteStop, ...] = (),
    onboard_parcel_ids: tuple[str, ...] = (),
) -> VehicleSnapshot:
    return VehicleSnapshot(
        vehicle_id=vehicle_id,
        platform_id="P1",
        current_road_node_id=current_road_node_id,
        current_location=GeoPoint(longitude_deg=0.0, latitude_deg=0.0),
        status=status,
        max_capacity=capacity,
        speed_km_per_s=0.01,
        service_radius_km=10.0,
        load_count=load_count,
        route_version=0,
        route_stops=route_stops,
        onboard_parcel_ids=onboard_parcel_ids,
        active_leg_target_stop_id=None,
        active_leg_remaining_distance_km=0.0,
    )


def _pickup(
    parcel_id: str,
    fare: float,
    deadline: int,
    *,
    road_node_id: str = "pickup",
) -> ParcelDecisionObservation:
    return ParcelDecisionObservation(
        parcel_id=parcel_id,
        origin_platform_id="P1",
        road_node_id=road_node_id,
        location=GeoPoint(longitude_deg=1.0, latitude_deg=0.0),
        region_id="R1",
        arrival_time_s=0,
        deadline_s=deadline,
        fare_amount=fare,
        status=ParcelStatus.WAITING,
    )


def _request(parcel_id: str, deadline: int = 100) -> PickupPlanningRequest:
    return PickupPlanningRequest(
        parcel_id=parcel_id,
        origin_platform_id="P1",
        road_node_id="pickup",
        arrival_time_s=0,
        deadline_s=deadline,
        capacity_units=1,
    )


def _context(observation: PlatformObservation) -> object:
    return SimpleNamespace(
        raw_environment_observation=observation,
        own_release_history=OwnReleaseHistorySnapshot(
            platform_id="P1",
            schema_version=1,
            normalized_features=(0.0,),
        ),
        federated_knowledge=FrozenFederatedKnowledgeBatch(
            frame=observation.frame,
            platform_id="P1",
            federated_round_id=0,
            federated_model_version=0,
            embeddings_by_parcel_id={
                item.parcel_id: FrozenFederatedEmbedding(
                    federated_round_id=0,
                    federated_model_version=0,
                    values=(0.0,),
                )
                for item in observation.waiting_pickups
            },
        ),
    )


def _prepared() -> tuple[SimpleNamespace, dict[str, object]]:
    road_network, region_index = _network()
    station_index = StationIndex(
        stations=(
            Station(
                station_id="S1",
                region_id="R1",
                road_node_id="station",
                location=GeoPoint(longitude_deg=0.0, latitude_deg=0.0),
            ),
        ),
        road_network=road_network,
    )
    prepared = SimpleNamespace(
        road_network=road_network,
        region_index=region_index,
        station_index=station_index,
        platform_ids=("P1",),
    )
    return prepared, {"P1": object()}


def _config(**kwargs: object) -> SimpleNamespace:
    return SimpleNamespace(
        platform_ids=("P1",),
        master_seed=17,
        reward=SimpleNamespace(travel_cost_per_km=0.05),
        routing=SimpleNamespace(insertion_candidate_limit=None),
        auction=SimpleNamespace(sharing_rate=0.3, static_service_quality=0.5),
        **kwargs,
    )


def test_localsum_is_deadline_ordered_and_waits_on_the_unmatched_tail() -> None:
    prepared, sanitizers = _prepared()
    components = build_baseline_components(
        BaselineMethod.LOCALSUM,
        _config(),
        prepared,
        release_sanitizers=sanitizers,
        serving_quality_provider=object(),
    )
    observation = PlatformObservation(
        frame=_frame(),
        platform_id="P1",
        waiting_pickups=(
            _pickup("later", fare=1.0, deadline=200),
            _pickup("urgent", fare=9.0, deadline=100),
        ),
        vehicles=(_vehicle(capacity=1),),
        station_queues=(
            StationQueueSnapshot(
                station_id="S1",
                platform_id="P1",
                queued_dropoff_count=0,
            ),
        ),
    )

    batch = components.policies["P1"].decide(_context(observation))

    assert tuple((item.parcel_id, item.action) for item in batch.decisions) == (
        ("urgent", ParcelAction.LOCAL),
        ("later", ParcelAction.WAIT),
    )
    assert components.policies["P1"].last_decision_time_s >= 0.0


def test_capa_eq6_threshold_uses_capacity_detour_pair_history() -> None:
    prepared, sanitizers = _prepared()
    components = build_baseline_components(
        BaselineMethod.CAPA,
        _config(),
        prepared,
        release_sanitizers=sanitizers,
        serving_quality_provider=object(),
    )
    observation = PlatformObservation(
        frame=_frame(),
        platform_id="P1",
        waiting_pickups=(
            _pickup("high", fare=10.0, deadline=100, road_node_id="station"),
        ),
        vehicles=(
            _vehicle(
                capacity=4,
                vehicle_id="P1-EV1",
                current_road_node_id="pickup",
                load_count=1,
            ),
            _vehicle(
                capacity=4,
                vehicle_id="P1-EV2",
                load_count=1,
                current_road_node_id="pickup",
            ),
        ),
        station_queues=(),
    )
    first = components.policies["P1"].decide(_context(observation))
    assert first.decisions[0].action is ParcelAction.LOCAL

    second_observation = PlatformObservation(
        frame=_frame(2),
        platform_id="P1",
        waiting_pickups=(_pickup("low", fare=1.0, deadline=100),),
        vehicles=(_vehicle(capacity=1),),
        station_queues=(),
    )
    second = components.policies["P1"].decide(_context(second_observation))
    assert second.decisions[0].action is ParcelAction.RELEASE

    algorithm = components.policies["P1"]._algorithm
    assert algorithm._threshold_count == 3
    # The empty route is closed through the nearest Station endpoint.  From
    # the non-station current node to the station request, detour/base = 1;
    # with capacity ratio 0.5, Eq.6 is 0.75 for both first-batch pairs.  The
    # capacity-one second-batch pair contributes zero, independent of fare.
    assert algorithm._threshold_sum == pytest.approx(2 * 0.75)


def test_capa_keeps_initial_best_vehicle_when_shadow_invalidates_it() -> None:
    prepared, _ = _prepared()
    algorithm = _LocalAlgorithm(
        method=BaselineMethod.CAPA,
        platform_id="P1",
        road_network=prepared.road_network,
        station_index=prepared.station_index,
        config=BaselineConfig(omega=0.0),
    )
    requests = (_request("p1", deadline=100), _request("p2", deadline=101))
    state = PlatformPlanningSnapshot(
        frame=_frame(),
        platform_id="P1",
        vehicles=(
            _vehicle(capacity=1, vehicle_id="P1-EV1"),
            _vehicle(capacity=1, vehicle_id="P1-EV2"),
        ),
    )

    proposals = algorithm._capa(
        requests,
        state,
        RoutePlanningServiceImpl("P1", prepared.road_network),
    )

    assert [(item.parcel_id, item.vehicle_id) for item in proposals] == [
        ("p1", "P1-EV1"),
    ]


def test_localsum_does_not_use_a_full_ev_after_a_dropoff() -> None:
    prepared, sanitizers = _prepared()
    components = build_baseline_components(
        BaselineMethod.LOCALSUM,
        _config(),
        prepared,
        release_sanitizers=sanitizers,
        serving_quality_provider=object(),
    )
    occupied_dropoff = RouteStop(
        stop_id="drop:occupied",
        stop_type=StopType.DROPOFF,
        road_node_id="pickup",
        parcel_id="occupied",
        station_id=None,
        deadline_s=None,
        load_delta=-1,
    )
    observation = PlatformObservation(
        frame=_frame(),
        platform_id="P1",
        waiting_pickups=(_pickup("new", fare=10.0, deadline=100),),
        vehicles=(
            _vehicle(
                capacity=1,
                load_count=1,
                route_stops=(occupied_dropoff,),
                onboard_parcel_ids=("occupied",),
            ),
        ),
        station_queues=(),
    )

    batch = components.policies["P1"].decide(_context(observation))

    assert batch.decisions[0].action is ParcelAction.WAIT


def test_mra_single_feasible_pair_uses_singleton_bid_and_commits() -> None:
    prepared, sanitizers = _prepared()
    components = build_baseline_components(
        BaselineMethod.MRA,
        _config(),
        prepared,
        release_sanitizers=sanitizers,
        serving_quality_provider=object(),
    )
    observation = PlatformObservation(
        frame=_frame(),
        platform_id="P1",
        waiting_pickups=(_pickup("only", fare=10.0, deadline=100),),
        vehicles=(_vehicle(capacity=1),),
        station_queues=(),
    )

    batch = components.policies["P1"].decide(_context(observation))
    algorithm = components.policies["P1"]._algorithm
    request = _request_from_observation(observation.waiting_pickups[0])
    state = PlatformPlanningSnapshot(
        frame=observation.frame,
        platform_id="P1",
        vehicles=observation.vehicles,
    )
    edges = algorithm._mra_edges(
        (request,),
        state,
        RoutePlanningServiceImpl("P1", prepared.road_network),
    )

    assert batch.decisions[0].action is ParcelAction.LOCAL
    assert len(edges) == 1
    assert [
        (edge.parcel_id, edge.option.vehicle_id)
        for edge in edges
    ] == [("only", "P1-EV1")]
    assert edges[0].bid == pytest.approx(
        algorithm.config.mra_base_price
        + algorithm.config.mra_sharing_rate * 10.0
    )


def test_mra_accepts_task_minimum_without_vehicle_minimum() -> None:
    road_network, _ = _network()
    algorithm = _LocalAlgorithm(
        method=BaselineMethod.MRA,
        platform_id="P1",
        road_network=road_network,
        config=BaselineConfig(travel_cost_per_km=0.05),
    )
    requests = (
        _request("a", deadline=100),
        _request("b", deadline=101),
        _request("c", deadline=102),
    )
    vehicle_ids = ("P1-EV1", "P1-EV2", "P1-EV3")
    state = PlatformPlanningSnapshot(
        frame=_frame(),
        platform_id="P1",
        vehicles=tuple(_vehicle(capacity=3, vehicle_id=vehicle_id) for vehicle_id in vehicle_ids),
    )

    def option(
        parcel_id: str,
        vehicle_id: str,
        extra_distance_km: float,
    ) -> RouteInsertionOption:
        stop = RouteStop(
            stop_id=f"pickup:{parcel_id}:{vehicle_id}",
            stop_type=StopType.PICKUP,
            road_node_id="pickup",
            parcel_id=parcel_id,
            station_id=None,
            deadline_s=100,
            load_delta=1,
        )
        return RouteInsertionOption(
            parcel_id=parcel_id,
            vehicle_id=vehicle_id,
            insertion_index=0,
            extra_distance_km=extra_distance_km,
            projected_pickup_time_s=1.0,
            base_route_version=0,
            proposed_route_stops=(stop,),
            projected_arrival_times_s=(1.0,),
            projected_load_counts=(1,),
            planning_time_s=0,
        )

    class StaticPlanning:
        platform_id = "P1"

        def feasible_insertions(
            self,
            request: PickupPlanningRequest,
            planning_state: PlatformPlanningSnapshot,
        ) -> tuple[RouteInsertionOption, ...]:
            extra_distance_km = 0.0 if request.parcel_id == "c" else 1.0
            return tuple(
                option(request.parcel_id, vehicle.vehicle_id, extra_distance_km)
                for vehicle in sorted(
                    planning_state.vehicles,
                    key=lambda item: item.vehicle_id,
                )
            )

    proposals = algorithm._mra(requests, state, StaticPlanning())

    assert [(item.parcel_id, item.vehicle_id) for item in proposals] == [
        ("a", "P1-EV1"),
        ("b", "P1-EV2"),
        ("c", "P1-EV3"),
    ]


def test_fed_ltd_plans_each_request_once_with_sparse_assignment() -> None:
    road_network, _ = _network()
    algorithm = _LocalAlgorithm(
        method=BaselineMethod.FED_LTD,
        platform_id="P1",
        road_network=road_network,
        config=BaselineConfig(travel_cost_per_km=0.05),
    )
    requests = (_request("p1"), _request("p2", deadline=110))
    state = PlatformPlanningSnapshot(
        frame=_frame(),
        platform_id="P1",
        vehicles=(
            _vehicle(vehicle_id="P1-EV1"),
            _vehicle(vehicle_id="P1-EV2"),
        ),
    )
    delegate = RoutePlanningServiceImpl("P1", road_network)

    class CountingPlanning:
        platform_id = "P1"

        def __init__(self) -> None:
            self.calls: list[str] = []

        def feasible_insertions(
            self,
            request: PickupPlanningRequest,
            planning_state: PlatformPlanningSnapshot,
        ) -> tuple[RouteInsertionOption, ...]:
            self.calls.append(request.parcel_id)
            return delegate.feasible_insertions(request, planning_state)

    planning = CountingPlanning()
    proposals = algorithm._fed_ltd(requests, state, planning)

    assert len(proposals) == 2
    assert [(item.parcel_id, item.vehicle_id) for item in proposals] == [
        ("p1", "P1-EV1"),
        ("p2", "P1-EV2"),
    ]
    assert planning.calls == ["p1", "p2"]


def test_local_plan_ev_is_removed_from_cross_residual_candidates() -> None:
    prepared, sanitizers = _prepared()
    components = build_baseline_components(
        BaselineMethod.FED_LTD,
        _config(),
        prepared,
        release_sanitizers=sanitizers,
        serving_quality_provider=object(),
    )
    frame = _frame()
    observation = PlatformObservation(
        frame=frame,
        platform_id="P1",
        waiting_pickups=(_pickup("local", fare=10.0, deadline=100),),
        vehicles=(
            _vehicle(vehicle_id="P1-EV1"),
            _vehicle(vehicle_id="P1-EV2"),
        ),
        station_queues=(),
    )
    components.policies["P1"].decide(_context(observation))
    reserved = components.policies["P1"]._algorithm.local_vehicle_ids_for_frame(frame)
    public = SanitizedPublicSnapshot(
        frame=frame,
        descriptors=(
            PublicParcelDescriptor(
                parcel_token="released-token",
                obfuscated_region_id="R1",
                fare_amount=10.0,
                decision_frame_id=frame.decision_frame_id,
            ),
        ),
    )

    bundles = components.cross_bidders["P1"].build_intents(
        public,
        PlatformPlanningSnapshot(
            frame=frame,
            platform_id="P1",
            vehicles=observation.vehicles,
        ),
    )

    assert reserved
    assert bundles
    assert all(
        not (set(bundle.private_receipt.private_candidate_vehicle_ids) & reserved)
        for bundle in bundles
    )


def test_random_pool_publishes_one_bundle_with_all_same_region_ev_handles() -> None:
    road_network, region_index = _network()
    bidder = RegionalPriorityCrossBidder(
        platform_id="P2",
        region_index=region_index,
        sharing_rate=0.3,
        seed=17,
        candidate_mode="pool-random",
    )
    frame = _frame()
    public = SanitizedPublicSnapshot(
        frame=frame,
        descriptors=(
            PublicParcelDescriptor(
                parcel_token="released-token",
                obfuscated_region_id="R1",
                fare_amount=10.0,
                decision_frame_id=frame.decision_frame_id,
            ),
        ),
    )
    vehicles = (
        replace(_vehicle(vehicle_id="P1-EV1"), platform_id="P2"),
        replace(
            _vehicle(
                vehicle_id="P1-EV2",
                status=VehicleStatus.RETURNING,
                load_count=1,
                route_stops=(
                    RouteStop(
                        stop_id="return:P1-EV2",
                        stop_type=StopType.STATION_RETURN,
                        road_node_id="station",
                        parcel_id=None,
                        station_id="station",
                        deadline_s=None,
                        load_delta=0,
                    ),
                ),
            ),
            platform_id="P2",
        ),
    )

    bundles = bidder.build_intents(
        public,
        PlatformPlanningSnapshot(
            frame=frame,
            platform_id="P2",
            vehicles=vehicles,
        ),
    )

    assert len(bundles) == 1
    assert bundles[0].private_receipt.private_candidate_vehicle_ids == (
        "P1-EV1",
        "P1-EV2",
    )
    assert all(
        bundle.server_payload.frozen_offer_amount == pytest.approx(3.0)
        for bundle in bundles
    )


def test_policy_ignores_vehicle_with_redacted_route_stop() -> None:
    prepared, sanitizers = _prepared()
    components = build_baseline_components(
        BaselineMethod.LOCALSUM,
        _config(),
        prepared,
        release_sanitizers=sanitizers,
        serving_quality_provider=object(),
    )
    redacted_stop = RouteStop(
        stop_id="redacted-stop",
        stop_type=StopType.PICKUP,
        road_node_id="winner-private-road-node",
        parcel_id="on-route",
        station_id=None,
        deadline_s=100,
        load_delta=1,
    )
    observation = PlatformObservation(
        frame=_frame(),
        platform_id="P1",
        waiting_pickups=(_pickup("waiting", fare=10.0, deadline=100),),
        vehicles=(_vehicle(route_stops=(redacted_stop,)),),
        station_queues=(),
    )

    batch = components.policies["P1"].decide(_context(observation))

    assert batch.decisions == (
        ParcelDecision(parcel_id="waiting", action=ParcelAction.WAIT),
    )


def test_fixed_payment_auctioneer_tie_break_is_seeded_and_payment_is_fixed() -> None:
    def intent(token: str, platform_id: str) -> VerifiedSealedIntent:
        return VerifiedSealedIntent(
            server_payload=SealedBidIntent(
                intent_token=token,
                parcel_token="parcel-token",
                bidder_platform_id=platform_id,
                privacy_query_id=f"query-{token}",
                decision_frame_id="frame-1",
                frozen_offer_amount=3.0,
            ),
            opaque_eligibility_token=f"eligibility-{token}",
        )

    quality = ServingQualitySnapshot(
        ledger_version=0,
        scores_by_platform_id={"P1": 0.5, "P2": 0.5},
    )
    lot = OpaqueAuctionLot(
        parcel_token="parcel-token",
        fare_amount=10.0,
        decision_frame_id="frame-1",
    )
    auctioneer = FixedPaymentRegionalAuctioneer(sharing_rate=0.3, seed=4)
    first = auctioneer.settle((lot,), (intent("i1", "P1"), intent("i2", "P2")), quality)
    second = auctioneer.settle((lot,), (intent("i2", "P2"), intent("i1", "P1")), quality)

    assert first == second
    assert first[0].payment_amount == 3.0
    assert first[0].winner_bid_amount == 3.0


def test_factory_exposes_environment_components_and_batch_bpt() -> None:
    prepared, sanitizers = _prepared()
    components = build_baseline_components(
        BaselineMethod.FED_LTD,
        _config(),
        prepared,
        release_sanitizers=sanitizers,
        serving_quality_provider=object(),
    )

    kwargs = components.environment_kwargs()

    assert set(kwargs) == {
        "local_matchers",
        "release_sanitizers",
        "cross_bidders",
        "auctioneer",
        "serving_quality_provider",
    }
    assert components.method is BaselineMethod.FED_LTD
    assert components.batch_processing_time_s_by_platform["P1"] == 0.0


@pytest.mark.parametrize(
    ("method", "expects_local_reservation", "expected_mode"),
    (
        (BaselineMethod.LOCALSUM, False, "auction"),
        (BaselineMethod.MRA, False, "random-single"),
        (BaselineMethod.IMPGTA, False, "random-single"),
        (BaselineMethod.FED_LTD, True, "random-single"),
    ),
)
def test_factory_wires_local_reservation_only_for_fed_ltd(
    method: BaselineMethod,
    expects_local_reservation: bool,
    expected_mode: str,
) -> None:
    prepared, sanitizers = _prepared()
    components = build_baseline_components(
        method,
        _config(),
        prepared,
        release_sanitizers=sanitizers,
        serving_quality_provider=object(),
    )

    bidder = components.cross_bidders["P1"]

    assert (bidder._local_algorithm is not None) is expects_local_reservation
    assert bidder.cross_selection_mode == expected_mode
    if method is BaselineMethod.FED_LTD:
        assert bidder.candidate_mode == "residual-random"
    elif method in {BaselineMethod.MRA, BaselineMethod.IMPGTA}:
        assert bidder.candidate_mode == "pool-random"
