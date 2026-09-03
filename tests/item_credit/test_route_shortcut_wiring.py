"""Production wiring contracts for the shared private route shortcut."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import networkx as nx
import pytest

from baseline.Greedy import GreedyParcelPolicy
from baseline.Methods import BaselineMethod, build_baseline_components
from config import (
    AuctionConfig,
    ExperimentConfig,
    GreedyConfig,
    RewardConfig,
    RoutingConfig,
)
from env.Domain import (
    DecisionFrameRef,
    GeoPoint,
    ParcelAction,
    ParcelDecisionObservation,
    ParcelStatus,
    PickupPlanningRequest,
    PlatformObservation,
    PlatformPlanningSnapshot,
    RouteStop,
    StopType,
    VehicleSnapshot,
    VehicleStatus,
)
from env.Environment import _PlatformPlanningService
from env.utils.GraphUtils import Region, RegionIndex
from env.utils.RoadNetwork import RoadNetwork
from env.utils.RouteUtils import (
    InsertionPlanner,
    RoutePlanningServiceImpl,
    RouteProjector,
)
from env.utils.SettlementUtils import SettlementEngine
from flta.FLTA import ConfiguredLocalObservationEncoder
from performance import PerformanceProfiler


def _request(*, deadline_s: int = 10_000) -> PickupPlanningRequest:
    return PickupPlanningRequest(
        parcel_id="new",
        origin_platform_id="P1",
        road_node_id="pickup",
        arrival_time_s=0,
        deadline_s=deadline_s,
        capacity_units=1,
    )


def _road(*, profiler: PerformanceProfiler | None = None) -> RoadNetwork:
    graph = nx.Graph()
    for node_id, longitude in (
        ("v1", 0.0),
        ("v2", 0.001),
        ("v3", 0.002),
        ("pickup", 0.003),
    ):
        graph.add_node(node_id, x=longitude, y=30.0)
    graph.add_edge("v1", "v2", length_m=100.0)
    graph.add_edge("v2", "v3", length_m=100.0)
    graph.add_edge("v3", "pickup", length_m=100.0)
    return RoadNetwork(graph, source_cache_size=8, profiler=profiler)


def _vehicle(
    vehicle_id: str,
    *,
    current_node: str,
    route_stops: tuple[RouteStop, ...] = (),
    load_count: int = 0,
    max_capacity: int = 2,
    status: VehicleStatus = VehicleStatus.IDLE,
) -> VehicleSnapshot:
    road = {
        "v1": GeoPoint(longitude_deg=0.0, latitude_deg=30.0),
        "v2": GeoPoint(longitude_deg=0.001, latitude_deg=30.0),
        "v3": GeoPoint(longitude_deg=0.002, latitude_deg=30.0),
        "pickup": GeoPoint(longitude_deg=0.003, latitude_deg=30.0),
    }
    return VehicleSnapshot(
        vehicle_id=vehicle_id,
        platform_id="P1",
        current_road_node_id=current_node,
        current_location=road[current_node],
        status=status,
        max_capacity=max_capacity,
        speed_km_per_s=0.01,
        service_radius_km=10.0,
        load_count=load_count,
        route_version=0,
        route_stops=route_stops,
        onboard_parcel_ids=("old",) if load_count else (),
        active_leg_target_stop_id=None,
        active_leg_remaining_distance_km=0.0,
    )


def _frame() -> DecisionFrameRef:
    return DecisionFrameRef(
        environment_id="env-1",
        episode_id="episode-1",
        decision_frame_id="frame-1",
        current_time_s=0,
    )


def _rescue_vehicles() -> tuple[VehicleSnapshot, ...]:
    delayed_pickup = RouteStop(
        stop_id="pickup:old",
        stop_type=StopType.PICKUP,
        road_node_id="v1",
        parcel_id="old",
        station_id=None,
        deadline_s=15,
        load_delta=1,
    )
    # EV ``a`` is geometrically ranked first, but its route reaches the
    # pickup too late. EV ``b`` is the rescue tail and remains feasible.
    return (
        _vehicle(
            "a",
            current_node="v3",
            route_stops=(delayed_pickup,),
            load_count=0,
            status=VehicleStatus.EN_ROUTE,
        ),
        _vehicle("b", current_node="v2"),
    )


def test_aggregate_planner_evaluates_rescue_only_after_empty_first_pass() -> None:
    profiler = PerformanceProfiler(enabled=True)
    road = _road(profiler=profiler)
    planner = InsertionPlanner(
        road,
        shortcut_mode="balanced-shortcut-v1",
        shortcut_candidate_ev_limit=1,
        shortcut_rescue_ev_limit=2,
    )

    options = planner.feasible_insertions(
        parcel=_request(deadline_s=25),
        vehicles=_rescue_vehicles(),
        current_time_s=0,
    )

    assert tuple(option.vehicle_id for option in options) == ("b",)
    counts = profiler.snapshot()["counts"]
    assert counts["shortcut_exact_evaluated"] == 2


def test_aggregate_search_reports_when_rescue_was_evaluated() -> None:
    road = _road()
    planner = InsertionPlanner(
        road,
        shortcut_mode="balanced-shortcut-v1",
        shortcut_candidate_ev_limit=1,
        shortcut_rescue_ev_limit=2,
    )

    result = planner._search_feasible_insertions(
        parcel=_request(deadline_s=25),
        vehicles=_rescue_vehicles(),
        current_time_s=0,
    )

    assert tuple(option.vehicle_id for option in result.options) == ("b",)
    assert result.rescue_evaluated is True


def test_route_services_forward_shortcut_and_exact_modes() -> None:
    profiler = PerformanceProfiler(enabled=True)
    road = _road(profiler=profiler)
    vehicles = tuple(
        _vehicle(vehicle_id, current_node=node)
        for vehicle_id, node in (("a", "v1"), ("b", "v2"), ("c", "v3"))
    )
    state = PlatformPlanningSnapshot(
        frame=_frame(),
        platform_id="P1",
        vehicles=vehicles,
    )

    RoutePlanningServiceImpl(
        "P1",
        road,
        shortcut_mode="balanced-shortcut-v1",
        shortcut_candidate_ev_limit=1,
        shortcut_rescue_ev_limit=3,
    ).feasible_insertions(_request(), state)
    balanced_counts = profiler.snapshot()["counts"]
    assert balanced_counts["shortcut_exact_evaluated"] == 1

    profiler.reset()
    RoutePlanningServiceImpl(
        "P1",
        road,
        shortcut_mode="exact",
        shortcut_candidate_ev_limit=1,
        shortcut_rescue_ev_limit=3,
    ).feasible_insertions(_request(), state)
    exact_counts = profiler.snapshot()["counts"]
    assert exact_counts["shortcut_exact_evaluated"] == 3


def test_route_service_keeps_global_insertion_candidate_limit() -> None:
    road = _road()
    vehicles = tuple(
        _vehicle(vehicle_id, current_node=node)
        for vehicle_id, node in (("a", "v1"), ("b", "v2"), ("c", "v3"))
    )
    state = PlatformPlanningSnapshot(
        frame=_frame(),
        platform_id="P1",
        vehicles=vehicles,
    )

    options = RoutePlanningServiceImpl(
        "P1",
        road,
        insertion_candidate_limit=1,
        shortcut_mode="balanced-shortcut-v1",
        shortcut_candidate_ev_limit=3,
        shortcut_rescue_ev_limit=3,
    ).feasible_insertions(_request(), state)

    assert len(options) == 1


def test_environment_owned_planning_service_uses_shared_aggregate() -> None:
    profiler = PerformanceProfiler(enabled=True)
    road = _road(profiler=profiler)
    vehicles = tuple(
        _vehicle(vehicle_id, current_node=node)
        for vehicle_id, node in (("a", "v1"), ("b", "v2"), ("c", "v3"))
    )
    service = _PlatformPlanningService(
        platform_id="P1",
        frame=_frame(),
        vehicles=vehicles,
        road_network=road,
        insertion_candidate_limit=None,
        shortcut_mode="balanced-shortcut-v1",
        shortcut_candidate_ev_limit=1,
        shortcut_rescue_ev_limit=3,
    )

    service.feasible_insertions(
        _request(),
        PlatformPlanningSnapshot(
            frame=_frame(),
            platform_id="P1",
            vehicles=vehicles,
        ),
    )

    assert profiler.snapshot()["counts"]["shortcut_exact_evaluated"] == 1


def test_settlement_cross_candidate_search_uses_shared_aggregate() -> None:
    profiler = PerformanceProfiler(enabled=True)
    road = _road(profiler=profiler)
    engine = SettlementEngine(
        road_network=road,
        reward_config=RewardConfig(),
        auction_config=AuctionConfig(),
        shortcut_mode="balanced-shortcut-v1",
        shortcut_candidate_ev_limit=1,
        shortcut_rescue_ev_limit=2,
    )
    vehicles = {
        vehicle.vehicle_id: vehicle
        for vehicle in _rescue_vehicles()
    }

    option = engine._best_option_across_vehicles(
        vehicles=vehicles,
        vehicle_ids=tuple(vehicles),
        bidder_platform_id="P1",
        parcel=_request(deadline_s=25),
        current_time_s=0,
    )

    assert option is not None
    assert option.vehicle_id == "b"
    assert profiler.snapshot()["counts"]["shortcut_exact_evaluated"] == 2


def test_settlement_single_ev_replan_uses_shared_aggregate_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    road = _road()
    engine = SettlementEngine(
        road_network=road,
        reward_config=RewardConfig(),
        auction_config=AuctionConfig(),
    )
    vehicle = _vehicle("a", current_node="v1")
    parcel = _request()
    option = engine._planner.feasible_insertions(
        parcel=parcel,
        vehicles=(vehicle,),
        current_time_s=0,
    )[0]
    stale_option = replace(option, base_route_version=1)
    aggregate_vehicle_ids: list[tuple[str, ...]] = []

    def record_aggregate(self, **kwargs):
        del self
        aggregate_vehicle_ids.append(
            tuple(item.vehicle_id for item in kwargs["vehicles"])
        )
        return ()

    monkeypatch.setattr(
        InsertionPlanner,
        "feasible_insertions",
        record_aggregate,
    )

    assert (
        engine._revalidate_or_replan(
            parcel=parcel,
            vehicle=vehicle,
            supplied_option=stale_option,
            current_time_s=0,
        )
        is None
    )
    assert aggregate_vehicle_ids == [("a",)]


def test_baseline_config_forwards_shared_shortcut_fields() -> None:
    road = _road()
    prepared = SimpleNamespace(
        road_network=road,
        region_index=RegionIndex(
            regions=(
                Region(
                    region_id="R1",
                    node_ids=frozenset(road.node_id_set),
                    bounds=(-1.0, 29.0, 1.0, 31.0),
                ),
            ),
            graph_node_ids=road.node_id_set,
        ),
        station_index=None,
        platform_ids=("P1",),
    )
    config = SimpleNamespace(
        platform_ids=("P1",),
        master_seed=17,
        reward=SimpleNamespace(travel_cost_per_km=0.05),
        routing=SimpleNamespace(
            insertion_candidate_limit=None,
            shortcut_mode="balanced-shortcut-v1",
            shortcut_candidate_ev_limit=7,
            shortcut_rescue_ev_limit=11,
        ),
        auction=SimpleNamespace(sharing_rate=0.3, static_service_quality=0.5),
    )

    # Supplying tiny neutral components keeps this test at the config seam.
    components = build_baseline_components(
        BaselineMethod.LOCALSUM,
        config,
        prepared,
        release_sanitizers={"P1": object()},
        serving_quality_provider=object(),
    )

    baseline_config = components.policies["P1"]._algorithm.config
    assert baseline_config.shortcut_mode == "balanced-shortcut-v1"
    assert baseline_config.shortcut_candidate_ev_limit == 7
    assert baseline_config.shortcut_rescue_ev_limit == 11


def test_flta_initial_edges_use_shared_shortcut_aggregate() -> None:
    profiler = PerformanceProfiler(enabled=True)
    road = _road(profiler=profiler)
    base_config = ExperimentConfig()
    config = replace(
        base_config,
        dataset=replace(
            base_config.dataset,
            name="synthetic",
            adapter="synthetic",
            schema_name="synthetic_order_v1",
        ),
        routing=replace(
            base_config.routing,
            shortcut_mode="balanced-shortcut-v1",
            shortcut_candidate_ev_limit=1,
            shortcut_rescue_ev_limit=3,
        ),
    )
    encoder = ConfiguredLocalObservationEncoder(
        platform_id="P1",
        config=config,
        road_network=road,
    )
    now = config.simulation.start_time_s
    pickup = ParcelDecisionObservation(
        parcel_id="new",
        origin_platform_id="P1",
        road_node_id="pickup",
        location=road.location("pickup"),
        region_id="R1",
        arrival_time_s=now,
        deadline_s=now + 1_000,
        fare_amount=10.0,
        status=ParcelStatus.WAITING,
    )
    observation = PlatformObservation(
        frame=DecisionFrameRef(
            environment_id="env-1",
            episode_id="episode-1",
            decision_frame_id="frame-1",
            current_time_s=now,
        ),
        platform_id="P1",
        waiting_pickups=(pickup,),
        vehicles=tuple(
            _vehicle(vehicle_id, current_node=node)
            for vehicle_id, node in (("a", "v1"), ("b", "v2"), ("c", "v3"))
        ),
        station_queues=(),
    )

    sequential = encoder.begin_sequential_batch(observation)

    assert sequential.options_for("new")
    assert profiler.snapshot()["counts"]["shortcut_exact_evaluated"] == 1


def test_flta_refresh_rescans_all_shadow_vehicles_when_edges_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    road = _road()
    base_config = ExperimentConfig()
    config = replace(
        base_config,
        dataset=replace(
            base_config.dataset,
            name="synthetic",
            adapter="synthetic",
            schema_name="synthetic_order_v1",
        ),
        routing=replace(
            base_config.routing,
            shortcut_mode="balanced-shortcut-v1",
            shortcut_candidate_ev_limit=1,
            shortcut_rescue_ev_limit=2,
        ),
    )
    now = config.simulation.start_time_s
    pickups = tuple(
        ParcelDecisionObservation(
            parcel_id=parcel_id,
            origin_platform_id="P1",
            road_node_id="pickup",
            location=road.location("pickup"),
            region_id="R1",
            arrival_time_s=now,
            deadline_s=now + 1_000,
            fare_amount=10.0,
            status=ParcelStatus.WAITING,
        )
        for parcel_id in ("first", "second")
    )
    observation = PlatformObservation(
        frame=DecisionFrameRef(
            environment_id="env-1",
            episode_id="episode-1",
            decision_frame_id="frame-1",
            current_time_s=now,
        ),
        platform_id="P1",
        waiting_pickups=pickups,
        vehicles=(
            _vehicle("a", current_node="v1", max_capacity=1),
            _vehicle("b", current_node="v2", max_capacity=1),
        ),
        station_queues=(),
    )
    sequential = ConfiguredLocalObservationEncoder(
        platform_id="P1",
        config=config,
        road_network=road,
    ).begin_sequential_batch(observation)

    first = sequential.next_pickup()
    first_vehicle_ids = tuple(sequential.options_for(first.parcel_id))
    assert len(first_vehicle_ids) == 1
    sequential.apply(pickup=first, action=ParcelAction.LOCAL)

    remaining = sequential.next_pickup()
    assert remaining.parcel_id != first.parcel_id
    assert tuple(sequential.options_for(remaining.parcel_id)) == tuple(
        vehicle.vehicle_id
        for vehicle in observation.vehicles
        if vehicle.vehicle_id not in first_vehicle_ids
    )

    remaining_vehicle_id = next(iter(sequential.options_for(remaining.parcel_id)))
    remaining_option = next(
        iter(sequential.options_for(remaining.parcel_id).values())
    )
    refresh_calls = 0

    def no_feasible_option(self, **kwargs):
        del self, kwargs
        return None

    def first_pass_refresh(self, pickup):
        nonlocal refresh_calls
        del pickup
        refresh_calls += 1
        return {remaining_vehicle_id: remaining_option}, False

    monkeypatch.setattr(
        type(sequential),
        "_best_option",
        no_feasible_option,
    )
    monkeypatch.setattr(
        type(sequential),
        "_options_for_pickup",
        first_pass_refresh,
    )
    sequential._rescue_consumed_by_parcel_id.discard(remaining.parcel_id)
    sequential._refresh_edges_for_vehicle(remaining_vehicle_id)
    sequential._refresh_edges_for_vehicle(remaining_vehicle_id)

    assert refresh_calls == 1


def test_flta_refresh_does_not_add_non_shortlist_vehicle() -> None:
    base_config = ExperimentConfig()
    config = replace(
        base_config,
        dataset=replace(
            base_config.dataset,
            name="synthetic",
            adapter="synthetic",
            schema_name="synthetic_order_v1",
        ),
        routing=replace(
            base_config.routing,
            shortcut_mode="balanced-shortcut-v1",
            shortcut_candidate_ev_limit=1,
            shortcut_rescue_ev_limit=2,
        ),
    )
    road = _road()
    now = config.simulation.start_time_s
    pickup = ParcelDecisionObservation(
        parcel_id="new",
        origin_platform_id="P1",
        road_node_id="pickup",
        location=road.location("pickup"),
        region_id="R1",
        arrival_time_s=now,
        deadline_s=now + 1_000,
        fare_amount=10.0,
        status=ParcelStatus.WAITING,
    )
    observation = PlatformObservation(
        frame=DecisionFrameRef(
            environment_id="env-1",
            episode_id="episode-1",
            decision_frame_id="frame-1",
            current_time_s=now,
        ),
        platform_id="P1",
        waiting_pickups=(pickup,),
        vehicles=(
            _vehicle("a", current_node="v1"),
            _vehicle("b", current_node="v2"),
        ),
        station_queues=(),
    )
    sequential = ConfiguredLocalObservationEncoder(
        platform_id="P1",
        config=config,
        road_network=road,
    ).begin_sequential_batch(observation)
    frozen_vehicle_ids = tuple(sequential.options_for("new"))
    non_shortlist_vehicle_id = next(
        vehicle.vehicle_id
        for vehicle in observation.vehicles
        if vehicle.vehicle_id not in frozen_vehicle_ids
    )

    sequential._refresh_edges_for_vehicle(non_shortlist_vehicle_id)

    assert tuple(sequential.options_for("new")) == frozen_vehicle_ids


def test_flta_failed_rescue_is_not_repeated_after_unrelated_local() -> None:
    profiler = PerformanceProfiler(enabled=True)
    base_config = ExperimentConfig()
    config = replace(
        base_config,
        dataset=replace(
            base_config.dataset,
            name="synthetic",
            adapter="synthetic",
            schema_name="synthetic_order_v1",
        ),
        routing=replace(
            base_config.routing,
            shortcut_mode="balanced-shortcut-v1",
            shortcut_candidate_ev_limit=1,
            shortcut_rescue_ev_limit=2,
        ),
    )
    road = _road(profiler=profiler)
    now = config.simulation.start_time_s
    pickups = tuple(
        ParcelDecisionObservation(
            parcel_id=parcel_id,
            origin_platform_id="P1",
            road_node_id="pickup",
            location=road.location("pickup"),
            region_id="R1",
            arrival_time_s=now,
            deadline_s=now + 1_000,
            capacity_units=capacity_units,
            fare_amount=10.0,
            status=ParcelStatus.WAITING,
        )
        for parcel_id, capacity_units in (
            ("consume", 1),
            ("blocked", 2),
            ("followup", 1),
        )
    )
    observation = PlatformObservation(
        frame=DecisionFrameRef(
            environment_id="env-1",
            episode_id="episode-1",
            decision_frame_id="frame-1",
            current_time_s=now,
        ),
        platform_id="P1",
        waiting_pickups=pickups,
        vehicles=(
            _vehicle("a", current_node="v2", max_capacity=2),
            _vehicle("b", current_node="v1", max_capacity=1),
        ),
        station_queues=(),
    )
    sequential = ConfiguredLocalObservationEncoder(
        platform_id="P1",
        config=config,
        road_network=road,
    ).begin_sequential_batch(observation, profiler=profiler)
    consume = next(
        pickup
        for pickup in observation.waiting_pickups
        if pickup.parcel_id == "consume"
    )
    blocked = next(
        pickup
        for pickup in observation.waiting_pickups
        if pickup.parcel_id == "blocked"
    )
    followup = next(
        pickup
        for pickup in observation.waiting_pickups
        if pickup.parcel_id == "followup"
    )

    sequential.apply(pickup=consume, action=ParcelAction.LOCAL)
    assert not sequential.options_for(blocked.parcel_id)
    count_after_failed_rescue = profiler.snapshot()["counts"][
        "shortcut_candidates_considered"
    ]

    sequential.apply(pickup=followup, action=ParcelAction.LOCAL)

    assert not sequential.options_for(blocked.parcel_id)
    assert (
        profiler.snapshot()["counts"]["shortcut_candidates_considered"]
        == count_after_failed_rescue
    )


def test_flta_used_rescue_is_not_repeated_after_rescue_edge_is_exhausted() -> None:
    profiler = PerformanceProfiler(enabled=True)
    base_config = ExperimentConfig()
    config = replace(
        base_config,
        dataset=replace(
            base_config.dataset,
            name="synthetic",
            adapter="synthetic",
            schema_name="synthetic_order_v1",
        ),
        routing=replace(
            base_config.routing,
            shortcut_mode="balanced-shortcut-v1",
            shortcut_candidate_ev_limit=1,
            shortcut_rescue_ev_limit=2,
        ),
    )
    road = _road(profiler=profiler)
    now = config.simulation.start_time_s
    pickups = tuple(
        ParcelDecisionObservation(
            parcel_id=parcel_id,
            origin_platform_id="P1",
            road_node_id="pickup",
            location=road.location("pickup"),
            region_id="R1",
            arrival_time_s=now,
            deadline_s=now + 25,
            capacity_units=capacity_units,
            fare_amount=10.0,
            status=ParcelStatus.WAITING,
        )
        for parcel_id, capacity_units in (("consume", 2), ("blocked", 1))
    )
    observation = PlatformObservation(
        frame=DecisionFrameRef(
            environment_id="env-1",
            episode_id="episode-1",
            decision_frame_id="frame-1",
            current_time_s=now,
        ),
        platform_id="P1",
        waiting_pickups=pickups,
        vehicles=_rescue_vehicles(),
        station_queues=(),
    )
    sequential = ConfiguredLocalObservationEncoder(
        platform_id="P1",
        config=config,
        road_network=road,
    ).begin_sequential_batch(observation, profiler=profiler)
    consume = next(
        pickup
        for pickup in pickups
        if pickup.parcel_id == "consume"
    )

    count_before_local = profiler.snapshot()["counts"][
        "shortcut_candidates_considered"
    ]
    assert sequential.options_for("blocked")
    sequential.apply(pickup=consume, action=ParcelAction.LOCAL)

    assert not sequential.options_for("blocked")
    assert (
        profiler.snapshot()["counts"]["shortcut_candidates_considered"]
        == count_before_local + 1
    )


def test_flta_insertion_limit_is_applied_per_vehicle() -> None:
    base_config = ExperimentConfig()
    config = replace(
        base_config,
        dataset=replace(
            base_config.dataset,
            name="synthetic",
            adapter="synthetic",
            schema_name="synthetic_order_v1",
        ),
        routing=replace(
            base_config.routing,
            insertion_candidate_limit=1,
            shortcut_mode="balanced-shortcut-v1",
            shortcut_candidate_ev_limit=3,
            shortcut_rescue_ev_limit=3,
        ),
    )
    road = _road()
    now = config.simulation.start_time_s
    pickup = ParcelDecisionObservation(
        parcel_id="new",
        origin_platform_id="P1",
        road_node_id="pickup",
        location=road.location("pickup"),
        region_id="R1",
        arrival_time_s=now,
        deadline_s=now + 1_000,
        fare_amount=10.0,
        status=ParcelStatus.WAITING,
    )
    observation = PlatformObservation(
        frame=DecisionFrameRef(
            environment_id="env-1",
            episode_id="episode-1",
            decision_frame_id="frame-1",
            current_time_s=now,
        ),
        platform_id="P1",
        waiting_pickups=(pickup,),
        vehicles=tuple(
            _vehicle(vehicle_id, current_node=node)
            for vehicle_id, node in (
                ("a", "v1"),
                ("b", "v2"),
                ("c", "v3"),
            )
        ),
        station_queues=(),
    )

    sequential = ConfiguredLocalObservationEncoder(
        platform_id="P1",
        config=config,
        road_network=road,
    ).begin_sequential_batch(observation)

    assert set(sequential.options_for("new")) == {"a", "b", "c"}


def test_greedy_candidate_limit_is_shared_selector_bound() -> None:
    profiler = PerformanceProfiler(enabled=True)
    road = _road(profiler=profiler)
    policy = GreedyParcelPolicy(
        platform_id="P1",
        road_network=road,
        greedy_config=GreedyConfig(),
        routing_config=RoutingConfig(
            candidate_ev_limit=1,
        ),
        travel_cost_per_km=0.05,
    )
    pickup = ParcelDecisionObservation(
        parcel_id="new",
        origin_platform_id="P1",
        road_node_id="pickup",
        location=road.location("pickup"),
        region_id="R1",
        arrival_time_s=0,
        deadline_s=1_000,
        fare_amount=10.0,
        status=ParcelStatus.WAITING,
    )
    observation = PlatformObservation(
        frame=_frame(),
        platform_id="P1",
        waiting_pickups=(pickup,),
        vehicles=tuple(
            _vehicle(vehicle_id, current_node=node)
            for vehicle_id, node in (
                ("a", "v1"),
                ("b", "v2"),
                ("c", "v3"),
            )
        ),
        station_queues=(),
    )

    batch = policy.decide(
        SimpleNamespace(raw_environment_observation=observation)
    )

    assert batch.decisions[0].action is ParcelAction.LOCAL
    assert profiler.snapshot()["counts"]["shortcut_exact_evaluated"] == 1


def test_greedy_does_not_precompute_exact_distances_for_vehicle_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    road = _road()
    policy = GreedyParcelPolicy(
        platform_id="P1",
        road_network=road,
        greedy_config=GreedyConfig(),
        routing_config=RoutingConfig(
            shortcut_mode="balanced-shortcut-v1",
            shortcut_candidate_ev_limit=1,
            shortcut_rescue_ev_limit=2,
        ),
        travel_cost_per_km=0.05,
    )
    pickup = ParcelDecisionObservation(
        parcel_id="new",
        origin_platform_id="P1",
        road_node_id="pickup",
        location=road.location("pickup"),
        region_id="R1",
        arrival_time_s=0,
        deadline_s=1_000,
        fare_amount=10.0,
        status=ParcelStatus.WAITING,
    )
    observation = PlatformObservation(
        frame=_frame(),
        platform_id="P1",
        waiting_pickups=(pickup,),
        vehicles=(_vehicle("a", current_node="v1"),),
        station_queues=(),
    )

    def unexpected_distance(*_args: object, **_kwargs: object) -> float:
        raise AssertionError(
            "greedy must not pre-sort vehicles by exact distance"
        )

    monkeypatch.setattr(
        RouteProjector,
        "current_to_node_distance_km",
        unexpected_distance,
    )

    batch = policy.decide(SimpleNamespace(raw_environment_observation=observation))

    assert batch.decisions[0].action is ParcelAction.LOCAL
