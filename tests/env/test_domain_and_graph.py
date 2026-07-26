from __future__ import annotations

from dataclasses import FrozenInstanceError, fields
import inspect
import math
from pathlib import Path
from types import MappingProxyType

import networkx as nx
import pytest

from env.Domain import (
    Assignment,
    Auctioneer,
    CandidateIntentBundle,
    CandidatePrivateReceipt,
    DecisionFrameRef,
    DecisionOutcomeCode,
    FrozenFederatedEmbedding,
    GeoPoint,
    InvalidLifecycleTransition,
    OpaqueAuctionLot,
    OwnReleaseHistorySnapshot,
    Parcel,
    ParcelAction,
    ParcelDecision,
    ParcelDecisionObservation,
    ParcelLifecycle,
    ParcelLifecycleEvent,
    ParcelStatus,
    ParcelType,
    PlatformActionBatch,
    PlatformObservation,
    PolicyDecisionContext,
    PublicParcelDescriptor,
    SealedBidIntent,
    ServingQualitySnapshot,
    Station,
    StationQueueSnapshot,
    VehicleSnapshot,
    VehicleStatus,
    validate_lifecycle_transition,
)
from env.utils.GraphUtils import (
    Region,
    RegionIndex,
    RoadNetwork,
    StationIndex,
    load_precomputed_regions_and_stations,
    load_road_graph,
)
from config import GraphConfig


def test_directed_road_graph_has_hand_calculable_route(
    directed_road_graph: nx.MultiDiGraph,
) -> None:
    distance_m = nx.shortest_path_length(
        directed_road_graph,
        source="station_west",
        target="station_east",
        weight="length_m",
    )

    assert distance_m == pytest.approx(600.0)
    assert directed_road_graph.graph["vehicle_speed_m_per_s"] == 10.0
    assert directed_road_graph.graph["pickup_deadline_s"] == 65


def test_directed_fixture_preserves_one_way_and_unreachable_cases(
    directed_road_graph: nx.MultiDiGraph,
) -> None:
    reverse_distance_m = nx.shortest_path_length(
        directed_road_graph,
        source="station_east",
        target="station_west",
        weight="length_m",
    )

    assert reverse_distance_m == pytest.approx(900.0)
    assert not nx.has_path(directed_road_graph, "dead_end", "station_east")
    assert not nx.has_path(directed_road_graph, "station_west", "isolated")


def test_graphml_loader_preserves_direction_and_normalizes_length(
    tmp_path: Path,
) -> None:
    graph = nx.MultiDiGraph()
    graph.add_node("a", x="104.0", y="30.7")
    graph.add_node("b", x="104.1", y="30.8")
    graph.add_edge("a", "b", length="12.5")
    graph.add_edge("a", "b", length="20.0")
    path = tmp_path / "road.graphml"
    nx.write_graphml(graph, path)

    loaded = load_road_graph(path, GraphConfig())

    assert loaded.is_directed()
    assert loaded.is_multigraph()
    assert loaded.nodes["a"]["x"] == pytest.approx(104.0)
    assert loaded.nodes["a"]["y"] == pytest.approx(30.7)
    assert sorted(
        attributes["length_m"]
        for attributes in loaded["a"]["b"].values()
    ) == pytest.approx([12.5, 20.0])
    assert not loaded.has_edge("b", "a")


def test_road_network_shortest_paths_are_directed_cached_and_unreachable(
    directed_road_graph: nx.MultiDiGraph,
) -> None:
    road = RoadNetwork(directed_road_graph, source_cache_size=2)

    assert road.shortest_distance_m("station_west", "station_east") == 600.0
    after_miss = road.cache_info()
    assert after_miss.misses == 1
    assert road.shortest_distance_m("station_west", "pickup") == 300.0
    after_hit = road.cache_info()
    assert after_hit.hits == 1
    assert after_hit.current_size == 1
    assert road.shortest_path("station_west", "station_east") == (
        "station_west",
        "dropoff",
        "pickup",
        "station_east",
    )
    assert math.isinf(road.shortest_distance_m("dead_end", "station_east"))
    assert road.shortest_path("dead_end", "station_east") is None


def test_road_network_collapses_parallel_edges_and_exposes_graph_truth(
    directed_road_graph: nx.MultiDiGraph,
) -> None:
    directed_road_graph.add_edge(
        "station_west",
        "dropoff",
        length_m=450.0,
    )
    road = RoadNetwork(directed_road_graph, source_cache_size=2)

    assert road.edge_length_m("station_west", "dropoff") == 100.0
    assert math.isinf(road.edge_length_m("dropoff", "station_west"))
    assert road.location("pickup") == GeoPoint(
        longitude_deg=2.0,
        latitude_deg=0.0,
    )
    assert road.nearest_node_ids_within(
        (
            GeoPoint(longitude_deg=2.0, latitude_deg=0.0),
            GeoPoint(longitude_deg=50.0, latitude_deg=50.0),
        ),
        max_distance_m=1_000.0,
    ) == ("pickup", None)


def test_road_network_uses_one_bounded_lru_for_distance_and_path(
    directed_road_graph: nx.MultiDiGraph,
) -> None:
    road = RoadNetwork(directed_road_graph, source_cache_size=2)

    road.shortest_distance_m("station_west", "pickup")
    road.shortest_path("dropoff", "station_east")
    road.shortest_path("station_west", "station_east")
    road.shortest_distance_m("pickup", "station_east")
    assert road.cache_info() == road.cache_info().__class__(
        hits=1,
        misses=3,
        current_size=2,
        max_size=2,
    )

    road.shortest_distance_m("dropoff", "pickup")
    assert road.cache_info().misses == 4
    road.clear_cache()
    assert road.cache_info() == road.cache_info().__class__(
        hits=0,
        misses=0,
        current_size=0,
        max_size=2,
    )


def test_region_index_requires_exact_nonoverlapping_graph_coverage(
    directed_road_graph: nx.MultiDiGraph,
) -> None:
    graph_nodes = frozenset(directed_road_graph.nodes)
    regions = (
        Region(
            region_id="R1",
            node_ids=frozenset(
                {"station_west", "dropoff", "pickup", "dead_end"}
            ),
        ),
        Region(
            region_id="R2",
            node_ids=frozenset({"station_east", "isolated"}),
        ),
    )
    index = RegionIndex(regions=regions, graph_node_ids=graph_nodes)

    assert index.region_id_for_node("pickup") == "R1"
    assert index.region_id_for_node("station_east") == "R2"
    assert index.nodes_for_region("R1") == regions[0].node_ids
    assert len(index.regions) == 2
    with pytest.raises(ValueError):
        RegionIndex(
            regions=(
                regions[0],
                Region(region_id="R2", node_ids=frozenset({"pickup"})),
            ),
            graph_node_ids=graph_nodes,
        )


def test_nearest_station_uses_reachable_road_distance_not_inventory(
    directed_road_graph: nx.MultiDiGraph,
) -> None:
    road = RoadNetwork(directed_road_graph, source_cache_size=4)
    stations = (
        Station(
            station_id="S-west",
            region_id="R1",
            road_node_id="station_west",
            location=GeoPoint(longitude_deg=0.0, latitude_deg=0.0),
        ),
        Station(
            station_id="S-east",
            region_id="R2",
            road_node_id="station_east",
            location=GeoPoint(longitude_deg=3.0, latitude_deg=0.0),
        ),
    )
    index = StationIndex(stations=stations, road_network=road)

    assert road.cache_info().current_size == 0
    nearest = index.nearest_reachable_station("pickup")

    assert nearest is not None
    assert nearest.station_id == "S-east"
    assert index.nearest_reachable_station("dead_end") is None
    assert index.station_for_region("R1").station_id == "S-west"
    assert road.cache_info().current_size == 0


def test_precomputed_region_and_station_files_build_stable_indexes(
    tmp_path: Path,
    directed_road_graph: nx.MultiDiGraph,
) -> None:
    region_nodes = tmp_path / "region_nodes.data"
    station_centers = tmp_path / "region_centers.data"
    region_nodes.write_text(
        "region_id,node_id,lng,lat\n"
        "1,station_west,0,0\n"
        "1,dropoff,1,0\n"
        "1,pickup,2,0\n"
        "1,dead_end,2,1\n"
        "2,station_east,3,0\n"
        "2,isolated,4,4\n",
        encoding="utf-8",
    )
    station_centers.write_text(
        "region_id,node_id,lng,lat\n"
        "1,station_west,0,0\n"
        "2,station_east,3,0\n",
        encoding="utf-8",
    )
    road = RoadNetwork(directed_road_graph, source_cache_size=4)

    regions, stations = load_precomputed_regions_and_stations(
        region_nodes_path=region_nodes,
        station_centers_path=station_centers,
        road_network=road,
    )

    assert tuple(region.region_id for region in regions.regions) == ("R1", "R2")
    assert tuple(station.station_id for station in stations.stations) == (
        "S1",
        "S2",
    )
    assert stations.nearest_reachable_station("pickup").station_id == "S2"


def test_precomputed_coordinates_must_match_graph_truth(
    tmp_path: Path,
    directed_road_graph: nx.MultiDiGraph,
) -> None:
    region_nodes = tmp_path / "region_nodes.data"
    station_centers = tmp_path / "region_centers.data"
    region_nodes.write_text(
        "region_id,node_id,lng,lat\n"
        "1,station_west,0,0\n"
        "1,dropoff,1,0\n"
        "1,pickup,2.1,0\n"
        "1,dead_end,2,1\n"
        "2,station_east,3,0\n"
        "2,isolated,4,4\n",
        encoding="utf-8",
    )
    station_centers.write_text(
        "region_id,node_id,lng,lat\n"
        "1,station_west,0,0\n"
        "2,station_east,3,0\n",
        encoding="utf-8",
    )
    road = RoadNetwork(directed_road_graph, source_cache_size=4)

    with pytest.raises(ValueError, match="coordinate mismatch"):
        load_precomputed_regions_and_stations(
            region_nodes_path=region_nodes,
            station_centers_path=station_centers,
            road_network=road,
        )


def test_domain_actions_and_core_records_are_frozen() -> None:
    assert tuple(ParcelAction) == (
        ParcelAction.LOCAL,
        ParcelAction.WAIT,
        ParcelAction.RELEASE,
    )
    assert tuple(int(action) for action in ParcelAction) == (0, 1, 2)

    station = Station(
        station_id="S1",
        region_id="R1",
        road_node_id="n1",
        location=GeoPoint(longitude_deg=104.0, latitude_deg=30.7),
    )
    with pytest.raises(FrozenInstanceError):
        station.station_id = "S2"  # type: ignore[misc]
    assert not hasattr(station, "__dict__")
    assert {"platform_id", "queue", "inventory"}.isdisjoint(
        item.name for item in fields(Station)
    )


def test_pickup_and_dropoff_deadline_contracts() -> None:
    point = GeoPoint(longitude_deg=104.0, latitude_deg=30.7)
    pickup = Parcel(
        parcel_id="day-1:1",
        parcel_type=ParcelType.PICKUP,
        origin_platform_id="P1",
        road_node_id="pickup",
        location=point,
        region_id="R1",
        arrival_time_s=100,
        deadline_s=200,
        fare_amount=10.0,
        dispatch_station_id=None,
    )
    dropoff = Parcel(
        parcel_id="day-1:2",
        parcel_type=ParcelType.DROPOFF,
        origin_platform_id="P1",
        road_node_id="dropoff",
        location=point,
        region_id="R1",
        arrival_time_s=100,
        deadline_s=None,
        fare_amount=0.0,
        dispatch_station_id="S1",
    )

    assert pickup.deadline_s == 200
    assert dropoff.deadline_s is None
    with pytest.raises(ValueError):
        Parcel(
            parcel_id="bad-pickup",
            parcel_type=ParcelType.PICKUP,
            origin_platform_id="P1",
            road_node_id="pickup",
            location=point,
            region_id="R1",
            arrival_time_s=100,
            deadline_s=None,
            fare_amount=10.0,
            dispatch_station_id=None,
        )
    with pytest.raises(ValueError):
        Parcel(
            parcel_id="bad-dropoff",
            parcel_type=ParcelType.DROPOFF,
            origin_platform_id="P1",
            road_node_id="dropoff",
            location=point,
            region_id="R1",
            arrival_time_s=100,
            deadline_s=200,
            fare_amount=0.0,
            dispatch_station_id="S1",
        )


def test_lifecycle_transition_matrix_is_exhaustive() -> None:
    allowed = {
        (ParcelType.PICKUP, ParcelStatus.FUTURE, ParcelStatus.WAITING),
        (
            ParcelType.PICKUP,
            ParcelStatus.WAITING,
            ParcelStatus.LOCAL_ASSIGNED,
        ),
        (
            ParcelType.PICKUP,
            ParcelStatus.WAITING,
            ParcelStatus.PUBLIC_THIS_STEP,
        ),
        (
            ParcelType.PICKUP,
            ParcelStatus.PUBLIC_THIS_STEP,
            ParcelStatus.WAITING,
        ),
        (
            ParcelType.PICKUP,
            ParcelStatus.PUBLIC_THIS_STEP,
            ParcelStatus.CROSS_ASSIGNED,
        ),
        (
            ParcelType.PICKUP,
            ParcelStatus.LOCAL_ASSIGNED,
            ParcelStatus.COLLECTED,
        ),
        (
            ParcelType.PICKUP,
            ParcelStatus.CROSS_ASSIGNED,
            ParcelStatus.COLLECTED,
        ),
        (ParcelType.PICKUP, ParcelStatus.COLLECTED, ParcelStatus.UNLOADED),
        (ParcelType.PICKUP, ParcelStatus.WAITING, ParcelStatus.EXPIRED),
        (
            ParcelType.DROPOFF,
            ParcelStatus.FUTURE,
            ParcelStatus.STATION_QUEUED,
        ),
        (
            ParcelType.DROPOFF,
            ParcelStatus.STATION_QUEUED,
            ParcelStatus.ONBOARD,
        ),
        (ParcelType.DROPOFF, ParcelStatus.ONBOARD, ParcelStatus.DELIVERED),
    }

    for parcel_type in ParcelType:
        for from_status in ParcelStatus:
            for to_status in ParcelStatus:
                transition = (parcel_type, from_status, to_status)
                if transition in allowed:
                    validate_lifecycle_transition(*transition)
                else:
                    with pytest.raises(InvalidLifecycleTransition):
                        validate_lifecycle_transition(*transition)


def test_lifecycle_freezes_owner_and_assignment_identity() -> None:
    local = ParcelLifecycle(
        parcel_id="pickup-1",
        parcel_type=ParcelType.PICKUP,
        origin_platform_id="P1",
        status=ParcelStatus.LOCAL_ASSIGNED,
        serving_platform_id="P1",
        vehicle_id="P1-EV1",
        last_transition_time_s=100,
    )
    cross = ParcelLifecycle(
        parcel_id="pickup-2",
        parcel_type=ParcelType.PICKUP,
        origin_platform_id="P1",
        status=ParcelStatus.CROSS_ASSIGNED,
        serving_platform_id="P2",
        vehicle_id="P2-EV1",
        last_transition_time_s=100,
    )

    assert local.serving_platform_id == local.origin_platform_id
    assert cross.serving_platform_id != cross.origin_platform_id
    with pytest.raises(ValueError):
        ParcelLifecycle(
            parcel_id="pickup-3",
            parcel_type=ParcelType.PICKUP,
            origin_platform_id="P1",
            status=ParcelStatus.CROSS_ASSIGNED,
            serving_platform_id="P1",
            vehicle_id="P1-EV2",
            last_transition_time_s=100,
        )


def test_public_and_server_payloads_match_privacy_whitelist() -> None:
    assert tuple(item.name for item in fields(PublicParcelDescriptor)) == (
        "parcel_token",
        "obfuscated_region_id",
        "fare_amount",
        "decision_frame_id",
    )
    sealed_fields = {item.name for item in fields(SealedBidIntent)}
    assert {
        "true_potential_component",
        "true_beta",
        "private_candidate_vehicle_ids",
        "road_node_id",
        "location",
        "route",
    }.isdisjoint(sealed_fields)

    receipt = CandidatePrivateReceipt(
        intent_token="intent-1",
        bidder_platform_id="P2",
        true_potential_component=0.2,
        true_beta=0.3,
        private_candidate_vehicle_ids=("P2-EV1",),
    )
    assert "0.2" not in repr(receipt)
    assert "P2-EV1" not in repr(receipt)
    assert not hasattr(receipt, "__dict__")
    assert not hasattr(receipt, "to_dict")


def test_candidate_bundle_rejects_cross_identity_mismatch() -> None:
    payload = SealedBidIntent(
        intent_token="intent-1",
        parcel_token="parcel-token",
        bidder_platform_id="P2",
        noisy_potential_component=0.1,
        noisy_beta=0.2,
        privacy_query_id="query-1",
        decision_frame_id="frame-1",
    )
    receipt = CandidatePrivateReceipt(
        intent_token="intent-2",
        bidder_platform_id="P2",
        true_potential_component=0.1,
        true_beta=0.2,
        private_candidate_vehicle_ids=("P2-EV1",),
    )

    with pytest.raises(ValueError):
        CandidateIntentBundle(server_payload=payload, private_receipt=receipt)


def test_mapping_snapshots_defensively_copy_and_reject_mutation() -> None:
    scores = {"P1": 0.5}
    snapshot = ServingQualitySnapshot(
        ledger_version=1,
        scores_by_platform_id=scores,
    )
    scores["P1"] = 1.0

    assert snapshot.scores_by_platform_id == {"P1": 0.5}
    assert isinstance(snapshot.scores_by_platform_id, MappingProxyType)
    with pytest.raises(TypeError):
        snapshot.scores_by_platform_id["P1"] = 0.9  # type: ignore[index]


def test_observation_context_and_action_batch_are_platform_private() -> None:
    frame = DecisionFrameRef(
        environment_id="env-1",
        episode_id="episode-1",
        decision_frame_id="frame-1",
        current_time_s=100,
    )
    waiting = ParcelDecisionObservation(
        parcel_id="pickup-1",
        origin_platform_id="P1",
        road_node_id="pickup",
        location=GeoPoint(longitude_deg=104.0, latitude_deg=30.7),
        region_id="R1",
        arrival_time_s=100,
        deadline_s=200,
        fare_amount=10.0,
        status=ParcelStatus.WAITING,
    )
    vehicle = VehicleSnapshot(
        vehicle_id="P1-EV1",
        platform_id="P1",
        current_road_node_id="station_west",
        current_location=GeoPoint(longitude_deg=104.0, latitude_deg=30.7),
        status=VehicleStatus.IDLE,
        max_capacity=20,
        speed_km_per_s=0.02,
        service_radius_km=30.0,
        load_count=0,
        route_version=0,
        route_stops=(),
        onboard_parcel_ids=(),
        active_leg_target_stop_id=None,
        active_leg_remaining_distance_km=0.0,
    )
    observation = PlatformObservation(
        frame=frame,
        platform_id="P1",
        waiting_pickups=[waiting],  # type: ignore[arg-type]
        vehicles=[vehicle],  # type: ignore[arg-type]
        station_queues=[
            StationQueueSnapshot(station_id="S1", queued_dropoff_count=0)
        ],  # type: ignore[arg-type]
    )
    context = PolicyDecisionContext(
        raw_environment_observation=observation,
        own_release_history=OwnReleaseHistorySnapshot(
            platform_id="P1",
            schema_version=1,
            normalized_features=(0.0, 0.0),
        ),
        federated_embedding=FrozenFederatedEmbedding(
            federated_round_id=0,
            federated_model_version=0,
            values=(0.0, 0.0),
        ),
    )
    decisions = [ParcelDecision(parcel_id="pickup-1", action=ParcelAction.WAIT)]
    action_batch = PlatformActionBatch(
        frame=frame,
        platform_id="P1",
        decisions=decisions,  # type: ignore[arg-type]
    )
    decisions.append(
        ParcelDecision(parcel_id="pickup-2", action=ParcelAction.RELEASE)
    )

    assert isinstance(observation.waiting_pickups, tuple)
    assert isinstance(observation.vehicles, tuple)
    assert context.platform_id == "P1"
    assert tuple(item.parcel_id for item in action_batch.decisions) == ("pickup-1",)
    with pytest.raises(ValueError):
        PlatformActionBatch(
            frame=frame,
            platform_id="P1",
            decisions=(
                ParcelDecision(parcel_id="pickup-1", action=ParcelAction.WAIT),
                ParcelDecision(parcel_id="pickup-1", action=ParcelAction.RELEASE),
            ),
        )


def test_assignment_preserves_origin_and_serving_roles() -> None:
    assignment = Assignment(
        assignment_id="assignment-1",
        parcel_id="pickup-1",
        origin_platform_id="P1",
        serving_platform_id="P2",
        vehicle_id="P2-EV1",
        committed_time_s=100,
    )
    event = ParcelLifecycleEvent(
        parcel_id="pickup-1",
        parcel_type=ParcelType.PICKUP,
        from_status=ParcelStatus.PUBLIC_THIS_STEP,
        to_status=ParcelStatus.CROSS_ASSIGNED,
        event_time_s=100,
        origin_platform_id="P1",
        serving_platform_id="P2",
        vehicle_id="P2-EV1",
    )

    assert assignment.origin_platform_id == event.origin_platform_id
    assert assignment.serving_platform_id == event.serving_platform_id
    assert DecisionOutcomeCode.CROSS_COMMITTED.value == "cross_committed"


def test_auctioneer_protocol_has_no_truth_or_route_parameters() -> None:
    signature = inspect.signature(Auctioneer.settle)
    parameter_names = tuple(signature.parameters)

    assert parameter_names == (
        "self",
        "lots",
        "verified_opaque_intents",
        "serving_quality",
    )
    assert {
        "parcel",
        "vehicle",
        "route",
        "truth",
        "private_receipt",
    }.isdisjoint(parameter_names)
    assert tuple(item.name for item in fields(OpaqueAuctionLot)) == (
        "parcel_token",
        "fare_amount",
        "decision_frame_id",
    )
