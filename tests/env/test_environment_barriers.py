from __future__ import annotations

import pickle
from dataclasses import asdict, fields, replace

import networkx as nx
import pytest

from config import AuctionConfig, EconomicsConfig, RewardConfig
from env.Domain import (
    CandidateIntentBundle,
    CandidatePrivateReceipt,
    CrossEconomicTerms,
    DecisionOutcomeCode,
    DecisionFrameRef,
    GeoPoint,
    LocalAssignmentProposal,
    OpaqueAuctionAward,
    OpaqueAuctionLot,
    Parcel,
    ParcelLifecycle,
    ParcelLifecycleEvent,
    ParcelStatus,
    ParcelType,
    SealedBidIntent,
    ServingQualitySnapshot,
    VehicleSnapshot,
    VehicleStatus,
    VerifiedSealedIntent,
)
from env.utils.GraphUtils import RoadNetwork
from env.utils.RouteUtils import InsertionPlanner, RouteProjector
from env.utils.SettlementUtils import (
    CrossReleaseBinding,
    SettlementCommitError,
    SettlementEngine,
    SettlementRejectionReason,
    SettlementWorldState,
)
from flta.Auction import PaperAuctioneer
from utility import modeled_execution_cost


@pytest.fixture
def road_network(directed_road_graph: nx.MultiDiGraph) -> RoadNetwork:
    return RoadNetwork(directed_road_graph, source_cache_size=8)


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
    }
    longitude, latitude = coordinates[node_id]
    return GeoPoint(
        longitude_deg=longitude,
        latitude_deg=latitude,
    )


def _pickup(
    parcel_id: str,
    *,
    origin_platform_id: str = "P1",
    status: ParcelStatus = ParcelStatus.WAITING,
    deadline_s: int = 100,
) -> tuple[Parcel, ParcelLifecycle]:
    parcel = Parcel(
        parcel_id=parcel_id,
        parcel_type=ParcelType.PICKUP,
        origin_platform_id=origin_platform_id,
        road_node_id="pickup",
        location=_point("pickup"),
        region_id="R1",
        arrival_time_s=0,
        deadline_s=deadline_s,
        fare_amount=10.0,
        dispatch_station_id=None,
    )
    lifecycle = ParcelLifecycle(
        parcel_id=parcel_id,
        parcel_type=ParcelType.PICKUP,
        origin_platform_id=origin_platform_id,
        status=status,
        serving_platform_id=None,
        vehicle_id=None,
        last_transition_time_s=0,
    )
    return parcel, lifecycle


def _vehicle(
    platform_id: str,
    *,
    route_version: int = 0,
) -> VehicleSnapshot:
    return VehicleSnapshot(
        vehicle_id=f"{platform_id}-EV1",
        platform_id=platform_id,
        current_road_node_id="station_west",
        current_location=_point("station_west"),
        status=VehicleStatus.IDLE,
        max_capacity=4,
        speed_km_per_s=0.01,
        service_radius_km=1.0,
        load_count=0,
        route_version=route_version,
        route_stops=(),
        onboard_parcel_ids=(),
        active_leg_target_stop_id=None,
        active_leg_remaining_distance_km=0.0,
    )


def _world(
    frame: DecisionFrameRef,
    *,
    parcel_specs: tuple[
        tuple[str, str, ParcelStatus],
        ...,
    ],
    vehicle_platform_ids: tuple[str, ...],
) -> SettlementWorldState:
    parcels: dict[str, Parcel] = {}
    lifecycles: dict[str, ParcelLifecycle] = {}
    for parcel_id, origin_platform_id, status in parcel_specs:
        parcel, lifecycle = _pickup(
            parcel_id,
            origin_platform_id=origin_platform_id,
            status=status,
        )
        parcels[parcel_id] = parcel
        lifecycles[parcel_id] = lifecycle
    vehicles = {
        platform_id: _vehicle(platform_id)
        for platform_id in vehicle_platform_ids
    }
    return SettlementWorldState(
        frame=frame,
        parcels_by_id=parcels,
        lifecycles_by_parcel_id=lifecycles,
        vehicles_by_id={
            vehicle.vehicle_id: vehicle
            for vehicle in vehicles.values()
        },
    )


def _engine(road_network: RoadNetwork) -> SettlementEngine:
    return SettlementEngine(
        road_network=road_network,
        reward_config=RewardConfig(),
        auction_config=AuctionConfig(),
    )


def _local_proposal(
    *,
    road_network: RoadNetwork,
    world: SettlementWorldState,
    parcel_id: str,
    proposal_token: str,
) -> LocalAssignmentProposal:
    parcel = world.parcels_by_id[parcel_id]
    vehicle = world.vehicles_by_id["P1-EV1"]
    option = InsertionPlanner(road_network).enumerate_feasible(
        parcel=SettlementEngine.pickup_request(parcel),
        vehicle=vehicle,
        current_time_s=world.frame.current_time_s,
    )[0]
    return LocalAssignmentProposal(
        proposal_token=proposal_token,
        frame=world.frame,
        platform_id="P1",
        parcel_id=parcel_id,
        vehicle_id=vehicle.vehicle_id,
        insertion=option,
    )


def _candidate_bundle(
    *,
    bidder_platform_id: str,
    parcel_token: str = "public-token-1",
    intent_token: str | None = None,
    noisy_potential: float = 0.2,
    noisy_beta: float = 0.3,
) -> CandidateIntentBundle:
    token = intent_token or f"intent-{bidder_platform_id}"
    return CandidateIntentBundle(
        server_payload=SealedBidIntent(
            intent_token=token,
            parcel_token=parcel_token,
            bidder_platform_id=bidder_platform_id,
            noisy_potential_component=noisy_potential,
            noisy_beta=noisy_beta,
            privacy_query_id=f"query-{bidder_platform_id}-{parcel_token}",
            decision_frame_id="frame-1",
        ),
        private_receipt=CandidatePrivateReceipt(
            intent_token=token,
            bidder_platform_id=bidder_platform_id,
            true_potential_component=0.2,
            true_beta=0.3,
            private_candidate_vehicle_ids=(
                f"{bidder_platform_id}-EV1",
            ),
        ),
    )


def _cross_fixture(
    *,
    frame: DecisionFrameRef,
) -> tuple[
    SettlementWorldState,
    tuple[CrossReleaseBinding, ...],
    ServingQualitySnapshot,
]:
    world = _world(
        frame,
        parcel_specs=(
            ("pickup-1", "P1", ParcelStatus.CROSS_POOL),
        ),
        vehicle_platform_ids=("P1", "P2", "P3"),
    )
    bindings = (
        CrossReleaseBinding(
            parcel_token="public-token-1",
            parcel_id="pickup-1",
            decision_frame_id=frame.decision_frame_id,
        ),
    )
    quality = ServingQualitySnapshot(
        ledger_version=0,
        scores_by_platform_id={"P1": 0.5, "P2": 0.5, "P3": 0.5},
    )
    return world, bindings, quality


def test_local_settlement_replans_stale_proposal_on_latest_shadow_route(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
) -> None:
    world = _world(
        frame,
        parcel_specs=(
            ("pickup-1", "P1", ParcelStatus.WAITING),
            ("pickup-2", "P1", ParcelStatus.WAITING),
        ),
        vehicle_platform_ids=("P1",),
    )
    proposals = (
        _local_proposal(
            road_network=road_network,
            world=world,
            parcel_id="pickup-2",
            proposal_token="proposal-b",
        ),
        _local_proposal(
            road_network=road_network,
            world=world,
            parcel_id="pickup-1",
            proposal_token="proposal-a",
        ),
    )

    result = _engine(road_network).settle_local(
        world=world,
        proposals=proposals,
    )

    committed_vehicle = result.world.vehicles_by_id["P1-EV1"]
    assert tuple(
        stop.parcel_id for stop in committed_vehicle.route_stops
    ) == ("pickup-2", "pickup-1")
    assert committed_vehicle.route_version == 2
    assert len(set(committed_vehicle.route_stops)) == 2
    assert tuple(
        assignment.parcel_id for assignment in result.assignments
    ) == ("pickup-1", "pickup-2")
    assert all(
        lifecycle.status is ParcelStatus.LOCAL_ASSIGNED
        for lifecycle in result.world.lifecycles_by_parcel_id.values()
    )
    assert world.vehicles_by_id["P1-EV1"].route_stops == ()
    assert world.lifecycles_by_parcel_id["pickup-1"].status is ParcelStatus.WAITING


def test_local_settlement_order_uses_parcel_priority_not_proposal_token(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
) -> None:
    world = _world(
        frame,
        parcel_specs=(
            ("pickup-2", "P1", ParcelStatus.WAITING),
            ("pickup-1", "P1", ParcelStatus.WAITING),
        ),
        vehicle_platform_ids=("P1",),
    )
    proposals = (
        _local_proposal(
            road_network=road_network,
            world=world,
            parcel_id="pickup-1",
            proposal_token="z-token",
        ),
        _local_proposal(
            road_network=road_network,
            world=world,
            parcel_id="pickup-2",
            proposal_token="a-token",
        ),
    )

    result = _engine(road_network).settle_local(
        world=world,
        proposals=proposals,
    )

    assert tuple(
        assignment.parcel_id for assignment in result.assignments
    ) == ("pickup-1", "pickup-2")
    assert result.world.vehicles_by_id["P1-EV1"].status is VehicleStatus.EN_ROUTE


def test_local_resource_conflict_is_ledgered_without_partial_route_commit(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
) -> None:
    base = _world(
        frame,
        parcel_specs=(
            ("pickup-1", "P1", ParcelStatus.WAITING),
            ("pickup-2", "P1", ParcelStatus.WAITING),
        ),
        vehicle_platform_ids=("P1",),
    )
    world = replace(
        base,
        vehicles_by_id={
            "P1-EV1": replace(
                base.vehicles_by_id["P1-EV1"],
                max_capacity=1,
            )
        },
    )
    proposals = tuple(
        _local_proposal(
            road_network=road_network,
            world=world,
            parcel_id=parcel_id,
            proposal_token=f"proposal-{parcel_id}",
        )
        for parcel_id in ("pickup-1", "pickup-2")
    )

    result = _engine(road_network).settle_local(
        world=world,
        proposals=proposals,
    )

    assert tuple(
        assignment.parcel_id for assignment in result.assignments
    ) == ("pickup-1",)
    assert tuple(
        rejection.reason for rejection in result.rejections
    ) == (SettlementRejectionReason.NO_FEASIBLE_INSERTION,)
    assert len(result.world.vehicles_by_id["P1-EV1"].route_stops) == 1
    assert result.ledger.entries[0].conflict_penalty_amount == pytest.approx(
        RewardConfig().local_conflict_penalty_amount
    )
    assignment = result.assignments[0]
    assert assignment.frozen_fare_amount == pytest.approx(10.0)
    assert assignment.frozen_modeled_execution_cost_amount == pytest.approx(
        modeled_execution_cost(
            10.0,
            EconomicsConfig().execution_cost_ratio,
        )
    )
    assert assignment.economics_contract_version == "cooperation-fee-v1"
    assert assignment.committed_route_version == 1
    assert result.ledger.entries[0].local_utility_amount == 0.0
    assert tuple(
        (outcome.outcome_code, outcome.reward_amount, outcome.done)
        for outcome in result.decision_outcomes
    ) == (
        (DecisionOutcomeCode.LOCAL_COMMITTED, 0.0, True),
        (
            DecisionOutcomeCode.LOCAL_RESOURCE_CONFLICT,
            pytest.approx(RewardConfig().local_conflict_penalty_amount),
            False,
        ),
    )
    assert result.origin_assignment_receipts == ()
    assert result.serving_assignment_receipts == ()


def test_local_duplicate_parcel_is_stably_rejected_without_route_duplication(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
) -> None:
    world = _world(
        frame,
        parcel_specs=(("pickup-1", "P1", ParcelStatus.WAITING),),
        vehicle_platform_ids=("P1",),
    )
    original = _local_proposal(
        road_network=road_network,
        world=world,
        parcel_id="pickup-1",
        proposal_token="proposal-a",
    )
    duplicate = replace(original, proposal_token="proposal-b")

    result = _engine(road_network).settle_local(
        world=world,
        proposals=(duplicate, original),
    )

    assert len(result.assignments) == 1
    assert result.assignments[0].parcel_id == "pickup-1"
    assert tuple(
        stop.parcel_id
        for stop in result.world.vehicles_by_id["P1-EV1"].route_stops
    ) == ("pickup-1",)
    assert tuple(
        rejection.commit_token for rejection in result.rejections
    ) == ("proposal-b",)
    assert result.rejections[0].reason is (
        SettlementRejectionReason.DUPLICATE_COMMIT
    )


@pytest.mark.parametrize(
    "malformation",
    ("frame", "ownership", "vehicle"),
)
def test_local_matcher_contract_error_aborts_without_publishing_partial_state(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
    malformation: str,
) -> None:
    world = _world(
        frame,
        parcel_specs=(
            ("pickup-1", "P1", ParcelStatus.WAITING),
            ("pickup-2", "P1", ParcelStatus.WAITING),
        ),
        vehicle_platform_ids=("P1",),
    )
    valid = _local_proposal(
        road_network=road_network,
        world=world,
        parcel_id="pickup-1",
        proposal_token="proposal-valid",
    )
    malformed = _local_proposal(
        road_network=road_network,
        world=world,
        parcel_id="pickup-2",
        proposal_token="proposal-malformed",
    )
    if malformation == "frame":
        malformed = replace(
            malformed,
            frame=replace(
                frame,
                decision_frame_id="another-frame",
            ),
        )
    elif malformation == "ownership":
        malformed = replace(malformed, platform_id="P2")
    else:
        malformed = replace(
            malformed,
            vehicle_id="missing-EV",
            insertion=replace(
                malformed.insertion,
                vehicle_id="missing-EV",
            ),
        )

    with pytest.raises(SettlementCommitError, match="matcher contract"):
        _engine(road_network).settle_local(
            world=world,
            proposals=(valid, malformed),
        )

    assert world.assignments_by_id == {}
    assert all(
        vehicle.route_stops == ()
        for vehicle in world.vehicles_by_id.values()
    )
    assert all(
        lifecycle.status is ParcelStatus.WAITING
        for lifecycle in world.lifecycles_by_parcel_id.values()
    )


def test_truth_eligibility_is_independent_of_noisy_values_and_input_order(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
) -> None:
    world, bindings, quality = _cross_fixture(frame=frame)
    engine = _engine(road_network)
    baseline = (
        _candidate_bundle(bidder_platform_id="P2"),
        _candidate_bundle(bidder_platform_id="P3"),
    )
    noisy_reordered = (
        _candidate_bundle(
            bidder_platform_id="P3",
            noisy_potential=-1_000.0,
            noisy_beta=2_000.0,
        ),
        _candidate_bundle(
            bidder_platform_id="P2",
            noisy_potential=1_000.0,
            noisy_beta=-2_000.0,
        ),
    )

    first = engine.verify_cross_intents(
        world=world,
        release_bindings=bindings,
        candidate_bundles=baseline,
        serving_quality=quality,
    )
    second = engine.verify_cross_intents(
        world=world,
        release_bindings=bindings,
        candidate_bundles=noisy_reordered,
        serving_quality=quality,
    )

    first_eligibility = tuple(
        (
            item.server_payload.intent_token,
            item.opaque_eligibility_token,
        )
        for item in first.verified_server_intents
    )
    second_eligibility = tuple(
        (
            item.server_payload.intent_token,
            item.opaque_eligibility_token,
        )
        for item in second.verified_server_intents
    )
    assert first_eligibility == second_eligibility
    assert tuple(
        item.server_payload.intent_token
        for item in first.verified_server_intents
    ) == ("intent-P2", "intent-P3")


def test_paper_auction_reranks_after_truth_filter_removes_lowest_bidder(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
) -> None:
    world = _world(
        frame,
        parcel_specs=(
            ("pickup-1", "P1", ParcelStatus.CROSS_POOL),
        ),
        vehicle_platform_ids=("P1", "P3"),
    )
    binding = CrossReleaseBinding(
        parcel_token="public-token-1",
        parcel_id="pickup-1",
        decision_frame_id=frame.decision_frame_id,
    )
    quality = ServingQualitySnapshot(
        ledger_version=0,
        scores_by_platform_id={"P1": 0.5, "P2": 0.5, "P3": 0.5},
    )
    verification = _engine(road_network).verify_cross_intents(
        world=world,
        release_bindings=(binding,),
        candidate_bundles=(
            _candidate_bundle(
                bidder_platform_id="P2",
                noisy_potential=-100.0,
            ),
            _candidate_bundle(
                bidder_platform_id="P3",
                noisy_potential=1.0,
            ),
        ),
        serving_quality=quality,
    )

    (award,) = PaperAuctioneer(config=AuctionConfig()).settle(
        (
            OpaqueAuctionLot(
                parcel_token=binding.parcel_token,
                fare_amount=10.0,
                decision_frame_id=frame.decision_frame_id,
            ),
        ),
        verification.verified_server_intents,
        quality,
    )

    assert tuple(
        intent.server_payload.bidder_platform_id
        for intent in verification.verified_server_intents
    ) == ("P3",)
    assert award.winner_platform_id == "P3"
    assert award.valid_bidder_count == 1


@pytest.mark.parametrize(
    "bundles",
    (
        (_candidate_bundle(bidder_platform_id="P1"),),
        (
            _candidate_bundle(
                bidder_platform_id="P2",
                parcel_token="unknown-token",
            ),
        ),
        (
            _candidate_bundle(bidder_platform_id="P2"),
            _candidate_bundle(
                bidder_platform_id="P2",
                intent_token="intent-P2-duplicate-lot",
            ),
        ),
    ),
)
def test_malformed_cross_intents_are_rejected_before_truth_filtering(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
    bundles: tuple[CandidateIntentBundle, ...],
) -> None:
    world, bindings, quality = _cross_fixture(frame=frame)

    with pytest.raises(ValueError, match="intent|origin|token|duplicate"):
        _engine(road_network).verify_cross_intents(
            world=world,
            release_bindings=bindings,
            candidate_bundles=bundles,
            serving_quality=quality,
        )


def test_verified_server_schema_contains_no_truth_route_or_ev_objects(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
) -> None:
    world, bindings, quality = _cross_fixture(frame=frame)

    verification = _engine(road_network).verify_cross_intents(
        world=world,
        release_bindings=bindings,
        candidate_bundles=(
            _candidate_bundle(bidder_platform_id="P2"),
        ),
        serving_quality=quality,
    )

    assert tuple(field.name for field in fields(VerifiedSealedIntent)) == (
        "server_payload",
        "opaque_eligibility_token",
    )
    verified = verification.verified_server_intents[0]
    forbidden = {
        "parcel",
        "parcel_id",
        "road_node_id",
        "location",
        "vehicle",
        "vehicle_id",
        "route",
        "route_stops",
        "private_receipt",
        "true_beta",
        "true_potential_component",
    }
    assert forbidden.isdisjoint(
        set(vars(verified.server_payload)) if hasattr(
            verified.server_payload,
            "__dict__",
        ) else {field.name for field in fields(verified.server_payload)}
    )
    assert forbidden.isdisjoint(
        {field.name for field in fields(verified)}
    )


def test_cross_commit_defers_utility_and_grants_winner_only(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
) -> None:
    world, bindings, quality = _cross_fixture(frame=frame)
    engine = _engine(road_network)
    verification = engine.verify_cross_intents(
        world=world,
        release_bindings=bindings,
        candidate_bundles=(
            _candidate_bundle(bidder_platform_id="P2"),
            _candidate_bundle(bidder_platform_id="P3"),
        ),
        serving_quality=quality,
    )
    award = OpaqueAuctionAward(
        parcel_token="public-token-1",
        winner_intent_token="intent-P2",
        winner_platform_id="P2",
        cooperation_fee_amount=5.0,
        valid_bidder_count=2,
        decision_frame_id=frame.decision_frame_id,
        frozen_winner_offer_amount=4.0,
        clearing_cooperation_fee_amount=3.0,
    )

    result = engine.commit_cross_awards(
        world=world,
        verification=verification,
        awards=(award,),
    )

    assignment = result.assignments[0]
    assert assignment.origin_platform_id == "P1"
    assert assignment.serving_platform_id == "P2"
    assert assignment.cross_economic_terms == CrossEconomicTerms(
        fare_amount=10.0,
        modeled_execution_cost_amount=3.0,
        winner_offer_amount=4.0,
        clearing_cooperation_fee_amount=3.0,
        origin_min_margin_amount=1.0,
        serving_min_margin_amount=1.0,
        contract_version="cooperation-fee-v1",
    )
    assert assignment.cross_cooperation_fee_amount is None
    assert assignment.cross_serving_utility_amount is None
    assert (
        result.world.lifecycles_by_parcel_id["pickup-1"].status
        is ParcelStatus.CROSS_ASSIGNED
    )
    assert result.ledger.entries == ()
    assert tuple(
        capability.recipient_platform_id
        for capability in result.execution_capabilities
    ) == ("P2",)
    assert (
        result.execution_capabilities[0].assignment_id
        == assignment.assignment_id
    )
    assert world.vehicles_by_id["P2-EV1"].route_stops == ()
    assert result.world.vehicles_by_id["P2-EV1"].route_version == 1
    assert (
        result.world.vehicles_by_id["P2-EV1"].status
        is VehicleStatus.EN_ROUTE
    )
    assert result.decision_outcomes == ()
    assert result.origin_assignment_receipts == ()
    assert result.serving_assignment_receipts == ()


def test_stale_cross_route_is_an_atomic_no_trade(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
) -> None:
    world, bindings, quality = _cross_fixture(frame=frame)
    engine = _engine(road_network)
    verification = engine.verify_cross_intents(
        world=world,
        release_bindings=bindings,
        candidate_bundles=(_candidate_bundle(bidder_platform_id="P2"),),
        serving_quality=quality,
    )
    stale_vehicle = replace(
        world.vehicles_by_id["P2-EV1"],
        route_version=1,
    )
    stale_world = replace(
        world,
        vehicles_by_id={
            **world.vehicles_by_id,
            stale_vehicle.vehicle_id: stale_vehicle,
        },
    )

    result = engine.commit_cross_awards(
        world=stale_world,
        verification=verification,
        awards=(
            OpaqueAuctionAward(
                parcel_token="public-token-1",
                winner_intent_token="intent-P2",
                winner_platform_id="P2",
                cooperation_fee_amount=2.0,
                valid_bidder_count=1,
                decision_frame_id=frame.decision_frame_id,
                frozen_winner_offer_amount=4.0,
                clearing_cooperation_fee_amount=2.0,
            ),
        ),
    )

    assert result.world is stale_world
    assert result.assignments == ()
    assert result.lifecycle_events == ()
    assert result.ledger.entries == ()
    assert result.execution_capabilities == ()
    assert (
        stale_world.lifecycles_by_parcel_id["pickup-1"].status
        is ParcelStatus.CROSS_POOL
    )


def test_frozen_cross_terms_assignment_writes_no_economic_delta(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
) -> None:
    world, bindings, quality = _cross_fixture(frame=frame)
    engine = _engine(road_network)
    verification = engine.verify_cross_intents(
        world=world,
        release_bindings=bindings,
        candidate_bundles=(_candidate_bundle(bidder_platform_id="P2"),),
        serving_quality=quality,
    )
    private = verification._private_bindings_by_intent_token["intent-P2"]
    terms = CrossEconomicTerms(
        fare_amount=10.0,
        modeled_execution_cost_amount=3.0,
        winner_offer_amount=4.0,
        clearing_cooperation_fee_amount=3.0,
        origin_min_margin_amount=1.0,
        serving_min_margin_amount=1.0,
        contract_version="cooperation-fee-v1",
    )

    result = engine.commit_cross_assignment(
        world=world,
        parcel_id="pickup-1",
        serving_platform_id="P2",
        vehicle_id=private.best_insertion.vehicle_id,
        insertion=private.best_insertion,
        parcel_token="public-token-1",
        terms=terms,
    )

    assignment = result.assignments[0]
    assert assignment.cross_economic_terms == terms
    assert assignment.frozen_fare_amount == pytest.approx(10.0)
    assert assignment.frozen_modeled_execution_cost_amount == pytest.approx(3.0)
    assert assignment.committed_route_version == 1
    assert result.ledger.entries == ()
    assert result.decision_outcomes == ()
    assert result.origin_assignment_receipts == ()
    assert result.serving_assignment_receipts == ()

    with pytest.raises(TypeError, match="CrossEconomicTerms"):
        engine.commit_cross_assignment(
            world=world,
            parcel_id="pickup-1",
            serving_platform_id="P2",
            vehicle_id=private.best_insertion.vehicle_id,
            insertion=private.best_insertion,
            parcel_token="public-token-1",
            terms=OpaqueAuctionAward(  # type: ignore[arg-type]
                parcel_token="public-token-1",
                winner_intent_token="intent-P2",
                winner_platform_id="P2",
                cooperation_fee_amount=3.0,
                valid_bidder_count=1,
                decision_frame_id=frame.decision_frame_id,
            ),
        )


def test_collection_settles_frozen_local_and_cross_terms_once(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
) -> None:
    """The collection boundary is the only economic write for both paths."""

    world = _world(
        frame,
        parcel_specs=(
            ("local-pickup", "P1", ParcelStatus.WAITING),
            ("cross-pickup", "P1", ParcelStatus.CROSS_POOL),
        ),
        vehicle_platform_ids=("P1", "P2"),
    )
    engine = _engine(road_network)
    local = engine.settle_local(
        world=world,
        proposals=(
            _local_proposal(
                road_network=road_network,
                world=world,
                parcel_id="local-pickup",
                proposal_token="local",
            ),
        ),
    )
    cross_parcel = local.world.parcels_by_id["cross-pickup"]
    cross_vehicle = local.world.vehicles_by_id["P2-EV1"]
    insertion = InsertionPlanner(road_network).enumerate_feasible(
        parcel=SettlementEngine.pickup_request(cross_parcel),
        vehicle=cross_vehicle,
        current_time_s=frame.current_time_s,
    )[0]
    cross = engine.commit_cross_assignment(
        world=local.world,
        parcel_id="cross-pickup",
        serving_platform_id="P2",
        vehicle_id="P2-EV1",
        insertion=insertion,
        parcel_token="cross-token",
        terms=CrossEconomicTerms(
            fare_amount=10.0,
            modeled_execution_cost_amount=3.0,
            winner_offer_amount=4.0,
            clearing_cooperation_fee_amount=3.0,
            origin_min_margin_amount=1.0,
            serving_min_margin_amount=1.0,
            contract_version="cooperation-fee-v1",
        ),
    )

    result = engine.resolve_assignment_completions(
        world=cross.world,
        lifecycle_events=(
            ParcelLifecycleEvent(
                parcel_id="local-pickup",
                parcel_type=ParcelType.PICKUP,
                from_status=ParcelStatus.LOCAL_ASSIGNED,
                to_status=ParcelStatus.COLLECTED,
                event_time_s=10,
                origin_platform_id="P1",
                serving_platform_id="P1",
                vehicle_id="P1-EV1",
            ),
            ParcelLifecycleEvent(
                parcel_id="cross-pickup",
                parcel_type=ParcelType.PICKUP,
                from_status=ParcelStatus.CROSS_ASSIGNED,
                to_status=ParcelStatus.COLLECTED,
                event_time_s=11,
                origin_platform_id="P1",
                serving_platform_id="P2",
                vehicle_id="P2-EV1",
            ),
        ),
    )

    ledger = {entry.platform_id: entry for entry in result.ledger.entries}
    assert ledger["P1"].local_utility_amount == pytest.approx(7.0)
    assert ledger["P1"].origin_cross_utility_amount == pytest.approx(3.0)
    assert ledger["P2"].serving_cross_utility_amount == pytest.approx(4.0)
    assert sum(
        entry.local_utility_amount
        + entry.origin_cross_utility_amount
        + entry.serving_cross_utility_amount
        for entry in ledger.values()
    ) == pytest.approx(14.0)
    assert all(
        assignment.economics_settled
        for assignment in result.world.assignments_by_id.values()
    )


def test_completion_is_idempotent_and_expiry_has_no_economic_delta(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
) -> None:
    world = _world(
        frame,
        parcel_specs=(("pickup-1", "P1", ParcelStatus.WAITING),),
        vehicle_platform_ids=("P1",),
    )
    engine = _engine(road_network)
    assigned = engine.settle_local(
        world=world,
        proposals=(
            _local_proposal(
                road_network=road_network,
                world=world,
                parcel_id="pickup-1",
                proposal_token="local",
            ),
        ),
    ).world
    collected = ParcelLifecycleEvent(
        parcel_id="pickup-1",
        parcel_type=ParcelType.PICKUP,
        from_status=ParcelStatus.LOCAL_ASSIGNED,
        to_status=ParcelStatus.COLLECTED,
        event_time_s=10,
        origin_platform_id="P1",
        serving_platform_id="P1",
        vehicle_id="P1-EV1",
    )
    first = engine.resolve_assignment_completions(
        world=assigned,
        lifecycle_events=(collected,),
    )
    duplicate = engine.resolve_assignment_completions(
        world=first.world,
        lifecycle_events=(collected,),
    )
    expiry = engine.resolve_assignment_completions(
        world=first.world,
        lifecycle_events=(
            ParcelLifecycleEvent(
                parcel_id="pickup-1",
                parcel_type=ParcelType.PICKUP,
                from_status=ParcelStatus.WAITING,
                to_status=ParcelStatus.EXPIRED,
                event_time_s=20,
                origin_platform_id="P1",
                serving_platform_id=None,
                vehicle_id=None,
            ),
        ),
    )

    assert first.ledger.entries[0].local_utility_amount == pytest.approx(7.0)
    assert duplicate.ledger.entries == ()
    assert expiry.ledger.entries == ()


def test_cross_commit_reuses_the_validated_exact_best_insertion(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world, bindings, quality = _cross_fixture(frame=frame)
    lifecycle = world.lifecycles_by_parcel_id["pickup-1"]
    first_vehicle = world.vehicles_by_id["P2-EV1"]
    second_vehicle = replace(
        first_vehicle,
        vehicle_id="P2-EV2",
        current_road_node_id="pickup",
        current_location=_point("pickup"),
    )
    world = replace(
        world,
        lifecycles_by_parcel_id={
            **world.lifecycles_by_parcel_id,
            "pickup-1": replace(
                lifecycle,
                status=ParcelStatus.CROSS_POOL,
            ),
        },
        vehicles_by_id={
            **world.vehicles_by_id,
            second_vehicle.vehicle_id: second_vehicle,
        },
    )
    engine = _engine(road_network)
    request = engine.pickup_request(world.parcels_by_id["pickup-1"])
    exact_options = tuple(
        option
        for vehicle_id in ("P2-EV1", "P2-EV2")
        for option in InsertionPlanner(road_network).enumerate_feasible(
            parcel=request,
            vehicle=world.vehicles_by_id[vehicle_id],
            current_time_s=frame.current_time_s,
        )
    )
    expected = min(
        exact_options,
        key=lambda option: (
            option.extra_distance_km,
            option.projected_pickup_time_s,
            option.vehicle_id,
            option.insertion_index,
        ),
    )
    original_enumerate = InsertionPlanner.enumerate_feasible
    original_project = RouteProjector.project
    enumeration_count = 0
    projection_count = 0

    def counted_enumerate(
        planner: InsertionPlanner,
        **kwargs: object,
    ) -> tuple:
        nonlocal enumeration_count
        enumeration_count += 1
        return original_enumerate(planner, **kwargs)

    def counted_project(
        projector: RouteProjector,
        **kwargs: object,
    ) -> object:
        nonlocal projection_count
        projection_count += 1
        return original_project(projector, **kwargs)

    monkeypatch.setattr(
        InsertionPlanner,
        "enumerate_feasible",
        counted_enumerate,
    )
    monkeypatch.setattr(RouteProjector, "project", counted_project)
    bundle = _candidate_bundle(bidder_platform_id="P2")
    bundle = CandidateIntentBundle(
        server_payload=bundle.server_payload,
        private_receipt=CandidatePrivateReceipt(
            intent_token="intent-P2",
            bidder_platform_id="P2",
            true_potential_component=0.2,
            true_beta=0.3,
            private_candidate_vehicle_ids=("P2-EV1", "P2-EV2"),
        ),
    )
    verification = engine.verify_cross_intents(
        world=world,
        release_bindings=bindings,
        candidate_bundles=(bundle,),
        serving_quality=quality,
    )

    assert (
        verification._private_bindings_by_intent_token["intent-P2"]
        .best_insertion
        == expected
    )
    result = engine.commit_cross_awards(
        world=world,
        verification=verification,
        awards=(
            OpaqueAuctionAward(
                parcel_token="public-token-1",
                winner_intent_token="intent-P2",
                winner_platform_id="P2",
                cooperation_fee_amount=5.0,
                valid_bidder_count=1,
                decision_frame_id=frame.decision_frame_id,
                frozen_winner_offer_amount=4.0,
                clearing_cooperation_fee_amount=2.0,
            ),
        ),
    )

    assert enumeration_count == 2
    # Two vehicles each need exactly one cached base and one proposed route
    # projection; award commit consumes the immutable option without reproject.
    assert projection_count == 4
    committed_vehicle = result.world.vehicles_by_id[expected.vehicle_id]
    assert committed_vehicle.route_stops == expected.proposed_route_stops
    assert committed_vehicle.route_version == expected.base_route_version + 1


def test_winner_execution_capability_is_not_serializable(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
) -> None:
    world, bindings, quality = _cross_fixture(frame=frame)
    engine = _engine(road_network)
    verification = engine.verify_cross_intents(
        world=world,
        release_bindings=bindings,
        candidate_bundles=(
            _candidate_bundle(bidder_platform_id="P2"),
        ),
        serving_quality=quality,
    )
    result = engine.commit_cross_awards(
        world=world,
        verification=verification,
        awards=(
            OpaqueAuctionAward(
                parcel_token="public-token-1",
                winner_intent_token="intent-P2",
                winner_platform_id="P2",
                cooperation_fee_amount=5.0,
                valid_bidder_count=1,
                decision_frame_id=frame.decision_frame_id,
                frozen_winner_offer_amount=4.0,
                clearing_cooperation_fee_amount=2.0,
            ),
        ),
    )
    capability = result.execution_capabilities[0]

    with pytest.raises(TypeError):
        asdict(capability)
    with pytest.raises(TypeError, match="must not be serialized"):
        pickle.dumps(capability)
    rendered = repr(capability)
    assert "pickup-1" not in rendered
    assert "P2-EV1" not in rendered
    assert "route_stops" not in rendered


def test_cross_lots_reverify_latest_world_and_can_reauction_conflicted_ev(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
) -> None:
    world = _world(
        frame,
        parcel_specs=(
            ("pickup-1", "P1", ParcelStatus.CROSS_POOL),
            ("pickup-2", "P1", ParcelStatus.CROSS_POOL),
        ),
        vehicle_platform_ids=("P1", "P2", "P3"),
    )
    bindings = (
        CrossReleaseBinding(
            parcel_token="public-token-1",
            parcel_id="pickup-1",
            decision_frame_id=frame.decision_frame_id,
        ),
        CrossReleaseBinding(
            parcel_token="public-token-2",
            parcel_id="pickup-2",
            decision_frame_id=frame.decision_frame_id,
        ),
    )
    quality = ServingQualitySnapshot(
        ledger_version=0,
        scores_by_platform_id={"P1": 0.5, "P2": 0.5},
    )
    engine = _engine(road_network)
    world = replace(
        world,
        vehicles_by_id={
            vehicle_id: (
                replace(vehicle, max_capacity=1)
                if vehicle.platform_id == "P2"
                else vehicle
            )
            for vehicle_id, vehicle in world.vehicles_by_id.items()
        },
    )
    first_verification = engine.verify_cross_intents(
        world=world,
        release_bindings=(bindings[0],),
        candidate_bundles=(
            _candidate_bundle(bidder_platform_id="P2"),
        ),
        serving_quality=quality,
    )
    first = engine.commit_cross_awards(
        world=world,
        verification=first_verification,
        awards=(
            OpaqueAuctionAward(
                parcel_token="public-token-1",
                winner_intent_token="intent-P2",
                winner_platform_id="P2",
                cooperation_fee_amount=5.0,
                valid_bidder_count=1,
                decision_frame_id=frame.decision_frame_id,
                frozen_winner_offer_amount=4.0,
                clearing_cooperation_fee_amount=2.0,
            ),
        ),
    )
    second_verification = engine.verify_cross_intents(
        world=first.world,
        release_bindings=(bindings[1],),
        candidate_bundles=(
            _candidate_bundle(
                bidder_platform_id="P2",
                parcel_token="public-token-2",
                intent_token="intent-P2-second",
            ),
            _candidate_bundle(
                bidder_platform_id="P3",
                parcel_token="public-token-2",
                intent_token="intent-P3-second",
            ),
        ),
        serving_quality=quality,
    )
    assert tuple(
        intent.server_payload.bidder_platform_id
        for intent in second_verification.verified_server_intents
    ) == ("P3",)
    second = engine.commit_cross_awards(
        world=first.world,
        verification=second_verification,
        awards=(
            OpaqueAuctionAward(
                parcel_token="public-token-2",
                winner_intent_token="intent-P3-second",
                winner_platform_id="P3",
                cooperation_fee_amount=5.0,
                valid_bidder_count=1,
                decision_frame_id=frame.decision_frame_id,
                frozen_winner_offer_amount=4.0,
                clearing_cooperation_fee_amount=2.0,
            ),
        ),
    )
    assert second.world.vehicles_by_id["P2-EV1"].route_version == 1
    assert second.world.vehicles_by_id["P3-EV1"].route_version == 1
    assert tuple(
        assignment.serving_platform_id
        for assignment in (*first.assignments, *second.assignments)
    ) == ("P2", "P3")


def test_cross_commit_requires_one_latest_world_lot_at_a_time(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
) -> None:
    world = _world(
        frame,
        parcel_specs=(
            ("pickup-2", "P1", ParcelStatus.CROSS_POOL),
            ("pickup-1", "P1", ParcelStatus.CROSS_POOL),
        ),
        vehicle_platform_ids=("P1", "P2"),
    )
    bindings = (
        CrossReleaseBinding(
            parcel_token="z-token",
            parcel_id="pickup-1",
            decision_frame_id=frame.decision_frame_id,
        ),
        CrossReleaseBinding(
            parcel_token="a-token",
            parcel_id="pickup-2",
            decision_frame_id=frame.decision_frame_id,
        ),
    )
    quality = ServingQualitySnapshot(
        ledger_version=0,
        scores_by_platform_id={"P1": 0.5, "P2": 0.5},
    )
    engine = _engine(road_network)
    verification = engine.verify_cross_intents(
        world=world,
        release_bindings=bindings,
        candidate_bundles=(
            _candidate_bundle(
                bidder_platform_id="P2",
                parcel_token="a-token",
                intent_token="intent-a",
            ),
            _candidate_bundle(
                bidder_platform_id="P2",
                parcel_token="z-token",
                intent_token="intent-z",
            ),
        ),
        serving_quality=quality,
    )

    awards = (
            OpaqueAuctionAward(
                parcel_token="a-token",
                winner_intent_token="intent-a",
                winner_platform_id="P2",
                cooperation_fee_amount=5.0,
                valid_bidder_count=1,
                decision_frame_id=frame.decision_frame_id,
            ),
            OpaqueAuctionAward(
                parcel_token="z-token",
                winner_intent_token="intent-z",
                winner_platform_id="P2",
                cooperation_fee_amount=5.0,
                valid_bidder_count=1,
                decision_frame_id=frame.decision_frame_id,
            ),
    )

    with pytest.raises(
        SettlementCommitError,
        match="one lot at a time",
    ):
        engine.commit_cross_awards(
            world=world,
            verification=verification,
            awards=awards,
        )

    assert world.assignments_by_id == {}
    assert all(
        vehicle.route_stops == ()
        for vehicle in world.vehicles_by_id.values()
    )


def test_cross_truth_validation_rejects_inconsistent_bidder_counts(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
) -> None:
    world, bindings, quality = _cross_fixture(frame=frame)
    verification = _engine(road_network).verify_cross_intents(
        world=world,
        release_bindings=bindings,
        candidate_bundles=(
            _candidate_bundle(bidder_platform_id="P2"),
        ),
        serving_quality=quality,
    )

    with pytest.raises(ValueError, match="bidder counts"):
        replace(
            verification,
            valid_bidder_counts_by_parcel_token={
                "public-token-1": 2,
            },
        )


@pytest.mark.parametrize("failure_kind", ("duplicate", "malformed"))
def test_failed_cross_commit_rolls_back_and_creates_no_execution_capability(
    road_network: RoadNetwork,
    frame: DecisionFrameRef,
    failure_kind: str,
) -> None:
    world, bindings, quality = _cross_fixture(frame=frame)
    engine = _engine(road_network)
    verification = engine.verify_cross_intents(
        world=world,
        release_bindings=bindings,
        candidate_bundles=(
            _candidate_bundle(bidder_platform_id="P2"),
        ),
        serving_quality=quality,
    )
    valid_award = OpaqueAuctionAward(
        parcel_token="public-token-1",
        winner_intent_token="intent-P2",
        winner_platform_id="P2",
        cooperation_fee_amount=5.0,
        valid_bidder_count=1,
        decision_frame_id=frame.decision_frame_id,
    )
    awards = (
        (valid_award, valid_award)
        if failure_kind == "duplicate"
        else (
            replace(
                valid_award,
                winner_platform_id="P3",
            ),
        )
    )

    with pytest.raises(SettlementCommitError) as error:
        engine.commit_cross_awards(
            world=world,
            verification=verification,
            awards=awards,
        )

    assert error.value.execution_capabilities == ()
    assert world.vehicles_by_id["P2-EV1"].route_stops == ()
    assert (
        world.lifecycles_by_parcel_id["pickup-1"].status
        is ParcelStatus.CROSS_POOL
    )
    assert world.assignments_by_id == {}
