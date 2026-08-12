from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, fields, replace
import json

import networkx as nx
import pytest

from config import EVConfig, ExperimentConfig, SimulationConfig
from env.Domain import (
    CandidateIntentBundle,
    CandidatePrivateReceipt,
    DecisionOutcomeCode,
    GeoPoint,
    JointStepResult,
    OpaqueAuctionAward,
    OpaqueAuctionLot,
    OriginAssignmentReceipt,
    OwnReleaseTruthView,
    Parcel,
    ParcelAction,
    ParcelDecision,
    ParcelType,
    PlatformActionBatch,
    PlatformLocalActionView,
    PlatformObservation,
    PlatformPlanningSnapshot,
    PublicParcelDescriptor,
    SanitizedPublicSnapshot,
    SealedBidIntent,
    ServingAssignmentReceipt,
    ServingQualitySnapshot,
    Station,
    VehicleSnapshot,
    VehicleStatus,
    VerifiedSealedIntent,
)
from env.Environment import Environment
from env.utils.GraphUtils import RoadNetwork, StationIndex
from env.utils.TaskUtils import PlatformTaskDataset
from flta.Auction import StaticServingQualityProvider


class _NoLocalMatcher:
    def __init__(self, platform_id: str) -> None:
        self.platform_id = platform_id

    def plan(
        self,
        local_actions: PlatformLocalActionView,
        own_shadow_state: PlatformPlanningSnapshot,
        planning: object,
    ) -> tuple[object, ...]:
        del local_actions, own_shadow_state, planning
        return ()


class _OriginSanitizer:
    def __init__(self, platform_id: str) -> None:
        self.platform_id = platform_id
        self.truth_views: list[OwnReleaseTruthView] = []

    def sanitize(
        self,
        own_release_view: OwnReleaseTruthView,
    ) -> tuple[PublicParcelDescriptor, ...]:
        self.truth_views.append(own_release_view)
        parcel = own_release_view.parcels[0]
        return (
            PublicParcelDescriptor(
                parcel_token=f"opaque:{len(self.truth_views):04d}",
                obfuscated_region_id="R-obfuscated",
                fare_amount=parcel.fare_amount,
                decision_frame_id=(
                    own_release_view.frame.decision_frame_id
                ),
            ),
        )


class _PrivacyBidder:
    def __init__(self, platform_id: str, *, participates: bool) -> None:
        self.platform_id = platform_id
        self.participates = participates
        self.public_snapshots: list[SanitizedPublicSnapshot] = []
        self.planning_states: list[PlatformPlanningSnapshot] = []

    def build_intents(
        self,
        public_snapshot: SanitizedPublicSnapshot,
        own_planning_state: PlatformPlanningSnapshot,
    ) -> tuple[CandidateIntentBundle, ...]:
        self.public_snapshots.append(public_snapshot)
        self.planning_states.append(own_planning_state)
        if not self.participates:
            return ()
        return tuple(
            CandidateIntentBundle(
                server_payload=SealedBidIntent(
                    intent_token=(
                        f"intent:{self.platform_id}:"
                        f"{descriptor.parcel_token}"
                    ),
                    parcel_token=descriptor.parcel_token,
                    bidder_platform_id=self.platform_id,
                    noisy_potential_component=(
                        0.1 if self.platform_id == "P2" else 0.2
                    ),
                    noisy_beta=0.1,
                    privacy_query_id=(
                        f"query:{self.platform_id}:"
                        f"{descriptor.parcel_token}"
                    ),
                    decision_frame_id=(
                        public_snapshot.frame.decision_frame_id
                    ),
                ),
                private_receipt=CandidatePrivateReceipt(
                    intent_token=(
                        f"intent:{self.platform_id}:"
                        f"{descriptor.parcel_token}"
                    ),
                    bidder_platform_id=self.platform_id,
                    true_potential_component=0.1,
                    true_beta=0.1,
                    private_candidate_vehicle_ids=(
                        own_planning_state.vehicles[0].vehicle_id,
                    ),
                ),
            )
            for descriptor in public_snapshot.descriptors
        )


class _PrivacyAuctioneer:
    def __init__(self, *, malformed: bool = False) -> None:
        self.malformed = malformed
        self.inputs: list[
            tuple[
                tuple[OpaqueAuctionLot, ...],
                tuple[VerifiedSealedIntent, ...],
                ServingQualitySnapshot,
            ]
        ] = []

    def settle(
        self,
        lots: tuple[OpaqueAuctionLot, ...],
        verified_opaque_intents: tuple[VerifiedSealedIntent, ...],
        serving_quality: ServingQualitySnapshot,
    ) -> tuple[OpaqueAuctionAward, ...]:
        self.inputs.append(
            (lots, verified_opaque_intents, serving_quality)
        )
        winner = verified_opaque_intents[0].server_payload
        return (
            OpaqueAuctionAward(
                parcel_token=lots[0].parcel_token,
                winner_intent_token=winner.intent_token,
                winner_platform_id=(
                    "P3" if self.malformed else winner.bidder_platform_id
                ),
                cooperation_fee_amount=5.0,
                valid_bidder_count=len(verified_opaque_intents),
                decision_frame_id=lots[0].decision_frame_id,
            ),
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


def _pickup(parcel_id: str = "private-pickup-id") -> Parcel:
    return Parcel(
        parcel_id=parcel_id,
        parcel_type=ParcelType.PICKUP,
        origin_platform_id="P1",
        road_node_id="pickup",
        location=_point("pickup"),
        region_id="R-exact",
        arrival_time_s=0,
        deadline_s=100,
        fare_amount=10.0,
        dispatch_station_id=None,
    )


def _vehicle(
    platform_id: str,
    *,
    max_capacity: int = 2,
) -> VehicleSnapshot:
    return VehicleSnapshot(
        vehicle_id=f"{platform_id}-EV1",
        platform_id=platform_id,
        current_road_node_id="station_west",
        current_location=_point("station_west"),
        status=VehicleStatus.IDLE,
        max_capacity=max_capacity,
        speed_km_per_s=0.01,
        service_radius_km=10.0,
        load_count=0,
        route_version=0,
        route_stops=(),
        onboard_parcel_ids=(),
        active_leg_target_stop_id=None,
        active_leg_remaining_distance_km=0.0,
    )


def _dataset(
    platform_id: str,
    *,
    pickups: tuple[Parcel, ...] = (),
) -> PlatformTaskDataset:
    return PlatformTaskDataset(
        platform_id=platform_id,
        pickup_parcels=pickups,
        dropoff_parcels=(),
        active_region_ids=frozenset(
            {"R-exact"} if pickups else {"R1"}
        ),
    )


def _environment(
    directed_road_graph: nx.MultiDiGraph,
    *,
    malformed_award: bool = False,
    pickups: tuple[Parcel, ...] | None = None,
    p2_capacity: int = 2,
) -> tuple[
    Environment,
    dict[str, _OriginSanitizer],
    dict[str, _PrivacyBidder],
    _PrivacyAuctioneer,
]:
    road_network = RoadNetwork(
        directed_road_graph,
        source_cache_size=8,
    )
    station_index = StationIndex(
        stations=(
            Station(
                station_id="S-west",
                region_id="R1",
                road_node_id="station_west",
                location=road_network.location("station_west"),
            ),
        ),
        road_network=road_network,
    )
    config = replace(
        ExperimentConfig(),
        simulation=SimulationConfig(
            platform_num=3,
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
    )
    parcels = (_pickup(),) if pickups is None else pickups
    sanitizers = {
        platform_id: _OriginSanitizer(platform_id)
        for platform_id in ("P1", "P2", "P3")
    }
    bidders = {
        "P1": _PrivacyBidder("P1", participates=False),
        "P2": _PrivacyBidder("P2", participates=True),
        "P3": _PrivacyBidder("P3", participates=True),
    }
    auctioneer = _PrivacyAuctioneer(malformed=malformed_award)
    environment = Environment.from_components(
        config=config,
        road_network=road_network,
        station_index=station_index,
        platform_datasets={
            "P1": _dataset("P1", pickups=parcels),
            "P2": _dataset("P2"),
            "P3": _dataset("P3"),
        },
        initial_vehicles={
            platform_id: (
                _vehicle(
                    platform_id,
                    max_capacity=(
                        p2_capacity if platform_id == "P2" else 2
                    ),
                ),
            )
            for platform_id in ("P1", "P2", "P3")
        },
        local_matchers={
            platform_id: _NoLocalMatcher(platform_id)
            for platform_id in ("P1", "P2", "P3")
        },
        release_sanitizers=sanitizers,
        cross_bidders=bidders,
        auctioneer=auctioneer,
        serving_quality_provider=StaticServingQualityProvider.from_config(
            platform_ids=config.platform_ids,
            config=config.auction,
        ),
        environment_id="privacy-environment",
    )
    return environment, sanitizers, bidders, auctioneer


def _release_actions(
    environment: Environment,
) -> dict[str, PlatformActionBatch]:
    return {
        platform_id: PlatformActionBatch(
            frame=environment.current_frame,
            platform_id=platform_id,
            decisions=(
                tuple(
                    ParcelDecision(
                        parcel_id=pickup.parcel_id,
                        action=ParcelAction.RELEASE,
                    )
                    for pickup in environment.current_observations[
                        "P1"
                    ].waiting_pickups
                )
                if platform_id == "P1"
                else ()
            ),
        )
        for platform_id in ("P1", "P2", "P3")
    }


def test_public_and_result_schemas_exclude_truth_and_capabilities() -> None:
    assert tuple(
        field.name for field in fields(PublicParcelDescriptor)
    ) == (
        "parcel_token",
        "obfuscated_region_id",
        "fare_amount",
        "decision_frame_id",
    )
    forbidden_public = {
        "parcel_id",
        "origin_platform_id",
        "road_node_id",
        "location",
        "path",
        "route",
        "vehicle_id",
        "deadline_s",
    }
    assert forbidden_public.isdisjoint(
        field.name for field in fields(PublicParcelDescriptor)
    )
    assert tuple(field.name for field in fields(JointStepResult)) == (
        "frame",
        "platform_results",
        "done",
    )
    assert "parcel_id" in {
        field.name for field in fields(OriginAssignmentReceipt)
    }
    assert "serving_platform_id" not in {
        field.name for field in fields(OriginAssignmentReceipt)
    }
    assert "parcel_token" in {
        field.name for field in fields(ServingAssignmentReceipt)
    }
    assert "parcel_id" not in {
        field.name for field in fields(ServingAssignmentReceipt)
    }
    assert "own_release_history" not in {
        field.name for field in fields(PlatformObservation)
    }


def test_recursive_public_auction_serialization_excludes_truth_fields() -> None:
    descriptor = PublicParcelDescriptor(
        parcel_token="opaque-parcel",
        obfuscated_region_id="R-obfuscated",
        fare_amount=10.0,
        decision_frame_id="frame-1",
    )
    verified = VerifiedSealedIntent(
        server_payload=SealedBidIntent(
            intent_token="intent-1",
            parcel_token=descriptor.parcel_token,
            bidder_platform_id="P2",
            noisy_potential_component=0.25,
            noisy_beta=0.5,
            privacy_query_id="query-1",
            decision_frame_id=descriptor.decision_frame_id,
        ),
        opaque_eligibility_token="eligibility-1",
    )
    award = OpaqueAuctionAward(
        parcel_token=descriptor.parcel_token,
        winner_intent_token="intent-1",
        winner_platform_id="P2",
        cooperation_fee_amount=2.0,
        valid_bidder_count=2,
        decision_frame_id=descriptor.decision_frame_id,
    )
    forbidden_keys = {
        "parcel_id",
        "origin_platform_id",
        "road_node_id",
        "location",
        "longitude_deg",
        "latitude_deg",
        "deadline_s",
        "route",
        "route_stops",
        "vehicle_id",
        "true_beta",
        "true_potential_component",
        "private_receipt",
    }

    for record in (descriptor, verified, award):
        payload = asdict(record)
        assert forbidden_keys.isdisjoint(
            _recursive_mapping_keys(payload)
        )
        serialized = json.dumps(payload, sort_keys=True)
        assert "secret-road-node" not in serialized
        assert "private-parcel-id" not in serialized

    assert tuple(field.name for field in fields(OpaqueAuctionAward)) == (
        "parcel_token",
        "winner_intent_token",
        "winner_platform_id",
        "cooperation_fee_amount",
        "valid_bidder_count",
        "decision_frame_id",
    )


def test_all_candidates_receive_same_sanitized_snapshot_and_only_roles_get_receipts(
    directed_road_graph: nx.MultiDiGraph,
) -> None:
    environment, sanitizers, bidders, auctioneer = _environment(
        directed_road_graph
    )
    observations = environment.reset(seed=1)

    result = environment.step(_release_actions(environment))

    assert all(
        all(
            vehicle.platform_id == platform_id
            for vehicle in observation.vehicles
        )
        for platform_id, observation in observations.items()
    )
    assert sanitizers["P1"].truth_views[0].parcels[0].location == (
        _point("pickup")
    )
    assert sanitizers["P2"].truth_views == []
    assert sanitizers["P3"].truth_views == []
    snapshots = tuple(
        bidders[platform_id].public_snapshots[0]
        for platform_id in ("P1", "P2", "P3")
    )
    assert snapshots[0] is snapshots[1] is snapshots[2]
    descriptor = snapshots[0].descriptors[0]
    assert descriptor.obfuscated_region_id == "R-obfuscated"
    assert "private-pickup-id" not in repr(descriptor)
    assert "pickup" not in repr(descriptor)
    assert "R-exact" not in repr(descriptor)

    lots, verified, _ = auctioneer.inputs[0]
    assert tuple(field.name for field in fields(lots[0])) == (
        "parcel_token",
        "fare_amount",
        "decision_frame_id",
    )
    assert all(
        {
            "parcel_id",
            "road_node_id",
            "location",
            "vehicle_id",
            "route_stops",
            "private_receipt",
        }.isdisjoint(
            field.name for field in fields(intent)
        )
        for intent in verified
    )
    assert result.platform_results["P1"].decision_outcomes[0].outcome_code is (
        DecisionOutcomeCode.RELEASE_PENDING
    )
    assert all(
        platform_result.origin_assignment_receipts == ()
        and platform_result.serving_assignment_receipts == ()
        and platform_result.release_resolutions == ()
        for platform_result in result.platform_results.values()
    )
    assert not hasattr(result, "execution_capabilities")
    assert not hasattr(auctioneer, "road_network")
    assert not hasattr(auctioneer, "parcels_by_id")
    winner_vehicle = result.platform_results[
        "P2"
    ].next_observation.vehicles[0]
    assert "private-pickup-id" not in repr(winner_vehicle)
    assert "road_node_id='pickup'" not in repr(winner_vehicle)
    assert (
        winner_vehicle.route_stops[0].road_node_id
        == "winner-private-road-node"
    )


def test_failed_atomic_commit_publishes_no_result_or_world_change(
    directed_road_graph: nx.MultiDiGraph,
) -> None:
    environment, _, bidders, _ = _environment(
        directed_road_graph,
        malformed_award=True,
    )
    observations = environment.reset(seed=2)
    frame = environment.current_frame
    revision = environment.world_revision

    with pytest.raises(ValueError, match="award|malformed"):
        environment.step(_release_actions(environment))

    assert environment.current_frame is frame
    assert environment.current_observations is observations
    assert environment.current_time_s == 0
    assert environment.clock_advance_count == 0
    assert environment.world_revision == revision
    assert all(
        bidder.public_snapshots
        for bidder in bidders.values()
    )
    assert all(
        vehicle.route_stops == ()
        for observation in environment.current_observations.values()
        for vehicle in observation.vehicles
    )


def test_all_intents_are_collected_then_each_lot_revalidates_latest_world(
    directed_road_graph: nx.MultiDiGraph,
) -> None:
    pickups = (
        _pickup("private-pickup-1"),
        _pickup("private-pickup-2"),
    )
    environment, _, bidders, auctioneer = _environment(
        directed_road_graph,
        pickups=pickups,
        p2_capacity=1,
    )
    environment.reset(seed=3)

    result = environment.step(_release_actions(environment))

    assert all(
        len(bidder.public_snapshots) == 1
        for bidder in bidders.values()
    )
    assert len(auctioneer.inputs) == 2
    first_verified = auctioneer.inputs[0][1]
    second_verified = auctioneer.inputs[1][1]
    assert tuple(
        intent.server_payload.bidder_platform_id
        for intent in first_verified
    ) == ("P2", "P3")
    assert tuple(
        intent.server_payload.bidder_platform_id
        for intent in second_verified
    ) == ("P3",)
    assert len(
        result.platform_results["P1"].decision_outcomes
    ) == 2
    assert all(
        platform_result.origin_assignment_receipts == ()
        and platform_result.serving_assignment_receipts == ()
        and platform_result.release_resolutions == ()
        for platform_result in result.platform_results.values()
    )
    assert len(
        result.platform_results["P2"].next_observation.vehicles[0].route_stops
    ) == 1
    assert len(
        result.platform_results["P3"].next_observation.vehicles[0].route_stops
    ) == 1


def _recursive_mapping_keys(value: object) -> frozenset[str]:
    if isinstance(value, Mapping):
        return frozenset(
            str(key)
            for key in value
        ).union(
            *(
                _recursive_mapping_keys(item)
                for item in value.values()
            )
        )
    if isinstance(value, Sequence) and not isinstance(
        value,
        (str, bytes, bytearray),
    ):
        return frozenset().union(
            *(_recursive_mapping_keys(item) for item in value)
        )
    return frozenset()
