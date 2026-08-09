from __future__ import annotations

from dataclasses import replace
import pickle
import threading
from typing import Callable, Mapping

import networkx as nx
import pytest

import env.Domain as domain_module
from config import EVConfig, ExperimentConfig, SimulationConfig
from env.Domain import (
    CandidateIntentBundle,
    CandidatePrivateReceipt,
    DecisionOutcomeCode,
    GeoPoint,
    LocalAssignmentProposal,
    OpaqueAuctionAward,
    OpaqueAuctionLot,
    OwnReleaseTruthView,
    Parcel,
    ParcelAction,
    ParcelDecision,
    ParcelType,
    PlatformActionBatch,
    PlatformLocalActionView,
    PlatformPlanningSnapshot,
    PublicParcelDescriptor,
    SanitizedPublicSnapshot,
    SealedBidIntent,
    ServingQualitySnapshot,
    Station,
    StopType,
    VehicleSnapshot,
    VehicleStatus,
    VerifiedSealedIntent,
)
from env.Environment import Environment, EnvironmentCheckpoint
from env.utils.GraphUtils import RoadNetwork, StationIndex
from env.utils.TaskUtils import PlatformTaskDataset
from flta.Auction import (
    ServingQualityLedger,
)


class RecordingMatcher:
    def __init__(self, platform_id: str, *, accept: bool = True) -> None:
        self.platform_id = platform_id
        self.accept = accept
        self.calls: list[tuple[str, ...]] = []

    def plan(
        self,
        local_actions: PlatformLocalActionView,
        own_shadow_state: PlatformPlanningSnapshot,
        planning: object,
    ) -> tuple[LocalAssignmentProposal, ...]:
        del own_shadow_state
        self.calls.append(local_actions.local_parcel_ids)
        if not self.accept:
            return ()
        proposals: list[LocalAssignmentProposal] = []
        for request in local_actions.local_pickups:
            options = planning.feasible_insertions(
                request,
                PlatformPlanningSnapshot(
                    frame=local_actions.frame,
                    platform_id=self.platform_id,
                    vehicles=planning.current_vehicles,
                ),
            )
            if options:
                option = options[0]
                proposals.append(
                    LocalAssignmentProposal(
                        proposal_token=(
                            f"proposal:{self.platform_id}:"
                            f"{request.parcel_id}"
                        ),
                        frame=local_actions.frame,
                        platform_id=self.platform_id,
                        parcel_id=request.parcel_id,
                        vehicle_id=option.vehicle_id,
                        insertion=option,
                    )
                )
        return tuple(proposals)


class RecordingSanitizer:
    def __init__(
        self,
        platform_id: str,
        *,
        succeeds: bool = True,
    ) -> None:
        self.platform_id = platform_id
        self.succeeds = succeeds
        self.calls: list[OwnReleaseTruthView] = []

    def sanitize(
        self,
        own_release_view: OwnReleaseTruthView,
    ) -> tuple[PublicParcelDescriptor, ...]:
        self.calls.append(own_release_view)
        if not self.succeeds:
            return ()
        return tuple(
            PublicParcelDescriptor(
                parcel_token=f"token:{parcel.parcel_id}",
                obfuscated_region_id="R-public",
                fare_amount=parcel.fare_amount,
                decision_frame_id=(
                    own_release_view.frame.decision_frame_id
                ),
            )
            for parcel in own_release_view.parcels
        )


class RecordingBidder:
    def __init__(
        self,
        platform_id: str,
        *,
        bid: bool,
        barrier_log: list[str],
    ) -> None:
        self.platform_id = platform_id
        self.bid = bid
        self.barrier_log = barrier_log
        self.snapshots: list[SanitizedPublicSnapshot] = []

    def build_intents(
        self,
        public_snapshot: SanitizedPublicSnapshot,
        own_planning_state: PlatformPlanningSnapshot,
    ) -> tuple[CandidateIntentBundle, ...]:
        self.barrier_log.append(f"bid:{self.platform_id}")
        self.snapshots.append(public_snapshot)
        if not self.bid or not own_planning_state.vehicles:
            return ()
        vehicle_id = own_planning_state.vehicles[0].vehicle_id
        return tuple(
            CandidateIntentBundle(
                server_payload=SealedBidIntent(
                    intent_token=(
                        f"intent:{self.platform_id}:"
                        f"{descriptor.parcel_token}"
                    ),
                    parcel_token=descriptor.parcel_token,
                    bidder_platform_id=self.platform_id,
                    noisy_potential_component=0.2,
                    noisy_beta=0.3,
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
                    true_potential_component=0.2,
                    true_beta=0.3,
                    private_candidate_vehicle_ids=(vehicle_id,),
                ),
            )
            for descriptor in public_snapshot.descriptors
        )


class ThreadRecordingBidder:
    """Cross bidder test double that exposes worker scheduling."""

    def __init__(
        self,
        platform_id: str,
        *,
        before_build: Callable[[], None] | None = None,
        delegate: RecordingBidder | None = None,
        failure_message: str | None = None,
    ) -> None:
        self.platform_id = platform_id
        self._before_build = before_build
        self._delegate = delegate
        self._failure_message = failure_message
        self.thread_ids: list[int] = []

    def build_intents(
        self,
        public_snapshot: SanitizedPublicSnapshot,
        own_planning_state: PlatformPlanningSnapshot,
    ) -> tuple[CandidateIntentBundle, ...]:
        self.thread_ids.append(threading.get_ident())
        if self._before_build is not None:
            self._before_build()
        if self._failure_message is not None:
            raise RuntimeError(self._failure_message)
        if self._delegate is not None:
            return self._delegate.build_intents(
                public_snapshot,
                own_planning_state,
            )
        return ()


class RecordingAuctioneer:
    def __init__(
        self,
        *,
        barrier_log: list[str],
        expected_bidder_count: int,
    ) -> None:
        self.barrier_log = barrier_log
        self.expected_bidder_count = expected_bidder_count
        self.calls: list[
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
        assert sum(
            entry.startswith("bid:") for entry in self.barrier_log
        ) >= self.expected_bidder_count
        self.barrier_log.append("auction")
        self.calls.append(
            (lots, verified_opaque_intents, serving_quality)
        )
        winner = min(
            verified_opaque_intents,
            key=lambda item: (
                item.server_payload.noisy_potential_component,
                item.server_payload.noisy_beta,
                item.server_payload.bidder_platform_id,
            ),
        ).server_payload
        return (
            OpaqueAuctionAward(
                parcel_token=lots[0].parcel_token,
                winner_intent_token=winner.intent_token,
                winner_platform_id=winner.bidder_platform_id,
                noisy_payment_amount=5.0,
                valid_bidder_count=len(verified_opaque_intents),
                decision_frame_id=lots[0].decision_frame_id,
            ),
        )


class _ProtocolQualityTracker:
    """Non-Auction concrete wrapper proving Environment uses its Protocol."""

    def __init__(self, ledger: ServingQualityLedger) -> None:
        self._ledger = ledger

    def reset(self) -> _ProtocolQualityTracker:
        return _ProtocolQualityTracker(self._ledger.reset())

    def snapshot(self) -> ServingQualitySnapshot:
        return self._ledger.snapshot()

    def advance(
        self,
        *,
        assignments: tuple[object, ...],
        lifecycle_events: tuple[object, ...],
    ) -> _ProtocolQualityTracker:
        return _ProtocolQualityTracker(
            self._ledger.advance(
                assignments=assignments,  # type: ignore[arg-type]
                lifecycle_events=lifecycle_events,  # type: ignore[arg-type]
            )
        )

    def checkpoint_state(self) -> object:
        return self._ledger.export_state()

    def restore_checkpoint_state(
        self,
        state: object,
    ) -> _ProtocolQualityTracker:
        return _ProtocolQualityTracker(
            ServingQualityLedger.from_state(state)  # type: ignore[arg-type]
        )


@pytest.fixture
def road_network(directed_road_graph: nx.MultiDiGraph) -> RoadNetwork:
    return RoadNetwork(directed_road_graph, source_cache_size=8)


@pytest.fixture
def station_index(road_network: RoadNetwork) -> StationIndex:
    return StationIndex(
        stations=(
            Station(
                station_id="S-west",
                region_id="R1",
                road_node_id="station_west",
                location=road_network.location("station_west"),
            ),
            Station(
                station_id="S-east",
                region_id="R2",
                road_node_id="station_east",
                location=road_network.location("station_east"),
            ),
        ),
        road_network=road_network,
    )


def _config(
    *,
    end_time_s: int = 60,
    tensorboard_enabled: bool = False,
    tensorboard_flush_secs: int = 10,
) -> ExperimentConfig:
    base = ExperimentConfig()
    return replace(
        base,
        simulation=SimulationConfig(
            platform_num=2,
            start_time_s=0,
            end_time_s=end_time_s,
            step_size_s=20,
        ),
        ev=EVConfig(
            vehicles_per_platform=1,
            speed_km_per_s=0.01,
            vehicle_capacity=2,
            service_radius_km=10.0,
            dropoff_load_target=1,
        ),
        training=replace(
            base.training,
            tensorboard_enabled=tensorboard_enabled,
            tensorboard_flush_secs=tensorboard_flush_secs,
        ),
    )


def _point(node_id: str) -> GeoPoint:
    coordinates = {
        "station_west": (0.0, 0.0),
        "dropoff": (1.0, 0.0),
        "pickup": (2.0, 0.0),
        "station_east": (3.0, 0.0),
    }
    longitude, latitude = coordinates[node_id]
    return GeoPoint(
        longitude_deg=longitude,
        latitude_deg=latitude,
    )


def _pickup(
    parcel_id: str,
    *,
    platform_id: str = "P1",
    deadline_s: int = 100,
) -> Parcel:
    return Parcel(
        parcel_id=parcel_id,
        parcel_type=ParcelType.PICKUP,
        origin_platform_id=platform_id,
        road_node_id="pickup",
        location=_point("pickup"),
        region_id="R1",
        arrival_time_s=0,
        deadline_s=deadline_s,
        fare_amount=10.0,
        dispatch_station_id=None,
    )


def _dropoff(
    parcel_id: str,
    *,
    platform_id: str = "P1",
    arrival_time_s: int = 20,
    station_id: str = "S-west",
) -> Parcel:
    return Parcel(
        parcel_id=parcel_id,
        parcel_type=ParcelType.DROPOFF,
        origin_platform_id=platform_id,
        road_node_id="dropoff",
        location=_point("dropoff"),
        region_id="R1",
        arrival_time_s=arrival_time_s,
        deadline_s=None,
        fare_amount=0.0,
        dispatch_station_id=station_id,
    )


def _vehicle(
    platform_id: str,
    *,
    node_id: str = "station_west",
    max_capacity: int = 2,
) -> VehicleSnapshot:
    return VehicleSnapshot(
        vehicle_id=f"{platform_id}-EV1",
        platform_id=platform_id,
        current_road_node_id=node_id,
        current_location=_point(node_id),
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
    dropoffs: tuple[Parcel, ...] = (),
) -> PlatformTaskDataset:
    return PlatformTaskDataset(
        platform_id=platform_id,
        pickup_parcels=pickups,
        dropoff_parcels=dropoffs,
        active_region_ids=frozenset({"R1"}),
    )


def _environment(
    *,
    road_network: RoadNetwork,
    station_index: StationIndex,
    p1_pickups: tuple[Parcel, ...] = (),
    p1_dropoffs: tuple[Parcel, ...] = (),
    p1_matcher_accept: bool = True,
    p1_sanitize_success: bool = True,
    p2_bid: bool = True,
    p1_capacity: int = 2,
    end_time_s: int = 60,
    tensorboard_enabled: bool = False,
    tensorboard_flush_secs: int = 10,
    environment_id: str = "test-environment",
    generated_environment_identity: bool = False,
    serving_quality_tracker: object | None = None,
) -> tuple[
    Environment,
    Mapping[str, RecordingMatcher],
    Mapping[str, RecordingSanitizer],
    Mapping[str, RecordingBidder],
    RecordingAuctioneer,
]:
    barrier_log: list[str] = []
    matchers = {
        platform_id: RecordingMatcher(
            platform_id,
            accept=(
                p1_matcher_accept if platform_id == "P1" else True
            ),
        )
        for platform_id in ("P1", "P2")
    }
    sanitizers = {
        platform_id: RecordingSanitizer(
            platform_id,
            succeeds=(
                p1_sanitize_success
                if platform_id == "P1"
                else True
            ),
        )
        for platform_id in ("P1", "P2")
    }
    bidders = {
        "P1": RecordingBidder(
            "P1",
            bid=False,
            barrier_log=barrier_log,
        ),
        "P2": RecordingBidder(
            "P2",
            bid=p2_bid,
            barrier_log=barrier_log,
        ),
    }
    auctioneer = RecordingAuctioneer(
        barrier_log=barrier_log,
        expected_bidder_count=2,
    )
    config = _config(
        end_time_s=end_time_s,
        tensorboard_enabled=tensorboard_enabled,
        tensorboard_flush_secs=tensorboard_flush_secs,
    )
    environment = Environment.from_components(
        config=config,
        road_network=road_network,
        station_index=station_index,
        platform_datasets={
            "P1": _dataset(
                "P1",
                pickups=p1_pickups,
                dropoffs=p1_dropoffs,
            ),
            "P2": _dataset("P2"),
        },
        initial_vehicles={
            "P1": (_vehicle("P1", max_capacity=p1_capacity),),
            "P2": (_vehicle("P2"),),
        },
        local_matchers=matchers,
        release_sanitizers=sanitizers,
        cross_bidders=bidders,
        auctioneer=auctioneer,
        serving_quality_tracker=(
            ServingQualityLedger.from_config(
                platform_ids=config.platform_ids,
                config=config.auction,
            )
            if serving_quality_tracker is None
            else serving_quality_tracker
        ),
        environment_id=environment_id,
        generated_environment_identity=(
            generated_environment_identity
        ),
    )
    return (
        environment,
        matchers,
        sanitizers,
        bidders,
        auctioneer,
    )


def _cross_bid_environment(
    *,
    road_network: RoadNetwork,
    station_index: StationIndex,
    bidders: Mapping[str, ThreadRecordingBidder],
    cpu_workers: int,
) -> Environment:
    platform_ids = tuple(bidders)
    base = _config(end_time_s=20)
    config = replace(
        base,
        simulation=SimulationConfig(
            platform_num=len(platform_ids),
            start_time_s=0,
            end_time_s=20,
            step_size_s=20,
        ),
        training=replace(base.training, cpu_workers=cpu_workers),
    )
    assert config.platform_ids == platform_ids
    return Environment.from_components(
        config=config,
        road_network=road_network,
        station_index=station_index,
        platform_datasets={
            platform_id: _dataset(
                platform_id,
                pickups=(
                    (_pickup("pickup-1"),)
                    if platform_id == "P1"
                    else ()
                ),
            )
            for platform_id in platform_ids
        },
        initial_vehicles={
            platform_id: (_vehicle(platform_id),)
            for platform_id in platform_ids
        },
        local_matchers={
            platform_id: RecordingMatcher(platform_id)
            for platform_id in platform_ids
        },
        release_sanitizers={
            platform_id: RecordingSanitizer(platform_id)
            for platform_id in platform_ids
        },
        cross_bidders=bidders,
        auctioneer=RecordingAuctioneer(
            barrier_log=[],
            expected_bidder_count=0,
        ),
        serving_quality_tracker=ServingQualityLedger.from_config(
            platform_ids=platform_ids,
            config=config.auction,
        ),
    )


def _release_cross_bid_actions(
    environment: Environment,
) -> Mapping[str, PlatformActionBatch]:
    frame = environment.current_frame
    return {
        platform_id: PlatformActionBatch(
            frame=frame,
            platform_id=platform_id,
            decisions=(
                (
                    ParcelDecision(
                        parcel_id="pickup-1",
                        action=ParcelAction.RELEASE,
                    ),
                )
                if platform_id == "P1"
                else ()
            ),
        )
        for platform_id in environment.current_observations
    }


def _actions(
    environment: Environment,
    *,
    p1: tuple[ParcelDecision, ...],
    p2: tuple[ParcelDecision, ...] = (),
    reverse: bool = False,
) -> Mapping[str, PlatformActionBatch]:
    frame = environment.current_frame
    batches = {
        "P1": PlatformActionBatch(
            frame=frame,
            platform_id="P1",
            decisions=p1,
        ),
        "P2": PlatformActionBatch(
            frame=frame,
            platform_id="P2",
            decisions=p2,
        ),
    }
    return (
        {"P2": batches["P2"], "P1": batches["P1"]}
        if reverse
        else batches
    )


def _run_cross_episode(
    environment: Environment,
    *,
    seed: int,
) -> None:
    environment.reset(seed=seed)
    result = environment.step(
        _actions(
            environment,
            p1=(
                ParcelDecision(
                    parcel_id="pickup-1",
                    action=ParcelAction.RELEASE,
                ),
            ),
        )
    )
    assert result.done


def test_action_barrier_fails_before_protocol_calls_or_state_mutation(
    road_network: RoadNetwork,
    station_index: StationIndex,
) -> None:
    pickup = _pickup("pickup-1")
    environment, matchers, sanitizers, bidders, auctioneer = _environment(
        road_network=road_network,
        station_index=station_index,
        p1_pickups=(pickup,),
    )
    observations = environment.reset(seed=7)
    assert environment.observe() is observations
    assert environment.observe() is observations
    frame = environment.current_frame
    revision = environment.world_revision

    with pytest.raises(ValueError, match="platform.*barrier|platform set"):
        environment.step(
            {
                "P1": PlatformActionBatch(
                    frame=frame,
                    platform_id="P1",
                    decisions=(
                        ParcelDecision(
                            parcel_id=pickup.parcel_id,
                            action=ParcelAction.WAIT,
                        ),
                    ),
                )
            }
        )

    assert environment.current_frame is frame
    assert environment.current_observations is observations
    assert environment.world_revision == revision
    assert all(not matcher.calls for matcher in matchers.values())
    assert all(not sanitizer.calls for sanitizer in sanitizers.values())
    assert all(not bidder.snapshots for bidder in bidders.values())
    assert auctioneer.calls == []


def test_release_uses_two_barriers_and_returns_role_safe_results(
    road_network: RoadNetwork,
    station_index: StationIndex,
) -> None:
    pickup = _pickup("pickup-1")
    environment, _, sanitizers, bidders, auctioneer = _environment(
        road_network=road_network,
        station_index=station_index,
        p1_pickups=(pickup,),
    )
    initial = environment.reset(seed=3)

    result = environment.step(
        _actions(
            environment,
            p1=(
                ParcelDecision(
                    parcel_id=pickup.parcel_id,
                    action=ParcelAction.RELEASE,
                ),
            ),
            reverse=True,
        )
    )

    assert result.frame == initial["P1"].frame
    assert environment.current_time_s == 20
    assert environment.clock_advance_count == 1
    assert tuple(sanitizers["P1"].calls[0].parcels) == (pickup,)
    assert sanitizers["P2"].calls == []
    assert bidders["P1"].snapshots[0] is bidders["P2"].snapshots[0]
    assert tuple(
        descriptor.parcel_token
        for descriptor in bidders["P1"].snapshots[0].descriptors
    ) == ("token:pickup-1",)
    assert len(auctioneer.calls) == 1
    lots, verified, _ = auctioneer.calls[0]
    assert tuple(lot.parcel_token for lot in lots) == (
        "token:pickup-1",
    )
    assert tuple(
        intent.server_payload.bidder_platform_id
        for intent in verified
    ) == ("P2",)

    p1_result = result.platform_results["P1"]
    p2_result = result.platform_results["P2"]
    assert tuple(
        outcome.outcome_code
        for outcome in p1_result.decision_outcomes
    ) == (DecisionOutcomeCode.RELEASE_PENDING,)
    assert p1_result.origin_assignment_receipts == ()
    assert p1_result.release_resolutions == ()
    assert p1_result.ledger_delta.origin_cross_utility_amount == 0.0
    assert p1_result.serving_assignment_receipts == ()
    assert p2_result.decision_outcomes == ()
    assert p2_result.origin_assignment_receipts == ()
    assert p2_result.serving_assignment_receipts == ()
    assert not hasattr(result, "assignments")
    assert not hasattr(result, "execution_capabilities")
    assert (
        environment.platform_environments[
            "P1"
        ].current_observation
        is p1_result.next_observation
    )
    assert all(
        vehicle.platform_id == platform_id
        for platform_id, observation
        in result.next_platform_observations.items()
        for vehicle in observation.vehicles
    )


def test_cross_bid_workers_preserve_canonical_settlement_results(
    road_network: RoadNetwork,
    station_index: StationIndex,
) -> None:
    platform_ids = ("P1", "P2", "P3", "P4")
    serial_bidders = {
        platform_id: ThreadRecordingBidder(
            platform_id,
            delegate=RecordingBidder(
                platform_id,
                bid=platform_id != "P1",
                barrier_log=[],
            ),
        )
        for platform_id in platform_ids
    }
    parallel_barrier = threading.Barrier(len(platform_ids))
    parallel_bidders = {
        platform_id: ThreadRecordingBidder(
            platform_id,
            before_build=lambda: parallel_barrier.wait(timeout=3),
            delegate=RecordingBidder(
                platform_id,
                bid=platform_id != "P1",
                barrier_log=[],
            ),
        )
        for platform_id in platform_ids
    }
    serial = _cross_bid_environment(
        road_network=road_network,
        station_index=station_index,
        bidders=serial_bidders,
        cpu_workers=1,
    )
    parallel = _cross_bid_environment(
        road_network=road_network,
        station_index=station_index,
        bidders=parallel_bidders,
        cpu_workers=4,
    )
    try:
        serial.reset(seed=71)
        parallel.reset(seed=71)

        serial_result = serial.step(_release_cross_bid_actions(serial))
        parallel_result = parallel.step(
            _release_cross_bid_actions(parallel)
        )

        assert parallel_result == serial_result
        owner_thread_id = threading.get_ident()
        assert {
            thread_id
            for bidder in serial_bidders.values()
            for thread_id in bidder.thread_ids
        } == {owner_thread_id}
        parallel_thread_ids = {
            thread_id
            for bidder in parallel_bidders.values()
            for thread_id in bidder.thread_ids
        }
        assert len(parallel_thread_ids) == len(platform_ids)
        assert owner_thread_id not in parallel_thread_ids
    finally:
        serial.close()
        parallel.close()


def test_cross_bid_worker_error_propagates_without_waiting_for_prior_platform(
    road_network: RoadNetwork,
    station_index: StationIndex,
) -> None:
    started = threading.Event()
    release = threading.Event()

    def block_first_platform() -> None:
        started.set()
        assert release.wait(timeout=3)

    def fail_after_first_platform_starts() -> None:
        assert started.wait(timeout=3)

    bidders = {
        "P1": ThreadRecordingBidder(
            "P1",
            before_build=block_first_platform,
        ),
        "P2": ThreadRecordingBidder(
            "P2",
            before_build=fail_after_first_platform_starts,
            failure_message="cross bid worker failed",
        ),
    }
    environment = _cross_bid_environment(
        road_network=road_network,
        station_index=station_index,
        bidders=bidders,
        cpu_workers=2,
    )
    environment.reset(seed=73)
    try:
        with pytest.raises(RuntimeError, match="cross bid worker failed"):
            environment.step(_release_cross_bid_actions(environment))
        assert started.is_set()
    finally:
        release.set()
        environment.close()
        environment.close()

    with pytest.raises(RuntimeError, match="environment is closed"):
        environment.reset(seed=73)


def test_local_failure_stays_private_and_does_not_auto_release(
    road_network: RoadNetwork,
    station_index: StationIndex,
) -> None:
    pickup = _pickup("pickup-1")
    environment, matchers, sanitizers, bidders, auctioneer = _environment(
        road_network=road_network,
        station_index=station_index,
        p1_pickups=(pickup,),
        p1_matcher_accept=False,
    )
    environment.reset(seed=4)

    result = environment.step(
        _actions(
            environment,
            p1=(
                ParcelDecision(
                    parcel_id=pickup.parcel_id,
                    action=ParcelAction.LOCAL,
                ),
            ),
        )
    )

    assert matchers["P1"].calls == [("pickup-1",)]
    assert sanitizers["P1"].calls == []
    assert all(not bidder.snapshots for bidder in bidders.values())
    assert auctioneer.calls == []
    outcome = result.platform_results["P1"].decision_outcomes[0]
    assert (
        outcome.outcome_code
        is DecisionOutcomeCode.LOCAL_RESOURCE_CONFLICT
    )
    assert outcome.done is False
    assert tuple(
        pickup.parcel_id
        for pickup in result.platform_results[
            "P1"
        ].next_observation.waiting_pickups
    ) == ("pickup-1",)


def test_release_stays_in_cross_pool_until_a_later_bidder_wins(
    road_network: RoadNetwork,
    station_index: StationIndex,
) -> None:
    pickup = _pickup("pickup-1", deadline_s=100)
    environment, _, sanitizers, bidders, auctioneer = _environment(
        road_network=road_network,
        station_index=station_index,
        p1_pickups=(pickup,),
        p2_bid=False,
    )
    environment.reset(seed=13)

    first = environment.step(
        _actions(
            environment,
            p1=(
                ParcelDecision(
                    parcel_id=pickup.parcel_id,
                    action=ParcelAction.RELEASE,
                ),
            ),
        )
    )
    first_p1 = first.platform_results["P1"]

    assert first_p1.decision_outcomes[0].outcome_code is (
        DecisionOutcomeCode.RELEASE_PENDING
    )
    assert first_p1.release_resolutions == ()
    assert first_p1.next_observation.waiting_pickups == ()
    assert auctioneer.calls == []
    assert len(sanitizers["P1"].calls) == 1

    bidders["P2"].bid = True
    second = environment.step(_actions(environment, p1=()))
    second_p1 = second.platform_results["P1"]

    assert environment.clock_advance_count == 2
    assert second_p1.decision_outcomes == ()
    assert second_p1.release_resolutions == ()
    assert len(auctioneer.calls) == 1

    third = environment.step(_actions(environment, p1=()))
    third_p1 = third.platform_results["P1"]

    assert tuple(
        resolution.outcome_code
        for resolution in third_p1.release_resolutions
    ) == (DecisionOutcomeCode.CROSS_SERVICE_COMPLETED,)
    assert third_p1.origin_assignment_receipts[0].origin_utility_amount == (
        third_p1.release_resolutions[0].reward_amount
    )
    assert len(sanitizers["P1"].calls) == 2


def test_cross_pool_publication_and_pending_outcomes_use_fixed_order(
    road_network: RoadNetwork,
    station_index: StationIndex,
) -> None:
    late = _pickup("late", deadline_s=100)
    early = _pickup("early", deadline_s=80)
    environment, _, _, bidders, _ = _environment(
        road_network=road_network,
        station_index=station_index,
        p1_pickups=(late, early),
        p2_bid=False,
    )
    environment.reset(seed=15)

    result = environment.step(
        _actions(
            environment,
            p1=(
                ParcelDecision(parcel_id="late", action=ParcelAction.RELEASE),
                ParcelDecision(parcel_id="early", action=ParcelAction.RELEASE),
            ),
            reverse=True,
        )
    )

    assert tuple(
        outcome.parcel_id
        for outcome in result.platform_results["P1"].decision_outcomes
    ) == ("early", "late")
    assert tuple(
        descriptor.parcel_token
        for descriptor in bidders["P1"].snapshots[0].descriptors
    ) == ("token:early", "token:late")


def test_cross_pool_expiry_resolves_release_with_zero_without_wait_penalty(
    road_network: RoadNetwork,
    station_index: StationIndex,
) -> None:
    pickup = _pickup("pickup-1", deadline_s=20)
    environment, _, _, _, _ = _environment(
        road_network=road_network,
        station_index=station_index,
        p1_pickups=(pickup,),
        p2_bid=False,
        end_time_s=40,
    )
    environment.reset(seed=14)

    first = environment.step(
        _actions(
            environment,
            p1=(
                ParcelDecision(
                    parcel_id=pickup.parcel_id,
                    action=ParcelAction.RELEASE,
                ),
            ),
        )
    )
    second = environment.step(_actions(environment, p1=()))

    assert first.platform_results["P1"].release_resolutions == ()
    p1_result = second.platform_results["P1"]
    assert tuple(
        resolution.outcome_code for resolution in p1_result.release_resolutions
    ) == (DecisionOutcomeCode.RELEASE_EXPIRED,)
    assert p1_result.release_resolutions[0].reward_amount == 0.0
    assert p1_result.boundary_adjustments == ()
    assert p1_result.ledger_delta.expiry_penalty_amount == 0.0
    assert environment.clock_advance_count == 2


def test_boundary_release_does_not_wake_idle_ev_at_empty_station(
    road_network: RoadNetwork,
    station_index: StationIndex,
) -> None:
    dropoff = _dropoff("dropoff-at-next-boundary")
    environment, _, _, _, _ = _environment(
        road_network=road_network,
        station_index=station_index,
        p1_dropoffs=(dropoff,),
        end_time_s=40,
    )
    environment.reset(seed=5)

    first = environment.step(
        _actions(environment, p1=())
    )
    p1_observation = first.platform_results["P1"].next_observation
    p1_vehicle = p1_observation.vehicles[0]
    west_queue = next(
        queue
        for queue in p1_observation.station_queues
        if queue.station_id == "S-west"
    )

    assert p1_vehicle.status is VehicleStatus.IDLE
    assert p1_vehicle.route_stops == ()
    assert west_queue.queued_dropoff_count == 1
    second = environment.step(_actions(environment, p1=()))
    p1_vehicle_after = second.platform_results[
        "P1"
    ].next_observation.vehicles[0]
    west_queue_after = next(
        queue
        for queue in second.platform_results[
            "P1"
        ].next_observation.station_queues
        if queue.station_id == "S-west"
    )
    assert p1_vehicle_after.status is VehicleStatus.IDLE
    assert p1_vehicle_after.route_stops == ()
    assert west_queue_after.queued_dropoff_count == 1


def test_wait_then_boundary_expiry_returns_pending_transition_adjustment(
    road_network: RoadNetwork,
    station_index: StationIndex,
) -> None:
    pickup = _pickup("expires", deadline_s=10)
    environment, _, _, _, _ = _environment(
        road_network=road_network,
        station_index=station_index,
        p1_pickups=(pickup,),
        end_time_s=40,
    )
    environment.reset(seed=6)

    result = environment.step(
        _actions(
            environment,
            p1=(
                ParcelDecision(
                    parcel_id=pickup.parcel_id,
                    action=ParcelAction.WAIT,
                ),
            ),
        )
    )
    p1_result = result.platform_results["P1"]

    assert p1_result.decision_outcomes[0].outcome_code is (
        DecisionOutcomeCode.WAIT_CONTINUES
    )
    assert p1_result.decision_outcomes[0].done is False
    assert p1_result.boundary_adjustments[0].outcome_code is (
        DecisionOutcomeCode.EXPIRED
    )
    assert p1_result.boundary_adjustments[0].done is True
    assert p1_result.next_observation.waiting_pickups == ()
    assert p1_result.ledger_delta.expiry_penalty_amount < 0


def test_route_movement_is_applied_before_next_observation_freezes(
    road_network: RoadNetwork,
    station_index: StationIndex,
) -> None:
    pickup = _pickup("local-pickup", deadline_s=100)
    environment, _, sanitizers, _, _ = _environment(
        road_network=road_network,
        station_index=station_index,
        p1_pickups=(pickup,),
    )
    environment.reset(seed=8)

    first = environment.step(
        _actions(
            environment,
            p1=(
                ParcelDecision(
                    parcel_id=pickup.parcel_id,
                    action=ParcelAction.LOCAL,
                ),
            ),
        )
    )
    vehicle = first.platform_results["P1"].next_observation.vehicles[0]

    assert sanitizers["P1"].calls == []
    assert vehicle.status is VehicleStatus.EN_ROUTE
    assert vehicle.active_leg_target_stop_id is not None
    assert vehicle.active_leg_remaining_distance_km == pytest.approx(0.1)
    assert vehicle.route_stops[0].stop_type is StopType.PICKUP
    assert vehicle.route_stops[0].parcel_id == "local-pickup"


def test_mapping_iteration_order_does_not_change_joint_result(
    road_network: RoadNetwork,
    station_index: StationIndex,
) -> None:
    first, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        p1_pickups=(_pickup("pickup-1"),),
    )
    second, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        p1_pickups=(_pickup("pickup-1"),),
    )
    first.reset(seed=11)
    second.reset(seed=11)
    decision = ParcelDecision(
        parcel_id="pickup-1",
        action=ParcelAction.RELEASE,
    )

    first_result = first.step(
        _actions(first, p1=(decision,), reverse=False)
    )
    second_result = second.step(
        _actions(second, p1=(decision,), reverse=True)
    )

    assert first_result == second_result
    assert first.world_revision == second.world_revision


def test_station_arrival_precedes_same_boundary_dropoff_release(
    road_network: RoadNetwork,
    station_index: StationIndex,
) -> None:
    pickup = _pickup("fills-ev", deadline_s=100)
    boundary_dropoff = _dropoff(
        "arrives-after-station-transaction",
        arrival_time_s=60,
        station_id="S-east",
    )
    environment, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        p1_pickups=(pickup,),
        p1_dropoffs=(boundary_dropoff,),
        p1_capacity=1,
        end_time_s=80,
    )
    environment.reset(seed=12)
    environment.step(
        _actions(
            environment,
            p1=(
                ParcelDecision(
                    parcel_id=pickup.parcel_id,
                    action=ParcelAction.LOCAL,
                ),
            ),
        )
    )
    environment.step(_actions(environment, p1=()))

    third = environment.step(_actions(environment, p1=()))
    observation = third.platform_results["P1"].next_observation
    vehicle = observation.vehicles[0]
    east_queue = next(
        queue
        for queue in observation.station_queues
        if queue.station_id == "S-east"
    )

    assert environment.current_time_s == 60
    assert vehicle.status is VehicleStatus.IDLE
    assert vehicle.load_count == 0
    assert vehicle.route_stops == ()
    assert east_queue.queued_dropoff_count == 1


def test_environment_checkpoint_requires_an_episode_boundary(
    road_network: RoadNetwork,
    station_index: StationIndex,
) -> None:
    environment, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        end_time_s=20,
    )
    initial = environment.quiescent_checkpoint_state()
    assert isinstance(initial, EnvironmentCheckpoint)
    assert initial.schema_version == 3
    assert initial.episode_counter == 0
    assert initial.generated_environment_identity is False
    with pytest.raises(ValueError, match="marker must be bool"):
        replace(initial, generated_environment_identity=1)
    with pytest.raises(ValueError, match="no identity provenance"):
        replace(
            initial,
            schema_version=1,
            generated_environment_identity=True,
            serving_quality_ledger_state=None,
        )

    environment.reset(seed=3)
    with pytest.raises(RuntimeError, match="episode boundary"):
        environment.quiescent_checkpoint_state()

    terminal = environment.step(_actions(environment, p1=()))
    assert terminal.done
    assert environment.quiescent_checkpoint_state().episode_counter == 1


@pytest.mark.parametrize(
    ("updates", "message"),
    (
        ({"schema_version": 4}, "unsupported.*schema"),
        ({"episode_counter": -1}, "counter must be non-negative"),
        ({"episode_counter": True}, "counter must be non-negative"),
        (
            {"generated_environment_identity": "yes"},
            "marker must be bool",
        ),
        (
            {
                "schema_version": 1,
                "generated_environment_identity": True,
            },
            "no identity provenance",
        ),
    ),
)
def test_environment_checkpoint_revalidates_deserialized_fields(
    road_network: RoadNetwork,
    station_index: StationIndex,
    updates: Mapping[str, object],
    message: str,
) -> None:
    source, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        end_time_s=20,
    )
    checkpoint = source.quiescent_checkpoint_state()
    for field_name, value in updates.items():
        object.__setattr__(checkpoint, field_name, value)
    deserialized = pickle.loads(pickle.dumps(checkpoint))
    target, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        end_time_s=20,
    )

    with pytest.raises(ValueError, match=message):
        target.load_quiescent_checkpoint_state(deserialized)


def test_environment_checkpoint_restores_next_episode_identity_and_state(
    road_network: RoadNetwork,
    station_index: StationIndex,
) -> None:
    original, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        end_time_s=20,
    )
    original.reset(seed=5)
    terminal = original.step(_actions(original, p1=()))
    assert terminal.done
    checkpoint = original.quiescent_checkpoint_state()

    restored, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        end_time_s=20,
    )
    restored.load_quiescent_checkpoint_state(checkpoint)

    expected = original.reset(seed=9)
    actual = restored.reset(seed=9)
    assert actual == expected
    assert restored.current_frame == original.current_frame
    assert restored.current_time_s == original.current_time_s
    assert restored.clock_advance_count == original.clock_advance_count

    mismatched = replace(checkpoint, environment_id="other-environment")
    fresh, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        end_time_s=20,
    )
    with pytest.raises(ValueError, match="identity or configuration"):
        fresh.load_quiescent_checkpoint_state(mismatched)


def test_serving_quality_campaign_accumulates_across_episode_resets(
    road_network: RoadNetwork,
    station_index: StationIndex,
) -> None:
    environment, _, _, _, auctioneer = _environment(
        road_network=road_network,
        station_index=station_index,
        p1_pickups=(_pickup("pickup-1"),),
        end_time_s=20,
    )

    _run_cross_episode(environment, seed=1)
    first = environment.serving_quality
    assert first.shared_out_committed_counts_by_platform_id["P1"] == 1
    assert (
        first.served_for_others_awarded_counts_by_platform_id["P2"]
        == 1
    )

    environment.reset(seed=2)

    assert environment.serving_quality == first
    auctioneer.barrier_log.clear()
    assert environment.step(
        _actions(
            environment,
            p1=(
                ParcelDecision(
                    parcel_id="pickup-1",
                    action=ParcelAction.RELEASE,
                ),
            ),
        )
    ).done
    assert (
        environment.serving_quality
        .served_for_others_awarded_counts_by_platform_id["P2"]
        == 2
    )


def test_environment_checkpoint_round_trips_campaign_ledger_state(
    road_network: RoadNetwork,
    station_index: StationIndex,
) -> None:
    tracker = _ProtocolQualityTracker(
        ServingQualityLedger(
            platform_ids=("P1", "P2"),
            window_size=100,
            cold_start_score=0.5,
        )
    )
    source, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        p1_pickups=(_pickup("pickup-1"),),
        end_time_s=20,
        serving_quality_tracker=tracker,
    )
    _run_cross_episode(source, seed=3)
    checkpoint = source.quiescent_checkpoint_state()

    assert isinstance(
        checkpoint.serving_quality_ledger_state,
        domain_module.ServingQualityLedgerState,
    )
    restored, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        p1_pickups=(_pickup("pickup-1"),),
        end_time_s=20,
        serving_quality_tracker=tracker,
    )
    restored.load_quiescent_checkpoint_state(
        pickle.loads(pickle.dumps(checkpoint))
    )

    assert restored.serving_quality == source.serving_quality
    assert (
        restored.quiescent_checkpoint_state()
        .serving_quality_ledger_state
        == checkpoint.serving_quality_ledger_state
    )
    restored.reset(seed=4)
    assert restored.serving_quality == source.serving_quality


def test_legacy_environment_checkpoint_restores_cold_start_ledger(
    road_network: RoadNetwork,
    station_index: StationIndex,
) -> None:
    source, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        p1_pickups=(_pickup("pickup-1"),),
        end_time_s=20,
    )
    _run_cross_episode(source, seed=5)
    current = source.quiescent_checkpoint_state()
    legacy = replace(
        current,
        schema_version=2,
        serving_quality_ledger_state=None,
    )
    restored, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        p1_pickups=(_pickup("pickup-1"),),
        end_time_s=20,
    )

    restored.load_quiescent_checkpoint_state(legacy)

    assert restored.serving_quality.scores_by_platform_id == {
        "P1": 0.5,
        "P2": 0.5,
    }
    assert (
        restored.serving_quality
        .served_for_others_awarded_counts_by_platform_id["P2"]
        == 0
    )
    with pytest.raises(ValueError, match="ledger state is missing"):
        replace(current, serving_quality_ledger_state=None)


def test_environment_checkpoint_allows_monitoring_toggle(
    road_network: RoadNetwork,
    station_index: StationIndex,
) -> None:
    original, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        end_time_s=20,
        tensorboard_enabled=False,
    )
    original.reset(seed=5)
    assert original.step(_actions(original, p1=())).done
    checkpoint = original.quiescent_checkpoint_state()
    restored, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        end_time_s=20,
        tensorboard_enabled=True,
    )

    restored.load_quiescent_checkpoint_state(checkpoint)

    assert restored.reset(seed=9) == original.reset(seed=9)

    monitored_config = _config(
        end_time_s=20,
        tensorboard_enabled=True,
    )
    source_config = _config(
        end_time_s=20,
        tensorboard_enabled=False,
    )
    prebehavioral_checkpoint = replace(
        checkpoint,
        schema_version=1,
        environment_id=(
            "environment:"
            f"{source_config.snapshot_fingerprint()[:20]}"
        ),
        config_fingerprint=source_config.snapshot_fingerprint(),
        generated_environment_identity=False,
        serving_quality_ledger_state=None,
    )
    prebehavioral_restored, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        end_time_s=20,
        tensorboard_enabled=True,
        environment_id=(
            "environment:"
            f"{monitored_config.checkpoint_fingerprint()[:20]}"
        ),
        generated_environment_identity=True,
    )

    prebehavioral_restored.load_quiescent_checkpoint_state(
        prebehavioral_checkpoint
    )
    prebehavioral_observations = prebehavioral_restored.reset(seed=9)
    assert {
        observation.frame.environment_id
        for observation in prebehavioral_observations.values()
    } == {prebehavioral_checkpoint.environment_id}
    assert prebehavioral_restored.step(
        _actions(prebehavioral_restored, p1=())
    ).done
    migrated_checkpoint = (
        prebehavioral_restored.quiescent_checkpoint_state()
    )
    assert migrated_checkpoint.config_fingerprint == (
        monitored_config.checkpoint_fingerprint()
    )
    assert migrated_checkpoint.environment_id == (
        prebehavioral_checkpoint.environment_id
    )
    assert migrated_checkpoint.generated_environment_identity is True
    remigrated, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        end_time_s=20,
        tensorboard_enabled=True,
        tensorboard_flush_secs=3,
        environment_id=(
            "environment:"
            f"{monitored_config.checkpoint_fingerprint()[:20]}"
        ),
        generated_environment_identity=True,
    )

    remigrated.load_quiescent_checkpoint_state(migrated_checkpoint)

    remigrated_observations = remigrated.reset(seed=11)
    assert {
        observation.frame.environment_id
        for observation in remigrated_observations.values()
    } == {prebehavioral_checkpoint.environment_id}
    schema_one_migrated_checkpoint = replace(
        migrated_checkpoint,
        schema_version=1,
        generated_environment_identity=False,
        serving_quality_ledger_state=None,
    )
    schema_one_target, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        end_time_s=20,
        tensorboard_enabled=True,
        tensorboard_flush_secs=3,
        environment_id=(
            "environment:"
            f"{monitored_config.checkpoint_fingerprint()[:20]}"
        ),
        generated_environment_identity=True,
    )

    schema_one_target.load_quiescent_checkpoint_state(
        schema_one_migrated_checkpoint
    )

    schema_one_observations = schema_one_target.reset(seed=11)
    assert {
        observation.frame.environment_id
        for observation in schema_one_observations.values()
    } == {prebehavioral_checkpoint.environment_id}
    unrelated_schema_one_checkpoint = replace(
        schema_one_migrated_checkpoint,
        environment_id="explicit-unrelated-run",
    )
    unrelated_schema_one_target, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        end_time_s=20,
        tensorboard_enabled=True,
        tensorboard_flush_secs=3,
        environment_id=(
            "environment:"
            f"{monitored_config.checkpoint_fingerprint()[:20]}"
        ),
        generated_environment_identity=True,
    )
    with pytest.raises(ValueError, match="identity or configuration"):
        unrelated_schema_one_target.load_quiescent_checkpoint_state(
            unrelated_schema_one_checkpoint
        )
    unrelated_checkpoint = replace(
        migrated_checkpoint,
        environment_id="environment:0123456789abcdef0123",
        generated_environment_identity=False,
    )
    unrelated_target, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        end_time_s=20,
        tensorboard_enabled=True,
        tensorboard_flush_secs=3,
        environment_id=(
            "environment:"
            f"{monitored_config.checkpoint_fingerprint()[:20]}"
        ),
        generated_environment_identity=True,
    )

    with pytest.raises(ValueError, match="identity or configuration"):
        unrelated_target.load_quiescent_checkpoint_state(
            unrelated_checkpoint
        )

    legacy_fingerprints = (
        monitored_config.checkpoint_compatible_fingerprints()
        - {
            monitored_config.checkpoint_fingerprint(),
            monitored_config.snapshot_fingerprint(),
            source_config.snapshot_fingerprint(),
        }
    )
    assert len(legacy_fingerprints) == 1
    legacy_fingerprint = next(iter(legacy_fingerprints))
    legacy_checkpoint = replace(
        checkpoint,
        schema_version=1,
        environment_id=(
            "environment:"
            f"{legacy_fingerprint[:20]}"
        ),
        config_fingerprint=legacy_fingerprint,
        generated_environment_identity=False,
        serving_quality_ledger_state=None,
    )
    legacy_restored, *_ = _environment(
        road_network=road_network,
        station_index=station_index,
        end_time_s=20,
        tensorboard_enabled=True,
        environment_id=(
            "environment:"
            f"{monitored_config.checkpoint_fingerprint()[:20]}"
        ),
        generated_environment_identity=True,
    )

    legacy_restored.load_quiescent_checkpoint_state(
        legacy_checkpoint
    )
    legacy_observations = legacy_restored.reset(seed=9)
    assert {
        observation.frame.environment_id
        for observation in legacy_observations.values()
    } == {legacy_checkpoint.environment_id}
