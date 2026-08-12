from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

import networkx as nx
import pytest
import torch

from config import ExperimentConfig, FLTAMode
from env.Domain import (
    DecisionOutcomeCode,
    DecisionFrameRef,
    FrozenFederatedEmbedding,
    FrozenFederatedKnowledgeBatch,
    GeoPoint,
    OwnReleaseHistorySnapshot,
    Parcel,
    ParcelAction,
    ParcelDecisionObservation,
    ParcelStatus,
    ParcelType,
    PlatformObservation,
    PolicyDecisionContext,
    Station,
    VehicleSnapshot,
    VehicleStatus,
)
from env.Environment import Environment
from env.utils.GraphUtils import (
    Region,
    RegionIndex,
    RoadNetwork,
    StationIndex,
)
from env.utils.TaskUtils import PlatformTaskDataset
from baseline.Greedy import GreedyLocalMatcher
from flta.Auction import PaperAuctioneer, StaticServingQualityProvider
from flta.DDQN import PrivateDDQNAgent
from flta.FLTA import (
    ConfiguredAuthorizedFeatureEncoder,
    ConfiguredLocalObservationEncoder,
    FLTA,
    FLTAEnvironmentServices,
    FLTABehaviorLock,
    FLTAPlatformPolicy,
)
from flta.Privacy import (
    HMACPrivateRandomProvider,
    IdentityBidMechanism,
    PaperCrossBidder,
    PrivateParcelTokenRegistry,
    RegionOnlySanitizer,
)


class _AgentSpy:
    def __init__(self, platform_id: str) -> None:
        self.platform_id = platform_id
        self.active_federated_round_id = 0
        self.active_federated_model_version = 0
        self.activations: list[tuple[int, int]] = []
        self.calls: list[dict[str, object]] = []

    def activate_federated_version(
        self,
        *,
        federated_round_id: int,
        federated_model_version: int,
    ) -> None:
        self.active_federated_round_id = federated_round_id
        self.active_federated_model_version = federated_model_version
        self.activations.append(
            (federated_round_id, federated_model_version)
        )

    def select_action(
        self,
        *,
        local_observation: tuple[float, ...],
        own_release_history: tuple[float, ...],
        federated_embedding: tuple[float, ...],
        action_mask: tuple[bool, bool, bool],
        explore: bool,
    ) -> ParcelAction:
        self.calls.append(
            {
                "local_observation": local_observation,
                "own_release_history": own_release_history,
                "federated_embedding": federated_embedding,
                "action_mask": action_mask,
                "explore": explore,
            }
        )
        return ParcelAction(int(local_observation[0]))


class _LocalEncoderSpy:
    def __init__(
        self,
        platform_id: str,
        action_by_parcel_id: Mapping[str, ParcelAction],
        feature_dimension: int,
    ) -> None:
        self.platform_id = platform_id
        self._action_by_parcel_id = dict(action_by_parcel_id)
        self._feature_dimension = feature_dimension
        self.calls: list[tuple[str, PlatformObservation]] = []

    def encode(
        self,
        *,
        pickup: ParcelDecisionObservation,
        observation: PlatformObservation,
    ) -> tuple[float, ...]:
        self.calls.append((pickup.parcel_id, observation))
        value = float(self._action_by_parcel_id[pickup.parcel_id])
        return (value,) * self._feature_dimension

    def local_action_feasible(
        self,
        *,
        pickup: ParcelDecisionObservation,
        observation: PlatformObservation,
    ) -> bool:
        del pickup, observation
        return True


class _AuthorizedEncoderSpy:
    def __init__(
        self,
        platform_id: str,
        values_by_parcel_id: Mapping[str, tuple[float, ...]],
    ) -> None:
        self.platform_id = platform_id
        self._values_by_parcel_id = dict(values_by_parcel_id)
        self.calls: list[
            tuple[
                str,
                PlatformObservation,
                OwnReleaseHistorySnapshot,
            ]
        ] = []

    def encode(
        self,
        *,
        pickup: ParcelDecisionObservation,
        observation: PlatformObservation,
        own_release_history: OwnReleaseHistorySnapshot,
    ) -> tuple[float, ...]:
        self.calls.append(
            (
                pickup.parcel_id,
                observation,
                own_release_history,
            )
        )
        return self._values_by_parcel_id[pickup.parcel_id]


class _FederatedClientSpy:
    def __init__(
        self,
        platform_id: str,
        *,
        round_id: int = 3,
        model_version: int = 5,
        secure_aggregation_enabled: bool = False,
    ) -> None:
        self.platform_id = platform_id
        self.federation_enabled = True
        self.secure_aggregation_enabled = secure_aggregation_enabled
        self.active_round_id = round_id
        self.active_model_version = model_version
        self.has_pending_activation = False
        self.calls: list[dict[str, tuple[float, ...]]] = []

    def activate_pending(self) -> None:
        if not self.has_pending_activation:
            raise RuntimeError("no pending activation")
        self.active_round_id += 1
        self.active_model_version += 1
        self.has_pending_activation = False

    def knowledge_embeddings(
        self,
        authorized_features_by_parcel_id: Mapping[
            str,
            tuple[float, ...],
        ],
    ) -> Mapping[str, FrozenFederatedEmbedding]:
        copied = dict(authorized_features_by_parcel_id)
        self.calls.append(copied)
        return {
            parcel_id: FrozenFederatedEmbedding(
                federated_round_id=self.active_round_id,
                federated_model_version=self.active_model_version,
                values=(features[0],),
            )
            for parcel_id, features in sorted(copied.items())
        }


@dataclass
class _LocalMatcherStub:
    platform_id: str

    def plan(
        self,
        local_actions: object,
        own_shadow_state: object,
        planning: object,
    ) -> tuple[object, ...]:
        del local_actions, own_shadow_state, planning
        return ()


@dataclass
class _SanitizerStub:
    platform_id: str
    location_privacy_mode: str
    token_registry: object
    global_region_ids: frozenset[str] = frozenset(("R1",))
    calls: int = 0

    def sanitize(self, own_release_view: object) -> tuple[object, ...]:
        del own_release_view
        self.calls += 1
        return ()


@dataclass
class _BidderStub:
    platform_id: str
    bid_privacy_mode: str
    token_registry: object
    supported_region_ids: frozenset[str] = frozenset(("R1",))
    enabled: bool = True
    calls: int = 0

    def build_intents(
        self,
        public_snapshot: object,
        own_planning_state: object,
    ) -> tuple[object, ...]:
        del public_snapshot, own_planning_state
        self.calls += 1
        return ()


class _AuctioneerStub:
    def settle(
        self,
        lots: tuple[object, ...],
        verified_opaque_intents: tuple[object, ...],
        serving_quality: object,
    ) -> tuple[object, ...]:
        del lots, verified_opaque_intents, serving_quality
        return ()


class _QualityTrackerStub:
    def reset(self) -> _QualityTrackerStub:
        return self

    def snapshot(self) -> object:
        return object()

    def advance(self, **kwargs: object) -> _QualityTrackerStub:
        del kwargs
        return self


def _config(mode: FLTAMode) -> ExperimentConfig:
    base = ExperimentConfig()
    return replace(
        base,
        flta_mode=mode,
        simulation=replace(base.simulation, platform_num=2),
        federated=replace(
            base.federated,
            enabled=mode.federation_enabled,
            secure_aggregation_enabled=(
                mode.secure_aggregation_enabled
            ),
            participant_platform_ids=("P1", "P2"),
        ),
    )


def _services(
    config: ExperimentConfig,
    *,
    wrong_registry: bool = False,
    wrong_region_coverage: bool = False,
) -> FLTAEnvironmentServices:
    global_region_ids = frozenset(
        f"R{index}"
        for index in range(1, config.regions.region_count + 1)
    )
    registries = {platform_id: object() for platform_id in config.platform_ids}
    bidder_registries = (
        {platform_id: object() for platform_id in config.platform_ids}
        if wrong_registry
        else registries
    )
    return FLTAEnvironmentServices(
        mode=config.flta_mode,
        platform_ids=config.platform_ids,
        global_region_ids=global_region_ids,
        local_matchers={
            platform_id: _LocalMatcherStub(platform_id)
            for platform_id in config.platform_ids
        },
        release_sanitizers={
            platform_id: _SanitizerStub(
                platform_id=platform_id,
                location_privacy_mode=(
                    config.flta_mode.location_privacy_mode
                ),
                token_registry=registries[platform_id],
                global_region_ids=global_region_ids,
            )
            for platform_id in config.platform_ids
        },
        cross_bidders={
            platform_id: _BidderStub(
                platform_id=platform_id,
                bid_privacy_mode=config.flta_mode.bid_privacy_mode,
                token_registry=bidder_registries[platform_id],
                supported_region_ids=(
                    frozenset(("unknown-region",))
                    if wrong_region_coverage
                    and platform_id == "P1"
                    else global_region_ids
                ),
            )
            for platform_id in config.platform_ids
        },
        auctioneer=_AuctioneerStub(),
        serving_quality_provider=_QualityTrackerStub(),
    )


def _pickup(
    parcel_id: str,
    *,
    platform_id: str = "P1",
    deadline_s: int = 200,
) -> ParcelDecisionObservation:
    return ParcelDecisionObservation(
        parcel_id=parcel_id,
        origin_platform_id=platform_id,
        road_node_id=f"node-{parcel_id}",
        location=GeoPoint(longitude_deg=104.0, latitude_deg=30.7),
        region_id="R1",
        arrival_time_s=100,
        deadline_s=deadline_s,
        fare_amount=10.0,
        status=ParcelStatus.WAITING,
    )


def _observation(
    *,
    platform_id: str = "P1",
    pickups: tuple[ParcelDecisionObservation, ...] = (),
    frame_id: str = "frame-1",
) -> PlatformObservation:
    return PlatformObservation(
        frame=DecisionFrameRef(
            environment_id="env-1",
            episode_id="episode-1",
            decision_frame_id=frame_id,
            current_time_s=100,
        ),
        platform_id=platform_id,
        waiting_pickups=pickups,
        vehicles=(),
        station_queues=(),
    )


def _history(
    config: ExperimentConfig,
    platform_id: str = "P1",
) -> OwnReleaseHistorySnapshot:
    return OwnReleaseHistorySnapshot(
        platform_id=platform_id,
        schema_version=1,
        normalized_features=(
            (0.25,) * config.ddqn.release_history_dim
        ),
    )


def _authorized_values(
    config: ExperimentConfig,
    parcel_ids: tuple[str, ...],
) -> dict[str, tuple[float, ...]]:
    return {
        parcel_id: (
            float(index + 1),
            *(
                (0.0,)
                * (config.federated.shared_input_dim - 1)
            ),
        )
        for index, parcel_id in enumerate(sorted(parcel_ids))
    }


def _configured_mask_policy(
    *,
    config: ExperimentConfig,
    road_network: RoadNetwork,
) -> FLTAPlatformPolicy:
    policy = FLTAPlatformPolicy(
        platform_id="P1",
        agent=_AgentSpy("P1"),
        encoder=ConfiguredLocalObservationEncoder(
            platform_id="P1",
            config=config,
            road_network=road_network,
        ),
        step_size_s=config.simulation.step_size_s,
    )
    policy._activate(
        FLTABehaviorLock(
            environment_id="env-1",
            episode_id="episode-1",
            federated_round_id=0,
            federated_model_version=0,
            explore=False,
        )
    )
    return policy


def _mask_context(
    *,
    config: ExperimentConfig,
    observation: PlatformObservation,
) -> PolicyDecisionContext:
    return PolicyDecisionContext(
        raw_environment_observation=observation,
        own_release_history=_history(config),
        federated_knowledge=FrozenFederatedKnowledgeBatch(
            frame=observation.frame,
            platform_id="P1",
            federated_round_id=0,
            federated_model_version=0,
            embeddings_by_parcel_id={
                pickup.parcel_id: FrozenFederatedEmbedding(
                    federated_round_id=0,
                    federated_model_version=0,
                    values=(0.0,),
                )
                for pickup in observation.waiting_pickups
            },
        ),
    )


def _flta(
    mode: FLTAMode,
    actions: Mapping[str, ParcelAction],
) -> tuple[
    FLTA,
    ExperimentConfig,
    dict[str, _AgentSpy],
    dict[str, _LocalEncoderSpy],
    dict[str, _AuthorizedEncoderSpy],
    dict[str, _FederatedClientSpy],
    FLTAEnvironmentServices,
]:
    config = _config(mode)
    agents = {
        platform_id: _AgentSpy(platform_id)
        for platform_id in config.platform_ids
    }
    encoders = {
        platform_id: _LocalEncoderSpy(
            platform_id,
            actions,
            config.ddqn.local_feature_dim,
        )
        for platform_id in config.platform_ids
    }
    authorized_encoders = (
        {
            platform_id: _AuthorizedEncoderSpy(
                platform_id,
                _authorized_values(
                    config,
                    tuple(actions),
                ),
            )
            for platform_id in config.platform_ids
        }
        if mode.federation_enabled
        else {}
    )
    clients = (
        {
            platform_id: _FederatedClientSpy(
                platform_id,
                secure_aggregation_enabled=(
                    mode.secure_aggregation_enabled
                ),
            )
            for platform_id in config.platform_ids
        }
        if mode.federation_enabled
        else {}
    )
    services = _services(config)
    return (
        FLTA(
            config=config,
            ddqn_agents=agents,
            local_observation_encoders=encoders,
            authorized_feature_encoders=authorized_encoders,
            federated_clients=clients,
            environment_services=services,
        ),
        config,
        agents,
        encoders,
        authorized_encoders,
        clients,
        services,
    )


def _real_region_only_stack(
    action: ParcelAction,
) -> tuple[
    Environment,
    FLTA,
    ExperimentConfig,
    FLTAEnvironmentServices,
    dict[str, PrivateParcelTokenRegistry],
]:
    base = ExperimentConfig()
    mode = FLTAMode.REGION_NON_DP_NO_FL
    config = replace(
        base,
        flta_mode=mode,
        regions=replace(base.regions, region_count=1),
        stations=replace(base.stations, station_count=1),
        privacy=replace(
            base.privacy,
            location_landmark_count=1,
        ),
        simulation=replace(
            base.simulation,
            platform_num=2,
            start_time_s=0,
            end_time_s=60,
            step_size_s=20,
        ),
        dataset=replace(
            base.dataset,
            pickup_count_per_platform=1,
            dropoff_count_per_platform=0,
            active_regions_per_platform=1,
            pickup_window_start_s=0,
            pickup_window_duration_s=20,
            dropoff_window_start_s=0,
            dropoff_window_duration_s=20,
        ),
        parcel=replace(
            base.parcel,
            pickup_deadline_policy="fixed",
            pickup_deadline_min_s=40,
            pickup_deadline_max_s=40,
        ),
        ev=replace(
            base.ev,
            vehicles_per_platform=1,
            speed_km_per_s=0.01,
            vehicle_capacity=2,
            service_radius_km=10.0,
            dropoff_load_target=1,
        ),
        routing=replace(
            base.routing,
            candidate_ev_limit=1,
        ),
        federated=replace(
            base.federated,
            enabled=False,
            secure_aggregation_enabled=False,
            participant_platform_ids=("P1", "P2"),
        ),
    )
    config.validate()
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(
        (
            ("station", {"x": 104.0, "y": 30.7}),
            ("pickup", {"x": 104.001, "y": 30.7}),
        )
    )
    graph.add_edge("station", "pickup", length_m=100.0)
    graph.add_edge("pickup", "station", length_m=100.0)
    road_network = RoadNetwork(graph, source_cache_size=4)
    global_region_ids = frozenset(("R1",))
    region_index = RegionIndex(
        regions=(
            Region(
                region_id="R1",
                node_ids=frozenset(road_network.node_ids),
            ),
        ),
        graph_node_ids=road_network.node_ids,
    )
    station_index = StationIndex(
        stations=(
            Station(
                station_id="S1",
                region_id="R1",
                road_node_id="station",
                location=road_network.location("station"),
            ),
        ),
        road_network=road_network,
    )
    pickup = Parcel(
        parcel_id="pickup-1",
        parcel_type=ParcelType.PICKUP,
        origin_platform_id="P1",
        road_node_id="pickup",
        location=road_network.location("pickup"),
        region_id="R1",
        arrival_time_s=0,
        deadline_s=40,
        fare_amount=config.parcel.pickup_fare_amount,
        dispatch_station_id=None,
    )
    datasets = {
        "P1": PlatformTaskDataset(
            platform_id="P1",
            pickup_parcels=(pickup,),
            dropoff_parcels=(),
            active_region_ids=global_region_ids,
        ),
        "P2": PlatformTaskDataset(
            platform_id="P2",
            pickup_parcels=(),
            dropoff_parcels=(),
            active_region_ids=global_region_ids,
        ),
    }
    vehicles = {
        platform_id: (
            VehicleSnapshot(
                vehicle_id=f"{platform_id}-EV1",
                platform_id=platform_id,
                current_road_node_id="station",
                current_location=road_network.location("station"),
                status=VehicleStatus.IDLE,
                max_capacity=config.ev.vehicle_capacity,
                speed_km_per_s=config.ev.speed_km_per_s,
                service_radius_km=config.ev.service_radius_km,
                load_count=0,
                route_version=0,
                route_stops=(),
                onboard_parcel_ids=(),
                active_leg_target_stop_id=None,
                active_leg_remaining_distance_km=0.0,
            ),
        )
        for platform_id in config.platform_ids
    }
    registries = {
        platform_id: PrivateParcelTokenRegistry(
            platform_id=platform_id
        )
        for platform_id in config.platform_ids
    }
    sanitizers = {
        platform_id: RegionOnlySanitizer(
            platform_id=platform_id,
            global_region_ids=global_region_ids,
            token_registry=registries[platform_id],
            random_provider=HMACPrivateRandomProvider(
                platform_id.encode("utf-8").ljust(32, b"!")
            ),
        )
        for platform_id in config.platform_ids
    }
    bidders = {
        platform_id: PaperCrossBidder(
            platform_id=platform_id,
            supported_region_ids=global_region_ids,
            region_index=region_index,
            auction_config=config.auction,
            bid_mechanism=IdentityBidMechanism(
                platform_id=platform_id,
                random_provider=HMACPrivateRandomProvider(
                    f"bid-{platform_id}".encode("utf-8").ljust(
                        32,
                        b"!",
                    )
                ),
            ),
            own_token_registry=registries[platform_id],
        )
        for platform_id in config.platform_ids
    }
    services = FLTAEnvironmentServices(
        mode=mode,
        platform_ids=config.platform_ids,
        global_region_ids=global_region_ids,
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
    )
    agents = {
        platform_id: PrivateDDQNAgent.from_experiment_config(
            platform_id=platform_id,
            experiment_config=config,
        )
        for platform_id in config.platform_ids
    }
    with torch.no_grad():
        for agent in agents.values():
            for parameter in agent.online_network.parameters():
                parameter.zero_()
            agent.online_network.output_layer.bias[int(action)] = 1.0
    flta = FLTA(
        config=config,
        ddqn_agents=agents,
        local_observation_encoders={
            platform_id: ConfiguredLocalObservationEncoder(
                platform_id=platform_id,
                config=config,
                road_network=road_network,
            )
            for platform_id in config.platform_ids
        },
        authorized_feature_encoders={},
        federated_clients={},
        environment_services=services,
    )
    environment = Environment.from_components(
        config=config,
        road_network=road_network,
        station_index=station_index,
        platform_datasets=datasets,
        initial_vehicles=vehicles,
        environment_id="real-flta-environment",
        **services.environment_kwargs(),
    )
    return (environment, flta, config, services, registries)


@pytest.mark.parametrize("mode", tuple(FLTAMode))
def test_closed_modes_bind_complete_auction_and_federation_stack(
    mode: FLTAMode,
) -> None:
    flta, config, agents, _, _, clients, services = _flta(
        mode,
        {"pickup-1": ParcelAction.RELEASE},
    )

    lock = flta.begin_episode(
        environment_id="env-1",
        episode_id="episode-1",
        explore=False,
    )

    assert services.mode is mode
    assert set(services.release_sanitizers) == set(config.platform_ids)
    assert set(services.cross_bidders) == set(config.platform_ids)
    assert bool(clients) is mode.federation_enabled
    assert lock.federated_model_version == (
        5 if mode.federation_enabled else 0
    )
    assert all(agent.activations for agent in agents.values())


@pytest.mark.parametrize(
    ("action", "expected_outcome"),
    (
        (ParcelAction.WAIT, DecisionOutcomeCode.WAIT_CONTINUES),
        (ParcelAction.RELEASE, DecisionOutcomeCode.RELEASE_PENDING),
    ),
)
def test_real_flta_environment_only_auctions_release_and_skips_origin(
    action: ParcelAction,
    expected_outcome: DecisionOutcomeCode,
) -> None:
    environment, flta, config, services, registries = (
        _real_region_only_stack(action)
    )
    observations = environment.reset(seed=17)
    frame = observations["P1"].frame
    flta.begin_episode(
        environment_id=frame.environment_id,
        episode_id=frame.episode_id,
        explore=False,
    )
    action_batches = {
        platform_id: flta.policy_for(platform_id).decide(
            flta.build_context(
                observation=observation,
                own_release_history=_history(
                    config,
                    platform_id,
                ),
            )
        )
        for platform_id, observation in observations.items()
    }

    result = environment.step(action_batches)

    assert action_batches["P1"].decisions[0].action is action
    assert (
        result.platform_results["P1"]
        .decision_outcomes[0]
        .outcome_code
        is expected_outcome
    )
    p1_bidder = services.cross_bidders["P1"]
    p2_bidder = services.cross_bidders["P2"]
    if action is ParcelAction.WAIT:
        assert registries["P1"].registered_token_count == 0
        assert p1_bidder.generated_intent_count == 0
        assert p2_bidder.generated_intent_count == 0
        assert (
            result.platform_results["P2"]
            .serving_assignment_receipts
            == ()
        )
    else:
        assert registries["P1"].registered_token_count == 1
        assert p1_bidder.generated_intent_count == 0
        assert p2_bidder.generated_intent_count == 1
        assert len(
            result.platform_results["P2"]
            .serving_assignment_receipts
        ) == 1


def test_three_ddqn_actions_map_exactly_and_use_per_parcel_knowledge() -> None:
    actions = {
        "pickup-local": ParcelAction.LOCAL,
        "pickup-wait": ParcelAction.WAIT,
        "pickup-release": ParcelAction.RELEASE,
    }
    (
        flta,
        config,
        agents,
        encoders,
        authorized_encoders,
        clients,
        services,
    ) = _flta(
        FLTAMode.PRIVATE_DP_FL_MASKED,
        actions,
    )
    observation = _observation(
        pickups=(
            _pickup("pickup-release", deadline_s=230),
            _pickup("pickup-local", deadline_s=210),
            _pickup("pickup-wait", deadline_s=220),
        )
    )
    flta.begin_episode(
        environment_id="env-1",
        episode_id="episode-1",
        explore=False,
    )
    context = flta.build_context(
        observation=observation,
        own_release_history=_history(config),
    )

    batch = flta.policy_for("P1").decide(context)

    assert tuple(
        (decision.parcel_id, decision.action)
        for decision in batch.decisions
    ) == (
        ("pickup-local", ParcelAction.LOCAL),
        ("pickup-wait", ParcelAction.WAIT),
        ("pickup-release", ParcelAction.RELEASE),
    )
    assert tuple(call[0] for call in encoders["P1"].calls) == (
        "pickup-local",
        "pickup-wait",
        "pickup-release",
    )
    assert all(
        call[1].platform_id == "P1"
        for call in encoders["P1"].calls
    )
    assert clients["P1"].calls == [
        _authorized_values(
            config,
            tuple(actions),
        )
    ]
    assert all(
        call[1].platform_id == "P1"
        and call[2].platform_id == "P1"
        for call in authorized_encoders["P1"].calls
    )
    received_embeddings = [
        call["federated_embedding"]
        for call in agents["P1"].calls
    ]
    assert received_embeddings == [
        context.federated_knowledge.embedding_for(parcel_id).values
        for parcel_id in (
            "pickup-local",
            "pickup-wait",
            "pickup-release",
        )
    ]
    assert all(
        call["own_release_history"]
        == ()
        for call in agents["P1"].calls
    )
    assert all(
        call["action_mask"] == (True, True, True)
        for call in agents["P1"].calls
    )
    assert all(
        sanitizer.calls == 0
        for sanitizer in services.release_sanitizers.values()
    )
    assert all(
        bidder.calls == 0
        for bidder in services.cross_bidders.values()
    )


def test_no_fl_mode_uses_neutral_knowledge_without_authorized_features() -> None:
    flta, config, _, _, _, _, _ = _flta(
        FLTAMode.PRIVATE_DP_NO_FL,
        {"pickup-1": ParcelAction.WAIT},
    )
    observation = _observation(pickups=(_pickup("pickup-1"),))
    flta.begin_episode(
        environment_id="env-1",
        episode_id="episode-1",
        explore=False,
    )

    context = flta.build_context(
        observation=observation,
        own_release_history=_history(config),
    )

    embedding = context.federated_knowledge.embedding_for("pickup-1")
    assert embedding.federated_round_id == 0
    assert embedding.federated_model_version == 0
    assert set(embedding.values) == {0.0}


def test_episode_behavior_version_is_frozen_and_drift_fails_closed() -> None:
    flta, config, _, _, _, clients, _ = _flta(
        FLTAMode.PRIVATE_DP_FL_CLEAR,
        {"pickup-1": ParcelAction.WAIT},
    )
    observation = _observation(pickups=(_pickup("pickup-1"),))
    lock = flta.begin_episode(
        environment_id="env-1",
        episode_id="episode-1",
        explore=False,
    )
    first = flta.build_context(
        observation=observation,
        own_release_history=_history(config),
    )
    clients["P1"].active_model_version += 1

    with pytest.raises(RuntimeError, match="changed during episode"):
        flta.build_context(
            observation=observation,
            own_release_history=_history(config),
        )
    with pytest.raises(RuntimeError, match="already active"):
        flta.begin_episode(
            environment_id="env-1",
            episode_id="episode-1",
            explore=False,
        )
    assert first.federated_knowledge.federated_model_version == (
        lock.federated_model_version
    )


def test_mixed_client_versions_abort_before_any_agent_activation() -> None:
    flta, _, agents, _, _, clients, _ = _flta(
        FLTAMode.PRIVATE_DP_FL_CLEAR,
        {"pickup-1": ParcelAction.WAIT},
    )
    clients["P2"].active_model_version = 6

    with pytest.raises(ValueError, match="same active"):
        flta.begin_episode(
            environment_id="env-1",
            episode_id="episode-1",
            explore=False,
        )

    assert all(not agent.activations for agent in agents.values())


def test_pending_federated_activation_is_preflighted_before_mutation() -> None:
    flta, _, agents, _, _, clients, _ = _flta(
        FLTAMode.PRIVATE_DP_FL_CLEAR,
        {"pickup-1": ParcelAction.WAIT},
    )
    for client in clients.values():
        client.has_pending_activation = True
        client.pending_round_id = 4
        client.pending_model_version = 6
    agents["P1"].active_federated_model_version = 7

    with pytest.raises(ValueError, match="move backward"):
        flta.begin_episode(
            environment_id="env-1",
            episode_id="episode-1",
            explore=False,
        )

    assert all(client.active_model_version == 5 for client in clients.values())
    assert all(client.has_pending_activation for client in clients.values())
    assert all(not agent.activations for agent in agents.values())


def test_pending_federated_knowledge_activates_only_at_episode_start() -> None:
    flta, _, agents, _, _, clients, _ = _flta(
        FLTAMode.PRIVATE_DP_FL_CLEAR,
        {"pickup-1": ParcelAction.WAIT},
    )
    for client in clients.values():
        client.has_pending_activation = True
        client.pending_round_id = 4
        client.pending_model_version = 6

    lock = flta.begin_episode(
        environment_id="env-1",
        episode_id="episode-1",
        explore=False,
    )

    assert (
        lock.federated_round_id,
        lock.federated_model_version,
    ) == (4, 6)
    assert all(
        agent.activations == [(4, 6)]
        for agent in agents.values()
    )
    assert all(
        not client.has_pending_activation
        for client in clients.values()
    )


def test_authorized_feature_encoder_receives_only_own_platform_state() -> None:
    flta, config, _, _, authorized_encoders, _, _ = _flta(
        FLTAMode.PRIVATE_DP_FL_CLEAR,
        {"pickup-1": ParcelAction.WAIT},
    )
    observation = _observation(pickups=(_pickup("pickup-1"),))
    flta.begin_episode(
        environment_id="env-1",
        episode_id="episode-1",
        explore=False,
    )
    flta.build_context(
        observation=observation,
        own_release_history=_history(config),
    )

    assert len(authorized_encoders["P1"].calls) == 1
    assert authorized_encoders["P2"].calls == []
    _, received_observation, received_history = (
        authorized_encoders["P1"].calls[0]
    )
    assert received_observation.platform_id == "P1"
    assert received_history.platform_id == "P1"


def test_production_feature_encoders_are_dimensioned_and_platform_private() -> None:
    config = _config(FLTAMode.PRIVATE_DP_FL_MASKED)
    pickup = replace(
        _pickup("pickup-1"),
        arrival_time_s=config.simulation.start_time_s,
        deadline_s=config.simulation.start_time_s + 100,
    )
    observation = replace(
        _observation(pickups=(pickup,)),
        frame=replace(
            _observation().frame,
            current_time_s=config.simulation.start_time_s,
        ),
    )
    history = _history(config)
    graph = nx.MultiDiGraph()
    graph.add_node(
        "node-pickup-1",
        x=104.0,
        y=30.7,
    )
    local_encoder = ConfiguredLocalObservationEncoder(
        platform_id="P1",
        config=config,
        road_network=RoadNetwork(graph, source_cache_size=2),
    )
    authorized_encoder = ConfiguredAuthorizedFeatureEncoder(
        platform_id="P1",
        config=config,
    )

    local = local_encoder.encode(
        pickup=observation.waiting_pickups[0],
        observation=observation,
    )
    authorized = authorized_encoder.encode(
        pickup=observation.waiting_pickups[0],
        observation=observation,
        own_release_history=history,
    )

    assert len(local) == config.ddqn.local_feature_dim
    assert len(authorized) == config.federated.shared_input_dim
    assert all(value == value for value in (*local, *authorized))
    with pytest.raises(ValueError, match="identities"):
        authorized_encoder.encode(
            pickup=observation.waiting_pickups[0],
            observation=observation,
            own_release_history=_history(config, "P2"),
        )


def test_standalone_local_encoder_only_exposes_the_fixed_five_attributes() -> None:
    config = _config(FLTAMode.PRIVATE_DP_FL_MASKED)
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(
        (
            ("start", {"x": 104.0, "y": 30.7}),
            ("near", {"x": 104.001, "y": 30.7}),
            ("far", {"x": 104.01, "y": 30.7}),
        )
    )
    graph.add_edge("start", "near", length_m=100.0)
    graph.add_edge("near", "far", length_m=900.0)
    road_network = RoadNetwork(graph, source_cache_size=4)
    now = config.simulation.start_time_s
    near = replace(
        _pickup("near"),
        road_node_id="near",
        location=road_network.location("near"),
        arrival_time_s=now,
        deadline_s=now + 900,
    )
    far = replace(
        _pickup("far"),
        road_node_id="far",
        location=road_network.location("far"),
        arrival_time_s=now,
        deadline_s=now + 900,
    )
    vehicle = VehicleSnapshot(
        vehicle_id="P1-EV1",
        platform_id="P1",
        current_road_node_id="start",
        current_location=road_network.location("start"),
        status=VehicleStatus.IDLE,
        max_capacity=config.ev.vehicle_capacity,
        speed_km_per_s=config.ev.speed_km_per_s,
        service_radius_km=config.ev.service_radius_km,
        load_count=0,
        route_version=0,
        route_stops=(),
        onboard_parcel_ids=(),
        active_leg_target_stop_id=None,
        active_leg_remaining_distance_km=0.0,
    )
    observation = PlatformObservation(
        frame=DecisionFrameRef(
            environment_id="env-1",
            episode_id="episode-1",
            decision_frame_id="frame-1",
            current_time_s=now,
        ),
        platform_id="P1",
        waiting_pickups=(near, far),
        vehicles=(vehicle,),
        station_queues=(),
    )
    encoder = ConfiguredLocalObservationEncoder(
        platform_id="P1",
        config=config,
        road_network=road_network,
    )

    near_features = encoder.encode(
        pickup=near,
        observation=observation,
    )
    far_features = encoder.encode(
        pickup=far,
        observation=observation,
    )

    assert near_features == far_features == (0.0, 1.0, 0.0, 0.0, 1.0)


def test_action_mask_disables_local_without_an_exact_private_route() -> None:
    config = _config(FLTAMode.PRIVATE_DP_NO_FL)
    now = config.simulation.start_time_s
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(
        (
            ("start", {"x": 104.0, "y": 30.7}),
            ("pickup", {"x": 104.001, "y": 30.7}),
        )
    )
    road_network = RoadNetwork(graph, source_cache_size=2)
    pickup = replace(
        _pickup("pickup-1"),
        road_node_id="pickup",
        location=road_network.location("pickup"),
        arrival_time_s=now,
        deadline_s=now + 2 * config.simulation.step_size_s,
    )
    vehicle = VehicleSnapshot(
        vehicle_id="P1-EV1",
        platform_id="P1",
        current_road_node_id="start",
        current_location=road_network.location("start"),
        status=VehicleStatus.IDLE,
        max_capacity=config.ev.vehicle_capacity,
        speed_km_per_s=config.ev.speed_km_per_s,
        service_radius_km=config.ev.service_radius_km,
        load_count=0,
        route_version=0,
        route_stops=(),
        onboard_parcel_ids=(),
        active_leg_target_stop_id=None,
        active_leg_remaining_distance_km=0.0,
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
        vehicles=(vehicle,),
        station_queues=(),
    )

    states = _configured_mask_policy(
        config=config,
        road_network=road_network,
    ).encode_states(_mask_context(config=config, observation=observation))

    assert states["pickup-1"].action_mask == (False, True, True)


def test_action_mask_disables_wait_and_release_near_deadline() -> None:
    config = _config(FLTAMode.PRIVATE_DP_NO_FL)
    now = config.simulation.start_time_s
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(
        (
            ("start", {"x": 104.0, "y": 30.7}),
            ("pickup", {"x": 104.001, "y": 30.7}),
        )
    )
    graph.add_edge("start", "pickup", length_m=10.0)
    road_network = RoadNetwork(graph, source_cache_size=2)
    pickup = replace(
        _pickup("pickup-1"),
        road_node_id="pickup",
        location=road_network.location("pickup"),
        arrival_time_s=now,
        deadline_s=now + config.simulation.step_size_s - 1,
    )
    vehicle = VehicleSnapshot(
        vehicle_id="P1-EV1",
        platform_id="P1",
        current_road_node_id="start",
        current_location=road_network.location("start"),
        status=VehicleStatus.IDLE,
        max_capacity=config.ev.vehicle_capacity,
        speed_km_per_s=config.ev.speed_km_per_s,
        service_radius_km=config.ev.service_radius_km,
        load_count=0,
        route_version=0,
        route_stops=(),
        onboard_parcel_ids=(),
        active_leg_target_stop_id=None,
        active_leg_remaining_distance_km=0.0,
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
        vehicles=(vehicle,),
        station_queues=(),
    )

    states = _configured_mask_policy(
        config=config,
        road_network=road_network,
    ).encode_states(_mask_context(config=config, observation=observation))

    assert states["pickup-1"].action_mask == (True, False, True)


def test_action_mask_allows_three_actions_for_a_normal_private_pickup() -> None:
    config = _config(FLTAMode.PRIVATE_DP_NO_FL)
    now = config.simulation.start_time_s
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(
        (
            ("start", {"x": 104.0, "y": 30.7}),
            ("pickup", {"x": 104.001, "y": 30.7}),
        )
    )
    graph.add_edge("start", "pickup", length_m=10.0)
    road_network = RoadNetwork(graph, source_cache_size=2)
    pickup = replace(
        _pickup("pickup-1"),
        road_node_id="pickup",
        location=road_network.location("pickup"),
        arrival_time_s=now,
        deadline_s=now + 2 * config.simulation.step_size_s,
    )
    vehicle = VehicleSnapshot(
        vehicle_id="P1-EV1",
        platform_id="P1",
        current_road_node_id="start",
        current_location=road_network.location("start"),
        status=VehicleStatus.IDLE,
        max_capacity=config.ev.vehicle_capacity,
        speed_km_per_s=config.ev.speed_km_per_s,
        service_radius_km=config.ev.service_radius_km,
        load_count=0,
        route_version=0,
        route_stops=(),
        onboard_parcel_ids=(),
        active_leg_target_stop_id=None,
        active_leg_remaining_distance_km=0.0,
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
        vehicles=(vehicle,),
        station_queues=(),
    )

    states = _configured_mask_policy(
        config=config,
        road_network=road_network,
    ).encode_states(_mask_context(config=config, observation=observation))

    assert states["pickup-1"].action_mask == (True, True, True)


def test_action_mask_cannot_use_another_platform_vehicle() -> None:
    config = _config(FLTAMode.PRIVATE_DP_NO_FL)
    now = config.simulation.start_time_s
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(
        (
            ("start", {"x": 104.0, "y": 30.7}),
            ("pickup", {"x": 104.001, "y": 30.7}),
        )
    )
    graph.add_edge("start", "pickup", length_m=10.0)
    road_network = RoadNetwork(graph, source_cache_size=2)
    pickup = replace(
        _pickup("pickup-1"),
        road_node_id="pickup",
        location=road_network.location("pickup"),
        arrival_time_s=now,
        deadline_s=now + 2 * config.simulation.step_size_s,
    )
    other_vehicle = VehicleSnapshot(
        vehicle_id="P2-EV1",
        platform_id="P2",
        current_road_node_id="start",
        current_location=road_network.location("start"),
        status=VehicleStatus.IDLE,
        max_capacity=config.ev.vehicle_capacity,
        speed_km_per_s=config.ev.speed_km_per_s,
        service_radius_km=config.ev.service_radius_km,
        load_count=0,
        route_version=0,
        route_stops=(),
        onboard_parcel_ids=(),
        active_leg_target_stop_id=None,
        active_leg_remaining_distance_km=0.0,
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
        vehicles=(),
        station_queues=(),
    )
    other_observation = PlatformObservation(
        frame=observation.frame,
        platform_id="P2",
        waiting_pickups=(),
        vehicles=(other_vehicle,),
        station_queues=(),
    )
    assert other_observation.vehicles == (other_vehicle,)

    states = _configured_mask_policy(
        config=config,
        road_network=road_network,
    ).encode_states(_mask_context(config=config, observation=observation))

    assert states["pickup-1"].action_mask == (False, True, True)


def test_action_mask_aborts_a_parcel_with_no_legal_action() -> None:
    config = _config(FLTAMode.PRIVATE_DP_NO_FL)
    now = config.simulation.start_time_s
    graph = nx.MultiDiGraph()
    graph.add_node("pickup", x=104.001, y=30.7)
    road_network = RoadNetwork(graph, source_cache_size=2)
    pickup = replace(
        _pickup("pickup-1"),
        road_node_id="pickup",
        location=road_network.location("pickup"),
        arrival_time_s=now,
        deadline_s=now + config.simulation.step_size_s - 1,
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
        vehicles=(),
        station_queues=(),
    )

    states = _configured_mask_policy(
        config=config,
        road_network=road_network,
    ).encode_states(_mask_context(config=config, observation=observation))

    assert states["pickup-1"].action_mask == (False, False, True)


def test_authorized_context_uses_region_time_fare_and_urgency_only() -> None:
    config = _config(FLTAMode.PRIVATE_DP_FL_MASKED)
    start = config.simulation.start_time_s
    pickup = replace(
        _pickup("pickup-1"),
        arrival_time_s=start,
        deadline_s=start + config.parcel.pickup_deadline_max_s,
    )
    initial = PlatformObservation(
        frame=DecisionFrameRef(
            environment_id="env-1",
            episode_id="episode-1",
            decision_frame_id="frame-1",
            current_time_s=start,
        ),
        platform_id="P1",
        waiting_pickups=(pickup,),
        vehicles=(),
        station_queues=(),
    )
    same_bucket = replace(
        initial,
        frame=replace(
            initial.frame,
            decision_frame_id="frame-2",
            current_time_s=(
                start
                + config.federated.authorized_time_bucket_size_s
                - 1
            ),
        ),
    )
    next_bucket = replace(
        initial,
        frame=replace(
            initial.frame,
            decision_frame_id="frame-3",
            current_time_s=(
                start
                + config.federated.authorized_time_bucket_size_s
            ),
        ),
    )
    encoder = ConfiguredAuthorizedFeatureEncoder(
        platform_id="P1",
        config=config,
    )
    history = _history(config)

    initial_features = encoder.encode(
        pickup=pickup,
        observation=initial,
        own_release_history=history,
    )
    same_features = encoder.encode(
        pickup=pickup,
        observation=same_bucket,
        own_release_history=history,
    )
    next_features = encoder.encode(
        pickup=pickup,
        observation=next_bucket,
        own_release_history=history,
    )

    assert initial_features == (0.0, 0.0, 1.0, 0.0)
    assert same_features[0] == initial_features[0]
    assert same_features[1] > initial_features[1]
    assert same_features[2] == initial_features[2]
    assert same_features[3] > initial_features[3]
    assert next_features[1] > same_features[1]


def test_services_reject_mismatched_origin_registry_and_privacy_mode() -> None:
    config = _config(FLTAMode.PRIVATE_DP_FL_MASKED)

    with pytest.raises(ValueError, match="token registry"):
        _services(config, wrong_registry=True)
    with pytest.raises(ValueError, match="global Region"):
        _services(config, wrong_region_coverage=True)

    with pytest.raises(ValueError, match="location privacy mode"):
        FLTAEnvironmentServices(
            mode=config.flta_mode,
            platform_ids=config.platform_ids,
            global_region_ids=frozenset(
                f"R{index}"
                for index in range(
                    1,
                    config.regions.region_count + 1,
                )
            ),
            local_matchers={
                platform_id: _LocalMatcherStub(platform_id)
                for platform_id in config.platform_ids
            },
            release_sanitizers={
                platform_id: _SanitizerStub(
                    platform_id,
                    "region_only",
                    object(),
                )
                for platform_id in config.platform_ids
            },
            cross_bidders={
                platform_id: _BidderStub(
                    platform_id,
                    "dp",
                    object(),
                )
                for platform_id in config.platform_ids
            },
            auctioneer=_AuctioneerStub(),
            serving_quality_provider=_QualityTrackerStub(),
        )


def test_flta_rejects_client_masking_capability_outside_selected_mode() -> None:
    (
        _,
        config,
        agents,
        local_encoders,
        authorized_encoders,
        clients,
        services,
    ) = _flta(
        FLTAMode.PRIVATE_DP_FL_MASKED,
        {"pickup-1": ParcelAction.WAIT},
    )
    clients["P1"].secure_aggregation_enabled = False

    with pytest.raises(ValueError, match="client capability"):
        FLTA(
            config=config,
            ddqn_agents=agents,
            local_observation_encoders=local_encoders,
            authorized_feature_encoders=authorized_encoders,
            federated_clients=clients,
            environment_services=services,
        )


class _ScriptedAgent:
    def __init__(
        self,
        platform_id: str,
        actions: tuple[ParcelAction, ...],
    ) -> None:
        self.platform_id = platform_id
        self.active_federated_round_id = 0
        self.active_federated_model_version = 0
        self._actions = list(actions)
        self.calls: list[dict[str, object]] = []

    def activate_federated_version(
        self,
        *,
        federated_round_id: int,
        federated_model_version: int,
    ) -> None:
        self.active_federated_round_id = federated_round_id
        self.active_federated_model_version = federated_model_version

    def select_action(
        self,
        *,
        local_observation: tuple[float, ...],
        own_release_history: tuple[float, ...],
        federated_embedding: tuple[float, ...],
        action_mask: tuple[bool, bool, bool],
        explore: bool,
    ) -> ParcelAction:
        del explore
        if not self._actions:
            raise AssertionError("scripted agent has no action left")
        action = self._actions.pop(0)
        if not action_mask[int(action)]:
            raise AssertionError("scripted agent received an illegal action")
        self.calls.append(
            {
                "local_observation": local_observation,
                "own_release_history": own_release_history,
                "federated_embedding": federated_embedding,
                "action_mask": action_mask,
            }
        )
        return action


def _complete_road_network(*node_ids: str) -> RoadNetwork:
    graph = nx.MultiDiGraph()
    for index, node_id in enumerate(node_ids):
        graph.add_node(
            node_id,
            x=104.0 + index * 0.001,
            y=30.7,
        )
    for source in node_ids:
        for target in node_ids:
            if source != target:
                graph.add_edge(source, target, length_m=100.0)
    return RoadNetwork(graph, source_cache_size=8)


def _sequential_vehicle(
    road_network: RoadNetwork,
    *,
    max_capacity: int,
) -> VehicleSnapshot:
    return VehicleSnapshot(
        vehicle_id="P1-EV1",
        platform_id="P1",
        current_road_node_id="start",
        current_location=road_network.location("start"),
        status=VehicleStatus.IDLE,
        max_capacity=max_capacity,
        speed_km_per_s=0.02,
        service_radius_km=20.0,
        load_count=0,
        route_version=0,
        route_stops=(),
        onboard_parcel_ids=(),
        active_leg_target_stop_id=None,
        active_leg_remaining_distance_km=0.0,
    )


def _sequential_pickup(
    road_network: RoadNetwork,
    *,
    parcel_id: str,
    deadline_offset_s: int,
    now: int,
) -> ParcelDecisionObservation:
    return ParcelDecisionObservation(
        parcel_id=parcel_id,
        origin_platform_id="P1",
        road_node_id=parcel_id,
        location=road_network.location(parcel_id),
        region_id="R1",
        arrival_time_s=now,
        deadline_s=now + deadline_offset_s,
        fare_amount=10.0,
        status=ParcelStatus.WAITING,
    )


def _sequential_policy(
    *,
    config: ExperimentConfig,
    road_network: RoadNetwork,
    actions: tuple[ParcelAction, ...],
) -> tuple[FLTAPlatformPolicy, _ScriptedAgent]:
    agent = _ScriptedAgent("P1", actions)
    policy = FLTAPlatformPolicy(
        platform_id="P1",
        agent=agent,
        encoder=ConfiguredLocalObservationEncoder(
            platform_id="P1",
            config=config,
            road_network=road_network,
        ),
        step_size_s=config.simulation.step_size_s,
    )
    policy._activate(
        FLTABehaviorLock(
            environment_id="env-1",
            episode_id="episode-1",
            federated_round_id=0,
            federated_model_version=0,
            explore=False,
        )
    )
    return policy, agent


def test_sequential_policy_emits_the_exact_six_dimensional_state() -> None:
    config = _config(FLTAMode.PRIVATE_DP_NO_FL)
    now = config.simulation.start_time_s
    road_network = _complete_road_network("start", "early", "late")
    early = _sequential_pickup(
        road_network,
        parcel_id="early",
        deadline_offset_s=450,
        now=now,
    )
    late = _sequential_pickup(
        road_network,
        parcel_id="late",
        deadline_offset_s=900,
        now=now,
    )
    observation = PlatformObservation(
        frame=DecisionFrameRef(
            environment_id="env-1",
            episode_id="episode-1",
            decision_frame_id="frame-1",
            current_time_s=now,
        ),
        platform_id="P1",
        waiting_pickups=(late, early),
        vehicles=(_sequential_vehicle(road_network, max_capacity=2),),
        station_queues=(),
    )
    policy, agent = _sequential_policy(
        config=config,
        road_network=road_network,
        actions=(ParcelAction.WAIT, ParcelAction.WAIT),
    )

    policy.decide(_mask_context(config=config, observation=observation))

    first = agent.calls[0]
    assert first["local_observation"] == pytest.approx(
        (0.0, 1.0, 0.5, 0.25, 0.5)
    )
    assert first["own_release_history"] == ()
    assert first["federated_embedding"] == (0.0,)


def test_bootstrap_states_cover_every_waiting_parcel_for_multi_wait_replay() -> None:
    config = _config(FLTAMode.PRIVATE_DP_NO_FL)
    now = config.simulation.start_time_s
    road_network = _complete_road_network("start", "first", "second")
    first = _sequential_pickup(
        road_network,
        parcel_id="first",
        deadline_offset_s=450,
        now=now,
    )
    second = _sequential_pickup(
        road_network,
        parcel_id="second",
        deadline_offset_s=900,
        now=now,
    )
    observation = PlatformObservation(
        frame=DecisionFrameRef(
            environment_id="env-1",
            episode_id="episode-1",
            decision_frame_id="frame-1",
            current_time_s=now,
        ),
        platform_id="P1",
        waiting_pickups=(second, first),
        vehicles=(_sequential_vehicle(road_network, max_capacity=3),),
        station_queues=(),
    )
    policy, _ = _sequential_policy(
        config=config,
        road_network=road_network,
        actions=(),
    )

    states = policy.encode_states(_mask_context(config=config, observation=observation))

    assert tuple(states) == ("first", "second")
    assert states["first"].action_mask == (True, True, True)
    assert states["second"].action_mask == (True, True, True)
    # First parcel is modelled as WAIT only for this bootstrap construction.
    assert states["first"].local_observation[4] == pytest.approx(2 / 5)
    assert states["second"].local_observation[4] == pytest.approx(1 / 4)


def test_sequential_components_are_isolated_and_never_use_other_platform_fleet() -> None:
    config = _config(FLTAMode.PRIVATE_DP_NO_FL)
    now = config.simulation.start_time_s
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(
        (
            ("start-a", {"x": 104.0, "y": 30.7}),
            ("a", {"x": 104.001, "y": 30.7}),
            ("start-b", {"x": 104.01, "y": 30.7}),
            ("b", {"x": 104.011, "y": 30.7}),
        )
    )
    graph.add_edge("start-a", "a", length_m=100.0)
    graph.add_edge("start-b", "b", length_m=100.0)
    road_network = RoadNetwork(graph, source_cache_size=8)
    a = _sequential_pickup(
        road_network,
        parcel_id="a",
        deadline_offset_s=450,
        now=now,
    )
    b = _sequential_pickup(
        road_network,
        parcel_id="b",
        deadline_offset_s=900,
        now=now,
    )
    own_vehicle = replace(
        _sequential_vehicle(
            _complete_road_network("start", "placeholder"),
            max_capacity=2,
        ),
        vehicle_id="P1-EV1",
        current_road_node_id="start-a",
        current_location=road_network.location("start-a"),
    )
    observation = PlatformObservation(
        frame=DecisionFrameRef(
            environment_id="env-1",
            episode_id="episode-1",
            decision_frame_id="frame-1",
            current_time_s=now,
        ),
        platform_id="P1",
        waiting_pickups=(a, b),
        vehicles=(own_vehicle,),
        station_queues=(),
    )
    policy, agent = _sequential_policy(
        config=config,
        road_network=road_network,
        actions=(ParcelAction.WAIT, ParcelAction.WAIT),
    )

    policy.decide(_mask_context(config=config, observation=observation))

    # b is unreachable by P1.  It cannot join a's component or alter its Ubar.
    assert agent.calls[0]["local_observation"] == pytest.approx(
        (0.0, 1.0, 0.5, 0.5, 1 / 3)
    )
    assert agent.calls[1]["action_mask"] == (False, True, True)


def test_local_shadow_reuses_capacity_and_recomputes_resource_pressure() -> None:
    config = _config(FLTAMode.PRIVATE_DP_NO_FL)
    now = config.simulation.start_time_s
    road_network = _complete_road_network("start", "first", "second")
    first = _sequential_pickup(
        road_network,
        parcel_id="first",
        deadline_offset_s=450,
        now=now,
    )
    second = _sequential_pickup(
        road_network,
        parcel_id="second",
        deadline_offset_s=900,
        now=now,
    )
    observation = PlatformObservation(
        frame=DecisionFrameRef(
            environment_id="env-1",
            episode_id="episode-1",
            decision_frame_id="frame-1",
            current_time_s=now,
        ),
        platform_id="P1",
        waiting_pickups=(second, first),
        vehicles=(_sequential_vehicle(road_network, max_capacity=3),),
        station_queues=(),
    )
    policy, agent = _sequential_policy(
        config=config,
        road_network=road_network,
        actions=(ParcelAction.LOCAL, ParcelAction.LOCAL),
    )

    batch = policy.decide(_mask_context(config=config, observation=observation))

    assert tuple(decision.action for decision in batch.decisions) == (
        ParcelAction.LOCAL,
        ParcelAction.LOCAL,
    )
    assert agent.calls[0]["local_observation"][4] == pytest.approx(2 / 5)
    assert agent.calls[1]["local_observation"][4] == pytest.approx(1 / 3)
    assert agent.calls[1]["action_mask"][0] is True
    assert observation.frame.current_time_s == now
    assert observation.vehicles[0].route_stops == ()


def test_wait_and_release_remove_demand_without_consuming_a_shadow_slot() -> None:
    config = _config(FLTAMode.PRIVATE_DP_NO_FL)
    now = config.simulation.start_time_s
    road_network = _complete_road_network("start", "one", "two", "three")
    pickups = tuple(
        _sequential_pickup(
            road_network,
            parcel_id=parcel_id,
            deadline_offset_s=offset,
            now=now,
        )
        for parcel_id, offset in (("one", 300), ("two", 600), ("three", 900))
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
        vehicles=(_sequential_vehicle(road_network, max_capacity=3),),
        station_queues=(),
    )
    policy, agent = _sequential_policy(
        config=config,
        road_network=road_network,
        actions=(ParcelAction.WAIT, ParcelAction.RELEASE, ParcelAction.WAIT),
    )

    policy.decide(_mask_context(config=config, observation=observation))

    assert [call["local_observation"][4] for call in agent.calls] == pytest.approx(
        (1 / 2, 2 / 5, 1 / 4)
    )


def test_release_stays_legal_at_the_wait_deadline_and_frame_does_not_advance() -> None:
    config = _config(FLTAMode.PRIVATE_DP_NO_FL)
    now = config.simulation.start_time_s
    road_network = _complete_road_network("start", "urgent")
    urgent = _sequential_pickup(
        road_network,
        parcel_id="urgent",
        deadline_offset_s=config.simulation.step_size_s - 1,
        now=now,
    )
    observation = PlatformObservation(
        frame=DecisionFrameRef(
            environment_id="env-1",
            episode_id="episode-1",
            decision_frame_id="frame-1",
            current_time_s=now,
        ),
        platform_id="P1",
        waiting_pickups=(urgent,),
        vehicles=(),
        station_queues=(),
    )
    policy, agent = _sequential_policy(
        config=config,
        road_network=road_network,
        actions=(ParcelAction.RELEASE,),
    )

    result = policy.decide(_mask_context(config=config, observation=observation))

    assert result.decisions[0].action is ParcelAction.RELEASE
    assert agent.calls[0]["action_mask"] == (False, False, True)
    assert result.frame.current_time_s == now
