"""Lean regression tests for item-level DDQN credit contracts."""

from __future__ import annotations

from dataclasses import replace

import networkx as nx
import pytest
from torch import nn

from artifact_schema import DDQN_CHECKPOINT_SCHEMA_VERSION, MECHANISM_LINEAGE
from config import (
    CHECKPOINT_CONFIG_SCHEMA_VERSION,
    CONFIG_SCHEMA_VERSION,
    DDQNConfig,
    ExperimentConfig,
)
from env.Domain import (
    DecisionFrameRef,
    OwnReleaseHistorySnapshot,
    ParcelAction,
    ParcelDecisionObservation,
    ParcelStatus,
    PlatformObservation,
    VehicleSnapshot,
    VehicleStatus,
)
from env.utils.GraphUtils import RoadNetwork
from env.utils.RouteUtils import InsertionPlanner
from flta.DDQN import PrivateDDQNAgent, PrivateQNetwork
from flta.FLTA import (
    ConfiguredAuthorizedFeatureEncoder,
    ConfiguredLocalObservationEncoder,
)


def test_private_q_input_matches_configured_state_dimensions() -> None:
    config = DDQNConfig()
    network = PrivateQNetwork(config)
    first_linear = next(
        layer
        for layer in network.hidden_layers
        if isinstance(layer, nn.Linear)
    )

    assert config.local_feature_dim == 6
    assert first_linear.in_features == 7


def test_default_local_margin_preserves_continuous_cost_signal() -> None:
    config = ExperimentConfig()

    assert config.parcel.fare_normalization_scale == 20.0
    assert (
        config.parcel.synthetic_pickup_fare_amount
        / config.parcel.fare_normalization_scale
    ) < 1.0

    with pytest.raises(ValueError, match="must cover configured fares"):
        replace(
            config.parcel,
            fare_normalization_scale=10.0,
        ).validate()


def test_cached_local_margin_is_exact_and_reads_no_new_route_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, road, encoder, observation = _sequential_fixture()
    sequential = encoder.begin_sequential_batch(observation)
    first = sequential.next_pickup()
    original = InsertionPlanner.enumerate_feasible
    planner_calls = 0

    def counted(self, **kwargs):
        nonlocal planner_calls
        if self is sequential._planner:
            planner_calls += 1
        return original(self, **kwargs)

    monkeypatch.setattr(InsertionPlanner, "enumerate_feasible", counted)
    before = road.cache_info()
    features = sequential.local_features_for(first)

    # fare 5 - one 1 km insertion at cost 1, normalized by fare scale 10.
    assert features[5] == pytest.approx(0.4)
    assert planner_calls == 0
    assert road.cache_info() == before

    # LOCAL retains its existing shadow refresh cost.  Reading the next cached
    # feature must add neither a planner call nor a shortest-path cache access.
    sequential.apply(pickup=first, action=ParcelAction.LOCAL)
    calls_after_refresh = planner_calls
    second = sequential.next_pickup()
    before_second = road.cache_info()
    assert sequential.local_features_for(second)[5] <= 1.0
    assert planner_calls == calls_after_refresh
    assert road.cache_info() == before_second


def test_local_margin_uses_zero_sentinel_when_local_is_infeasible() -> None:
    _, road, encoder, observation = _sequential_fixture(include_edges=False)
    sequential = encoder.begin_sequential_batch(observation)
    pickup = sequential.next_pickup()

    assert sequential.action_mask_for(pickup, step_size_s=20)[0] is False
    assert sequential.local_features_for(pickup)[5] == 0.0

    # The fallback encoder likewise does not plan: mask remains authoritative.
    before = road.cache_info()
    assert encoder.encode(pickup=pickup, observation=observation)[5] == 0.0
    assert road.cache_info() == before


def test_local_margin_stays_out_of_authorized_federated_features() -> None:
    config, _, local_encoder, observation = _sequential_fixture()
    pickup = observation.waiting_pickups[0]
    local = local_encoder.begin_sequential_batch(
        observation
    ).local_features_for(pickup)
    authorized = ConfiguredAuthorizedFeatureEncoder(
        platform_id="P1",
        config=config,
    ).encode(
        pickup=pickup,
        observation=observation,
        own_release_history=OwnReleaseHistorySnapshot(
            platform_id="P1",
            schema_version=1,
            normalized_features=(),
        ),
    )

    assert authorized == (0.0, local[0], local[1], local[2])
    assert len(authorized) == config.federated.shared_input_dim == 4
    assert len(local) == config.ddqn.local_feature_dim == 6


def test_opportunity_loss_lineage_and_checkpoint_schema_reject_old_state() -> None:
    assert MECHANISM_LINEAGE == "update-0817-batch-shared-opportunity-loss"
    assert DDQN_CHECKPOINT_SCHEMA_VERSION == 12
    assert CHECKPOINT_CONFIG_SCHEMA_VERSION == 13
    assert CONFIG_SCHEMA_VERSION == 31
    agent = PrivateDDQNAgent(
        platform_id="P1",
        config=DDQNConfig(),
        initialization_seed=1,
        exploration_seed=2,
        replay_seed=3,
    )
    legacy_state = agent.checkpoint_state()
    legacy_state["schema_version"] = 10
    with pytest.raises(ValueError, match="checkpoint schema"):
        agent.load_checkpoint_state(legacy_state)


def _sequential_fixture(
    *,
    include_edges: bool = True,
    fare_amounts: tuple[float, ...] = (5.0, 5.0),
    deadline_offsets_s: tuple[int, ...] = (600, 900),
) -> tuple[
    ExperimentConfig,
    RoadNetwork,
    ConfiguredLocalObservationEncoder,
    PlatformObservation,
]:
    base = ExperimentConfig()
    config = replace(
        base,
        dataset=replace(
            base.dataset,
            name="synthetic",
            adapter="synthetic",
            schema_name="synthetic_order_v1",
        ),
        parcel=replace(
            base.parcel,
            synthetic_pickup_fare_amount=5.0,
            fare_normalization_scale=10.0,
        ),
        ddqn=replace(base.ddqn, fare_normalization_scale=10.0),
        reward=replace(base.reward, travel_cost_per_km=1.0),
    )
    graph = nx.MultiDiGraph()
    graph.add_node("start", x=104.0, y=30.7)
    graph.add_node("first", x=104.001, y=30.7)
    graph.add_node("second", x=104.002, y=30.7)
    if include_edges:
        for source in ("start", "first", "second"):
            for target in ("start", "first", "second"):
                if source != target:
                    graph.add_edge(source, target, length_m=1_000.0)
    road = RoadNetwork(graph, source_cache_size=8)
    now = config.simulation.start_time_s
    pickups = tuple(
        ParcelDecisionObservation(
            parcel_id=parcel_id,
            origin_platform_id="P1",
            road_node_id=parcel_id,
            location=road.location(parcel_id),
            region_id="R1",
            arrival_time_s=now,
            deadline_s=now + deadline_offset_s,
            fare_amount=fare_amount,
            status=ParcelStatus.WAITING,
        )
        for parcel_id, deadline_offset_s, fare_amount in zip(
            ("first", "second"),
            deadline_offsets_s,
            fare_amounts,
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
            VehicleSnapshot(
                vehicle_id="P1-EV1",
                platform_id="P1",
                current_road_node_id="start",
                current_location=road.location("start"),
                status=VehicleStatus.IDLE,
                max_capacity=5,
                speed_km_per_s=0.02,
                service_radius_km=20.0,
                load_count=0,
                route_version=0,
                route_stops=(),
                onboard_parcel_ids=(),
                active_leg_target_stop_id=None,
                active_leg_remaining_distance_km=0.0,
            ),
        ),
        station_queues=(),
    )
    return (
        config,
        road,
        ConfiguredLocalObservationEncoder(
            platform_id="P1",
            config=config,
            road_network=road,
        ),
        observation,
    )


def test_sequential_order_prefers_feasible_highest_value_then_deadline() -> None:
    _, _, encoder, observation = _sequential_fixture(
        fare_amounts=(3.0, 9.0),
    )
    sequential = encoder.begin_sequential_batch(observation)

    # Both parcels are LOCAL-feasible: value-first puts fare 9 before fare 3
    # even though fare 3 carries the earlier deadline.
    first = sequential.next_pickup()
    assert first.parcel_id == "second"
    sequential.apply(pickup=first, action=ParcelAction.LOCAL)

    # The remaining parcel is still feasible after the shadow route update.
    second = sequential.next_pickup()
    assert second.parcel_id == "first"
    sequential.apply(pickup=second, action=ParcelAction.LOCAL)
    assert not sequential.has_pending


def test_sequential_order_falls_back_to_deadline_when_none_feasible() -> None:
    _, _, encoder, observation = _sequential_fixture(
        include_edges=False,
        fare_amounts=(9.0, 3.0),
    )
    sequential = encoder.begin_sequential_batch(observation)

    # No exact insertion exists anywhere: the infeasible tier ignores value
    # and orders by deadline, so the higher-value later parcel waits.
    assert sequential.next_pickup().parcel_id == "first"


def test_wait_mask_requires_configured_advance_window() -> None:
    config, _, encoder, observation = _sequential_fixture(
        deadline_offsets_s=(50, 150),
    )
    assert config.parcel.wait_mask_advance_steps == 5
    sequential = encoder.begin_sequential_batch(observation)
    pickups = {
        pickup.parcel_id: pickup
        for pickup in observation.waiting_pickups
    }
    window_s = 20 * config.parcel.wait_mask_advance_steps  # 100 s

    # deadline 50 s: legal for RELEASE only; WAIT is masked early.
    assert sequential.action_mask_for(pickups["first"], step_size_s=20) == (
        True,
        False,
        True,
    )
    # deadline 150 s: survives the 100 s advance window, so WAIT stays legal.
    assert sequential.action_mask_for(pickups["second"], step_size_s=20) == (
        True,
        True,
        True,
    )
