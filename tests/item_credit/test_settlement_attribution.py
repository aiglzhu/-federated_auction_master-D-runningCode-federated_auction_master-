"""Settlement-to-RL-loss attribution without route-planning side effects."""

from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path

import networkx as nx
import pytest

from baseline.Methods import BaselineMethod, build_baseline_components
from config import AuctionConfig, RewardConfig, synthetic_experiment_config
from env.Domain import (
    CrossEconomicTerms,
    DecisionFrameRef,
    DecisionOutcome,
    DecisionOutcomeCode,
    ItemEconomicAttribution,
    LocalAssignmentProposal,
    Parcel,
    ParcelAction,
    ParcelDecision,
    ParcelLifecycle,
    ParcelLifecycleEvent,
    ParcelStatus,
    ParcelType,
    PlatformStepResult,
    ReleaseResolution,
    RLLossEventType,
    RouteInsertionOption,
    RouteStop,
    PlatformActionBatch,
    StopType,
    VehicleSnapshot,
    VehicleStatus,
)
from env.utils.GraphUtils import RoadNetwork
from env.utils.RouteUtils import InsertionPlanner
from env.Environment import Environment
from env.utils.SettlementUtils import (
    CrossTruthValidation,
    SettlementEngine,
    SettlementWorldState,
)
from training.Experiment import _build_environment_services, _build_runtime_randomness
from utility import (
    cross_origin_utility,
    cross_serving_utility,
    local_net_utility,
    travel_cost,
)


def test_local_and_cross_commits_emit_authoritative_rl_loss_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LOCAL emits -frozen cost; CROSS emits -frozen payment; ledger unchanged."""

    road, frame, world = _world()
    engine = SettlementEngine(
        road_network=road,
        reward_config=RewardConfig(travel_cost_per_km=1.0),
        auction_config=AuctionConfig(),
    )
    before = road.cache_info()

    def unexpected_planning(self, **kwargs):
        del self, kwargs
        raise AssertionError("settlement must reuse the supplied route evidence")

    def unexpected_shortest_path(self, source_node_id, target_node_id):
        del self, source_node_id, target_node_id
        raise AssertionError("settlement must not make a shortest-path query")

    monkeypatch.setattr(
        InsertionPlanner,
        "enumerate_feasible",
        unexpected_planning,
    )
    monkeypatch.setattr(
        RoadNetwork,
        "shortest_distance_m",
        unexpected_shortest_path,
    )

    local = engine.settle_local(
        world=world,
        proposals=(
            LocalAssignmentProposal(
                proposal_token="local-commit",
                frame=frame,
                platform_id="P1",
                parcel_id="pickup-local",
                vehicle_id="P1-EV1",
                insertion=_option("pickup-local", "P1-EV1"),
            ),
        ),
    )
    terms = CrossEconomicTerms(
        fare_amount=10.0,
        payment_amount=3.0,
        travel_cost_amount=1.0,
        winner_bid_amount=2.0,
        contract_version="reverse-vickrey-v1",
    )
    cross = engine.commit_cross_assignment(
        world=local.world,
        parcel_id="pickup-cross",
        serving_platform_id="P2",
        vehicle_id="P2-EV1",
        insertion=_option("pickup-cross", "P2-EV1"),
        parcel_token="cross-token",
        terms=terms,
    )

    local_assignment = local.assignments[0]
    cross_assignment = cross.assignments[0]

    assert len(cross.decision_outcomes) == 1
    assert cross.decision_outcomes[0].parcel_id == "pickup-cross"
    assert cross.decision_outcomes[0].origin_platform_id == "P1"
    assert cross.decision_outcomes[0].outcome_code is (
        DecisionOutcomeCode.CROSS_COMMITTED
    )
    assert cross.decision_outcomes[0].done is True

    # The economic ledger keeps the original settlement contract.
    assert local.ledger.entries[0].local_utility_amount == pytest.approx(
        local_net_utility(10.0, 1.0, 1.0)
    )
    ledger_by_platform = {
        entry.platform_id: entry for entry in cross.ledger.entries
    }
    assert ledger_by_platform["P1"].origin_cross_utility_amount == pytest.approx(
        cross_origin_utility(terms)
    )
    assert ledger_by_platform["P2"].serving_cross_utility_amount == pytest.approx(
        cross_serving_utility(terms)
    )
    assert sum(
        entry.local_utility_amount
        + entry.origin_cross_utility_amount
        + entry.serving_cross_utility_amount
        for ledger in (local.ledger, cross.ledger)
        for entry in ledger.entries
    ) == pytest.approx(18.0)
    assert _attribution(local.item_economic_attributions) == (
        local_assignment.assignment_id,
        "pickup-local",
        ParcelAction.LOCAL,
        9.0,
    )
    assert _attribution(cross.item_economic_attributions) == (
        cross_assignment.assignment_id,
        "pickup-cross",
        ParcelAction.RELEASE,
        7.0,
    )

    # §29 E: a LOCAL commit emits exactly one frozen-cost loss event.
    assert len(local.rl_loss_events) == 1
    local_event = local.rl_loss_events[0]
    assert local_event.parcel_id == "pickup-local"
    assert local_event.origin_platform_id == "P1"
    assert local_event.event_type is RLLossEventType.LOCAL_EXECUTION_COST
    assert local_event.raw_amount == pytest.approx(-travel_cost(1.0, 1.0))
    assert local_event.assignment_id is None

    # §29 F: a CROSS commit emits one frozen-payment event (origin) plus one
    # serving-cost event (serving platform): serving enters the reward as -c.
    assert len(cross.rl_loss_events) == 2
    cross_event = cross.rl_loss_events[0]
    assert cross_event.parcel_id == "pickup-cross"
    assert cross_event.origin_platform_id == "P1"
    assert cross_event.event_type is RLLossEventType.CROSS_PAYMENT
    assert cross_event.raw_amount == pytest.approx(-terms.payment_amount)
    assert cross_event.assignment_id == cross_assignment.assignment_id
    serving_event = cross.rl_loss_events[1]
    assert serving_event.parcel_id == "pickup-cross"
    assert serving_event.origin_platform_id == "P2"
    assert serving_event.event_type is RLLossEventType.SERVING_COST
    assert serving_event.raw_amount == pytest.approx(-terms.travel_cost_amount)
    assert serving_event.assignment_id == cross_assignment.assignment_id

    completion = engine.resolve_assignment_completions(
        world=cross.world,
        lifecycle_events=(
            _collected_event(
                parcel_id="pickup-local",
                from_status=ParcelStatus.LOCAL_ASSIGNED,
                serving_platform_id="P1",
                vehicle_id="P1-EV1",
                event_time_s=5,
            ),
            _collected_event(
                parcel_id="pickup-cross",
                from_status=ParcelStatus.CROSS_ASSIGNED,
                serving_platform_id="P2",
                vehicle_id="P2-EV1",
                event_time_s=6,
            ),
        ),
    )

    # Serving / drop-off completion produces no RL loss events.
    assert completion.ledger.entries == ()
    assert completion.item_economic_attributions == ()
    assert completion.rl_loss_events == ()
    assert completion.origin_assignment_receipts[0].origin_utility_amount == 7.0
    assert completion.serving_assignment_receipts[0].winner_utility_amount == pytest.approx(
        cross_serving_utility(terms)
    )
    assert all(
        assignment.economics_settled
        for assignment in completion.world.assignments_by_id.values()
    )
    assert road.cache_info() == before


def test_serving_isolation_changes_profit_but_not_rl_reward() -> None:
    """§29 J: serving enters PnL as p-c, but the RL reward as -c only."""

    road, frame, world = _world()
    engine = SettlementEngine(
        road_network=road,
        reward_config=RewardConfig(travel_cost_per_km=1.0),
        auction_config=AuctionConfig(),
    )
    terms = CrossEconomicTerms(
        fare_amount=10.0,
        payment_amount=3.0,
        travel_cost_amount=1.0,
        winner_bid_amount=2.0,
        contract_version="reverse-vickrey-v1",
    )
    cross = engine.commit_cross_assignment(
        world=world,
        parcel_id="pickup-cross",
        serving_platform_id="P2",
        vehicle_id="P2-EV1",
        insertion=_option("pickup-cross", "P2-EV1"),
        parcel_token="cross-token",
        terms=terms,
    )

    # Economic profit changes on both sides of the cooperation...
    ledger_by_platform = {
        entry.platform_id: entry for entry in cross.ledger.entries
    }
    assert ledger_by_platform["P1"].origin_cross_utility_amount == pytest.approx(
        cross_origin_utility(terms)
    )
    assert ledger_by_platform["P2"].serving_cross_utility_amount == pytest.approx(
        cross_serving_utility(terms)
    )

    # ...but the RL reward is -payment for the origin and -travel_cost for
    # the server: the p-c serving income never leaks into the RL channel.
    assert len(cross.rl_loss_events) == 2
    origin_event, serving_event = cross.rl_loss_events
    assert origin_event.origin_platform_id == "P1"
    assert origin_event.event_type is RLLossEventType.CROSS_PAYMENT
    assert origin_event.raw_amount == pytest.approx(-terms.payment_amount)
    assert serving_event.origin_platform_id == "P2"
    assert serving_event.event_type is RLLossEventType.SERVING_COST
    assert serving_event.raw_amount == pytest.approx(-terms.travel_cost_amount)
    assert sum(item.raw_amount for item in cross.rl_loss_events) == pytest.approx(
        -terms.payment_amount - terms.travel_cost_amount
    )
    assert (
        sum(item.raw_amount for item in cross.rl_loss_events)
        != pytest.approx(
            cross_origin_utility(terms) + cross_serving_utility(terms)
        )
    )


def test_random_cross_draw_validates_one_handle_and_resamples_next_frame(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    prepared = Environment.prepare_split_bundle_from_config(config).train
    randomness = _build_runtime_randomness(config)
    services = _build_environment_services(
        config=config,
        prepared=prepared,
        private_random_providers=randomness.private_random_providers,
    )
    components = build_baseline_components(
        BaselineMethod.IMPGTA,
        config,
        prepared,
        future_parcels_by_platform={
            platform_id: prepared.task_partition.datasets[platform_id].pickup_parcels
            for platform_id in config.platform_ids
        },
        random_seed=config.master_seed,
        release_sanitizers=services.release_sanitizers,
        serving_quality_provider=services.serving_quality_provider,
    )
    environment = Environment.from_prepared(
        config=config,
        prepared=prepared,
        **components.environment_kwargs(),
    )
    calls: list[tuple[str, str, int, int]] = []
    original_verify = SettlementEngine.verify_cross_intents

    def spy_verify(self, *, world, release_bindings, candidate_bundles, serving_quality):
        assert len(release_bindings) == 1
        calls.append(
            (
                world.frame.decision_frame_id,
                release_bindings[0].parcel_id,
                len(candidate_bundles),
                len(
                    candidate_bundles[0].private_receipt.private_candidate_vehicle_ids
                )
                if candidate_bundles
                else 0,
            )
        )
        verification = original_verify(
            self,
            world=world,
            release_bindings=release_bindings,
            candidate_bundles=candidate_bundles,
            serving_quality=serving_quality,
        )
        # Simulate the selected EV failing private feasibility in this batch.
        if len(calls) == 1:
            return CrossTruthValidation(
                frame=verification.frame,
                base_world_revision=verification.base_world_revision,
                verified_server_intents=(),
                valid_bidder_counts_by_parcel_token={},
                _private_bindings_by_intent_token={},
            )
        return verification

    monkeypatch.setattr(SettlementEngine, "verify_cross_intents", spy_verify)
    try:
        observations = environment.reset(seed=config.master_seed)
        def actions_for(
            current_observations, release_parcel_id: str | None = None
        ) -> dict[str, PlatformActionBatch]:
            return {
                platform_id: PlatformActionBatch(
                    frame=observation.frame,
                    platform_id=platform_id,
                    decisions=tuple(
                        ParcelDecision(
                            parcel_id=item.parcel_id,
                            action=(
                                ParcelAction.RELEASE
                                if item.parcel_id == release_parcel_id
                                else ParcelAction.WAIT
                            ),
                        )
                        for item in observation.waiting_pickups
                    ),
                )
                for platform_id, observation in current_observations.items()
            }

        for _ in range(10):
            if any(
                observation.waiting_pickups
                for observation in observations.values()
            ):
                break
            observations = environment.step(
                actions_for(observations)
            ).next_platform_observations
        release_id = next(
            item.parcel_id
            for observation in observations.values()
            for item in observation.waiting_pickups
        )
        first = environment.step(actions_for(observations, release_id))
        assert len(calls) == 1
        assert calls[0][1:] == (release_id, 1, 1)
        assert all(
            result.ledger_delta.origin_cross_utility_amount == pytest.approx(0.0)
            and result.ledger_delta.serving_cross_utility_amount == pytest.approx(0.0)
            for result in first.platform_results.values()
        )
        assert environment._world.lifecycles_by_parcel_id[release_id].status is ParcelStatus.CROSS_POOL

        environment.step(actions_for(first.next_platform_observations))
        assert len(calls) == 2
        assert calls[1][1] == release_id
        assert calls[1][0] != calls[0][0]
        assert calls[1][2] == 1
        assert calls[1][3] == 1
    finally:
        environment.close()


def test_local_conflict_emits_no_rl_loss_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """§29 E: a LOCAL resource conflict keeps immediate opportunity loss 0."""

    road, frame, world = _world()
    engine = SettlementEngine(
        road_network=road,
        reward_config=RewardConfig(travel_cost_per_km=1.0),
        auction_config=AuctionConfig(),
    )
    monkeypatch.setattr(
        InsertionPlanner,
        "enumerate_feasible",
        lambda self, **kwargs: (),
    )
    stale_option = replace(_option("pickup-local", "P1-EV1"), planning_time_s=None)
    result = engine.settle_local(
        world=world,
        proposals=(
            LocalAssignmentProposal(
                proposal_token="local-conflict",
                frame=frame,
                platform_id="P1",
                parcel_id="pickup-local",
                vehicle_id="P1-EV1",
                insertion=stale_option,
            ),
        ),
    )

    assert result.assignments == ()
    assert result.rl_loss_events == ()
    assert result.item_economic_attributions == ()
    assert result.ledger.entries == ()
    assert result.decision_outcomes == (
        DecisionOutcome(
            parcel_id="pickup-local",
            origin_platform_id="P1",
            action=ParcelAction.LOCAL,
            outcome_code=DecisionOutcomeCode.LOCAL_RESOURCE_CONFLICT,
            done=False,
        ),
    )


def test_step_and_outcome_contracts_have_no_removed_fields() -> None:
    step_fields = {item.name for item in fields(PlatformStepResult)}
    assert "rl_loss_events" in step_fields
    assert "boundary_adjustments" not in step_fields

    outcome_fields = {item.name for item in fields(DecisionOutcome)}
    assert "reward_amount" not in outcome_fields

    resolution_fields = {item.name for item in fields(ReleaseResolution)}
    assert "reward_amount" not in resolution_fields


def _attribution(
    attributions: tuple[ItemEconomicAttribution, ...],
) -> tuple[str, str, ParcelAction, float]:
    assert len(attributions) == 1
    attribution = attributions[0]
    assert type(attribution) is ItemEconomicAttribution
    return (
        attribution.assignment_id,
        attribution.parcel_id,
        attribution.action,
        attribution.raw_item_economic_reward_amount,
    )


def _world() -> tuple[RoadNetwork, DecisionFrameRef, SettlementWorldState]:
    graph = nx.MultiDiGraph()
    for node_id, longitude in (
        ("start", 104.0),
        ("pickup-local", 104.001),
        ("pickup-cross", 104.002),
    ):
        graph.add_node(node_id, x=longitude, y=30.7)
    road = RoadNetwork(graph, source_cache_size=2)
    frame = DecisionFrameRef(
        environment_id="env-1",
        episode_id="episode-1",
        decision_frame_id="frame-1",
        current_time_s=0,
    )
    local = _parcel("pickup-local", road)
    cross = _parcel("pickup-cross", road)
    return road, frame, SettlementWorldState(
        frame=frame,
        parcels_by_id={local.parcel_id: local, cross.parcel_id: cross},
        lifecycles_by_parcel_id={
            local.parcel_id: _lifecycle(local, ParcelStatus.WAITING),
            cross.parcel_id: _lifecycle(cross, ParcelStatus.CROSS_POOL),
        },
        vehicles_by_id={
            "P1-EV1": _vehicle("P1-EV1", "P1", road),
            "P2-EV1": _vehicle("P2-EV1", "P2", road),
        },
    )


def _parcel(parcel_id: str, road: RoadNetwork) -> Parcel:
    return Parcel(
        parcel_id=parcel_id,
        parcel_type=ParcelType.PICKUP,
        origin_platform_id="P1",
        road_node_id=parcel_id,
        location=road.location(parcel_id),
        region_id="R1",
        arrival_time_s=0,
        deadline_s=100,
        fare_amount=10.0,
        dispatch_station_id=None,
    )


def _lifecycle(parcel: Parcel, status: ParcelStatus) -> ParcelLifecycle:
    return ParcelLifecycle(
        parcel_id=parcel.parcel_id,
        parcel_type=parcel.parcel_type,
        origin_platform_id=parcel.origin_platform_id,
        status=status,
        serving_platform_id=None,
        vehicle_id=None,
        last_transition_time_s=0,
    )


def _vehicle(
    vehicle_id: str,
    platform_id: str,
    road: RoadNetwork,
) -> VehicleSnapshot:
    return VehicleSnapshot(
        vehicle_id=vehicle_id,
        platform_id=platform_id,
        current_road_node_id="start",
        current_location=road.location("start"),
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


def _option(parcel_id: str, vehicle_id: str) -> RouteInsertionOption:
    stop = RouteStop(
        stop_id=f"{parcel_id}-stop",
        stop_type=StopType.PICKUP,
        road_node_id=parcel_id,
        parcel_id=parcel_id,
        station_id=None,
        deadline_s=100,
        load_delta=1,
    )
    return RouteInsertionOption(
        parcel_id=parcel_id,
        vehicle_id=vehicle_id,
        insertion_index=0,
        extra_distance_km=1.0,
        projected_pickup_time_s=1.0,
        base_route_version=0,
        proposed_route_stops=(stop,),
        projected_arrival_times_s=(1.0,),
        projected_load_counts=(1,),
        planning_time_s=0,
    )


def _collected_event(
    *,
    parcel_id: str,
    from_status: ParcelStatus,
    serving_platform_id: str,
    vehicle_id: str,
    event_time_s: int,
) -> ParcelLifecycleEvent:
    return ParcelLifecycleEvent(
        parcel_id=parcel_id,
        parcel_type=ParcelType.PICKUP,
        from_status=from_status,
        to_status=ParcelStatus.COLLECTED,
        event_time_s=event_time_s,
        origin_platform_id="P1",
        serving_platform_id=serving_platform_id,
        vehicle_id=vehicle_id,
    )
