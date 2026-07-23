"""Regression tests for simulation and training hot-path reuse."""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix

import flta.federated as federated
import flta.router as router_module
from flta.matching import assign_parcels, best_insertion
from flta.models import ElectricVehicle, Parcel, Platform
from flta.router import RoadRouter


class CountingRouter:
    """Small deterministic router that records logical graph queries."""

    def __init__(self, points: dict[str, tuple[float, float]]) -> None:
        self.points = points
        self.lower_bound_calls: list[tuple[str, str]] = []
        self.distance_calls: list[tuple[str, str]] = []

    def location(self, node: str) -> tuple[float, float]:
        return self.points[node]

    def lower_bound_distance(self, start: str, end: str) -> float:
        self.lower_bound_calls.append((start, end))
        return abs(self.points[start][0] - self.points[end][0])

    def shortest_distance(self, start: str, end: str) -> float:
        self.distance_calls.append((start, end))
        return abs(self.points[start][0] - self.points[end][0])


def _vehicle(vehicle_id: str, node: str, x: float) -> ElectricVehicle:
    return ElectricVehicle(
        vehicle_id=vehicle_id,
        location=(x, 0.0),
        current_node=node,
        max_capacity=10,
        load=0,
        service_radius_km=100.0,
        home_station_node=node,
        home_station_location=(x, 0.0),
    )


class FixedAgent:
    def actions(self, states: np.ndarray, training: bool) -> np.ndarray:
        return np.ones(len(states), dtype=np.int64)

    def learn(self, *_args):
        return None


class CountingPolicy:
    def __init__(self, platform_ids: list[str]) -> None:
        self.agents = {platform_id: FixedAgent() for platform_id in platform_ids}
        self.config = type("Config", (), {"federation_interval": 10})()
        self.device = "cpu"
        self.state_calls = Counter()

    def state_batch(self, platform: Platform, parcels: list[Parcel], now: int) -> np.ndarray:
        self.state_calls[platform.platform_id] += 1
        return np.zeros((len(parcels), 1), dtype=np.float32)

    def federate(self) -> None:
        return None


def _run_public_episode(monkeypatch, *, deadline: int = 100, external_platforms: int = 3):
    points = {f"s{index}": (float(index), 0.0) for index in range(external_platforms + 1)}
    points["q"] = (10.0, 0.0)
    router = CountingRouter(points)
    platforms: dict[str, Platform] = {}
    for index in range(external_platforms + 1):
        platform_id = f"P{index + 1}"
        vehicles = [_vehicle(f"{platform_id}-v{vehicle_index}", f"s{index}", float(index)) for vehicle_index in range(10)]
        if index == 0:
            for vehicle in vehicles:
                vehicle.max_capacity = 1
                vehicle.load = 1
            parcels = [Parcel("public", "pickup", points["q"], "q", 0, deadline, 100.0, platform_id)]
        else:
            parcels = []
        platforms[platform_id] = Platform(platform_id, vehicles, f"s{index}", points[f"s{index}"], parcels)
    policy = CountingPolicy(list(platforms))
    insertion_calls: list[tuple[str, str, int, tuple[str, ...]]] = []
    original = federated.best_insertion

    def counted(vehicle, parcel, now, active_router, speed):
        insertion_calls.append(
            (vehicle.vehicle_id, parcel.parcel_id, now, tuple(item.parcel_id for item in vehicle.schedule))
        )
        return original(vehicle, parcel, now, active_router, speed)

    monkeypatch.setattr(federated, "best_insertion", counted)
    preferences = {
        platform_id: {
            "alpha_potential_quality": 0.5,
            "beta_historical_quality": 0.5,
            "historical_service_quality": 0.8,
        }
        for platform_id in platforms
    }
    stats = federated.train_episode(
        policy,
        platforms,
        router,
        speed_km_per_s=1.0,
        cost_per_km=0.1,
        batch_size_s=20,
        basic_fare=2.0,
        revenue_sharing_ratio=0.7,
        platform_preferences=preferences,
        top_k_ev=3,
        candidate_pool_size=10,
    )
    return insertion_calls, policy, platforms, router, stats


def test_local_assignment_reuses_sorted_lower_bound() -> None:
    points = {"s0": (0.0, 0.0), "s1": (1.0, 0.0), "s2": (2.0, 0.0), "q": (3.0, 0.0)}
    router = CountingRouter(points)
    vehicles = [_vehicle(f"v{index}", f"s{index}", float(index)) for index in range(3)]
    platform = Platform("P1", vehicles, "s0", points["s0"])
    parcel = Parcel("p", "pickup", points["q"], "q", 0, 100, 10.0, "P1")

    assignments, residuals = assign_parcels(
        platform,
        [parcel],
        now=0,
        router=router,
        speed_km_per_s=1.0,
        cost_per_km=0.1,
        top_k_ev=2,
    )

    assert len(assignments) == 1
    assert residuals == []
    assert Counter(router.lower_bound_calls) == Counter({("s0", "q"): 1, ("s1", "q"): 1, ("s2", "q"): 1})


def test_best_insertion_reuses_existing_route_edge_distances() -> None:
    points = {"s": (0.0, 0.0), "a": (1.0, 0.0), "p": (1.5, 0.0), "b": (2.0, 0.0)}
    router = CountingRouter(points)
    schedule = [
        Parcel("a", "dropoff", points["a"], "a", 0, 100, 0.0, "P1"),
        Parcel("b", "dropoff", points["b"], "b", 0, 100, 0.0, "P1"),
    ]
    vehicle = _vehicle("v", "s", 0.0)
    vehicle.load = 2
    vehicle.schedule = schedule
    parcel = Parcel("p", "pickup", points["p"], "p", 0, 100, 10.0, "P1")

    result = best_insertion(vehicle, parcel, now=0, router=router, speed_km_per_s=1.0)

    assert result == (0.0, 1)
    calls = Counter(router.distance_calls)
    assert calls[("s", "a")] == 1
    assert calls[("a", "b")] == 1


def test_public_winner_reuses_vehicle_and_insertion_result(monkeypatch) -> None:
    insertion_calls, _, platforms, _, stats = _run_public_episode(monkeypatch)

    assert stats["completed_tasks"] == 1
    assert [item.parcel_id for item in platforms["P2"].vehicles[0].schedule] == ["public"]
    assert np.isclose(stats["total_utility"], 99.1)
    assert np.isclose(stats["economic_utility"], 99.1)
    assert np.isclose(stats["public_welfare"], 99.1)
    assert np.isclose(stats["platforms"]["P1"]["total_reward"], 35.0)
    assert np.isclose(stats["platforms"]["P2"]["total_reward"], 64.1)
    assert np.isclose(stats["platforms"]["P3"]["total_reward"], 0.0)
    assert np.isclose(stats["platforms"]["P4"]["total_reward"], 0.0)
    assert max(Counter(insertion_calls).values()) == 1


def test_public_deadline_lower_bound_skips_exact_insertion(monkeypatch) -> None:
    insertion_calls, _, _, _, stats = _run_public_episode(
        monkeypatch,
        deadline=1,
        external_platforms=1,
    )

    assert stats["completed_tasks"] == 0
    assert insertion_calls == []


def test_public_deadline_shortcut_does_not_use_stale_node_while_vehicle_is_moving(monkeypatch) -> None:
    points = {"source": (0.0, 0.0), "old": (0.0, 0.0), "first": (10.0, 0.0), "q": (11.0, 0.0)}
    router = CountingRouter(points)
    local_vehicle = _vehicle("P1-v0", "source", 0.0)
    local_vehicle.max_capacity = 1
    local_vehicle.load = 1
    partner_vehicle = _vehicle("P2-v0", "old", 0.0)
    partner_vehicle.load = 1
    partner_vehicle.schedule = [
        Parcel("first", "dropoff", points["first"], "first", 0, 100, 0.0, "P2")
    ]
    partner_vehicle.active_path = ["old", "first"]
    partner_vehicle.active_path_length_km = 10.0
    partner_vehicle.active_progress_km = 9.0
    public = Parcel("public", "pickup", points["q"], "q", 0, 3, 100.0, "P1")
    platforms = {
        "P1": Platform("P1", [local_vehicle], "source", points["source"], [public]),
        "P2": Platform("P2", [partner_vehicle], "old", points["old"], []),
    }
    policy = CountingPolicy(list(platforms))
    insertion_calls = 0
    original = federated.best_insertion

    def counted(*args, **kwargs):
        nonlocal insertion_calls
        insertion_calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(federated, "best_insertion", counted)
    preferences = {
        platform_id: {
            "alpha_potential_quality": 0.5,
            "beta_historical_quality": 0.5,
            "historical_service_quality": 0.8,
        }
        for platform_id in platforms
    }

    stats = federated.train_episode(
        policy,
        platforms,
        router,
        speed_km_per_s=1.0,
        cost_per_km=0.1,
        batch_size_s=20,
        basic_fare=2.0,
        revenue_sharing_ratio=0.7,
        platform_preferences=preferences,
        top_k_ev=1,
        candidate_pool_size=1,
    )

    assert stats["completed_tasks"] == 1
    assert insertion_calls == 1
    assert [item.parcel_id for item in partner_vehicle.schedule] == ["first", "public"]


def test_train_episode_reuses_unchanged_state_for_learning(monkeypatch) -> None:
    _, policy, _, _, stats = _run_public_episode(monkeypatch)

    assert stats["completed_tasks"] == 1
    assert policy.state_calls == Counter({"P1": 1, "P2": 1, "P3": 1, "P4": 1})


def test_fa2c_state_does_not_depend_on_vehicle_schedule() -> None:
    policy = federated.FederatedBidPolicy.__new__(federated.FederatedBidPolicy)
    policy.config = federated.FA2CConfig()
    vehicle = _vehicle("v", "s", 0.0)
    public = Parcel("public", "pickup", (1.0, 0.0), "q", 0, 100, 10.0, "P2")
    platform = Platform("P1", [vehicle], "s", (0.0, 0.0), [])

    before = policy.state_batch(platform, [public], now=0)
    vehicle.schedule.append(public)
    after = policy.state_batch(platform, [public], now=0)

    np.testing.assert_array_equal(after, before)


def test_single_source_distance_and_path_share_one_dijkstra(monkeypatch) -> None:
    router = RoadRouter.__new__(RoadRouter)
    router.nodes = ["a", "b", "c"]
    router.node_index = {node: index for index, node in enumerate(router.nodes)}
    router._dijkstra_graph = csr_matrix(
        np.asarray(
            [
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
            ]
        )
    )
    RoadRouter.shortest_distance.cache_clear()
    RoadRouter.shortest_path.cache_clear()
    RoadRouter._from_source.cache_clear()
    underlying = router_module.dijkstra
    calls = 0

    def counted_dijkstra(*args, **kwargs):
        nonlocal calls
        calls += 1
        return underlying(*args, **kwargs)

    monkeypatch.setattr(router_module, "dijkstra", counted_dijkstra)

    distance = router.shortest_distance("a", "c")
    path_distance, path = router.shortest_path("a", "c")

    assert distance == path_distance == 0.002
    assert path == ("a", "b", "c")
    assert calls == 1
    assert not hasattr(RoadRouter._distance_from_source, "cache_info")


def test_episode_clone_copies_mutable_state_and_shares_frozen_parcels() -> None:
    local = Parcel("local", "pickup", (1.0, 0.0), "local", 0, 100, 10.0, "P1")
    scheduled = Parcel("scheduled", "dropoff", (2.0, 0.0), "scheduled", 0, 100, 0.0, "P1")
    vehicle = _vehicle("v", "s", 0.0)
    vehicle.schedule = [scheduled]
    vehicle.active_path = ["s", "scheduled"]
    vehicle.reload_dropoff_templates = [scheduled]
    base = Platform("P1", [vehicle], "s", (0.0, 0.0), [local])

    cloned = federated.clone_platforms_for_episode([base])["P1"]

    assert cloned == base
    assert cloned is not base
    assert cloned.vehicles is not base.vehicles
    assert cloned.vehicles[0] is not base.vehicles[0]
    assert cloned.vehicles[0].schedule is not base.vehicles[0].schedule
    assert cloned.vehicles[0].active_path is not base.vehicles[0].active_path
    assert cloned.vehicles[0].reload_dropoff_templates is not base.vehicles[0].reload_dropoff_templates
    assert cloned.local_parcels is not base.local_parcels
    assert cloned.local_parcels[0] is base.local_parcels[0]
    assert cloned.vehicles[0].schedule[0] is base.vehicles[0].schedule[0]

    cloned.vehicles[0].load = 7
    cloned.vehicles[0].schedule.clear()
    cloned.vehicles[0].active_path.append("extra")
    cloned.local_parcels.clear()

    assert base.vehicles[0].load == 0
    assert base.vehicles[0].schedule == [scheduled]
    assert base.vehicles[0].active_path == ["s", "scheduled"]
    assert base.local_parcels == [local]
