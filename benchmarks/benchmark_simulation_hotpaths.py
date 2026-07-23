"""Deterministic benchmark for FA2C simulation hot paths.

The benchmark intentionally uses synthetic parcels while exercising the real
training and routing implementations. Pass ``--source-root`` to compare two
checkouts with exactly the same workload.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import networkx as nx
import numpy as np


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--tasks", type=int, default=50)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--skip-real-graph", action="store_true")
    return parser.parse_args()


ARGS = _parse_args()
SOURCE_ROOT = ARGS.source_root.resolve()
sys.path.insert(0, str(SOURCE_ROOT))

import flta.federated as federated  # noqa: E402
import flta.router as router_module  # noqa: E402
from flta.models import ElectricVehicle, Parcel, Platform  # noqa: E402
from flta.router import RoadRouter  # noqa: E402


class CountingRouter:
    def __init__(self, points: dict[str, tuple[float, float]]) -> None:
        self.points = points
        self.lower_bound_calls = 0
        self.distance_calls = 0

    def location(self, node: str) -> tuple[float, float]:
        return self.points[node]

    def lower_bound_distance(self, start: str, end: str) -> float:
        self.lower_bound_calls += 1
        return abs(self.points[start][0] - self.points[end][0])

    def shortest_distance(self, start: str, end: str) -> float:
        self.distance_calls += 1
        return abs(self.points[start][0] - self.points[end][0])


class FixedAgent:
    def actions(self, states: np.ndarray, training: bool) -> np.ndarray:
        return np.ones(len(states), dtype=np.int64)

    def learn(self, *_args):
        return None


class FixedPolicy:
    def __init__(self, platform_ids: list[str]) -> None:
        self.agents = {platform_id: FixedAgent() for platform_id in platform_ids}
        self.config = type("Config", (), {"federation_interval": 10})()
        self.device = "cpu"
        self.state_calls = 0

    def state_batch(self, platform: Platform, parcels: list[Parcel], now: int) -> np.ndarray:
        self.state_calls += 1
        return np.zeros((len(parcels), 1), dtype=np.float32)

    def federate(self) -> None:
        return None


def _vehicle(platform_id: str, vehicle_index: int, station_index: int, *, full: bool) -> ElectricVehicle:
    node = f"s{station_index}"
    return ElectricVehicle(
        vehicle_id=f"{platform_id}-v{vehicle_index}",
        location=(float(station_index), 0.0),
        current_node=node,
        max_capacity=1000,
        load=1000 if full else 0,
        service_radius_km=100.0,
        home_station_node=node,
        home_station_location=(float(station_index), 0.0),
    )


def _build_public_fixture(task_count: int) -> tuple[dict[str, Platform], CountingRouter, FixedPolicy, dict]:
    points = {f"s{index}": (float(index), 0.0) for index in range(4)}
    points["q"] = (10.0, 0.0)
    platforms: dict[str, Platform] = {}
    for index in range(4):
        platform_id = f"P{index + 1}"
        vehicles = [_vehicle(platform_id, vehicle_index, index, full=index == 0) for vehicle_index in range(10)]
        parcels = (
            [
                Parcel(f"public-{task_index}", "pickup", points["q"], "q", 0, 10_000, 100.0, platform_id)
                for task_index in range(task_count)
            ]
            if index == 0
            else []
        )
        platforms[platform_id] = Platform(platform_id, vehicles, f"s{index}", points[f"s{index}"], parcels)
    policy = FixedPolicy(list(platforms))
    preferences = {
        platform_id: {
            "alpha_potential_quality": 0.5,
            "beta_historical_quality": 0.5,
            "historical_service_quality": 0.8,
        }
        for platform_id in platforms
    }
    return platforms, CountingRouter(points), policy, preferences


def _run_episode(task_count: int) -> dict:
    platforms, router, policy, preferences = _build_public_fixture(task_count)
    calls: list[tuple[str, str, int, tuple[str, ...]]] = []
    original = federated.best_insertion

    def counted(vehicle, parcel, now, active_router, speed):
        calls.append((vehicle.vehicle_id, parcel.parcel_id, now, tuple(item.parcel_id for item in vehicle.schedule)))
        return original(vehicle, parcel, now, active_router, speed)

    federated.best_insertion = counted
    try:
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
    finally:
        federated.best_insertion = original
    counts = Counter(calls)
    return {
        "completed_tasks": stats["completed_tasks"],
        "total_utility": stats["total_utility"],
        "economic_utility": stats["economic_utility"],
        "public_welfare": stats["public_welfare"],
        "lower_bound_calls": router.lower_bound_calls,
        "logical_distance_calls": router.distance_calls,
        "best_insertion_calls": len(calls),
        "duplicate_insertion_calls": sum(value - 1 for value in counts.values()),
        "state_batch_calls": policy.state_calls,
    }


def _timings(function) -> dict[str, float]:
    for _ in range(ARGS.warmups):
        function()
    samples = []
    for _ in range(ARGS.repeats):
        started = perf_counter()
        function()
        samples.append(perf_counter() - started)
    return {
        "median_ms": median(samples) * 1000.0,
        "p95_ms": float(np.percentile(samples, 95)) * 1000.0,
    }


def _build_clone_fixture() -> list[Platform]:
    parcel_templates = [
        Parcel(f"d{index}", "dropoff", (float(index), 0.0), f"d{index}", 0, 10_000, 0.0, "P1")
        for index in range(15)
    ]
    local_parcels = [
        Parcel(f"p{index}", "pickup", (float(index), 1.0), f"p{index}", 0, 10_000, 10.0, "P1")
        for index in range(500)
    ]
    platforms = []
    for platform_index in range(4):
        platform_id = f"P{platform_index + 1}"
        vehicles = []
        for vehicle_index in range(100):
            vehicle = _vehicle(platform_id, vehicle_index, platform_index, full=False)
            vehicle.load = 15
            vehicle.schedule = list(parcel_templates)
            vehicle.reload_dropoff_templates = list(parcel_templates)
            vehicles.append(vehicle)
        platforms.append(
            Platform(
                platform_id,
                vehicles,
                f"s{platform_index}",
                (float(platform_index), 0.0),
                list(local_parcels),
            )
        )
    return platforms


def _clone_metrics() -> dict:
    base = _build_clone_fixture()
    result = {"deepcopy": _timings(lambda: copy.deepcopy(base))}
    clone = getattr(federated, "clone_platforms_for_episode", None)
    if clone is not None:
        result["lightweight"] = _timings(lambda: clone(base))
    return result


def _select_graph_nodes(router: RoadRouter, task_count: int) -> tuple[list[str], list[str]]:
    component = nx.node_connected_component(router.routing_graph, router.nodes[len(router.nodes) // 2])
    component_nodes = [str(node) for node in router.nodes if node in component]
    selected = [
        component_nodes[int(index)]
        for index in np.linspace(0, len(component_nodes) - 1, task_count + 4, dtype=int)
    ]
    return selected[:4], selected[4:]


def _build_graph_fixture(
    router: RoadRouter,
    station_nodes: list[str],
    parcel_nodes: list[str],
) -> tuple[dict[str, Platform], FixedPolicy, dict]:
    platforms: dict[str, Platform] = {}
    for platform_index, station_node in enumerate(station_nodes):
        platform_id = f"P{platform_index + 1}"
        station_location = router.location(station_node)
        vehicles = [
            ElectricVehicle(
                vehicle_id=f"{platform_id}-v{vehicle_index}",
                location=station_location,
                current_node=station_node,
                max_capacity=1000,
                load=1000 if platform_index == 0 else 0,
                service_radius_km=1000.0,
                home_station_node=station_node,
                home_station_location=station_location,
            )
            for vehicle_index in range(10)
        ]
        parcels = (
            [
                Parcel(
                    f"graph-public-{task_index}",
                    "pickup",
                    router.location(node),
                    node,
                    20 * (task_index % 2),
                    100_000,
                    100.0,
                    platform_id,
                )
                for task_index, node in enumerate(parcel_nodes)
            ]
            if platform_index == 0
            else []
        )
        platforms[platform_id] = Platform(
            platform_id,
            vehicles,
            station_node,
            station_location,
            parcels,
        )
    policy = FixedPolicy(list(platforms))
    preferences = {
        platform_id: {
            "alpha_potential_quality": 0.5,
            "beta_historical_quality": 0.5,
            "historical_service_quality": 0.8,
        }
        for platform_id in platforms
    }
    return platforms, policy, preferences


def _run_graph_episode(
    router: RoadRouter,
    station_nodes: list[str],
    parcel_nodes: list[str],
) -> dict:
    platforms, policy, preferences = _build_graph_fixture(router, station_nodes, parcel_nodes)
    return federated.train_episode(
        policy,
        platforms,
        router,
        speed_km_per_s=0.02,
        cost_per_km=0.1,
        batch_size_s=20,
        basic_fare=2.0,
        revenue_sharing_ratio=0.7,
        platform_preferences=preferences,
        top_k_ev=3,
        candidate_pool_size=10,
    )


def _real_graph_metrics() -> dict | None:
    if ARGS.skip_real_graph:
        return None
    graph_path = SOURCE_ROOT / "dataset" / "Didichuxing" / "Chengdu" / "roadnetwork" / "chengdu.graphml"
    if not graph_path.exists():
        return {"skipped": "graph file not found"}
    router = RoadRouter(str(graph_path))
    start = str(router.nodes[len(router.nodes) // 3])
    end = str(router.nodes[(2 * len(router.nodes)) // 3])
    RoadRouter.shortest_distance.cache_clear()
    RoadRouter.shortest_path.cache_clear()
    RoadRouter._from_source.cache_clear()
    underlying = router_module.dijkstra
    calls = 0

    def counted_dijkstra(*args, **kwargs):
        nonlocal calls
        calls += 1
        return underlying(*args, **kwargs)

    router_module.dijkstra = counted_dijkstra
    try:
        started = perf_counter()
        distance = router.shortest_distance(start, end)
        path_distance, path = router.shortest_path(start, end)
        elapsed = perf_counter() - started
    finally:
        router_module.dijkstra = underlying
    router.prepare_landmarks(8)
    episode_tasks = min(ARGS.tasks, 20)
    station_nodes, parcel_nodes = _select_graph_nodes(router, episode_tasks)
    episode_metrics = _run_graph_episode(router, station_nodes, parcel_nodes)
    return {
        "nodes": len(router.nodes),
        "distance_km": distance,
        "path_distance_km": path_distance,
        "path_nodes": len(path),
        "source_dijkstra_calls": calls,
        "distance_then_path_ms": elapsed * 1000.0,
        "episode_tasks": episode_tasks,
        "episode_total_utility": episode_metrics["total_utility"],
        "episode_completed_tasks": episode_metrics["completed_tasks"],
        "episode_timing": _timings(
            lambda: _run_graph_episode(router, station_nodes, parcel_nodes)
        ),
    }


def main() -> None:
    one_run = _run_episode(ARGS.tasks)
    episode_timing = _timings(lambda: _run_episode(ARGS.tasks))
    output = {
        "source_root": str(SOURCE_ROOT),
        "tasks": ARGS.tasks,
        "episode": one_run,
        "episode_timing": episode_timing,
        "episode_clone": _clone_metrics(),
        "real_graph": _real_graph_metrics(),
    }
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
