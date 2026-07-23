"""Schedule insertion, dynamic capacity, and real-time EV movement."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Iterable, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .models import Assignment, ElectricVehicle, Parcel, Platform
from .router import RoadRouter


class RegionEVIndex:
    """Dynamic station-region EV lists with road-distance ordered region expansion."""

    def __init__(self, vehicles: List[ElectricVehicle], router: RoadRouter) -> None:
        self.station_nodes = sorted({vehicle.home_station_node for vehicle in vehicles})
        self.station_locations = np.asarray([router.location(node) for node in self.station_nodes], dtype=float)
        self.station_tree = cKDTree(self.station_locations)
        self.region_order = {
            station: sorted(self.station_nodes, key=lambda other: router.shortest_distance(station, other))
            for station in self.station_nodes
        }
        self.vehicles_by_station: dict[str, List[ElectricVehicle]] = {}
        self.refresh(vehicles)

    def refresh(self, vehicles: List[ElectricVehicle]) -> None:
        self.vehicles_by_station = {station: [] for station in self.station_nodes}
        for vehicle in vehicles:
            self.vehicles_by_station[vehicle.home_station_node].append(vehicle)

    def nearest(self, location: Tuple[float, float], limit: int | None) -> List[ElectricVehicle]:
        if not self.station_nodes:
            return []
        _, index = self.station_tree.query(location)
        origin = self.station_nodes[int(index)]
        candidates: List[ElectricVehicle] = []
        target = limit or sum(len(items) for items in self.vehicles_by_station.values())
        for station in self.region_order[origin]:
            for vehicle in self.vehicles_by_station[station]:
                if vehicle.remaining_capacity > 0:
                    candidates.append(vehicle)
                    if len(candidates) >= target:
                        return candidates
        return candidates


def advance_vehicle(vehicle: ElectricVehicle, now: int, router: RoadRouter, speed_km_per_s: float) -> List[Parcel]:
    """Move an EV along Dijkstra paths and complete every reached schedule stop."""
    if now <= vehicle.last_update_time:
        return []
    budget = (now - vehicle.last_update_time) * speed_km_per_s
    completed: List[Parcel] = []
    while budget > 0 and vehicle.schedule:
        task = vehicle.schedule[0]
        if not vehicle.active_path:
            length, path = router.shortest_path(vehicle.current_node, task.node_id)
            if not path or not math.isfinite(length):
                raise RuntimeError(f"no road path from {vehicle.current_node} to {task.node_id}")
            vehicle.active_path = list(path)
            vehicle.active_path_length_km = length
            vehicle.active_progress_km = 0.0
        remaining = vehicle.active_path_length_km - vehicle.active_progress_km
        if budget + 1e-12 < remaining:
            vehicle.active_progress_km += budget
            vehicle.location = router.point_on_path(vehicle.active_path, vehicle.active_progress_km)
            budget = 0.0
            break
        budget -= max(remaining, 0.0)
        vehicle.current_node = task.node_id
        vehicle.location = task.location
        vehicle.schedule.pop(0)
        vehicle.active_path = []
        vehicle.active_path_length_km = 0.0
        vehicle.active_progress_km = 0.0
        if task.kind == "return":
            _reload_at_station(vehicle, now, router, speed_km_per_s)
        else:
            vehicle.load += task.load_change
        if not 0 <= vehicle.load <= vehicle.max_capacity:
            raise RuntimeError(f"invalid dynamic capacity for {vehicle.vehicle_id}")
        completed.append(task)
        if (task.kind == "pickup" and vehicle.load == vehicle.max_capacity
                and not any(item.kind == "dropoff" for item in vehicle.schedule)
                and not any(item.kind == "return" for item in vehicle.schedule)):
            if not vehicle.home_station_node or vehicle.home_station_location is None:
                raise RuntimeError(f"missing home station for {vehicle.vehicle_id}")
            vehicle.schedule.insert(0, Parcel(
                f"return-{vehicle.vehicle_id}-{vehicle.reload_cycle + 1}", "return",
                vehicle.home_station_location, vehicle.home_station_node, now, 2**31 - 1, 0.0, "station",
            ))
    vehicle.last_update_time = now
    return completed


def _reload_at_station(vehicle: ElectricVehicle, now: int, router: RoadRouter, speed_km_per_s: float) -> None:
    """Unload collected parcels and load a fresh drop-off manifest at the EV's home station."""
    vehicle.load = 0
    vehicle.reload_cycle += 1
    templates = vehicle.reload_dropoff_templates[:vehicle.reload_dropoff_load]
    if len(templates) != vehicle.reload_dropoff_load:
        raise RuntimeError(f"insufficient reload manifest for {vehicle.vehicle_id}")
    vehicle.load = vehicle.reload_dropoff_load
    for template in templates:
        duration = max(1, template.deadline - template.arrival_time)
        parcel = replace(
            template, parcel_id=f"{template.parcel_id}-reload-{vehicle.reload_cycle}",
            arrival_time=now, deadline=now + duration,
        )
        _insert_dropoff(vehicle, parcel, now, router, speed_km_per_s)


def _insert_dropoff(vehicle: ElectricVehicle, parcel: Parcel, now: int, router: RoadRouter, speed_km_per_s: float) -> None:
    base_distance = _simulate_schedule(vehicle, vehicle.schedule, now, router, speed_km_per_s)
    if base_distance is None:
        raise RuntimeError(f"invalid schedule before reloading {vehicle.vehicle_id}")
    best: Optional[Tuple[float, int]] = None
    for index in range(len(vehicle.schedule) + 1):
        candidate = vehicle.schedule[:index] + [parcel] + vehicle.schedule[index:]
        distance = _simulate_schedule(vehicle, candidate, now, router, speed_km_per_s)
        if distance is not None and (best is None or distance - base_distance < best[0]):
            best = (distance - base_distance, index)
    if best is None:
        raise RuntimeError(f"cannot insert reload drop-off for {vehicle.vehicle_id}")
    vehicle.schedule.insert(best[1], parcel)


def _simulate_schedule(
    vehicle: ElectricVehicle,
    schedule: List[Parcel],
    now: int,
    router: RoadRouter,
    speed_km_per_s: float,
) -> Optional[float]:
    """Validate deadline/capacity constraints and return remaining travel distance."""
    node = vehicle.current_node
    elapsed = float(now)
    load = vehicle.load
    total = 0.0
    for index, task in enumerate(schedule):
        if index == 0 and vehicle.active_path:
            distance = vehicle.active_path_length_km - vehicle.active_progress_km
        else:
            distance = router.shortest_distance(node, task.node_id)
        if not math.isfinite(distance):
            return None
        elapsed += distance / speed_km_per_s
        total += distance
        if elapsed > task.deadline:
            return None
        load += task.load_change
        if not 0 <= load <= vehicle.max_capacity:
            return None
        node = task.node_id
    return total


def best_insertion(
    vehicle: ElectricVehicle,
    parcel: Parcel,
    now: int,
    router: RoadRouter,
    speed_km_per_s: float,
) -> Optional[Tuple[float, int]]:
    """Find valid minimum-extra-distance insertion position for one pickup."""
    if parcel.kind != "pickup" or vehicle.remaining_capacity <= 0:
        return None
    schedule = vehicle.schedule
    arrivals, loads, nodes, edge_distances = [], [], [vehicle.current_node], []
    elapsed, load = float(now), vehicle.load
    for index, task in enumerate(schedule):
        distance = vehicle.active_path_length_km - vehicle.active_progress_km if index == 0 and vehicle.active_path else router.shortest_distance(nodes[-1], task.node_id)
        if not math.isfinite(distance):
            return None
        edge_distances.append(distance)
        elapsed += distance / speed_km_per_s; load += task.load_change
        if elapsed > task.deadline or not 0 <= load <= vehicle.max_capacity:
            return None
        arrivals.append(elapsed); loads.append(load); nodes.append(task.node_id)
    suffix_deadline_slack = [float("inf")] * len(schedule)
    suffix_capacity_room = [vehicle.max_capacity] * len(schedule)
    for index in range(len(schedule) - 1, -1, -1):
        deadline_slack = schedule[index].deadline - arrivals[index]
        capacity_room = vehicle.max_capacity - loads[index]
        suffix_deadline_slack[index] = min(deadline_slack, suffix_deadline_slack[index + 1] if index + 1 < len(schedule) else float("inf"))
        suffix_capacity_room[index] = min(capacity_room, suffix_capacity_room[index + 1] if index + 1 < len(schedule) else vehicle.max_capacity)
    first_insert = 1 if vehicle.active_path else 0
    best: Optional[Tuple[float, int]] = None
    for index in range(first_insert, len(schedule) + 1):
        before_time = float(now) if index == 0 else arrivals[index - 1]
        before_load = vehicle.load if index == 0 else loads[index - 1]
        first_leg = router.shortest_distance(nodes[index], parcel.node_id)
        if not math.isfinite(first_leg) or before_time + first_leg / speed_km_per_s > parcel.deadline or before_load + 1 > vehicle.max_capacity:
            continue
        if index == len(schedule):
            extra = first_leg
        else:
            replaced = edge_distances[index]
            second_leg = router.shortest_distance(parcel.node_id, schedule[index].node_id)
            extra = first_leg + second_leg - replaced
            if not math.isfinite(extra) or extra > suffix_deadline_slack[index] or suffix_capacity_room[index] < 1:
                continue
        if best is None or extra < best[0]:
            best = (extra, index)
    return best


def assign_parcels(
    platform: Platform,
    parcels: Iterable[Parcel],
    now: int,
    router: RoadRouter,
    speed_km_per_s: float,
    cost_per_km: float,
    *,
    is_cross_platform: bool = False,
    top_k_ev: int | None = None,
    candidate_index: RegionEVIndex | None = None,
    candidate_pool_size: int | None = None,
) -> Tuple[List[Assignment], List[Parcel]]:
    assignments: List[Assignment] = []
    residuals: List[Parcel] = []
    for parcel in sorted(parcels, key=lambda item: item.deadline):
        candidates = []
        pool = candidate_index.nearest(parcel.location, candidate_pool_size) if candidate_index else platform.vehicles
        eligible = [vehicle for vehicle in pool if vehicle.remaining_capacity > 0]
        ranked = [
            (router.lower_bound_distance(vehicle.current_node, parcel.node_id), vehicle)
            for vehicle in eligible
        ]
        ranked.sort(key=lambda item: item[0])
        for lower_bound, vehicle in ranked[:top_k_ev]:
            if lower_bound > vehicle.service_radius_km or now + lower_bound / speed_km_per_s > parcel.deadline:
                continue
            result = best_insertion(vehicle, parcel, now, router, speed_km_per_s)
            if result is not None:
                candidates.append((result[0], result[1], vehicle))
        if not candidates:
            residuals.append(parcel)
            continue
        extra_distance, index, vehicle = min(candidates, key=lambda item: item[0])
        if parcel.fare - cost_per_km * extra_distance <= 0:
            residuals.append(parcel)
            continue
        vehicle.schedule.insert(index, parcel)
        assignments.append(Assignment(
            parcel.parcel_id, platform.platform_id, vehicle.vehicle_id,
            parcel.fare - cost_per_km * extra_distance, index, is_cross_platform,
        ))
    return assignments, residuals
