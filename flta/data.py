"""Reproducible Chengdu initialization from Didi orders and region centers."""

from __future__ import annotations

import csv
import json
import math
import random
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Tuple

import pytz

from .models import ElectricVehicle, Parcel, Platform
from .router import RoadRouter


Order = Tuple[str, int, int, float, float, float, float]
NamedOrder = Tuple[str, Order]
Station = Tuple[str, str, Tuple[float, float]]
CHENGDU_TIMEZONE = pytz.timezone("Asia/Shanghai")


def _read_orders(path: Path) -> List[Order]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [
            (row[0], int(row[1]), int(row[2]), float(row[3]), float(row[4]), float(row[5]), float(row[6]))
            for row in csv.reader(handle) if len(row) >= 7
        ]


def _sample_dropoff_orders(paths: List[Path], sample_size: int, seed: int) -> List[Order]:
    """Reservoir-sample unused daily files without retaining their full contents."""
    rng = random.Random(seed)
    sample: List[Order] = []
    seen = 0
    for path in paths:
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle):
                if len(row) < 7:
                    continue
                order = (row[0], int(row[1]), int(row[2]), float(row[3]), float(row[4]), float(row[5]), float(row[6]))
                if len(sample) < sample_size:
                    sample.append(order)
                else:
                    index = rng.randrange(seen + 1)
                    if index < sample_size:
                        sample[index] = order
                seen += 1
    if not sample:
        raise ValueError("no drop-off orders found in unused daily files")
    return sample


def _read_stations(path: Path) -> List[Station]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [
            (f"region-{row['region_id']}", row["node_id"], (float(row["lng"]), float(row["lat"])))
            for row in csv.DictReader(handle)
        ]


def _distance_squared(left: Tuple[float, float], right: Tuple[float, float]) -> float:
    longitude_scale = math.cos(math.radians((left[1] + right[1]) / 2))
    return ((left[0] - right[0]) * longitude_scale) ** 2 + (left[1] - right[1]) ** 2


def _allocate_vehicle_counts(weights: List[int], total: int) -> List[int]:
    if total < len(weights):
        raise ValueError("vehicles_per_platform must be at least the number of stations")
    if total == len(weights):
        return [1] * len(weights)
    weight_sum = sum(weights)
    if not weight_sum:
        return [1 + (1 if index < total - len(weights) else 0) for index in range(len(weights))]
    remaining = total - len(weights)
    exact = [weight * remaining / weight_sum for weight in weights]
    counts = [1 + int(value) for value in exact]
    for index in sorted(range(len(weights)), key=lambda item: exact[item] - int(exact[item]), reverse=True)[: total - sum(counts)]:
        counts[index] += 1
    return counts


def _path_length(router: RoadRouter, start: str, schedule: Iterable[Parcel]) -> float:
    total, node = 0.0, start
    for parcel in schedule:
        distance, _ = router.shortest_path(node, parcel.node_id)
        if not math.isfinite(distance):
            return float("inf")
        total += distance
        node = parcel.node_id
    return total


def _insert_min_detour(vehicle: ElectricVehicle, parcel: Parcel, router: RoadRouter) -> bool:
    base = _path_length(router, vehicle.current_node, vehicle.schedule)
    best: Tuple[float, int] | None = None
    for index in range(len(vehicle.schedule) + 1):
        candidate = vehicle.schedule[:index] + [parcel] + vehicle.schedule[index:]
        length = _path_length(router, vehicle.current_node, candidate)
        if math.isfinite(length) and (best is None or length - base < best[0]):
            best = (length - base, index)
    if best is None:
        return False
    vehicle.schedule.insert(best[1], parcel)
    return True


def _serialize(platforms: List[Platform], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = []
    for platform in platforms:
        payload.append({
            "platform_id": platform.platform_id,
            "station_node": platform.station_node,
            "station_location": platform.station_location,
            "vehicles": [{
                "vehicle_id": vehicle.vehicle_id, "location": vehicle.location, "current_node": vehicle.current_node,
                "max_capacity": vehicle.max_capacity, "load": vehicle.load, "service_radius_km": vehicle.service_radius_km,
                "last_update_time": vehicle.last_update_time,
                "schedule": [parcel.__dict__ for parcel in vehicle.schedule],
                "home_station_node": vehicle.home_station_node,
                "home_station_location": vehicle.home_station_location,
                "reload_dropoff_load": vehicle.reload_dropoff_load,
                "reload_dropoff_templates": [parcel.__dict__ for parcel in vehicle.reload_dropoff_templates],
                "reload_cycle": vehicle.reload_cycle,
            } for vehicle in platform.vehicles],
            "local_parcels": [parcel.__dict__ for parcel in platform.local_parcels],
        })
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _parcel(data: dict) -> Parcel:
    return Parcel(**{**data, "location": tuple(data["location"])})


def _deserialize(path: Path) -> List[Platform]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    platforms = []
    for data in payload:
        vehicles = []
        for item in data["vehicles"]:
            schedule = [_parcel(parcel) for parcel in item["schedule"]]
            templates = [_parcel(parcel) for parcel in item.get("reload_dropoff_templates", [])]
            if not templates:
                templates = [parcel for parcel in schedule if parcel.kind == "dropoff"]
            vehicles.append(ElectricVehicle(
                item["vehicle_id"], tuple(item["location"]), item["current_node"], item["max_capacity"], item["load"],
                item["service_radius_km"], schedule, item["last_update_time"],
                home_station_node=item.get("home_station_node", data["station_node"]),
                home_station_location=tuple(item.get("home_station_location", data["station_location"])),
                reload_dropoff_load=item.get("reload_dropoff_load", len(templates)),
                reload_dropoff_templates=templates, reload_cycle=item.get("reload_cycle", 0),
            ))
        platforms.append(Platform(
            data["platform_id"], vehicles, data["station_node"], tuple(data["station_location"]),
            [_parcel(parcel) for parcel in data["local_parcels"]],
        ))
    return platforms


def _validate_state(platforms: List[Platform], platform_count: int, vehicles_per_platform: int,
                    max_capacity: int, initial_dropoff_load: int) -> None:
    valid = (
        len(platforms) == platform_count
        and all(len(platform.vehicles) == vehicles_per_platform for platform in platforms)
        and all(platform.local_parcels for platform in platforms)
        and all(vehicle.max_capacity == max_capacity and vehicle.load == initial_dropoff_load
                and len(vehicle.schedule) == initial_dropoff_load
                for platform in platforms for vehicle in platform.vehicles)
    )
    if not valid:
        raise ValueError("persisted initialization does not match experiment settings; set initialization.regenerate to true")


def load_chengdu_platforms(
    root: Path, platform_count: int, pickup_days_per_platform: int, vehicles_per_platform: int,
    max_capacity: int, initial_dropoff_load: int, service_radius_km: float,
    pickup_deadline_s: int, pickup_fare: float, dropoff_deadline_s: int, dropoff_fare: float,
    initialization: dict | None = None,
):
    """Load persisted state or build it once from one 07:00–08:00 file per platform."""
    initialization = initialization or {}
    state_path = root / initialization.get("state_path", "output/initialization/chengdu_state.json")
    if state_path.exists() and not initialization.get("regenerate", False):
        road_root = root / "dataset" / "Didichuxing" / "Chengdu" / "roadnetwork"
        platforms = _deserialize(state_path)
        _validate_state(platforms, platform_count, vehicles_per_platform, max_capacity, initial_dropoff_load)
        return platforms, _read_stations(road_root / "regions" / "region_centers.data"), RoadRouter(str(road_root / "chengdu.graphml"))
    if not 0 <= initial_dropoff_load <= max_capacity:
        raise ValueError("initial_dropoff_load must be in [0, ev_max_carrying_capacity]")
    road_root = root / "dataset" / "Didichuxing" / "Chengdu" / "roadnetwork"
    router = RoadRouter(str(road_root / "chengdu.graphml"))
    stations = _read_stations(road_root / "regions" / "region_centers.data")
    order_files = sorted((root / "dataset" / "Didichuxing" / "Chengdu" / "dataset").glob("order_*"))
    required_pickup_files = platform_count * pickup_days_per_platform
    if len(order_files) <= required_pickup_files:
        raise ValueError("need unused daily files for persistent drop-off sampling")
    hour = int(initialization.get("pickup_start_hour", 7))
    duration_s = int(initialization.get("pickup_duration_s", 3600))
    seed = int(initialization.get("seed", 20260717))
    first_day = datetime.fromtimestamp(_read_orders(order_files[0])[0][1], CHENGDU_TIMEZONE)
    reference_start = int(first_day.replace(hour=hour, minute=0, second=0, microsecond=0).timestamp())
    platform_pickups: List[List[NamedOrder]] = []
    for platform_index in range(platform_count):
        start = platform_index * pickup_days_per_platform
        pickups: List[NamedOrder] = []
        for file_path in order_files[start:start + pickup_days_per_platform]:
            orders = _read_orders(file_path)
            day_start = datetime.fromtimestamp(orders[0][1], CHENGDU_TIMEZONE).replace(hour=hour, minute=0, second=0, microsecond=0)
            window_start = int(day_start.timestamp())
            pickups.extend((file_path.stem, order) for order in orders if window_start <= order[1] < window_start + duration_s)
        if not pickups:
            raise ValueError(f"no pickup orders for platform P{platform_index + 1}")
        platform_pickups.append(sorted(pickups, key=lambda item: item[1][1]))
    dropoff_orders = _sample_dropoff_orders(
        order_files[required_pickup_files:], int(initialization.get("dropoff_reservoir_size", 10000)), seed,
    )
    platforms: List[Platform] = []
    for platform_index, pickup_orders in enumerate(platform_pickups):
        region_weights = [0] * len(stations)
        nearest_regions = []
        for _, order in pickup_orders:
            location = (order[3], order[4])
            region = min(range(len(stations)), key=lambda index: _distance_squared(location, stations[index][2]))
            nearest_regions.append(region)
            region_weights[region] += 1
        vehicle_counts = _allocate_vehicle_counts(region_weights, vehicles_per_platform)
        platform_id = f"P{platform_index + 1}"
        vehicles = []
        for region_index, count in enumerate(vehicle_counts):
            region_id, region_node, region_location = stations[region_index]
            for _ in range(count):
                vehicle_id = f"{platform_id}-EV{len(vehicles) + 1}"
                vehicles.append(ElectricVehicle(
                    vehicle_id, region_location, region_node, max_capacity, initial_dropoff_load, service_radius_km,
                    last_update_time=int(reference_start), home_station_node=region_node,
                    home_station_location=region_location, reload_dropoff_load=initial_dropoff_load,
                ))
        platform = Platform(platform_id, vehicles, vehicles[0].current_node, vehicles[0].location)
        for (source_file, order), region_index in zip(pickup_orders, nearest_regions):
            order_id, arrival, _, start_lng, start_lat, _, _ = order
            day_start = datetime.fromtimestamp(arrival, CHENGDU_TIMEZONE).replace(hour=hour, minute=0, second=0, microsecond=0)
            mapped_arrival = int(reference_start + arrival - day_start.timestamp())
            location = (start_lng, start_lat)
            platform.local_parcels.append(Parcel(
                f"pickup-{platform_id}-{source_file}-{order_id}", "pickup", location, router.nearest_node(location), mapped_arrival,
                mapped_arrival + pickup_deadline_s, pickup_fare, platform_id,
            ))
        rng = random.Random(seed + platform_index)
        for vehicle in vehicles:
            selected = 0
            candidates = dropoff_orders
            attempts = 0
            while selected < initial_dropoff_load and attempts < len(candidates) * 3:
                attempts += 1
                order = candidates[rng.randrange(len(candidates))]
                location = (order[5], order[6])
                node_id = router.nearest_node(location)
                distance, _ = router.shortest_path(vehicle.current_node, node_id)
                if not math.isfinite(distance) or distance > service_radius_km:
                    continue
                parcel = Parcel(
                    f"dropoff-{platform_id}-{vehicle.vehicle_id}-{selected}-{order[0]}", "dropoff", location, node_id,
                    int(reference_start), int(reference_start) + dropoff_deadline_s, dropoff_fare, platform_id,
                )
                if _insert_min_detour(vehicle, parcel, router):
                    selected += 1
            if selected != initial_dropoff_load:
                raise RuntimeError(f"cannot sample enough in-range drop-offs for {vehicle.vehicle_id}")
            vehicle.reload_dropoff_templates = list(vehicle.schedule)
        platforms.append(platform)
    _serialize(platforms, state_path)
    return platforms, stations, router
