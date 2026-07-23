"""Continuous Chengdu simulation with dynamic EV schedules and always-bid auctions."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import asin, cos, radians, sin, sqrt
from time import perf_counter
from typing import Iterable, List

from .matching import advance_vehicle, assign_parcels, best_insertion
from .models import Assignment, BatchResult, ExperimentMetrics, Parcel, Platform
from .monitoring import TrainingMonitor
from .router import RoadRouter


@dataclass(frozen=True)
class FLTAConfig:
    batch_size_s: int = 20
    speed_km_per_s: float = 0.02
    cost_per_km: float = 0.1
    training_log_path: str = "output/training/metrics.jsonl"
    basic_fare: float = 2.0
    revenue_sharing_ratio: float = 0.7
    predefined_threshold_t_bar_d_s: int = 120
    platform_preferences: dict = field(default_factory=dict)


class AlwaysBidPolicy:
    """Baseline requested for this phase: every feasible platform bids."""

    def should_bid(self, *_args, **_kwargs) -> bool:
        return True


class FLTAEngine:
    def __init__(self, platforms: Iterable[Platform], router: RoadRouter, config: FLTAConfig, policy=None) -> None:
        self.platforms = {platform.platform_id: platform for platform in platforms}
        self.router = router
        self.config = config
        self.policy = policy or AlwaysBidPolicy()
        self._arrival_queue = sorted(
            ((parcel.arrival_time, platform_id, parcel) for platform_id, platform in self.platforms.items() for parcel in platform.local_parcels),
            key=lambda item: (item[0], item[1], item[2].parcel_id),
        )
        self._arrival_cursor = 0
        self._deferred: dict[str, Parcel] = {}
        self._assigned_ids: set[str] = set()
        self._completed_ids: set[str] = set()
        self._expired_ids: set[str] = set()
        self._batch_times: List[float] = []
        self._local_utility = 0.0
        self._cross_platform_welfare = 0.0
        self._local_gross_revenue = 0.0
        self._local_travel_cost = 0.0
        self._public_platform_revenue = 0.0
        self._public_travel_cost = 0.0
        self._public_potential_qualities: List[float] = []
        self.monitor = TrainingMonitor(config.training_log_path)

    @property
    def next_arrival_time(self):
        return None if self._arrival_cursor >= len(self._arrival_queue) else self._arrival_queue[self._arrival_cursor][0]

    def _collect_arrivals(self, now: int) -> dict[str, List[Parcel]]:
        arrivals = {platform_id: [] for platform_id in self.platforms}
        end = now + self.config.batch_size_s
        while self._arrival_cursor < len(self._arrival_queue) and self._arrival_queue[self._arrival_cursor][0] < end:
            _, platform_id, parcel = self._arrival_queue[self._arrival_cursor]
            arrivals[platform_id].append(parcel)
            self._arrival_cursor += 1
        return arrivals

    def _advance_all_vehicles(self, now: int, result: BatchResult) -> None:
        for platform in self.platforms.values():
            for vehicle in platform.vehicles:
                for task in advance_vehicle(vehicle, now, self.router, self.config.speed_km_per_s):
                    if task.kind == "pickup":
                        if now <= task.deadline:
                            self._completed_ids.add(task.parcel_id)
                            result.completed_pickups.append(task)
                        else:
                            self._expired_ids.add(task.parcel_id)
                            result.expired_parcels.append(task)
                    elif task.kind == "dropoff":
                        result.completed_dropoffs.append(task)

    @staticmethod
    def _distance_km(left, right) -> float:
        longitude_a, latitude_a = left
        longitude_b, latitude_b = right
        d_latitude, d_longitude = radians(latitude_b - latitude_a), radians(longitude_b - longitude_a)
        value = sin(d_latitude / 2) ** 2 + cos(radians(latitude_a)) * cos(radians(latitude_b)) * sin(d_longitude / 2) ** 2
        return 6371.0088 * 2 * asin(sqrt(value))

    def potential_quality(self, platform: Platform, parcel: Parcel, now: int) -> float:
        available = [vehicle for vehicle in platform.vehicles if vehicle.remaining_capacity > 0]
        if not available:
            return 0.0
        remaining_slack_s = max(0, parcel.deadline - now)
        pickup_radius_km = min(self.config.predefined_threshold_t_bar_d_s, remaining_slack_s) * self.config.speed_km_per_s
        in_public_region = sum(self._distance_km(vehicle.location, parcel.location) <= pickup_radius_km for vehicle in available)
        return in_public_region / len(available)

    def service_quality(self, platform: Platform, parcel: Parcel, now: int) -> float:
        preferences = self.config.platform_preferences.get(platform.platform_id, {})
        alpha = float(preferences.get("alpha_potential_quality", 0.5))
        beta = float(preferences.get("beta_historical_quality", 0.5))
        historical = float(preferences.get("historical_service_quality", 0.8))
        if alpha < 0 or beta < 0 or alpha + beta <= 0:
            raise ValueError(f"invalid quality weights for {platform.platform_id}")
        return (alpha * self.potential_quality(platform, parcel, now) + beta * historical) / (alpha + beta)

    def _cross_platform_assign(self, parcel: Parcel, now: int, batch_decisions: dict[str, dict[str, bool]] | None = None) -> Assignment | None:
        # Bid-or-not is always 1. A platform is a bidder only when it has a valid insertion.
        choices = []
        for platform in self.platforms.values():
            if platform.platform_id == parcel.source_platform_id:
                continue
            if batch_decisions is not None:
                should_bid = batch_decisions.get(platform.platform_id, {}).get(parcel.parcel_id, False)
            else:
                should_bid = self.policy.should_bid(platform, parcel, now)
            if not should_bid:
                continue
            for vehicle in platform.vehicles:
                candidate = best_insertion(vehicle, parcel, now, self.router, self.config.speed_km_per_s)
                if candidate is not None:
                    choices.append((candidate[0], candidate[1], platform, vehicle))
        if not choices:
            return None
        extra_distance, index, platform, vehicle = min(choices, key=lambda item: item[0])
        vehicle.schedule.insert(index, parcel)
        self._assigned_ids.add(parcel.parcel_id)
        potential_quality = self.potential_quality(platform, parcel, now)
        # Social welfare is customer fare minus travel cost. Platform compensation
        # is reported separately for later local/public-return calibration.
        self._cross_platform_welfare += parcel.fare - self.config.cost_per_km * extra_distance
        self._public_platform_revenue += self.config.basic_fare + self.config.revenue_sharing_ratio * parcel.fare
        self._public_travel_cost += self.config.cost_per_km * extra_distance
        self._public_potential_qualities.append(potential_quality)
        return Assignment(
            parcel.parcel_id, platform.platform_id, vehicle.vehicle_id,
            parcel.fare - self.config.cost_per_km * extra_distance, index, True,
        )

    def _has_active_scheduled_tasks(self) -> bool:
        return any(vehicle.schedule for platform in self.platforms.values() for vehicle in platform.vehicles)

    def run_batch(self, batch_index: int, now: int) -> BatchResult:
        started_at = perf_counter()
        result = BatchResult(batch_index)
        self._advance_all_vehicles(now, result)
        arrivals = self._collect_arrivals(now)
        public = [parcel for parcel in self._deferred.values() if now < parcel.deadline]
        for parcel in self._deferred.values():
            if now >= parcel.deadline:
                self._expired_ids.add(parcel.parcel_id)
                result.expired_parcels.append(parcel)
        self._deferred = {}

        for platform_id, platform in self.platforms.items():
            assignments, residuals = assign_parcels(
                platform, arrivals[platform_id], now, self.router, self.config.speed_km_per_s, self.config.cost_per_km,
            )
            result.local_assignments.extend(assignments)
            self._assigned_ids.update(assignment.parcel_id for assignment in assignments)
            self._local_utility += sum(assignment.utility for assignment in assignments)
            self._local_gross_revenue += sum(arrivals_by_id[assignment.parcel_id].fare for assignment in assignments) if (arrivals_by_id := {item.parcel_id: item for item in arrivals[platform_id]}) else 0.0
            self._local_travel_cost += sum(arrivals_by_id[assignment.parcel_id].fare - assignment.utility for assignment in assignments)
            public.extend(residuals)

        batch_decisions = None
        if hasattr(self.policy, "should_bid_batch"):
            batch_decisions = {
                platform.platform_id: self.policy.should_bid_batch(platform, public, now)
                for platform in self.platforms.values()
            }
        for parcel in public:
            assignment = self._cross_platform_assign(parcel, now, batch_decisions)
            if assignment is not None:
                result.cross_platform_assignments.append(assignment)
            else:
                result.deferred_parcels.append(parcel)
        self._deferred = {parcel.parcel_id: parcel for parcel in result.deferred_parcels}
        result.processing_time_s = perf_counter() - started_at
        self._batch_times.append(result.processing_time_s)
        metrics = self.metrics()
        event = {
            "batch_index": batch_index,
            "local_scheduled": len(result.local_assignments),
            "cross_scheduled": len(result.cross_platform_assignments),
            "pickup_completed": len(result.completed_pickups),
            "dropoff_completed": len(result.completed_dropoffs),
            "deferred": len(result.deferred_parcels),
            "expired": len(result.expired_parcels),
            "batch_time_s": result.processing_time_s,
            "total_utility": metrics.total_utility,
            "completion_rate": metrics.completion_rate,
            "mean_batch_time_s": metrics.mean_batch_time_s,
            "local_gross_revenue": metrics.local_gross_revenue,
            "local_travel_cost": metrics.local_travel_cost,
            "public_platform_revenue": metrics.public_platform_revenue,
            "public_travel_cost": metrics.public_travel_cost,
            "mean_public_potential_quality": metrics.mean_public_potential_quality,
        }
        for platform_id, platform in self.platforms.items():
            event[f"platform/{platform_id}/available_evs"] = sum(vehicle.remaining_capacity > 0 for vehicle in platform.vehicles)
            event[f"platform/{platform_id}/remaining_capacity"] = sum(vehicle.remaining_capacity for vehicle in platform.vehicles)
            event[f"platform/{platform_id}/scheduled_stops"] = sum(len(vehicle.schedule) for vehicle in platform.vehicles)
        self.monitor.log(event)
        return result

    def run_continuous(self, max_batches: int | None = None) -> List[BatchResult]:
        if self.next_arrival_time is None:
            return []
        now = self.next_arrival_time
        results = []
        while self.next_arrival_time is not None or self._deferred or self._has_active_scheduled_tasks():
            if max_batches is not None and len(results) >= max_batches:
                break
            if not self._deferred and not self._has_active_scheduled_tasks() and self.next_arrival_time is not None and now < self.next_arrival_time:
                now = self.next_arrival_time
            results.append(self.run_batch(len(results), now))
            now += self.config.batch_size_s
        return results

    def metrics(self) -> ExperimentMetrics:
        total = self._arrival_cursor
        completed = len(self._completed_ids)
        total_time = sum(self._batch_times)
        count = len(self._batch_times)
        return ExperimentMetrics(
            total_arrived_tasks=total, completed_tasks=completed, expired_tasks=len(self._expired_ids),
            pending_tasks=len(self._deferred) + sum(task.kind == "pickup" for platform in self.platforms.values() for vehicle in platform.vehicles for task in vehicle.schedule),
            local_utility=self._local_utility, cross_platform_welfare=self._cross_platform_welfare,
            total_utility=self._local_utility + self._cross_platform_welfare,
            completion_rate=completed / total if total else 0.0, processed_batches=count,
            total_batch_time_s=total_time, mean_batch_time_s=total_time / count if count else 0.0,
            local_gross_revenue=self._local_gross_revenue, local_travel_cost=self._local_travel_cost,
            public_platform_revenue=self._public_platform_revenue, public_travel_cost=self._public_travel_cost,
            mean_public_potential_quality=(sum(self._public_potential_qualities) / len(self._public_potential_qualities)
                                            if self._public_potential_qualities else 0.0),
        )
