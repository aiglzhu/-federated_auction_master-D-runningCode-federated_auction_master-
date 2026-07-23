"""Dynamic EV, pickup, and drop-off entities for Chengdu simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


Location = Tuple[float, float]  # (longitude, latitude)


@dataclass(frozen=True)
class Parcel:
    parcel_id: str
    kind: str  # "pickup" or "dropoff"
    location: Location
    node_id: str
    arrival_time: int
    deadline: int
    fare: float
    source_platform_id: str

    @property
    def load_change(self) -> int:
        if self.kind == "pickup":
            return 1
        return -1 if self.kind == "dropoff" else 0


@dataclass
class ElectricVehicle:
    vehicle_id: str
    location: Location
    current_node: str
    max_capacity: int
    load: int
    service_radius_km: float
    schedule: List[Parcel] = field(default_factory=list)
    last_update_time: int = 0
    active_path: List[str] = field(default_factory=list)
    active_path_length_km: float = 0.0
    active_progress_km: float = 0.0
    home_station_node: str = ""
    home_station_location: Optional[Location] = None
    reload_dropoff_load: int = 0
    reload_dropoff_templates: List[Parcel] = field(default_factory=list)
    reload_cycle: int = 0

    @property
    def remaining_capacity(self) -> int:
        return self.max_capacity - self.load


@dataclass
class Platform:
    platform_id: str
    vehicles: List[ElectricVehicle]
    station_node: str
    station_location: Location
    local_parcels: List[Parcel] = field(default_factory=list)


@dataclass(frozen=True)
class Assignment:
    parcel_id: str
    platform_id: str
    vehicle_id: str
    utility: float
    inserted_index: int
    is_cross_platform: bool = False


@dataclass
class BatchResult:
    batch_index: int
    local_assignments: List[Assignment] = field(default_factory=list)
    cross_platform_assignments: List[Assignment] = field(default_factory=list)
    completed_pickups: List[Parcel] = field(default_factory=list)
    completed_dropoffs: List[Parcel] = field(default_factory=list)
    deferred_parcels: List[Parcel] = field(default_factory=list)
    expired_parcels: List[Parcel] = field(default_factory=list)
    processing_time_s: float = 0.0


@dataclass(frozen=True)
class ExperimentMetrics:
    total_arrived_tasks: int
    completed_tasks: int
    expired_tasks: int
    # pending_tasks 已到达、未完成、未过期的 pickup 包裹数。
    pending_tasks: int
    local_utility: float
    cross_platform_welfare: float
    total_utility: float
    completion_rate: float
    processed_batches: int
    total_batch_time_s: float
    mean_batch_time_s: float
    local_gross_revenue: float = 0.0
    local_travel_cost: float = 0.0
    public_platform_revenue: float = 0.0
    public_travel_cost: float = 0.0
    mean_public_potential_quality: float = 0.0
