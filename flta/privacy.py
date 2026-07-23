"""Location obfuscation and local-DP helpers from Algorithms 1-3."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import md5
from math import asin, cos, floor, radians, sin, sqrt
from random import Random
from typing import Dict, Iterable, List, Tuple

from .models import Location, Parcel


def distance_km(left: Location, right: Location) -> float:
    longitude_a, latitude_a = left
    longitude_b, latitude_b = right
    d_latitude, d_longitude = radians(latitude_b - latitude_a), radians(longitude_b - longitude_a)
    value = sin(d_latitude / 2) ** 2 + cos(radians(latitude_a)) * cos(radians(latitude_b)) * sin(d_longitude / 2) ** 2
    return 6371.0088 * 2 * asin(sqrt(value))


@dataclass(frozen=True)
class Region:
    region_id: str
    centroid: Location


class RegionObfuscator:
    """Deadline-aware coarse-region disclosure with an LSH-style signature lookup."""

    def __init__(self, regions: Iterable[Region], bucket_width: float = 0.02,
                 predefined_threshold_t_bar_d_s: int = 120, seed: int = 7) -> None:
        self.regions = list(regions)
        if not self.regions:
            raise ValueError("at least one region is required")
        self.bucket_width = bucket_width
        self.predefined_threshold_t_bar_d_s = predefined_threshold_t_bar_d_s
        self.random = Random(seed)
        self._lookup: Dict[str, str] = {self.signature(region.centroid): region.region_id for region in self.regions}

    def signature(self, location: Location) -> str:
        # Grid-LSH signature followed by MD5 exactly as the paper's lookup abstraction.
        lon, lat = location
        code = f"{floor(lon / self.bucket_width)}:{floor(lat / self.bucket_width)}"
        return md5(code.encode("utf-8")).hexdigest()

    def encode(self, parcel: Parcel, now: int, max_speed_km_per_s: float) -> str:
        remaining_slack_s = max(0, parcel.deadline - now)
        radius = min(self.predefined_threshold_t_bar_d_s, remaining_slack_s) * max_speed_km_per_s
        candidates = [region for region in self.regions if distance_km(region.centroid, parcel.location) <= radius]
        if not candidates:
            candidates = [min(self.regions, key=lambda region: distance_km(region.centroid, parcel.location))]
        return self.signature(self.random.choice(candidates).centroid)

    def decode(self, secure_signature: str) -> str:
        try:
            return self._lookup[secure_signature]
        except KeyError as error:
            raise ValueError("unknown secure region signature") from error
