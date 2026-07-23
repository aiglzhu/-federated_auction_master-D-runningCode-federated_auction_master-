"""Reverse-Vickrey auction economics for feasible public-task bidders."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from typing import Iterable, Optional

if __package__:
    from .models import Parcel, Platform
else:  # Support `python flta/auction.py` from repository root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from flta.models import Parcel, Platform


@dataclass(frozen=True)
class AuctionOutcome:
    winner_id: Optional[str]
    payment: Optional[float]
    bids: dict[str, float]


class ReverseVickreyAuction:
    def __init__(self, basic_fare: float, revenue_sharing_ratio: float,
                 platform_preferences: dict, predefined_threshold_t_bar_d_s: int = 120) -> None:
        self.basic_fare = basic_fare
        self.revenue_sharing_ratio = revenue_sharing_ratio
        self.platform_preferences = platform_preferences
        self.predefined_threshold_t_bar_d_s = predefined_threshold_t_bar_d_s

    @staticmethod
    def _distance_km(left, right) -> float:
        longitude_a, latitude_a = left
        longitude_b, latitude_b = right
        d_latitude, d_longitude = radians(latitude_b - latitude_a), radians(longitude_b - longitude_a)
        value = sin(d_latitude / 2) ** 2 + cos(radians(latitude_a)) * cos(radians(latitude_b)) * sin(d_longitude / 2) ** 2
        return 6371.0088 * 2 * asin(sqrt(value))

    def potential_quality(self, platform: Platform, parcel: Parcel, now: int, max_speed_km_per_s: float) -> float:
        available = [vehicle for vehicle in platform.vehicles if vehicle.remaining_capacity > 0]
        if not available:
            return 0.0
        radius = min(self.predefined_threshold_t_bar_d_s, max(0, parcel.deadline - now)) * max_speed_km_per_s
        return sum(self._distance_km(vehicle.location, parcel.location) <= radius for vehicle in available) / len(available)

    def quality(self, platform: Platform, parcel: Parcel, now: int, max_speed_km_per_s: float) -> float:
        values = self.platform_preferences.get(platform.platform_id, {})
        alpha = float(values.get("alpha_potential_quality", 0.5))
        beta = float(values.get("beta_historical_quality", 0.5))
        historical = float(values.get("historical_service_quality", 0.8))
        return (alpha * self.potential_quality(platform, parcel, now, max_speed_km_per_s) + beta * historical) / (alpha + beta)

    def run(self, parcel: Parcel, candidates: Iterable[Platform], now: int, max_speed_km_per_s: float) -> AuctionOutcome:
        bidders = list(candidates)
        if not bidders:
            return AuctionOutcome(None, None, {})
        # Lower quote wins; second-lowest quote is the Vickrey payment.
        bids = {platform.platform_id: self.basic_fare + self.revenue_sharing_ratio * parcel.fare * self.quality(platform, parcel, now, max_speed_km_per_s)
                for platform in bidders}
        ranked = sorted(bids.items(), key=lambda item: item[1])
        return AuctionOutcome(ranked[0][0], ranked[1][1] if len(ranked) > 1 else ranked[0][1], bids)


if __name__ == "__main__":
    print("Auction module ready. Run simulation with: python Platform.py")
