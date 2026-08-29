"""Pure experiment specifications and deterministic Chengdu sweep presets.

This module deliberately contains no simulator imports.  A point describes the
inputs a runner needs, while the runner remains responsible for preparing the
real :class:`env.Environment` instance.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2b
from math import isfinite
from types import MappingProxyType
from typing import Any, Mapping, Sequence


ALGORITHM_METHODS: tuple[str, ...] = (
    "localsum",
    "rl-capa",
    "mra",
    "impgta",
    "fed-ltd",
    "flta",
)
SWEEP_AXES: tuple[str, ...] = (
    "parcel_num",
    "ev_num",
    "capacity",
    "platform_num",
    "serving_range",
)
DEFAULT_COMPARISON_AXIS = "default"

_AXIS_VALUES: Mapping[str, Mapping[str, tuple[int | float, ...]]] = {
    "small": MappingProxyType(
        {
            "parcel_num": (100, 200, 300, 400, 500),
            "ev_num": (5, 10, 15, 20, 30),
            "capacity": (10, 20, 30, 40, 50),
            "platform_num": (2, 3, 4),
            "serving_range": (0.5, 1.0, 1.5, 2.0, 2.5),
        }
    ),
    "formal_cd": MappingProxyType(
        {
            "parcel_num": (5000, 20000, 50000, 100000, 200000),
            "ev_num": (1000, 2000, 3000, 4000, 5000),
            "capacity": (20, 30, 50, 80, 100),
            "platform_num": (2, 4, 8, 12, 16),
            "serving_range": (1, 2, 5, 10, 20),
        }
    ),
    "formal_cainiao": MappingProxyType(
        {
            "parcel_num": (500, 1000, 2000, 5000, 10000),
            "ev_num": (100, 150, 200, 300, 500),
            "capacity": (20, 30, 50, 80, 100),
            "platform_num": (2, 4, 8, 12, 16),
            "serving_range": (1, 2, 4, 8, 10),
        }
    ),
    "formal_cainiao_long": MappingProxyType(
        {
            "parcel_num": (500, 1000, 2000, 5000, 10000),
            "ev_num": (100, 150, 200, 300, 500),
            "capacity": (20, 30, 50, 80, 100),
            "platform_num": (2, 4, 8, 12, 16),
            "serving_range": (1, 2, 4, 8, 10),
        }
    ),
}

FORMAL_WINDOW_START_S = 8 * 60 * 60
FORMAL_WINDOW_END_S = 9 * 60 * 60
FORMAL_PICKUP_DEADLINE_S = 12 * 60


@dataclass(frozen=True, slots=True)
class PresetSpec:
    """A named sweep preset with one deterministic data-window contract."""

    name: str
    axis_values: Mapping[str, tuple[int | float, ...]]
    defaults: Mapping[str, int | float]
    window_start_s: int
    window_end_s: int
    pickup_deadline_s: int | None

    def __post_init__(self) -> None:
        if self.name not in _AXIS_VALUES:
            raise ValueError(f"unknown experiment preset: {self.name}")
        if self.window_start_s < 0 or self.window_end_s <= self.window_start_s:
            raise ValueError("preset time window must be a positive interval")
        if (
            self.pickup_deadline_s is not None
            and (
                type(self.pickup_deadline_s) is not int
                or self.pickup_deadline_s <= 0
            )
        ):
            raise ValueError("preset pickup deadline must be a positive integer")
        values = {
            axis: tuple(values)
            for axis, values in self.axis_values.items()
        }
        if tuple(sorted(values)) != tuple(sorted(SWEEP_AXES)):
            raise ValueError("preset axes do not cover the supported sweep axes")
        if any(not values[axis] for axis in SWEEP_AXES):
            raise ValueError("preset sweep axes cannot be empty")
        defaults = dict(self.defaults)
        for axis in SWEEP_AXES:
            if axis not in defaults:
                raise ValueError(f"preset defaults omit {axis}")
        object.__setattr__(self, "axis_values", MappingProxyType(values))
        object.__setattr__(self, "defaults", MappingProxyType(defaults))


PRESETS: Mapping[str, PresetSpec] = MappingProxyType(
    {
        "small": PresetSpec(
            name="small",
            axis_values=_AXIS_VALUES["small"],
            defaults={
                "parcel_num": 300,
                "ev_num": 10,
                "capacity": 30,
                "platform_num": 4,
                "serving_range": 1.5,
            },
            window_start_s=8 * 60 * 60,
            window_end_s=9 * 60 * 60,
            pickup_deadline_s=None,
        ),
        "formal_cd": PresetSpec(
            name="formal_cd",
            axis_values=_AXIS_VALUES["formal_cd"],
            defaults={
                "parcel_num": 20_000,
                "ev_num": 2_000,
                "capacity": 50,
                "platform_num": 4,
                "serving_range": 5,
            },
            window_start_s=FORMAL_WINDOW_START_S,
            window_end_s=FORMAL_WINDOW_END_S,
            pickup_deadline_s=FORMAL_PICKUP_DEADLINE_S,
        ),
        "formal_cainiao": PresetSpec(
            name="formal_cainiao",
            axis_values=_AXIS_VALUES["formal_cainiao"],
            defaults={
                "parcel_num": 5_000,
                "ev_num": 200,
                "capacity": 50,
                "platform_num": 4,
                "serving_range": 4,
            },
            window_start_s=13 * 60 * 60,
            window_end_s=14 * 60 * 60,
            pickup_deadline_s=10 * 60,
        ),
        "formal_cainiao_long": PresetSpec(
            name="formal_cainiao_long",
            axis_values=_AXIS_VALUES["formal_cainiao_long"],
            defaults={
                "parcel_num": 10_000,
                "ev_num": 200,
                "capacity": 50,
                "platform_num": 4,
                "serving_range": 4,
            },
            window_start_s=8 * 60 * 60,
            window_end_s=22 * 60 * 60,
            pickup_deadline_s=10 * 60,
        ),
    }
)

# Keep the historical name as a lookup alias while retaining one canonical
# preset identity for point IDs, seeds, and downstream runner configuration.
PRESETS = MappingProxyType({**PRESETS, "formal": PRESETS["formal_cd"]})


def get_preset(name: str) -> PresetSpec:
    """Return a validated named preset."""

    try:
        return PRESETS[name]
    except KeyError as error:
        raise ValueError(f"unknown experiment preset: {name}") from error


def split_total_evenly(
    total: int,
    platform_num: int,
    *,
    prefix: str = "P",
) -> Mapping[str, int]:
    """Split a federation-wide integer total over ``P1..Pn`` deterministically.

    The first platforms receive the remainder, so the result is reproducible
    and differs by at most one item between platforms.
    """

    if type(total) is not int or total < 0:
        raise ValueError("total must be a non-negative integer")
    if type(platform_num) is not int or platform_num <= 0:
        raise ValueError("platform_num must be a positive integer")
    quotient, remainder = divmod(total, platform_num)
    return MappingProxyType(
        {
            f"{prefix}{index}": quotient + int(index <= remainder)
            for index in range(1, platform_num + 1)
        }
    )


def parcel_totals(
    pickup_total: int,
    *,
    dropoff_ratio: int = 3,
    pickup_ratio: int = 7,
) -> tuple[int, int]:
    """Return ``(pickup_total, dropoff_total)`` from a pickup federation total.

    ``parcel_num`` in the experiment axes is the pickup total.  Dropoffs are a
    separate task population and use the nearest integer to 3/7 of pickup.
    """

    if type(pickup_total) is not int or pickup_total <= 0:
        raise ValueError("pickup_total must be a positive integer")
    if type(dropoff_ratio) is not int or dropoff_ratio <= 0:
        raise ValueError("dropoff_ratio must be a positive integer")
    if type(pickup_ratio) is not int or pickup_ratio <= 0:
        raise ValueError("pickup_ratio must be a positive integer")
    dropoff_total = int(
        (pickup_total * dropoff_ratio + pickup_ratio // 2) // pickup_ratio
    )
    return pickup_total, max(0, dropoff_total)


def derive_point_seed(
    master_seed: int,
    *,
    preset: str,
    axis_name: str,
    axis_value: int | float | None,
) -> int:
    """Derive a stable parameterized seed without depending on Python hashing."""

    if type(master_seed) is not int or master_seed < 0:
        raise ValueError("master_seed must be a non-negative integer")
    payload = f"{master_seed}\0{preset}\0{axis_name}\0{axis_value!r}".encode()
    digest = blake2b(payload, digest_size=8, person=b"exp-point-v1").digest()
    return int.from_bytes(digest, "big") & (2**63 - 1)


@dataclass(frozen=True, slots=True)
class ExperimentPoint:
    """One immutable experiment point passed to a strategy runner."""

    preset: str
    axis_name: str
    axis_value: int | float | None
    seed: int
    parcel_num: int
    ev_num: int
    platform_num: int
    capacity: int | float
    serving_range_km: float
    window_start_s: int
    window_end_s: int
    pickup_counts_by_platform: Mapping[str, int]
    dropoff_counts_by_platform: Mapping[str, int]
    ev_counts_by_platform: Mapping[str, int]

    def __post_init__(self) -> None:
        selected = get_preset(self.preset)
        object.__setattr__(self, "preset", selected.name)
        if self.axis_name != DEFAULT_COMPARISON_AXIS and self.axis_name not in SWEEP_AXES:
            raise ValueError(f"unsupported point axis: {self.axis_name}")
        if self.axis_name == DEFAULT_COMPARISON_AXIS and self.axis_value is not None:
            raise ValueError("default comparison cannot have an axis value")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("point seed must be a non-negative integer")
        if type(self.parcel_num) is not int or self.parcel_num <= 0:
            raise ValueError("parcel_num must be a positive integer")
        if type(self.ev_num) is not int or self.ev_num <= 0:
            raise ValueError("ev_num must be a positive integer")
        if type(self.platform_num) is not int or self.platform_num <= 0:
            raise ValueError("platform_num must be a positive integer")
        try:
            capacity = float(self.capacity)
            serving_range_km = float(self.serving_range_km)
        except (TypeError, ValueError) as error:
            raise ValueError("capacity and serving_range_km must be numeric") from error
        if not isfinite(capacity) or capacity <= 0:
            raise ValueError("capacity must be positive and finite")
        if not isfinite(serving_range_km) or serving_range_km <= 0:
            raise ValueError("serving_range_km must be positive and finite")
        object.__setattr__(self, "capacity", capacity)
        object.__setattr__(self, "serving_range_km", serving_range_km)
        if self.window_start_s < 0 or self.window_end_s <= self.window_start_s:
            raise ValueError("point time window must be a positive interval")
        expected_platforms = tuple(f"P{index}" for index in range(1, self.platform_num + 1))
        for name, values in (
            ("pickup_counts_by_platform", self.pickup_counts_by_platform),
            ("dropoff_counts_by_platform", self.dropoff_counts_by_platform),
            ("ev_counts_by_platform", self.ev_counts_by_platform),
        ):
            if not isinstance(values, Mapping):
                raise TypeError(f"{name} must be a mapping")
            if set(values) != set(expected_platforms):
                raise ValueError(f"{name} must cover P1..P{self.platform_num}")
            if any(type(value) is not int or value < 0 for value in values.values()):
                raise ValueError(f"{name} must contain non-negative integers")
            object.__setattr__(
                self,
                name,
                MappingProxyType(
                    {
                        platform_id: values[platform_id]
                        for platform_id in expected_platforms
                    }
                ),
            )
        if sum(self.pickup_counts_by_platform.values()) != self.parcel_num:
            raise ValueError("pickup counts must sum to parcel_num")
        if sum(self.ev_counts_by_platform.values()) != self.ev_num:
            raise ValueError("EV counts must sum to ev_num")

    @property
    def point_id(self) -> str:
        value = "default" if self.axis_value is None else str(self.axis_value)
        return f"{self.preset}-{self.axis_name}-{value}".replace("/", "_")

    @property
    def pickup_total(self) -> int:
        return sum(self.pickup_counts_by_platform.values())

    @property
    def dropoff_total(self) -> int:
        return sum(self.dropoff_counts_by_platform.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "point_id": self.point_id,
            "preset": self.preset,
            "axis_name": self.axis_name,
            "axis_value": self.axis_value,
            "seed": self.seed,
            "parcel_num": self.parcel_num,
            "pickup_total": self.pickup_total,
            "dropoff_total": self.dropoff_total,
            "ev_num": self.ev_num,
            "platform_num": self.platform_num,
            "capacity": float(self.capacity),
            "serving_range_km": float(self.serving_range_km),
            "window_start_s": self.window_start_s,
            "window_end_s": self.window_end_s,
            "pickup_counts_by_platform": dict(self.pickup_counts_by_platform),
            "dropoff_counts_by_platform": dict(self.dropoff_counts_by_platform),
            "ev_counts_by_platform": dict(self.ev_counts_by_platform),
        }


def build_sweep_points(
    *,
    preset: str = "small",
    axis: str = DEFAULT_COMPARISON_AXIS,
    master_seed: int = 20260717,
    overrides: Mapping[str, int | float] | None = None,
) -> tuple[ExperimentPoint, ...]:
    """Build deterministic points for one axis or the default comparison."""

    selected = get_preset(preset)
    if axis != DEFAULT_COMPARISON_AXIS and axis not in SWEEP_AXES:
        raise ValueError(f"unsupported sweep axis: {axis}")
    values: Sequence[int | float | None] = (
        (None,) if axis == DEFAULT_COMPARISON_AXIS else selected.axis_values[axis]
    )
    base = dict(selected.defaults)
    if overrides:
        unknown = set(overrides) - set(SWEEP_AXES)
        if unknown:
            raise ValueError(f"unknown point override(s): {sorted(unknown)}")
        base.update(overrides)
    points: list[ExperimentPoint] = []
    for value in values:
        params = dict(base)
        if value is not None:
            params[axis] = value
        platform_num = int(params["platform_num"])
        parcel_num = int(params["parcel_num"])
        ev_num = int(params["ev_num"])
        pickup_total, dropoff_total = parcel_totals(parcel_num)
        points.append(
            ExperimentPoint(
                preset=selected.name,
                axis_name=axis,
                axis_value=value,
                seed=derive_point_seed(
                    master_seed,
                    preset=selected.name,
                    axis_name=axis,
                    axis_value=value,
                ),
                parcel_num=parcel_num,
                ev_num=ev_num,
                platform_num=platform_num,
                capacity=params["capacity"],
                serving_range_km=float(params["serving_range"]),
                window_start_s=selected.window_start_s,
                window_end_s=selected.window_end_s,
                pickup_counts_by_platform=split_total_evenly(
                    pickup_total, platform_num
                ),
                dropoff_counts_by_platform=split_total_evenly(
                    dropoff_total, platform_num
                ),
                ev_counts_by_platform=split_total_evenly(ev_num, platform_num),
            )
        )
    return tuple(points)
