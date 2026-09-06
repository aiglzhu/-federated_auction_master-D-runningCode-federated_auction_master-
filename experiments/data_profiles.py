"""Immutable data contracts owned by the built-in formal presets.

The experiment preset describes the sweep axes.  This module owns the input
data identity that those formal points use: source partitions, time window,
coordinate semantics, and road parser.  Keeping those facts together avoids
making the runner infer a data contract from a preset name at each boundary.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from config import DatasetSplit


_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_FORMAL_PRESETS = frozenset({"formal_cd", "formal_cainiao"})
_SOURCE_CRS = Literal["GCJ-02", "EPSG:4326"]
_COORDINATE_TRANSFORM = Literal["gcj02_to_wgs84", "identity"]
_ROAD_PARSERS = frozenset({"legacy-chengdu-v1", "osm-shanghai-v1"})


@dataclass(frozen=True, slots=True)
class FormalDataProfile:
    """One complete, immutable formal data contract."""

    preset: str
    profile_id: str
    dataset_name: str
    dataset_root: Path
    schema_name: Literal[
        "didi_chengdu_parcel_v2",
        "lade_shanghai_parcel_v2",
    ]
    source_groups: tuple[str, ...]
    allowed_split: DatasetSplit
    window_start_s: int
    window_end_s: int
    pickup_deadline_s: int
    station_bounds_inset_ratio: float
    source_crs: _SOURCE_CRS
    graph_crs: Literal["EPSG:4326"]
    coordinate_transform: _COORDINATE_TRANSFORM
    road_path: Path
    road_parser: str
    reference_year: int
    timezone: str = "Asia/Shanghai"
    max_map_match_distance_m: float = 1_000.0
    station_grid_parts: int = 11
    platform_day_source_groups: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.preset not in _FORMAL_PRESETS:
            raise ValueError(f"unsupported formal data profile preset: {self.preset}")
        if not self.profile_id or not self.dataset_name:
            raise ValueError("formal data profile IDs and names must be non-empty")
        dataset_root = Path(self.dataset_root).resolve()
        road_path = Path(self.road_path).resolve()
        object.__setattr__(self, "dataset_root", dataset_root)
        object.__setattr__(self, "road_path", road_path)
        if self.allowed_split is not DatasetSplit.TEST:
            raise ValueError("formal data profiles currently allow only test data")
        source_groups = tuple(self.source_groups)
        if len(source_groups) != 4 or len(set(source_groups)) != 4:
            raise ValueError("formal data profiles require four unique source groups")
        if any(
            type(source_id) is not str or not source_id or "/" in source_id
            or "\\" in source_id
            for source_id in source_groups
        ):
            raise ValueError("formal source groups must be safe non-empty basenames")
        object.__setattr__(self, "source_groups", source_groups)
        platform_day_source_groups = tuple(self.platform_day_source_groups)
        if platform_day_source_groups and (
            len(platform_day_source_groups) < 16
            or len(set(platform_day_source_groups)) != len(platform_day_source_groups)
        ):
            raise ValueError(
                "independent platform-day sources must contain at least 16 unique files"
            )
        if any(
            type(source_id) is not str
            or not source_id
            or "/" in source_id
            or "\\" in source_id
            for source_id in platform_day_source_groups
        ):
            raise ValueError(
                "independent platform-day sources must be safe non-empty basenames"
            )
        object.__setattr__(
            self,
            "platform_day_source_groups",
            platform_day_source_groups,
        )
        if self.window_start_s < 0 or self.window_end_s <= self.window_start_s:
            raise ValueError("formal profile window must be a positive interval")
        if type(self.pickup_deadline_s) is not int or self.pickup_deadline_s <= 0:
            raise ValueError("formal profile pickup deadline must be positive")
        if self.road_parser not in _ROAD_PARSERS:
            raise ValueError(f"unsupported formal road parser: {self.road_parser}")
        expected_by_schema = {
            "didi_chengdu_parcel_v2": (
                "GCJ-02",
                "gcj02_to_wgs84",
                "legacy-chengdu-v1",
            ),
            "lade_shanghai_parcel_v2": (
                "EPSG:4326",
                "identity",
                "osm-shanghai-v1",
            ),
        }
        expected_crs, expected_transform, expected_parser = expected_by_schema[
            self.schema_name
        ]
        if (
            self.source_crs,
            self.coordinate_transform,
            self.road_parser,
        ) != (expected_crs, expected_transform, expected_parser):
            raise ValueError("formal profile coordinate and road contracts disagree")
        if self.graph_crs != "EPSG:4326":
            raise ValueError("formal profile graph CRS must be EPSG:4326")
        if not 0.0 <= self.station_bounds_inset_ratio < 0.5:
            raise ValueError("formal profile station inset must be in [0, 0.5)")
        if self.max_map_match_distance_m <= 0:
            raise ValueError("formal profile map-match distance must be positive")
        if self.station_grid_parts < 2:
            raise ValueError("formal profile station grid must have at least two parts")
        if type(self.reference_year) is not int or self.reference_year <= 0:
            raise ValueError("formal profile reference year must be positive")

    def source_group_for_platform(self, platform_id: str) -> str:
        """Resolve a platform to its stable modulo-four source group."""

        if not isinstance(platform_id, str) or not platform_id.startswith("P"):
            raise KeyError(f"invalid platform ID: {platform_id}")
        suffix = platform_id[1:]
        if not suffix.isdigit() or int(suffix) <= 0:
            raise KeyError(f"invalid platform ID: {platform_id}")
        index = (int(suffix) - 1) % len(self.source_groups)
        return self.source_groups[index]

    def platform_day_source_for_platform(self, platform_id: str) -> str:
        """Resolve an independent platform-day source by numeric platform ID."""

        if not self.platform_day_source_groups:
            raise KeyError(
                f"profile {self.profile_id!r} has no independent platform-day sources"
            )
        if not isinstance(platform_id, str) or not platform_id.startswith("P"):
            raise KeyError(f"invalid platform ID: {platform_id}")
        suffix = platform_id[1:]
        if not suffix.isdigit() or int(suffix) <= 0:
            raise KeyError(f"invalid platform ID: {platform_id}")
        index = int(suffix) - 1
        try:
            return self.platform_day_source_groups[index]
        except IndexError as error:
            raise KeyError(f"platform-day source is unavailable for {platform_id}") from error

FORMAL_DATA_PROFILES: Mapping[str, FormalDataProfile] = MappingProxyType(
    {
        "formal_cd": FormalDataProfile(
            preset="formal_cd",
            profile_id="chengdu_formal",
            dataset_name="chengdu",
            dataset_root=_REPOSITORY_ROOT / "dataset/Didichuxing/Chengdu/parcel_v2",
            schema_name="didi_chengdu_parcel_v2",
            source_groups=(
                "order_20161121",
                "order_20161122",
                "order_20161123",
                "order_20161124",
            ),
            platform_day_source_groups=tuple(
                f"order_201611{day:02d}" for day in range(1, 17)
            ),
            allowed_split=DatasetSplit.TEST,
            window_start_s=13 * 60 * 60,
            window_end_s=14 * 60 * 60,
            pickup_deadline_s=720,
            station_bounds_inset_ratio=0.415,
            source_crs="GCJ-02",
            graph_crs="EPSG:4326",
            coordinate_transform="gcj02_to_wgs84",
            road_path=(
                _REPOSITORY_ROOT
                / "dataset/Didichuxing/Chengdu/roadnetwork/map_ChengDu"
            ),
            road_parser="legacy-chengdu-v1",
            reference_year=2016,
        ),
        "formal_cainiao": FormalDataProfile(
            preset="formal_cainiao",
            profile_id="shanghai_cainiao",
            dataset_name="cainiao",
            dataset_root=_REPOSITORY_ROOT / "dataset/LaDe/Shanghai/parcel_v2",
            schema_name="lade_shanghai_parcel_v2",
            source_groups=(
                "order_20260619",
                "order_20260621",
                "order_20260625",
                "order_20260626",
            ),
            allowed_split=DatasetSplit.TEST,
            window_start_s=9 * 60 * 60,
            window_end_s=10 * 60 * 60,
            pickup_deadline_s=600,
            station_bounds_inset_ratio=0.275,
            source_crs="EPSG:4326",
            graph_crs="EPSG:4326",
            coordinate_transform="identity",
            road_path=(
                _REPOSITORY_ROOT
                / "dataset/LaDe/Shanghai/roadnetwork/osm_shanghai_drive.graphml"
            ),
            road_parser="osm-shanghai-v1",
            reference_year=2026,
        ),
    }
)

# The historical short name is a lookup alias, not a second profile identity.
FORMAL_DATA_PROFILE_ALIASES: Mapping[str, str] = MappingProxyType(
    {"formal": "formal_cd"}
)


def get_formal_data_profile(name: str) -> FormalDataProfile:
    """Resolve a formal preset or its compatibility alias to one profile."""

    if not isinstance(name, str) or not name:
        raise ValueError("formal data profile name must be non-empty")
    canonical_name = FORMAL_DATA_PROFILE_ALIASES.get(name, name)
    try:
        return FORMAL_DATA_PROFILES[canonical_name]
    except KeyError as error:
        raise ValueError(f"unknown formal data profile: {name}") from error
