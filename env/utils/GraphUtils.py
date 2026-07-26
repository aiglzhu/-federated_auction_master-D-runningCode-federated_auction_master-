"""Directed road-network, Region, and global Station utilities."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Sequence
import csv
from dataclasses import dataclass
from math import inf, isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from config import GraphConfig
from env.Domain import GeoPoint, Station


RoadGraph = nx.MultiDiGraph | nx.DiGraph


def load_road_graph(path: Path, config: GraphConfig) -> RoadGraph:
    """Load GraphML and normalize coordinates and directed edge lengths."""
    if not path.is_file():
        raise FileNotFoundError(f"road graph does not exist: {path}")
    graph = nx.read_graphml(path)
    if not graph.is_directed():
        raise ValueError("road graph must preserve directed road semantics")

    for node_id, attributes in graph.nodes(data=True):
        if not isinstance(node_id, str) or not node_id:
            raise ValueError("road node IDs must be non-empty strings")
        try:
            longitude = float(attributes[config.source_node_x_attribute])
            latitude = float(attributes[config.source_node_y_attribute])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid coordinates for road node {node_id}") from error
        if not isfinite(longitude) or not isfinite(latitude):
            raise ValueError(f"non-finite coordinates for road node {node_id}")
        attributes["x"] = longitude
        attributes["y"] = latitude

    edge_iterator = (
        graph.edges(keys=True, data=True)
        if graph.is_multigraph()
        else graph.edges(data=True)
    )
    for edge in edge_iterator:
        source, target, attributes = (
            (edge[0], edge[1], edge[3])
            if graph.is_multigraph()
            else (edge[0], edge[1], edge[2])
        )
        try:
            length_m = float(attributes[config.source_edge_length_attribute])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"invalid edge length for {source!r} -> {target!r}"
            ) from error
        if not isfinite(length_m) or length_m <= 0:
            raise ValueError(
                f"edge length must be finite and positive: "
                f"{source!r} -> {target!r}"
            )
        attributes["length_m"] = length_m
    return graph


@dataclass(frozen=True, slots=True)
class ShortestPathCacheInfo:
    hits: int
    misses: int
    current_size: int
    max_size: int


@dataclass(frozen=True, slots=True)
class _SourceShortestTree:
    predecessors: Mapping[str, tuple[str, ...]]
    distances_m: Mapping[str, float]


class RoadNetwork:
    """Exact directed routing with bounded source-tree LRU caching."""

    __slots__ = (
        "_cache_hits",
        "_cache_misses",
        "_coordinate_tree",
        "_graph",
        "_node_id_set",
        "_node_ids",
        "_source_cache",
        "_source_cache_size",
    )

    def __init__(self, graph: RoadGraph, source_cache_size: int) -> None:
        if not graph.is_directed():
            raise ValueError("RoadNetwork requires a directed graph")
        if source_cache_size <= 0:
            raise ValueError("source_cache_size must be positive")
        node_ids = tuple(sorted(graph.nodes))
        if not node_ids:
            raise ValueError("RoadNetwork requires at least one road node")
        if any(not isinstance(node_id, str) or not node_id for node_id in node_ids):
            raise ValueError("road node IDs must be non-empty strings")

        coordinates = np.empty((len(node_ids), 2), dtype=np.float64)
        for index, node_id in enumerate(node_ids):
            attributes = graph.nodes[node_id]
            try:
                longitude = float(attributes["x"])
                latitude = float(attributes["y"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"road node {node_id} lacks normalized x/y coordinates"
                ) from error
            if not isfinite(longitude) or not isfinite(latitude):
                raise ValueError(f"road node {node_id} has non-finite coordinates")
            coordinates[index] = (longitude, latitude)

        edge_iterator = (
            graph.edges(keys=True, data=True)
            if graph.is_multigraph()
            else graph.edges(data=True)
        )
        for edge in edge_iterator:
            attributes = edge[3] if graph.is_multigraph() else edge[2]
            length_m = attributes.get("length_m")
            if (
                length_m is None
                or not isfinite(float(length_m))
                or float(length_m) <= 0
            ):
                raise ValueError("every road edge requires normalized length_m")

        self._graph = graph
        self._node_ids = node_ids
        self._node_id_set = frozenset(node_ids)
        self._coordinate_tree = cKDTree(coordinates)
        self._source_cache_size = source_cache_size
        self._source_cache: OrderedDict[str, _SourceShortestTree] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0

    @property
    def node_ids(self) -> tuple[str, ...]:
        return self._node_ids

    @property
    def node_id_set(self) -> frozenset[str]:
        return self._node_id_set

    def cache_info(self) -> ShortestPathCacheInfo:
        return ShortestPathCacheInfo(
            hits=self._cache_hits,
            misses=self._cache_misses,
            current_size=len(self._source_cache),
            max_size=self._source_cache_size,
        )

    def distances_from(self, source_node_id: str) -> Mapping[str, float]:
        return self._source_tree(source_node_id).distances_m

    def shortest_distance_m(
        self,
        source_node_id: str,
        target_node_id: str,
    ) -> float:
        self._require_node(target_node_id)
        return self.distances_from(source_node_id).get(target_node_id, inf)

    def shortest_path(
        self,
        source_node_id: str,
        target_node_id: str,
    ) -> tuple[str, ...] | None:
        self._require_node(target_node_id)
        tree = self._source_tree(source_node_id)
        if target_node_id not in tree.distances_m:
            return None
        if source_node_id == target_node_id:
            return (source_node_id,)

        reverse_path = [target_node_id]
        cursor = target_node_id
        while cursor != source_node_id:
            predecessors = tree.predecessors.get(cursor, ())
            if not predecessors:
                return None
            cursor = min(predecessors)
            reverse_path.append(cursor)
        reverse_path.reverse()
        return tuple(reverse_path)

    def travel_time_s(
        self,
        source_node_id: str,
        target_node_id: str,
        speed_km_per_s: float,
    ) -> float:
        if not isfinite(speed_km_per_s) or speed_km_per_s <= 0:
            raise ValueError("speed_km_per_s must be finite and positive")
        distance_m = self.shortest_distance_m(source_node_id, target_node_id)
        return distance_m / (speed_km_per_s * 1_000.0)

    def nearest_node_id(self, point: GeoPoint) -> str:
        _, index = self._coordinate_tree.query(
            (point.longitude_deg, point.latitude_deg),
            k=1,
        )
        return self._node_ids[int(index)]

    def nearest_node_ids(
        self,
        points: Sequence[GeoPoint],
    ) -> tuple[str, ...]:
        if not points:
            return ()
        coordinates = np.empty((len(points), 2), dtype=np.float64)
        for index, point in enumerate(points):
            coordinates[index] = (point.longitude_deg, point.latitude_deg)
        _, indexes = self._coordinate_tree.query(coordinates, k=1)
        return tuple(self._node_ids[int(index)] for index in np.atleast_1d(indexes))

    def _source_tree(self, source_node_id: str) -> _SourceShortestTree:
        self._require_node(source_node_id)
        cached = self._source_cache.pop(source_node_id, None)
        if cached is not None:
            self._cache_hits += 1
            self._source_cache[source_node_id] = cached
            return cached

        self._cache_misses += 1
        predecessors, distances = nx.dijkstra_predecessor_and_distance(
            self._graph,
            source_node_id,
            weight="length_m",
        )
        tree = _SourceShortestTree(
            predecessors=MappingProxyType(
                {
                    node_id: tuple(sorted(node_predecessors))
                    for node_id, node_predecessors in predecessors.items()
                }
            ),
            distances_m=MappingProxyType(
                {
                    node_id: float(distance_m)
                    for node_id, distance_m in distances.items()
                }
            ),
        )
        self._source_cache[source_node_id] = tree
        if len(self._source_cache) > self._source_cache_size:
            self._source_cache.popitem(last=False)
        return tree

    def _require_node(self, node_id: str) -> None:
        if node_id not in self._node_id_set:
            raise KeyError(f"unknown road node: {node_id}")


@dataclass(frozen=True, slots=True, kw_only=True)
class Region:
    region_id: str
    node_ids: frozenset[str]

    def __post_init__(self) -> None:
        if not self.region_id:
            raise ValueError("region_id must be non-empty")
        if not isinstance(self.node_ids, frozenset):
            object.__setattr__(self, "node_ids", frozenset(self.node_ids))
        if not self.node_ids:
            raise ValueError("Region must contain at least one road node")
        if any(not isinstance(node_id, str) or not node_id for node_id in self.node_ids):
            raise ValueError("Region road node IDs must be non-empty strings")


class RegionIndex:
    """Immutable O(1) road-node to Region lookup."""

    __slots__ = ("_node_to_region_id", "_regions", "_regions_by_id")

    def __init__(
        self,
        *,
        regions: Iterable[Region],
        graph_node_ids: Iterable[str],
    ) -> None:
        ordered_regions = tuple(
            sorted(regions, key=lambda item: _identifier_key(item.region_id))
        )
        if not ordered_regions:
            raise ValueError("RegionIndex requires at least one Region")
        regions_by_id: dict[str, Region] = {}
        node_to_region_id: dict[str, str] = {}
        for region in ordered_regions:
            if region.region_id in regions_by_id:
                raise ValueError(f"duplicate Region ID: {region.region_id}")
            regions_by_id[region.region_id] = region
            for node_id in region.node_ids:
                if node_id in node_to_region_id:
                    raise ValueError(f"road node appears in multiple Regions: {node_id}")
                node_to_region_id[node_id] = region.region_id

        expected_nodes = frozenset(graph_node_ids)
        actual_nodes = frozenset(node_to_region_id)
        if expected_nodes != actual_nodes:
            missing = len(expected_nodes - actual_nodes)
            extra = len(actual_nodes - expected_nodes)
            raise ValueError(
                f"Region coverage mismatch: missing={missing}, extra={extra}"
            )
        self._regions = ordered_regions
        self._regions_by_id = MappingProxyType(regions_by_id)
        self._node_to_region_id = MappingProxyType(node_to_region_id)

    @property
    def regions(self) -> tuple[Region, ...]:
        return self._regions

    def region_id_for_node(self, node_id: str) -> str:
        try:
            return self._node_to_region_id[node_id]
        except KeyError as error:
            raise KeyError(f"road node has no Region: {node_id}") from error

    def region(self, region_id: str) -> Region:
        try:
            return self._regions_by_id[region_id]
        except KeyError as error:
            raise KeyError(f"unknown Region: {region_id}") from error


class StationIndex:
    """Global Station lookup and directed nearest-reachable query."""

    __slots__ = (
        "_nearest_by_source",
        "_road_network",
        "_stations",
        "_stations_by_id",
    )

    def __init__(
        self,
        *,
        stations: Iterable[Station],
        road_network: RoadNetwork,
    ) -> None:
        ordered_stations = tuple(
            sorted(stations, key=lambda item: _identifier_key(item.station_id))
        )
        if not ordered_stations:
            raise ValueError("StationIndex requires at least one Station")
        stations_by_id: dict[str, Station] = {}
        for station in ordered_stations:
            if station.station_id in stations_by_id:
                raise ValueError(f"duplicate Station ID: {station.station_id}")
            if station.road_node_id not in road_network.node_id_set:
                raise ValueError(
                    f"Station {station.station_id} is not on the road graph"
                )
            stations_by_id[station.station_id] = station
        self._stations = ordered_stations
        self._stations_by_id = MappingProxyType(stations_by_id)
        self._road_network = road_network
        self._nearest_by_source: dict[str, Station | None] = {}

    @property
    def stations(self) -> tuple[Station, ...]:
        return self._stations

    def station(self, station_id: str) -> Station:
        try:
            return self._stations_by_id[station_id]
        except KeyError as error:
            raise KeyError(f"unknown Station: {station_id}") from error

    def nearest_reachable_station(
        self,
        source_node_id: str,
    ) -> Station | None:
        if source_node_id in self._nearest_by_source:
            return self._nearest_by_source[source_node_id]
        distances = self._road_network.distances_from(source_node_id)
        best: tuple[float, str, Station] | None = None
        for station in self._stations:
            distance_m = distances.get(station.road_node_id)
            if distance_m is None:
                continue
            candidate = (distance_m, station.station_id, station)
            if best is None or candidate[:2] < best[:2]:
                best = candidate
        nearest = None if best is None else best[2]
        self._nearest_by_source[source_node_id] = nearest
        return nearest


def load_precomputed_regions_and_stations(
    *,
    region_nodes_path: Path,
    station_centers_path: Path,
    road_network: RoadNetwork,
) -> tuple[RegionIndex, StationIndex]:
    """Build deterministic global Region/Station indexes from checked CSV assets."""
    nodes_by_region: dict[str, set[str]] = {}
    seen_nodes: set[str] = set()
    with region_nodes_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        _require_csv_fields(reader, region_nodes_path)
        for row in reader:
            region_id = _canonical_region_id(row["region_id"])
            node_id = row["node_id"]
            if node_id not in road_network.node_id_set:
                raise ValueError(f"Region file references unknown node: {node_id}")
            if node_id in seen_nodes:
                raise ValueError(f"duplicate road node in Region file: {node_id}")
            _validate_csv_coordinate(row)
            nodes_by_region.setdefault(region_id, set()).add(node_id)
            seen_nodes.add(node_id)
    region_index = RegionIndex(
        regions=(
            Region(region_id=region_id, node_ids=frozenset(node_ids))
            for region_id, node_ids in nodes_by_region.items()
        ),
        graph_node_ids=road_network.node_ids,
    )

    stations: list[Station] = []
    seen_station_regions: set[str] = set()
    with station_centers_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        _require_csv_fields(reader, station_centers_path)
        for row in reader:
            region_id = _canonical_region_id(row["region_id"])
            if region_id in seen_station_regions:
                raise ValueError(f"duplicate Station Region: {region_id}")
            node_id = row["node_id"]
            _validate_csv_coordinate(row)
            if region_index.region_id_for_node(node_id) != region_id:
                raise ValueError(
                    f"Station node {node_id} is outside declared Region {region_id}"
                )
            station_suffix = region_id[1:]
            stations.append(
                Station(
                    station_id=f"S{station_suffix}",
                    region_id=region_id,
                    road_node_id=node_id,
                    location=GeoPoint(
                        longitude_deg=float(row["lng"]),
                        latitude_deg=float(row["lat"]),
                    ),
                )
            )
            seen_station_regions.add(region_id)
    expected_region_ids = {region.region_id for region in region_index.regions}
    if seen_station_regions != expected_region_ids:
        raise ValueError("precomputed Station definitions do not cover all Regions")
    return region_index, StationIndex(
        stations=stations,
        road_network=road_network,
    )


def _require_csv_fields(reader: csv.DictReader, path: Path) -> None:
    required = {"region_id", "node_id", "lng", "lat"}
    if reader.fieldnames is None or not required.issubset(reader.fieldnames):
        raise ValueError(f"invalid Region/Station CSV schema: {path}")


def _canonical_region_id(raw_region_id: str) -> str:
    value = raw_region_id.strip()
    if not value:
        raise ValueError("Region ID cannot be empty")
    return value if value.startswith("R") else f"R{value}"


def _validate_csv_coordinate(row: Mapping[str, str]) -> None:
    GeoPoint(
        longitude_deg=float(row["lng"]),
        latitude_deg=float(row["lat"]),
    )


def _identifier_key(identifier: str) -> tuple[str, int, str]:
    prefix = identifier.rstrip("0123456789")
    suffix = identifier[len(prefix) :]
    return (
        prefix,
        int(suffix) if suffix else -1,
        identifier,
    )
