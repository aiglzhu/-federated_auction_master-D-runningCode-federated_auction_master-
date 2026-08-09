"""Directed road-network, Region, and global Station utilities."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Sequence
import csv
from dataclasses import dataclass
from math import cos, inf, isclose, isfinite, radians
from pathlib import Path
from threading import Event, Lock
from types import MappingProxyType
from typing import Mapping

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from config import GraphConfig
from env.Domain import GeoPoint, Station


RoadGraph = nx.MultiDiGraph | nx.DiGraph
_METERS_PER_LATITUDE_DEGREE = 111_195.0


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
    predecessors: np.ndarray
    distances_m: np.ndarray


@dataclass(slots=True)
class _InFlightSourceTree:
    """One source-tree computation shared by concurrent readers."""

    ready: Event
    waiters: int = 0
    tree: _SourceShortestTree | None = None
    error: BaseException | None = None


class RoadNetwork:
    """Exact directed routing with bounded source-tree LRU caching."""

    __slots__ = (
        "_cache_hits",
        "_cache_lock",
        "_cache_misses",
        "_coordinates",
        "_coordinate_tree",
        "_directed_csr",
        "_inflight_source_trees",
        "_longitude_scale",
        "_node_id_set",
        "_node_ids",
        "_node_positions",
        "_reverse_csr",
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
        node_positions = {
            node_id: index for index, node_id in enumerate(node_ids)
        }
        shortest_direct_edges: dict[tuple[int, int], float] = {}
        for edge in edge_iterator:
            attributes = edge[3] if graph.is_multigraph() else edge[2]
            length_m = attributes.get("length_m")
            if (
                length_m is None
                or not isfinite(float(length_m))
                or float(length_m) <= 0
            ):
                raise ValueError("every road edge requires normalized length_m")
            source_position = node_positions[edge[0]]
            target_position = node_positions[edge[1]]
            edge_key = (source_position, target_position)
            shortest_direct_edges[edge_key] = min(
                shortest_direct_edges.get(edge_key, inf),
                float(length_m),
            )

        ordered_edges = tuple(sorted(shortest_direct_edges.items()))
        rows = np.fromiter(
            (edge[0][0] for edge in ordered_edges),
            dtype=np.int64,
            count=len(ordered_edges),
        )
        columns = np.fromiter(
            (edge[0][1] for edge in ordered_edges),
            dtype=np.int64,
            count=len(ordered_edges),
        )
        lengths_m = np.fromiter(
            (edge[1] for edge in ordered_edges),
            dtype=np.float64,
            count=len(ordered_edges),
        )
        directed_csr = csr_matrix(
            (lengths_m, (rows, columns)),
            shape=(len(node_ids), len(node_ids)),
            dtype=np.float64,
        )
        directed_csr.sort_indices()

        self._node_ids = node_ids
        self._node_id_set = frozenset(node_ids)
        self._node_positions = MappingProxyType(node_positions)
        coordinates.setflags(write=False)
        self._coordinates = coordinates
        longitude_scale = cos(radians(float(np.mean(coordinates[:, 1]))))
        self._longitude_scale = longitude_scale
        spatial_coordinates = coordinates.copy()
        spatial_coordinates[:, 0] *= longitude_scale
        self._coordinate_tree = cKDTree(spatial_coordinates)
        self._directed_csr = directed_csr
        self._reverse_csr = directed_csr.transpose().tocsr()
        self._source_cache_size = source_cache_size
        self._source_cache: OrderedDict[int, _SourceShortestTree] = OrderedDict()
        self._cache_lock = Lock()
        self._inflight_source_trees: dict[int, _InFlightSourceTree] = {}
        self._cache_hits = 0
        self._cache_misses = 0

    @property
    def node_ids(self) -> tuple[str, ...]:
        return self._node_ids

    @property
    def node_id_set(self) -> frozenset[str]:
        return self._node_id_set

    def cache_info(self) -> ShortestPathCacheInfo:
        with self._cache_lock:
            return ShortestPathCacheInfo(
                hits=self._cache_hits,
                misses=self._cache_misses,
                current_size=len(self._source_cache),
                max_size=self._source_cache_size,
            )

    def clear_cache(self) -> None:
        """Clear all source trees and reset cache statistics."""
        with self._cache_lock:
            self._source_cache.clear()
            self._cache_hits = 0
            self._cache_misses = 0

    def location(self, node_id: str) -> GeoPoint:
        """Return the normalized graph coordinate for a road node."""
        position = self._node_position(node_id)
        longitude, latitude = self._coordinates[position]
        return GeoPoint(
            longitude_deg=float(longitude),
            latitude_deg=float(latitude),
        )

    def edge_length_m(
        self,
        source_node_id: str,
        target_node_id: str,
    ) -> float:
        """Return the shortest direct parallel arc, or infinity if absent."""
        source_position = self._node_position(source_node_id)
        target_position = self._node_position(target_node_id)
        row_start = self._directed_csr.indptr[source_position]
        row_end = self._directed_csr.indptr[source_position + 1]
        columns = self._directed_csr.indices[row_start:row_end]
        offset = int(np.searchsorted(columns, target_position))
        if offset == len(columns) or columns[offset] != target_position:
            return inf
        return float(self._directed_csr.data[row_start + offset])

    def distances_from(self, source_node_id: str) -> Mapping[str, float]:
        tree = self._source_tree(source_node_id)
        return MappingProxyType(
            {
                node_id: float(tree.distances_m[position])
                for position, node_id in enumerate(self._node_ids)
                if np.isfinite(tree.distances_m[position])
            }
        )

    def shortest_distance_m(
        self,
        source_node_id: str,
        target_node_id: str,
    ) -> float:
        target_position = self._node_position(target_node_id)
        return float(
            self._source_tree(source_node_id).distances_m[target_position]
        )

    def shortest_path(
        self,
        source_node_id: str,
        target_node_id: str,
    ) -> tuple[str, ...] | None:
        source_position = self._node_position(source_node_id)
        target_position = self._node_position(target_node_id)
        tree = self._source_tree(source_node_id)
        if not np.isfinite(tree.distances_m[target_position]):
            return None
        if source_position == target_position:
            return (source_node_id,)

        reverse_positions = [target_position]
        cursor = target_position
        while cursor != source_position:
            cursor = int(tree.predecessors[cursor])
            if cursor < 0:
                return None
            reverse_positions.append(cursor)
        reverse_positions.reverse()
        return tuple(self._node_ids[position] for position in reverse_positions)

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
            (
                point.longitude_deg * self._longitude_scale,
                point.latitude_deg,
            ),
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
            coordinates[index] = (
                point.longitude_deg * self._longitude_scale,
                point.latitude_deg,
            )
        _, indexes = self._coordinate_tree.query(coordinates, k=1)
        return tuple(self._node_ids[int(index)] for index in np.atleast_1d(indexes))

    def nearest_node_ids_within(
        self,
        points: Sequence[GeoPoint],
        *,
        max_distance_m: float,
    ) -> tuple[str | None, ...]:
        """Batch map-match points, rejecting endpoints too far from the graph."""
        if not isfinite(max_distance_m) or max_distance_m <= 0:
            raise ValueError("max_distance_m must be finite and positive")
        if not points:
            return ()
        coordinates = np.empty((len(points), 2), dtype=np.float64)
        for index, point in enumerate(points):
            coordinates[index] = (
                point.longitude_deg * self._longitude_scale,
                point.latitude_deg,
            )
        distances_deg, indexes = self._coordinate_tree.query(coordinates, k=1)
        distances_m = (
            np.atleast_1d(distances_deg) * _METERS_PER_LATITUDE_DEGREE
        )
        node_positions = np.atleast_1d(indexes)
        return tuple(
            self._node_ids[int(node_position)]
            if float(distance_m) <= max_distance_m
            else None
            for distance_m, node_position in zip(
                distances_m,
                node_positions,
                strict=True,
            )
        )

    def nearest_reachable_target_positions(
        self,
        target_node_ids: Sequence[str],
    ) -> np.ndarray:
        """Find the nearest directed target ordinal for every graph node.

        The returned read-only array is aligned with ``node_ids``. Each value is
        an ordinal into ``target_node_ids``; ``-1`` means no target is reachable.
        This reverse-graph batch query deliberately bypasses the source LRU.
        """
        if not target_node_ids:
            raise ValueError("target_node_ids must be non-empty")
        target_positions = np.asarray(
            [self._node_position(node_id) for node_id in target_node_ids],
            dtype=np.int64,
        )
        distances_to_targets = np.atleast_2d(
            dijkstra(
                self._reverse_csr,
                directed=True,
                indices=target_positions,
                return_predecessors=False,
            )
        )
        best_ordinals = np.argmin(distances_to_targets, axis=0).astype(
            np.int32,
            copy=False,
        )
        source_positions = np.arange(len(self._node_ids))
        best_distances = distances_to_targets[
            best_ordinals,
            source_positions,
        ]
        result = np.where(
            np.isfinite(best_distances),
            best_ordinals,
            -1,
        ).astype(np.int32, copy=False)
        result.setflags(write=False)
        return result

    def _source_tree(self, source_node_id: str) -> _SourceShortestTree:
        source_position = self._node_position(source_node_id)
        with self._cache_lock:
            cached = self._source_cache.pop(source_position, None)
            if cached is not None:
                self._cache_hits += 1
                self._source_cache[source_position] = cached
                return cached
            in_flight = self._inflight_source_trees.get(source_position)
            if in_flight is None:
                in_flight = _InFlightSourceTree(ready=Event())
                self._inflight_source_trees[source_position] = in_flight
                self._cache_misses += 1
                is_owner = True
            else:
                in_flight.waiters += 1
                self._cache_hits += 1
                is_owner = False

        if not is_owner:
            in_flight.ready.wait()
            with self._cache_lock:
                in_flight.waiters -= 1
                if in_flight.error is not None:
                    error = in_flight.error
                    if in_flight.waiters == 0:
                        self._inflight_source_trees.pop(
                            source_position,
                            None,
                        )
                    raise error
                tree = in_flight.tree
                if tree is None:
                    raise AssertionError("source-tree computation did not resolve")
                self._source_cache.pop(source_position, None)
                self._source_cache[source_position] = tree
                if len(self._source_cache) > self._source_cache_size:
                    self._source_cache.popitem(last=False)
                if in_flight.waiters == 0:
                    self._inflight_source_trees.pop(source_position, None)
                return tree

        try:
            distances, predecessors = dijkstra(
                self._directed_csr,
                directed=True,
                indices=source_position,
                return_predecessors=True,
            )
            distances = np.asarray(distances, dtype=np.float64)
            predecessors = np.asarray(predecessors, dtype=np.int32)
            distances.setflags(write=False)
            predecessors.setflags(write=False)
            tree = _SourceShortestTree(
                predecessors=predecessors,
                distances_m=distances,
            )
        except BaseException as error:
            with self._cache_lock:
                in_flight.error = error
                if in_flight.waiters == 0:
                    self._inflight_source_trees.pop(source_position, None)
                in_flight.ready.set()
            raise

        with self._cache_lock:
            self._source_cache[source_position] = tree
            if len(self._source_cache) > self._source_cache_size:
                self._source_cache.popitem(last=False)
            in_flight.tree = tree
            if in_flight.waiters == 0:
                self._inflight_source_trees.pop(source_position, None)
            in_flight.ready.set()
            return tree

    def _node_position(self, node_id: str) -> int:
        self._require_node(node_id)
        return self._node_positions[node_id]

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

    def nodes_for_region(self, region_id: str) -> frozenset[str]:
        return self.region(region_id).node_ids


class StationIndex:
    """Global Station lookup and directed nearest-reachable query."""

    __slots__ = (
        "_nearest_station_ordinals",
        "_road_network",
        "_stations",
        "_stations_by_id",
        "_stations_by_region_id",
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
        stations_by_region_id: dict[str, Station] = {}
        for station in ordered_stations:
            if station.station_id in stations_by_id:
                raise ValueError(f"duplicate Station ID: {station.station_id}")
            if station.region_id in stations_by_region_id:
                raise ValueError(
                    f"duplicate Station Region: {station.region_id}"
                )
            if station.road_node_id not in road_network.node_id_set:
                raise ValueError(
                    f"Station {station.station_id} is not on the road graph"
                )
            stations_by_id[station.station_id] = station
            stations_by_region_id[station.region_id] = station
        self._stations = ordered_stations
        self._stations_by_id = MappingProxyType(stations_by_id)
        self._stations_by_region_id = MappingProxyType(stations_by_region_id)
        self._road_network = road_network
        self._nearest_station_ordinals = (
            road_network.nearest_reachable_target_positions(
                tuple(station.road_node_id for station in ordered_stations)
            )
        )

    @property
    def stations(self) -> tuple[Station, ...]:
        return self._stations

    def station(self, station_id: str) -> Station:
        try:
            return self._stations_by_id[station_id]
        except KeyError as error:
            raise KeyError(f"unknown Station: {station_id}") from error

    def station_for_region(self, region_id: str) -> Station:
        try:
            return self._stations_by_region_id[region_id]
        except KeyError as error:
            raise KeyError(f"Region has no Station: {region_id}") from error

    def nearest_reachable_station(
        self,
        source_node_id: str,
    ) -> Station | None:
        source_position = self._road_network._node_position(source_node_id)
        station_ordinal = int(self._nearest_station_ordinals[source_position])
        return (
            None
            if station_ordinal < 0
            else self._stations[station_ordinal]
        )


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
            _validate_csv_coordinate(
                row=row,
                node_id=node_id,
                road_network=road_network,
            )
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
            _validate_csv_coordinate(
                row=row,
                node_id=node_id,
                road_network=road_network,
            )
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
                    location=road_network.location(node_id),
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


def _validate_csv_coordinate(
    *,
    row: Mapping[str, str],
    node_id: str,
    road_network: RoadNetwork,
) -> None:
    declared = GeoPoint(
        longitude_deg=float(row["lng"]),
        latitude_deg=float(row["lat"]),
    )
    actual = road_network.location(node_id)
    if not (
        isclose(
            declared.longitude_deg,
            actual.longitude_deg,
            rel_tol=0.0,
            abs_tol=1e-9,
        )
        and isclose(
            declared.latitude_deg,
            actual.latitude_deg,
            rel_tol=0.0,
            abs_tol=1e-9,
        )
    ):
        raise ValueError(f"coordinate mismatch for road node {node_id}")


def _identifier_key(identifier: str) -> tuple[str, int, str]:
    prefix = identifier.rstrip("0123456789")
    suffix = identifier[len(prefix) :]
    return (
        prefix,
        int(suffix) if suffix else -1,
        identifier,
    )
