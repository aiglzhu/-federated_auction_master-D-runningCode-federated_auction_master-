"""Road-network, Region, and global Station utilities with undirected Chengdu support."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Sequence
import csv
from dataclasses import dataclass
from math import asin, cos, inf, isclose, isfinite, radians, sin, sqrt
from pathlib import Path
import xml.sax
import xml.sax.handler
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


RoadGraph = nx.MultiDiGraph | nx.DiGraph | nx.Graph | nx.MultiGraph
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

_EXCLUDED_LEGACY_HIGHWAY_VALUES = frozenset(
    {
        "footway",
        "bridleway",
        "bridelway",
        "steps",
        "path",
        "cycleway",
        "proposed",
        "construction",
        "pedestrian",
        "bus_stop",
        "crossing",
        "elevator",
    }
)
_EARTH_RADIUS_M = 6_371_008.8


@dataclass(frozen=True, slots=True)
class ChengduRoadGraphAudit:
    """Public audit for the legacy map parser and largest-component step."""

    source_node_count: int
    source_way_count: int
    accepted_way_count: int
    built_edge_count: int
    component_count: int
    selected_component_node_count: int
    selected_component_edge_count: int

    def __post_init__(self) -> None:
        for name in (
            "source_node_count",
            "source_way_count",
            "accepted_way_count",
            "built_edge_count",
            "component_count",
            "selected_component_node_count",
            "selected_component_edge_count",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True, slots=True)
class LoadedChengduRoadGraph:
    """The one operational Chengdu graph and its parser audit."""

    graph: nx.Graph
    audit: ChengduRoadGraphAudit

    def __post_init__(self) -> None:
        if not isinstance(self.graph, nx.Graph):
            raise TypeError("operational Chengdu graph must be an undirected Graph")


class _LegacyChengduMapHandler(xml.sax.ContentHandler):
    """Parse OSM nodes and accepted highway ways without global legacy state."""

    def __init__(self) -> None:
        super().__init__()
        self.nodes: dict[str, dict[str, float]] = {}
        self.node_counter: dict[str, int] = {}
        self.ways: list[tuple[str, tuple[str, ...]]] = []
        self.total_way_count = 0
        self._current_way_id: str | None = None
        self._current_way_refs: list[str] = []
        self._current_way_highway: list[str] = []
        self._in_way = False
        self._in_nd = False
        self._in_tag = False

    def startElement(self, name: str, attrs: xml.sax.xmlreader.AttributesImpl) -> None:
        if name == "node":
            node_id = attrs["id"]
            longitude = float(attrs["lon"])
            latitude = float(attrs["lat"])
            if not isfinite(longitude) or not isfinite(latitude):
                raise ValueError(f"legacy map node has non-finite coordinates: {node_id}")
            self.nodes[node_id] = {"x": longitude, "y": latitude}
            self.node_counter[node_id] = 0
        elif name == "way":
            self.total_way_count += 1
            self._current_way_id = attrs["id"]
            self._current_way_refs = []
            self._current_way_highway = []
            self._in_way = True
        elif self._in_way and name == "nd":
            ref = attrs["ref"]
            self._current_way_refs.append(ref)
            self.node_counter[ref] = self.node_counter.get(ref, 0) + 1
            self._in_nd = True
        elif self._in_way and name == "tag":
            self._in_tag = True
            if attrs.get("k") == "highway":
                self._current_way_highway.append(attrs.get("v", ""))

    def endElement(self, name: str) -> None:
        if name == "way":
            accepted = any(
                value not in _EXCLUDED_LEGACY_HIGHWAY_VALUES
                for value in self._current_way_highway
            )
            if (
                accepted
                and self._current_way_id is not None
                and len(self._current_way_refs) >= 2
            ):
                self.ways.append(
                    (
                        self._current_way_id,
                        tuple(self._current_way_refs),
                    )
                )
            self._in_way = False
            self._current_way_id = None
            self._current_way_refs = []
            self._current_way_highway = []
        elif name == "nd":
            self._in_nd = False
        elif name == "tag":
            self._in_tag = False


def _positive_edge_length_m(length_m: float) -> float:
    """Collapse numerical zero segments into the smallest meaningful length."""
    return float(length_m) if length_m > 0.0 else 1e-6


def _haversine_distance_m(
    left: GeoPoint,
    right: GeoPoint,
) -> float:
    latitude_delta = radians(right.latitude_deg - left.latitude_deg)
    longitude_delta = radians(right.longitude_deg - left.longitude_deg)
    left_latitude = radians(left.latitude_deg)
    right_latitude = radians(right.latitude_deg)
    haversine = (
        sin(latitude_delta / 2.0) ** 2
        + cos(left_latitude)
        * cos(right_latitude)
        * sin(longitude_delta / 2.0) ** 2
    )
    return (
        2.0
        * _EARTH_RADIUS_M
        * asin(sqrt(min(1.0, max(0.0, haversine))))
    )


def _add_undirected_edge(
    graph: nx.Graph,
    source: str,
    target: str,
    length_m: float,
) -> None:
    if source == target:
        return
    length_m = _positive_edge_length_m(length_m)
    if graph.has_edge(source, target):
        previous = float(graph[source][target]["length_m"])
        graph[source][target]["length_m"] = min(previous, length_m)
    else:
        graph.add_edge(source, target, length_m=length_m)


def load_legacy_chengdu_road_graph(
    path: Path,
) -> LoadedChengduRoadGraph:
    """Build the undirected largest-component Chengdu operational graph.

    This is a structured migration of ``dataset/GraphUtils.py`` semantics:
    accepted highway ways are split at repeated/crossing nodes, every segment
    becomes a bidirectional road, and only the largest connected component is
    retained.  The legacy module's global ``s/g`` state and missing
    ``DistanceUtils`` dependency are intentionally not imported.
    """

    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"legacy map does not exist: {source_path}")
    handler = _LegacyChengduMapHandler()
    parser = xml.sax.make_parser()
    parser.setFeature(xml.sax.handler.feature_namespaces, 0)
    parser.setContentHandler(handler)
    parser.parse(str(source_path))

    graph = nx.Graph()
    for node_id, attributes in sorted(handler.nodes.items()):
        graph.add_node(
            node_id,
            x=float(attributes["x"]),
            y=float(attributes["y"]),
        )
    edge_count = 0
    for way_id, refs in handler.ways:
        if len(refs) < 2:
            continue
        segment_start = refs[0]
        pointer = refs[0]
        tentative_length_m = 0.0
        for index in range(1, len(refs) - 1):
            intern = refs[index]
            tentative_length_m += _haversine_distance_m(
                GeoPoint(
                    longitude_deg=handler.nodes[pointer]["x"],
                    latitude_deg=handler.nodes[pointer]["y"],
                ),
                GeoPoint(
                    longitude_deg=handler.nodes[intern]["x"],
                    latitude_deg=handler.nodes[intern]["y"],
                ),
            )
            if handler.node_counter.get(intern, 0) > 1:
                _add_undirected_edge(
                    graph,
                    segment_start,
                    intern,
                    tentative_length_m,
                )
                edge_count += 1
                tentative_length_m = 0.0
                segment_start = intern
                pointer = intern
            else:
                pointer = intern
        tentative_length_m += _haversine_distance_m(
            GeoPoint(
                longitude_deg=handler.nodes[pointer]["x"],
                latitude_deg=handler.nodes[pointer]["y"],
            ),
            GeoPoint(
                longitude_deg=handler.nodes[refs[-1]]["x"],
                latitude_deg=handler.nodes[refs[-1]]["y"],
            ),
        )
        _add_undirected_edge(graph, segment_start, refs[-1], tentative_length_m)
        edge_count += 1

    component_count = 0
    selected_nodes: list[str] = []
    for component in nx.connected_components(graph):
        component_nodes = sorted(component, key=lambda item: str(item))
        component_count += 1
        if (
            not selected_nodes
            or len(component_nodes) > len(selected_nodes)
            or (
                len(component_nodes) == len(selected_nodes)
                and component_nodes[0] < selected_nodes[0]
            )
        ):
            selected_nodes = component_nodes
    if component_count == 0:
        raise ValueError("legacy map parsing produced no connected road graph")
    selected_node_set = frozenset(selected_nodes)
    selected_edges = [
        (source, target, data)
        for source, target, data in graph.edges(data=True)
        if source in selected_node_set and target in selected_node_set
    ]
    operational = nx.Graph()
    for node_id in selected_nodes:
        operational.add_node(node_id, **graph.nodes[node_id])
    for source, target, data in selected_edges:
        _add_undirected_edge(
            operational,
            source,
            target,
            float(data["length_m"]),
        )
    if operational.number_of_edges() == 0:
        raise ValueError("legacy map parsing produced no connected road graph")
    if not nx.is_connected(operational):
        raise ValueError(
            "legacy Chengdu operational graph is not connected"
        )
    audit = ChengduRoadGraphAudit(
        source_node_count=len(handler.nodes),
        source_way_count=handler.total_way_count,
        accepted_way_count=len(handler.ways),
        built_edge_count=edge_count,
        component_count=component_count,
        selected_component_node_count=operational.number_of_nodes(),
        selected_component_edge_count=operational.number_of_edges(),
    )
    return LoadedChengduRoadGraph(graph=operational, audit=audit)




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
    """Bounded source-tree routing for directed fixtures or undirected Chengdu."""

    __slots__ = (
        "_cache_hits",
        "_cache_lock",
        "_cache_misses",
        "_coordinates",
        "_coordinate_tree",
        "_directed_csr",
        "_graph_is_directed",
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
        # Directed fixtures and the undirected Chengdu operational graph are
        # both supported; routing simply follows the graph's own semantics.
        graph_is_directed = graph.is_directed()
        if source_cache_size <= 0:
            raise ValueError("source_cache_size must be positive")
        node_ids = tuple(sorted(graph.nodes))
        self._graph_is_directed = graph_is_directed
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
        if not graph_is_directed:
            for (source_position, target_position), length_m in tuple(
                shortest_direct_edges.items()
            ):
                reverse_key = (target_position, source_position)
                shortest_direct_edges[reverse_key] = min(
                    shortest_direct_edges.get(reverse_key, inf),
                    length_m,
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
        self._reverse_csr = (
            directed_csr.transpose().tocsr() if graph_is_directed else None
        )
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

    @property
    def graph_is_directed(self) -> bool:
        return self._graph_is_directed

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
                (
                    self._directed_csr
                    if self._reverse_csr is None
                    else self._reverse_csr
                ),
                directed=self._graph_is_directed,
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
                directed=self._graph_is_directed,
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
    bounds: tuple[float, float, float, float] | None = None

    def __post_init__(self) -> None:
        if not self.region_id:
            raise ValueError("region_id must be non-empty")
        if not isinstance(self.node_ids, frozenset):
            object.__setattr__(self, "node_ids", frozenset(self.node_ids))
        if not self.node_ids:
            if self.bounds is None:
                raise ValueError("Region must contain at least one road node")
        elif any(not isinstance(node_id, str) or not node_id for node_id in self.node_ids):
            raise ValueError("Region road node IDs must be non-empty strings")
        if self.bounds is not None:
            bounds = tuple(float(value) for value in self.bounds)
            if (
                len(bounds) != 4
                or any(not isfinite(value) for value in bounds)
                or bounds[0] >= bounds[2]
                or bounds[1] >= bounds[3]
            ):
                raise ValueError(
                    "Region bounds must be (min_lng, min_lat, max_lng, max_lat)"
                )
            object.__setattr__(self, "bounds", bounds)


class RegionIndex:
    """Immutable O(1) road-node to Region lookup."""

    __slots__ = (
        "_bounds_by_region_id",
        "_node_to_region_id",
        "_regions",
        "_regions_by_id",
        "_require_full_coverage",
    )

    def __init__(
        self,
        *,
        regions: Iterable[Region],
        graph_node_ids: Iterable[str],
        require_full_coverage: bool = True,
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
        self._require_full_coverage = bool(require_full_coverage)
        bounds_by_region_id = {
            region.region_id: region.bounds
            for region in ordered_regions
            if region.bounds is not None
        }

        expected_nodes = frozenset(graph_node_ids)
        actual_nodes = frozenset(node_to_region_id)
        if not actual_nodes.issubset(expected_nodes):
            extra = len(actual_nodes - expected_nodes)
            raise ValueError(f"Region references unknown road nodes: {extra}")
        if self._require_full_coverage and expected_nodes != actual_nodes:
            missing = len(expected_nodes - actual_nodes)
            extra = len(actual_nodes - expected_nodes)
            raise ValueError(
                f"Region coverage mismatch: missing={missing}, extra={extra}"
            )
        self._regions = ordered_regions
        self._regions_by_id = MappingProxyType(regions_by_id)
        self._node_to_region_id = MappingProxyType(node_to_region_id)
        self._bounds_by_region_id = MappingProxyType(bounds_by_region_id)

    @property
    def regions(self) -> tuple[Region, ...]:
        return self._regions

    def region_id_for_node(self, node_id: str) -> str:
        try:
            return self._node_to_region_id[node_id]
        except KeyError as error:
            raise KeyError(f"road node has no Region: {node_id}") from error

    @property
    def has_point_bounds(self) -> bool:
        return bool(self._bounds_by_region_id)

    def region_id_for_node_or_none(self, node_id: str) -> str | None:
        return self._node_to_region_id.get(node_id)

    def region_id_for_point(self, point: GeoPoint) -> str | None:
        """Return the half-open legacy-grid Region containing a point."""
        if (
            not isfinite(point.longitude_deg)
            or not isfinite(point.latitude_deg)
        ):
            raise ValueError("point coordinates must be finite")
        for region_id, bounds in self._bounds_by_region_id.items():
            min_lng, min_lat, max_lng, max_lat = bounds
            if (
                min_lng <= point.longitude_deg < max_lng
                and min_lat <= point.latitude_deg < max_lat
            ):
                return region_id
        return None

    def region_bounds(self, region_id: str) -> tuple[float, float, float, float]:
        try:
            return self._bounds_by_region_id[region_id]
        except KeyError as error:
            raise KeyError(f"Region has no bounds: {region_id}") from error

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

    def nearest_station(self, source_node_id: str) -> Station:
        """Return the nearest Station on the operational graph.

        Directed legacy fixtures may still report unreachable as ``None``
        through ``nearest_reachable_station``; the Chengdu undirected path must
        always resolve to a concrete Station.
        """

        station = self.nearest_reachable_station(source_node_id)
        if station is None:
            raise ValueError("operational road node cannot reach any Station")
        return station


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

@dataclass(frozen=True, slots=True)
class LegacyStationGridAudit:
    """Public audit for one deterministic legacy order-bbox Station grid."""

    reference_point_count: int
    source_bounds: tuple[float, float, float, float]
    service_bounds: tuple[float, float, float, float]
    grid_parts: int
    region_count: int
    station_count: int
    mapped_station_max_distance_m: float

    def __post_init__(self) -> None:
        for name in ("reference_point_count", "grid_parts", "region_count", "station_count"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        for name in (
            "source_bounds",
            "service_bounds",
        ):
            values = tuple(getattr(self, name))
            if len(values) != 4 or any(not isfinite(value) for value in values):
                raise ValueError(f"{name} must contain four finite values")
        if (
            not isfinite(self.mapped_station_max_distance_m)
            or self.mapped_station_max_distance_m < 0
        ):
            raise ValueError("mapped_station_max_distance_m must be finite")


def build_legacy_station_grid(
    *,
    road_network: RoadNetwork,
    reference_points: Sequence[GeoPoint],
    parts: int,
    inset_ratio: float,
    max_station_map_distance_m: float,
) -> tuple[RegionIndex, StationIndex, LegacyStationGridAudit]:
    """Build the old-project 10x10 order-bbox Region/Station grid.

    The grid is derived once from fixed reference orders.  Station centers are
    mapped to the operational undirected graph with ``nearest_node_ids_within``;
    an out-of-range center is an asset-contract failure, never a runtime
    fallback.
    """

    if road_network.graph_is_directed:
        raise ValueError("legacy Station grid requires an undirected graph")
    if not isinstance(parts, int) or parts < 2:
        raise ValueError("parts must be at least 2")
    if not isfinite(inset_ratio) or not 0 <= inset_ratio < 0.5:
        raise ValueError("inset_ratio must be in [0, 0.5)")
    if not isfinite(max_station_map_distance_m) or max_station_map_distance_m <= 0:
        raise ValueError("max_station_map_distance_m must be positive")
    points = tuple(reference_points)
    if not points:
        raise ValueError("reference_points must be non-empty")

    longitudes = [point.longitude_deg for point in points]
    latitudes = [point.latitude_deg for point in points]
    source_bounds = (
        float(min(longitudes)),
        float(min(latitudes)),
        float(max(longitudes)),
        float(max(latitudes)),
    )
    longitude_span = source_bounds[2] - source_bounds[0]
    latitude_span = source_bounds[3] - source_bounds[1]
    if longitude_span <= 0 or latitude_span <= 0:
        raise ValueError("reference points must span longitude and latitude")
    service_bounds = (
        source_bounds[0] + longitude_span * inset_ratio,
        source_bounds[1] + latitude_span * inset_ratio,
        source_bounds[2] - longitude_span * inset_ratio,
        source_bounds[3] - latitude_span * inset_ratio,
    )
    if service_bounds[0] >= service_bounds[2] or service_bounds[1] >= service_bounds[3]:
        raise ValueError("inset_ratio leaves an empty Station service grid")

    longitude_edges = np.linspace(
        service_bounds[0],
        service_bounds[2],
        num=parts,
        dtype=np.float64,
    )
    latitude_edges = np.linspace(
        service_bounds[1],
        service_bounds[3],
        num=parts,
        dtype=np.float64,
    )
    node_ids = road_network.node_ids
    node_positions = np.asarray(
        [road_network._node_position(node_id) for node_id in node_ids],
        dtype=np.int64,
    )
    node_coordinates = road_network._coordinates[node_positions]
    node_longitude_indices = (
        np.searchsorted(longitude_edges, node_coordinates[:, 0], side="right")
        - 1
    )
    node_latitude_indices = (
        np.searchsorted(latitude_edges, node_coordinates[:, 1], side="right")
        - 1
    )
    node_grid_ordinals = np.where(
        (
            (node_longitude_indices >= 0)
            & (node_longitude_indices < parts - 1)
            & (node_latitude_indices >= 0)
            & (node_latitude_indices < parts - 1)
        ),
        node_longitude_indices * (parts - 1) + node_latitude_indices + 1,
        -1,
    )
    nodes_by_ordinal: dict[int, list[str]] = {}
    for node_id, ordinal in zip(node_ids, node_grid_ordinals, strict=True):
        ordinal_int = int(ordinal)
        if ordinal_int > 0:
            nodes_by_ordinal.setdefault(ordinal_int, []).append(node_id)

    cell_count = parts - 1
    regions: list[Region] = []
    stations: list[Station] = []
    mapped_distances_m: list[float] = []
    for longitude_index in range(cell_count):
        for latitude_index in range(cell_count):
            ordinal = longitude_index * cell_count + latitude_index + 1
            region_id = f"R{ordinal}"
            min_lng = float(longitude_edges[longitude_index])
            max_lng = float(longitude_edges[longitude_index + 1])
            min_lat = float(latitude_edges[latitude_index])
            max_lat = float(latitude_edges[latitude_index + 1])
            bounds = (min_lng, min_lat, max_lng, max_lat)
            center = GeoPoint(
                longitude_deg=(min_lng + max_lng) / 2.0,
                latitude_deg=(min_lat + max_lat) / 2.0,
            )
            mapped_node = road_network.nearest_node_ids_within(
                (center,),
                max_distance_m=max_station_map_distance_m,
            )[0]
            if mapped_node is None:
                raise ValueError(
                    "Station grid center cannot be map-matched within "
                    f"{max_station_map_distance_m}m: {region_id}"
                )
            station = Station(
                station_id=f"S{ordinal}",
                region_id=region_id,
                road_node_id=mapped_node,
                location=road_network.location(mapped_node),
            )
            # Legacy semantics: a grid cell may contain no road nodes (order
            # bbox corners can reach beyond the road graph).  Task Region
            # membership is decided by coordinates, and the Station still
            # map-matches to the nearest operational node above.
            nodes = frozenset(nodes_by_ordinal.get(ordinal, ()))
            regions.append(
                Region(region_id=region_id, node_ids=nodes, bounds=bounds)
            )
            stations.append(station)
            mapped_distances_m.append(
                _haversine_distance_m(center, station.location)
            )
    region_index = RegionIndex(
        regions=regions,
        graph_node_ids=road_network.node_ids,
        require_full_coverage=False,
    )
    station_index = StationIndex(
        stations=stations,
        road_network=road_network,
    )
    audit = LegacyStationGridAudit(
        reference_point_count=len(points),
        source_bounds=source_bounds,
        service_bounds=service_bounds,
        grid_parts=parts,
        region_count=len(regions),
        station_count=len(stations),
        mapped_station_max_distance_m=float(max(mapped_distances_m)),
    )
    return region_index, station_index, audit


def _point_inside_region(
    point: GeoPoint,
    bounds: tuple[float, float, float, float],
) -> bool:
    min_lng, min_lat, max_lng, max_lat = bounds
    return (
        min_lng <= point.longitude_deg < max_lng
        and min_lat <= point.latitude_deg < max_lat
    )