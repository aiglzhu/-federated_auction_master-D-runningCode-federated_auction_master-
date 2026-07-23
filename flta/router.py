"""Road-network Dijkstra routing with cached distances and real-time path positions."""

from __future__ import annotations

from functools import lru_cache
from typing import List, Tuple

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .models import Location


class RoadRouter:
    def __init__(self, graph_path: str) -> None:
        self.graph = nx.read_graphml(graph_path)
        # Dataset road graph contains disconnected one-way fragments. Routing on
        # its undirected physical-road topology keeps every station reachable.
        self.routing_graph = self.graph.to_undirected()
        self.nodes = list(self.graph.nodes)
        self.node_index = {str(node): index for index, node in enumerate(self.nodes)}
        road_edges = {}
        for left, right, data in self.routing_graph.edges(data=True):
            key = (str(left), str(right))
            length_m = self._edge_length(data) * 1000.0
            road_edges[key] = min(road_edges.get(key, float("inf")), length_m)
            reverse = (key[1], key[0])
            road_edges[reverse] = min(road_edges.get(reverse, float("inf")), length_m)
        rows = [self.node_index[left] for left, _ in road_edges]
        columns = [self.node_index[right] for _, right in road_edges]
        self._road_lengths_m = road_edges
        self._dijkstra_graph = csr_matrix((list(road_edges.values()), (rows, columns)), shape=(len(self.nodes), len(self.nodes)))
        self.coordinates = np.array([(float(self.graph.nodes[node]["x"]), float(self.graph.nodes[node]["y"])) for node in self.nodes])
        self.tree = cKDTree(self.coordinates)
        self._landmark_distances: list[np.ndarray] = []

    def prepare_landmarks(self, count: int) -> None:
        if self._landmark_distances or count <= 0:
            return
        indices = np.linspace(0, len(self.nodes) - 1, min(count, len(self.nodes)), dtype=int)
        self._landmark_distances = [dijkstra(self._dijkstra_graph, directed=False, indices=int(index)) for index in indices]

    def lower_bound_distance(self, start: str, end: str) -> float:
        if not self._landmark_distances:
            return 0.0
        left, right = self.node_index[str(start)], self.node_index[str(end)]
        return max(abs(float(distances[left]) - float(distances[right])) / 1000.0 for distances in self._landmark_distances)

    def location(self, node_id: str) -> Location:
        node = self.graph.nodes[str(node_id)]
        return float(node["x"]), float(node["y"])

    def nearest_node(self, location: Location) -> str:
        _, index = self.tree.query(location)
        return str(self.nodes[int(index)])

    @staticmethod
    def _edge_length(data) -> float:
        if isinstance(data, dict) and "length" in data:
            return float(data["length"]) / 1000.0
        return min(float(edge["length"]) / 1000.0 for edge in data.values())

    def edge_length_km(self, left: str, right: str) -> float:
        return self._road_lengths_m[(str(left), str(right))] / 1000.0

    @lru_cache(maxsize=256)
    def _from_source(self, start: str):
        return dijkstra(
            self._dijkstra_graph,
            directed=False,
            indices=self.node_index[str(start)],
            return_predecessors=True,
        )

    @lru_cache(maxsize=256)
    def _distance_from_source(self, start: str):
        return dijkstra(self._dijkstra_graph, directed=False, indices=self.node_index[str(start)])

    @lru_cache(maxsize=250_000)
    def shortest_distance(self, start: str, end: str) -> float:
        if start == end:
            return 0.0
        return float(self._distance_from_source(str(start))[self.node_index[str(end)]]) / 1000.0

    @lru_cache(maxsize=250_000)
    def shortest_path(self, start: str, end: str) -> Tuple[float, Tuple[str, ...]]:
        if start == end:
            return 0.0, (start,)
        distances, predecessors = self._from_source(str(start))
        end_index = self.node_index[str(end)]
        length_m = float(distances[end_index])
        if not np.isfinite(length_m):
            return float("inf"), ()
        path_indices = [end_index]
        while path_indices[-1] != self.node_index[str(start)]:
            predecessor = int(predecessors[path_indices[-1]])
            if predecessor < 0:
                return float("inf"), ()
            path_indices.append(predecessor)
        path_indices.reverse()
        return length_m / 1000.0, tuple(str(self.nodes[index]) for index in path_indices)

    def point_on_path(self, path: List[str], progress_km: float) -> Location:
        if len(path) == 1:
            return self.location(path[0])
        remaining = progress_km
        for left, right in zip(path, path[1:]):
            edge_km = self.edge_length_km(left, right)
            if remaining <= edge_km:
                ratio = 0.0 if edge_km == 0 else remaining / edge_km
                left_location, right_location = self.location(left), self.location(right)
                return (
                    left_location[0] + (right_location[0] - left_location[0]) * ratio,
                    left_location[1] + (right_location[1] - left_location[1]) * ratio,
                )
            remaining -= edge_km
        return self.location(path[-1])
