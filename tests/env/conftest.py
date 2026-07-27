from __future__ import annotations

import networkx as nx
import pytest


@pytest.fixture
def directed_road_graph() -> nx.MultiDiGraph:
    """Small deterministic road graph with one-way and unreachable branches."""
    graph = nx.MultiDiGraph(
        vehicle_speed_m_per_s=10.0,
        pickup_deadline_s=65,
    )
    graph.add_nodes_from(
        (
            ("station_west", {"x": 0.0, "y": 0.0, "kind": "station"}),
            ("dropoff", {"x": 1.0, "y": 0.0, "kind": "dropoff"}),
            ("pickup", {"x": 2.0, "y": 0.0, "kind": "pickup"}),
            ("station_east", {"x": 3.0, "y": 0.0, "kind": "station"}),
            ("dead_end", {"x": 2.0, "y": 1.0, "kind": "road"}),
            ("isolated", {"x": 4.0, "y": 4.0, "kind": "road"}),
        )
    )
    graph.add_weighted_edges_from(
        (
            ("station_west", "dropoff", 100.0),
            ("dropoff", "pickup", 200.0),
            ("pickup", "station_east", 300.0),
            ("station_east", "station_west", 900.0),
            ("pickup", "dead_end", 50.0),
        ),
        weight="length_m",
    )
    return graph
