from __future__ import annotations

import networkx as nx
import pytest


def test_directed_road_graph_has_hand_calculable_route(
    directed_road_graph: nx.MultiDiGraph,
) -> None:
    distance_m = nx.shortest_path_length(
        directed_road_graph,
        source="station_west",
        target="station_east",
        weight="length_m",
    )

    assert distance_m == pytest.approx(600.0)
    assert directed_road_graph.graph["vehicle_speed_m_per_s"] == 10.0
    assert directed_road_graph.graph["pickup_deadline_s"] == 65


def test_directed_fixture_preserves_one_way_and_unreachable_cases(
    directed_road_graph: nx.MultiDiGraph,
) -> None:
    reverse_distance_m = nx.shortest_path_length(
        directed_road_graph,
        source="station_east",
        target="station_west",
        weight="length_m",
    )

    assert reverse_distance_m == pytest.approx(900.0)
    assert not nx.has_path(directed_road_graph, "dead_end", "station_east")
    assert not nx.has_path(directed_road_graph, "station_west", "isolated")
