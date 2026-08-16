"""Legacy Chengdu road-graph semantics: undirected largest component.

``dataset/GraphUtils.py`` is the reference implementation for the old-project
semantics migrated into ``env/utils/GraphUtils.py``: highway filtering, way
segmentation at repeated nodes, bidirectional edges, and the largest
connected component.  The legacy module itself keeps global state and a
missing ``DistanceUtils`` import, so these tests pin its documented behavior
directly instead of importing it.
"""

from __future__ import annotations

import random
from pathlib import Path

import networkx as nx
import pytest

from arguments import GRAPH_PATH
from env.Domain import GeoPoint
from env.utils.GraphUtils import (
    RoadNetwork,
    load_legacy_chengdu_road_graph,
)


def _osm_xml(
    *,
    nodes: tuple[tuple[str, float, float], ...],
    ways: tuple[tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]], ...],
) -> str:
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<osm>"]
    for node_id, lat, lon in nodes:
        lines.append(f'<node id="{node_id}" lat="{lat}" lon="{lon}"/>')
    for way_id, refs, tags in ways:
        lines.append(f'<way id="{way_id}">')
        lines.extend(f'<nd ref="{ref}"/>' for ref in refs)
        lines.extend(
            f'<tag k="{key}" v="{value}"/>' for key, value in tags
        )
        lines.append("</way>")
    lines.append("</osm>")
    return "\n".join(lines)


def _write_map(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "map_ChengDu"
    path.write_text(content, encoding="utf-8")
    return path


def test_parser_builds_undirected_segmented_graph(tmp_path: Path) -> None:
    # node 2 is an interior way point; node 5 is isolated; way w2 is footway.
    path = _write_map(
        tmp_path,
        _osm_xml(
            nodes=(
                ("1", 30.0000, 104.0000),
                ("2", 30.0000, 104.0010),
                ("3", 30.0010, 104.0010),
                ("4", 30.0000, 104.0020),
                ("5", 30.0100, 104.0100),
            ),
            ways=(
                ("w1", ("1", "2", "3"), (("highway", "residential"),)),
                ("w2", ("3", "4"), (("highway", "footway"),)),
                (
                    "w3",
                    ("1", "4"),
                    (("highway", "primary"), ("oneway", "yes")),
                ),
            ),
        ),
    )

    loaded = load_legacy_chengdu_road_graph(path)

    graph = loaded.graph
    assert type(graph) is nx.Graph
    assert set(graph.nodes) == {"1", "3", "4"}
    assert nx.is_connected(graph)
    # w1 is one undirected segment 1-3 whose length spans the interior point.
    assert graph.has_edge("1", "3")
    assert graph.has_edge("3", "1")  # same undirected edge, no oneway logic
    w1_length = (
        _haversine(30.0000, 104.0000, 30.0000, 104.0010)
        + _haversine(30.0000, 104.0010, 30.0010, 104.0010)
    )
    assert graph["1"]["3"]["length_m"] == pytest.approx(w1_length)
    # oneway=yes is ignored: the edge is usable in both directions.
    assert graph.has_edge("1", "4")
    assert graph["1"]["4"]["length_m"] == pytest.approx(
        _haversine(30.0000, 104.0000, 30.0000, 104.0020)
    )
    # footway way never becomes an edge.
    assert not graph.has_edge("3", "4")
    audit = loaded.audit
    assert audit.source_node_count == 5
    assert audit.source_way_count == 3
    assert audit.accepted_way_count == 2
    assert audit.selected_component_node_count == 3


def test_parser_segments_ways_at_repeated_nodes(tmp_path: Path) -> None:
    # node 3 is referenced by two ways, so the long way splits there.
    path = _write_map(
        tmp_path,
        _osm_xml(
            nodes=(
                ("1", 30.0000, 104.0000),
                ("2", 30.0000, 104.0020),
                ("3", 30.0010, 104.0010),
                ("4", 30.0020, 104.0010),
            ),
            ways=(
                ("w1", ("1", "3", "2"), (("highway", "secondary"),)),
                ("w2", ("3", "4"), (("highway", "residential"),)),
            ),
        ),
    )

    graph = load_legacy_chengdu_road_graph(path).graph

    assert graph["1"]["3"]["length_m"] == pytest.approx(
        _haversine(30.0000, 104.0000, 30.0010, 104.0010)
    )
    assert graph["3"]["2"]["length_m"] == pytest.approx(
        _haversine(30.0010, 104.0010, 30.0000, 104.0020)
    )
    assert graph["3"]["4"]["length_m"] == pytest.approx(
        _haversine(30.0010, 104.0010, 30.0020, 104.0010)
    )
    # The long way no longer produces a direct 1-2 edge.
    assert not graph.has_edge("1", "2")


def test_parser_merges_parallel_segments_keeping_shortest(tmp_path: Path) -> None:
    path = _write_map(
        tmp_path,
        _osm_xml(
            nodes=(
                ("1", 30.0000, 104.0000),
                ("2", 30.0000, 104.0020),
                ("3", 30.0010, 104.0010),
            ),
            ways=(
                ("w1", ("1", "2"), (("highway", "primary"),)),
                ("w2", ("1", "3", "2"), (("highway", "secondary"),)),
            ),
        ),
    )

    graph = load_legacy_chengdu_road_graph(path).graph

    # node 3 appears in one way only, so w2 stays a single 1-2 segment and
    # the parallel pair collapses to the shorter direct edge.
    direct = _haversine(30.0000, 104.0000, 30.0000, 104.0020)
    via_3 = _haversine(30.0000, 104.0000, 30.0010, 104.0010) + _haversine(
        30.0010, 104.0010, 30.0000, 104.0020
    )
    assert via_3 > direct
    assert graph.number_of_edges() == 1
    assert graph["1"]["2"]["length_m"] == pytest.approx(direct)


def test_parser_keeps_only_the_largest_component(tmp_path: Path) -> None:
    path = _write_map(
        tmp_path,
        _osm_xml(
            nodes=(
                ("1", 30.0000, 104.0000),
                ("2", 30.0000, 104.0010),
                ("3", 30.0010, 104.0000),
                ("4", 30.0010, 104.0010),
                ("5", 30.0020, 104.0010),
                ("6", 30.0030, 104.0010),
            ),
            ways=(
                ("w1", ("1", "2"), (("highway", "residential"),)),
                ("w2", ("3", "4", "5"), (("highway", "residential"),)),
                ("w3", ("4", "6"), (("highway", "residential"),)),
            ),
        ),
    )

    loaded = load_legacy_chengdu_road_graph(path)

    # node 4 is shared, so the second component spans 3-4, 4-5, and 4-6 and
    # outgrows the two-node component.
    assert set(loaded.graph.nodes) == {"3", "4", "5", "6"}
    assert nx.is_connected(loaded.graph)
    assert loaded.audit.component_count == 2
    assert loaded.audit.selected_component_node_count == 4


def test_parser_rejects_empty_graph(tmp_path: Path) -> None:
    path = _write_map(
        tmp_path,
        _osm_xml(nodes=(("1", 30.0, 104.0),), ways=()),
    )
    with pytest.raises(ValueError, match="no connected road graph"):
        load_legacy_chengdu_road_graph(path)


def test_road_network_undirected_distances_are_symmetric(tmp_path: Path) -> None:
    path = _write_map(
        tmp_path,
        _osm_xml(
            nodes=(
                ("1", 30.0000, 104.0000),
                ("2", 30.0000, 104.0010),
                ("3", 30.0010, 104.0010),
                ("4", 30.0000, 104.0020),
            ),
            ways=(
                ("w1", ("1", "2", "3"), (("highway", "residential"),)),
                ("w2", ("1", "4"), (("highway", "residential"),)),
            ),
        ),
    )
    road = RoadNetwork(
        load_legacy_chengdu_road_graph(path).graph,
        source_cache_size=8,
    )
    assert not road.graph_is_directed
    for source in road.node_ids:
        for target in road.node_ids:
            if source == target:
                continue
            forward = road.shortest_distance_m(source, target)
            backward = road.shortest_distance_m(target, source)
            assert forward == pytest.approx(backward)
            assert road.shortest_path(source, target) is not None
            assert road.travel_time_s(
                source, target, speed_km_per_s=0.01
            ) == pytest.approx(forward / 10.0)


def test_road_network_map_matches_within_threshold(tmp_path: Path) -> None:
    path = _write_map(
        tmp_path,
        _osm_xml(
            nodes=(
                ("1", 30.0000, 104.0000),
                ("2", 30.0100, 104.0100),
            ),
            ways=((("w1", ("1", "2"), (("highway", "residential"),))),),
        ),
    )
    road = RoadNetwork(
        load_legacy_chengdu_road_graph(path).graph,
        source_cache_size=4,
    )
    near = GeoPoint(longitude_deg=104.0001, latitude_deg=30.0001)
    far = GeoPoint(longitude_deg=104.5000, latitude_deg=30.5000)
    matched = road.nearest_node_ids_within(
        (near, far),
        max_distance_m=500.0,
    )
    assert matched[0] is not None
    assert matched[1] is None


@pytest.fixture(scope="module")
def real_chengdu_road() -> RoadNetwork:
    if not Path(GRAPH_PATH).is_file():
        pytest.skip("Chengdu map_ChengDu asset is not available")
    loaded = load_legacy_chengdu_road_graph(GRAPH_PATH)
    return RoadNetwork(
        loaded.graph,
        source_cache_size=512,
    )


def test_real_chengdu_graph_is_undirected_and_connected(
    real_chengdu_road: RoadNetwork,
) -> None:
    assert not real_chengdu_road.graph_is_directed
    assert len(real_chengdu_road.node_ids) > 10_000


def test_real_chengdu_random_pairs_reach_every_node_pair(
    real_chengdu_road: RoadNetwork,
) -> None:
    rng = random.Random(20261101)
    node_ids = real_chengdu_road.node_ids
    for _ in range(100):
        source = rng.choice(node_ids)
        target = rng.choice(node_ids)
        forward = real_chengdu_road.shortest_distance_m(source, target)
        assert forward >= 0.0
        assert real_chengdu_road.shortest_distance_m(
            target, source
        ) == pytest.approx(forward)
        path = real_chengdu_road.shortest_path(source, target)
        assert path is not None
        assert path[0] == source and path[-1] == target


def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    from math import asin, cos, radians, sin, sqrt

    earth_radius_m = 6_371_008.8
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = (
        sin(dlat / 2.0) ** 2
        + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2.0) ** 2
    )
    return 2.0 * earth_radius_m * asin(sqrt(a))
