"""Legacy order-bbox Station grid: parameterized parts/inset semantics."""

from __future__ import annotations

from dataclasses import replace

import networkx as nx
import pytest

from config import ExperimentConfig
from env.Domain import GeoPoint, Station
from env.utils.GraphUtils import (
    RoadNetwork,
    Region,
    RegionIndex,
    build_legacy_station_grid,
)


def _grid_road() -> RoadNetwork:
    """Connected 0.001-degree lattice covering a wide bounding box."""

    graph = nx.Graph()
    nodes: list[str] = []
    for lng_index in range(11):
        for lat_index in range(7):
            node_id = f"n{lng_index}x{lat_index}"
            graph.add_node(
                node_id,
                x=104.000 + lng_index * 0.001,
                y=30.000 + lat_index * 0.001,
            )
            nodes.append(node_id)
    for lng_index in range(11):
        for lat_index in range(7):
            node_id = f"n{lng_index}x{lat_index}"
            if lng_index + 1 < 11:
                graph.add_edge(
                    node_id,
                    f"n{lng_index + 1}x{lat_index}",
                    length_m=90.0,
                )
            if lat_index + 1 < 7:
                graph.add_edge(
                    node_id,
                    f"n{lng_index}x{lat_index + 1}",
                    length_m=110.0,
                )
    return RoadNetwork(graph, source_cache_size=32)


def _reference_points() -> tuple[GeoPoint, ...]:
    return tuple(
        GeoPoint(
            longitude_deg=104.000 + lng_index * 0.001,
            latitude_deg=30.000 + lat_index * 0.001,
        )
        for lng_index in range(11)
        for lat_index in range(7)
    )


def test_grid_counts_derive_from_parts_with_stable_ids() -> None:
    region_index, station_index, audit = build_legacy_station_grid(
        road_network=_grid_road(),
        reference_points=_reference_points(),
        parts=3,
        inset_ratio=0.2,
        max_station_map_distance_m=500.0,
    )

    assert audit.grid_parts == 3
    assert audit.region_count == (3 - 1) ** 2 == 4
    assert audit.station_count == 4
    assert tuple(region.region_id for region in region_index.regions) == (
        "R1",
        "R2",
        "R3",
        "R4",
    )
    assert tuple(
        station.station_id for station in station_index.stations
    ) == ("S1", "S2", "S3", "S4")


def test_grid_build_is_deterministic() -> None:
    kwargs = dict(
        road_network=_grid_road(),
        reference_points=_reference_points(),
        parts=3,
        inset_ratio=0.2,
        max_station_map_distance_m=500.0,
    )
    first, _, _ = build_legacy_station_grid(**kwargs)
    second, _, _ = build_legacy_station_grid(**kwargs)

    assert tuple(
        (region.region_id, region.bounds, region.node_ids)
        for region in first.regions
    ) == tuple(
        (region.region_id, region.bounds, region.node_ids)
        for region in second.regions
    )


def test_parts_and_inset_are_parameters_not_constants() -> None:
    road = _grid_road()
    points = _reference_points()
    narrow, _, narrow_audit = build_legacy_station_grid(
        road_network=road,
        reference_points=points,
        parts=3,
        inset_ratio=0.4,
        max_station_map_distance_m=500.0,
    )
    wide, _, wide_audit = build_legacy_station_grid(
        road_network=road,
        reference_points=points,
        parts=5,
        inset_ratio=0.1,
        max_station_map_distance_m=500.0,
    )

    assert narrow_audit.region_count == 4
    assert wide_audit.region_count == 16
    assert narrow_audit.service_bounds != wide_audit.service_bounds
    narrow_span = narrow_audit.service_bounds[2] - narrow_audit.service_bounds[0]
    wide_span = wide_audit.service_bounds[2] - wide_audit.service_bounds[0]
    assert narrow_span < wide_span
    assert len(narrow.regions) == 4
    assert len(wide.regions) == 16


def test_region_point_lookup_uses_half_open_bounds() -> None:
    region_index, _, audit = build_legacy_station_grid(
        road_network=_grid_road(),
        reference_points=_reference_points(),
        parts=3,
        inset_ratio=0.2,
        max_station_map_distance_m=500.0,
    )
    min_lng, min_lat, max_lng, max_lat = audit.service_bounds
    center_lng = (min_lng + max_lng) / 2.0
    center_lat = (min_lat + max_lat) / 2.0

    assert region_index.region_id_for_point(
        GeoPoint(longitude_deg=min_lng, latitude_deg=min_lat)
    ) == "R1"
    # Half-open intervals: every inner grid line belongs to exactly one cell.
    assert region_index.region_id_for_point(
        GeoPoint(longitude_deg=center_lng, latitude_deg=min_lat)
    ) == "R3"
    assert region_index.region_id_for_point(
        GeoPoint(longitude_deg=min_lng, latitude_deg=center_lat)
    ) == "R2"
    assert region_index.region_id_for_point(
        GeoPoint(longitude_deg=center_lng, latitude_deg=center_lat)
    ) == "R4"
    # The exact upper boundary belongs to the final row/column.
    assert (
        region_index.region_id_for_point(
            GeoPoint(longitude_deg=max_lng, latitude_deg=center_lat)
        )
        == "R4"
    )
    assert region_index.region_id_for_point(
        GeoPoint(longitude_deg=max_lng, latitude_deg=max_lat)
    ) == "R4"
    # Outside the service grid nothing is assigned.
    assert (
        region_index.region_id_for_point(
            GeoPoint(longitude_deg=max_lng + 1e-9, latitude_deg=center_lat)
        )
        is None
    )


def test_each_station_maps_to_an_operational_node() -> None:
    road = _grid_road()
    _, station_index, audit = build_legacy_station_grid(
        road_network=road,
        reference_points=_reference_points(),
        parts=3,
        inset_ratio=0.2,
        max_station_map_distance_m=500.0,
    )
    assert audit.mapped_station_max_distance_m <= 500.0
    for station in station_index.stations:
        assert station.road_node_id in road.node_id_set
        assert road.shortest_distance_m(
            station.road_node_id, station.road_node_id
        ) == 0.0
        assert station_index.nearest_station(
            station.road_node_id
        ).station_id == station.station_id


def test_empty_cells_allowed_and_grid_nodes_need_no_full_coverage() -> None:
    # A road graph covering only the left half of the reference bbox leaves
    # right-half cells without road nodes; legacy semantics keep them as
    # coordinate-based Regions with Stations mapped to the nearest node.
    graph = nx.Graph()
    for lng_index in range(4):
        for lat_index in range(5):
            graph.add_node(
                f"n{lng_index}x{lat_index}",
                x=104.000 + lng_index * 0.001,
                y=30.000 + lat_index * 0.001,
            )
    for lng_index in range(4):
        for lat_index in range(5):
            if lng_index + 1 < 4:
                graph.add_edge(
                    f"n{lng_index}x{lat_index}",
                    f"n{lng_index + 1}x{lat_index}",
                    length_m=90.0,
                )
            if lat_index + 1 < 5:
                graph.add_edge(
                    f"n{lng_index}x{lat_index}",
                    f"n{lng_index}x{lat_index + 1}",
                    length_m=110.0,
                )
    road = RoadNetwork(graph, source_cache_size=16)
    points = tuple(
        GeoPoint(
            longitude_deg=104.000 + lng_index * 0.001,
            latitude_deg=30.000 + lat_index * 0.001,
        )
        for lng_index in range(7)
        for lat_index in range(5)
    )

    region_index, station_index, _ = build_legacy_station_grid(
        road_network=road,
        reference_points=points,
        parts=3,
        inset_ratio=0.1,
        max_station_map_distance_m=800.0,
    )

    assert len(region_index.regions) == 4
    assert len(station_index.stations) == 4
    for region in region_index.regions:
        assert region.bounds is not None
        assert isinstance(region.node_ids, frozenset)
        # Half-open bounds never overlap across cells.
        for other in region_index.regions:
            if other.region_id == region.region_id:
                continue
            assert not _bounds_overlap(region.bounds, other.bounds)
    # Transit-only nodes outside every cell are legal.
    region_index_with_transit = RegionIndex(
        regions=region_index.regions,
        graph_node_ids=road.node_ids,
        require_full_coverage=False,
    )
    assert region_index_with_transit.has_point_bounds


def test_grid_rejects_directed_road_network() -> None:
    directed = nx.DiGraph()
    directed.add_node("a", x=104.0, y=30.0)
    directed.add_node("b", x=104.001, y=30.0)
    directed.add_edge("a", "b", length_m=100.0)
    road = RoadNetwork(directed, source_cache_size=4)
    with pytest.raises(ValueError, match="undirected"):
        build_legacy_station_grid(
            road_network=road,
            reference_points=(
                GeoPoint(longitude_deg=104.0, latitude_deg=30.0),
                GeoPoint(longitude_deg=104.001, latitude_deg=30.0),
            ),
            parts=2,
            inset_ratio=0.0,
            max_station_map_distance_m=500.0,
        )


def test_config_validates_grid_counts_against_parts() -> None:
    base = ExperimentConfig()
    assert base.stations.station_grid_parts == 11
    assert base.regions.region_count == (11 - 1) ** 2
    assert base.stations.station_count == (11 - 1) ** 2

    mismatch = replace(
        base,
        stations=replace(base.stations, station_grid_parts=4),
    )
    with pytest.raises(ValueError, match=r"\(station_grid_parts - 1\)"):
        mismatch.validate()

    wrong_method = replace(
        base,
        stations=replace(
            base.stations,
            generation_method="precomputed_region_centers",
        ),
    )
    with pytest.raises(ValueError, match="legacy_grid_midpoint"):
        wrong_method.validate()

    valid = replace(
        base,
        stations=replace(
            base.stations,
            station_count=4,
            station_grid_parts=3,
            station_bounds_inset_ratio=0.1,
        ),
        regions=replace(base.regions, region_count=4),
        privacy=replace(base.privacy, location_landmark_count=4),
    )
    valid.validate()


def test_inset_ratio_must_stay_below_half() -> None:
    base = ExperimentConfig()
    invalid = replace(
        base,
        stations=replace(base.stations, station_bounds_inset_ratio=0.5),
    )
    with pytest.raises(ValueError, match="inset_ratio"):
        invalid.validate()


def _bounds_overlap(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> bool:
    min_lng1, min_lat1, max_lng1, max_lat1 = left
    min_lng2, min_lat2, max_lng2, max_lat2 = right
    return not (
        max_lng1 <= min_lng2
        or max_lng2 <= min_lng1
        or max_lat1 <= min_lat2
        or max_lat2 <= min_lat1
    )
