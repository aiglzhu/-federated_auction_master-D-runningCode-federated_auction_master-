"""Contracts for the immutable Chengdu road artifact boundary."""

from __future__ import annotations

import importlib
import json
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from env.Domain import GeoPoint
from env.utils import GraphUtils
from env.utils.BuildLock import ExclusiveBuildLock
from env.utils.GraphUtils import RoadNetwork, load_legacy_chengdu_road_graph
from env.utils.RoadArtifact import (
    compile_road_artifact,
    load_road_network_artifact,
    road_artifact_fingerprint,
)


def test_unsigned_decreasing_indptr_is_rejected_before_csr_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    road_network_module = importlib.import_module("env.utils.RoadNetwork")

    def csr_must_not_run(*args: object, **kwargs: object) -> None:
        raise AssertionError("malformed CSR reached scipy construction")

    monkeypatch.setattr(road_network_module, "csr_matrix", csr_must_not_run)
    with pytest.raises(ValueError, match="non-decreasing"):
        RoadNetwork.from_arrays(
            node_ids=np.array(("a", "b"), dtype=np.str_),
            coordinates=np.array(
                ((104.0, 30.0), (104.001, 30.0)),
                dtype=np.float64,
            ),
            csr_data=np.array((1.0,), dtype=np.float64),
            csr_indices=np.array((1,), dtype=np.uint64),
            csr_indptr=np.array((0, 2, 1), dtype=np.uint64),
            directed=True,
            source_cache_size=1,
        )


def _tiny_map() -> str:
    return """<?xml version="1.0" encoding="UTF-8"?>
<osm>
  <node id="a" lat="30.0000" lon="104.0000"/>
  <node id="b" lat="30.0000" lon="104.0010"/>
  <node id="c" lat="30.0010" lon="104.0010"/>
  <way id="w1">
    <nd ref="a"/><nd ref="b"/><nd ref="c"/>
    <tag k="highway" v="residential"/>
  </way>
</osm>
"""


def _write_map(tmp_path: Path) -> Path:
    path = tmp_path / "map_ChengDu"
    path.write_text(_tiny_map(), encoding="utf-8")
    return path


def _tiny_shanghai_graphml() -> str:
    return """<?xml version="1.0" encoding="UTF-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
  <key id="x" for="node" attr.name="x" attr.type="string"/>
  <key id="y" for="node" attr.name="y" attr.type="string"/>
  <key id="length" for="edge" attr.name="length" attr.type="string"/>
  <graph id="G" edgedefault="directed">
    <node id="a"><data key="x">121.0000</data><data key="y">31.0000</data></node>
    <node id="b"><data key="x">121.0010</data><data key="y">31.0000</data></node>
    <node id="c"><data key="x">121.0020</data><data key="y">31.0000</data></node>
    <node id="d"><data key="x">121.1000</data><data key="y">31.1000</data></node>
    <node id="e"><data key="x">121.1010</data><data key="y">31.1000</data></node>
    <edge id="ab-short" source="a" target="b"><data key="length">3.0</data></edge>
    <edge id="ab-long" source="a" target="b"><data key="length">5.0</data></edge>
    <edge id="ba" source="b" target="a"><data key="length">7.0</data></edge>
    <edge id="bc" source="b" target="c"><data key="length">4.0</data></edge>
    <edge id="cb" source="c" target="b"><data key="length">6.0</data></edge>
    <edge id="cc" source="c" target="c"><data key="length">1.0</data></edge>
    <edge id="de" source="d" target="e"><data key="length">2.0</data></edge>
    <edge id="ed" source="e" target="d"><data key="length">2.5</data></edge>
  </graph>
</graphml>
"""


def _write_shanghai_graphml(tmp_path: Path) -> Path:
    path = tmp_path / "osm-shanghai.graphml"
    path.write_text(_tiny_shanghai_graphml(), encoding="utf-8")
    return path


def test_shanghai_graphml_normalizes_to_undirected_largest_component_and_artifact(
    tmp_path: Path,
) -> None:
    source_path = _write_shanghai_graphml(tmp_path)

    loaded = GraphUtils.load_osm_shanghai_road_graph(source_path)
    graph = loaded.graph

    assert type(graph) is nx.Graph
    assert set(graph.nodes) == {"a", "b", "c"}
    assert set(graph.edges) == {("a", "b"), ("b", "c")}
    assert graph["a"]["b"] == {"length_m": 3.0}
    assert graph["b"]["c"] == {"length_m": 4.0}
    assert all(
        isinstance(attributes[coordinate], float)
        for _, attributes in graph.nodes(data=True)
        for coordinate in ("x", "y")
    )
    assert not list(nx.selfloop_edges(graph))
    assert loaded.audit.source_node_count == 5
    assert loaded.audit.source_edge_count == 8
    assert loaded.audit.removed_self_loop_count == 1
    assert loaded.audit.collapsed_edge_count == 4
    assert loaded.audit.component_count == 2
    assert loaded.audit.selected_component_node_count == 3
    assert loaded.audit.selected_component_edge_count == 2

    artifact_dir = tmp_path / "road-artifact"
    assert road_artifact_fingerprint(
        source_path,
        GraphUtils.OSM_SHANGHAI_PARSER_VERSION,
    ) != road_artifact_fingerprint(
        source_path,
        GraphUtils.LEGACY_CHENGDU_PARSER_VERSION,
    )
    manifest = compile_road_artifact(
        source_path,
        artifact_dir,
        parser_version=GraphUtils.OSM_SHANGHAI_PARSER_VERSION,
    )
    assert manifest.parser_version == "osm-shanghai-v1"
    assert manifest.directed is False
    assert manifest.audit["source_edge_count"] == 8

    road = load_road_network_artifact(artifact_dir, source_cache_size=2)
    try:
        assert road.graph_is_directed is False
        assert road.shortest_distance_m("a", "c") == pytest.approx(7.0)
        assert road.shortest_distance_m("c", "a") == pytest.approx(7.0)
    finally:
        road.close()


def test_compiled_artifact_matches_graph_constructor(tmp_path: Path) -> None:
    source_path = _write_map(tmp_path)
    artifact_dir = tmp_path / "road-artifact"

    source_graph = load_legacy_chengdu_road_graph(source_path)
    expected = RoadNetwork(source_graph.graph, source_cache_size=8)
    manifest = compile_road_artifact(source_path, artifact_dir)
    actual = load_road_network_artifact(artifact_dir, source_cache_size=8)

    assert manifest.node_count == len(expected.node_ids)
    assert manifest.edge_count == expected._directed_csr.nnz
    assert actual.node_ids == expected.node_ids
    assert actual.graph_is_directed == expected.graph_is_directed
    np.testing.assert_array_equal(actual._coordinates, expected._coordinates)
    np.testing.assert_array_equal(
        actual._directed_csr.data,
        expected._directed_csr.data,
    )
    np.testing.assert_array_equal(
        actual._directed_csr.indices,
        expected._directed_csr.indices,
    )
    np.testing.assert_array_equal(
        actual._directed_csr.indptr,
        expected._directed_csr.indptr,
    )
    point = GeoPoint(longitude_deg=104.0009, latitude_deg=30.0001)
    assert actual.nearest_node_ids((point,)) == expected.nearest_node_ids((point,))
    for source, target in (("a", "c"), ("c", "a")):
        assert actual.shortest_distance_m(source, target) == pytest.approx(
            expected.shortest_distance_m(source, target),
        )


def test_artifact_fingerprint_changes_when_source_identity_changes(
    tmp_path: Path,
) -> None:
    source_path = _write_map(tmp_path)
    parser_version = "test-parser-v1"
    first = road_artifact_fingerprint(source_path, parser_version)
    os.utime(
        source_path,
        ns=(source_path.stat().st_atime_ns, source_path.stat().st_mtime_ns + 1),
    )
    second = road_artifact_fingerprint(source_path, parser_version)

    assert first != second


def test_valid_artifact_cache_hit_skips_xml_parser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = _write_map(tmp_path)
    artifact_dir = tmp_path / "road-artifact"
    first = compile_road_artifact(source_path, artifact_dir)

    def parser_must_not_run(path: Path):
        raise AssertionError(f"cache hit reparsed {path}")

    monkeypatch.setattr(
        GraphUtils,
        "load_legacy_chengdu_road_graph",
        parser_must_not_run,
    )
    second = compile_road_artifact(source_path, artifact_dir)

    assert second == first


def test_unknown_parser_version_fails_fast(tmp_path: Path) -> None:
    source_path = _write_map(tmp_path)
    artifact_dir = tmp_path / "road-artifact"

    with pytest.raises(ValueError, match="unsupported road artifact parser_version"):
        compile_road_artifact(
            source_path,
            artifact_dir,
            parser_version="unknown-parser-v1",
        )

    assert not artifact_dir.exists()


def test_truncated_array_cache_is_rebuilt_without_force(tmp_path: Path) -> None:
    source_path = _write_map(tmp_path)
    artifact_dir = tmp_path / "road-artifact"
    first = compile_road_artifact(source_path, artifact_dir)
    (artifact_dir / "coordinates.npy").write_bytes(b"")

    rebuilt = compile_road_artifact(source_path, artifact_dir)
    road = load_road_network_artifact(artifact_dir, source_cache_size=2)

    assert rebuilt == first
    assert road.node_ids == ("a", "c")


def test_loaded_artifact_arrays_are_read_only(tmp_path: Path) -> None:
    source_path = _write_map(tmp_path)
    artifact_dir = tmp_path / "road-artifact"
    compile_road_artifact(source_path, artifact_dir)
    road = load_road_network_artifact(artifact_dir, source_cache_size=2)

    with pytest.raises(ValueError):
        road._coordinates[0, 0] = 0.0
    with pytest.raises(ValueError):
        road._directed_csr.data[0] = 0.0
    with pytest.raises(ValueError):
        road._directed_csr.indices[0] = 0
    with pytest.raises(ValueError):
        road._directed_csr.indptr[0] = 0


def test_artifact_digest_detects_same_shape_csr_tampering_and_rebuilds(
    tmp_path: Path,
) -> None:
    source_path = _write_map(tmp_path)
    artifact_dir = tmp_path / "road-artifact"
    first = compile_road_artifact(source_path, artifact_dir)

    data_path = artifact_dir / "csr_data.npy"
    data = np.load(data_path, allow_pickle=False).copy()
    data[0] = data[0] + 1.0
    np.save(data_path, data, allow_pickle=False)

    with pytest.raises(ValueError, match="digest"):
        load_road_network_artifact(artifact_dir, source_cache_size=2)

    rebuilt = compile_road_artifact(source_path, artifact_dir)
    assert rebuilt == first
    assert load_road_network_artifact(artifact_dir, source_cache_size=2).node_ids == (
        "a",
        "c",
    )


def test_road_network_close_is_idempotent_and_context_managed(
    tmp_path: Path,
) -> None:
    source_path = _write_map(tmp_path)
    artifact_dir = tmp_path / "road-artifact"
    compile_road_artifact(source_path, artifact_dir)
    road = load_road_network_artifact(artifact_dir, source_cache_size=2)
    road.shortest_distance_m("a", "c")
    assert road.cache_info().current_size == 1

    with road:
        pass
    road.close()
    assert road.cache_info().current_size == 0
    assert road.pair_cache_info().current_size == 0
    with pytest.raises(RuntimeError, match="closed"):
        _ = road.node_ids
    with pytest.raises(RuntimeError, match="closed"):
        road.shortest_path("a", "c")


def test_runtime_close_keeps_parent_artifact_mapped_in_isolated_process(
    tmp_path: Path,
) -> None:
    source_path = _write_map(tmp_path)
    artifact_dir = tmp_path / "road-artifact"
    compile_road_artifact(source_path, artifact_dir)
    script = """
import sys

import env.utils.RoadArtifact as artifact_module

real_loader = artifact_module.load_road_network_artifact
load_calls = 0

def counted_loader(*args, **kwargs):
    global load_calls
    load_calls += 1
    return real_loader(*args, **kwargs)

artifact_module.load_road_network_artifact = counted_loader
base = artifact_module.load_road_network_artifact(
    sys.argv[1],
    source_cache_size=2,
)
first = base.fork_runtime()
expected = base.shortest_distance_m("a", "c")
assert first.shortest_distance_m("a", "c") == expected
first.close()
assert base.shortest_distance_m("a", "c") == expected
second = base.fork_runtime()
assert second.shortest_distance_m("c", "a") == expected
second.close()
assert base.shortest_distance_m("a", "c") == expected
assert load_calls == 1
base.close()
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(artifact_dir)],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_road_artifact_cold_compile_is_serialized_across_threads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = _write_map(tmp_path)
    artifact_dir = tmp_path / "road-artifact"
    original = GraphUtils.load_legacy_chengdu_road_graph
    calls = 0

    def counted(path):
        nonlocal calls
        calls += 1
        import time
        time.sleep(0.03)
        return original(path)

    monkeypatch.setattr(GraphUtils, "load_legacy_chengdu_road_graph", counted)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(compile_road_artifact, source_path, artifact_dir)
            for _ in range(2)
        ]
        manifests = [future.result() for future in futures]
    assert calls == 1
    assert manifests[0] == manifests[1]


def test_build_lock_does_not_reclaim_live_owner_with_old_mtime(tmp_path: Path) -> None:
    target = tmp_path / "artifact"
    holder = ExclusiveBuildLock(target, timeout_s=0.1, stale_after_s=0.05)
    holder.acquire()
    try:
        old = time.time() - 10.0
        os.utime(holder._lock_dir, (old, old))
        os.utime(holder._lock_dir / "heartbeat", (old, old))
        contender = ExclusiveBuildLock(
            target,
            timeout_s=0.1,
            stale_after_s=0.05,
        )
        with pytest.raises(TimeoutError):
            contender.acquire()
    finally:
        holder.release()


def test_build_lock_reclaims_dead_owner_and_old_owner_cannot_delete_winner(
    tmp_path: Path,
) -> None:
    target = tmp_path / "artifact"
    lock_dir = target.with_name(".artifact.lock")
    lock_dir.mkdir(parents=True)
    old_owner = ExclusiveBuildLock(target, timeout_s=0.2, stale_after_s=0.05)
    (lock_dir / "owner.json").write_text(
        json.dumps(
            {
                "pid": 999_999_999,
                "host": socket.gethostname(),
                "start_token": "dead",
                "token": old_owner._owner,
            }
        ),
        encoding="ascii",
    )
    (lock_dir / "heartbeat").touch()
    old = time.time() - 10.0
    os.utime(lock_dir / "heartbeat", (old, old))

    winner = ExclusiveBuildLock(target, timeout_s=0.2, stale_after_s=0.05)
    winner.acquire()
    try:
        assert json.loads(
            (lock_dir / "owner.json").read_text(encoding="ascii")
        )["token"] == winner._owner
        old_owner.release()
        assert lock_dir.is_dir()
    finally:
        winner.release()


def test_build_lock_reclaims_confirmed_dead_owner_with_fresh_heartbeat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "artifact"
    lock_dir = target.with_name(".artifact.lock")
    lock_dir.mkdir(parents=True)
    (lock_dir / "owner.json").write_text(
        json.dumps(
            {
                "pid": 2_000_000_000,
                "host": socket.gethostname(),
                "start_token": "dead",
                "token": "old-owner",
            }
        ),
        encoding="ascii",
    )
    (lock_dir / "heartbeat").touch()

    build_lock_module = importlib.import_module("env.utils.BuildLock")

    def unexpected_wait(_seconds: float) -> None:
        raise AssertionError("confirmed dead build owner required a stale wait")

    monkeypatch.setattr(build_lock_module.time, "sleep", unexpected_wait)
    winner = ExclusiveBuildLock(target, stale_after_s=600.0)
    winner.acquire()
    try:
        assert json.loads(
            (lock_dir / "owner.json").read_text(encoding="ascii")
        )["token"] == winner._owner
    finally:
        winner.release()


def test_build_lock_liveness_probe_permission_is_conservatively_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_lock_module = importlib.import_module("env.utils.BuildLock")
    owner = {
        "pid": 1234,
        "host": socket.gethostname(),
        "start_token": "start",
    }
    monkeypatch.setattr(
        build_lock_module.os,
        "kill",
        lambda *_args: (_ for _ in ()).throw(PermissionError()),
    )

    assert build_lock_module._owner_is_alive(owner)
    assert not build_lock_module._owner_is_confirmed_dead(owner)


def test_build_lock_pid_reuse_is_confirmed_dead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_lock_module = importlib.import_module("env.utils.BuildLock")
    owner = {
        "pid": 1234,
        "host": socket.gethostname(),
        "start_token": "old-start",
    }
    monkeypatch.setattr(build_lock_module.os, "kill", lambda *_args: None)
    monkeypatch.setattr(
        build_lock_module,
        "_process_start_token",
        lambda _pid: "new-start",
    )

    assert build_lock_module._owner_is_confirmed_dead(owner)


def test_build_lock_default_waiter_survives_active_owner_lease(
    tmp_path: Path,
) -> None:
    target = tmp_path / "artifact"
    holder = ExclusiveBuildLock(target, stale_after_s=0.05)
    holder.acquire()
    contender = ExclusiveBuildLock(target, stale_after_s=0.05)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(contender.acquire)
        try:
            time.sleep(0.15)
            assert not future.done()
            holder.release()
            future.result(timeout=1.0)
        finally:
            contender.release()
