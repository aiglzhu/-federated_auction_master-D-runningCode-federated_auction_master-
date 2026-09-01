from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from math import isfinite, nextafter
from types import SimpleNamespace

import pytest

import experiments.canonical_context as canonical_context_module
from config import (
    DatasetSplit,
    PlatformSourceFiles,
    synthetic_experiment_config,
)
from env.Domain import (
    GeoPoint,
    ParcelType,
    Station,
    VehicleSnapshot,
    VehicleStatus,
)
from env.Environment import Environment
from env.utils.GraphUtils import Region
from env.utils.TaskUtils import (
    CanonicalOrder,
    FormalWindowOrderScan,
    build_formal_window_partition_manifest,
)
from experiments.canonical_context import (
    CanonicalAxisContext,
    CanonicalContextManifest,
    build_or_load_canonical_context,
    canonical_manifest_fingerprint,
    compress_seconds_of_day,
    derive_axis_seed,
    derive_point_selection,
    pickup_deadline_s,
    resolve_point_from_context,
)
from experiments.specs import (
    ExperimentPoint,
    ExperimentPointSpec,
    build_sweep_points,
    derive_point_seed,
)


def _order(platform: str, index: int, parcel_type: ParcelType) -> CanonicalOrder:
    identifier = f"{platform}-{parcel_type.value}-{index:02d}"
    return CanonicalOrder(
        canonical_order_id=identifier,
        semantic_order_id=identifier,
        source_partition=f"source-{platform}",
        raw_order_id=identifier,
        start_epoch_s=1_700_000_000 + index,
        arrival_time_s=3_600 + index,
        pickup_location=GeoPoint(longitude_deg=104.0 + index / 10_000, latitude_deg=30.0),
        dropoff_location=GeoPoint(longitude_deg=104.1 + index / 10_000, latitude_deg=30.1),
        parcel_type=parcel_type,
        fare_amount=12.0 if parcel_type is ParcelType.PICKUP else 0.0,
        capacity_units=2,
    )


def _vehicle(platform: str, index: int) -> VehicleSnapshot:
    return VehicleSnapshot(
        vehicle_id=f"{platform}-ev-{index:02d}",
        platform_id=platform,
        current_road_node_id="node-1",
        current_location=GeoPoint(longitude_deg=104.0, latitude_deg=30.0),
        status=VehicleStatus.IDLE,
        max_capacity=4,
        speed_km_per_s=0.01,
        service_radius_km=5.0,
        load_count=0,
        route_version=0,
        route_stops=(),
        onboard_parcel_ids=(),
        active_leg_target_stop_id=None,
        active_leg_remaining_distance_km=0.0,
    )


def _manifest(
    *,
    seed: int,
    platforms: tuple[str, ...] = ("P1", "P2"),
) -> CanonicalContextManifest:
    values = {
        "preset": "small",
        "axis_name": "parcel_num",
        "dataset_split": "test",
        "canonical_seed": seed,
        "road_fingerprint": "road-fingerprint",
        "region_station_fingerprint": "region-station-fingerprint",
        "source_ids": tuple(f"source-{platform}" for platform in platforms),
        "pickup_counts_by_platform": {platform: 4 for platform in platforms},
        "dropoff_counts_by_platform": {platform: 2 for platform in platforms},
        "ev_counts_by_platform": {platform: 3 for platform in platforms},
        "time_mapping": {
            "window_start_s": 8 * 60 * 60,
            "window_end_s": 9 * 60 * 60,
            "source_day_s": 86_400.0,
            "pickup_deadline_s": 720.0,
        },
    }
    return CanonicalContextManifest(
        fingerprint=canonical_manifest_fingerprint(**values),
        **values,
    )


def test_manifest_accepts_numeric_platform_source_mapping_order() -> None:
    """P12/P16 source mappings must use numeric, not lexical, platform order."""

    platforms = tuple(f"P{index}" for index in range(1, 13))
    values = {
        "preset": "formal_cd",
        "axis_name": "platform_num",
        "dataset_split": "test",
        "canonical_seed": 17,
        "road_fingerprint": "road-fingerprint",
        "region_station_fingerprint": "region-station-fingerprint",
        "source_ids": tuple(f"source-{index}" for index in range(1, 13)),
        "source_ids_by_platform": {
            platform: (f"source-{index}",)
            for index, platform in enumerate(platforms, start=1)
        },
        "pickup_counts_by_platform": {platform: 1 for platform in platforms},
        "dropoff_counts_by_platform": {platform: 1 for platform in platforms},
        "ev_counts_by_platform": {platform: 1 for platform in platforms},
        "time_mapping": {
            "window_start_s": 8 * 60 * 60,
            "window_end_s": 9 * 60 * 60,
            "source_day_s": 86_400.0,
            "pickup_deadline_s": 720.0,
        },
    }

    manifest = CanonicalContextManifest(
        fingerprint=canonical_manifest_fingerprint(**values),
        **values,
    )

    assert tuple(manifest.pickup_counts_by_platform) == platforms


def _context(*, reverse_input: bool = False) -> CanonicalAxisContext:
    manifest = _manifest(seed=derive_axis_seed(17, "small", "parcel_num"))
    orders = {}
    vehicles = {}
    for platform in ("P1", "P2"):
        values = [
            _order(platform, index, ParcelType.PICKUP)
            for index in range(1, 7)
        ] + [
            _order(platform, index, ParcelType.DROPOFF)
            for index in range(1, 5)
        ]
        orders[platform] = tuple(reversed(values) if reverse_input else values)
        evs = tuple(_vehicle(platform, index) for index in range(1, 6))
        vehicles[platform] = tuple(reversed(evs) if reverse_input else evs)
    return CanonicalAxisContext(
        manifest=manifest,
        orders_by_platform=orders,
        vehicles_by_platform=vehicles,
        regions=(Region(region_id="R1", node_ids=frozenset({"node-1"})),),
        stations=(
            Station(
                station_id="S1",
                region_id="R1",
                road_node_id="node-1",
                location=GeoPoint(longitude_deg=104.0, latitude_deg=30.0),
            ),
        ),
    )


def _point(*, seed: int, pickup: int, dropoff: int, ev: int) -> ExperimentPoint:
    return ExperimentPoint(
        preset="small",
        axis_name="parcel_num",
        axis_value=pickup,
        seed=seed,
        parcel_num=pickup * 2,
        ev_num=ev * 2,
        platform_num=2,
        capacity=30,
        serving_range_km=1.5,
        window_start_s=8 * 60 * 60,
        window_end_s=9 * 60 * 60,
        pickup_counts_by_platform={"P1": pickup, "P2": pickup},
        dropoff_counts_by_platform={"P1": dropoff, "P2": dropoff},
        ev_counts_by_platform={"P1": ev, "P2": ev},
    )


@pytest.mark.parametrize(
    ("seconds_of_day", "expected"),
    (
        (0.0, 8 * 60 * 60),
        (43_200.0, 8 * 60 * 60 + 1_800),
        (86_399.999, 8 * 60 * 60 + 3_599.9999583333335),
    ),
)
def test_formal_time_mapping_is_finite_and_half_open(
    seconds_of_day: float,
    expected: float,
) -> None:
    mapped = compress_seconds_of_day(
        seconds_of_day,
        window_start_s=8 * 60 * 60,
        window_end_s=9 * 60 * 60,
    )
    assert isfinite(mapped)
    assert 8 * 60 * 60 <= mapped < 9 * 60 * 60
    assert mapped == pytest.approx(expected)


@pytest.mark.parametrize(
    "value",
    (True, -0.1, 86_400.0, float("inf"), float("nan")),
)
def test_formal_time_mapping_rejects_invalid_seconds(value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        compress_seconds_of_day(
            value,
            window_start_s=8 * 60 * 60,
            window_end_s=9 * 60 * 60,
        )


def test_formal_time_mapping_accepts_largest_representable_day_second() -> None:
    mapped = compress_seconds_of_day(
        nextafter(86_400.0, 0.0),
        window_start_s=8 * 60 * 60,
        window_end_s=9 * 60 * 60,
    )
    assert 8 * 60 * 60 <= mapped < 9 * 60 * 60


def test_axis_seed_and_deadline_are_independent_and_stable() -> None:
    axis_seed = derive_axis_seed(17, "formal", "parcel_num")
    assert axis_seed == derive_axis_seed(17, "formal_cd", "parcel_num")
    assert axis_seed == derive_axis_seed(17, "formal_cd", "parcel_num")
    assert axis_seed != derive_point_seed(
        17,
        preset="formal_cd",
        axis_name="parcel_num",
        axis_value=5_000,
    )
    assert pickup_deadline_s(28_800.5) == pytest.approx(29_520.5)


def test_selection_is_a_typed_nested_prefix_with_unique_ids() -> None:
    context = _context()
    small = derive_point_selection(
        context,
        _point(seed=3, pickup=2, dropoff=1, ev=2),
    )
    large = derive_point_selection(
        context,
        _point(seed=99, pickup=4, dropoff=2, ev=3),
    )

    assert tuple(small.pickup_orders_by_platform) == ("P1", "P2")
    for platform in ("P1", "P2"):
        assert len(small.pickup_orders_by_platform[platform]) == 2
        assert len(small.dropoff_orders_by_platform[platform]) == 1
        assert len(small.vehicles_by_platform[platform]) == 2
        assert small.pickup_orders_by_platform[platform] == large.pickup_orders_by_platform[platform][:2]
        assert small.dropoff_orders_by_platform[platform] == large.dropoff_orders_by_platform[platform][:1]
        assert small.vehicles_by_platform[platform] == large.vehicles_by_platform[platform][:2]

    selected_ids = [
        order.canonical_order_id
        for orders in small.pickup_orders_by_platform.values()
        for order in orders
    ] + [
        order.canonical_order_id
        for orders in small.dropoff_orders_by_platform.values()
        for order in orders
    ]
    assert len(selected_ids) == len(set(selected_ids))


def test_input_order_does_not_change_axis_permutation() -> None:
    first = _context()
    second = _context(reverse_input=True)
    assert first.orders_by_platform == second.orders_by_platform
    assert first.vehicles_by_platform == second.vehicles_by_platform
    assert derive_point_selection(first, _point(seed=1, pickup=2, dropoff=1, ev=2)) == derive_point_selection(
        second,
        _point(seed=777, pickup=2, dropoff=1, ev=2),
    )


def test_manifest_and_context_copy_their_mappings() -> None:
    context = _context()
    with pytest.raises(TypeError):
        context.manifest.time_mapping["new"] = 1.0  # type: ignore[index]
    with pytest.raises(TypeError):
        context.orders_by_platform["P1"] = ()  # type: ignore[index]


def test_environment_rejects_canonical_context_for_a_different_split(
    tmp_path,
) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    context = _context()

    with pytest.raises(ValueError, match="canonical context split"):
        Environment.prepare_environment_split(
            config,
            DatasetSplit.VALIDATION,
            canonical_context=context,
            canonical_context_root=tmp_path,
        )


def test_context_rejects_duplicate_ids_and_short_maximum_pool() -> None:
    context = _context()
    duplicate = list(context.orders_by_platform["P2"])
    duplicate[0] = context.orders_by_platform["P1"][0]
    with pytest.raises(ValueError, match="canonical order ID"):
        CanonicalAxisContext(
            manifest=context.manifest,
            orders_by_platform={"P1": context.orders_by_platform["P1"], "P2": tuple(duplicate)},
            vehicles_by_platform=context.vehicles_by_platform,
            regions=context.regions,
            stations=context.stations,
        )

    with pytest.raises(ValueError, match="pickup"):
        derive_point_selection(
            context,
            _point(seed=1, pickup=7, dropoff=1, ev=2),
        )


@pytest.mark.parametrize(
    ("pickup", "dropoff", "ev", "message"),
    (
        (5, 2, 3, "pickup"),
        (4, 3, 3, "dropoff"),
        (4, 2, 4, "EV"),
    ),
)
def test_selection_rejects_quotas_above_manifest_maximum(
    pickup: int,
    dropoff: int,
    ev: int,
    message: str,
) -> None:
    # The raw context has 6 pickups, 4 drop-offs and 5 EVs per platform,
    # while the manifest maximum is 4/2/3.  A point may not silently expand
    # beyond that canonical maximum just because raw supply is available.
    with pytest.raises(ValueError, match=message):
        derive_point_selection(
            _context(),
            _point(seed=1, pickup=pickup, dropoff=dropoff, ev=ev),
        )


@pytest.mark.parametrize("mutation", ("arrival", "location", "fare", "vehicle"))
def test_context_fingerprint_covers_order_and_vehicle_payload(
    mutation: str,
) -> None:
    context = _context()
    orders = {
        platform_id: tuple(values)
        for platform_id, values in context.orders_by_platform.items()
    }
    vehicles = {
        platform_id: tuple(values)
        for platform_id, values in context.vehicles_by_platform.items()
    }
    first_platform = "P1"
    if mutation == "vehicle":
        vehicle = vehicles[first_platform][0]
        vehicles[first_platform] = (replace(vehicle, route_version=1),) + vehicles[first_platform][1:]
    else:
        order = orders[first_platform][0]
        if mutation == "arrival":
            changed = replace(order, arrival_time_s=order.arrival_time_s + 1)
        elif mutation == "location":
            changed = replace(
                order,
                pickup_location=replace(
                    order.pickup_location,
                    longitude_deg=order.pickup_location.longitude_deg + 0.001,
                ),
            )
        else:
            changed = replace(order, fare_amount=(order.fare_amount or 0.0) + 1.0)
        orders[first_platform] = (changed,) + orders[first_platform][1:]
    changed_context = CanonicalAxisContext(
        manifest=context.manifest,
        orders_by_platform=orders,
        vehicles_by_platform=vehicles,
        regions=context.regions,
        stations=context.stations,
    )
    assert changed_context.fingerprint != context.fingerprint


def test_context_fingerprint_hashes_records_incrementally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context()
    original = canonical_context_module._canonical_value

    def reject_whole_context(value):
        if isinstance(value, dict) and {
            "manifest",
            "orders",
            "vehicles",
            "regions",
            "stations",
        }.issubset(value):
            raise AssertionError("whole canonical context was materialized")
        return original(value)

    monkeypatch.setattr(canonical_context_module, "_canonical_value", reject_whole_context)
    assert context.fingerprint


def test_unknown_preset_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown experiment preset"):
        derive_axis_seed(17, "not-a-preset", "parcel_num")


def test_formal_split_is_rejected_before_road_identity(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Built-in formal profiles may only prepare their registered test split."""

    point = build_sweep_points(
        preset="formal_cainiao",
        axis="default",
        master_seed=7,
    )[0]
    calls: list[object] = []

    def unexpected_road_identity(config):
        calls.append(config)
        raise AssertionError("road identity must not run for a disallowed split")

    monkeypatch.setattr(
        canonical_context_module,
        "_road_identity",
        unexpected_road_identity,
    )
    with pytest.raises(
        ValueError,
        match="formal_cainiao.*shanghai_cainiao.*train",
    ):
        build_or_load_canonical_context(
            synthetic_experiment_config(output_root=tmp_path / "run"),
            (point,),
            DatasetSplit.TRAIN,
            tmp_path / "canonical",
            trusted_root=tmp_path,
        )
    assert calls == []


def test_formal_metadata_is_validated_before_road_identity(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = canonical_context_module._formal_profile_for_preset(
        "formal_cainiao"
    )
    assert profile is not None
    point = build_sweep_points(
        preset="formal_cainiao",
        axis="default",
        master_seed=7,
    )[0]
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    calls: list[str] = []

    monkeypatch.setattr(
        canonical_context_module,
        "_profile_config_for_preset",
        lambda _config, _preset: (config, profile),
    )

    def reject_invalid_metadata(_config):
        calls.append("metadata")
        raise ValueError("invalid profile metadata")

    import env.Preparation as preparation

    monkeypatch.setattr(
        preparation,
        "_validate_parcel_v2_metadata",
        reject_invalid_metadata,
    )
    monkeypatch.setattr(
        canonical_context_module,
        "_road_identity",
        lambda _config: (_ for _ in ()).throw(
            AssertionError("road identity must not run")
        ),
    )

    with pytest.raises(ValueError, match="invalid profile metadata"):
        build_or_load_canonical_context(
            config,
            (point,),
            DatasetSplit.TEST,
            tmp_path / "canonical",
            trusted_root=tmp_path,
        )
    assert calls == ["metadata"]


def test_profile_metadata_records_conversion_identity(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import env.Preparation as preparation

    monkeypatch.setattr(
        preparation,
        "_validate_parcel_v2_metadata",
        lambda _config: None,
    )
    profile = canonical_context_module._formal_profile_for_preset(
        "formal_cainiao"
    )
    assert profile is not None
    dataset_root = tmp_path / "parcel-v2"
    dataset_root.mkdir()
    metadata_bytes = json.dumps(
        {
            "schema_name": profile.schema_name,
            "schema_version": 1,
            "seed": 37,
            "reference_year": 2026,
            "timezone": "Asia/Shanghai",
            "crs": "EPSG:4326",
            "selected_ds": ["0619", "0621", "0625", "0626"],
        },
        sort_keys=True,
    ).encode("utf-8")
    (dataset_root / "metadata.json").write_bytes(metadata_bytes)
    config = SimpleNamespace(
        paths=SimpleNamespace(
            dataset_root=dataset_root,
            graph_path=tmp_path / "road.graphml",
        )
    )

    identity = canonical_context_module._validated_profile_metadata(
        profile,
        config,
    )
    metadata = canonical_context_module._profile_metadata(
        profile,
        config,
        metadata_identity=identity,
    )

    assert metadata["metadata_sha256"] == canonical_context_module.sha256(
        metadata_bytes
    ).hexdigest()
    assert metadata["schema_version"] == 1
    assert metadata["seed"] == 37
    assert metadata["reference_year"] == 2026
    assert metadata["timezone"] == "Asia/Shanghai"
    assert metadata["crs"] == "EPSG:4326"
    assert metadata["selected_ds"] == ["0619", "0621", "0625", "0626"]


def test_road_identity_uses_configured_parser(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import env.utils.RoadArtifact as road_artifact_module

    graph_path = tmp_path / "shanghai.graphml"
    graph_path.write_text("graph", encoding="utf-8")
    observed: dict[str, object] = {}

    def fake_fingerprint(source_path, parser_version):
        observed["source_path"] = source_path
        observed["parser_version"] = parser_version
        return "f" * 64

    monkeypatch.setattr(
        road_artifact_module,
        "road_artifact_fingerprint",
        fake_fingerprint,
    )
    config = SimpleNamespace(
        dataset=SimpleNamespace(
            adapter="chengdu",
            road_parser="osm-shanghai-v1",
        ),
        paths=SimpleNamespace(graph_path=graph_path),
    )

    assert canonical_context_module._road_identity(config) == (
        "f" * 64,
        "osm-shanghai-v1",
    )
    assert observed["source_path"] == graph_path
    assert observed["parser_version"] == "osm-shanghai-v1"


def test_canonical_cache_hit_force_and_corruption_rebuild(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    point = replace(
        _point(seed=1, pickup=2, dropoff=1, ev=2),
        window_start_s=0,
        window_end_s=60,
    )
    import env.Preparation as preparation

    original = preparation._synthetic_pool
    calls = 0

    def counted(**kwargs):
        nonlocal calls
        calls += 1
        return original(**kwargs)

    monkeypatch.setattr(preparation, "_synthetic_pool", counted)
    cache_dir = tmp_path / "canonical"
    first = build_or_load_canonical_context(
        config,
        (point,),
        DatasetSplit.TEST,
        cache_dir,
        trusted_root=tmp_path,
    )
    assert calls > 0
    assert first.manifest.source_ids_by_platform == {
        "P1": ("synthetic-test-p1",),
        "P2": ("synthetic-test-p2",),
    }
    manifest_payload = json.loads(
        (cache_dir / "manifest.json").read_text(encoding="utf-8")
    )
    grid_audit = manifest_payload["grid_audit"]
    assert grid_audit["station_snap_distances_m"]
    assert len(grid_audit["station_snap_distances_m"]) == len(first.stations)

    calls = 0
    second = build_or_load_canonical_context(
        config,
        (point,),
        DatasetSplit.TEST,
        cache_dir,
        trusted_root=tmp_path,
    )
    assert calls == 0
    assert second.fingerprint == first.fingerprint

    calls = 0
    rebuilt = build_or_load_canonical_context(
        config,
        (point,),
        DatasetSplit.TEST,
        cache_dir,
        force=True,
        trusted_root=tmp_path,
    )
    assert calls > 0
    assert rebuilt.fingerprint == first.fingerprint

    (cache_dir / "context.pkl").write_bytes(b"truncated")
    calls = 0
    recovered = build_or_load_canonical_context(
        config,
        (point,),
        DatasetSplit.TEST,
        cache_dir,
        trusted_root=tmp_path,
    )
    assert calls > 0
    assert recovered.fingerprint == first.fingerprint

    changed_timezone = replace(
        config,
        dataset=replace(config.dataset, timezone="UTC"),
    )
    calls = 0
    rebuilt_for_timezone = build_or_load_canonical_context(
        changed_timezone,
        (point,),
        DatasetSplit.TEST,
        cache_dir,
        trusted_root=tmp_path,
    )
    assert calls > 0
    assert rebuilt_for_timezone.fingerprint == first.fingerprint


def test_canonical_cache_rejects_payload_symlink_and_tamper(tmp_path) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    point = replace(
        _point(seed=1, pickup=2, dropoff=1, ev=2),
        window_start_s=0,
        window_end_s=60,
    )
    cache_dir = tmp_path / "canonical"
    build_or_load_canonical_context(
        config,
        (point,),
        DatasetSplit.TEST,
        cache_dir,
        trusted_root=tmp_path,
    )
    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["payload_sha256"]

    payload_path = cache_dir / "context.pkl"
    payload_path.write_bytes(payload_path.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="payload digest"):
        canonical_context_module.load_canonical_context(
            cache_dir,
            trusted_root=tmp_path,
        )

    payload_path.unlink()
    payload_path.symlink_to(tmp_path / "missing.pkl")
    with pytest.raises(ValueError, match="regular file"):
        canonical_context_module.load_canonical_context(
            cache_dir,
            trusted_root=tmp_path,
        )


def test_canonical_cache_requires_trusted_root(tmp_path) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    point = replace(_point(seed=1, pickup=2, dropoff=1, ev=2), window_start_s=0, window_end_s=60)
    cache_dir = tmp_path / "canonical"
    build_or_load_canonical_context(config, (point,), DatasetSplit.TEST, cache_dir, trusted_root=tmp_path)
    with pytest.raises(TypeError, match="trusted_root"):
        canonical_context_module.load_canonical_context(cache_dir)
    with pytest.raises(ValueError, match="trusted root"):
        canonical_context_module.load_canonical_context(cache_dir, trusted_root=tmp_path / "other")


def test_canonical_cold_build_is_serialized_across_threads(tmp_path, monkeypatch) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    point = replace(_point(seed=1, pickup=2, dropoff=1, ev=2), window_start_s=0, window_end_s=60)
    cache_dir = tmp_path / "canonical"
    import env.Preparation as preparation

    original = preparation._synthetic_pool
    calls = 0

    def counted(**kwargs):
        nonlocal calls
        calls += 1
        import time
        time.sleep(0.03)
        return original(**kwargs)

    monkeypatch.setattr(preparation, "_synthetic_pool", counted)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(
                build_or_load_canonical_context,
                config,
                (point,),
                DatasetSplit.TEST,
                cache_dir,
                False,
                trusted_root=tmp_path,
            )
            for _ in range(2)
        ]
        contexts = [future.result() for future in futures]
    assert calls == len(config.platform_ids)
    assert contexts[0].fingerprint == contexts[1].fingerprint


def test_canonical_cache_publish_restore_error_keeps_uuid_backup(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "old").write_text("old", encoding="utf-8")
    temporary_dir = tmp_path / "temporary"
    temporary_dir.mkdir()
    (temporary_dir / "new").write_text("new", encoding="utf-8")
    real_replace = canonical_context_module.os.replace
    calls = 0

    def replace_with_restore_failure(source, destination):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("publish failure")
        if calls == 3:
            raise OSError("restore failure")
        return real_replace(source, destination)

    monkeypatch.setattr(canonical_context_module.os, "replace", replace_with_restore_failure)
    with pytest.raises(RuntimeError, match="publish failure.*restore failure"):
        canonical_context_module._replace_cache_directory(temporary_dir, cache_dir)
    backups = tuple(tmp_path.glob(".cache.old-*"))
    assert len(backups) == 1
    assert (backups[0] / "old").read_text(encoding="utf-8") == "old"


@pytest.mark.parametrize(
    ("preset", "expected_deadline_s"),
    (("small", 720),),
)
def test_canonical_prepare_materializes_integer_time_and_fixed_deadline(
    tmp_path,
    preset: str,
    expected_deadline_s: int,
) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    config = replace(
        config,
        dataset=replace(
            config.dataset,
            dropoff_count_per_platform=1,
            dropoff_counts_per_platform=(1, 1),
        ),
    )
    point = replace(
        _point(seed=1, pickup=2, dropoff=1, ev=2),
        preset=preset,
        window_start_s=0,
        window_end_s=60,
    )
    cache_dir = tmp_path / "canonical"
    context = build_or_load_canonical_context(
        config,
        (point,),
        DatasetSplit.TEST,
        cache_dir,
        trusted_root=tmp_path,
    )
    prepared = Environment.prepare_environment_split(
        config,
        DatasetSplit.TEST,
        canonical_context=context,
        canonical_context_root=tmp_path,
    )

    assert context.manifest.time_mapping["pickup_deadline_s"] == float(
        expected_deadline_s
    )
    for dataset in prepared.task_partition.datasets.values():
        for parcel in (*dataset.pickup_parcels, *dataset.dropoff_parcels):
            assert type(parcel.arrival_time_s) is int
            assert 0 <= parcel.arrival_time_s < 60
            if parcel.parcel_type is ParcelType.PICKUP:
                assert (
                    parcel.deadline_s - parcel.arrival_time_s
                    == expected_deadline_s
                )
    source_selections = {
        selection.platform_id: selection.source_ids
        for selection in prepared.task_partition.manifest.source_selections
    }
    assert source_selections == {
        "P1": ("synthetic-test-p1",),
        "P2": ("synthetic-test-p2",),
    }


def test_canonical_build_closes_road_network_after_post_partition_interrupt(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    point = replace(
        _point(seed=1, pickup=2, dropoff=1, ev=2),
        window_start_s=0,
        window_end_s=60,
    )
    from env.utils.RoadNetwork import RoadNetwork

    closed: list[RoadNetwork] = []
    original_close = RoadNetwork.close

    def tracked_close(network: RoadNetwork) -> None:
        closed.append(network)
        original_close(network)

    def interrupting_generate(*_args, **_kwargs):
        raise KeyboardInterrupt("interrupt after partition")

    monkeypatch.setattr(RoadNetwork, "close", tracked_close)
    monkeypatch.setattr(
        "env.Environment._generate_initial_vehicles",
        interrupting_generate,
    )
    with pytest.raises(KeyboardInterrupt, match="after partition"):
        build_or_load_canonical_context(
            config,
            (point,),
            DatasetSplit.TEST,
            tmp_path / "canonical",
            trusted_root=tmp_path,
        )

    assert len(closed) == 1


def test_prepared_point_does_not_retain_maximum_context(tmp_path) -> None:
    from experiments.environment_runner import PreparedExperimentPoint

    config = synthetic_experiment_config(output_root=tmp_path / "run")
    prepared = Environment.prepare_environment_split(config, DatasetSplit.TEST)
    point = PreparedExperimentPoint(config=config, prepared=prepared)
    assert not hasattr(point, "context")


def test_prepared_point_release_closes_owned_road_network(tmp_path) -> None:
    from experiments.environment_runner import PreparedExperimentPoint

    config = synthetic_experiment_config(output_root=tmp_path / "run")
    prepared = Environment.prepare_environment_split(config, DatasetSplit.TEST)
    point = PreparedExperimentPoint(config=config, prepared=prepared)
    point.release()
    point.release()
    with pytest.raises(RuntimeError, match="closed"):
        _ = prepared.road_network.node_ids


def test_formal_canonical_context_rejects_non_10_by_10_grid(tmp_path) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    config = replace(
        config,
        stations=replace(config.stations, station_grid_parts=4),
    )
    point = ExperimentPointSpec(
        preset="formal_cd",
        axis_name="platform_num",
        axis_value=2,
        seed=1,
        ev_num=2,
        platform_num=2,
        capacity=20,
        serving_range_km=1.0,
        window_start_s=8 * 60 * 60,
        window_end_s=9 * 60 * 60,
        workload_policy="window_all",
    )
    with pytest.raises(ValueError, match="station_grid_parts=11"):
        build_or_load_canonical_context(
            config,
            (point,),
            DatasetSplit.TEST,
            tmp_path / "canonical",
            trusted_root=tmp_path,
        )


def test_tiny_chengdu_canonical_materialize_uses_real_sources_and_road(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import env.utils.GraphUtils as graph_utils

    station_thresholds: list[float | None] = []
    original_build_grid = graph_utils.build_legacy_station_grid

    def record_grid_threshold(**kwargs):
        station_thresholds.append(kwargs["max_station_map_distance_m"])
        return original_build_grid(**kwargs)

    monkeypatch.setattr(
        graph_utils,
        "build_legacy_station_grid",
        record_grid_threshold,
    )
    graph_path = tmp_path / "tiny.osm"
    graph_path.write_text(
        """<osm>
  <node id="n1" lon="104.000" lat="30.000" />
  <node id="n2" lon="104.010" lat="30.000" />
  <node id="n3" lon="104.010" lat="30.010" />
  <node id="n4" lon="104.000" lat="30.010" />
  <way id="w1"><nd ref="n1" /><nd ref="n2" /><nd ref="n3" />
    <tag k="highway" v="residential" /></way>
  <way id="w2"><nd ref="n3" /><nd ref="n4" /><nd ref="n1" />
    <tag k="highway" v="residential" /></way>
</osm>
""",
        encoding="utf-8",
    )
    for platform_id in ("P1", "P2"):
        source = tmp_path / f"test-{platform_id}.csv"
        pickup_lng = "104.004" if platform_id == "P1" else "104.006"
        pickup_lat = "30.004" if platform_id == "P1" else "30.006"
        source.write_text(
            "\n".join(
                (
                    f"{platform_id}-pickup,1700000000,1700000000,"
                    f"{pickup_lng},{pickup_lat},104.005,30.005,0,10.0,2",
                    f"{platform_id}-dropoff,1700000001,1700000001,"
                    f"{pickup_lng},{pickup_lat},104.005,30.005,1,0.0,2",
                    f"{platform_id}-padding,1700000002,1700000002,"
                    "104.008,30.008,104.008,30.008,0,10.0,2",
                )
            ),
            encoding="utf-8",
        )

    base = synthetic_experiment_config(output_root=tmp_path / "run")
    source_mapping = tuple(
        PlatformSourceFiles(
            platform_id=platform_id,
            train_source_files=(f"train-{platform_id}",),
            validation_source_files=(f"validation-{platform_id}",),
            test_source_files=(f"test-{platform_id}.csv",),
        )
        for platform_id in ("P1", "P2")
    )
    config = replace(
        base,
        paths=replace(
            base.paths,
            dataset_root=tmp_path,
            graph_path=graph_path,
        ),
        regions=replace(base.regions, region_count=100),
        stations=replace(
            base.stations,
            station_grid_parts=11,
            station_bounds_inset_ratio=0.0,
            station_count=100,
        ),
        privacy=replace(base.privacy, location_landmark_count=100),
        dataset=replace(
            base.dataset,
            name="tiny-chengdu",
            adapter="chengdu",
            schema_name="didi_chengdu_parcel_v2",
            train_source_files=("train-P1", "train-P2"),
            validation_source_files=("validation-P1", "validation-P2"),
            test_source_files=("test-P1.csv", "test-P2.csv"),
            platform_source_files=source_mapping,
            max_source_records=100,
            pickup_count_per_platform=1,
            dropoff_count_per_platform=1,
            pickup_counts_per_platform=(1, 1),
            dropoff_counts_per_platform=(1, 1),
            arrival_window_start_s=0,
            arrival_window_end_s=60,
        ),
        simulation=replace(
            base.simulation,
            platform_num=2,
            start_time_s=0,
            end_time_s=2_000,
        ),
        ev=replace(base.ev, vehicles_per_platform=1),
        federated=replace(
            base.federated,
            participant_platform_ids=("P1", "P2"),
        ),
    )
    config.validate()
    point = ExperimentPoint(
        preset="small",
        axis_name="parcel_num",
        axis_value=100,
        seed=1,
        parcel_num=2,
        ev_num=2,
        platform_num=2,
        capacity=10,
        serving_range_km=1.0,
        window_start_s=0,
        window_end_s=60,
        pickup_counts_by_platform={"P1": 1, "P2": 1},
        dropoff_counts_by_platform={"P1": 1, "P2": 1},
        ev_counts_by_platform={"P1": 1, "P2": 1},
    )
    cache_dir = tmp_path / "canonical"
    road_artifact_dir = tmp_path / "road-artifact"
    context = build_or_load_canonical_context(
        config,
        (point,),
        DatasetSplit.TEST,
        cache_dir,
        road_artifact_dir=road_artifact_dir,
        trusted_root=tmp_path,
    )
    prepared = Environment.prepare_environment_split(
        config,
        DatasetSplit.TEST,
        road_artifact_dir=road_artifact_dir,
        canonical_context_path=cache_dir,
        canonical_context_root=tmp_path,
    )

    assert context.manifest.source_ids_by_platform == {
        "P1": ("test-P1.csv",),
        "P2": ("test-P2.csv",),
    }
    assert len(prepared.task_partition.manifest.entries) == 4
    assert all(
        type(parcel.arrival_time_s) is int
        for dataset in prepared.task_partition.datasets.values()
        for parcel in (*dataset.pickup_parcels, *dataset.dropoff_parcels)
    )
    assert all(
        parcel.deadline_s - parcel.arrival_time_s == 720
        for dataset in prepared.task_partition.datasets.values()
        for parcel in dataset.pickup_parcels
    )
    assert station_thresholds == [1000.0]


def test_formal_window_location_audit_separates_region_and_map_rejections() -> None:
    class RegionStub:
        has_point_bounds = True

        @staticmethod
        def region_id_for_point(point: GeoPoint) -> str | None:
            return "R1" if point.longitude_deg < 104.4 else None

    class RoadStub:
        @staticmethod
        def nearest_node_ids_within(points, *, max_distance_m):
            return [
                "node-1" if point.longitude_deg < 104.2 else None
                for point in points
            ]

    station = SimpleNamespace(station_id="S1")
    orders = (
        _order("P1", 1, ParcelType.PICKUP),
        replace(
            _order("P1", 2, ParcelType.PICKUP),
            pickup_location=GeoPoint(longitude_deg=105.0, latitude_deg=30.0),
        ),
        replace(
            _order("P1", 3, ParcelType.PICKUP),
            pickup_location=GeoPoint(longitude_deg=104.3, latitude_deg=30.0),
        ),
    )
    scan = FormalWindowOrderScan(
        source_ids_by_group={
            group: (f"source-{group}",)
            for group in ("P1", "P2", "P3", "P4")
        },
        orders_by_group={
            "P1": orders,
            "P2": (),
            "P3": (),
            "P4": (),
        },
        raw_in_window={"P1": 4, "P2": 0, "P3": 0, "P4": 0},
        duplicate={"P1": 1, "P2": 0, "P3": 0, "P4": 0},
        raw_in_window_by_group_type={
            group: {
                "pickup": 4 if group == "P1" else 0,
                "dropoff": 0,
            }
            for group in ("P1", "P2", "P3", "P4")
        },
        duplicate_by_group_type={
            group: {
                "pickup": 1 if group == "P1" else 0,
                "dropoff": 0,
            }
            for group in ("P1", "P2", "P3", "P4")
        },
    )

    _, audits, _ = build_formal_window_partition_manifest(
        scan=scan,
        platform_ids=("P1", "P2", "P3", "P4"),
        source_ids_by_platform={
            f"P{index}": (f"source-P{index}",)
            for index in range(1, 5)
        },
        road_network=RoadStub(),
        region_index=RegionStub(),
        station_index=SimpleNamespace(
            station_for_region=lambda _region_id: station,
        ),
        dataset_config=replace(
            synthetic_experiment_config().dataset,
            arrival_window_start_s=0,
            arrival_window_end_s=10_000,
        ),
        master_seed=1,
    )
    audit = audits["P1"]["pickup"]

    assert audit == {
        "raw_in_window": 4,
        "duplicate": 1,
        "outside_service_region": 1,
        "unmappable": 1,
        "accepted": 1,
    }


def _formal_context_for_selection() -> CanonicalAxisContext:
    platforms = tuple(f"P{index}" for index in range(1, 17))
    source_ids_by_platform = {
        platform: (f"source-P{(int(platform[1:]) - 1) % 4 + 1}",)
        for platform in platforms
    }
    manifest_values = {
        "preset": "formal_cd",
        "axis_name": "platform_num",
        "dataset_split": "test",
        "canonical_seed": derive_axis_seed(17, "formal_cd", "platform_num"),
        "road_fingerprint": "road-fingerprint",
        "region_station_fingerprint": "region-station-fingerprint",
        "source_ids": tuple(f"source-P{index}" for index in range(1, 5)),
        "source_ids_by_platform": source_ids_by_platform,
        "pickup_counts_by_platform": {platform: 1 for platform in platforms},
        "dropoff_counts_by_platform": {platform: 1 for platform in platforms},
        "ev_counts_by_platform": {platform: 1 for platform in platforms},
        "time_mapping": {
            "window_start_s": 13 * 60 * 60,
            "window_end_s": 14 * 60 * 60,
            "source_day_s": 86_400.0,
            "pickup_deadline_s": 720.0,
            "arrival_mapping": "identity",
        },
        "workload_policy": "window_all",
    }
    manifest = CanonicalContextManifest(
        fingerprint=canonical_manifest_fingerprint(**manifest_values),
        **manifest_values,
    )
    orders = {}
    vehicles = {}
    for index, platform in enumerate(platforms, start=1):
        group = f"P{(index - 1) % 4 + 1}"
        values = []
        for parcel_type in (ParcelType.PICKUP, ParcelType.DROPOFF):
            order = _order(group, index, parcel_type)
            identifier = f"{platform}-{parcel_type.value}"
            values.append(
                replace(
                    order,
                    canonical_order_id=identifier,
                    semantic_order_id=identifier,
                    raw_order_id=identifier,
                )
            )
        orders[platform] = tuple(values)
        vehicles[platform] = (_vehicle(platform, 1),)
    return CanonicalAxisContext(
        manifest=manifest,
        orders_by_platform=orders,
        vehicles_by_platform=vehicles,
        regions=(Region(region_id="R1", node_ids=frozenset({"node-1"})),),
        stations=(
            Station(
                station_id="S1",
                region_id="R1",
                road_node_id="node-1",
                location=GeoPoint(longitude_deg=104.0, latitude_deg=30.0),
            ),
        ),
    )


@pytest.mark.parametrize("platform_num", (2, 4, 8, 12, 16))
def test_formal_selection_reassigns_union_and_resolves_counts(
    platform_num: int,
) -> None:
    context = _formal_context_for_selection()
    spec = ExperimentPointSpec(
        preset="formal_cd",
        axis_name="platform_num",
        axis_value=platform_num,
        seed=derive_point_seed(
            17,
            preset="formal_cd",
            axis_name="platform_num",
            axis_value=platform_num,
        ),
        ev_num=1,
        platform_num=platform_num,
        capacity=20,
        serving_range_km=1.0,
        window_start_s=13 * 60 * 60,
        window_end_s=14 * 60 * 60,
        workload_policy="window_all",
    )
    all_ids = {
        order.canonical_order_id
        for orders in context.orders_by_platform.values()
        for order in orders
    }
    selection = derive_point_selection(context, spec)
    selected_ids = set(selection.canonical_order_ids)
    assert selected_ids == all_ids
    assert len(selection.canonical_order_ids) == len(selected_ids)
    assert derive_point_selection(
        context,
        replace(spec, seed=spec.seed + 1),
    ) == selection
    assert tuple(selection.vehicles_by_platform) == tuple(
        f"P{index}" for index in range(1, platform_num + 1)
    )

    resolved = resolve_point_from_context(context, spec)
    assert resolved.parcel_num == sum(
        len(values) for values in selection.pickup_orders_by_platform.values()
    )
    assert resolved.pickup_total == resolved.parcel_num
    assert resolved.ev_total == platform_num
    assert dict(resolved.ev_counts_by_platform) == {
        f"P{index}": 1 for index in range(1, platform_num + 1)
    }
    assert derive_point_selection(context, resolved) == selection
