from __future__ import annotations

from dataclasses import replace
from math import isfinite, nextafter

import pytest

from config import DatasetSplit, synthetic_experiment_config
from env.Domain import (
    GeoPoint,
    ParcelType,
    Station,
    VehicleSnapshot,
    VehicleStatus,
)
from env.utils.GraphUtils import Region
from env.utils.TaskUtils import CanonicalOrder
from experiments.canonical_context import (
    CanonicalAxisContext,
    CanonicalContextManifest,
    canonical_manifest_fingerprint,
    compress_seconds_of_day,
    derive_axis_seed,
    derive_point_selection,
    build_or_load_canonical_context,
    pickup_deadline_s,
)
from experiments.specs import ExperimentPoint, derive_point_seed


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


def test_unknown_preset_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown experiment preset"):
        derive_axis_seed(17, "not-a-preset", "parcel_num")


def test_canonical_cache_hit_force_and_corruption_rebuild(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    point = _point(seed=1, pickup=2, dropoff=1, ev=2)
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
    )
    assert calls > 0

    calls = 0
    second = build_or_load_canonical_context(
        config,
        (point,),
        DatasetSplit.TEST,
        cache_dir,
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
    )
    assert calls > 0
    assert recovered.fingerprint == first.fingerprint
