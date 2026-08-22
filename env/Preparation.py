"""Explicit environment preparation adapters.

Adapters build immutable inputs only. They never own or advance the global
simulation clock.
"""

from __future__ import annotations
from dataclasses import asdict, replace

from collections.abc import Mapping
from contextlib import nullcontext
from hashlib import sha256
import json
import random
from typing import Protocol

import networkx as nx

from config import DatasetSplit, ExperimentConfig
from env.Domain import Station
from env.Environment import (
    PreparedEnvironment,
    PreparedEnvironmentSplits,
    PreparedSourceAudit,
    _fleet_seeds_for_split,
    _generate_initial_vehicles,
    _partition_seed_for_split,
)
from env.utils.GraphUtils import (
    Region,
    RegionIndex,
    RoadNetwork,
    StationIndex,
    build_legacy_station_grid,
    load_legacy_chengdu_road_graph,
)
from env.utils.TaskUtils import (
    CanonicalOrder,
    CanonicalOrderPool,
    TaskPartitioner,
    load_platform_order_splits,
    read_canonical_orders,
)


class EnvironmentPreparationAdapter(Protocol):
    name: str
    version: str

    def prepare(
        self,
        config: ExperimentConfig,
        *,
        stage_reporter: object | None,
    ) -> PreparedEnvironmentSplits: ...


class ChengduPreparationAdapter:
    name = "chengdu"
    version = "chengdu-v3"

    def prepare(
        self,
        config: ExperimentConfig,
        *,
        stage_reporter: object | None,
    ) -> PreparedEnvironmentSplits:
        with _stage(stage_reporter, "graph_load"):
            loaded = load_legacy_chengdu_road_graph(config.paths.graph_path)
            graph = loaded.graph
            graph_audit = asdict(loaded.audit)
            road_network = RoadNetwork(
                graph,
                source_cache_size=(
                    config.graph.shortest_path_source_cache_size
                ),
            )
        with _stage(stage_reporter, "region_build", graph_audit=graph_audit):
            reference_orders = read_canonical_orders(
                (
                    config.paths.dataset_root
                    / config.stations.reference_source_file,
                ),
                replace(
                    config.dataset,
                    arrival_window_start_s=0,
                    arrival_window_end_s=24 * 60 * 60,
                ),
            )
            reference_points = tuple(
                point
                for order in reference_orders
                for point in (order.pickup_location, order.dropoff_location)
            )
            region_index, station_index, grid_audit = (
                build_legacy_station_grid(
                    road_network=road_network,
                    reference_points=reference_points,
                    parts=config.stations.station_grid_parts,
                    inset_ratio=(
                        config.stations.station_bounds_inset_ratio
                    ),
                    max_station_map_distance_m=(
                        config.dataset.max_map_match_distance_m
                    ),
                )
            )
        with _stage(stage_reporter, "station_build", grid_audit=asdict(grid_audit)):
            _validate_index_sizes(
                config,
                region_index,
                station_index,
            )
        with _stage(stage_reporter, "dataset_parse"):
            _validate_chengdu_parcel_metadata(config)
            pools = load_platform_order_splits(
                config.paths.dataset_root,
                config.dataset,
                platform_ids=config.platform_ids,
                region_index=region_index,
                master_seed=config.master_seed,
            )
        return _prepare_pools(
            config=config,
            road_network=road_network,
            region_index=region_index,
            station_index=station_index,
            pools=pools,
            adapter=self,
            stage_reporter=stage_reporter,
        )


def _validate_chengdu_parcel_metadata(config: ExperimentConfig) -> None:
    if config.dataset.schema_name != "didi_chengdu_parcel_v2":
        return
    metadata_path = config.paths.dataset_root / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Chengdu parcel-v2 metadata is missing: {metadata_path}"
        )
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("Chengdu parcel-v2 metadata is invalid") from error
    if (
        metadata.get("schema_name") != "didi_chengdu_parcel_v2"
        or metadata.get("schema_version") != 1
        or metadata.get("fare_rule")
        != {
            "pickup_cents_min": 1000,
            "pickup_cents_max": 1500,
            "dropoff_cents": 0,
        }
        or metadata.get("capacity_rule") != {"minimum": 2, "maximum": 10}
    ):
        raise ValueError("Chengdu parcel-v2 metadata contract does not match")
    configured_sources = {
        source_file
        for split in DatasetSplit
        for source_file in config.dataset.source_files_for(split)
    }
    metadata_sources = {
        item.get("source_file")
        for item in metadata.get("sources", ())
        if isinstance(item, dict)
    }
    if not configured_sources.issubset(metadata_sources):
        raise ValueError("Chengdu parcel-v2 metadata omits configured sources")


class SyntheticPreparationAdapter:
    name = "synthetic"
    version = "synthetic-v1"

    def prepare(
        self,
        config: ExperimentConfig,
        *,
        stage_reporter: object | None,
    ) -> PreparedEnvironmentSplits:
        with _stage(stage_reporter, "graph_load"):
            road_network = _synthetic_road_network(config)
        with _stage(stage_reporter, "region_build"):
            region_index = RegionIndex(
                regions=(
                    Region(
                        region_id=f"R{index + 1}",
                        node_ids=frozenset((f"n{index}",)),
                    )
                    for index in range(config.regions.region_count)
                ),
                graph_node_ids=road_network.node_ids,
            )
        with _stage(stage_reporter, "station_build"):
            station_index = StationIndex(
                stations=(
                    Station(
                        station_id=f"S{index + 1}",
                        region_id=f"R{index + 1}",
                        road_node_id=f"n{index}",
                        location=road_network.location(f"n{index}"),
                    )
                    for index in range(config.regions.region_count)
                ),
                road_network=road_network,
            )
            _validate_index_sizes(
                config,
                region_index,
                station_index,
            )
        with _stage(stage_reporter, "dataset_parse"):
            pools = {
                split: {
                    platform_id: _synthetic_pool(
                        config=config,
                        split=split,
                        platform_id=platform_id,
                        road_network=road_network,
                    )
                    for platform_id in config.platform_ids
                }
                for split in DatasetSplit
            }
        return _prepare_pools(
            config=config,
            road_network=road_network,
            region_index=region_index,
            station_index=station_index,
            pools=pools,
            adapter=self,
            stage_reporter=stage_reporter,
        )


def preparation_adapter(
    name: str,
) -> EnvironmentPreparationAdapter:
    adapters: Mapping[str, EnvironmentPreparationAdapter] = {
        "chengdu": ChengduPreparationAdapter(),
        "synthetic": SyntheticPreparationAdapter(),
    }
    try:
        return adapters[name]
    except KeyError as error:
        raise ValueError(
            f"unknown environment preparation adapter: {name}"
        ) from error


def prepare_environment_splits(
    config: ExperimentConfig,
    *,
    stage_reporter: object | None = None,
) -> PreparedEnvironmentSplits:
    config.validate()
    return preparation_adapter(config.dataset.adapter).prepare(
        config,
        stage_reporter=stage_reporter,
    )


def _prepare_pools(
    *,
    config: ExperimentConfig,
    road_network: RoadNetwork,
    region_index: RegionIndex,
    station_index: StationIndex,
    pools: Mapping[DatasetSplit, Mapping[str, CanonicalOrderPool]],
    adapter: EnvironmentPreparationAdapter,
    stage_reporter: object | None,
) -> PreparedEnvironmentSplits:
    with _stage(stage_reporter, "split_build"):
        if frozenset(pools) != frozenset(DatasetSplit):
            raise ValueError("adapter must build every data split")
    adapter_fingerprint = _adapter_input_fingerprint(
        config=config,
        adapter=adapter,
    )
    prepared: dict[DatasetSplit, PreparedEnvironment] = {}
    for split in DatasetSplit:
        platform_pools = dict(pools[split])
        if frozenset(platform_pools) != frozenset(config.platform_ids):
            raise ValueError("adapter platform pools must cover all platforms")
        if any(pool.role is not split for pool in platform_pools.values()):
            raise ValueError("adapter platform pool role differs from split")
        pool = _combine_platform_pools(
            split=split,
            pools_by_platform=platform_pools,
        )
        partition_seed = _partition_seed_for_split(config, split)
        with _stage(
            stage_reporter,
            "platform_partition",
            split=split.value,
        ):
            partition = TaskPartitioner(
                road_network=road_network,
                region_index=region_index,
                station_index=station_index,
                dataset_config=config.dataset,
                parcel_config=config.parcel,
                master_seed=partition_seed,
            ).partition_platform_pools(
                platform_pools,
                platform_ids=config.platform_ids,
            )
        fleet_seeds = _fleet_seeds_for_split(
            config=config,
            split=split,
        )
        with _stage(
            stage_reporter,
            "fleet_init",
            split=split.value,
        ):
            vehicles = _generate_initial_vehicles(
                config=config,
                station_index=station_index,
                region_task_counts_by_platform={
                    platform_id: dict(
                        dataset.region_task_counts
                    )
                    for platform_id, dataset
                    in partition.datasets.items()
                },
                fleet_seeds_by_platform=fleet_seeds,
            )
        prepared[split] = PreparedEnvironment(
            dataset_split=split,
            source_audit=PreparedSourceAudit.from_pool(pool),
            partition_seed=partition_seed,
            fleet_seeds_by_platform=fleet_seeds,
            road_network=road_network,
            region_index=region_index,
            station_index=station_index,
            task_partition=partition,
            initial_vehicles=vehicles,
            adapter_name=adapter.name,
            adapter_version=adapter.version,
            adapter_input_fingerprint=adapter_fingerprint,
        )
    return PreparedEnvironmentSplits(by_split=prepared)


def _synthetic_road_network(
    config: ExperimentConfig,
) -> RoadNetwork:
    graph = nx.MultiDiGraph()
    count = config.regions.region_count
    for index in range(count):
        graph.add_node(
            f"n{index}",
            x=104.0 + 0.001 * index,
            y=30.7,
        )
    for index in range(count):
        next_index = (index + 1) % count
        if next_index == index:
            graph.add_edge(
                f"n{index}",
                f"n{index}",
                length_m=1.0,
            )
        else:
            graph.add_edge(
                f"n{index}",
                f"n{next_index}",
                length_m=100.0,
            )
            graph.add_edge(
                f"n{next_index}",
                f"n{index}",
                length_m=100.0,
            )
    return RoadNetwork(
        graph,
        source_cache_size=config.graph.shortest_path_source_cache_size,
    )


def _synthetic_pool(
    *,
    config: ExperimentConfig,
    split: DatasetSplit,
    platform_id: str,
    road_network: RoadNetwork,
) -> CanonicalOrderPool:
    sources = config.dataset.source_files_for_platform(platform_id, split)
    pickup_quota, dropoff_quota = config.dataset.quota_for_platform(platform_id)
    required = (
        pickup_quota
        + dropoff_quota
    )
    per_kind = max(required, config.regions.region_count * 4)
    orders: list[CanonicalOrder] = []
    node_ids = road_network.node_ids
    platform_rng = random.Random(f"{split.value}:{platform_id}")
    node_order = list(range(len(node_ids)))
    platform_rng.shuffle(node_order)
    start_s = config.dataset.arrival_window_start_s
    duration_s = (
        config.dataset.arrival_window_end_s
        - config.dataset.arrival_window_start_s
    )
    for kind in ("pickup", "dropoff"):
        for index in range(per_kind):
            node_id = node_ids[node_order[index % len(node_order)]]
            other_id = node_ids[
                node_order[(index + 1) % len(node_order)]
            ]
            source_id = sources[index % len(sources)]
            order_id = f"{split.value}:{platform_id}:{kind}:{index:08d}"
            orders.append(
                CanonicalOrder(
                    canonical_order_id=order_id,
                    semantic_order_id=f"synthetic:{order_id}",
                    source_partition=source_id,
                    raw_order_id=order_id,
                    start_epoch_s=start_s,
                    arrival_time_s=(
                        start_s
                        + int(platform_rng.random() * duration_s)
                    ),
                    pickup_location=road_network.location(node_id),
                    dropoff_location=road_network.location(other_id),
                )
            )
    return CanonicalOrderPool(
        role=split,
        source_ids=sources,
        orders=tuple(orders),
    )


def _combine_platform_pools(
    *,
    split: DatasetSplit,
    pools_by_platform: Mapping[str, CanonicalOrderPool],
) -> CanonicalOrderPool:
    """Combine source audits only; order selection has already stayed local."""

    source_ids: list[str] = []
    seen_source_ids: set[str] = set()
    orders: list[CanonicalOrder] = []
    for platform_id in sorted(pools_by_platform):
        pool = pools_by_platform[platform_id]
        for source_id in pool.source_ids:
            if source_id not in seen_source_ids:
                seen_source_ids.add(source_id)
                source_ids.append(source_id)
        orders.extend(pool.orders)
    return CanonicalOrderPool(
        role=split,
        source_ids=tuple(source_ids),
        orders=tuple(orders),
    )


def _validate_index_sizes(
    config: ExperimentConfig,
    region_index: RegionIndex,
    station_index: StationIndex,
) -> None:
    if len(region_index.regions) != config.regions.region_count:
        raise ValueError(
            "loaded Region count differs from configuration"
        )
    if len(station_index.stations) != config.stations.station_count:
        raise ValueError(
            "loaded Station count differs from configuration"
        )


def _adapter_input_fingerprint(
    *,
    config: ExperimentConfig,
    adapter: EnvironmentPreparationAdapter,
) -> str:
    payload = {
        "adapter": adapter.name,
        "version": adapter.version,
        "config_fingerprint": config.snapshot_fingerprint(),
    }
    return sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _stage(
    reporter: object | None,
    stage_id: str,
    **details: object,
) -> object:
    if reporter is None:
        return nullcontext()
    stage = getattr(reporter, "stage", None)
    if not callable(stage):
        raise TypeError("stage reporter must implement stage()")
    return stage(stage_id, **details)
