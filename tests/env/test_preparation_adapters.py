from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from config import (
    ExperimentConfig,
    FLTAMode,
    PlatformEVConfig,
    PlatformSourceFiles,
)
from env.Environment import Environment


def _synthetic_config(tmp_path: Path) -> ExperimentConfig:
    base = ExperimentConfig()
    output = tmp_path / "output"
    config = replace(
        base,
        flta_mode=FLTAMode.REGION_NON_DP_NO_FL,
        paths=replace(
            base.paths,
            dataset_root=tmp_path / "unused-dataset",
            graph_path=tmp_path / "unused.graphml",
            region_nodes_path=tmp_path / "unused-regions.csv",
            station_centers_path=tmp_path / "unused-stations.csv",
            output_root=output,
            checkpoint_dir=output / "checkpoints",
            manifest_dir=output / "manifests",
            training_log_path=output / "logs" / "training.jsonl",
            tensorboard_log_dir=output / "tensorboard",
        ),
        regions=replace(base.regions, region_count=2),
        stations=replace(base.stations, station_count=2),
        dataset=replace(
            base.dataset,
            name="synthetic",
            adapter="synthetic",
            schema_name="synthetic_order_v1",
            train_source_files=("synthetic-train-p1", "synthetic-train-p2"),
            validation_source_files=(
                "synthetic-validation-p1",
                "synthetic-validation-p2",
            ),
            test_source_files=("synthetic-test-p1", "synthetic-test-p2"),
            platform_source_files=(
                PlatformSourceFiles(
                    platform_id="P1",
                    train_source_files=("synthetic-train-p1",),
                    validation_source_files=("synthetic-validation-p1",),
                    test_source_files=("synthetic-test-p1",),
                ),
                PlatformSourceFiles(
                    platform_id="P2",
                    train_source_files=("synthetic-train-p2",),
                    validation_source_files=("synthetic-validation-p2",),
                    test_source_files=("synthetic-test-p2",),
                ),
            ),
            pickup_count_per_platform=1,
            dropoff_count_per_platform=1,
            active_regions_per_platform=1,
            pickup_window_start_s=0,
            pickup_window_duration_s=60,
            dropoff_window_start_s=0,
            dropoff_window_duration_s=60,
        ),
        parcel=replace(
            base.parcel,
            pickup_deadline_min_s=30,
            pickup_deadline_max_s=30,
        ),
        ev=replace(
            base.ev,
            vehicles_per_platform=1,
            vehicle_capacity=2,
            dropoff_load_target=1,
            platform_overrides=(
                PlatformEVConfig(
                    platform_id="P2",
                    vehicles_per_platform=2,
                    speed_km_per_s=0.03,
                    vehicle_capacity=3,
                    service_radius_km=15.0,
                    dropoff_load_target=2,
                    initial_distribution="weighted_hotspot",
                    station_weights=(1.0, 0.0),
                ),
            ),
        ),
        routing=replace(base.routing, candidate_ev_limit=1),
        simulation=replace(
            base.simulation,
            platform_num=2,
            start_time_s=0,
            end_time_s=120,
            step_size_s=30,
        ),
        privacy=replace(base.privacy, location_landmark_count=2),
        federated=replace(
            base.federated,
            enabled=False,
            secure_aggregation_enabled=False,
            participant_platform_ids=("P1", "P2"),
        ),
        training=replace(
            base.training,
            total_episodes=1,
            max_steps_per_episode=4,
            checkpoint_interval_episodes=1,
            evaluation_interval_episodes=1,
        ),
        progress=replace(base.progress, enabled=False),
    )
    config.validate()
    return config


def test_synthetic_adapter_builds_all_isolated_splits_without_input_files(
    tmp_path: Path,
) -> None:
    config = _synthetic_config(tmp_path)

    prepared = Environment.prepare_split_bundle_from_config(config)

    assert {
        item.adapter_name for item in prepared.by_split.values()
    } == {"synthetic"}
    assert all(
        item.adapter_version == "synthetic-v1"
        and len(item.task_partition.datasets) == 2
        and all(item.initial_vehicles.values())
        for item in prepared.by_split.values()
    )
    assert len(
        {
            item.source_audit.pool_fingerprint
            for item in prepared.by_split.values()
        }
    ) == 3
    assert all(
        len(item.initial_vehicles["P1"]) == 1
        and len(item.initial_vehicles["P2"]) == 2
        and all(
            vehicle.max_capacity == 3
            and vehicle.current_road_node_id == "n0"
            for vehicle in item.initial_vehicles["P2"]
        )
        for item in prepared.by_split.values()
    )
