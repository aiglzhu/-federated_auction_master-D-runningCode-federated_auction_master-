from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace
from hashlib import sha256
import json
from pathlib import Path

import pytest

from config import (
    AuctionConfig,
    DatasetConfig,
    DDQNConfig,
    EVConfig,
    ExperimentConfig,
    FederatedConfig,
    FLTAMode,
    GraphConfig,
    GreedyConfig,
    ParcelConfig,
    PathConfig,
    PrivacyConfig,
    ProgressConfig,
    RegionConfig,
    RewardConfig,
    RoutingConfig,
    SeedDomain,
    SimulationConfig,
    StationConfig,
    TrainingConfig,
    smoke_experiment_config,
)


def test_default_config_is_valid_frozen_and_complete() -> None:
    config = ExperimentConfig()

    config.validate()

    assert config.platform_ids == ("P1", "P2", "P3", "P4")
    assert config.flta_mode is FLTAMode.PRIVATE_DP_FL_MASKED
    assert config.federated.participant_platform_ids == config.platform_ids
    assert config.parcel.pickup_deadline_policy == "fixed"
    assert config.parcel.pickup_deadline_min_s == 900
    assert config.parcel.pickup_deadline_max_s == 900
    assert config.regions.generation_method == "precomputed"
    assert config.stations.generation_method == "precomputed_region_centers"
    assert config.dataset.schema_name == "didi_chengdu_order_v1"
    assert config.dataset.source_crs == "GCJ-02"
    assert config.dataset.graph_crs == "EPSG:4326"
    assert config.dataset.coordinate_transform == "gcj02_to_wgs84"
    assert config.dataset.sparse_sampling_concentration > 0
    assert config.paths.training_log_path.name == "training.jsonl"
    assert config.paths.tensorboard_log_dir.name == "tensorboard"
    assert config.training.tensorboard_enabled is False
    assert config.training.tensorboard_flush_secs == 10
    assert SeedDomain.DATASET_DEADLINE.value == "dataset-deadline"
    assert (
        config.simulation.end_time_s
        >= config.dataset.pickup_window_start_s
        + config.dataset.pickup_window_duration_s
        + config.parcel.pickup_deadline_max_s
    )
    with pytest.raises(FrozenInstanceError):
        config.master_seed = 1  # type: ignore[misc]

    assert "dropoff_deadline_s" not in {item.name for item in fields(ParcelConfig)}
    assert not hasattr(config.privacy, "max_travel_speed_km_per_s")


def test_smoke_profile_is_bounded_and_keeps_four_platforms(
    tmp_path: Path,
) -> None:
    config = smoke_experiment_config(output_root=tmp_path / "smoke")

    assert config.platform_ids == ("P1", "P2", "P3", "P4")
    assert config.dataset.source_glob == "order_20161118"
    assert config.dataset.pickup_count_per_platform == 12
    assert config.dataset.dropoff_count_per_platform == 12
    assert config.ev.vehicles_per_platform == 5
    assert config.training.total_episodes == 2
    assert config.federated.round_interval_episodes == 2
    assert config.ddqn.epsilon_start == 1.0
    assert config.ddqn.epsilon_end == 1.0
    assert config.paths.output_root == (tmp_path / "smoke").resolve()
    assert config.paths.tensorboard_log_dir == (
        tmp_path / "smoke" / "tensorboard"
    ).resolve()


@pytest.mark.parametrize(
    "invalid_config",
    (
        replace(
            ExperimentConfig(),
            graph=GraphConfig(shortest_path_source_cache_size=0),
        ),
        replace(ExperimentConfig(), regions=RegionConfig(region_count=0)),
        replace(ExperimentConfig(), stations=StationConfig(station_count=0)),
        replace(ExperimentConfig(), dataset=DatasetConfig(pickup_count_per_platform=-1)),
        replace(
            ExperimentConfig(),
            dataset=DatasetConfig(active_regions_per_platform=51),
        ),
        replace(
            ExperimentConfig(),
            dataset=DatasetConfig(
                pickup_count_per_platform=20_000,
                dropoff_count_per_platform=20_000,
                max_source_records=100_000,
            ),
        ),
        replace(
            ExperimentConfig(),
            parcel=ParcelConfig(
                pickup_deadline_policy="fixed",
                pickup_deadline_min_s=600,
                pickup_deadline_max_s=900,
            ),
        ),
        replace(ExperimentConfig(), ev=EVConfig(vehicle_capacity=0)),
        replace(ExperimentConfig(), ev=EVConfig(dropoff_load_target=21)),
        replace(ExperimentConfig(), routing=RoutingConfig(candidate_ev_limit=0)),
        replace(
            ExperimentConfig(),
            greedy=GreedyConfig(
                min_local_net_utility_amount=float("nan")
            ),
        ),
        replace(
            ExperimentConfig(),
            greedy=GreedyConfig(
                release_deadline_slack_threshold_s=-1
            ),
        ),
        replace(ExperimentConfig(), simulation=SimulationConfig(platform_num=1)),
        replace(
            ExperimentConfig(),
            simulation=SimulationConfig(start_time_s=100, end_time_s=100),
        ),
        replace(
            ExperimentConfig(),
            reward=RewardConfig(local_conflict_penalty_amount=1.0),
        ),
        replace(
            ExperimentConfig(),
            auction=AuctionConfig(revenue_sharing_ratio=1.1),
        ),
        replace(
            ExperimentConfig(),
            auction=AuctionConfig(
                potential_quality_weight=0.8,
                historical_quality_weight=0.8,
            ),
        ),
        replace(ExperimentConfig(), privacy=PrivacyConfig(epsilon_a=0.0)),
        replace(
            ExperimentConfig(),
            privacy=PrivacyConfig(potential_component_sensitivity=0.5),
        ),
        replace(
            ExperimentConfig(),
            privacy=PrivacyConfig(location_landmark_count=8),
        ),
        replace(ExperimentConfig(), ddqn=DDQNConfig(gamma=1.1)),
        replace(ExperimentConfig(), ddqn=DDQNConfig(gamma=1.0)),
        replace(
            ExperimentConfig(),
            ddqn=DDQNConfig(batch_size=256, replay_capacity=128),
        ),
        replace(
            ExperimentConfig(),
            ddqn=replace(
                ExperimentConfig().ddqn,
                release_history_window_size=0,
            ),
        ),
        replace(
            ExperimentConfig(),
            graph=GraphConfig(  # type: ignore[arg-type]
                shortest_path_source_cache_size=float("nan")
            ),
        ),
        replace(
            ExperimentConfig(),
            federated=FederatedConfig(
                participant_platform_ids=("P1", "P2", "P3"),
            ),
        ),
        replace(
            ExperimentConfig(),
            federated=replace(
                ExperimentConfig().federated,
                authorized_time_bucket_size_s=0,
            ),
        ),
        replace(ExperimentConfig(), training=TrainingConfig(total_episodes=0)),
        replace(ExperimentConfig(), progress=ProgressConfig(min_interval_s=-0.1)),
    ),
)
def test_invalid_config_boundaries_are_rejected(
    invalid_config: ExperimentConfig,
) -> None:
    with pytest.raises(ValueError):
        invalid_config.validate()


def test_sparse_sampling_concentration_is_positive_not_a_probability() -> None:
    config = replace(
        ExperimentConfig(),
        dataset=DatasetConfig(sparse_sampling_concentration=2.0),
    )

    config.validate()


def test_tensorboard_config_requires_boolean_enable() -> None:
    default = ExperimentConfig()
    assert hasattr(default.training, "tensorboard_enabled")
    assert hasattr(default.training, "tensorboard_flush_secs")

    with pytest.raises(ValueError, match="tensorboard_enabled"):
        replace(
            default,
            training=replace(
                default.training,
                tensorboard_enabled=1,
            ),
        ).validate()


@pytest.mark.parametrize("invalid_flush_secs", (0, 1.5, True))
def test_tensorboard_config_requires_positive_integer_flush(
    invalid_flush_secs: object,
) -> None:
    default = ExperimentConfig()

    with pytest.raises(ValueError, match="tensorboard_flush_secs"):
        replace(
            default,
            training=replace(
                default.training,
                tensorboard_flush_secs=invalid_flush_secs,
            ),
        ).validate()


def test_missing_input_paths_are_rejected(tmp_path: Path) -> None:
    config = replace(
        ExperimentConfig(),
        paths=PathConfig(
            dataset_root=tmp_path / "missing-dataset",
            graph_path=tmp_path / "missing.graphml",
            output_root=tmp_path / "output",
            checkpoint_dir=tmp_path / "output" / "checkpoints",
            manifest_dir=tmp_path / "output" / "manifests",
        ),
    )

    with pytest.raises(FileNotFoundError):
        config.validate()


def test_output_directories_are_created_explicitly(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    dataset_root.mkdir()
    graph_path = tmp_path / "graph.graphml"
    graph_path.touch()
    config = replace(
        ExperimentConfig(),
        paths=PathConfig(
            dataset_root=dataset_root,
            graph_path=graph_path,
            output_root=tmp_path / "output",
            checkpoint_dir=tmp_path / "output" / "checkpoints",
            manifest_dir=tmp_path / "output" / "manifests",
        ),
    )

    config.validate()
    created = config.prepare_output_directories()

    assert created == (
        tmp_path / "output",
        tmp_path / "output" / "checkpoints",
        tmp_path / "output" / "manifests",
    )
    assert all(path.is_dir() for path in created)


def test_seed_derivation_is_stable_and_domain_separated() -> None:
    config = ExperimentConfig(master_seed=20260727)
    repeated = ExperimentConfig(master_seed=20260727)
    seeds = {
        (domain, platform_id): config.derive_seed(domain, platform_id)
        for domain in SeedDomain
        for platform_id in (None, *config.platform_ids)
    }

    assert seeds == {
        key: repeated.derive_seed(*key)
        for key in reversed(tuple(seeds))
    }
    assert len(set(seeds.values())) == len(seeds)
    assert all(0 <= seed < 2**63 for seed in seeds.values())
    assert (
        config.derive_seed(SeedDomain.DDQN_REPLAY, "P1", stream_index=0)
        != config.derive_seed(SeedDomain.DDQN_REPLAY, "P1", stream_index=1)
    )


def test_snapshot_round_trip_preserves_types_and_excludes_secrets() -> None:
    config = ExperimentConfig()

    snapshot = config.to_snapshot_dict()
    restored = ExperimentConfig.from_snapshot_dict(snapshot)
    serialized = json.dumps(snapshot, sort_keys=True)

    assert restored == config
    assert restored.greedy == config.greedy
    assert snapshot["schema_version"] == 8
    assert restored.flta_mode is FLTAMode.PRIVATE_DP_FL_MASKED
    assert isinstance(restored.paths.dataset_root, Path)
    assert isinstance(restored.paths.training_log_path, Path)
    assert isinstance(restored.paths.tensorboard_log_dir, Path)
    assert isinstance(restored.ddqn.hidden_dims, tuple)
    assert isinstance(restored.federated.participant_platform_ids, tuple)
    assert ExperimentConfig.from_json(config.to_json()) == config
    assert restored.snapshot_fingerprint() == config.snapshot_fingerprint()
    assert len(config.snapshot_fingerprint()) == 64
    for forbidden in ("private_key", "shared_secret", "rng_key", "key_material"):
        assert forbidden not in serialized.lower()


def test_checkpoint_fingerprint_excludes_output_and_monitoring(
    tmp_path: Path,
) -> None:
    checkpoint_fingerprint = getattr(
        ExperimentConfig,
        "checkpoint_fingerprint",
        None,
    )
    compatible_fingerprints = getattr(
        ExperimentConfig,
        "checkpoint_compatible_fingerprints",
        None,
    )
    assert callable(checkpoint_fingerprint)
    assert callable(compatible_fingerprints)
    base = ExperimentConfig()
    output_root = tmp_path / "other-output"
    monitored = replace(
        base,
        paths=replace(
            base.paths,
            output_root=output_root,
            checkpoint_dir=output_root / "checkpoints",
            manifest_dir=output_root / "manifests",
            training_log_path=output_root / "logs/events.jsonl",
            tensorboard_log_dir=output_root / "tensorboard",
        ),
        training=replace(
            base.training,
            tensorboard_enabled=True,
            tensorboard_flush_secs=3,
        ),
        progress=replace(
            base.progress,
            enabled=False,
            min_interval_s=1.0,
        ),
    )

    assert base.snapshot_fingerprint() != (
        monitored.snapshot_fingerprint()
    )
    assert base.checkpoint_fingerprint() == (
        monitored.checkpoint_fingerprint()
    )
    assert base.checkpoint_fingerprint() != replace(
        base,
        ev=replace(base.ev, vehicle_capacity=19),
    ).checkpoint_fingerprint()
    assert base.checkpoint_fingerprint() in (
        base.checkpoint_compatible_fingerprints()
    )


def test_checkpoint_compatibility_includes_schema_seven_snapshot() -> None:
    compatible_fingerprints = getattr(
        ExperimentConfig,
        "checkpoint_compatible_fingerprints",
        None,
    )
    assert callable(compatible_fingerprints)
    config = ExperimentConfig()
    legacy_snapshot = config.to_snapshot_dict()
    legacy_snapshot["schema_version"] = 7
    legacy_snapshot["paths"].pop("tensorboard_log_dir")
    legacy_snapshot["training"].pop("tensorboard_enabled")
    legacy_snapshot["training"].pop("tensorboard_flush_secs")
    legacy_serialized = json.dumps(
        legacy_snapshot,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    legacy_fingerprint = sha256(
        legacy_serialized.encode("utf-8")
    ).hexdigest()

    assert legacy_fingerprint in (
        config.checkpoint_compatible_fingerprints()
    )


def test_checkpoint_compatibility_includes_prebehavioral_monitoring_toggle() -> None:
    base = ExperimentConfig()
    monitored = replace(
        base,
        training=replace(
            base.training,
            tensorboard_enabled=True,
        ),
    )

    assert base.snapshot_fingerprint() in (
        monitored.checkpoint_compatible_fingerprints()
    )


@pytest.mark.parametrize("invalid_schema_version", (4.0, True))
def test_snapshot_schema_version_requires_exact_integer(
    invalid_schema_version: object,
) -> None:
    snapshot = ExperimentConfig().to_snapshot_dict()
    snapshot["schema_version"] = invalid_schema_version

    with pytest.raises(ValueError, match="schema version"):
        ExperimentConfig.from_snapshot_dict(snapshot)


@pytest.mark.parametrize(
    "invalid_scale",
    (0, -1, 1.0, True),
)
def test_secure_quantization_scale_requires_positive_integer(
    invalid_scale: object,
) -> None:
    config = replace(
        ExperimentConfig(),
        federated=replace(
            ExperimentConfig().federated,
            secure_quantization_scale=invalid_scale,  # type: ignore[arg-type]
        ),
    )

    with pytest.raises(ValueError, match="quantization_scale"):
        config.validate()


@pytest.mark.parametrize("invalid_provider_name", ("", 1, object()))
def test_pairwise_provider_name_requires_nonempty_string(
    invalid_provider_name: object,
) -> None:
    config = replace(
        ExperimentConfig(),
        federated=replace(
            ExperimentConfig().federated,
            pairwise_mask_provider_name=invalid_provider_name,  # type: ignore[arg-type]
        ),
    )

    with pytest.raises(ValueError, match="provider name"):
        config.validate()


def test_default_input_paths_are_project_relative_and_complete() -> None:
    config = ExperimentConfig()

    assert config.paths.dataset_root.is_absolute()
    assert config.paths.graph_path.is_absolute()
    assert config.paths.region_nodes_path.is_file()
    assert config.paths.station_centers_path.is_file()


@pytest.mark.parametrize(
    ("mode", "federated_enabled", "secure_enabled"),
    (
        (FLTAMode.REGION_NON_DP_NO_FL, False, False),
        (FLTAMode.PRIVATE_DP_NO_FL, False, False),
        (FLTAMode.PRIVATE_DP_FL_CLEAR, True, False),
        (FLTAMode.PRIVATE_DP_FL_MASKED, True, True),
    ),
)
def test_flta_mode_is_a_closed_consistent_ablation(
    mode: FLTAMode,
    federated_enabled: bool,
    secure_enabled: bool,
) -> None:
    default = ExperimentConfig()
    config = replace(
        default,
        flta_mode=mode,
        federated=replace(
            default.federated,
            enabled=federated_enabled,
            secure_aggregation_enabled=secure_enabled,
        ),
    )

    config.validate()
    assert ExperimentConfig.from_json(config.to_json()) == config


def test_flta_mode_rejects_inconsistent_federation_flags() -> None:
    default = ExperimentConfig()

    with pytest.raises(ValueError, match="FLTA mode"):
        replace(
            default,
            flta_mode=FLTAMode.PRIVATE_DP_NO_FL,
        ).validate()
    with pytest.raises(ValueError, match="flta_mode"):
        replace(
            default,
            flta_mode="custom",  # type: ignore[arg-type]
        ).validate()
