from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace
from hashlib import sha256
import json
from pathlib import Path

import pytest

import arguments
import config as config_module
from config import (
    AuctionConfig,
    ConfigOverride,
    ConfigSource,
    DatasetConfig,
    DatasetSplit,
    DDQNConfig,
    EconomicsConfig,
    EVConfig,
    ExperimentConfig,
    FederatedConfig,
    FLTAMode,
    GraphConfig,
    GreedyConfig,
    ParcelConfig,
    PathConfig,
    PlatformEVConfig,
    PlatformSourceFiles,
    PrivacyConfig,
    ProgressConfig,
    RandomMode,
    RegionConfig,
    ResolvedExperimentConfig,
    RewardConfig,
    RoutingConfig,
    SeedDomain,
    SimulationConfig,
    StationConfig,
    TrainingConfig,
    load_experiment_config,
    smoke_experiment_config,
    synthetic_experiment_config,
)


def test_default_config_is_valid_frozen_and_complete() -> None:
    config = ExperimentConfig()

    config.validate()

    assert config.platform_ids == ("P1", "P2", "P3", "P4")
    assert config.flta_mode is FLTAMode.REGION_NON_DP_FL_CLEAR
    assert config.random_mode is RandomMode.RESEARCH_REPRODUCIBLE
    assert config.federated.participant_platform_ids == config.platform_ids
    assert config.parcel.pickup_deadline_policy == "fixed"
    assert config.parcel.pickup_deadline_min_s == 600
    assert config.parcel.pickup_deadline_max_s == 600
    assert config.parcel.fare_normalization_scale == 10.0
    assert config.routing.candidate_ev_limit is None
    assert config.routing.insertion_candidate_limit is None
    assert config.regions.generation_method == "precomputed"
    assert config.stations.generation_method == "precomputed_region_centers"
    assert config.dataset.schema_name == "didi_chengdu_order_v1"
    assert config.dataset.source_crs == "GCJ-02"
    assert config.dataset.graph_crs == "EPSG:4326"
    assert config.dataset.coordinate_transform == "gcj02_to_wgs84"
    assert config.dataset.train_source_files == tuple(
        f"order_201611{day:02d}" for day in range(1, 11)
    )
    assert config.dataset.validation_source_files == tuple(
        f"order_201611{day:02d}" for day in range(11, 21)
    )
    assert config.dataset.test_source_files == tuple(
        f"order_201611{day:02d}" for day in range(21, 31)
    )
    assert config.dataset.source_files_for(DatasetSplit.TRAIN) == (
        config.dataset.train_source_files
    )
    assert {
        mapping.platform_id: mapping.source_files_for(DatasetSplit.TRAIN)
        for mapping in config.dataset.platform_source_files
    } == {
        "P1": ("order_20161101", "order_20161105", "order_20161109"),
        "P2": ("order_20161102", "order_20161106", "order_20161110"),
        "P3": ("order_20161103", "order_20161107"),
        "P4": ("order_20161104", "order_20161108"),
    }
    assert config.dataset.pickup_count_per_platform == 300
    assert config.dataset.dropoff_count_per_platform == 100
    assert config.ev.vehicles_per_platform == 10
    assert config.simulation.platform_num * (
        config.dataset.pickup_count_per_platform
        + config.dataset.dropoff_count_per_platform
    ) == 1600
    assert config.dataset.sparse_sampling_concentration > 0
    assert config.paths.training_log_path.name == "training.jsonl"
    assert config.paths.tensorboard_log_dir.name == "tensorboard"
    assert config.training.tensorboard_enabled is True
    assert config.training.plot_enabled is True
    assert config.training.plot_smoothing_window == 10
    assert config.training.cpu_workers == 4
    assert config.training.torch_cpu_threads == 1
    assert config.training.torch_interop_threads == 1
    assert config.graph.shortest_path_source_cache_size == 512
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


def test_experiment_defaults_reference_the_central_arguments_module() -> None:
    config = ExperimentConfig()

    assert config.paths.output_root == arguments.OUTPUT_ROOT
    assert config.dataset.train_source_files == arguments.TRAIN_SOURCE_FILES
    assert config.dataset.platform_source_files == tuple(
        PlatformSourceFiles(
            platform_id=platform_id,
            train_source_files=train_source_files,
            validation_source_files=validation_source_files,
            test_source_files=test_source_files,
        )
        for (
            platform_id,
            train_source_files,
            validation_source_files,
            test_source_files,
        ) in arguments.PLATFORM_SOURCE_FILE_MAPPINGS
    )
    assert config.ev.vehicles_per_platform == arguments.VEHICLES_PER_PLATFORM
    assert config.ddqn.hidden_dims == arguments.DDQN_HIDDEN_DIMS
    assert config.federated.shared_hidden_dims == arguments.SHARED_HIDDEN_DIMS
    assert config.training.total_episodes == arguments.TOTAL_EPISODES
    assert config.progress.min_interval_s == arguments.PROGRESS_MIN_INTERVAL_S
    assert config.economics_contract_version == "reverse-vickrey-v1"
    assert config.economics.cost_model == "fare_ratio"
    assert config.economics.execution_cost_ratio == pytest.approx(0.30)
    assert config.auction.static_service_quality == pytest.approx(0.50)
    assert config.ddqn.gamma == 1.0


def test_auction_mechanism_config_is_closed_validated_and_round_trips() -> None:
    base = ExperimentConfig()
    enabled = replace(
        base,
        auction=replace(
            base.auction,
            mechanism=(
                config_module.AuctionMechanism.CONTRIBUTION_AWARE_V1
            ),
            contribution_aware_quality_weight=0.4,
            contribution_aware_reliability_weight=0.3,
            contribution_aware_contribution_weight=0.3,
            min_service_reliability=0.6,
        ),
    )

    enabled.validate()
    snapshot = json.loads(enabled.to_json())
    restored = ExperimentConfig.from_external_json(enabled.to_json())

    assert (
        AuctionConfig().mechanism
        is config_module.AuctionMechanism.PAPER_BASELINE
    )
    assert snapshot["schema_version"] == 22
    assert (
        snapshot["auction"]["mechanism"]
        == "contribution_aware_v1"
    )
    assert restored == enabled
    assert (
        restored.auction.mechanism
        is config_module.AuctionMechanism.CONTRIBUTION_AWARE_V1
    )

    invalid_weights = replace(
        enabled,
        auction=replace(
            enabled.auction,
            contribution_aware_quality_weight=0.5,
            contribution_aware_reliability_weight=0.4,
            contribution_aware_contribution_weight=0.2,
        ),
    )
    with pytest.raises(ValueError, match="weights must sum"):
        invalid_weights.validate()

    unknown = enabled.to_snapshot_dict()
    unknown["auction"]["mechanism"] = "unknown"
    with pytest.raises(ValueError, match="auction.mechanism.*unknown"):
        ExperimentConfig.from_external_json(json.dumps(unknown))


def test_smoke_profile_is_bounded_and_keeps_four_platforms(
    tmp_path: Path,
) -> None:
    config = smoke_experiment_config(output_root=tmp_path / "smoke")

    assert config.routing.candidate_ev_limit is None
    assert config.routing.insertion_candidate_limit is None

    assert config.platform_ids == ("P1", "P2", "P3", "P4")
    assert config.dataset.train_source_files == (
        "order_20161101",
        "order_20161102",
        "order_20161103",
        "order_20161104",
    )
    assert config.dataset.validation_source_files == (
        "order_20161111",
        "order_20161112",
        "order_20161118",
        "order_20161114",
    )
    assert config.dataset.test_source_files == (
        "order_20161121",
        "order_20161122",
        "order_20161123",
        "order_20161124",
    )
    assert config.dataset.pickup_count_per_platform == 12
    assert config.dataset.dropoff_count_per_platform == 3
    assert config.parcel.pickup_deadline_policy == "uniform"
    assert config.parcel.pickup_deadline_min_s == 120
    assert config.parcel.pickup_deadline_max_s == 600
    assert config.ev.for_platform("P1").vehicles_per_platform == 3
    assert config.ev.for_platform("P2").vehicles_per_platform == 3
    assert config.ev.for_platform("P3").vehicles_per_platform == 6
    assert config.ev.for_platform("P4").vehicles_per_platform == 6
    assert config.ddqn.batch_size == 4
    assert config.ddqn.warmup_transitions == 4
    assert config.ddqn.replay_capacity == 256
    assert config.ddqn.target_sync_interval_steps == 2
    assert config.training.total_episodes == 3
    assert config.training.checkpoint_interval_episodes == 3
    assert config.training.evaluation_interval_episodes == 3
    assert config.federated.round_interval_episodes == 2
    assert config.ddqn.epsilon_start == 1.0
    assert config.ddqn.epsilon_end == 1.0
    assert config.paths.output_root == (tmp_path / "smoke").resolve()
    assert config.paths.tensorboard_log_dir == (
        tmp_path / "smoke" / "tensorboard"
    ).resolve()


def test_platform_fleet_overrides_are_strict_and_round_trip() -> None:
    base = ExperimentConfig()
    override = PlatformEVConfig(
        platform_id="P2",
        vehicles_per_platform=7,
        speed_km_per_s=0.03,
        vehicle_capacity=9,
        service_radius_km=12.0,
        dropoff_load_target=4,
        initial_distribution="weighted_hotspot",
        station_weights=(3.0,) + (1.0,) * 49,
    )
    config = replace(
        base,
        ev=replace(base.ev, platform_overrides=(override,)),
    )

    config.validate()
    restored = ExperimentConfig.from_external_json(config.to_json())

    assert restored == config
    assert restored.ev.for_platform("P2") == override
    assert (
        restored.ev.for_platform("P1").vehicles_per_platform
        == base.ev.vehicles_per_platform
    )


def test_synthetic_profile_requires_no_input_files(
    tmp_path: Path,
) -> None:
    config = synthetic_experiment_config(
        output_root=tmp_path / "synthetic"
    )

    assert config.dataset.adapter == "synthetic"
    assert config.platform_ids == ("P1", "P2")
    assert config.training.total_episodes == 2
    config.validate()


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
            pickup_count_per_platform=100_000,
            dropoff_count_per_platform=100_000,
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
        replace(ExperimentConfig(), ev=EVConfig(dropoff_load_target=51)),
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
        replace(
            ExperimentConfig(),
            economics=EconomicsConfig(execution_cost_ratio=1.0),
        ),
        replace(
            ExperimentConfig(),
            economics=EconomicsConfig(origin_min_margin_ratio=0.0),
        ),
        replace(
            ExperimentConfig(),
            auction=AuctionConfig(static_service_quality=float("nan")),
        ),
        replace(
            ExperimentConfig(),
            auction=AuctionConfig(offer_base_ratio=0.05),
        ),
        replace(
            ExperimentConfig(),
            auction=AuctionConfig(
                offer_base_ratio=0.20,
                offer_quality_weight_ratio=0.41,
            ),
        ),
        replace(ExperimentConfig(), privacy=PrivacyConfig(epsilon_a=0.0)),
        replace(
            ExperimentConfig(),
            privacy=PrivacyConfig(
                paper_reproduction_mode=True,
                potential_component_sensitivity=0.5,
            ),
        ),
        replace(
            ExperimentConfig(),
            privacy=PrivacyConfig(location_landmark_count=8),
        ),
        replace(ExperimentConfig(), ddqn=DDQNConfig(gamma=1.1)),
        replace(ExperimentConfig(), ddqn=DDQNConfig(gamma=0.95)),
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


def test_plot_config_requires_boolean_and_positive_window() -> None:
    default = ExperimentConfig()
    with pytest.raises(ValueError, match="plot_enabled"):
        replace(
            default,
            training=replace(default.training, plot_enabled=1),
        ).validate()
    for invalid_window in (0, 1.5, True):
        with pytest.raises(ValueError, match="plot_smoothing_window"):
            replace(
                default,
                training=replace(
                    default.training,
                    plot_smoothing_window=invalid_window,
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


@pytest.mark.parametrize(
    "field_name,invalid_value",
    (
        ("cpu_workers", 0),
        ("cpu_workers", 1.5),
        ("cpu_workers", True),
        ("torch_cpu_threads", 0),
        ("torch_cpu_threads", 1.5),
        ("torch_cpu_threads", True),
        ("torch_interop_threads", 0),
        ("torch_interop_threads", 1.5),
        ("torch_interop_threads", True),
    ),
)
def test_training_parallelism_requires_positive_integers(
    field_name: str,
    invalid_value: object,
) -> None:
    default = ExperimentConfig()

    with pytest.raises(ValueError, match=field_name):
        replace(
            default,
            training=replace(
                default.training,
                **{field_name: invalid_value},
            ),
        ).validate()


def test_training_parallelism_round_trips_through_json() -> None:
    default = ExperimentConfig()
    configured = replace(
        default,
        training=replace(
            default.training,
            cpu_workers=4,
            torch_cpu_threads=1,
            torch_interop_threads=1,
        ),
    )

    restored = ExperimentConfig.from_external_json(configured.to_json())

    assert restored.training.cpu_workers == 4
    assert restored.training.torch_cpu_threads == 1
    assert restored.training.torch_interop_threads == 1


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
    assert snapshot["schema_version"] == 22
    assert restored.flta_mode is FLTAMode.REGION_NON_DP_FL_CLEAR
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


def test_random_mode_is_closed_and_research_mode_round_trips() -> None:
    research = replace(
        ExperimentConfig(),
        random_mode=RandomMode.RESEARCH_REPRODUCIBLE,
    )

    research.validate()

    restored = ExperimentConfig.from_external_json(research.to_json())
    assert restored.random_mode is RandomMode.RESEARCH_REPRODUCIBLE
    invalid = research.to_snapshot_dict()
    invalid["random_mode"] = "unknown"
    with pytest.raises(ValueError, match="random_mode.*unknown"):
        ExperimentConfig.from_external_json(json.dumps(invalid))


def test_external_json_round_trip_is_strict_and_preserves_snapshot() -> None:
    config = ExperimentConfig()

    restored = ExperimentConfig.from_external_json(config.to_json())

    assert restored == config
    assert restored.to_snapshot_dict() == config.to_snapshot_dict()


def test_external_json_round_trip_preserves_supported_nondefault_values() -> None:
    base = ExperimentConfig()
    config = replace(
        base,
        master_seed=41,
        routing=replace(
            base.routing,
            candidate_ev_limit=1,
        ),
        training=replace(
            base.training,
            tensorboard_enabled=True,
        ),
    )
    config.validate()

    restored = ExperimentConfig.from_external_json(config.to_json())

    assert restored == config
    assert restored.to_snapshot_dict() == config.to_snapshot_dict()


@pytest.mark.parametrize(
    "dataset",
    (
        DatasetConfig(train_source_files=()),
        DatasetConfig(validation_source_files=("",)),
        DatasetConfig(test_source_files=("../order_20161130",)),
        DatasetConfig(
            train_source_files=("order_20161101",),
            validation_source_files=("order_20161101",),
        ),
        DatasetConfig(
            test_source_files=("order_20161130", "order_20161130"),
        ),
    ),
)
def test_dataset_split_source_files_are_explicit_safe_and_disjoint(
    dataset: DatasetConfig,
) -> None:
    with pytest.raises(ValueError, match="source|split|partition|file"):
        dataset.validate()


def test_platform_source_mapping_requires_exact_platforms_and_split_union() -> None:
    base = ExperimentConfig()
    missing_platform = replace(
        base,
        dataset=replace(
            base.dataset,
            platform_source_files=base.dataset.platform_source_files[:-1],
        ),
    )
    duplicate_train_source = replace(
        base,
        dataset=replace(
            base.dataset,
            platform_source_files=(
                *base.dataset.platform_source_files[:1],
                replace(
                    base.dataset.platform_source_files[1],
                    train_source_files=("order_20161101",),
                ),
                *base.dataset.platform_source_files[2:],
            ),
        ),
    )
    incomplete_train_union = replace(
        base,
        dataset=replace(
            base.dataset,
            platform_source_files=(
                replace(
                    base.dataset.platform_source_files[0],
                    train_source_files=("order_20161101", "order_20161105"),
                ),
                *base.dataset.platform_source_files[1:],
            ),
        ),
    )

    with pytest.raises(ValueError, match="complete train split"):
        missing_platform.validate()
    with pytest.raises(ValueError, match="reuses a split file"):
        duplicate_train_source.validate()
    with pytest.raises(ValueError, match="complete train split"):
        incomplete_train_union.validate()


def test_json_file_load_binds_config_to_exact_source_bytes(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "experiment.json"
    source_bytes = (
        json.dumps(
            ExperimentConfig().to_snapshot_dict(),
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    ).encode("utf-8")
    config_path.write_bytes(source_bytes)

    loaded = load_experiment_config(config_path)

    assert loaded.config == ExperimentConfig()
    assert loaded.source_path == config_path.resolve()
    assert loaded.source_sha256 == sha256(source_bytes).hexdigest()
    assert loaded.to_config_source() == ConfigSource(
        kind="json",
        content_sha256=sha256(source_bytes).hexdigest(),
    )


@pytest.mark.parametrize(
    "serialized",
    (
        '{"schema_version":8,"schema_version":8}',
        '{"schema_version":8,"paths":{"dataset_root":"a",'
        '"dataset_root":"b"}}',
        '{"schema_version":8,"master_seed":NaN}',
        '{"schema_version":8,"master_seed":Infinity}',
    ),
)
def test_external_json_rejects_duplicate_keys_and_nonfinite_constants(
    serialized: str,
) -> None:
    with pytest.raises(ValueError, match="duplicate|finite"):
        ExperimentConfig.from_external_json(serialized)


def test_external_json_rejects_overflowed_finite_number() -> None:
    snapshot = ExperimentConfig().to_snapshot_dict()
    serialized = ExperimentConfig().to_json().replace(
        '"speed_km_per_s":0.02',
        '"speed_km_per_s":1e400',
    )
    assert "speed_km_per_s" in snapshot["ev"]

    with pytest.raises(ValueError, match="finite"):
        ExperimentConfig.from_external_json(serialized)


@pytest.mark.parametrize(
    ("field_path", "mutate", "message"),
    (
        (
            "root.typo",
            lambda snapshot: snapshot.__setitem__("typo", 1),
            "unknown",
        ),
        (
            "ev.typo",
            lambda snapshot: snapshot["ev"].__setitem__("typo", 1),
            "unknown",
        ),
        (
            "root.master_seed",
            lambda snapshot: snapshot.pop("master_seed"),
            "missing",
        ),
        (
            "ev.vehicle_capacity",
            lambda snapshot: snapshot["ev"].pop("vehicle_capacity"),
            "missing",
        ),
    ),
)
def test_external_json_rejects_unknown_and_missing_fields(
    field_path: str,
    mutate: object,
    message: str,
) -> None:
    del field_path
    snapshot = ExperimentConfig().to_snapshot_dict()
    mutate(snapshot)  # type: ignore[operator]

    with pytest.raises(ValueError, match=message):
        ExperimentConfig.from_external_json(json.dumps(snapshot))


@pytest.mark.parametrize(
    ("section", "field_name", "invalid_value"),
    (
        (None, "master_seed", True),
        (None, "master_seed", "20260717"),
        ("simulation", "platform_num", False),
        ("simulation", "platform_num", "4"),
        ("training", "tensorboard_enabled", 1),
        ("ev", "speed_km_per_s", True),
        ("ddqn", "hidden_dims", "64,64"),
        ("federated", "participant_platform_ids", {"P1": 1}),
        ("training", "max_steps_per_episode", False),
        ("paths", "dataset_root", 123),
    ),
)
def test_external_json_rejects_incorrect_primitive_types(
    section: str | None,
    field_name: str,
    invalid_value: object,
) -> None:
    snapshot = ExperimentConfig().to_snapshot_dict()
    target = snapshot if section is None else snapshot[section]
    target[field_name] = invalid_value

    with pytest.raises(ValueError, match="type|integer|number|array|string"):
        ExperimentConfig.from_external_json(json.dumps(snapshot))


def test_external_json_rejects_unknown_flta_mode() -> None:
    snapshot = ExperimentConfig().to_snapshot_dict()
    snapshot["flta_mode"] = "custom"

    with pytest.raises(ValueError, match="flta_mode"):
        ExperimentConfig.from_external_json(json.dumps(snapshot))


@pytest.mark.parametrize(
    ("section", "field_name", "unsupported_value"),
    (
        ("regions", "generation_method", "grid"),
        ("regions", "bounds", [0.0, 0.0, 1.0, 1.0]),
        ("stations", "generation_method", "region_centroid"),
    ),
)
def test_external_json_rejects_public_fields_not_implemented_by_runtime(
    section: str,
    field_name: str,
    unsupported_value: object,
) -> None:
    snapshot = ExperimentConfig().to_snapshot_dict()
    snapshot[section][field_name] = unsupported_value

    with pytest.raises(ValueError, match="not configurable|not implemented"):
        ExperimentConfig.from_external_json(json.dumps(snapshot))


@pytest.mark.parametrize(
    ("section", "field_name", "unsupported_value"),
    (
        ("regions", "generation_method", "grid"),
        ("regions", "bounds", (0.0, 0.0, 1.0, 1.0)),
        ("stations", "generation_method", "region_centroid"),
    ),
)
def test_programmatic_config_rejects_public_fields_not_implemented_by_runtime(
    section: str,
    field_name: str,
    unsupported_value: object,
) -> None:
    base = ExperimentConfig()
    section_config = replace(
        getattr(base, section),
        **{field_name: unsupported_value},
    )
    config = replace(base, **{section: section_config})

    with pytest.raises(ValueError, match="not configurable|not implemented"):
        config.validate()


def test_resolved_config_manifest_is_json_safe_and_omits_source_path() -> None:
    source_hash = "a" * 64
    override = ConfigOverride(
        option="--tensorboard",
        field_path="training.tensorboard_enabled",
        previous_value=False,
        resolved_value=True,
    )
    resolved = ResolvedExperimentConfig(
        config=ExperimentConfig(),
        source=ConfigSource(
            kind="json",
            content_sha256=source_hash,
        ),
        overrides=(override,),
    )

    manifest = resolved.to_manifest_dict()
    serialized = json.dumps(manifest, sort_keys=True)

    assert manifest["schema_version"] == 1
    assert manifest["source"] == {
        "kind": "json",
        "content_sha256": source_hash,
    }
    assert manifest["overrides"] == [
        {
            "option": "--tensorboard",
            "field_path": "training.tensorboard_enabled",
            "previous_value": False,
            "resolved_value": True,
        }
    ]
    assert (
        manifest["resolved_config_fingerprint"]
        == ExperimentConfig().snapshot_fingerprint()
    )
    assert manifest["resolved_config"] == ExperimentConfig().to_snapshot_dict()
    assert manifest["derived"] == {"total_parcels": 1600}
    assert "source_path" not in serialized


@pytest.mark.parametrize(
    ("kind", "content_sha256"),
    (
        ("json", None),
        ("default", "a" * 64),
        ("unknown", None),
        ("json", "not-a-sha"),
    ),
)
def test_config_source_validation_rejects_inconsistent_provenance(
    kind: str,
    content_sha256: str | None,
) -> None:
    source = ConfigSource(  # type: ignore[arg-type]
        kind=kind,
        content_sha256=content_sha256,
    )

    with pytest.raises(ValueError):
        source.validate()


@pytest.mark.parametrize(
    ("option", "field_path", "previous_value", "resolved_value"),
    (
        (
            "",
            "training.tensorboard_enabled",
            False,
            True,
        ),
        (
            "--tensorboard",
            "",
            False,
            True,
        ),
        (
            "--value",
            "training.value",
            float("nan"),
            1.0,
        ),
        (
            "--value",
            "training.value",
            {"mutable": True},
            1.0,
        ),
    ),
)
def test_config_override_validation_requires_immutable_json_scalars(
    option: str,
    field_path: str,
    previous_value: object,
    resolved_value: object,
) -> None:
    override = ConfigOverride(  # type: ignore[arg-type]
        option=option,
        field_path=field_path,
        previous_value=previous_value,
        resolved_value=resolved_value,
    )

    with pytest.raises(ValueError):
        override.validate()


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
            cpu_workers=2,
            torch_cpu_threads=2,
            torch_interop_threads=2,
        ),
        progress=replace(
            base.progress,
            enabled=False,
            min_interval_s=1.0,
        ),
    )
    held_out_changed = replace(
        base,
        dataset=replace(
            base.dataset,
            validation_source_files=("validation-alternate",),
            test_source_files=("test-alternate",),
        ),
    )

    assert base.snapshot_fingerprint() != (
        monitored.snapshot_fingerprint()
    )
    assert base.checkpoint_fingerprint() == (
        monitored.checkpoint_fingerprint()
    )
    assert base.checkpoint_fingerprint() == replace(
        base,
        graph=replace(
            base.graph,
            shortest_path_source_cache_size=64,
        ),
    ).checkpoint_fingerprint()
    assert base.snapshot_fingerprint() != (
        held_out_changed.snapshot_fingerprint()
    )
    assert base.checkpoint_fingerprint() == (
        held_out_changed.checkpoint_fingerprint()
    )
    assert base.checkpoint_fingerprint() != replace(
        base,
        dataset=replace(
            base.dataset,
            train_source_files=("train-alternate",),
        ),
    ).checkpoint_fingerprint()
    assert base.checkpoint_fingerprint() != replace(
        base,
        ev=replace(base.ev, vehicle_capacity=19),
    ).checkpoint_fingerprint()
    assert base.checkpoint_fingerprint() in (
        base.checkpoint_compatible_fingerprints()
    )


def test_checkpoint_schema_bump_rejects_pre_mapping_fingerprints() -> None:
    config = ExperimentConfig()
    legacy_snapshot = config.to_snapshot_dict()
    legacy_snapshot["schema_version"] = 17
    legacy_snapshot["dataset"].pop("platform_source_files")
    legacy_fingerprint = sha256(
        json.dumps(
            legacy_snapshot,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    assert config.checkpoint_fingerprint() in (
        config.checkpoint_compatible_fingerprints()
    )
    assert legacy_fingerprint not in config.checkpoint_compatible_fingerprints()


def test_staged_lineage_is_persisted_and_legacy_config_is_rejected() -> None:
    config = ExperimentConfig()
    snapshot = config.to_snapshot_dict()

    assert config_module.CHECKPOINT_CONFIG_SCHEMA_VERSION == 4
    assert snapshot["mechanism_lineage"] == "update-0811-staged"
    assert config.checkpoint_compatible_fingerprints() == frozenset(
        (config.checkpoint_fingerprint(),)
    )

    legacy_snapshot = dict(snapshot)
    legacy_snapshot.pop("mechanism_lineage")
    with pytest.raises(ValueError, match="mechanism lineage"):
        ExperimentConfig.from_snapshot_dict(legacy_snapshot)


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
        (FLTAMode.REGION_NON_DP_FL_CLEAR, True, False),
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
