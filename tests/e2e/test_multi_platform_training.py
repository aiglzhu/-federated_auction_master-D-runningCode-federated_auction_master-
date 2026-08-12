from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import json
from math import fsum
from pathlib import Path
from zoneinfo import ZoneInfo

import networkx as nx
import pytest

from config import (
    AuctionMechanism,
    ConfigOverride,
    ConfigSource,
    DatasetSplit,
    ExperimentConfig,
    FLTAMode,
    PlatformSourceFiles,
    ResolvedExperimentConfig,
    smoke_experiment_config,
)
from env.Environment import Environment
from env.utils.TaskUtils import PartitionManifest
from training.Experiment import (
    ExperimentMethod,
    RunMode,
    build_experiment_runtime,
    execute_experiment,
    observations_are_platform_private,
)


@pytest.fixture
def tiny_file_backed_config(tmp_path: Path) -> ExperimentConfig:
    dataset_root = tmp_path / "dataset"
    road_root = tmp_path / "road"
    output_root = tmp_path / "output"
    dataset_root.mkdir()
    road_root.mkdir()

    graph = nx.MultiDiGraph()
    graph.add_node("n0", x=0.0, y=0.0)
    graph.add_node("n1", x=0.001, y=0.0)
    graph.add_edge("n0", "n1", length=100.0)
    graph.add_edge("n1", "n0", length=100.0)
    graph_path = road_root / "tiny.graphml"
    nx.write_graphml(graph, graph_path)

    region_path = road_root / "regions.csv"
    region_path.write_text(
        "region_id,node_id,lng,lat\n"
        "1,n0,0.0,0.0\n"
        "1,n1,0.001,0.0\n",
        encoding="utf-8",
    )
    station_path = road_root / "stations.csv"
    station_path.write_text(
        "region_id,node_id,lng,lat\n"
        "1,n0,0.0,0.0\n",
        encoding="utf-8",
    )

    timezone = ZoneInfo("Asia/Shanghai")
    for day in range(1, 7):
        rows = []
        for index in range(8):
            start_s = int(
                datetime(
                    2016,
                    11,
                    day,
                    7,
                    0,
                    index,
                    tzinfo=timezone,
                ).timestamp()
            )
            rows.append(
                ",".join(
                    (
                        f"order-{day}-{index}",
                        str(start_s),
                        "ignored",
                        "0.001",
                        "0.0",
                        "0.0",
                        "0.0",
                    )
                )
            )
        (dataset_root / f"order_201611{day:02d}").write_text(
            "\n".join(rows) + "\n",
            encoding="utf-8",
        )

    base = ExperimentConfig()
    mode = FLTAMode.REGION_NON_DP_NO_FL
    config = replace(
        base,
        master_seed=17,
        flta_mode=mode,
        paths=replace(
            base.paths,
            dataset_root=dataset_root,
            graph_path=graph_path,
            region_nodes_path=region_path,
            station_centers_path=station_path,
            output_root=output_root,
            checkpoint_dir=output_root / "checkpoints",
            manifest_dir=output_root / "manifests",
            training_log_path=output_root / "logs" / "training.jsonl",
        ),
        regions=replace(base.regions, region_count=1),
        stations=replace(base.stations, station_count=1),
        dataset=replace(
            base.dataset,
            train_source_files=("order_20161101", "order_20161102"),
            validation_source_files=(
                "order_20161103",
                "order_20161104",
            ),
            test_source_files=("order_20161105", "order_20161106"),
            platform_source_files=(
                PlatformSourceFiles(
                    platform_id="P1",
                    train_source_files=("order_20161101",),
                    validation_source_files=("order_20161103",),
                    test_source_files=("order_20161105",),
                ),
                PlatformSourceFiles(
                    platform_id="P2",
                    train_source_files=("order_20161102",),
                    validation_source_files=("order_20161104",),
                    test_source_files=("order_20161106",),
                ),
            ),
            max_source_records=8,
            pickup_count_per_platform=1,
            dropoff_count_per_platform=1,
            active_regions_per_platform=1,
            pickup_window_start_s=7 * 60 * 60,
            pickup_window_duration_s=10,
            dropoff_window_start_s=7 * 60 * 60,
            dropoff_window_duration_s=10,
        ),
        parcel=replace(
            base.parcel,
            pickup_deadline_policy="fixed",
            pickup_deadline_min_s=20,
            pickup_deadline_max_s=20,
        ),
        ev=replace(
            base.ev,
            vehicles_per_platform=1,
            speed_km_per_s=0.01,
            vehicle_capacity=2,
            service_radius_km=10.0,
            dropoff_load_target=1,
        ),
        routing=replace(
            base.routing,
            candidate_ev_limit=1,
        ),
        simulation=replace(
            base.simulation,
            platform_num=2,
            start_time_s=7 * 60 * 60,
            end_time_s=7 * 60 * 60 + 40,
            step_size_s=10,
        ),
        privacy=replace(
            base.privacy,
            location_landmark_count=1,
        ),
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


def test_runtime_loads_inputs_once_and_keeps_global_partition_manifest(
    tiny_file_backed_config: ExperimentConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    original = Environment.prepare_split_bundle_from_config.__func__

    def counted_prepare(
        cls: type[Environment],
        config: ExperimentConfig,
    ) -> object:
        nonlocal calls
        calls += 1
        return original(cls, config)

    monkeypatch.setattr(
        Environment,
        "prepare_split_bundle_from_config",
        classmethod(counted_prepare),
    )

    runtime = build_experiment_runtime(
        config=tiny_file_backed_config,
        method=ExperimentMethod.GREEDY,
    )

    manifest = runtime.prepared.task_partition.manifest
    assert calls == 1
    assert set(runtime.prepared_splits.by_split) == set(DatasetSplit)
    assert runtime.prepared is runtime.prepared_splits.train
    assert manifest.platform_ids == ("P1", "P2")
    assert len(manifest.entries) == 4
    assert len(
        {entry.canonical_order_id for entry in manifest.entries}
    ) == 4
    source_ids_by_platform = {
        mapping.platform_id: set(mapping.source_files_for(DatasetSplit.TRAIN))
        for mapping in tiny_file_backed_config.dataset.platform_source_files
    }
    assert all(
        entry.source_partition
        in source_ids_by_platform[entry.origin_platform_id]
        for entry in manifest.entries
    )
    assert {
        selection.platform_id: selection.source_ids
        for selection in manifest.source_selections
    } == {
        platform_id: tuple(sorted(source_ids))
        for platform_id, source_ids in source_ids_by_platform.items()
    }
    split_task_ids = {
        split: {
            entry.canonical_order_id
            for entry in prepared.task_partition.manifest.entries
        }
        for split, prepared
        in runtime.prepared_splits.by_split.items()
    }
    for left_index, left in enumerate(DatasetSplit):
        for right in tuple(DatasetSplit)[left_index + 1 :]:
            assert split_task_ids[left].isdisjoint(
                split_task_ids[right]
            )
    assert len(
        {
            prepared.task_partition.manifest.fingerprint
            for prepared
            in runtime.prepared_splits.by_split.values()
        }
    ) == 3
    assert len(
        {
            prepared.fleet_fingerprint
            for prepared
            in runtime.prepared_splits.by_split.values()
        }
    ) == 3
    observations = runtime.environment.reset(23)
    assert observations_are_platform_private(observations)


def test_prepared_splits_are_reproducible_and_role_distinct(
    tiny_file_backed_config: ExperimentConfig,
) -> None:
    first = Environment.prepare_split_bundle_from_config(
        tiny_file_backed_config
    )
    second = Environment.prepare_split_bundle_from_config(
        tiny_file_backed_config
    )

    assert first.fingerprint == second.fingerprint
    assert first.to_manifest_dict(include_exact_ids=True) == (
        second.to_manifest_dict(include_exact_ids=True)
    )
    assert len(
        {
            first.by_split[split].prepared_fingerprint
            for split in DatasetSplit
        }
    ) == 3
    for split in DatasetSplit:
        first_prepared = first.by_split[split]
        second_prepared = second.by_split[split]
        assert first_prepared is not second_prepared
        assert first_prepared.task_partition == (
            second_prepared.task_partition
        )
        assert first_prepared.initial_vehicles == (
            second_prepared.initial_vehicles
        )
        assert first_prepared.initial_vehicles is not (
            second_prepared.initial_vehicles
        )
        assert first_prepared.fleet_fingerprint == (
            second_prepared.fleet_fingerprint
        )
    assert first.train.road_network is first.validation.road_network
    assert first.train.region_index is first.validation.region_index
    assert first.train.station_index is first.validation.station_index


def test_split_environment_identity_prevents_checkpoint_cross_loading(
    tiny_file_backed_config: ExperimentConfig,
) -> None:
    runtime = build_experiment_runtime(
        config=tiny_file_backed_config,
        method=ExperimentMethod.GREEDY,
    )
    validation_environment = Environment.from_prepared(
        config=tiny_file_backed_config,
        prepared=runtime.prepared_splits.validation,
        **runtime.services.environment_kwargs(),
    )
    checkpoint = runtime.environment.quiescent_checkpoint_state()
    with pytest.raises(ValueError, match="environment|identity"):
        validation_environment.load_quiescent_checkpoint_state(
            checkpoint
        )

    train_observations = runtime.environment.reset(31)
    validation_observations = validation_environment.reset(31)

    train_environment_id = next(
        iter(train_observations.values())
    ).frame.environment_id
    validation_environment_id = next(
        iter(validation_observations.values())
    ).frame.environment_id
    assert train_environment_id != validation_environment_id


def test_greedy_eval_writes_config_partition_seed_and_model_manifest(
    tiny_file_backed_config: ExperimentConfig,
) -> None:
    runtime = build_experiment_runtime(
        config=tiny_file_backed_config,
        method=ExperimentMethod.GREEDY,
    )

    summary = execute_experiment(
        runtime=runtime,
        mode=RunMode.EVAL,
    )

    assert summary.evaluation_episode_count == 1
    assert summary.episode_count == 0
    assert summary.global_step_count == 4
    persisted_partition = PartitionManifest.read(
        summary.partition_manifest_path
    )
    validation_prepared = runtime.prepared_splits.validation
    assert persisted_partition.fingerprint == (
        validation_prepared.task_partition.manifest.fingerprint
    )
    payload = json.loads(
        summary.experiment_manifest_path.read_text(
            encoding="utf-8"
        )
    )
    resolved_config_fingerprint = (
        tiny_file_backed_config.snapshot_fingerprint()
    )
    assert payload["schema_version"] == 6
    assert payload["method"] == "greedy"
    assert payload["mode"] == "eval"
    assert payload["config_fingerprint"] == (
        resolved_config_fingerprint
    )
    assert payload["resolved_config_fingerprint"] == (
        resolved_config_fingerprint
    )
    assert payload["config"] == (
        tiny_file_backed_config.to_snapshot_dict()
    )
    assert payload["config_resolution"] == {
        "schema_version": 1,
        "source": {
            "kind": "programmatic",
            "content_sha256": None,
        },
        "overrides": [],
        "resolved_config_fingerprint": (
            resolved_config_fingerprint
        ),
        "resolved_config": (
            tiny_file_backed_config.to_snapshot_dict()
        ),
        "derived": {"total_parcels": 4},
    }
    assert payload["behavior_versions"] == {
        "mechanism_lineage": "update-0811-staged",
        "auction_mechanism": "versioned-auction-v2",
        "reward_schema": 2,
        "profit_report_schema": 2,
        "authorized_fl_feature_schema": 2,
        "ddqn_checkpoint_schema": 3,
        "data_split_manifest_schema": 1,
        "experiment_manifest_schema": 7,
        "trainer_manifest_schema": 6,
    }
    assert set(payload["source_control"]) == {"commit", "dirty"}
    commit = payload["source_control"]["commit"]
    assert commit is None or (
        isinstance(commit, str)
        and len(commit) == 40
        and all(character in "0123456789abcdef" for character in commit)
    )
    assert payload["source_control"]["dirty"] in (True, False, None)
    assert payload["runtime_randomness"] == (
        runtime.randomness_audit.to_manifest_dict()
    )
    assert payload["runtime_randomness"]["schema_version"] == 1
    assert payload["runtime_randomness"]["mode"] == "research_reproducible"
    assert payload["runtime_randomness"]["dp_rng_provider_name"] == (
        tiny_file_backed_config.privacy.dp_rng_provider_name
    )
    assert (
        payload["runtime_randomness"]["pairwise_mask_provider_name"]
        == tiny_file_backed_config.federated.pairwise_mask_provider_name
    )
    randomness_fingerprint = payload["runtime_randomness"][
        "material_fingerprint"
    ]
    assert len(randomness_fingerprint) == 64
    assert all(
        character in "0123456789abcdef"
        for character in randomness_fingerprint
    )
    serialized_randomness = json.dumps(
        payload["runtime_randomness"],
        sort_keys=True,
    ).lower()
    for forbidden in ("secret", "private_key", "key_material"):
        assert forbidden not in serialized_randomness
    assert payload["data_split"] == {
        "status": "configured",
        "role": "validation",
        "held_out": True,
        "partition_fingerprint": (
            validation_prepared.task_partition.manifest.fingerprint
        ),
        "fleet_fingerprint": validation_prepared.fleet_fingerprint,
    }
    split_manifest_path = (
        tiny_file_backed_config.paths.manifest_dir
        / "greedy-eval-data-splits.json"
    )
    assert payload["data_splits"]["schema_version"] == 1
    assert payload["data_splits"]["algorithm_version"] == (
        "source-files-first-semantic-guard-v1"
    )
    assert payload["data_splits"]["active_role"] == "validation"
    assert payload["data_splits"]["manifest_path"] == str(
        split_manifest_path
    )
    assert set(payload["data_splits"]["splits"]) == {
        "train",
        "validation",
        "test",
    }
    assert payload["data_splits"]["overlap_audit"] == {
        "source_id_overlap_count": 0,
        "canonical_id_overlap_count": 0,
        "semantic_id_overlap_count": 0,
    }
    full_split_manifest = json.loads(
        split_manifest_path.read_text(encoding="utf-8")
    )
    assert full_split_manifest["fingerprint"] == (
        payload["data_splits"]["fingerprint"]
    )
    assert set(full_split_manifest["splits"]) == {
        "train",
        "validation",
        "test",
    }
    for split in DatasetSplit:
        split_payload = full_split_manifest["splits"][split.value]
        prepared = runtime.prepared_splits.by_split[split]
        assert split_payload["source_ids"] == list(
            prepared.source_audit.source_ids
        )
        assert split_payload["canonical_order_ids"] == list(
            prepared.source_audit.canonical_order_ids
        )
        assert split_payload["semantic_order_ids"] == list(
            prepared.source_audit.semantic_order_ids
        )
        assert split_payload["partition_fingerprint"] == (
            prepared.task_partition.manifest.fingerprint
        )
        assert split_payload["fleet_fingerprint"] == (
            prepared.fleet_fingerprint
        )
        partition_path = Path(
            split_payload["partition_manifest_path"]
        )
        assert partition_path.is_file()
        assert PartitionManifest.read(partition_path) == (
            prepared.task_partition.manifest
        )
    assert payload["partition"]["fingerprint"] == (
        validation_prepared.task_partition.manifest.fingerprint
    )
    assert payload["seed_audit"]["graph:GLOBAL"]
    assert payload["model"] == {
        "decision_model": "deterministic_greedy",
        "private_model_count": 0,
        "federated_round_id": 0,
        "federated_model_version": 0,
    }
    assert payload["execution"] == summary.to_dict()
    assert summary.platform_reward_totals == (
        summary.action_reward_totals
    )
    for platform_id, total in summary.platform_profit_totals.items():
        assert total == pytest.approx(
            fsum(
                summary.platform_profit_breakdowns[
                    platform_id
                ].to_dict().values()
            )
        )


def test_final_test_requires_unlock_and_uses_test_split(
    tiny_file_backed_config: ExperimentConfig,
) -> None:
    runtime = build_experiment_runtime(
        config=tiny_file_backed_config,
        method=ExperimentMethod.GREEDY,
    )

    with pytest.raises(PermissionError, match="final test"):
        execute_experiment(runtime=runtime, mode=RunMode.TEST)

    summary = execute_experiment(
        runtime=runtime,
        mode=RunMode.TEST,
        allow_final_test=True,
    )
    payload = json.loads(
        summary.experiment_manifest_path.read_text(encoding="utf-8")
    )

    assert payload["mode"] == "test"
    assert payload["data_split"]["role"] == "test"


def test_flta_train_uses_private_ddqn_per_platform_and_supports_eval(
    tiny_file_backed_config: ExperimentConfig,
) -> None:
    config = replace(
        tiny_file_backed_config,
        training=replace(
            tiny_file_backed_config.training,
            total_episodes=2,
            checkpoint_interval_episodes=2,
            evaluation_interval_episodes=2,
        ),
    )
    config_resolution = ResolvedExperimentConfig(
        config=config,
        source=ConfigSource(
            kind="json",
            content_sha256="a" * 64,
        ),
        overrides=(
            ConfigOverride(
                option="--master-seed",
                field_path="master_seed",
                previous_value=16,
                resolved_value=17,
            ),
        ),
    )
    runtime = build_experiment_runtime(
        config=config,
        method=ExperimentMethod.FLTA,
        config_resolution=config_resolution,
    )

    assert set(runtime.ddqn_agents) == {"P1", "P2"}
    assert (
        runtime.ddqn_agents["P1"].online_network
        is not runtime.ddqn_agents["P2"].online_network
    )
    assert (
        runtime.ddqn_agents["P1"].replay
        is not runtime.ddqn_agents["P2"].replay
    )

    train_summary = execute_experiment(
        runtime=runtime,
        mode=RunMode.TRAIN,
    )
    eval_summary = execute_experiment(
        runtime=runtime,
        mode=RunMode.EVAL,
    )

    assert train_summary.episode_count == 2
    assert train_summary.evaluation_episode_count == 1
    assert eval_summary.evaluation_episode_count == 1
    assert all(
        len(agent.replay) > 0
        for agent in runtime.ddqn_agents.values()
    )
    payload = json.loads(
        train_summary.experiment_manifest_path.read_text(
            encoding="utf-8"
        )
    )
    assert payload["model"]["decision_model"] == "private_ddqn"
    assert payload["model"]["private_model_count"] == 2
    assert payload["config_resolution"] == (
        config_resolution.to_manifest_dict()
    )
    trainer_manifest = json.loads(
        (
            config.paths.manifest_dir
            / "flta-train-trainer.json"
        ).read_text(encoding="utf-8")
    )
    assert train_summary.platform_profit_totals == (
        trainer_manifest["execution"]["platform_profit_totals"]
    )
    assert train_summary.action_reward_totals == (
        trainer_manifest["execution"]["action_reward_totals"]
    )
    assert trainer_manifest["config_resolution"] == (
        config_resolution.to_manifest_dict()
    )
    assert train_summary.platform_reward_totals == (
        train_summary.action_reward_totals
    )
    assert payload["execution"] == train_summary.to_dict()


def test_contribution_aware_runtime_trains_candidate_policies(
    tiny_file_backed_config: ExperimentConfig,
) -> None:
    config = replace(
        tiny_file_backed_config,
        auction=replace(
            tiny_file_backed_config.auction,
            mechanism=AuctionMechanism.CONTRIBUTION_AWARE_V1,
        ),
    )
    runtime = build_experiment_runtime(
        config=config,
        method=ExperimentMethod.FLTA,
    )

    assert runtime.flta is not None
    assert runtime.trainer is not None
    assert set(runtime.flta.candidate_agents) == {"P1", "P2"}
    result = runtime.trainer.run_episode(seed=17)
    checkpoint = runtime.trainer.checkpoint_state()

    assert result.global_step_count > 0
    assert set(checkpoint.candidate_ddqn_states_by_platform) == {
        "P1",
        "P2",
    }


def test_new_entry_has_no_legacy_json_configuration_dependency() -> None:
    root = Path(__file__).resolve().parents[2]
    sources = "\n".join(
        (root / path).read_text(encoding="utf-8")
        for path in (
            "run_experiment.py",
            "training/Experiment.py",
            "env/Environment.py",
        )
    )

    assert "rl_settings.json" not in sources
    assert "config/experiment.json" not in sources
    assert "config/rl_settings.json" not in sources


def test_real_chengdu_smoke_closes_four_platform_ddqn_auction_fl_loop(
    tmp_path: Path,
) -> None:
    config = smoke_experiment_config(
        output_root=tmp_path / "real-smoke"
    )
    runtime = build_experiment_runtime(
        config=config,
        method=ExperimentMethod.FLTA,
    )
    partition = runtime.prepared.task_partition

    assert tuple(partition.datasets) == config.platform_ids
    assert all(
        len(dataset.pickup_parcels) == 12
        and len(dataset.dropoff_parcels) == 3
        and len(dataset.active_region_ids) == 5
        for dataset in partition.datasets.values()
    )
    assert len(
        {
            dataset.active_region_ids
            for dataset in partition.datasets.values()
        }
    ) > 1
    source_ids = tuple(
        entry.canonical_order_id
        for entry in partition.manifest.entries
    )
    assert len(source_ids) == len(set(source_ids)) == 60
    assert observations_are_platform_private(
        runtime.environment.reset(config.master_seed)
    )

    summary = execute_experiment(
        runtime=runtime,
        mode=RunMode.TRAIN,
    )
    audit = summary.process_audit
    action_counts = audit["action_counts"]
    outcome_counts = audit["outcome_counts"]
    lifecycle_counts = audit["lifecycle_counts"]

    assert summary.episode_count == 3
    assert summary.evaluation_episode_count == 1
    assert audit["episode_count"] == 3
    assert audit["joint_step_count"] == audit["clock_advance_count"]
    assert all(
        action_counts[action_name] > 0
        for action_name in ("LOCAL", "WAIT", "RELEASE")
    )
    assert outcome_counts["release_pending"] > 0
    assert outcome_counts["cross_service_completed"] > 0
    assert outcome_counts["release_expired"] > 0
    assert lifecycle_counts["local_assignment"] > 0
    assert lifecycle_counts["cross_assignment"] > 0
    assert lifecycle_counts["station_return_started"] > 0
    assert lifecycle_counts["pickup_unloaded"] > 0
    assert audit["federation_attempt_count"] == 1
    assert audit["federation_commit_count"] == 1
    assert summary.federated_round_id == 1
    assert summary.federated_model_version == 1

    assert len(
        {
            id(agent.online_network)
            for agent in runtime.ddqn_agents.values()
        }
    ) == 4
    assert len(
        {id(agent.replay) for agent in runtime.ddqn_agents.values()}
    ) == 4
    assert all(
        len(agent.replay) > 0
        for agent in runtime.ddqn_agents.values()
    )
    assert all(
        client.active_model_version == 1
        and client.pending_model_version is None
        for client in runtime.federated_clients.values()
    )
    assert all(
        agent.active_federated_model_version == 1
        for agent in runtime.ddqn_agents.values()
    )
    assert observations_are_platform_private(
        runtime.environment.observe()
    )

    checkpoint_path = (
        config.paths.checkpoint_dir
        / "flta-train"
        / "trainer-episode-000003.pt"
    )
    assert checkpoint_path.is_file()
    resumed_runtime = build_experiment_runtime(
        config=config,
        method=ExperimentMethod.FLTA,
        checkpoint_path=checkpoint_path,
    )
    assert resumed_runtime.federated_round_id == 1
    assert resumed_runtime.federated_model_version == 1
    assert resumed_runtime.trainer is not None
    assert resumed_runtime.trainer.completed_training_episodes == 2
    evaluation = execute_experiment(
        runtime=resumed_runtime,
        mode=RunMode.EVAL,
    )
    assert evaluation.evaluation_episode_count == 1
    assert evaluation.federated_model_version == 1

    manifest = json.loads(
        summary.experiment_manifest_path.read_text(
            encoding="utf-8"
        )
    )
    serialized = json.dumps(manifest, sort_keys=True)
    assert manifest["execution"]["process_audit"] == dict(audit)
    log_text = (
        config.paths.training_log_path.parent / "flta-train.jsonl"
    ).read_text(encoding="utf-8")
    for persisted_text in (serialized, log_text):
        assert "shared_secrets_by_peer_id" not in persisted_text
        assert "private_rng_key" not in persisted_text
        assert "secret_key" not in persisted_text
