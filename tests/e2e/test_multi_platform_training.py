from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import networkx as nx
import pytest

from config import ExperimentConfig, FLTAMode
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
    rows = []
    for index in range(8):
        start_s = int(
            datetime(
                2016,
                11,
                1,
                7,
                0,
                index,
                tzinfo=timezone,
            ).timestamp()
        )
        rows.append(
            ",".join(
                (
                    f"order-{index}",
                    str(start_s),
                    "ignored",
                    "0.001",
                    "0.0",
                    "0.0",
                    "0.0",
                )
            )
        )
    (dataset_root / "order_20161101").write_text(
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
            source_glob="order_*",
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
            top_k_ev=1,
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
    original = Environment.prepare_from_config.__func__

    def counted_prepare(
        cls: type[Environment],
        config: ExperimentConfig,
    ) -> object:
        nonlocal calls
        calls += 1
        return original(cls, config)

    monkeypatch.setattr(
        Environment,
        "prepare_from_config",
        classmethod(counted_prepare),
    )

    runtime = build_experiment_runtime(
        config=tiny_file_backed_config,
        method=ExperimentMethod.GREEDY,
    )

    manifest = runtime.prepared.task_partition.manifest
    assert calls == 1
    assert manifest.platform_ids == ("P1", "P2")
    assert len(manifest.entries) == 4
    assert len(
        {entry.canonical_order_id for entry in manifest.entries}
    ) == 4
    observations = runtime.environment.reset(23)
    assert observations_are_platform_private(observations)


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
    assert persisted_partition.fingerprint == (
        runtime.partition_fingerprint
    )
    payload = json.loads(
        summary.experiment_manifest_path.read_text(
            encoding="utf-8"
        )
    )
    assert payload["method"] == "greedy"
    assert payload["mode"] == "eval"
    assert payload["config"] == (
        tiny_file_backed_config.to_snapshot_dict()
    )
    assert payload["partition"]["fingerprint"] == (
        runtime.partition_fingerprint
    )
    assert payload["seed_audit"]["graph:GLOBAL"]
    assert payload["model"] == {
        "decision_model": "deterministic_greedy",
        "private_model_count": 0,
        "federated_round_id": 0,
        "federated_model_version": 0,
    }


def test_flta_train_uses_private_ddqn_per_platform_and_supports_eval(
    tiny_file_backed_config: ExperimentConfig,
) -> None:
    runtime = build_experiment_runtime(
        config=tiny_file_backed_config,
        method=ExperimentMethod.FLTA,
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

    assert train_summary.episode_count == 1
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
