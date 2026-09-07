from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import ClassVar

import pytest

import env.Environment as environment_module
import env.Preparation as preparation_module
import experiments.environment_runner as environment_runner_module
from baseline.Greedy import GreedyLocalMatcher
from config import (
    ConfigSource,
    DatasetSplit,
    ExperimentConfig,
    PlatformSourceFiles,
    ResolvedExperimentConfig,
    synthetic_experiment_config,
)
from env.Domain import (
    DecisionOutcomeCode,
    ParcelAction,
    ParcelDecision,
    ParcelStatus,
    ParcelType,
    PlatformActionBatch,
    RLLossEventType,
)
from env.Environment import Environment
from experiments.environment_runner import (
    ChengduPointRunner,
    _BaselinePolicyRunner,
    _consume_step,
    _empty_episode_accumulators,
)
from experiments.metrics import AlgorithmResult
from experiments.specs import ExperimentPoint
from run_experiment import build_parser as build_config_parser
from run_experiment import resolve_cli_config
from training.Experiment import (
    CheckpointCompatibilityError,
    ExperimentMethod,
    RunMode,
    _build_environment_services,
    _build_runtime_randomness,
    _execute_flta,
    build_experiment_runtime,
    execute_experiment,
)


def test_consume_step_records_cumulative_successful_pickup_fare() -> None:
    prepared = SimpleNamespace(
        task_partition=SimpleNamespace(
            datasets={
                "P1": SimpleNamespace(
                    pickup_parcels=(
                        SimpleNamespace(parcel_id="p1", fare_amount=12.5),
                    )
                )
            }
        )
    )
    platform_result = SimpleNamespace(
        ledger_delta=SimpleNamespace(
                local_utility_amount=4.0,
                origin_cross_utility_amount=0.0,
                serving_cross_utility_amount=0.0,
        ),
        decision_outcomes=(
            SimpleNamespace(
                parcel_id="p1",
                outcome_code=DecisionOutcomeCode.LOCAL_COMMITTED,
            ),
        ),
        next_observation=SimpleNamespace(
            frame=SimpleNamespace(current_time_s=20.0)
        ),
    )
    series = {"P1": []}
    matched = {"P1": 0}
    matched_parcel_ids = {"P1": set()}

    _consume_step(
        result=SimpleNamespace(platform_results={"P1": platform_result}),
        prepared=prepared,
        series=series,
        matched=matched,
        matched_parcel_ids=matched_parcel_ids,
        step_index=0,
        bpt_by_platform={"P1": 0.2},
    )

    sample = series["P1"][0]
    assert sample.matched_orders == 1
    assert sample.matched_success_fare == 12.5

    _consume_step(
        result=SimpleNamespace(platform_results={"P1": platform_result}),
        prepared=prepared,
        series=series,
        matched=matched,
        matched_parcel_ids=matched_parcel_ids,
        step_index=1,
        bpt_by_platform={"P1": None},
    )

    assert series["P1"][-1].matched_orders == 1
    assert series["P1"][-1].matched_success_fare == 12.5


def test_baseline_policy_runner_worker_one_is_synchronous(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class UnexpectedExecutor:
        def __init__(self, *_args, **_kwargs):
            raise AssertionError("worker=1 must not create an executor")

    monkeypatch.setattr(
        environment_runner_module,
        "ThreadPoolExecutor",
        UnexpectedExecutor,
    )
    calls: list[str] = []

    with _BaselinePolicyRunner(
        platform_ids=("P2", "P1"),
        cpu_workers=1,
    ) as runner:
        actions = runner.run(
            lambda platform_id: calls.append(platform_id) or platform_id
        )

    assert calls == ["P2", "P1"]
    assert actions == {"P2": "P2", "P1": "P1"}


def test_baseline_policy_runner_reuses_executor_and_returns_canonical_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeFuture:
        def __init__(self, value: str) -> None:
            self.value = value

        def result(self) -> str:
            return self.value

        def cancel(self) -> bool:
            return False

    class FakeExecutor:
        instances: ClassVar[list[FakeExecutor]] = []

        def __init__(self, *, max_workers: int, thread_name_prefix: str):
            self.max_workers = max_workers
            self.thread_name_prefix = thread_name_prefix
            self.submitted: list[str] = []
            self.shutdown_args: tuple[bool, bool] | None = None
            self.futures: list[FakeFuture] = []
            self.instances.append(self)

        def submit(self, task, platform_id: str) -> FakeFuture:
            self.submitted.append(platform_id)
            future = FakeFuture(task(platform_id))
            self.futures.append(future)
            return future

        def shutdown(self, *, wait: bool, cancel_futures: bool) -> None:
            self.shutdown_args = (wait, cancel_futures)

    monkeypatch.setattr(environment_runner_module, "ThreadPoolExecutor", FakeExecutor)
    monkeypatch.setattr(
        environment_runner_module,
        "as_completed",
        lambda futures: reversed(tuple(futures)),
    )

    with _BaselinePolicyRunner(
        platform_ids=("P1", "P2", "P3"),
        cpu_workers=8,
    ) as runner:
        first = runner.run(lambda platform_id: f"first:{platform_id}")
        second = runner.run(lambda platform_id: f"second:{platform_id}")

    assert first == {
        "P1": "first:P1",
        "P2": "first:P2",
        "P3": "first:P3",
    }
    assert second == {
        "P1": "second:P1",
        "P2": "second:P2",
        "P3": "second:P3",
    }
    assert len(FakeExecutor.instances) == 1
    executor = FakeExecutor.instances[0]
    assert executor.max_workers == 3
    assert executor.submitted == [
        "P1",
        "P2",
        "P3",
        "P1",
        "P2",
        "P3",
    ]
    assert executor.shutdown_args == (True, True)


def test_baseline_policy_runner_cancels_pending_futures_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeFuture:
        def __init__(self, task, platform_id: str) -> None:
            self._task = task
            self.platform_id = platform_id
            self._done = False
            self.cancelled = False

        def result(self):
            self._done = True
            return self._task(self.platform_id)

        def cancel(self) -> bool:
            if self._done:
                return False
            self.cancelled = True
            self._done = True
            return True

    class FakeExecutor:
        instance: ClassVar[FakeExecutor | None] = None

        def __init__(self, *, max_workers: int, thread_name_prefix: str):
            self.futures: list[FakeFuture] = []
            self.shutdown_args: tuple[bool, bool] | None = None
            type(self).instance = self

        def submit(self, task, platform_id: str) -> FakeFuture:
            future = FakeFuture(task, platform_id)
            self.futures.append(future)
            return future

        def shutdown(self, *, wait: bool, cancel_futures: bool) -> None:
            self.shutdown_args = (wait, cancel_futures)

    monkeypatch.setattr(environment_runner_module, "ThreadPoolExecutor", FakeExecutor)
    monkeypatch.setattr(
        environment_runner_module,
        "as_completed",
        lambda futures: reversed(tuple(futures)),
    )

    def decide(platform_id: str) -> str:
        if platform_id == "P2":
            raise RuntimeError("policy failed")
        return platform_id

    with pytest.raises(RuntimeError, match="policy failed"), _BaselinePolicyRunner(
        platform_ids=("P1", "P2", "P3"),
        cpu_workers=2,
    ) as runner:
        runner.run(decide)

    assert FakeExecutor.instance is not None
    futures = {
        future.platform_id: future
        for future in FakeExecutor.instance.futures
    }
    assert futures["P1"].cancelled is True
    assert futures["P2"].cancelled is False
    assert futures["P3"].cancelled is False
    assert FakeExecutor.instance.shutdown_args == (True, True)


class _DeferredPlatformFuture:
    def __init__(self, task, platform_id: str) -> None:
        self._task = task
        self.platform_id = platform_id
        self.cancelled = False
        self._finished = False

    def result(self):
        self._finished = True
        return self._task(self.platform_id)

    def cancel(self) -> bool:
        if self._finished:
            return False
        self.cancelled = True
        self._finished = True
        return True


class _RecordingPlatformExecutor:
    instance: ClassVar[_RecordingPlatformExecutor | None] = None

    def __init__(self, *, max_workers: int = 0, thread_name_prefix: str = ""):
        self.max_workers = max_workers
        self.thread_name_prefix = thread_name_prefix
        self.submitted: list[str] = []
        self.futures: list[_DeferredPlatformFuture] = []
        self.shutdown_args: tuple[bool, bool] | None = None
        type(self).instance = self

    def submit(self, task, platform_id: str) -> _DeferredPlatformFuture:
        self.submitted.append(platform_id)
        future = _DeferredPlatformFuture(task, platform_id)
        self.futures.append(future)
        return future

    def shutdown(self, *, wait: bool, cancel_futures: bool) -> None:
        self.shutdown_args = (wait, cancel_futures)


def test_environment_local_planning_reuses_executor_and_canonicalizes_results(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    config = replace(
        config,
        training=replace(config.training, cpu_workers=2),
    )
    monkeypatch.setattr(environment_module, "ThreadPoolExecutor", _RecordingPlatformExecutor)
    monkeypatch.setattr(
        environment_module,
        "as_completed",
        lambda futures: reversed(tuple(futures)),
    )
    environment = _build_synthetic_baseline_environment(config)
    planned_platforms: list[str] = []

    class Matcher:
        def __init__(self, platform_id: str) -> None:
            self.platform_id = platform_id

        def plan(self, local_actions, own_shadow_state, planning):
            assert local_actions.frame == own_shadow_state.frame
            assert planning.platform_id == self.platform_id
            planned_platforms.append(self.platform_id)
            return tuple(
                SimpleNamespace(parcel_id=item.parcel_id)
                for item in local_actions.local_pickups
            )

    environment._local_matchers = {
        platform_id: Matcher(platform_id)
        for platform_id in config.platform_ids
    }
    try:
        environment.reset(seed=config.master_seed)
        parcel_ids = tuple(
            next(
                parcel.parcel_id
                for parcel in environment._parcels
                if (
                    parcel.origin_platform_id == platform_id
                    and parcel.parcel_type is ParcelType.PICKUP
                )
            )
            for platform_id in config.platform_ids
        )
        proposals = environment._collect_local_proposals(
            world=environment._world,
            local_parcel_ids=set(parcel_ids),
        )
        cross_results = environment._collect_platform_results(
            lambda platform_id: f"cross:{platform_id}"
        )
    finally:
        environment.close()

    assert tuple(item.parcel_id for item in proposals) == parcel_ids
    assert planned_platforms == ["P2", "P1"]
    assert cross_results == {"P1": "cross:P1", "P2": "cross:P2"}
    assert _RecordingPlatformExecutor.instance is not None
    executor = _RecordingPlatformExecutor.instance
    assert executor.max_workers == 2
    assert executor.submitted == ["P1", "P2", "P1", "P2"]
    assert executor.shutdown_args == (True, True)


def _step_result(*outcomes: tuple[str, DecisionOutcomeCode], timestamp: int):
    return SimpleNamespace(
        platform_results={
            "P1": SimpleNamespace(
                decision_outcomes=tuple(
                    SimpleNamespace(
                        parcel_id=parcel_id,
                        outcome_code=outcome_code,
                    )
                    for parcel_id, outcome_code in outcomes
                ),
                origin_assignment_receipts=(),
                ledger_delta=SimpleNamespace(
                    local_utility_amount=0.0,
                    origin_cross_utility_amount=0.0,
                    serving_cross_utility_amount=0.0,
                ),
                next_observation=SimpleNamespace(
                    frame=SimpleNamespace(current_time_s=timestamp),
                ),
            ),
        },
    )


def test_ar_counts_unique_committed_outcomes_without_origin_receipts() -> None:
    config = SimpleNamespace(platform_ids=("P1",))
    prepared = SimpleNamespace(
        task_partition=SimpleNamespace(
            datasets={
                "P1": SimpleNamespace(pickup_parcels=("p1", "p2")),
            },
        ),
    )
    series, matched, matched_parcel_ids = _empty_episode_accumulators(config)

    _consume_step(
        result=_step_result(
            ("p1", DecisionOutcomeCode.LOCAL_COMMITTED),
            ("p2", DecisionOutcomeCode.CROSS_COMMITTED),
            timestamp=1,
        ),
        prepared=prepared,
        series=series,
        matched=matched,
        matched_parcel_ids=matched_parcel_ids,
        step_index=0,
        bpt_by_platform={"P1": 0.0},
    )
    _consume_step(
        result=_step_result(
            ("p1", DecisionOutcomeCode.LOCAL_COMMITTED),
            ("p2", DecisionOutcomeCode.CROSS_COMMITTED),
            timestamp=2,
        ),
        prepared=prepared,
        series=series,
        matched=matched,
        matched_parcel_ids=matched_parcel_ids,
        step_index=1,
        bpt_by_platform={"P1": None},
    )

    assert matched == {"P1": 2}
    assert series["P1"][-1].matched_orders == 2


def test_pickup_progress_snapshot_counts_terminal_states() -> None:
    environment = object.__new__(Environment)
    environment._parcels = (
        SimpleNamespace(parcel_id="future", parcel_type=ParcelType.PICKUP),
        SimpleNamespace(parcel_id="assigned", parcel_type=ParcelType.PICKUP),
        SimpleNamespace(parcel_id="expired", parcel_type=ParcelType.PICKUP),
    )
    environment._world = SimpleNamespace(
        lifecycles_by_parcel_id={
            "future": SimpleNamespace(status=ParcelStatus.FUTURE),
            "assigned": SimpleNamespace(status=ParcelStatus.LOCAL_ASSIGNED),
            "expired": SimpleNamespace(status=ParcelStatus.EXPIRED),
        }
    )
    environment._done = False
    environment._pickup_terminal_stop = False

    snapshot = environment.pickup_progress_snapshot
    assert snapshot.total == 3
    assert snapshot.future == 1
    assert snapshot.assigned == 1
    assert snapshot.expired == 1
    assert snapshot.terminal is False
    assert environment.done is False
    assert environment.pickup_terminal_stop is False


def _build_synthetic_baseline_environment(config):
    prepared = Environment.prepare_split_bundle_from_config(config).test
    randomness = _build_runtime_randomness(config)
    services = _build_environment_services(
        config=config,
        prepared=prepared,
        private_random_providers=randomness.private_random_providers,
    )
    return Environment.from_prepared(
        config=config,
        prepared=prepared,
        **services.environment_kwargs(),
    )


def test_runtime_randomness_supports_double_digit_platform_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    platform_ids = tuple(f"P{index}" for index in range(1, 17))
    point = ExperimentPoint(
        preset="formal_cainiao",
        axis_name="platform_num",
        axis_value=16,
        seed=19,
        parcel_num=32,
        ev_num=2,
        platform_num=16,
        capacity=20,
        serving_range_km=1.0,
        window_start_s=9 * 60 * 60,
        window_end_s=10 * 60 * 60,
        pickup_counts_by_platform={platform_id: 2 for platform_id in platform_ids},
        dropoff_counts_by_platform={platform_id: 1 for platform_id in platform_ids},
        ev_counts_by_platform={platform_id: 2 for platform_id in platform_ids},
    )
    base_config = synthetic_experiment_config()
    source_templates = base_config.dataset.platform_source_files
    base_config = replace(
        base_config,
        dataset=replace(
            base_config.dataset,
            platform_source_files=tuple(
                PlatformSourceFiles(
                    platform_id=f"P{index}",
                    train_source_files=source_templates[(index - 1) % 2].train_source_files,
                    validation_source_files=source_templates[(index - 1) % 2].validation_source_files,
                    test_source_files=source_templates[(index - 1) % 2].test_source_files,
                )
                for index in range(1, 17)
            ),
        ),
    )
    monkeypatch.setattr(
        "experiments.environment_runner.config_for_data_profile",
        lambda profile, *, base_config, output_root=None, **_kwargs: (
            base_config
        ),
    )
    config = ChengduPointRunner(base_config=base_config)._config_for_point(point)

    randomness = _build_runtime_randomness(config)

    providers = randomness.pairwise_key_providers
    for left_index, left in enumerate(config.platform_ids):
        for right in config.platform_ids[left_index + 1 :]:
            context = {
                "round_id": 1,
                "base_model_version": 0,
                "round_nonce": "runtime-randomness-test",
                "quantization_scale": 1,
                "tensor_name": "weight",
                "shape": (1,),
                "dtype": "torch.int64",
            }
            left_mask = providers[left].derive_mask(
                peer_platform_id=right,
                **context,
            )
            right_mask = providers[right].derive_mask(
                peer_platform_id=left,
                **context,
            )
            assert left_mask.equal(right_mask)


def test_formal_runner_derives_profile_config_before_point_overrides(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import experiments.environment_runner as environment_runner_module

    point = ExperimentPoint(
        preset="formal_cainiao",
        axis_name="default",
        axis_value=None,
        seed=19,
        parcel_num=4,
        ev_num=2,
        platform_num=2,
        capacity=20,
        serving_range_km=1.0,
        window_start_s=9 * 60 * 60,
        window_end_s=10 * 60 * 60,
        pickup_counts_by_platform={"P1": 2, "P2": 2},
        dropoff_counts_by_platform={"P1": 1, "P2": 1},
        ev_counts_by_platform={"P1": 2, "P2": 2},
    )
    base = synthetic_experiment_config(output_root=tmp_path / "run")
    (tmp_path / "profile-data").mkdir()
    (tmp_path / "profile-road.graphml").write_text("graph", encoding="utf-8")
    profile_config = replace(
        base,
        paths=replace(
            base.paths,
            dataset_root=tmp_path / "profile-data",
            graph_path=tmp_path / "profile-road.graphml",
        ),
        dataset=replace(
            base.dataset,
            adapter="chengdu",
            schema_name="lade_shanghai_parcel_v2",
            source_crs="EPSG:4326",
            graph_crs="EPSG:4326",
            coordinate_transform="identity",
            road_parser="osm-shanghai-v1",
            arrival_window_start_s=9 * 60 * 60,
            arrival_window_end_s=10 * 60 * 60,
        ),
        stations=replace(
            base.stations,
            station_count=100,
            station_bounds_inset_ratio=0.275,
        ),
        regions=replace(base.regions, region_count=100),
        privacy=replace(base.privacy, location_landmark_count=100),
    )
    calls: list[tuple[object, object]] = []

    def fake_config_for_profile(
        profile,
        *,
        base_config,
        output_root=None,
        **_kwargs,
    ):
        calls.append((profile, base_config))
        return profile_config

    monkeypatch.setattr(
        environment_runner_module,
        "config_for_data_profile",
        fake_config_for_profile,
    )
    runner = ChengduPointRunner(
        base_config=base,
        output_root=tmp_path / "run",
        dataset_split=DatasetSplit.TEST,
    )

    config = runner._config_for_point(point)

    assert len(calls) == 1
    assert config.paths.dataset_root == tmp_path / "profile-data"
    assert config.paths.graph_path == tmp_path / "profile-road.graphml"
    assert config.dataset.schema_name == "lade_shanghai_parcel_v2"
    assert config.dataset.road_parser == "osm-shanghai-v1"
    assert config.dataset.coordinate_transform == "identity"
    assert config.stations.station_bounds_inset_ratio == pytest.approx(0.275)
    assert config.dataset.arrival_window_start_s == 9 * 60 * 60
    assert config.dataset.arrival_window_end_s == 10 * 60 * 60
    assert config.parcel.pickup_deadline_min_s == 600


def test_formal_runner_preserves_explicit_shortcut_resolution(tmp_path) -> None:
    point = ExperimentPoint(
        preset="formal_cd",
        axis_name="default",
        axis_value=None,
        seed=19,
        parcel_num=4,
        ev_num=1_000,
        platform_num=4,
        capacity=50,
        serving_range_km=5.0,
        window_start_s=13 * 60 * 60,
        window_end_s=14 * 60 * 60,
        pickup_counts_by_platform={
            platform_id: 1 for platform_id in ("P1", "P2", "P3", "P4")
        },
        dropoff_counts_by_platform={
            platform_id: 0 for platform_id in ("P1", "P2", "P3", "P4")
        },
        ev_counts_by_platform={
            platform_id: 1_000
            for platform_id in ("P1", "P2", "P3", "P4")
        },
    )

    default_runner = ChengduPointRunner(
        output_root=tmp_path / "default",
        dataset_split=DatasetSplit.TEST,
    )
    default_config = default_runner._config_for_point(point)
    assert default_config.routing.shortcut_mode == "balanced-shortcut-v1"
    assert default_config.routing.shortcut_candidate_ev_limit == 64
    assert default_config.routing.shortcut_rescue_ev_limit == 128

    resolution = resolve_cli_config(
        build_config_parser().parse_args(
            [
                "--mode",
                "train",
                "--method",
                "greedy",
                "--set",
                'routing.shortcut_mode="exact"',
                "--set",
                "routing.shortcut_candidate_ev_limit=4",
                "--set",
                "routing.shortcut_rescue_ev_limit=8",
            ]
        )
    )
    explicit_runner = ChengduPointRunner(
        config_resolution=resolution,
        output_root=tmp_path / "explicit",
        dataset_split=DatasetSplit.TEST,
    )
    explicit_config = explicit_runner._config_for_point(point)
    assert explicit_config.routing.shortcut_mode == "exact"
    assert explicit_config.routing.shortcut_candidate_ev_limit == 4
    assert explicit_config.routing.shortcut_rescue_ev_limit == 8

    json_base = replace(
        ExperimentConfig(),
        routing=replace(
            ExperimentConfig().routing,
            shortcut_mode="exact",
            shortcut_candidate_ev_limit=4,
            shortcut_rescue_ev_limit=8,
        ),
    )
    programmatic_runner = ChengduPointRunner(
        base_config=json_base,
        output_root=tmp_path / "programmatic",
        dataset_split=DatasetSplit.TEST,
    )
    programmatic_config = programmatic_runner._config_for_point(point)
    assert programmatic_config.routing.shortcut_mode == "exact"
    assert programmatic_config.routing.shortcut_candidate_ev_limit == 4
    assert programmatic_config.routing.shortcut_rescue_ev_limit == 8

    json_runner = ChengduPointRunner(
        config_resolution=ResolvedExperimentConfig(
            config=json_base,
            source=ConfigSource(
                kind="json",
                content_sha256="a" * 64,
            ),
        ),
        output_root=tmp_path / "json",
        dataset_split=DatasetSplit.TEST,
    )
    json_config = json_runner._config_for_point(point)
    assert json_config.routing.shortcut_mode == "exact"
    assert json_config.routing.shortcut_candidate_ev_limit == 4
    assert json_config.routing.shortcut_rescue_ev_limit == 8


@dataclass(frozen=True)
class _PreparationVehicleProbe:
    vehicle_id: str
    max_capacity: int = 1
    service_radius_km: float = 1.0
    speed_km_per_s: float = 1.0


@dataclass(frozen=True)
class _PreparedEnvironmentProbe:
    adapter_name: str
    adapter_version: str


def test_formal_runner_preparation_uses_redistributed_selection(monkeypatch, tmp_path) -> None:
    import experiments.canonical_context as canonical_context_module
    import experiments.environment_runner as environment_runner_module

    point = ExperimentPoint(
        preset="formal_cd",
        axis_name="default",
        axis_value=None,
        seed=19,
        parcel_num=4,
        ev_num=1,
        platform_num=2,
        capacity=20,
        serving_range_km=1.0,
        window_start_s=13 * 60 * 60,
        window_end_s=14 * 60 * 60,
        pickup_counts_by_platform={"P1": 2, "P2": 2},
        dropoff_counts_by_platform={"P1": 1, "P2": 1},
        ev_counts_by_platform={"P1": 1, "P2": 1},
    )
    old_orders = {
        platform_id: (
            SimpleNamespace(
                parcel_type=ParcelType.PICKUP,
                source_partition=f"context-{platform_id}",
            ),
        )
        for platform_id in ("P1", "P2")
    }
    manifest = SimpleNamespace(
        dataset_split=DatasetSplit.TEST.value,
        preset="formal_cd",
        axis_name="default",
        workload_policy="window_all",
        pickup_counts_by_platform={"P1": 2, "P2": 2},
        dropoff_counts_by_platform={"P1": 1, "P2": 1},
        ev_counts_by_platform={"P1": 1, "P2": 1},
        source_ids_by_platform={
            "P1": ("stale-context-p1",),
            "P2": ("stale-context-p2",),
        },
        time_mapping={"pickup_deadline_s": 12 * 60},
        to_dict=lambda: {"workload_policy": "window_all"},
    )
    context = SimpleNamespace(
        fingerprint="f" * 64,
        manifest=manifest,
        orders_by_platform=old_orders,
        vehicles_by_platform={
            platform_id: (_PreparationVehicleProbe(f"context-{platform_id}"),)
            for platform_id in ("P1", "P2")
        },
        regions=(),
        stations=(),
    )
    selected_orders = {
        "P1": (
            SimpleNamespace(source_partition="source-P1"),
            SimpleNamespace(source_partition="source-P3"),
        ),
        "P2": (
            SimpleNamespace(source_partition="source-P2"),
            SimpleNamespace(source_partition="source-P4"),
        ),
    }
    selection = SimpleNamespace(
        pickup_orders_by_platform=selected_orders,
        dropoff_orders_by_platform={
            "P1": (SimpleNamespace(source_partition="source-P1"),),
            "P2": (SimpleNamespace(source_partition="source-P4"),),
        },
        vehicles_by_platform={
            "P1": (_PreparationVehicleProbe("selected-p1"),),
            "P2": (_PreparationVehicleProbe("selected-p2"),),
        },
    )
    observed: dict[str, object] = {}

    def fake_build(*args, **kwargs):
        return context

    def fake_select(context_arg, point_arg):
        observed["selection_call"] = (context_arg, point_arg)
        return selection

    def fake_road(_config):
        return SimpleNamespace(node_ids=(), close=lambda: None)

    def fake_prepare_one_split(**kwargs):
        observed["platform_pools"] = kwargs["platform_pools"]
        observed["initial_vehicles"] = kwargs["initial_vehicles_override"]
        return _PreparedEnvironmentProbe(
            adapter_name="synthetic",
            adapter_version="synthetic-v1",
        )

    def fake_pool(*, role, source_ids, orders):
        return SimpleNamespace(role=role, source_ids=source_ids, orders=orders)

    monkeypatch.setattr(environment_runner_module, "build_or_load_canonical_context", fake_build)
    monkeypatch.setattr(environment_runner_module, "derive_point_selection", fake_select)
    monkeypatch.setattr(canonical_context_module, "derive_point_selection", fake_select)
    monkeypatch.setattr(preparation_module, "_synthetic_road_network", fake_road)
    monkeypatch.setattr(
        preparation_module,
        "RegionIndex",
        lambda **kwargs: SimpleNamespace(regions=()),
    )
    monkeypatch.setattr(
        preparation_module,
        "StationIndex",
        lambda **kwargs: SimpleNamespace(stations=()),
    )
    monkeypatch.setattr(preparation_module, "CanonicalOrderPool", fake_pool)
    monkeypatch.setattr(preparation_module, "_prepare_one_split", fake_prepare_one_split)
    monkeypatch.setattr(
        environment_runner_module,
        "config_for_data_profile",
        lambda profile, *, base_config, output_root=None, **_kwargs: (
            base_config
        ),
    )

    runner = ChengduPointRunner(
        base_config=synthetic_experiment_config(output_root=tmp_path / "run"),
        output_root=tmp_path / "run",
        dataset_split=DatasetSplit.TEST,
        canonical_context_root=tmp_path,
    )
    runner.prepare(point)

    pools = observed["platform_pools"]
    assert set(pools["P1"].source_ids) == {"source-P1", "source-P3"}
    assert set(pools["P2"].source_ids) == {"source-P2", "source-P4"}
    vehicles = observed["initial_vehicles"]
    assert vehicles["P1"][0].vehicle_id == "selected-p1"
    assert vehicles["P2"][0].vehicle_id == "selected-p2"


def _actions_for(observations, action: ParcelAction):
    return {
        platform_id: PlatformActionBatch(
            frame=observation.frame,
            platform_id=platform_id,
            decisions=tuple(
                ParcelDecision(
                    parcel_id=pickup.parcel_id,
                    action=action,
                )
                for pickup in observation.waiting_pickups
            ),
        )
        for platform_id, observation in observations.items()
    }


class _MinimalTrainerProbe:
    """Exercise the trainer's environment boundary without a model."""

    def __init__(self, environment: Environment) -> None:
        self.environment = environment
        self.observations = None

    def start_episode(self, seed: int) -> None:
        self.observations = self.environment.reset(seed)

    def step(self):
        assert self.observations is not None
        result = self.environment.step(
            _actions_for(self.observations, ParcelAction.LOCAL)
        )
        self.observations = result.next_platform_observations
        return result

    def finish_episode(self) -> None:
        if not self.environment.done:
            raise RuntimeError("probe cannot finish a nonterminal episode")


def test_pickup_terminal_stop_is_step_internal_and_opt_in(tmp_path) -> None:
    environment = _build_synthetic_baseline_environment(
        synthetic_experiment_config(output_root=tmp_path / "runner")
    )
    try:
        trainer = _MinimalTrainerProbe(environment)
        trainer.start_episode(seed=17)
        default_terminal = None
        for _ in range(6):
            default_terminal = trainer.step()
            if environment.pickup_progress_snapshot.terminal:
                break
        assert environment.pickup_progress_snapshot.terminal is True
        assert environment.done is False
        assert default_terminal is not None
        assert default_terminal.done is False
        assert all(
            result.done is False
            for result in default_terminal.platform_results.values()
        )

        environment.enable_pickup_terminal_stop()
        trainer.start_episode(seed=17)
        early_terminal = None
        for _ in range(6):
            early_terminal = trainer.step()
            if environment.done:
                break
        assert early_terminal is not None
        assert early_terminal.done is True
        assert all(
            result.done is True
            for result in early_terminal.platform_results.values()
        )
        trainer.finish_episode()
    finally:
        environment.close()


def test_clock_terminal_expires_waiting_pickups_once(tmp_path) -> None:
    base = synthetic_experiment_config(output_root=tmp_path / "terminal")
    config = replace(
        base,
        dataset=replace(
            base.dataset,
            arrival_window_start_s=0,
            arrival_window_end_s=1,
        ),
        simulation=replace(
            base.simulation,
            start_time_s=0,
            end_time_s=61,
            step_size_s=61,
        ),
        parcel=replace(
            base.parcel,
            pickup_deadline_min_s=60,
            pickup_deadline_max_s=60,
        ),
    )
    environment = _build_synthetic_baseline_environment(config)
    try:
        observations = environment.reset(seed=19)
        assert environment.pickup_progress_snapshot.waiting == (
            environment.pickup_progress_snapshot.total
        )
        result = environment.step(_actions_for(observations, ParcelAction.WAIT))
        snapshot = environment.pickup_progress_snapshot
        assert result.done is True
        assert snapshot.terminal is True
        assert snapshot.waiting == 0
        assert snapshot.cross_pool == 0
        assert snapshot.future == 0
        assert snapshot.matched + snapshot.expired == snapshot.total
        losses = [
            event
            for platform_result in result.platform_results.values()
            for event in platform_result.rl_loss_events
            if event.event_type is RLLossEventType.UNSERVED_FARE_LOSS
        ]
        assert len(losses) == snapshot.total
        assert len({event.parcel_id for event in losses}) == snapshot.total
    finally:
        environment.close()


def test_flta_runtime_accepts_local_matcher_override(tmp_path) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    prepared_splits = Environment.prepare_split_bundle_from_config(config)
    matchers = {
        platform_id: GreedyLocalMatcher(platform_id=platform_id)
        for platform_id in config.platform_ids
    }

    runtime = build_experiment_runtime(
        config=config,
        method=ExperimentMethod.FLTA,
        prepared_splits_override=prepared_splits,
        local_matchers_override=matchers,
    )
    try:
        assert all(
            runtime.services.local_matchers[platform_id] is matchers[platform_id]
            for platform_id in config.platform_ids
        )
    finally:
        runtime.close()


def test_flta_comparison_split_override_selects_eval_data_without_changing_training_validation(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    prepared_splits = Environment.prepare_split_bundle_from_config(config)
    runtime = build_experiment_runtime(
        config=config,
        method=ExperimentMethod.FLTA,
        prepared_splits_override=prepared_splits,
        comparison_dataset_split=DatasetSplit.TEST,
    )
    try:
        assert runtime.comparison_dataset_split is DatasetSplit.TEST
        assert runtime.trainer is not None
        assert runtime.trainer._validation_runner.dataset_split is DatasetSplit.VALIDATION

        observed: dict[str, object] = {}

        class ProbeValidationRunner:
            def __init__(self, **kwargs):
                observed.update(kwargs)
                raise RuntimeError("probe validation runner")

        monkeypatch.setattr(
            "training.Experiment._DetachedValidationRunner",
            ProbeValidationRunner,
        )
        with pytest.raises(RuntimeError, match="probe validation runner"):
            _execute_flta(
                runtime=runtime,
                mode=RunMode.EVAL,
                artifact_stem="flta-eval",
                progress_stream=None,
                comparison_dataset_split=DatasetSplit.TEST,
            )
        assert observed["dataset_split"] is DatasetSplit.TEST
    finally:
        runtime.close()


def test_flta_runtime_accepts_selected_prepared_environment(tmp_path) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "selected")
    prepared = Environment.prepare_environment_split(
        config,
        DatasetSplit.TEST,
    )

    runtime = build_experiment_runtime(
        config=config,
        method=ExperimentMethod.FLTA,
        prepared_split_override=prepared,
        runtime_split=DatasetSplit.TEST,
    )
    try:
        assert runtime.prepared is prepared
        assert tuple(runtime.prepared_splits.by_split) == (DatasetSplit.TEST,)
        assert not hasattr(runtime.prepared_splits, "train")
        assert not hasattr(runtime.prepared_splits, "validation")
        assert not hasattr(runtime.prepared_splits, "test")
    finally:
        runtime.close()


def test_execute_experiment_rejects_selected_runtime_before_split_lookup(tmp_path) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "selected")
    prepared = Environment.prepare_environment_split(config, DatasetSplit.TEST)
    runtime = build_experiment_runtime(
        config=config,
        method=ExperimentMethod.GREEDY,
        prepared_split_override=prepared,
        runtime_split=DatasetSplit.TEST,
    )
    try:
        with pytest.raises(ValueError, match="all prepared splits"):
            execute_experiment(runtime=runtime, mode="eval")
    finally:
        runtime.close()


def test_flta_without_explicit_checkpoint_is_unavailable_without_numeric_curve(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = SimpleNamespace()

    omitted = ChengduPointRunner(checkpoint_path=None)
    assert omitted.checkpoint_path is None
    omitted_result = omitted._run_flta(prepared, seed=7)

    missing = ChengduPointRunner(checkpoint_path=tmp_path / "missing.pt")
    missing_result = missing._run_flta(prepared, seed=7)

    for result in (omitted_result, missing_result):
        assert isinstance(result, AlgorithmResult)
        assert result.status == "unavailable"
        assert result.reason
        assert result.platform_series == {}
        payload = result.to_dict()
        assert payload["status"] == "unavailable"
        assert payload["reason"]
        assert "overall_profit" not in payload

    config = synthetic_experiment_config(output_root=tmp_path / "runtime")
    prepared_point = SimpleNamespace(
        config=config,
        splits=Environment.prepare_split_bundle_from_config(config),
    )
    selected = tmp_path / "selected.pt"
    selected.write_bytes(b"checkpoint")
    selected_runner = ChengduPointRunner(checkpoint_path=selected)

    def ordinary_build_error(**_kwargs):
        raise ValueError("ordinary runtime construction bug")

    monkeypatch.setattr(
        "experiments.environment_runner.build_experiment_runtime",
        ordinary_build_error,
    )
    with pytest.raises(ValueError, match="ordinary runtime construction bug"):
        selected_runner._run_flta(prepared_point, seed=7)

    def incompatible_checkpoint(**_kwargs):
        raise CheckpointCompatibilityError("checkpoint tensor shape mismatch")

    monkeypatch.setattr(
        "experiments.environment_runner.build_experiment_runtime",
        incompatible_checkpoint,
    )
    unavailable = selected_runner._run_flta(prepared_point, seed=7)
    assert unavailable.status == "unavailable"
    assert unavailable.reason == (
        "FLTA checkpoint is incompatible: checkpoint tensor shape mismatch"
    )
