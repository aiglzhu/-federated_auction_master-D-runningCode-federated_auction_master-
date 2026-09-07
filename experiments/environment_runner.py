"""Concrete experiment bridge for the shared Chengdu environment."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from math import ceil, fsum
from pathlib import Path
from time import monotonic
from types import MappingProxyType

from baseline import BaselineMethod, build_baseline_components
from baseline.Greedy import build_neutral_greedy_context
from config import (
    ConfigSource,
    DatasetSplit,
    ExperimentConfig,
    PlatformEVConfig,
    ResolvedExperimentConfig,
    config_for_data_profile,
)
from env.Domain import (
    DecisionOutcomeCode,
    LocalMatcher,
)
from env.Environment import (
    Environment,
    PreparedEnvironment,
    PreparedEnvironmentSplits,
)
from env.utils.RoadNetwork import RoadNetwork
from performance import PerformanceProfiler
from training.Experiment import (
    CheckpointCompatibilityError,
    CheckpointLoadMode,
    ExperimentMethod,
    _build_environment_services,
    _build_runtime_randomness,
    build_experiment_runtime,
)

from .canonical_context import (
    _formal_profile_for_preset,
    _validate_profile_split,
    build_or_load_canonical_context,
    derive_point_selection,
    load_canonical_context,
)
from .metrics import AlgorithmResult, PlatformMetricSample
from .specs import (
    ExperimentPoint,
    build_sweep_points,
    get_preset,
)
from .utility import BatchProgressEvent


@dataclass(frozen=True, slots=True)
class PreparedExperimentPoint:
    """One immutable config/input bundle shared by every method at a point."""

    config: ExperimentConfig
    prepared: PreparedEnvironment | None = None
    splits: PreparedEnvironmentSplits | None = None
    context_fingerprint: str | None = None
    context_manifest: Mapping[str, object] | None = None
    _released: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.prepared is None and self.splits is None:
            raise ValueError("prepared point requires selected prepared inputs")
        if self.prepared is not None and self.splits is not None:
            raise ValueError("prepared point cannot carry both selected and all splits")

    def close(self) -> None:
        """Release road resources owned by this prepared point."""
        if self._released:
            return
        object.__setattr__(self, "_released", True)
        environments = (
            (self.prepared,)
            if self.prepared is not None
            else tuple(self.splits.by_split.values())
        )
        networks = {id(item.road_network): item.road_network for item in environments}
        for road_network in networks.values():
            road_network.close()

    release = close


class _TimedLocalMatcher:
    """Measure matcher planning without changing its proposals."""

    __slots__ = ("inner", "last_elapsed_s", "platform_id")

    def __init__(self, inner: LocalMatcher, platform_id: str) -> None:
        self.inner = inner
        self.platform_id = platform_id
        self.last_elapsed_s = 0.0

    def reset_interval(self) -> None:
        self.last_elapsed_s = 0.0

    def plan(self, local_actions, own_shadow_state, planning):
        from time import perf_counter

        started = perf_counter()
        try:
            return self.inner.plan(
                local_actions,
                own_shadow_state,
                planning,
            )
        finally:
            self.last_elapsed_s = max(0.0, perf_counter() - started)


class _BaselinePolicyRunner:
    """Run independent baseline platform policies behind one run barrier."""

    __slots__ = ("_closed", "_executor", "_platform_ids")

    def __init__(
        self,
        *,
        platform_ids: tuple[str, ...],
        cpu_workers: int,
    ) -> None:
        self._platform_ids = tuple(platform_ids)
        self._closed = False
        self._executor = (
            ThreadPoolExecutor(
                max_workers=min(cpu_workers, len(self._platform_ids)),
                thread_name_prefix="baseline-policy",
            )
            if cpu_workers > 1
            else None
        )

    def __enter__(self):
        if self._closed:
            raise RuntimeError("baseline policy runner is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def close(self) -> None:
        """Stop the run-scoped executor, cancelling queued policy work."""
        if self._closed:
            return
        self._closed = True
        executor = self._executor
        self._executor = None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    def run(self, task: Callable[[str], object]) -> dict[str, object]:
        """Return policy results in canonical platform order."""
        if self._closed:
            raise RuntimeError("baseline policy runner is closed")
        executor = self._executor
        if executor is None:
            return {
                platform_id: task(platform_id)
                for platform_id in self._platform_ids
            }

        futures = {}
        try:
            futures = {
                platform_id: executor.submit(task, platform_id)
                for platform_id in self._platform_ids
            }
            platform_by_future = {
                future: platform_id
                for platform_id, future in futures.items()
            }
            completed: dict[str, object] = {}
            for future in as_completed(futures.values()):
                completed[platform_by_future[future]] = future.result()
            return {
                platform_id: completed[platform_id]
                for platform_id in self._platform_ids
            }
        except BaseException:
            for future in futures.values():
                future.cancel()
            raise


class ChengduPointRunner:
    """Run all methods through the repository's authoritative simulator."""

    def __init__(
        self,
        *,
        base_config: ExperimentConfig | None = None,
        config_resolution: ResolvedExperimentConfig | None = None,
        checkpoint_path: Path | None = None,
        output_root: Path = Path("output/baseline_experiments/runtime"),
        dataset_split: DatasetSplit = DatasetSplit.TEST,
        canonical_context_path: Path | None = None,
        road_artifact_path: Path | None = None,
        canonical_context_root: Path | None = None,
        canonical_context_fingerprint: str | None = None,
        road_artifact_fingerprint: str | None = None,
        comparison_dataset_split: DatasetSplit | None = None,
    ) -> None:
        if config_resolution is not None:
            if not isinstance(config_resolution, ResolvedExperimentConfig):
                raise TypeError(
                    "config_resolution must be a ResolvedExperimentConfig"
                )
            config_resolution.validate()
            if (
                base_config is not None
                and base_config != config_resolution.config
            ):
                raise ValueError(
                    "base_config must match config_resolution.config"
                )
            self.base_config = config_resolution.config
            self.base_config_source = config_resolution.source
            self.base_config_overrides = config_resolution.overrides
        else:
            self.base_config = (
                ExperimentConfig() if base_config is None else base_config
            )
            self.base_config_source = (
                ConfigSource(kind="programmatic")
                if base_config is not None
                else None
            )
            self.base_config_overrides = ()
        self.checkpoint_path = (
            None if checkpoint_path is None else Path(checkpoint_path)
        )
        self.output_root = Path(output_root)
        self.dataset_split = dataset_split
        self.comparison_dataset_split = (
            dataset_split
            if comparison_dataset_split is None
            else comparison_dataset_split
        )
        self.canonical_context_path = (
            None
            if canonical_context_path is None
            else Path(canonical_context_path)
        )
        self.road_artifact_path = (
            None if road_artifact_path is None else Path(road_artifact_path)
        )
        self.canonical_context_root = (
            None
            if canonical_context_root is None
            else Path(canonical_context_root)
        )
        self.canonical_context_fingerprint = canonical_context_fingerprint
        self.road_artifact_fingerprint = road_artifact_fingerprint
        if (canonical_context_fingerprint is None) != (
            road_artifact_fingerprint is None
        ):
            raise ValueError(
                "canonical context and road artifact fingerprints must be provided together"
            )
        if not isinstance(dataset_split, DatasetSplit):
            raise TypeError("dataset_split must be a DatasetSplit")
        if not isinstance(self.comparison_dataset_split, DatasetSplit):
            raise TypeError(
                "comparison_dataset_split must be a DatasetSplit"
            )
        if self.comparison_dataset_split is not dataset_split:
            raise ValueError(
                "comparison_dataset_split must match the prepared dataset_split"
            )

    def prepare(self, point: ExperimentPoint) -> PreparedExperimentPoint:
        profile = _formal_profile_for_preset(point.preset)
        _validate_profile_split(profile, self.dataset_split)
        config = self._config_for_point(point)
        use_canonical_context = (
            get_preset(point.preset).pickup_deadline_s is not None
            or self.canonical_context_fingerprint is not None
        )
        if use_canonical_context:
            axis_points = build_sweep_points(
                preset=point.preset,
                axis=point.axis_name,
                master_seed=self.base_config.master_seed,
            )
            cache_dir = (
                self.canonical_context_path
                if self.canonical_context_path is not None
                else (
                    self.output_root
                    / ".cache"
                    / point.preset
                    / f"{point.axis_name}-{self.dataset_split.value}"
                )
            )
            road_artifact_dir = (
                self.road_artifact_path
                if self.road_artifact_path is not None
                else self.output_root / ".cache" / "road"
            )
            cache_root = self.output_root / ".cache"
            trusted_root = (
                self.canonical_context_root
                if self.canonical_context_root is not None
                else cache_root
            )
            if self.canonical_context_fingerprint is None:
                context = build_or_load_canonical_context(
                    self.base_config,
                    axis_points,
                    self.dataset_split,
                    cache_dir,
                    road_artifact_dir=road_artifact_dir,
                    trusted_root=trusted_root,
                )
            else:
                context = load_canonical_context(
                    cache_dir,
                    trusted_root=trusted_root,
                )
                if context.fingerprint != self.canonical_context_fingerprint:
                    raise ValueError(
                        "canonical context fingerprint does not match request"
                    )
            expected_preset = (
                "formal_cd" if point.preset == "formal" else point.preset
            )
            if context.manifest.preset != expected_preset:
                raise ValueError(
                    "canonical context preset does not match point preset: "
                    f"context={context.manifest.preset!r}, point={expected_preset!r}"
                )
            if context.manifest.axis_name != point.axis_name:
                raise ValueError(
                    "canonical context axis does not match point axis: "
                    f"context={context.manifest.axis_name!r}, point={point.axis_name!r}"
                )
            # This validates exact typed/platform prefixes and keeps the
            # point tied to the selected split's one maximum context.
            derive_point_selection(context, point)
            prepared = Environment.prepare_environment_split(
                config,
                self.dataset_split,
                road_artifact_dir=road_artifact_dir,
                canonical_context=context,
                canonical_context_root=trusted_root,
            )
            return PreparedExperimentPoint(
                config=config,
                prepared=prepared,
                context_fingerprint=context.fingerprint,
                context_manifest=context.manifest.to_dict(),
            )
        prepared = Environment.prepare_environment_split(
            config,
            self.dataset_split,
        )
        return PreparedExperimentPoint(config=config, prepared=prepared)

    def release(self, prepared: PreparedExperimentPoint) -> None:
        if not isinstance(prepared, PreparedExperimentPoint):
            raise TypeError("prepared point must be PreparedExperimentPoint")
        prepared.close()

    def run_algorithm(
        self,
        method: str,
        point: ExperimentPoint,
        prepared: PreparedExperimentPoint,
        seed: int,
        progress,
    ) -> AlgorithmResult:
        if seed != point.seed:
            raise ValueError("algorithm seed differs from prepared point seed")
        isolated, runtime_network = self._isolated_algorithm_point(prepared)
        try:
            if method == "flta":
                progress("loading selected FLTA weights")
                return self._run_flta(
                    isolated,
                    seed,
                    point=point,
                    progress=progress,
                )
            progress("running shared environment")
            return self._run_baseline(
                method,
                isolated,
                seed,
                point=point,
                progress=progress,
            )
        finally:
            runtime_network.close()

    def _isolated_algorithm_point(
        self,
        prepared_point: PreparedExperimentPoint,
    ) -> tuple[PreparedExperimentPoint, RoadNetwork]:
        """Give one algorithm a fresh mutable routing wrapper/cache."""
        selected = _selected_prepared(prepared_point, self.dataset_split)
        runtime_network = selected.road_network.fork_runtime()
        runtime_selected = replace(
            selected,
            road_network=runtime_network,
            station_index=selected.station_index.clone_for_road_network(
                runtime_network
            ),
        )
        return (
            PreparedExperimentPoint(
                config=prepared_point.config,
                prepared=runtime_selected,
                context_fingerprint=prepared_point.context_fingerprint,
                context_manifest=prepared_point.context_manifest,
            ),
            runtime_network,
        )

    @staticmethod
    def _max_batches(config: ExperimentConfig) -> int:
        """Return the inclusive simulation horizon in physical Batches."""

        return ceil(
            (config.simulation.end_time_s - config.simulation.start_time_s)
            / config.simulation.step_size_s
        )

    def _config_for_point(self, point: ExperimentPoint) -> ExperimentConfig:
        profile = _formal_profile_for_preset(point.preset)
        _validate_profile_split(profile, self.dataset_split)
        if profile is None:
            base = self.base_config
        else:
            explicit_routing = (
                self.base_config.routing
                if self.base_config_source is not None
                and self.base_config_source.kind in {"json", "programmatic"}
                else None
            )
            if explicit_routing is None and not self.base_config_overrides:
                base = config_for_data_profile(
                    profile,
                    base_config=self.base_config,
                )
            else:
                base = config_for_data_profile(
                    profile,
                    base_config=self.base_config,
                    explicit_routing=explicit_routing,
                    explicit_overrides=self.base_config_overrides,
                )
        preset = get_preset(point.preset)
        pickup_deadline_s = (
            base.parcel.pickup_deadline_max_s
            if profile is None and preset.pickup_deadline_s is None
            else (
                profile.pickup_deadline_s
                if profile is not None
                else preset.pickup_deadline_s
            )
        )
        parcel = (
            replace(
                base.parcel,
                pickup_deadline_min_s=pickup_deadline_s,
                pickup_deadline_max_s=pickup_deadline_s,
            )
            if preset.pickup_deadline_s is not None
            else base.parcel
        )
        platform_ids = tuple(
            f"P{index}" for index in range(1, point.platform_num + 1)
        )
        pickup_counts = tuple(
            point.pickup_counts_by_platform[platform_id]
            for platform_id in platform_ids
        )
        dropoff_counts = tuple(
            point.dropoff_counts_by_platform[platform_id]
            for platform_id in platform_ids
        )
        capacity = int(point.capacity)
        ev_overrides = tuple(
            PlatformEVConfig(
                platform_id=platform_id,
                vehicles_per_platform=(
                    point.ev_counts_by_platform[platform_id]
                ),
                speed_km_per_s=base.ev.speed_km_per_s,
                vehicle_capacity=capacity,
                service_radius_km=point.serving_range_km,
                dropoff_load_target=min(
                    capacity,
                    base.ev.dropoff_load_target,
                ),
            )
            for platform_id in platform_ids
        )
        point_root = self.output_root / point.point_id
        paths = replace(
            base.paths,
            output_root=point_root,
            checkpoint_dir=point_root / "checkpoints",
            manifest_dir=point_root / "manifests",
            training_log_path=point_root / "logs" / "training.jsonl",
            tensorboard_log_dir=point_root / "tensorboard",
        )
        dataset = replace(
            base.dataset,
            pickup_count_per_platform=max(pickup_counts),
            dropoff_count_per_platform=max(dropoff_counts),
            pickup_counts_per_platform=pickup_counts,
            dropoff_counts_per_platform=dropoff_counts,
            max_source_records=(
                base.dataset.max_source_records
                if preset.pickup_deadline_s is not None
                else max(
                    base.dataset.max_source_records,
                    max(
                        pickup + dropoff
                        for pickup, dropoff in zip(
                            pickup_counts,
                            dropoff_counts,
                            strict=True,
                        )
                    ),
                )
            ),
            arrival_window_start_s=(
                profile.window_start_s
                if profile is not None
                else point.window_start_s
            ),
            arrival_window_end_s=(
                profile.window_end_s
                if profile is not None
                else point.window_end_s
            ),
        )
        simulation = replace(
            base.simulation,
            platform_num=point.platform_num,
            start_time_s=(
                profile.window_start_s
                if profile is not None
                else point.window_start_s
            ),
            end_time_s=(
                (
                    profile.window_end_s
                    if profile is not None
                    else point.window_end_s
                )
                + pickup_deadline_s
            ),
        )
        ev = replace(base.ev, platform_overrides=ev_overrides)
        federated = replace(
            base.federated,
            participant_platform_ids=platform_ids,
        )
        config = replace(
            base,
            master_seed=point.seed,
            paths=paths,
            dataset=dataset,
            parcel=parcel,
            simulation=simulation,
            ev=ev,
            federated=federated,
        )
        config.validate()
        return config

    def _run_baseline(
        self,
        method: str,
        prepared_point: PreparedExperimentPoint,
        seed: int,
        *,
        point: ExperimentPoint | None = None,
        progress=None,
    ) -> AlgorithmResult:
        config = prepared_point.config
        prepared = _selected_prepared(prepared_point, self.dataset_split)
        randomness = _build_runtime_randomness(config)
        common_services = _build_environment_services(
            config=config,
            prepared=prepared,
            private_random_providers=randomness.private_random_providers,
        )
        future = {
            platform_id: prepared.task_partition.datasets[
                platform_id
            ].pickup_parcels
            for platform_id in config.platform_ids
        }
        components = build_baseline_components(
            BaselineMethod.parse(method),
            config,
            prepared,
            future_parcels_by_platform=future,
            random_seed=seed,
            release_sanitizers=common_services.release_sanitizers,
            serving_quality_provider=(
                common_services.serving_quality_provider
            ),
            existing_cross_bidders=common_services.cross_bidders,
            existing_auctioneer=common_services.auctioneer,
        )
        environment = Environment.from_prepared(
            config=config,
            prepared=prepared,
            **components.environment_kwargs(),
        )
        policy_runner = None
        try:
            policy_runner = _BaselinePolicyRunner(
                platform_ids=config.platform_ids,
                cpu_workers=config.training.cpu_workers,
            )
            if (
                point is not None
                and get_preset(point.preset).pickup_deadline_s is not None
            ):
                environment.enable_pickup_terminal_stop()
            observations = environment.reset(seed)
            started = monotonic()
            max_batches = self._max_batches(config)
            series, matched, matched_parcel_ids = _empty_episode_accumulators(
                config
            )
            step_index = 0
            while not environment.done:
                nonempty = {
                    platform_id: bool(
                        observations[platform_id].waiting_pickups
                    )
                    for platform_id in config.platform_ids
                }
                actions = policy_runner.run(
                    lambda platform_id, observations=observations: components.policies[
                        platform_id
                    ].decide(
                        build_neutral_greedy_context(
                            observation=observations[platform_id],
                            config=config,
                        )
                    )
                )
                result = environment.step(actions)
                bpt = components.batch_processing_time_s_by_platform
                _consume_step(
                    result=result,
                    prepared=prepared,
                    series=series,
                    matched=matched,
                    matched_parcel_ids=matched_parcel_ids,
                    step_index=step_index,
                    bpt_by_platform={
                        platform_id: (
                            bpt[platform_id] if nonempty[platform_id] else None
                        )
                        for platform_id in config.platform_ids
                    },
                )
                _emit_batch_progress(
                    progress,
                    point=point,
                    method=method,
                    environment=environment,
                    series=series,
                    step_index=step_index,
                    max_batches=max_batches,
                    bpt_by_platform={
                        platform_id: bpt[platform_id]
                        for platform_id in config.platform_ids
                        if nonempty[platform_id]
                    },
                    wall_runtime_s=monotonic() - started,
                )
                observations = result.next_platform_observations
                step_index += 1
        finally:
            if policy_runner is not None:
                policy_runner.close()
            environment.close()
        return _algorithm_result(
            method=method,
            seed=seed,
            prepared=prepared,
            series=series,
            matched=matched,
        )

    def _run_flta(
        self,
        prepared_point: PreparedExperimentPoint,
        seed: int,
        *,
        point: ExperimentPoint | None = None,
        progress=None,
    ) -> AlgorithmResult:
        if self.checkpoint_path is None:
            return _unavailable_result(
                method="flta",
                seed=seed,
                reason="explicit FLTA checkpoint is required for numeric inference",
            )
        if not self.checkpoint_path.is_file():
            return _unavailable_result(
                method="flta",
                seed=seed,
                reason=f"selected FLTA checkpoint does not exist: {self.checkpoint_path}",
            )
        config = prepared_point.config
        prepared = _selected_prepared(prepared_point, self.dataset_split)
        profiler = PerformanceProfiler(enabled=True)
        base_services = _build_environment_services(
            config=config,
            prepared=prepared,
            private_random_providers=(
                _build_runtime_randomness(config).private_random_providers
            ),
        )
        timed_matchers = {
            platform_id: _TimedLocalMatcher(
                base_services.local_matchers[platform_id],
                platform_id,
            )
            for platform_id in config.platform_ids
        }
        try:
            runtime = build_experiment_runtime(
                config=config,
                method=ExperimentMethod.FLTA,
                checkpoint_path=self.checkpoint_path,
                checkpoint_load_mode=CheckpointLoadMode.WEIGHTS_ONLY,
                prepared_split_override=prepared,
                runtime_split=self.dataset_split,
                comparison_dataset_split=self.comparison_dataset_split,
                local_matchers_override=timed_matchers,
                performance_profiler=profiler,
            )
        except CheckpointCompatibilityError as error:
            # Checkpoint loading and tensor-shape/lineage validation happen in
            # runtime construction.  Episode errors are deliberately outside
            # this narrow boundary and continue to propagate to the caller.
            return _unavailable_result(
                method="flta",
                seed=seed,
                reason=f"FLTA checkpoint is incompatible: {error}",
            )
        trainer = runtime.trainer
        if trainer is None:
            runtime.close()
            return _unavailable_result(
                method="flta",
                seed=seed,
                reason="FLTA runtime has no inference trainer",
            )
        series, matched, matched_parcel_ids = _empty_episode_accumulators(
            config
        )
        step_index = 0
        started = monotonic()
        max_batches = self._max_batches(config)
        try:
            if (
                point is not None
                and get_preset(point.preset).pickup_deadline_s is not None
            ):
                runtime.environment.enable_pickup_terminal_stop()
            observations = trainer.start_episode(
                seed=seed,
                explore=False,
                learning=False,
            )
            while not runtime.environment.done:
                nonempty = {
                    platform_id: bool(
                        observations[platform_id].waiting_pickups
                    )
                    for platform_id in config.platform_ids
                }
                before = _profile_timings_ms(profiler)
                for matcher in timed_matchers.values():
                    matcher.reset_interval()
                training_step = trainer.step()
                after = _profile_timings_ms(profiler)
                result = training_step.joint_result
                _consume_step(
                    result=result,
                    prepared=prepared,
                    series=series,
                    matched=matched,
                    matched_parcel_ids=matched_parcel_ids,
                    step_index=step_index,
                    bpt_by_platform={
                        platform_id: (
                            (
                                max(
                                    0.0,
                                    after.get(
                                        f"local_decision:{platform_id}",
                                        0.0,
                                    )
                                    - before.get(
                                        f"local_decision:{platform_id}",
                                        0.0,
                                    ),
                                )
                                / 1000.0
                                + timed_matchers[
                                    platform_id
                                ].last_elapsed_s
                            )
                            if nonempty[platform_id]
                            else None
                        )
                        for platform_id in config.platform_ids
                    },
                )
                _emit_batch_progress(
                    progress,
                    point=point,
                    method="flta",
                    environment=runtime.environment,
                    series=series,
                    step_index=step_index,
                    max_batches=max_batches,
                    bpt_by_platform={
                        platform_id: (
                            max(
                                0.0,
                                after.get(
                                    f"local_decision:{platform_id}",
                                    0.0,
                                )
                                - before.get(
                                    f"local_decision:{platform_id}",
                                    0.0,
                                ),
                            )
                            / 1000.0
                            + timed_matchers[platform_id].last_elapsed_s
                        )
                        for platform_id in config.platform_ids
                        if nonempty[platform_id]
                    },
                    wall_runtime_s=monotonic() - started,
                )
                observations = result.next_platform_observations
                step_index += 1
            trainer.finish_episode()
        finally:
            runtime.close()
        return _algorithm_result(
            method="flta",
            seed=seed,
            prepared=prepared,
            series=series,
            matched=matched,
        )


def _profile_timings_ms(profiler: PerformanceProfiler) -> Mapping[str, float]:
    return {
        str(name): float(value)
        for name, value in dict(
            profiler.snapshot().get("timings_ms", {})
        ).items()
    }


def _selected_prepared(
    prepared_point: object,
    split: DatasetSplit,
) -> PreparedEnvironment:
    selected = getattr(prepared_point, "prepared", None)
    if isinstance(selected, PreparedEnvironment):
        if selected.dataset_split is not split:
            raise ValueError(
                "selected prepared split differs from runner dataset split"
            )
        return selected
    splits = getattr(prepared_point, "splits", None)
    if isinstance(splits, PreparedEnvironmentSplits):
        return splits.by_split[split]
    raise TypeError("prepared point has no selected PreparedEnvironment")


def _emit_batch_progress(
    progress,
    *,
    point: ExperimentPoint | None,
    method: str,
    environment: Environment,
    series: Mapping[str, list[PlatformMetricSample]],
    step_index: int,
    max_batches: int,
    bpt_by_platform: Mapping[str, float],
    wall_runtime_s: float,
) -> None:
    """Emit one immutable structured event after a physical Environment step."""

    if progress is None:
        return
    snapshot = environment.pickup_progress_snapshot
    batch_number = step_index + 1
    percentage = min(100.0, 100.0 * batch_number / max_batches)
    op = fsum(
        sample.local_profit
        + sample.origin_cross_profit
        + sample.serving_cross_profit
        for samples in series.values()
        for sample in (samples[-1:] if samples else ())
    )
    total = snapshot.total
    progress(
        BatchProgressEvent(
            simulated_time_s=environment.current_time_s,
            batch_number=batch_number,
            max_batches=max_batches,
            percentage=percentage,
            matched=snapshot.assigned,
            expired=snapshot.expired,
            total=total,
            local_waiting=snapshot.waiting,
            cross_pool=snapshot.cross_pool,
            cumulative_failed_cross_attempts=(
                environment.cumulative_failed_cross_attempts
            ),
            op=op,
            ar=(snapshot.assigned / total if total else 0.0),
            bpt_by_platform=MappingProxyType(
                {
                    platform_id: float(value)
                    for platform_id, value in bpt_by_platform.items()
                }
            ),
            wall_runtime_s=max(0.0, float(wall_runtime_s)),
        )
    )


def _empty_episode_accumulators(config: ExperimentConfig):
    return (
        {
            platform_id: []
            for platform_id in config.platform_ids
        },
        {platform_id: 0 for platform_id in config.platform_ids},
        {platform_id: set() for platform_id in config.platform_ids},
    )


def _consume_step(
    *,
    result,
    prepared,
    series: dict[str, list[PlatformMetricSample]],
    matched: dict[str, int],
    matched_parcel_ids: dict[str, set[str]],
    step_index: int,
    bpt_by_platform: Mapping[str, float | None],
) -> None:
    for platform_id, platform_result in result.platform_results.items():
        previous = series[platform_id][-1] if series[platform_id] else None
        current_fare = 0.0 if previous is None else previous.matched_success_fare
        ledger = platform_result.ledger_delta
        local = (0.0 if previous is None else previous.local_profit) + (
            ledger.local_utility_amount
        )
        origin = (
            0.0 if previous is None else previous.origin_cross_profit
        ) + ledger.origin_cross_utility_amount
        serving = (
            0.0 if previous is None else previous.serving_cross_profit
        ) + ledger.serving_cross_utility_amount
        fare_by_parcel_id = {
            getattr(parcel, "parcel_id", parcel): float(
                getattr(parcel, "fare_amount", 0.0)
            )
            for parcel in prepared.task_partition.datasets[
                platform_id
            ].pickup_parcels
        }
        for outcome in platform_result.decision_outcomes:
            if (
                outcome.outcome_code
                in {
                    DecisionOutcomeCode.LOCAL_COMMITTED,
                    DecisionOutcomeCode.CROSS_COMMITTED,
                }
                and outcome.parcel_id not in matched_parcel_ids[platform_id]
            ):
                matched_parcel_ids[platform_id].add(outcome.parcel_id)
                matched[platform_id] += 1
                current_fare += fare_by_parcel_id.get(outcome.parcel_id, 0.0)
        total_orders = len(
            prepared.task_partition.datasets[platform_id].pickup_parcels
        )
        series[platform_id].append(
            PlatformMetricSample(
                timestamp_s=float(
                    platform_result.next_observation.frame.current_time_s
                ),
                step_index=step_index,
                total_profit=fsum((local, origin, serving)),
                local_profit=local,
                origin_cross_profit=origin,
                serving_cross_profit=serving,
                matched_orders=matched[platform_id],
                total_orders=total_orders,
                batch_processing_time_s=bpt_by_platform[platform_id],
                matched_success_fare=current_fare,
            )
        )


def _algorithm_result(
    *,
    method: str,
    seed: int,
    prepared,
    series: Mapping[str, list[PlatformMetricSample]],
    matched: Mapping[str, int],
) -> AlgorithmResult:
    total_orders = sum(
        len(dataset.pickup_parcels)
        for dataset in prepared.task_partition.datasets.values()
    )
    return AlgorithmResult(
        method=method,
        platform_series=MappingProxyType(
            {
                platform_id: tuple(samples)
                for platform_id, samples in series.items()
            }
        ),
        matched_orders=sum(matched.values()),
        total_orders=total_orders,
        metadata={
            "seed": seed,
            "dataset_split": prepared.dataset_split.value,
            "prepared_fingerprint": prepared.prepared_fingerprint,
            "partition_fingerprint": (
                prepared.task_partition.manifest.fingerprint
            ),
        },
    )


def _unavailable_result(
    *,
    method: str,
    seed: int,
    reason: str,
) -> AlgorithmResult:
    """Return an explicit non-numeric result for a skipped method."""
    return AlgorithmResult(
        method=method,
        platform_series={},
        metadata={"seed": seed},
        status="unavailable",
        reason=reason,
    )


def create_runner() -> ChengduPointRunner:
    """Default factory retained for ``--runner-module`` integrations."""

    return ChengduPointRunner()


__all__ = ("ChengduPointRunner", "PreparedExperimentPoint", "create_runner")
