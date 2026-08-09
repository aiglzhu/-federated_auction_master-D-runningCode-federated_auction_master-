"""Measure bounded production workloads without weakening semantics.

The benchmark runs explicit four-platform tiny/medium profiles. It observes
runtime calls and reports context-bound metrics. It preserves the selected
mode's route, privacy, federation, and synchronous-barrier semantics.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence, Set
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, fields, is_dataclass, replace
from hashlib import sha256
from io import StringIO
import json
from math import ceil, floor, isfinite
import os
from pathlib import Path
import platform
from statistics import mean, median
import sys
from time import perf_counter
from types import MappingProxyType
from typing import Any

import torch

try:
    import resource
except ModuleNotFoundError:  # Windows does not provide the Unix module.
    resource = None


_SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOURCE_ROOT))


from artifact_schema import source_control_provenance  # noqa: E402
from config import (  # noqa: E402
    DatasetSplit,
    ExperimentConfig,
    smoke_experiment_config,
)
from env.utils.GraphUtils import RoadNetwork  # noqa: E402
from env.utils.RouteUtils import (  # noqa: E402
    InsertionPlanner,
    RouteProjector,
)
from env.utils.SettlementUtils import SettlementEngine  # noqa: E402
from flta.DDQN import PrivateDDQNAgent  # noqa: E402
from flta.FederatedLearning import FederatedClient  # noqa: E402
from training.Experiment import (  # noqa: E402
    ExperimentMethod,
    RunMode,
    build_experiment_runtime,
    execute_experiment,
)
from training.Trainer import MultiPlatformTrainer  # noqa: E402


BENCHMARK_REPORT_SCHEMA_VERSION = 2
_TIMING_METRIC_NAMES = (
    "step_wall",
    "ddqn_inference",
    "ddqn_update",
    "route_projection",
    "federation_serialization",
    "federation_masking",
)


@dataclass(frozen=True, slots=True, kw_only=True)
class BenchmarkProfile:
    """One explicit, bounded production benchmark workload."""

    schema_version: int
    name: str
    platform_count: int
    pickup_tasks_per_platform: int
    dropoff_tasks_per_platform: int
    vehicles_per_platform: int
    active_regions_per_platform: int
    simulation_duration_s: int
    step_size_s: int
    training_episodes: int
    evaluation_interval_episodes: int
    checkpoint_interval_episodes: int
    federation_interval_episodes: int

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("unsupported benchmark profile schema")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("benchmark profile name must be non-empty")
        for name in (
            "platform_count",
            "pickup_tasks_per_platform",
            "dropoff_tasks_per_platform",
            "vehicles_per_platform",
            "active_regions_per_platform",
            "simulation_duration_s",
            "step_size_s",
            "training_episodes",
            "evaluation_interval_episodes",
            "checkpoint_interval_episodes",
            "federation_interval_episodes",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"benchmark profile {name} must be a positive integer"
                )
        if self.platform_count < 2:
            raise ValueError(
                "benchmark profile requires at least two platforms"
            )
        if self.simulation_duration_s % self.step_size_s != 0:
            raise ValueError(
                "benchmark duration must be divisible by step size"
            )

    def to_dict(self) -> dict[str, int | str]:
        return {
            field.name: getattr(self, field.name)
            for field in fields(self)
        }


_BENCHMARK_PROFILES = MappingProxyType(
    {
        "tiny-v1": BenchmarkProfile(
            schema_version=1,
            name="tiny-v1",
            platform_count=4,
            pickup_tasks_per_platform=12,
            dropoff_tasks_per_platform=12,
            vehicles_per_platform=5,
            active_regions_per_platform=5,
            simulation_duration_s=15 * 60,
            step_size_s=30,
            training_episodes=2,
            evaluation_interval_episodes=2,
            checkpoint_interval_episodes=2,
            federation_interval_episodes=2,
        ),
        "medium-v1": BenchmarkProfile(
            schema_version=1,
            name="medium-v1",
            platform_count=4,
            pickup_tasks_per_platform=24,
            dropoff_tasks_per_platform=24,
            vehicles_per_platform=10,
            active_regions_per_platform=10,
            simulation_duration_s=20 * 60,
            step_size_s=30,
            training_episodes=4,
            evaluation_interval_episodes=4,
            checkpoint_interval_episodes=4,
            federation_interval_episodes=2,
        ),
    }
)


def benchmark_profile(name: str) -> BenchmarkProfile:
    """Resolve one named profile without a dynamic registry."""

    try:
        return _BENCHMARK_PROFILES[name]
    except (KeyError, TypeError) as error:
        raise ValueError(f"unknown benchmark profile: {name!r}") from error


def profile_config(
    *,
    profile: BenchmarkProfile,
    output_root: Path,
) -> ExperimentConfig:
    """Apply every workload dimension to the production smoke config."""

    if not isinstance(profile, BenchmarkProfile):
        raise TypeError("profile must be a BenchmarkProfile")
    base = smoke_experiment_config(output_root=Path(output_root))
    config = replace(
        base,
        dataset=replace(
            base.dataset,
            max_source_records=max(
                base.dataset.max_source_records,
                profile.platform_count
                * (
                    profile.pickup_tasks_per_platform
                    + profile.dropoff_tasks_per_platform
                )
                * 20,
            ),
            pickup_count_per_platform=(
                profile.pickup_tasks_per_platform
            ),
            dropoff_count_per_platform=(
                profile.dropoff_tasks_per_platform
            ),
            active_regions_per_platform=(
                profile.active_regions_per_platform
            ),
            pickup_window_duration_s=(
                profile.simulation_duration_s
                - base.parcel.pickup_deadline_max_s
            ),
            dropoff_window_duration_s=(
                profile.simulation_duration_s
                - base.parcel.pickup_deadline_max_s
            ),
        ),
        ev=replace(
            base.ev,
            vehicles_per_platform=profile.vehicles_per_platform,
        ),
        routing=replace(
            base.routing,
            candidate_ev_limit=profile.vehicles_per_platform,
        ),
        simulation=replace(
            base.simulation,
            platform_num=profile.platform_count,
            end_time_s=(
                base.simulation.start_time_s
                + profile.simulation_duration_s
            ),
            step_size_s=profile.step_size_s,
        ),
        federated=replace(
            base.federated,
            round_interval_episodes=(
                profile.federation_interval_episodes
            ),
        ),
        training=replace(
            base.training,
            total_episodes=profile.training_episodes,
            max_steps_per_episode=(
                profile.simulation_duration_s
                // profile.step_size_s
            ),
            checkpoint_interval_episodes=(
                profile.checkpoint_interval_episodes
            ),
            evaluation_interval_episodes=(
                profile.evaluation_interval_episodes
            ),
        ),
    )
    config.validate()
    return config


@dataclass(frozen=True, slots=True, kw_only=True)
class TimingSummary:
    """Stable millisecond distribution for one measured operation."""

    sample_count: int
    total_ms: float
    mean_ms: float
    median_ms: float
    p95_ms: float

    def __post_init__(self) -> None:
        if (
            not isinstance(self.sample_count, int)
            or isinstance(self.sample_count, bool)
            or self.sample_count < 0
        ):
            raise ValueError("sample_count must be a non-negative integer")
        for name in ("total_ms", "mean_ms", "median_ms", "p95_ms"):
            value = float(getattr(self, name))
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")

    @classmethod
    def from_seconds(
        cls,
        samples_s: Sequence[float],
    ) -> TimingSummary:
        samples_ms = tuple(float(value) * 1_000.0 for value in samples_s)
        if any(not isfinite(value) or value < 0 for value in samples_ms):
            raise ValueError("timing samples must be finite and non-negative")
        if not samples_ms:
            return cls(
                sample_count=0,
                total_ms=0.0,
                mean_ms=0.0,
                median_ms=0.0,
                p95_ms=0.0,
            )
        return cls(
            sample_count=len(samples_ms),
            total_ms=sum(samples_ms),
            mean_ms=mean(samples_ms),
            median_ms=median(samples_ms),
            p95_ms=_percentile(samples_ms, 0.95),
        )

    def to_dict(self) -> dict[str, int | float]:
        return {
            "sample_count": self.sample_count,
            "total_ms": self.total_ms,
            "mean_ms": self.mean_ms,
            "median_ms": self.median_ms,
            "p95_ms": self.p95_ms,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class PerformanceReport:
    """Task-25 metrics plus explicit semantic coverage guards."""

    shortest_path_cache_hits: int
    shortest_path_cache_misses: int
    insertion_candidate_peak: int
    insertion_candidate_limit: int | None
    truth_kernel_revalidation_count: int
    step_wall_time: TimingSummary
    ddqn_update_time: TimingSummary
    federation_serialization_time: TimingSummary
    federation_masking_time: TimingSummary
    dataset_memory_bytes: int
    joint_step_count: int
    clock_advance_count: int
    federation_commit_count: int
    semantic_guards: Mapping[str, bool]
    ddqn_inference_time: TimingSummary = field(
        default_factory=lambda: TimingSummary.from_seconds(())
    )
    route_projection_time: TimingSummary = field(
        default_factory=lambda: TimingSummary.from_seconds(())
    )
    decision_count: int = 0
    transition_count: int = 0
    route_projection_count: int = 0
    route_projection_stop_count: int = 0
    insertion_enumeration_count: int = 0
    insertion_candidate_total: int = 0
    shortest_distance_query_count: int = 0
    truth_revalidation_counts: Mapping[str, int] = field(
        default_factory=dict
    )
    process_rss_peak_bytes: int = 0
    cuda_peak_allocated_bytes: int | None = None
    cuda_peak_reserved_bytes: int | None = None
    profile: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    source_control: Mapping[str, Any] = field(default_factory=dict)
    config_fingerprint: str | None = None
    data_fingerprint: str | None = None
    context_fingerprint: str | None = None
    platform_ids: tuple[str, ...] = ()
    structural_fingerprint: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "shortest_path_cache_hits",
            "shortest_path_cache_misses",
            "insertion_candidate_peak",
            "truth_kernel_revalidation_count",
            "dataset_memory_bytes",
            "joint_step_count",
            "clock_advance_count",
            "federation_commit_count",
            "decision_count",
            "transition_count",
            "route_projection_count",
            "route_projection_stop_count",
            "insertion_enumeration_count",
            "insertion_candidate_total",
            "shortest_distance_query_count",
            "process_rss_peak_bytes",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer")
        if self.insertion_candidate_limit is not None and (
            not isinstance(self.insertion_candidate_limit, int)
            or isinstance(self.insertion_candidate_limit, bool)
            or self.insertion_candidate_limit <= 0
        ):
            raise ValueError(
                "insertion_candidate_limit must be positive or None"
            )
        for name in (
            "step_wall_time",
            "ddqn_inference_time",
            "ddqn_update_time",
            "route_projection_time",
            "federation_serialization_time",
            "federation_masking_time",
        ):
            if not isinstance(getattr(self, name), TimingSummary):
                raise TypeError(f"{name} must be a TimingSummary")
        guards = dict(sorted(self.semantic_guards.items()))
        if any(
            not isinstance(name, str)
            or not name
            or not isinstance(enabled, bool)
            for name, enabled in guards.items()
        ):
            raise ValueError("semantic guards require named bool values")
        object.__setattr__(
            self,
            "semantic_guards",
            MappingProxyType(guards),
        )
        truth_counts = dict(
            sorted(self.truth_revalidation_counts.items())
        )
        expected_truth_names = {
            "_revalidate_or_replan",
            "_best_option_across_vehicles",
        }
        if truth_counts:
            if set(truth_counts) != expected_truth_names or any(
                type(value) is not int or value < 0
                for value in truth_counts.values()
            ):
                raise ValueError(
                    "truth revalidation counts have an invalid schema"
                )
            if sum(truth_counts.values()) != (
                self.truth_kernel_revalidation_count
            ):
                raise ValueError(
                    "truth revalidation counts do not reconcile"
                )
        object.__setattr__(
            self,
            "truth_revalidation_counts",
            MappingProxyType(truth_counts),
        )
        for name in (
            "cuda_peak_allocated_bytes",
            "cuda_peak_reserved_bytes",
        ):
            value = getattr(self, name)
            if value is not None and (
                type(value) is not int or value < 0
            ):
                raise ValueError(
                    f"{name} must be a non-negative integer or null"
                )
        for name in ("profile", "provenance", "source_control"):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise TypeError(f"{name} must be a mapping")
            object.__setattr__(
                self,
                name,
                MappingProxyType(dict(value)),
            )
        ordered_platform_ids = tuple(sorted(self.platform_ids))
        if any(
            not isinstance(platform_id, str) or not platform_id
            for platform_id in ordered_platform_ids
        ):
            raise ValueError("platform IDs must be non-empty strings")
        object.__setattr__(self, "platform_ids", ordered_platform_ids)
        for name in (
            "config_fingerprint",
            "data_fingerprint",
            "context_fingerprint",
            "structural_fingerprint",
        ):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, str)
                or len(value) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in value
                )
            ):
                raise ValueError(f"{name} must be a SHA-256 or null")

    @property
    def shortest_path_cache_hit_rate(self) -> float:
        query_count = (
            self.shortest_path_cache_hits
            + self.shortest_path_cache_misses
        )
        return (
            self.shortest_path_cache_hits / query_count
            if query_count
            else 0.0
        )

    def validate_semantics(self) -> None:
        required_guards = {"feasibility", "privacy", "barrier"}
        if (
            not required_guards.issubset(self.semantic_guards)
            or not all(
                self.semantic_guards[name] for name in required_guards
            )
        ):
            raise RuntimeError(
                "benchmark did not exercise every protected semantic boundary"
            )
        if (
            self.insertion_candidate_limit is not None
            and self.insertion_candidate_peak
            > self.insertion_candidate_limit
        ):
            raise RuntimeError("insertion candidate cap was exceeded")
        if self.joint_step_count != self.clock_advance_count:
            raise RuntimeError("step barrier and global clock diverged")
        required_counts = {
            "shortest_path_cache_queries": (
                self.shortest_path_cache_hits
                + self.shortest_path_cache_misses
            ),
            "truth_kernel_revalidation_count": (
                self.truth_kernel_revalidation_count
            ),
            "truth_revalidation_counts": len(self.truth_revalidation_counts),
            "dataset_memory_bytes": self.dataset_memory_bytes,
            "decision_count": self.decision_count,
            "transition_count": self.transition_count,
            "route_projection_count": self.route_projection_count,
            "insertion_enumeration_count": self.insertion_enumeration_count,
            "shortest_distance_query_count": (
                self.shortest_distance_query_count
            ),
            "process_rss_peak_bytes": self.process_rss_peak_bytes,
            "federation_commit_count": self.federation_commit_count,
        }
        required_timings = {
            "step_wall_time": self.step_wall_time,
            "ddqn_inference_time": self.ddqn_inference_time,
            "ddqn_update_time": self.ddqn_update_time,
            "route_projection_time": self.route_projection_time,
            "federation_serialization_time": (
                self.federation_serialization_time
            ),
        }
        missing_metrics = tuple(
            name for name, value in required_counts.items() if value == 0
        ) + tuple(
            name
            for name, summary in required_timings.items()
            if summary.sample_count == 0
        )
        if missing_metrics:
            raise RuntimeError(
                "benchmark workload did not cover Task-25 metrics: "
                + ", ".join(missing_metrics)
            )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": BENCHMARK_REPORT_SCHEMA_VERSION,
            "shortest_path_cache": {
                "hits": self.shortest_path_cache_hits,
                "misses": self.shortest_path_cache_misses,
                "hit_rate": self.shortest_path_cache_hit_rate,
            },
            "insertion_candidates": {
                "peak": self.insertion_candidate_peak,
                "limit": self.insertion_candidate_limit,
            },
            "truth_kernel": {
                "revalidation_count": (
                    self.truth_kernel_revalidation_count
                ),
                "by_method": dict(self.truth_revalidation_counts),
            },
            "timings_ms": {
                "step_wall": self.step_wall_time.to_dict(),
                "ddqn_inference": self.ddqn_inference_time.to_dict(),
                "ddqn_update": self.ddqn_update_time.to_dict(),
                "route_projection": (
                    self.route_projection_time.to_dict()
                ),
                "federation_serialization": (
                    self.federation_serialization_time.to_dict()
                ),
                "federation_masking": (
                    self.federation_masking_time.to_dict()
                ),
            },
            "dataset_memory": {
                "deep_size_bytes": self.dataset_memory_bytes,
            },
            "memory": {
                "process_rss_peak_bytes": self.process_rss_peak_bytes,
                "cuda_peak_allocated_bytes": (
                    self.cuda_peak_allocated_bytes
                ),
                "cuda_peak_reserved_bytes": (
                    self.cuda_peak_reserved_bytes
                ),
            },
            "work_counts": {
                "decisions": self.decision_count,
                "transitions": self.transition_count,
                "route_projections": self.route_projection_count,
                "route_projection_stops": (
                    self.route_projection_stop_count
                ),
                "insertion_enumerations": (
                    self.insertion_enumeration_count
                ),
                "insertion_candidates_returned": (
                    self.insertion_candidate_total
                ),
                "shortest_distance_queries": (
                    self.shortest_distance_query_count
                ),
            },
            "barrier_counts": {
                "joint_steps": self.joint_step_count,
                "clock_advances": self.clock_advance_count,
                "federation_commits": self.federation_commit_count,
            },
            "semantic_guards": dict(self.semantic_guards),
        }
        if self.profile:
            payload["profile"] = dict(self.profile)
        if self.provenance:
            payload["provenance"] = _plain_json_value(self.provenance)
        if self.source_control:
            payload["source_control"] = dict(self.source_control)
        if self.config_fingerprint is not None:
            payload["config_fingerprint"] = self.config_fingerprint
        if self.data_fingerprint is not None:
            payload["data_fingerprint"] = self.data_fingerprint
        if self.context_fingerprint is not None:
            payload["context_fingerprint"] = self.context_fingerprint
        if self.platform_ids:
            payload["platform_ids"] = list(self.platform_ids)
        if self.structural_fingerprint is not None:
            payload["structural_semantic_fingerprint_v1"] = (
                self.structural_fingerprint
            )
            payload["structural_semantic_fingerprint_scope"] = {
                "includes": [
                    "profile",
                    "config_fingerprint",
                    "data_fingerprint",
                    "platform_ids",
                    "barrier_counts",
                    "stable_process_audit_counts",
                ],
                "excludes": [
                    "timings",
                    "memory",
                    "route_call_counts",
                    "dp_bid_noise",
                    "winner",
                    "payment",
                    "reward",
                    "masking_tokens",
                ],
                "full_trajectory_requires": (
                    "CP-204 research_reproducible mode"
                ),
            }
        return payload


class RuntimeProbe(AbstractContextManager["RuntimeProbe"]):
    """Temporarily time production calls and restore every class method."""

    def __init__(self) -> None:
        self.step_seconds: list[float] = []
        self.ddqn_inference_seconds: list[float] = []
        self.ddqn_update_seconds: list[float] = []
        self.route_projection_seconds: list[float] = []
        self.federation_serialization_seconds: list[float] = []
        self.federation_masking_seconds: list[float] = []
        self.insertion_candidate_counts: list[int] = []
        self.decision_count = 0
        self.transition_count = 0
        self.route_projection_count = 0
        self.route_projection_stop_count = 0
        self.insertion_enumeration_count = 0
        self.shortest_distance_query_count = 0
        self.truth_revalidation_counts = {
            "_revalidate_or_replan": 0,
            "_best_option_across_vehicles": 0,
        }
        self._originals: list[tuple[type[Any], str, Any]] = []

    @property
    def truth_kernel_revalidation_count(self) -> int:
        return sum(self.truth_revalidation_counts.values())

    def __enter__(self) -> RuntimeProbe:
        probe = self

        original_step = MultiPlatformTrainer.step

        def measured_step(
            trainer: MultiPlatformTrainer,
        ) -> Any:
            started = perf_counter()
            try:
                return original_step(trainer)
            finally:
                probe.step_seconds.append(perf_counter() - started)

        self._replace(MultiPlatformTrainer, "step", measured_step)

        original_select_action = PrivateDDQNAgent.select_action

        def measured_select_action(
            agent: PrivateDDQNAgent,
            **kwargs: Any,
        ) -> Any:
            started = perf_counter()
            try:
                return original_select_action(agent, **kwargs)
            finally:
                probe.ddqn_inference_seconds.append(
                    perf_counter() - started
                )
                probe.decision_count += 1

        self._replace(
            PrivateDDQNAgent,
            "select_action",
            measured_select_action,
        )

        original_select_actions_batch = (
            PrivateDDQNAgent.select_actions_batch
        )

        def measured_select_actions_batch(
            agent: PrivateDDQNAgent,
            states: tuple[Any, ...],
            *,
            explore: bool,
        ) -> Any:
            started = perf_counter()
            try:
                return original_select_actions_batch(
                    agent,
                    states,
                    explore=explore,
                )
            finally:
                probe.ddqn_inference_seconds.append(
                    perf_counter() - started
                )
                probe.decision_count += len(states)

        self._replace(
            PrivateDDQNAgent,
            "select_actions_batch",
            measured_select_actions_batch,
        )

        original_remember_batches = PrivateDDQNAgent.remember_batches

        def counted_remember_batches(
            agent: PrivateDDQNAgent,
            batches: tuple[Any, ...],
        ) -> Any:
            result = original_remember_batches(agent, batches)
            probe.transition_count += sum(
                len(batch.items) for batch in batches
            )
            return result

        self._replace(
            PrivateDDQNAgent,
            "remember_batches",
            counted_remember_batches,
        )

        original_optimize = PrivateDDQNAgent.optimize

        def measured_optimize(agent: PrivateDDQNAgent) -> Any:
            started = perf_counter()
            result = original_optimize(agent)
            elapsed = perf_counter() - started
            if result is not None:
                probe.ddqn_update_seconds.append(elapsed)
            return result

        self._replace(PrivateDDQNAgent, "optimize", measured_optimize)

        original_project = RouteProjector.project

        def measured_project(
            projector: RouteProjector,
            **kwargs: Any,
        ) -> Any:
            started = perf_counter()
            try:
                result = original_project(projector, **kwargs)
            finally:
                probe.route_projection_seconds.append(
                    perf_counter() - started
                )
                probe.route_projection_count += 1
            if result is not None:
                probe.route_projection_stop_count += len(
                    result.route_stops
                )
            return result

        self._replace(RouteProjector, "project", measured_project)

        original_shortest_distance = RoadNetwork.shortest_distance_m

        def counted_shortest_distance(
            network: RoadNetwork,
            source_node_id: str,
            target_node_id: str,
        ) -> float:
            probe.shortest_distance_query_count += 1
            return original_shortest_distance(
                network,
                source_node_id,
                target_node_id,
            )

        self._replace(
            RoadNetwork,
            "shortest_distance_m",
            counted_shortest_distance,
        )

        original_enumerate = InsertionPlanner.enumerate_feasible

        def measured_enumerate(
            planner: InsertionPlanner,
            **kwargs: Any,
        ) -> Any:
            result = original_enumerate(planner, **kwargs)
            probe.insertion_enumeration_count += 1
            probe.insertion_candidate_counts.append(len(result))
            return result

        self._replace(
            InsertionPlanner,
            "enumerate_feasible",
            measured_enumerate,
        )

        for method_name in (
            "_revalidate_or_replan",
            "_best_option_across_vehicles",
        ):
            original = getattr(SettlementEngine, method_name)

            def counted(
                engine: SettlementEngine,
                _original: Any = original,
                _method_name: str = method_name,
                **kwargs: Any,
            ) -> Any:
                probe.truth_revalidation_counts[_method_name] += 1
                return _original(engine, **kwargs)

            self._replace(SettlementEngine, method_name, counted)

        original_mask = FederatedClient._mask_weighted_delta

        def measured_mask(
            client: FederatedClient,
            **kwargs: Any,
        ) -> Any:
            started = perf_counter()
            try:
                return original_mask(client, **kwargs)
            finally:
                probe.federation_masking_seconds.append(
                    perf_counter() - started
                )

        self._replace(
            FederatedClient,
            "_mask_weighted_delta",
            measured_mask,
        )

        original_build_update = FederatedClient.build_update

        def measured_build_update(
            client: FederatedClient,
            authorization: Any = None,
        ) -> Any:
            mask_before = sum(probe.federation_masking_seconds)
            started = perf_counter()
            result = original_build_update(client, authorization)
            elapsed = perf_counter() - started
            mask_elapsed = (
                sum(probe.federation_masking_seconds) - mask_before
            )
            probe.federation_serialization_seconds.append(
                max(0.0, elapsed - mask_elapsed)
            )
            return result

        self._replace(
            FederatedClient,
            "build_update",
            measured_build_update,
        )
        return self

    def __exit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        del exc_type, exc_value, traceback
        for owner, name, original in reversed(self._originals):
            setattr(owner, name, original)
        self._originals.clear()

    def _replace(
        self,
        owner: type[Any],
        name: str,
        replacement: Any,
    ) -> None:
        self._originals.append((owner, name, getattr(owner, name)))
        setattr(owner, name, replacement)


_RuntimeProbe = RuntimeProbe


def deep_size_bytes(value: object) -> int:
    """Estimate retained bytes recursively while counting shared objects once."""

    seen: set[int] = set()

    def visit(item: object) -> int:
        identity = id(item)
        if identity in seen:
            return 0
        seen.add(identity)
        size = sys.getsizeof(item)
        if isinstance(item, Mapping):
            return size + sum(
                visit(key) + visit(child)
                for key, child in item.items()
            )
        if isinstance(item, (Sequence, Set)) and not isinstance(
            item,
            (str, bytes, bytearray),
        ):
            return size + sum(visit(child) for child in item)
        if is_dataclass(item) and not isinstance(item, type):
            return size + sum(
                visit(getattr(item, field.name))
                for field in fields(item)
            )
        return size

    return visit(value)


def safe_provenance() -> dict[str, Any]:
    """Return machine/software facts without host, user, or path identity."""

    cuda_available = bool(torch.cuda.is_available())
    device_name: str | None = None
    if cuda_available:
        try:
            device_name = str(torch.cuda.get_device_name(0))
        except (AssertionError, RuntimeError):
            device_name = None
    return {
        "machine": {
            "os_family": platform.system(),
            "os_release": platform.release(),
            "architecture": platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "software": {
            "python_implementation": platform.python_implementation(),
            "python_version": (
                f"{sys.version_info.major}."
                f"{sys.version_info.minor}."
                f"{sys.version_info.micro}"
            ),
            "pytorch_version": str(torch.__version__),
            "cuda_available": cuda_available,
            "cuda_runtime_version": torch.version.cuda,
            "cuda_device_name": device_name,
        },
    }


def canonical_fingerprint(value: object) -> str:
    """Hash canonical JSON content, independent of mapping iteration order."""

    encoded = json.dumps(
        _plain_json_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def structural_semantic_fingerprint_v1(
    payload: Mapping[str, Any],
) -> str:
    """Hash stable workload/barrier structure, not secure random outcomes.

    Timings, memory, route-call counts, DP bids/noise, winners, payments,
    rewards, and masking tokens are intentionally outside this fingerprint.
    CP-204 introduces the research RNG mode needed for a full trajectory
    fingerprint.
    """

    if not isinstance(payload, Mapping):
        raise TypeError("structural payload must be a mapping")
    barrier_counts = payload.get("barrier_counts", {})
    if not isinstance(barrier_counts, Mapping):
        raise TypeError("barrier_counts must be a mapping")
    process_audit = payload.get("process_audit", {})
    if not isinstance(process_audit, Mapping):
        raise TypeError("process_audit must be a mapping")
    stable_audit_names = (
        "episode_count",
        "joint_step_count",
        "clock_advance_count",
        "federation_commit_count",
    )
    structure = {
        "schema": "structural-semantic-fingerprint-v1",
        "profile": payload.get("profile"),
        "config_fingerprint": payload.get("config_fingerprint"),
        "data_fingerprint": payload.get("data_fingerprint"),
        "platform_ids": sorted(payload.get("platform_ids", ())),
        "barrier_counts": dict(barrier_counts),
        "process_audit": {
            name: process_audit[name]
            for name in stable_audit_names
            if name in process_audit
        },
    }
    return canonical_fingerprint(structure)


def aggregate_repeated_reports(
    reports: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate at least five independent runs with matching semantics."""

    copied = tuple(_plain_json_value(report) for report in reports)
    if len(copied) < 5:
        raise ValueError("repeated benchmark requires at least five runs")
    for report in copied:
        _validate_timing_metric_schema(report)
    fingerprints = {
        report.get("structural_semantic_fingerprint_v1")
        for report in copied
    }
    if len(fingerprints) != 1 or None in fingerprints:
        raise ValueError(
            "structural semantic fingerprint differs across runs"
        )
    contexts = {
        report.get("context_fingerprint")
        for report in copied
    }
    if len(contexts) != 1 or None in contexts:
        raise ValueError("benchmark context differs across runs")

    timing_names = tuple(
        sorted(copied[0].get("timings_ms", {}))
    )
    aggregate: dict[str, dict[str, float]] = {}
    timing_payload: dict[str, dict[str, float]] = {}
    for timing_name in timing_names:
        total_values = tuple(
            float(report["timings_ms"][timing_name]["total_ms"])
            for report in copied
        )
        p95_values = tuple(
            float(report["timings_ms"][timing_name]["p95_ms"])
            for report in copied
        )
        aggregate[
            f"timings_ms.{timing_name}.total_ms"
        ] = _run_distribution(total_values)
        aggregate[
            f"timings_ms.{timing_name}.p95_ms"
        ] = _run_distribution(p95_values)
        timing_payload[timing_name] = {
            "total_ms": median(total_values),
            "p95_ms": _percentile(p95_values, 0.95),
        }

    result: dict[str, Any] = {
        "schema_version": BENCHMARK_REPORT_SCHEMA_VERSION,
        "repetition_count": len(copied),
        "structural_semantic_fingerprint_v1": next(
            iter(fingerprints)
        ),
        "context_fingerprint": next(iter(contexts)),
        "aggregate": aggregate,
        "timings_ms": timing_payload,
        "runs": list(copied),
    }
    for name in (
        "profile",
        "provenance",
        "source_control",
        "config_fingerprint",
        "data_fingerprint",
    ):
        if name in copied[0]:
            result[name] = copied[0][name]
    if "shortest_path_cache" in copied[0]:
        hit_rates = tuple(
            float(report["shortest_path_cache"]["hit_rate"])
            for report in copied
        )
        result["shortest_path_cache"] = {
            "hit_rate": median(hit_rates),
        }
        aggregate["shortest_path_cache.hit_rate"] = (
            _run_distribution(hit_rates)
        )
    if "dataset_memory" in copied[0]:
        memory_values = tuple(
            float(report["dataset_memory"]["deep_size_bytes"])
            for report in copied
        )
        result["dataset_memory"] = {
            "deep_size_bytes": median(memory_values),
        }
        aggregate["dataset_memory.deep_size_bytes"] = (
            _run_distribution(memory_values)
        )
    return result


def validate_baseline_context(
    *,
    current: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> None:
    """Reject absolute timing comparisons across different contexts."""

    current_fingerprint = current.get("context_fingerprint")
    baseline_fingerprint = baseline.get("context_fingerprint")
    if (
        not isinstance(current_fingerprint, str)
        or not isinstance(baseline_fingerprint, str)
        or current_fingerprint != baseline_fingerprint
    ):
        raise ValueError("baseline context does not match current benchmark")


def _validate_timing_metric_schema(
    report: Mapping[str, Any],
) -> None:
    if (
        type(report.get("schema_version")) is not int
        or report["schema_version"]
        != BENCHMARK_REPORT_SCHEMA_VERSION
    ):
        raise ValueError("unsupported benchmark report schema")
    timings = report.get("timings_ms")
    if (
        not isinstance(timings, Mapping)
        or set(timings) != set(_TIMING_METRIC_NAMES)
    ):
        raise ValueError("benchmark timing metric schema differs")
    for name in _TIMING_METRIC_NAMES:
        summary = timings[name]
        if (
            not isinstance(summary, Mapping)
            or "total_ms" not in summary
            or "p95_ms" not in summary
        ):
            raise ValueError("benchmark timing metric schema differs")


def _plain_json_value(value: object) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _plain_json_value(child)
            for key, child in sorted(
                value.items(),
                key=lambda item: str(item[0]),
            )
        }
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _plain_json_value(
                getattr(value, field.name)
            )
            for field in fields(value)
        }
    if isinstance(value, (set, frozenset)):
        children = tuple(_plain_json_value(child) for child in value)
        return sorted(
            children,
            key=lambda child: json.dumps(
                child,
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
    if isinstance(value, Sequence) and not isinstance(
        value,
        (str, bytes, bytearray),
    ):
        return [_plain_json_value(child) for child in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(
        f"value of type {type(value).__name__} is not JSON-safe"
    )


def _run_distribution(values: Sequence[float]) -> dict[str, float]:
    copied = tuple(float(value) for value in values)
    if not copied or any(
        not isfinite(value) or value < 0 for value in copied
    ):
        raise ValueError(
            "run-level samples must be finite and non-negative"
        )
    return {
        "median": median(copied),
        "p95": _percentile(copied, 0.95),
    }


def _file_digest(path: Path) -> dict[str, str | int]:
    digest = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return {
        "name": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def _data_fingerprint(
    *,
    config: ExperimentConfig,
    partition_fingerprint: str,
) -> str:
    dataset_sources_by_split = {
        split.value: [
            _file_digest(
                config.paths.dataset_root / source_file
            )
            for source_file in config.dataset.source_files_for(split)
        ]
        for split in DatasetSplit
    }
    return canonical_fingerprint(
        {
            "partition_manifest": partition_fingerprint,
            "road_graph": _file_digest(config.paths.graph_path),
            "region_nodes": _file_digest(
                config.paths.region_nodes_path
            ),
            "station_centers": _file_digest(
                config.paths.station_centers_path
            ),
            "dataset_sources_by_split": dataset_sources_by_split,
        }
    )


def _process_rss_peak_bytes() -> int:
    if sys.platform == "win32":
        return _windows_peak_working_set_bytes()
    if resource is None:
        raise RuntimeError(
            "process peak RSS measurement is unavailable on this platform"
        )
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak if sys.platform == "darwin" else peak * 1024


def _windows_peak_working_set_bytes() -> int:
    """Return the Windows peak working set, the closest RSS equivalent."""

    import ctypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    get_current_process = kernel32.GetCurrentProcess
    get_current_process.restype = ctypes.c_void_p
    get_process_memory_info = psapi.GetProcessMemoryInfo
    get_process_memory_info.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(ProcessMemoryCounters),
        ctypes.c_ulong,
    )
    get_process_memory_info.restype = ctypes.c_int
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not get_process_memory_info(
        get_current_process(),
        ctypes.byref(counters),
        counters.cb,
    ):
        raise OSError(
            ctypes.get_last_error(),
            "GetProcessMemoryInfo failed",
        )
    return int(counters.PeakWorkingSetSize)


def performance_regressions(
    *,
    current: Mapping[str, Any],
    baseline: Mapping[str, Any],
    max_ratio: float,
    minimum_cache_hit_rate_ratio: float,
) -> tuple[str, ...]:
    """Return stable metric paths whose machine-local baseline regressed."""

    context_bound = (
        "context_fingerprint" in current
        or "context_fingerprint" in baseline
    )
    if context_bound:
        validate_baseline_context(
            current=current,
            baseline=baseline,
        )
        _validate_timing_metric_schema(current)
        _validate_timing_metric_schema(baseline)
    if not isfinite(max_ratio) or max_ratio < 1.0:
        raise ValueError("max_ratio must be finite and at least one")
    if (
        not isfinite(minimum_cache_hit_rate_ratio)
        or not 0 < minimum_cache_hit_rate_ratio <= 1
    ):
        raise ValueError(
            "minimum_cache_hit_rate_ratio must be in (0, 1]"
        )
    regressions: list[str] = []
    current_hit_rate = float(
        current["shortest_path_cache"]["hit_rate"]
    )
    baseline_hit_rate = float(
        baseline["shortest_path_cache"]["hit_rate"]
    )
    if (
        baseline_hit_rate > 0
        and current_hit_rate
        < baseline_hit_rate * minimum_cache_hit_rate_ratio
    ):
        regressions.append("shortest_path_cache.hit_rate")

    for timing_name in (
        "step_wall",
        "ddqn_inference",
        "ddqn_update",
        "route_projection",
        "federation_serialization",
        "federation_masking",
    ):
        if (
            timing_name not in current["timings_ms"]
            or timing_name not in baseline["timings_ms"]
        ):
            if context_bound:
                raise ValueError(
                    "benchmark timing metric schema differs"
                )
            continue
        path = f"timings_ms.{timing_name}.p95_ms"
        if _ratio_exceeds(
            float(current["timings_ms"][timing_name]["p95_ms"]),
            float(baseline["timings_ms"][timing_name]["p95_ms"]),
            max_ratio,
        ):
            regressions.append(path)
    if _ratio_exceeds(
        float(current["dataset_memory"]["deep_size_bytes"]),
        float(baseline["dataset_memory"]["deep_size_bytes"]),
        max_ratio,
    ):
        regressions.append("dataset_memory.deep_size_bytes")
    return tuple(regressions)


def run_benchmark(
    *,
    output_root: Path,
    profile: BenchmarkProfile | None = None,
) -> PerformanceReport:
    """Run one independent production workload and validate its semantics."""

    resolved_profile = (
        benchmark_profile("tiny-v1")
        if profile is None
        else profile
    )
    config = profile_config(
        profile=resolved_profile,
        output_root=output_root,
    )
    config = replace(
        config,
        progress=replace(config.progress, enabled=False),
    )
    runtime = build_experiment_runtime(
        config=config,
        method=ExperimentMethod.FLTA,
    )
    dataset_memory = deep_size_bytes(
        runtime.prepared.task_partition.datasets
    )
    config_fingerprint = config.checkpoint_fingerprint()
    data_fingerprint = _data_fingerprint(
        config=config,
        partition_fingerprint=runtime.partition_fingerprint,
    )
    provenance = {
        **safe_provenance(),
        "runtime": {
            "cpu_workers": config.training.cpu_workers,
            "torch_cpu_threads": config.training.torch_cpu_threads,
            "torch_interop_threads": (
                config.training.torch_interop_threads
            ),
            "shortest_path_source_cache_size": (
                config.graph.shortest_path_source_cache_size
            ),
        },
    }
    context_fingerprint = canonical_fingerprint(
        {
            "profile": resolved_profile.to_dict(),
            "machine_and_software": provenance,
            "config_fingerprint": config_fingerprint,
            "data_fingerprint": data_fingerprint,
            "benchmark_report_schema_version": (
                BENCHMARK_REPORT_SCHEMA_VERSION
            ),
            "timing_metric_names": _TIMING_METRIC_NAMES,
        }
    )
    cache_before = runtime.prepared.road_network.cache_info()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    try:
        with RuntimeProbe() as probe:
            summary = execute_experiment(
                runtime=runtime,
                mode=RunMode.TRAIN,
                progress_stream=StringIO(),
            )
    finally:
        runtime.close()
    cache_after = runtime.prepared.road_network.cache_info()
    audit = summary.process_audit
    action_counts = audit["action_counts"]
    report = PerformanceReport(
        shortest_path_cache_hits=cache_after.hits - cache_before.hits,
        shortest_path_cache_misses=(
            cache_after.misses - cache_before.misses
        ),
        insertion_candidate_peak=max(
            probe.insertion_candidate_counts,
            default=0,
        ),
        insertion_candidate_limit=(
            config.routing.insertion_candidate_limit
        ),
        truth_kernel_revalidation_count=(
            probe.truth_kernel_revalidation_count
        ),
        step_wall_time=TimingSummary.from_seconds(probe.step_seconds),
        ddqn_inference_time=TimingSummary.from_seconds(
            probe.ddqn_inference_seconds
        ),
        ddqn_update_time=TimingSummary.from_seconds(
            probe.ddqn_update_seconds
        ),
        route_projection_time=TimingSummary.from_seconds(
            probe.route_projection_seconds
        ),
        federation_serialization_time=TimingSummary.from_seconds(
            probe.federation_serialization_seconds
        ),
        federation_masking_time=TimingSummary.from_seconds(
            probe.federation_masking_seconds
        ),
        dataset_memory_bytes=dataset_memory,
        joint_step_count=int(audit["joint_step_count"]),
        clock_advance_count=int(audit["clock_advance_count"]),
        federation_commit_count=int(
            audit["federation_commit_count"]
        ),
        decision_count=probe.decision_count,
        transition_count=probe.transition_count,
        route_projection_count=probe.route_projection_count,
        route_projection_stop_count=(
            probe.route_projection_stop_count
        ),
        insertion_enumeration_count=(
            probe.insertion_enumeration_count
        ),
        insertion_candidate_total=sum(
            probe.insertion_candidate_counts
        ),
        shortest_distance_query_count=(
            probe.shortest_distance_query_count
        ),
        truth_revalidation_counts=(
            probe.truth_revalidation_counts
        ),
        process_rss_peak_bytes=_process_rss_peak_bytes(),
        cuda_peak_allocated_bytes=(
            int(torch.cuda.max_memory_allocated())
            if torch.cuda.is_available()
            else None
        ),
        cuda_peak_reserved_bytes=(
            int(torch.cuda.max_memory_reserved())
            if torch.cuda.is_available()
            else None
        ),
        profile=resolved_profile.to_dict(),
        provenance=provenance,
        source_control=source_control_provenance(),
        config_fingerprint=config_fingerprint,
        data_fingerprint=data_fingerprint,
        context_fingerprint=context_fingerprint,
        platform_ids=tuple(config.platform_ids),
        semantic_guards={
            "feasibility": (
                probe.truth_kernel_revalidation_count > 0
                and bool(probe.insertion_candidate_counts)
            ),
            "privacy": int(action_counts["RELEASE"]) > 0,
            "barrier": (
                int(audit["joint_step_count"])
                == int(audit["clock_advance_count"])
            ),
        },
    )
    report = replace(
        report,
        structural_fingerprint=(
            structural_semantic_fingerprint_v1(
                {
                    **report.to_dict(),
                    "process_audit": audit,
                }
            )
        ),
    )
    report.validate_semantics()
    return report


def run_repeated_benchmark(
    *,
    output_root: Path,
    profile: BenchmarkProfile,
    repetitions: int = 5,
) -> dict[str, Any]:
    """Run independent runtimes and return a run-level aggregate."""

    if type(repetitions) is not int or repetitions < 5:
        raise ValueError("repetitions must be an integer of at least five")
    reports = tuple(
        run_benchmark(
            output_root=(
                Path(output_root)
                / profile.name
                / f"run-{run_index + 1:02d}"
            ),
            profile=profile,
        ).to_dict()
        for run_index in range(repetitions)
    )
    return aggregate_repeated_reports(reports)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark a production four-platform environment profile."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Directory for per-run benchmark artifacts.",
    )
    parser.add_argument(
        "--profile",
        choices=tuple(_BENCHMARK_PROFILES),
        default="tiny-v1",
        help="Bounded workload profile.",
    )
    parser.add_argument(
        "--repetitions",
        type=_repetition_count,
        default=5,
        help="Independent runs; at least five are required.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional JSON report path.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Optional prior report from the same machine.",
    )
    parser.add_argument(
        "--max-regression-ratio",
        type=float,
        default=1.5,
    )
    parser.add_argument(
        "--minimum-cache-hit-rate-ratio",
        type=float,
        default=0.9,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report_path = (
        None if args.report is None else args.report.resolve()
    )
    baseline_path = (
        None if args.baseline is None else args.baseline.resolve()
    )
    if (
        report_path is not None
        and baseline_path is not None
        and report_path == baseline_path
    ):
        raise ValueError(
            "report and baseline must be different files"
        )
    baseline: Mapping[str, Any] | None = None
    if baseline_path is not None:
        loaded_baseline = json.loads(
            baseline_path.read_text(encoding="utf-8")
        )
        if not isinstance(loaded_baseline, Mapping):
            raise ValueError("baseline report must be a JSON object")
        _validate_timing_metric_schema(loaded_baseline)
        baseline = loaded_baseline

    payload = run_repeated_benchmark(
        output_root=args.output_root.resolve(),
        profile=benchmark_profile(args.profile),
        repetitions=args.repetitions,
    )
    if baseline is not None:
        regressions = performance_regressions(
            current=payload,
            baseline=baseline,
            max_ratio=args.max_regression_ratio,
            minimum_cache_hit_rate_ratio=(
                args.minimum_cache_hit_rate_ratio
            ),
        )
        if regressions:
            raise RuntimeError(
                "performance regression: " + ", ".join(regressions)
            )
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(payload, sort_keys=True))
    return 0


def _repetition_count(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "repetitions must be an integer"
        ) from error
    if parsed < 5:
        raise argparse.ArgumentTypeError(
            "repetitions must be at least five"
        )
    return parsed


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * fraction
    lower = floor(position)
    upper = ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return (
        ordered[lower] * (1.0 - weight)
        + ordered[upper] * weight
    )


def _ratio_exceeds(
    current: float,
    baseline: float,
    max_ratio: float,
) -> bool:
    if not isfinite(current) or current < 0:
        raise ValueError("current performance value is invalid")
    if not isfinite(baseline) or baseline < 0:
        raise ValueError("baseline performance value is invalid")
    return baseline > 0 and current / baseline > max_ratio


if __name__ == "__main__":
    raise SystemExit(main())
