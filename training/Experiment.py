"""Production assembly and execution for greedy and FLTA experiments."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
from enum import Enum
from hashlib import blake2b, sha256
import json
from math import fsum, isclose, isfinite
from pathlib import Path
import secrets
from tempfile import NamedTemporaryFile
from types import MappingProxyType
from typing import Any, Mapping, TextIO

import torch

from artifact_schema import (
    DATA_SPLIT_MANIFEST_SCHEMA_VERSION,
    EXPERIMENT_MANIFEST_SCHEMA_VERSION,
    MECHANISM_LINEAGE,
    behavior_versions,
    legacy_checkpoint_rejection_message,
    source_control_provenance,
)
from baseline.Greedy import (
    GreedyLocalMatcher,
    GreedyParcelPolicy,
    build_neutral_greedy_context,
)
from config import (
    AuctionMechanism,
    ConfigSource,
    DatasetSplit,
    ExperimentConfig,
    RandomMode,
    ResolvedExperimentConfig,
    SeedDomain,
)
from env.Domain import (
    DecisionOutcomeCode,
    LocalMatcher,
    ParcelAction,
    PlatformObservation,
    PlatformProfitBreakdown,
)
from env.Environment import (
    Environment,
    PreparedEnvironment,
    PreparedEnvironmentSplits,
)
from flta.Auction import PaperAuctioneer, StaticServingQualityProvider
from flta.DDQN import PrivateDDQNAgent
from flta.FLTA import (
    ConfiguredAuthorizedFeatureEncoder,
    ConfiguredLocalObservationEncoder,
    FLTA,
    FLTAEnvironmentServices,
)
from flta.FederatedLearning import FederatedClient, FederatedServer
from flta.Privacy import (
    DeadlineAwareLocationObfuscator,
    HMACPairwiseKeyProvider,
    HMACPrivateRandomProvider,
    IdentityBidMechanism,
    LaplaceBidMechanism,
    PaperCrossBidder,
    PaperReleaseSanitizer,
    PrivacyAccountant,
    PrivateParcelTokenRegistry,
    RegionOnlySanitizer,
    RegionSignatureIndex,
    RegionSignatureVerifier,
)
from performance import PerformanceProfiler
from training.Trainer import (
    EpisodeTrainingResult,
    MultiPlatformTrainer,
    TrainerCheckpoint,
)
from training.utils.ProgressUtils import (
    JsonlEventLogger,
    StageReporter,
    TensorBoardMetricLogger,
    TerminalProgress,
)
from training.utils.MetricPlotUtils import TrainingMetricArtifactManager
from utility import (
    add_platform_profit_breakdowns,
    normalize_decision_reward,
    platform_profit_total,
    profit_report_payload,
)


class ExperimentMethod(str, Enum):
    """Supported decision implementations."""

    GREEDY = "greedy"
    FLTA = "flta"


class RunMode(str, Enum):
    """Supported entry-point modes."""

    TRAIN = "train"
    EVAL = "eval"
    TEST = "test"


class CheckpointLoadMode(str, Enum):
    """How a checkpoint contributes state to a new runtime."""

    FULL = "full"
    WEIGHTS_ONLY = "weights_only"


class CheckpointCompatibilityError(ValueError):
    """A checkpoint cannot be loaded or applied to this runtime."""


_WEIGHTS_ONLY_ARTIFACT_SCHEMA_VERSION = 1
_WEIGHTS_ONLY_ARTIFACT_KIND = "flta_tensor_weights"
_WEIGHTS_ONLY_PLATFORM_IDS = ("P1", "P2", "P3", "P4")
_WEIGHTS_ONLY_ARTIFACT_KEYS = frozenset(
    {
        "schema_version",
        "kind",
        "mechanism_lineage",
        "source_checkpoint_schema_version",
        "ddqn_states_by_platform",
        "federated_behavior_networks_by_platform",
    }
)


def _dataset_split_for_mode(mode: RunMode) -> DatasetSplit:
    if mode is RunMode.TRAIN:
        return DatasetSplit.TRAIN
    if mode is RunMode.EVAL:
        return DatasetSplit.VALIDATION
    return DatasetSplit.TEST


_RUNTIME_RANDOMNESS_AUDIT_SCHEMA_VERSION = 1
_RESEARCH_DP_SECRET_DOMAIN = "research-dp-runtime-secret-v1"
_RESEARCH_PAIRWISE_SECRET_DOMAIN = (
    "research-federated-pairwise-secret-v1"
)


@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeRandomnessAudit:
    """Public description of runtime-only random key material."""

    mode: RandomMode
    dp_rng_provider_name: str
    pairwise_mask_provider_name: str
    material_fingerprint: str

    def __post_init__(self) -> None:
        if not isinstance(self.mode, RandomMode):
            raise ValueError("randomness audit mode must be a RandomMode")
        for name in (
            "dp_rng_provider_name",
            "pairwise_mask_provider_name",
        ):
            value = getattr(self, name)
            if type(value) is not str or not value:
                raise ValueError(
                    f"randomness audit {name} must be non-empty"
                )
        if not (
            type(self.material_fingerprint) is str
            and len(self.material_fingerprint) == 64
            and all(
                character in "0123456789abcdef"
                for character in self.material_fingerprint
            )
        ):
            raise ValueError(
                "randomness material fingerprint must be lowercase SHA-256"
            )

    def to_manifest_dict(self) -> dict[str, str | int]:
        return {
            "schema_version": _RUNTIME_RANDOMNESS_AUDIT_SCHEMA_VERSION,
            "mode": self.mode.value,
            "dp_rng_provider_name": self.dp_rng_provider_name,
            "pairwise_mask_provider_name": (
                self.pairwise_mask_provider_name
            ),
            "material_fingerprint": self.material_fingerprint,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class _RuntimeRandomness:
    """Runtime providers plus their non-secret public audit record."""

    private_random_providers: Mapping[
        str,
        HMACPrivateRandomProvider,
    ]
    pairwise_key_providers: Mapping[
        str,
        HMACPairwiseKeyProvider,
    ]
    audit: RuntimeRandomnessAudit

    def __post_init__(self) -> None:
        private = dict(sorted(self.private_random_providers.items()))
        pairwise = dict(sorted(self.pairwise_key_providers.items()))
        if not private or private.keys() != pairwise.keys():
            raise ValueError(
                "runtime randomness providers must cover one platform set"
            )
        object.__setattr__(
            self,
            "private_random_providers",
            MappingProxyType(private),
        )
        object.__setattr__(
            self,
            "pairwise_key_providers",
            MappingProxyType(pairwise),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ExperimentRuntime:
    """Fully assembled runtime with stable public component references."""

    config: ExperimentConfig
    method: ExperimentMethod
    prepared_splits: PreparedEnvironmentSplits
    services: FLTAEnvironmentServices
    environment: Environment
    greedy_policies: Mapping[str, GreedyParcelPolicy]
    ddqn_agents: Mapping[str, PrivateDDQNAgent]
    flta: FLTA | None
    trainer: MultiPlatformTrainer | None
    federated_server: FederatedServer | None
    federated_clients: Mapping[str, FederatedClient]
    config_resolution: ResolvedExperimentConfig
    randomness_audit: RuntimeRandomnessAudit
    owns_prepared: bool = False
    comparison_dataset_split: DatasetSplit | None = None

    def __post_init__(self) -> None:
        if self.comparison_dataset_split is not None:
            if not isinstance(self.comparison_dataset_split, DatasetSplit):
                raise TypeError(
                    "comparison_dataset_split must be a DatasetSplit"
                )
            if self.comparison_dataset_split is DatasetSplit.TRAIN:
                raise ValueError(
                    "comparison_dataset_split cannot select the training split"
                )
        self.config_resolution.validate()
        if self.config_resolution.config != self.config:
            raise ValueError(
                "runtime config resolution differs from config"
            )
        if (
            self.randomness_audit.mode is not self.config.random_mode
            or self.randomness_audit.dp_rng_provider_name
            != self.config.privacy.dp_rng_provider_name
            or self.randomness_audit.pairwise_mask_provider_name
            != self.config.federated.pairwise_mask_provider_name
        ):
            raise ValueError(
                "runtime randomness audit differs from configuration"
            )
        platform_ids = self.config.platform_ids
        expectations = {
            "greedy_policies": (
                platform_ids
                if self.method is ExperimentMethod.GREEDY
                else ()
            ),
            "ddqn_agents": (
                platform_ids
                if self.method is ExperimentMethod.FLTA
                else ()
            ),
            "federated_clients": (
                platform_ids
                if (
                    self.method is ExperimentMethod.FLTA
                    and self.config.flta_mode.federation_enabled
                )
                else ()
            ),
        }
        for name, expected in expectations.items():
            values = dict(getattr(self, name))
            if tuple(sorted(values)) != tuple(sorted(expected)):
                raise ValueError(
                    f"{name} does not match the runtime method"
                )
            object.__setattr__(
                self,
                name,
                MappingProxyType(dict(sorted(values.items()))),
            )
        if self.method is ExperimentMethod.FLTA:
            if self.flta is None or self.trainer is None:
                raise ValueError("FLTA runtime requires FLTA and trainer")
            if (
                self.config.flta_mode.federation_enabled
                != (self.federated_server is not None)
            ):
                raise ValueError(
                    "federated server does not match FLTA mode"
                )
        elif (
            self.flta is not None
            or self.trainer is not None
            or self.federated_server is not None
        ):
            raise ValueError(
                "greedy runtime cannot own learning components"
            )

    @property
    def prepared(self) -> PreparedEnvironment:
        """Active train inputs until CP-203 isolates validation execution."""

        active = getattr(self.prepared_splits, "active", None)
        return self.prepared_splits.train if active is None else active

    @property
    def partition_fingerprint(self) -> str:
        return self.prepared.task_partition.manifest.fingerprint

    @property
    def federated_model_version(self) -> int:
        return (
            self.federated_server.model_version
            if self.federated_server is not None
            else 0
        )

    @property
    def federated_round_id(self) -> int:
        return (
            self.federated_server.current_round_id
            if self.federated_server is not None
            else 0
        )

    def close(self) -> None:
        """Release runtime-owned worker resources."""
        if self.trainer is not None:
            self.trainer.close()
        else:
            self.environment.close()
        if self.owns_prepared:
            networks = {
                id(prepared.road_network): prepared.road_network
                for prepared in self.prepared_splits.by_split.values()
            }
            for network in networks.values():
                network.close()


def _zero_profit_breakdowns(
    config: ExperimentConfig,
) -> dict[str, PlatformProfitBreakdown]:
    return {
        platform_id: PlatformProfitBreakdown()
        for platform_id in config.platform_ids
    }


@dataclass(frozen=True, slots=True, kw_only=True)
class ExperimentRunSummary:
    """JSON-safe bounded summary returned by the command-line entry."""

    mode: RunMode
    method: ExperimentMethod
    episode_count: int
    evaluation_episode_count: int
    global_step_count: int
    federated_round_id: int
    federated_model_version: int
    partition_fingerprint: str
    partition_manifest_path: Path
    experiment_manifest_path: Path
    platform_profit_totals: Mapping[str, float]
    platform_profit_breakdowns: Mapping[
        str,
        PlatformProfitBreakdown,
    ]
    rl_opportunity_loss_totals: Mapping[str, float]
    fare_endowment_totals: Mapping[str, float]
    process_audit: Mapping[str, Any]
    cooperation_metrics: Mapping[str, Any]

    def __post_init__(self) -> None:
        for name in (
            "episode_count",
            "evaluation_episode_count",
            "global_step_count",
            "federated_round_id",
            "federated_model_version",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(f"{name} must be non-negative")
        profits = {
            platform_id: float(value)
            for platform_id, value
            in sorted(self.platform_profit_totals.items())
        }
        breakdowns = dict(
            sorted(self.platform_profit_breakdowns.items())
        )
        rewards = {
            platform_id: float(value)
            for platform_id, value
            in sorted(self.rl_opportunity_loss_totals.items())
        }
        fare_endowments = {
            platform_id: float(value)
            for platform_id, value
            in sorted(self.fare_endowment_totals.items())
        }
        if any(
            not isinstance(platform_id, str)
            or not platform_id
            or not isfinite(profits[platform_id])
            or not isfinite(rewards.get(platform_id, float("nan")))
            or not isfinite(
                fare_endowments.get(platform_id, float("nan"))
            )
            for platform_id in profits
        ):
            raise ValueError(
                "summary profit and reward totals must be finite"
            )
        if not (
            profits.keys()
            == breakdowns.keys()
            == rewards.keys()
            == fare_endowments.keys()
        ):
            raise ValueError(
                "summary profit and reward participant sets differ"
            )
        for platform_id, breakdown in breakdowns.items():
            if type(breakdown) is not PlatformProfitBreakdown:
                raise TypeError(
                    "summary profit breakdown must be typed"
                )
            if not isclose(
                profits[platform_id],
                platform_profit_total(breakdown),
                rel_tol=1e-12,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    "summary platform profit differs from breakdown"
                )
        object.__setattr__(
            self,
            "platform_profit_totals",
            MappingProxyType(profits),
        )
        object.__setattr__(
            self,
            "platform_profit_breakdowns",
            MappingProxyType(breakdowns),
        )
        object.__setattr__(
            self,
            "rl_opportunity_loss_totals",
            MappingProxyType(rewards),
        )
        object.__setattr__(
            self,
            "fare_endowment_totals",
            MappingProxyType(fare_endowments),
        )
        object.__setattr__(
            self,
            "partition_manifest_path",
            Path(self.partition_manifest_path),
        )
        object.__setattr__(
            self,
            "experiment_manifest_path",
            Path(self.experiment_manifest_path),
        )
        audit_copy = json.loads(
            json.dumps(
                dict(self.process_audit),
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        object.__setattr__(
            self,
            "process_audit",
            MappingProxyType(audit_copy),
        )
        cooperation_copy = json.loads(
            json.dumps(
                dict(self.cooperation_metrics),
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        object.__setattr__(
            self,
            "cooperation_metrics",
            MappingProxyType(cooperation_copy),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "method": self.method.value,
            "episode_count": self.episode_count,
            "evaluation_episode_count": (
                self.evaluation_episode_count
            ),
            "global_step_count": self.global_step_count,
            "federated_round_id": self.federated_round_id,
            "federated_model_version": (
                self.federated_model_version
            ),
            "partition_fingerprint": self.partition_fingerprint,
            "partition_manifest_path": str(
                self.partition_manifest_path
            ),
            "experiment_manifest_path": str(
                self.experiment_manifest_path
            ),
            **profit_report_payload(
                platform_profit_totals=self.platform_profit_totals,
                platform_profit_breakdowns=(
                    self.platform_profit_breakdowns
                ),
                rl_opportunity_loss_totals=(
                    self.rl_opportunity_loss_totals
                ),
                fare_endowment_totals=self.fare_endowment_totals,
            ),
            "process_audit": dict(self.process_audit),
            "cooperation_metrics": dict(
                self.cooperation_metrics
            ),
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class _ExecutionTotals:
    episode_count: int
    evaluation_episode_count: int
    global_step_count: int
    platform_profit_totals: Mapping[str, float]
    platform_profit_breakdowns: Mapping[
        str,
        PlatformProfitBreakdown,
    ]
    rl_opportunity_loss_totals: Mapping[str, float]
    fare_endowment_totals: Mapping[str, float]
    process_audit: Mapping[str, Any]
    cooperation_metrics: Mapping[str, Any]


@dataclass(frozen=True, slots=True, kw_only=True)
class _DetachedValidationRunner:
    """Rebuild a held-out mutable stack for one frozen checkpoint."""

    config: ExperimentConfig
    prepared_splits: PreparedEnvironmentSplits
    config_resolution: ResolvedExperimentConfig
    dataset_split: DatasetSplit = DatasetSplit.VALIDATION

    def __call__(
        self,
        checkpoint: TrainerCheckpoint,
        seed: int,
    ) -> EpisodeTrainingResult:
        if type(checkpoint) is not TrainerCheckpoint:
            raise TypeError(
                "validation selection state must be a TrainerCheckpoint"
            )
        if (
            checkpoint.config_fingerprint
            != self.config.checkpoint_fingerprint()
        ):
            raise ValueError(
                "validation selection checkpoint config differs"
            )
        if self.dataset_split is DatasetSplit.TRAIN:
            raise ValueError(
                "detached evaluation cannot use the training split"
            )
        prepared = self.prepared_splits.by_split[self.dataset_split]
        randomness = _build_runtime_randomness(self.config)
        services = _build_environment_services(
            config=self.config,
            prepared=prepared,
            private_random_providers=(
                randomness.private_random_providers
            ),
        )
        environment = Environment.from_prepared(
            config=self.config,
            prepared=prepared,
            **services.environment_kwargs(),
        )
        agents = {
            platform_id: PrivateDDQNAgent.from_experiment_config(
                platform_id=platform_id,
                experiment_config=self.config,
                device=self.config.training.device,
            )
            for platform_id in self.config.platform_ids
        }
        for platform_id in self.config.platform_ids:
            agents[platform_id].validate_checkpoint_state(
                checkpoint.ddqn_states_by_platform[platform_id]
            )
        for platform_id in self.config.platform_ids:
            agents[platform_id].load_checkpoint_state(
                checkpoint.ddqn_states_by_platform[platform_id]
            )
        if self.config.flta_mode.federation_enabled:
            server, clients = (
                MultiPlatformTrainer.resume_federation_components(
                    config=self.config,
                    checkpoint=checkpoint,
                    pairwise_key_providers=(
                        randomness.pairwise_key_providers
                        if self.config.flta_mode.secure_aggregation_enabled
                        else {}
                    ),
                    device=self.config.training.device,
                )
            )
        else:
            server, clients = _build_federated_components(
                self.config,
                pairwise_key_providers=(
                    randomness.pairwise_key_providers
                ),
            )
        local_encoders = {
            platform_id: ConfiguredLocalObservationEncoder(
                platform_id=platform_id,
                config=self.config,
                road_network=prepared.road_network,
            )
            for platform_id in self.config.platform_ids
        }
        flta = FLTA(
            config=self.config,
            ddqn_agents=agents,
            local_observation_encoders=local_encoders,
            authorized_feature_encoders=(
                {
                    platform_id: ConfiguredAuthorizedFeatureEncoder(
                        platform_id=platform_id,
                        config=self.config,
                        global_region_ids=tuple(
                            region.region_id
                            for region in prepared.region_index.regions
                        ),
                    )
                    for platform_id in self.config.platform_ids
                }
                if self.config.flta_mode.federation_enabled
                else {}
            ),
            federated_clients=clients,
            environment_services=services,
        )
        detached = MultiPlatformTrainer(
            config=self.config,
            environment=environment,
            flta=flta,
            ddqn_agents=agents,
            federated_server=server,
            federated_clients=clients,
            config_resolution=self.config_resolution,
            data_splits_manifest=(
                self.prepared_splits.to_manifest_dict(
                    active_role=self.dataset_split,
                )
            ),
        )
        return detached.run_episode(
            seed=seed,
            explore=False,
            learning=False,
        )


class _PreparedEnvironmentSelection:
    """Manifest/runtime view over one already-selected prepared split.

    It deliberately exposes only the selected role in ``by_split``.  The
    runtime builder can therefore retain its historical manifest/container
    seam without preparing or loading train/validation/test siblings.
    """

    __slots__ = ("active", "active_role", "by_split")

    def __init__(self, prepared: PreparedEnvironment) -> None:
        if not isinstance(prepared, PreparedEnvironment):
            raise TypeError("selected prepared input must be PreparedEnvironment")
        self.active = prepared
        self.active_role = prepared.dataset_split
        self.by_split = MappingProxyType({prepared.dataset_split: prepared})

    def to_manifest_dict(
        self,
        *,
        active_role: DatasetSplit | None = None,
        include_exact_ids: bool = False,
        partition_manifest_paths: Mapping[DatasetSplit, str] | None = None,
    ) -> dict[str, object]:
        role = self.active_role if active_role is None else active_role
        partition_paths = {} if partition_manifest_paths is None else dict(
            partition_manifest_paths
        )
        audit = self.active.source_audit
        split_payload = {
            "held_out": self.active_role is not DatasetSplit.TRAIN,
            "source_ids": list(audit.source_ids),
            "source_record_count": len(audit.canonical_order_ids),
            "source_pool_fingerprint": audit.pool_fingerprint,
            "partition_seed": self.active.partition_seed,
            "partition_fingerprint": self.active.task_partition.manifest.fingerprint,
            "selected_task_count": len(self.active.task_partition.manifest.entries),
            "fleet_seeds_by_platform": dict(self.active.fleet_seeds_by_platform),
            "fleet_fingerprint": self.active.fleet_fingerprint,
            "prepared_fingerprint": self.active.prepared_fingerprint,
            "adapter": {
                "name": self.active.adapter_name,
                "version": self.active.adapter_version,
                "input_fingerprint": self.active.adapter_input_fingerprint,
            },
        }
        if include_exact_ids:
            split_payload["canonical_order_ids"] = list(audit.canonical_order_ids)
            split_payload["semantic_order_ids"] = list(audit.semantic_order_ids)
        if role is self.active_role and role in partition_paths:
            split_payload["partition_manifest_path"] = partition_paths[role]
        return {
            "schema_version": DATA_SPLIT_MANIFEST_SCHEMA_VERSION,
            "algorithm_version": "selected-prepared-v1",
            "split_unit": "explicit_source_file",
            "active_role": role.value,
            "overlap_audit": {
                "source_id_overlap_count": 0,
                "canonical_id_overlap_count": 0,
                "semantic_id_overlap_count": 0,
            },
            "splits": {self.active_role.value: split_payload},
            "fingerprint": self.active.prepared_fingerprint,
            "selected_only": True,
        }


def build_experiment_runtime(
    *,
    config: ExperimentConfig,
    method: ExperimentMethod | str,
    checkpoint_path: Path | None = None,
    checkpoint_load_mode: CheckpointLoadMode | str = (
        CheckpointLoadMode.FULL
    ),
    prepared_splits_override: PreparedEnvironmentSplits | None = None,
    prepared_split_override: PreparedEnvironment | None = None,
    runtime_split: DatasetSplit = DatasetSplit.TRAIN,
    local_matchers_override: Mapping[str, LocalMatcher] | None = None,
    performance_profiler: PerformanceProfiler | None = None,
    config_resolution: ResolvedExperimentConfig | None = None,
    stage_reporter: StageReporter | None = None,
    comparison_dataset_split: DatasetSplit | None = None,
) -> ExperimentRuntime:
    """Build a complete runtime without reading legacy JSON settings."""
    resolved_method = ExperimentMethod(method)
    resolved_checkpoint_mode = CheckpointLoadMode(checkpoint_load_mode)
    if not isinstance(runtime_split, DatasetSplit):
        raise TypeError("runtime_split must be a DatasetSplit")
    if comparison_dataset_split is not None:
        if not isinstance(comparison_dataset_split, DatasetSplit):
            raise TypeError(
                "comparison_dataset_split must be a DatasetSplit"
            )
        if comparison_dataset_split is DatasetSplit.TRAIN:
            raise ValueError(
                "comparison_dataset_split cannot select the training split"
            )
    config.validate()
    resolution = (
        ResolvedExperimentConfig(
            config=config,
            source=ConfigSource(kind="programmatic"),
        )
        if config_resolution is None
        else config_resolution
    )
    resolution.validate()
    if resolution.config != config:
        raise ValueError(
            "config resolution does not describe the runtime config"
        )
    if (
        resolved_method is ExperimentMethod.GREEDY
        and checkpoint_path is not None
    ):
        raise ValueError(
            "greedy runtime does not accept a DDQN checkpoint"
        )
    if (
        checkpoint_path is None
        and resolved_checkpoint_mode is CheckpointLoadMode.WEIGHTS_ONLY
    ):
        raise ValueError("weights-only loading requires a checkpoint")
    config.prepare_output_directories()
    runtime_randomness = _build_runtime_randomness(config)
    if prepared_splits_override is not None and prepared_split_override is not None:
        raise ValueError(
            "prepared runtime overrides are mutually exclusive"
        )
    prepared_splits = prepared_splits_override
    owns_prepared = (
        prepared_splits_override is None
        and prepared_split_override is None
    )
    if prepared_split_override is not None:
        if prepared_split_override.dataset_split is not runtime_split:
            raise ValueError(
                "prepared environment split differs from runtime_split"
            )
        prepared_splits = _PreparedEnvironmentSelection(
            prepared_split_override
        )
    elif prepared_splits is None:
        prepared_splits = (
            Environment.prepare_split_bundle_from_config(
                config,
                stage_reporter=stage_reporter,
            )
            if stage_reporter is not None
            else Environment.prepare_split_bundle_from_config(config)
        )
    elif not isinstance(
        prepared_splits,
        (PreparedEnvironmentSplits, _PreparedEnvironmentSelection),
    ):
        raise TypeError(
            "prepared_splits_override must be PreparedEnvironmentSplits"
        )
    prepared_platform_ids = prepared_splits.active.task_partition.manifest.platform_ids if isinstance(
        prepared_splits,
        _PreparedEnvironmentSelection,
    ) else prepared_splits.train.task_partition.manifest.platform_ids
    if tuple(prepared_platform_ids) != tuple(config.platform_ids):
        raise ValueError(
            "prepared split platforms differ from runtime configuration"
        )
    prepared = prepared_splits.by_split[runtime_split]
    services = _build_environment_services(
        config=config,
        prepared=prepared,
        private_random_providers=(
            runtime_randomness.private_random_providers
        ),
    )
    if local_matchers_override is not None:
        override = dict(local_matchers_override)
        if tuple(sorted(override)) != tuple(sorted(config.platform_ids)):
            raise ValueError(
                "local_matchers_override must cover every platform"
            )
        services = replace(services, local_matchers=override)
    environment = Environment.from_prepared(
        config=config,
        prepared=prepared,
        **services.environment_kwargs(),
    )
    if resolved_method is ExperimentMethod.GREEDY:
        policies = {
            platform_id: GreedyParcelPolicy(
                platform_id=platform_id,
                road_network=prepared.road_network,
                greedy_config=config.greedy,
                routing_config=config.routing,
                travel_cost_per_km=(
                    config.reward.travel_cost_per_km
                ),
            )
            for platform_id in config.platform_ids
        }
        return ExperimentRuntime(
            config=config,
            method=resolved_method,
            prepared_splits=prepared_splits,
            services=services,
            environment=environment,
            greedy_policies=policies,
            ddqn_agents={},
            flta=None,
            trainer=None,
            federated_server=None,
            federated_clients={},
            config_resolution=resolution,
            randomness_audit=runtime_randomness.audit,
            owns_prepared=owns_prepared,
            comparison_dataset_split=comparison_dataset_split,
        )

    agents = {
        platform_id: PrivateDDQNAgent.from_experiment_config(
            platform_id=platform_id,
            experiment_config=config,
            device=config.training.device,
        )
        for platform_id in config.platform_ids
    }
    checkpoint: TrainerCheckpoint | None = None
    weights_artifact: Mapping[str, Any] | None = None
    if checkpoint_path is not None:
        try:
            loaded_checkpoint = _load_runtime_checkpoint(
                Path(checkpoint_path), resolved_checkpoint_mode
            )
        except CheckpointCompatibilityError:
            environment.close()
            raise
        if resolved_checkpoint_mode is CheckpointLoadMode.FULL:
            if not isinstance(loaded_checkpoint, TrainerCheckpoint):
                raise TypeError("full checkpoint loader returned invalid state")
            checkpoint = loaded_checkpoint
        else:
            if not isinstance(loaded_checkpoint, Mapping):
                raise TypeError("weights-only loader returned invalid state")
            weights_artifact = loaded_checkpoint
    if (
        checkpoint is not None
        and resolved_checkpoint_mode is CheckpointLoadMode.FULL
        and config.flta_mode.federation_enabled
    ):
        server, clients = (
            MultiPlatformTrainer.resume_federation_components(
                config=config,
                checkpoint=checkpoint,
                pairwise_key_providers=(
                    runtime_randomness.pairwise_key_providers
                    if config.flta_mode.secure_aggregation_enabled
                    else {}
                ),
                device=config.training.device,
            )
        )
    else:
        server, clients = _build_federated_components(
            config,
            pairwise_key_providers=(
                runtime_randomness.pairwise_key_providers
            ),
        )
    if (
        weights_artifact is not None
        and resolved_checkpoint_mode is CheckpointLoadMode.WEIGHTS_ONLY
    ):
        assert weights_artifact is not None
        try:
            _load_checkpoint_weights_by_platform_cycle(
                checkpoint=weights_artifact,
                agents=agents,
                federated_clients=clients,
            )
        except CheckpointCompatibilityError:
            environment.close()
            raise
    local_encoders = {
        platform_id: ConfiguredLocalObservationEncoder(
            platform_id=platform_id,
            config=config,
            road_network=prepared.road_network,
        )
        for platform_id in config.platform_ids
    }
    flta = FLTA(
        config=config,
        ddqn_agents=agents,
        local_observation_encoders=local_encoders,
        authorized_feature_encoders=(
            {
                platform_id: ConfiguredAuthorizedFeatureEncoder(
                    platform_id=platform_id,
                    config=config,
                    global_region_ids=tuple(
                        region.region_id
                        for region in prepared.region_index.regions
                    ),
                )
                for platform_id in config.platform_ids
            }
            if config.flta_mode.federation_enabled
            else {}
        ),
        federated_clients=clients,
        environment_services=services,
        profiler=performance_profiler,
    )
    trainer = MultiPlatformTrainer(
        config=config,
        environment=environment,
        flta=flta,
        ddqn_agents=agents,
        federated_server=server,
        federated_clients=clients,
        config_resolution=resolution,
        data_splits_manifest=(
            prepared_splits.to_manifest_dict()
        ),
            validation_runner=(
                None
                if isinstance(prepared_splits, _PreparedEnvironmentSelection)
                else _DetachedValidationRunner(
                    config=config,
                    prepared_splits=prepared_splits,
                    config_resolution=resolution,
                )
            ),
        stage_reporter=stage_reporter,
    )
    if (
        checkpoint is not None
        and resolved_checkpoint_mode is CheckpointLoadMode.FULL
    ):
        trainer.load_checkpoint_state(
            checkpoint,
            federation_already_resumed=(
                config.flta_mode.federation_enabled
            ),
        )
    return ExperimentRuntime(
        config=config,
        method=resolved_method,
        prepared_splits=prepared_splits,
        services=services,
        environment=environment,
        greedy_policies={},
        ddqn_agents=agents,
        flta=flta,
        trainer=trainer,
        federated_server=server,
        federated_clients=clients,
        config_resolution=resolution,
        randomness_audit=runtime_randomness.audit,
        owns_prepared=owns_prepared,
        comparison_dataset_split=comparison_dataset_split,
    )


def execute_experiment(
    *,
    runtime: ExperimentRuntime,
    mode: RunMode | str,
    progress_stream: TextIO | None = None,
    stage_reporter: StageReporter | None = None,
    allow_final_test: bool = False,
    comparison_dataset_split: DatasetSplit | None = None,
) -> ExperimentRunSummary:
    """Execute one configured run and write partition/experiment manifests."""
    resolved_mode = RunMode(mode)
    if resolved_mode is RunMode.TEST and not allow_final_test:
        raise PermissionError(
            "final test requires allow_final_test=True after "
            "configuration and checkpoint are frozen"
        )
    if isinstance(runtime.prepared_splits, _PreparedEnvironmentSelection):
        raise ValueError(
            "execute_experiment requires all prepared splits; "
            "selected runtime overrides are for internal point execution"
        )
    config = runtime.config
    if comparison_dataset_split is not None:
        if not isinstance(comparison_dataset_split, DatasetSplit):
            raise TypeError(
                "comparison_dataset_split must be a DatasetSplit"
            )
        if (
            runtime.comparison_dataset_split is not None
            and runtime.comparison_dataset_split is not comparison_dataset_split
        ):
            raise ValueError(
                "explicit comparison_dataset_split differs from runtime selection"
            )
        selected_comparison_split = comparison_dataset_split
    else:
        selected_comparison_split = runtime.comparison_dataset_split
    if selected_comparison_split is DatasetSplit.TRAIN:
        raise ValueError(
            "comparison_dataset_split cannot select the training split"
        )
    if (
        resolved_mode is RunMode.TRAIN
        and selected_comparison_split is not None
    ):
        raise ValueError(
            "comparison_dataset_split is only valid for evaluation"
        )
    active_split = (
        selected_comparison_split
        if selected_comparison_split is not None
        else _dataset_split_for_mode(resolved_mode)
    )
    active_prepared = runtime.prepared_splits.by_split[active_split]
    artifact_stem = f"{runtime.method.value}-{resolved_mode.value}"
    split_partition_paths = {
        split: (
            config.paths.manifest_dir
            / (
                f"{artifact_stem}-partition.jsonl"
                if split is DatasetSplit.TRAIN
                else (
                    f"{artifact_stem}-{split.value}"
                    "-partition.jsonl"
                )
            )
        )
        for split in DatasetSplit
    }
    for split, partition_path in split_partition_paths.items():
        runtime.prepared_splits.by_split[
            split
        ].task_partition.manifest.write(partition_path)
    partition_path = split_partition_paths[active_split]
    data_splits_manifest_path = (
        config.paths.manifest_dir
        / f"{artifact_stem}-data-splits.json"
    )
    full_data_splits_manifest = (
        runtime.prepared_splits.to_manifest_dict(
            active_role=active_split,
            include_exact_ids=True,
            partition_manifest_paths={
                split: str(path)
                for split, path in split_partition_paths.items()
            },
        )
    )
    _write_json_atomic(
        data_splits_manifest_path,
        full_data_splits_manifest,
    )

    stage_id = (
        "episode_train"
        if resolved_mode is RunMode.TRAIN
        else "episode_evaluate"
    )
    scope = (
        nullcontext()
        if stage_reporter is None
        else stage_reporter.stage(
            stage_id,
            method=runtime.method.value,
        )
    )
    with scope:
        totals = (
            _execute_flta(
                runtime=runtime,
                mode=resolved_mode,
                artifact_stem=artifact_stem,
                progress_stream=progress_stream,
                comparison_dataset_split=selected_comparison_split,
            )
            if runtime.method is ExperimentMethod.FLTA
            else _execute_greedy(
                runtime=runtime,
                mode=resolved_mode,
                artifact_stem=artifact_stem,
                progress_stream=progress_stream,
                comparison_dataset_split=selected_comparison_split,
            )
        )
    manifest_path = (
        config.paths.manifest_dir
        / f"{artifact_stem}-experiment.json"
    )
    summary = ExperimentRunSummary(
        mode=resolved_mode,
        method=runtime.method,
        episode_count=totals.episode_count,
        evaluation_episode_count=(
            totals.evaluation_episode_count
        ),
        global_step_count=totals.global_step_count,
        federated_round_id=runtime.federated_round_id,
        federated_model_version=(
            runtime.federated_model_version
        ),
        partition_fingerprint=(
            active_prepared.task_partition.manifest.fingerprint
        ),
        partition_manifest_path=partition_path,
        experiment_manifest_path=manifest_path,
        platform_profit_totals=totals.platform_profit_totals,
        platform_profit_breakdowns=(
            totals.platform_profit_breakdowns
        ),
        rl_opportunity_loss_totals=totals.rl_opportunity_loss_totals,
        fare_endowment_totals=totals.fare_endowment_totals,
        process_audit=totals.process_audit,
        cooperation_metrics=totals.cooperation_metrics,
    )
    _write_json_atomic(
        manifest_path,
        _experiment_manifest(
            runtime,
            summary,
            data_splits_manifest_path=data_splits_manifest_path,
            split_partition_paths=split_partition_paths,
            active_split=active_split,
        ),
    )
    return summary


def _build_environment_services(
    *,
    config: ExperimentConfig,
    prepared: PreparedEnvironment,
    private_random_providers: Mapping[
        str,
        HMACPrivateRandomProvider,
    ],
) -> FLTAEnvironmentServices:
    platform_ids = config.platform_ids
    global_region_ids = frozenset(
        region.region_id for region in prepared.region_index.regions
    )
    registries = {
        platform_id: PrivateParcelTokenRegistry(
            platform_id=platform_id
        )
        for platform_id in platform_ids
    }
    providers = dict(private_random_providers)
    if tuple(sorted(providers)) != tuple(sorted(platform_ids)):
        raise ValueError(
            "private random providers do not match configured platforms"
        )

    if config.flta_mode.location_privacy_mode == "obfuscated":
        signature_index = RegionSignatureIndex.from_experiment_config(
            station_index=prepared.station_index,
            experiment_config=config,
        )
        verifier = RegionSignatureVerifier(signature_index)
        sanitizers = {
            platform_id: PaperReleaseSanitizer(
                platform_id=platform_id,
                obfuscator=(
                    DeadlineAwareLocationObfuscator.from_experiment_config(
                        signature_index=signature_index,
                        random_provider=providers[platform_id],
                        experiment_config=config,
                    )
                ),
                submission_verifier=verifier,
                token_registry=registries[platform_id],
                random_provider=providers[platform_id],
            )
            for platform_id in platform_ids
        }
    else:
        sanitizers = {
            platform_id: RegionOnlySanitizer(
                platform_id=platform_id,
                global_region_ids=global_region_ids,
                token_registry=registries[platform_id],
                random_provider=providers[platform_id],
            )
            for platform_id in platform_ids
        }

    bid_mechanisms = {
        platform_id: (
            LaplaceBidMechanism(
                platform_id=platform_id,
                config=config.privacy,
                random_provider=providers[platform_id],
                accountant=PrivacyAccountant(
                    platform_id=platform_id
                ),
            )
            if config.flta_mode.bid_privacy_mode == "dp"
            else IdentityBidMechanism(
                platform_id=platform_id,
                random_provider=providers[platform_id],
            )
        )
        for platform_id in platform_ids
    }
    return FLTAEnvironmentServices(
        mode=config.flta_mode,
        platform_ids=platform_ids,
        global_region_ids=global_region_ids,
        local_matchers={
            platform_id: GreedyLocalMatcher(
                platform_id=platform_id
            )
            for platform_id in platform_ids
        },
        release_sanitizers=sanitizers,
        cross_bidders={
            platform_id: PaperCrossBidder(
                platform_id=platform_id,
                supported_region_ids=global_region_ids,
                region_index=prepared.region_index,
                auction_config=config.auction,
                own_token_registry=registries[platform_id],
                bid_mechanism=bid_mechanisms[platform_id],
            )
            for platform_id in platform_ids
        },
        auctioneer=PaperAuctioneer(
            config=config.auction,
            tie_seed=config.master_seed,
        ),
        serving_quality_provider=StaticServingQualityProvider.from_config(
            platform_ids=platform_ids,
            config=config.auction,
        ),
    )


def _build_federated_components(
    config: ExperimentConfig,
    *,
    pairwise_key_providers: Mapping[
        str,
        HMACPairwiseKeyProvider,
    ],
) -> tuple[
    FederatedServer | None,
    Mapping[str, FederatedClient],
]:
    if not config.flta_mode.federation_enabled:
        return None, MappingProxyType({})
    server = FederatedServer(
        config=config.federated,
        initialization_seed=config.derive_seed(
            SeedDomain.FEDERATED_INIT
        ),
    )
    initial_broadcast = server.snapshot()
    providers = (
        pairwise_key_providers
        if config.flta_mode.secure_aggregation_enabled
        else {}
    )
    clients = {
        platform_id: FederatedClient(
            platform_id=platform_id,
            config=config.federated,
            initial_broadcast=initial_broadcast,
            initialization_seed=config.derive_seed(
                SeedDomain.FEDERATED_INIT,
                platform_id,
            ),
            pairwise_key_provider=providers.get(platform_id),
            device=config.training.device,
        )
        for platform_id in config.platform_ids
    }
    return server, MappingProxyType(clients)


def _load_runtime_checkpoint(
    path: Path,
    mode: CheckpointLoadMode,
) -> TrainerCheckpoint | Mapping[str, Any]:
    """Load either the trusted full checkpoint or a tensor-only artifact."""

    if mode is CheckpointLoadMode.FULL:
        loader = MultiPlatformTrainer.load_checkpoint_file
    elif mode is CheckpointLoadMode.WEIGHTS_ONLY:
        loader = _load_weights_only_artifact
    else:
        raise ValueError(f"unsupported checkpoint load mode: {mode!r}")
    try:
        return loader(path)
    except CheckpointCompatibilityError:
        raise
    except Exception as error:
        raise CheckpointCompatibilityError(
            f"checkpoint loading/validation failed: {error}"
        ) from error


def _load_weights_only_artifact(path: Path) -> Mapping[str, Any]:
    """Safely load and validate the tensor-only inference artifact."""

    artifact = torch.load(
        Path(path),
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(artifact, Mapping):
        raise ValueError("weights-only artifact must be a mapping")
    if frozenset(artifact) != _WEIGHTS_ONLY_ARTIFACT_KEYS:
        raise ValueError("weights-only artifact has an unexpected structure")
    if (
        type(artifact["schema_version"]) is not int
        or artifact["schema_version"] != _WEIGHTS_ONLY_ARTIFACT_SCHEMA_VERSION
    ):
        raise ValueError("unsupported weights-only artifact schema")
    if (
        type(artifact["kind"]) is not str
        or artifact["kind"] != _WEIGHTS_ONLY_ARTIFACT_KIND
    ):
        raise ValueError("weights-only artifact kind is invalid")
    if (
        type(artifact["mechanism_lineage"]) is not str
        or artifact["mechanism_lineage"] != MECHANISM_LINEAGE
    ):
        raise ValueError(
            legacy_checkpoint_rejection_message(
                "weights-only",
                artifact["mechanism_lineage"],
            )
        )
    if (
        type(artifact["source_checkpoint_schema_version"]) is not int
        or artifact["source_checkpoint_schema_version"] != 10
    ):
        raise ValueError("weights-only source checkpoint schema is invalid")

    ddqn_states = _validate_tensor_state_mapping(
        artifact["ddqn_states_by_platform"],
        required_keys=("online_network", "target_network"),
        context="DDQN weights",
    )
    federated_states = _validate_tensor_state_mapping(
        artifact["federated_behavior_networks_by_platform"],
        required_keys=None,
        context="federated behavior weights",
    )
    return {
        "ddqn_states_by_platform": ddqn_states,
        "federated_behavior_networks_by_platform": federated_states,
    }


def _validate_tensor_state_mapping(
    value: Any,
    *,
    required_keys: tuple[str, ...] | None,
    context: str,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be a mapping")
    if frozenset(value) != frozenset(_WEIGHTS_ONLY_PLATFORM_IDS):
        raise ValueError(f"{context} must cover P1..P4 exactly")
    normalized: dict[str, Any] = {}
    for platform_id in _WEIGHTS_ONLY_PLATFORM_IDS:
        state = value[platform_id]
        if not isinstance(state, Mapping):
            raise ValueError(f"{context} for {platform_id} must be a mapping")
        if required_keys is not None:
            if frozenset(state) != frozenset(required_keys):
                raise ValueError(
                    f"{context} for {platform_id} has an unexpected structure"
                )
            normalized[platform_id] = {
                name: _validate_tensor_state(
                    state[name],
                    context=f"{context} {platform_id}/{name}",
                )
                for name in required_keys
            }
        else:
            normalized[platform_id] = _validate_tensor_state(
                state,
                context=f"{context} {platform_id}",
            )
    return normalized


def _validate_tensor_state(value: Any, *, context: str) -> dict[str, torch.Tensor]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{context} must be a non-empty tensor mapping")
    normalized: dict[str, torch.Tensor] = {}
    for name, tensor in value.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"{context} contains an invalid tensor name")
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{context} contains non-tensor data")
        normalized[name] = tensor.detach().cpu()
    return normalized


def _checkpoint_source_platform(platform_id: str) -> str:
    """Map P1, P5, P9, ... to the same four-platform model slot."""

    if not platform_id.startswith("P"):
        raise ValueError(
            "weights-only platform IDs must use the P<number> form"
        )
    try:
        platform_number = int(platform_id[1:])
    except ValueError as error:
        raise ValueError(
            "weights-only platform IDs must use the P<number> form"
        ) from error
    if platform_number <= 0 or platform_id != f"P{platform_number}":
        raise ValueError(
            "weights-only platform IDs must use the canonical P<number> form"
        )
    return f"P{((platform_number - 1) % 4) + 1}"


def _load_checkpoint_weights_by_platform_cycle(
    *,
    checkpoint: Mapping[str, Any],
    agents: Mapping[str, PrivateDDQNAgent],
    federated_clients: Mapping[str, FederatedClient],
) -> None:
    """Load inference weights without restoring simulation/training state."""

    try:
        ddqn_states = checkpoint["ddqn_states_by_platform"]
        client_states = checkpoint["federated_behavior_networks_by_platform"]
        for platform_id, agent in agents.items():
            source_platform_id = _checkpoint_source_platform(platform_id)
            if source_platform_id not in ddqn_states:
                raise ValueError(
                    "checkpoint lacks weights for model slot "
                    f"{source_platform_id} required by {platform_id}"
                )
            source_state = ddqn_states[source_platform_id]
            agent.online_network.load_state_dict(
                source_state["online_network"]
            )
            agent.target_network.load_state_dict(
                source_state["target_network"]
            )
            agent.target_network.requires_grad_(False)
            agent.target_network.eval()

            client = federated_clients.get(platform_id)
            if client is None:
                continue
            if source_platform_id not in client_states:
                raise ValueError(
                    "checkpoint lacks federated weights for model slot "
                    f"{source_platform_id} required by {platform_id}"
                )
            client.behavior_network.load_state_dict(
                client_states[source_platform_id]
            )
            client.behavior_network.eval()
    except CheckpointCompatibilityError:
        raise
    except Exception as error:
        raise CheckpointCompatibilityError(
            f"checkpoint weights are incompatible: {error}"
        ) from error


def _build_runtime_randomness(
    config: ExperimentConfig,
) -> _RuntimeRandomness:
    """Build secure or explicitly reproducible runtime-only providers."""

    config.validate()
    platform_ids = config.platform_ids
    material: dict[str, bytes] = {}
    private_keys = {
        platform_id: _runtime_secret(
            config=config,
            domain=_RESEARCH_DP_SECRET_DOMAIN,
            identities=(platform_id,),
        )
        for platform_id in platform_ids
    }
    material.update(
        {
            f"dp:{platform_id}": key
            for platform_id, key in private_keys.items()
        }
    )
    pair_keys = {
        _pairwise_platform_identity(left, right): _runtime_secret(
            config=config,
            domain=_RESEARCH_PAIRWISE_SECRET_DOMAIN,
            identities=_pairwise_platform_identity(left, right),
        )
        for left_index, left in enumerate(platform_ids)
        for right in platform_ids[left_index + 1 :]
    }
    material.update(
        {
            f"pairwise:{left}:{right}": key
            for (left, right), key in pair_keys.items()
        }
    )
    return _RuntimeRandomness(
        private_random_providers={
            platform_id: HMACPrivateRandomProvider(
                private_keys[platform_id],
                provider_name=config.privacy.dp_rng_provider_name,
            )
            for platform_id in platform_ids
        },
        pairwise_key_providers={
            platform_id: HMACPairwiseKeyProvider(
                platform_id=platform_id,
                provider_name=(
                    config.federated.pairwise_mask_provider_name
                ),
                shared_secrets_by_peer_id={
                    peer_id: pair_keys[
                        _pairwise_platform_identity(platform_id, peer_id)
                    ]
                    for peer_id in platform_ids
                    if peer_id != platform_id
                },
            )
            for platform_id in platform_ids
        },
        audit=RuntimeRandomnessAudit(
            mode=config.random_mode,
            dp_rng_provider_name=config.privacy.dp_rng_provider_name,
            pairwise_mask_provider_name=(
                config.federated.pairwise_mask_provider_name
            ),
            material_fingerprint=_random_material_fingerprint(
                material
            ),
        ),
    )


def _pairwise_platform_identity(left: str, right: str) -> tuple[str, str]:
    return tuple(sorted((left, right)))


def _runtime_secret(
    *,
    config: ExperimentConfig,
    domain: str,
    identities: tuple[str, ...],
) -> bytes:
    if config.random_mode is RandomMode.SECURE_RUNTIME:
        return secrets.token_bytes(32)
    if config.random_mode is not RandomMode.RESEARCH_REPRODUCIBLE:
        raise ValueError("unsupported runtime random mode")
    payload = json.dumps(
        {
            "master_seed": config.master_seed,
            "domain": domain,
            "identities": list(identities),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return blake2b(
        payload,
        digest_size=32,
        person=b"flta-rng-v1",
    ).digest()


def _random_material_fingerprint(
    material: Mapping[str, bytes],
) -> str:
    digest = sha256()
    for label, secret_material in sorted(material.items()):
        encoded_label = label.encode("utf-8")
        digest.update(len(encoded_label).to_bytes(4, "big"))
        digest.update(encoded_label)
        digest.update(sha256(secret_material).digest())
    return digest.hexdigest()


def _execute_flta(
    *,
    runtime: ExperimentRuntime,
    mode: RunMode,
    artifact_stem: str,
    progress_stream: TextIO | None,
    comparison_dataset_split: DatasetSplit | None = None,
) -> _ExecutionTotals:
    trainer = runtime.trainer
    if trainer is None:
        raise RuntimeError("FLTA runtime has no trainer")
    config = runtime.config
    event_log_path = (
        config.paths.training_log_path.parent
        / f"{artifact_stem}.jsonl"
    )
    if mode is RunMode.TRAIN:
        global_steps_before = trainer.global_training_steps
        result = trainer.train(
            progress_stream=progress_stream,
            event_log_path=event_log_path,
            manifest_path=(
                config.paths.manifest_dir
                / f"{artifact_stem}-trainer.json"
            ),
            checkpoint_dir=(
                config.paths.checkpoint_dir / artifact_stem
            ),
            tensorboard_log_dir=(
                config.paths.tensorboard_log_dir / artifact_stem
            ),
            plot_dir=(
                config.paths.output_root / "plots" / artifact_stem
            ),
        )
        return _ExecutionTotals(
            episode_count=result.training_episodes_run,
            evaluation_episode_count=(
                result.evaluation_episodes_run
            ),
            global_step_count=(
                trainer.global_training_steps - global_steps_before
            ),
            platform_profit_totals=(
                result.platform_profit_totals
            ),
            platform_profit_breakdowns=(
                result.platform_profit_breakdowns
            ),
            rl_opportunity_loss_totals=result.rl_opportunity_loss_totals,
            fare_endowment_totals=result.fare_endowment_totals,
            process_audit=trainer.audit_snapshot.to_dict(),
            cooperation_metrics=(
                runtime.environment.serving_quality.to_dict()
            ),
        )

    evaluation_split = (
        comparison_dataset_split
        if comparison_dataset_split is not None
        else _dataset_split_for_mode(mode)
    )
    if not isinstance(evaluation_split, DatasetSplit):
        raise TypeError("comparison_dataset_split must be a DatasetSplit")
    if evaluation_split is DatasetSplit.TRAIN:
        raise ValueError(
            "comparison_dataset_split cannot select the training split"
        )
    validation_runner = _DetachedValidationRunner(
        config=config,
        prepared_splits=runtime.prepared_splits,
        config_resolution=runtime.config_resolution,
        dataset_split=evaluation_split,
    )
    after_episode = trainer.completed_training_episodes
    metric_artifacts = (
        TrainingMetricArtifactManager(
            output_dir=(
                config.paths.output_root / "plots" / artifact_stem
            ),
            platform_ids=config.platform_ids,
        )
        if config.training.plot_enabled
        else None
    )
    with JsonlEventLogger(event_log_path) as event_log:
        with (
            TensorBoardMetricLogger(
                log_dir=(
                    config.paths.tensorboard_log_dir / artifact_stem
                ),
                enabled=config.training.tensorboard_enabled,
                flush_secs=config.training.tensorboard_flush_secs,
                purge_step=0,
            ) as tensorboard,
            TerminalProgress(
                total=1,
                enabled=config.progress.enabled,
                min_interval_s=config.progress.min_interval_s,
                description="evaluation",
                stream=progress_stream,
            ) as progress,
        ):
            result = validation_runner(
                trainer.checkpoint_state(),
                config.derive_seed(
                    (
                        SeedDomain.FINAL_TEST
                        if mode is RunMode.TEST
                        else SeedDomain.EVALUATION
                    )
                ),
            )
            event_log.emit(
                "evaluation_completed",
                episode_id=result.episode_id,
                global_steps=result.global_step_count,
                **result.profit_report_dict(),
                cooperation_metrics=dict(
                    result.cooperation_metrics
                ),
                monitoring_metrics=result.monitoring_metrics_dict(),
            )
            for step_index, step_metrics in enumerate(
                result.evaluation_step_metrics
            ):
                event_log.emit(
                    "evaluation_step_completed",
                    after_episode=after_episode,
                    step=step_index,
                    monitoring_metrics={
                        platform_id: values.to_dict()
                        for platform_id, values in step_metrics.items()
                    },
                )
            tensorboard.log_evaluation_episode(
                after_episode=after_episode,
                platform_profit_totals=result.platform_profit_totals,
                platform_profit_breakdowns=(
                    result.platform_profit_breakdowns
                ),
                rl_opportunity_loss_totals=(
                    result.rl_opportunity_loss_totals
                ),
                rl_local_cost_totals=result.rl_local_cost_totals,
                rl_cross_payment_totals=result.rl_cross_payment_totals,
                rl_lost_fare_totals=result.rl_lost_fare_totals,
                fare_endowment_totals=result.fare_endowment_totals,
                origin_reconciliation_errors=(
                    result.origin_reconciliation_errors
                ),
                platform_reconciliation_errors=(
                    result.platform_reconciliation_errors
                ),
                cooperation_metrics=result.cooperation_metrics,
                monitoring_metrics_by_platform=(
                    result.monitoring_metrics_by_platform
                ),
            )
            tensorboard.log_evaluation_steps(
                after_episode=after_episode,
                steps=result.evaluation_step_metrics,
            )
            if metric_artifacts is not None:
                metric_artifacts.record_evaluation_episode(
                    after_episode=after_episode,
                    steps=result.evaluation_step_metrics,
                    smoothing_window=(
                        config.training.plot_smoothing_window
                    ),
                )
            progress.advance(
                postfix={
                    "steps": result.global_step_count,
                    "fl_version": (
                        result.final_federated_model_version
                    ),
                }
            )
    return _ExecutionTotals(
        episode_count=0,
        evaluation_episode_count=1,
        global_step_count=result.global_step_count,
        platform_profit_totals=result.platform_profit_totals,
        platform_profit_breakdowns=(
            result.platform_profit_breakdowns
        ),
        rl_opportunity_loss_totals=result.rl_opportunity_loss_totals,
        fare_endowment_totals=result.fare_endowment_totals,
        process_audit=trainer.audit_snapshot.to_dict(),
        cooperation_metrics=result.cooperation_metrics,
    )


def _execute_greedy(
    *,
    runtime: ExperimentRuntime,
    mode: RunMode,
    artifact_stem: str,
    progress_stream: TextIO | None,
    comparison_dataset_split: DatasetSplit | None = None,
) -> _ExecutionTotals:
    config = runtime.config
    if mode is RunMode.TRAIN:
        environment = runtime.environment
        policies = runtime.greedy_policies
    else:
        evaluation_split = (
            comparison_dataset_split
            if comparison_dataset_split is not None
            else _dataset_split_for_mode(mode)
        )
        if not isinstance(evaluation_split, DatasetSplit):
            raise TypeError("comparison_dataset_split must be a DatasetSplit")
        if evaluation_split is DatasetSplit.TRAIN:
            raise ValueError(
                "comparison_dataset_split cannot select the training split"
            )
        prepared = runtime.prepared_splits.by_split[evaluation_split]
        randomness = _build_runtime_randomness(config)
        services = _build_environment_services(
            config=config,
            prepared=prepared,
            private_random_providers=(
                randomness.private_random_providers
            ),
        )
        environment = Environment.from_prepared(
            config=config,
            prepared=prepared,
            **services.environment_kwargs(),
        )
        policies = MappingProxyType(
            {
                platform_id: GreedyParcelPolicy(
                    platform_id=platform_id,
                    road_network=prepared.road_network,
                    greedy_config=config.greedy,
                    routing_config=config.routing,
                    travel_cost_per_km=(
                        config.reward.travel_cost_per_km
                    ),
                )
                for platform_id in config.platform_ids
            }
        )
    episode_count = (
        config.training.total_episodes
        if mode is RunMode.TRAIN
        else 1
    )
    event_log_path = (
        config.paths.training_log_path.parent
        / f"{artifact_stem}.jsonl"
    )
    total_steps = 0
    rl_opportunity_loss_totals = _zero_rewards(config)
    fare_endowment_totals = _zero_rewards(config)
    profit_breakdowns = _zero_profit_breakdowns(config)
    action_counts = {action.name: 0 for action in ParcelAction}
    outcome_counts = {
        outcome.value: 0 for outcome in DecisionOutcomeCode
    }
    lifecycle_counts = {
        "pickup_collected": 0,
        "pickup_unloaded": 0,
        "dropoff_delivered": 0,
        "station_return_started": 0,
        "expired_pickup": 0,
        "local_assignment": 0,
        "cross_assignment": 0,
    }
    with JsonlEventLogger(event_log_path) as event_log:
        with TerminalProgress(
            total=episode_count,
            enabled=config.progress.enabled,
            min_interval_s=config.progress.min_interval_s,
            description=(
                "baseline" if mode is RunMode.TRAIN else "evaluation"
            ),
            stream=progress_stream,
        ) as progress:
            for episode_index in range(episode_count):
                domain = (
                    SeedDomain.TRAIN_SHUFFLE
                    if mode is RunMode.TRAIN
                    else (
                        SeedDomain.FINAL_TEST
                        if mode is RunMode.TEST
                        else SeedDomain.EVALUATION
                    )
                )
                (
                    steps,
                    episode_rl_opportunity_loss_totals,
                    episode_fare_endowment_totals,
                    episode_profit_breakdowns,
                    episode_actions,
                    episode_outcomes,
                    episode_lifecycle,
                ) = _run_greedy_episode(
                    config=config,
                    environment=environment,
                    policies=policies,
                    seed=config.derive_seed(
                        domain,
                        stream_index=episode_index,
                    ),
                )
                total_steps += steps
                for name, count in episode_actions.items():
                    action_counts[name] += count
                for name, count in episode_outcomes.items():
                    outcome_counts[name] += count
                for name, count in episode_lifecycle.items():
                    lifecycle_counts[name] += count
                rl_opportunity_loss_totals = {
                    platform_id: fsum(
                        (
                            rl_opportunity_loss_totals[platform_id],
                            episode_rl_opportunity_loss_totals[
                                platform_id
                            ],
                        )
                    )
                    for platform_id in config.platform_ids
                }
                fare_endowment_totals = {
                    platform_id: fsum(
                        (
                            fare_endowment_totals[platform_id],
                            episode_fare_endowment_totals[platform_id],
                        )
                    )
                    for platform_id in config.platform_ids
                }
                profit_breakdowns = {
                    platform_id: add_platform_profit_breakdowns(
                        profit_breakdowns[platform_id],
                        episode_profit_breakdowns[platform_id],
                    )
                    for platform_id in config.platform_ids
                }
                episode_profit_totals = {
                    platform_id: platform_profit_total(
                        episode_profit_breakdowns[platform_id]
                    )
                    for platform_id in config.platform_ids
                }
                event_log.emit(
                    "episode_completed",
                    episode=episode_index + 1,
                    global_steps=steps,
                    **profit_report_payload(
                        platform_profit_totals=(
                            episode_profit_totals
                        ),
                        platform_profit_breakdowns=(
                            episode_profit_breakdowns
                        ),
                        rl_opportunity_loss_totals=(
                            episode_rl_opportunity_loss_totals
                        ),
                        fare_endowment_totals=(
                            episode_fare_endowment_totals
                        ),
                    ),
                    cooperation_metrics=(
                        environment.serving_quality.to_dict()
                    ),
                )
                progress.advance(
                    postfix={
                        "episode": episode_index + 1,
                        "steps": steps,
                    }
                )
    profit_totals = {
        platform_id: platform_profit_total(
            profit_breakdowns[platform_id]
        )
        for platform_id in config.platform_ids
    }
    return _ExecutionTotals(
        episode_count=(
            episode_count if mode is RunMode.TRAIN else 0
        ),
        evaluation_episode_count=(
            0 if mode is RunMode.TRAIN else 1
        ),
        global_step_count=total_steps,
        platform_profit_totals=profit_totals,
        platform_profit_breakdowns=profit_breakdowns,
        rl_opportunity_loss_totals=rl_opportunity_loss_totals,
        fare_endowment_totals=fare_endowment_totals,
        process_audit={
            "episode_count": episode_count,
            "joint_step_count": total_steps,
            "clock_advance_count": total_steps,
            "federation_attempt_count": 0,
            "federation_commit_count": 0,
            "action_counts": action_counts,
            "outcome_counts": outcome_counts,
            "lifecycle_counts": lifecycle_counts,
        },
        cooperation_metrics=environment.serving_quality.to_dict(),
    )


def _run_greedy_episode(
    *,
    config: ExperimentConfig,
    environment: Environment,
    policies: Mapping[str, GreedyParcelPolicy],
    seed: int,
) -> tuple[
    int,
    Mapping[str, float],
    Mapping[str, float],
    Mapping[str, PlatformProfitBreakdown],
    Mapping[str, int],
    Mapping[str, int],
    Mapping[str, int],
]:
    observations = environment.reset(seed)
    rl_opportunity_loss_totals = _zero_rewards(config)
    fare_endowment_totals = _zero_rewards(config)
    action_counts = {action.name: 0 for action in ParcelAction}
    outcome_counts = {
        outcome.value: 0 for outcome in DecisionOutcomeCode
    }
    step_count = 0
    while not environment.done:
        if (
            config.training.max_steps_per_episode is not None
            and step_count >= config.training.max_steps_per_episode
        ):
            raise RuntimeError(
                "max_steps_per_episode reached before terminal"
            )
        actions = {
            platform_id: policies[
                platform_id
            ].decide(
                build_neutral_greedy_context(
                    observation=observations[platform_id],
                    config=config,
                )
            )
            for platform_id in config.platform_ids
        }
        for batch in actions.values():
            for decision in batch.decisions:
                action_counts[decision.action.name] += 1
        joint_result = environment.step(actions)
        for platform_result in joint_result.platform_results.values():
            for outcome in platform_result.decision_outcomes:
                outcome_counts[outcome.outcome_code.value] += 1
        rl_opportunity_loss_totals = {
            platform_id: fsum(
                (
                    rl_opportunity_loss_totals[platform_id],
                    normalize_decision_reward(
                        fsum(
                            event.raw_amount
                            for event in joint_result.platform_results[
                                platform_id
                            ].rl_loss_events
                        ),
                        config.reward.normalization_scale,
                    ),
                )
            )
            for platform_id in config.platform_ids
        }
        fare_endowment_totals = {
            platform_id: fsum(
                (
                    fare_endowment_totals[platform_id],
                    fsum(
                        attribution.raw_item_economic_reward_amount
                        for attribution in joint_result.platform_results[
                            platform_id
                        ].item_economic_attributions
                    ),
                    fsum(
                        -event.raw_amount
                        for event in joint_result.platform_results[
                            platform_id
                        ].rl_loss_events
                    ),
                )
            )
            for platform_id in config.platform_ids
        }
        observations = joint_result.next_platform_observations
        step_count += 1
    metrics = environment.metrics
    if frozenset(metrics.platform_profit_breakdowns) != frozenset(
        config.platform_ids
    ):
        raise RuntimeError(
            "greedy environment profit metrics omit a platform"
        )
    lifecycle_counts = {
        "pickup_collected": metrics.pickup_collected_count,
        "pickup_unloaded": metrics.pickup_unloaded_count,
        "dropoff_delivered": metrics.dropoff_delivered_count,
        "station_return_started": (
            metrics.station_return_started_count
        ),
        "expired_pickup": metrics.expired_pickup_count,
        "local_assignment": metrics.local_assignment_count,
        "cross_assignment": metrics.cross_assignment_count,
    }
    return (
        step_count,
        MappingProxyType(rl_opportunity_loss_totals),
        MappingProxyType(fare_endowment_totals),
        metrics.platform_profit_breakdowns,
        MappingProxyType(action_counts),
        MappingProxyType(outcome_counts),
        MappingProxyType(lifecycle_counts),
    )


def _experiment_manifest(
    runtime: ExperimentRuntime,
    summary: ExperimentRunSummary,
    *,
    data_splits_manifest_path: Path,
    split_partition_paths: Mapping[DatasetSplit, Path],
    active_split: DatasetSplit | None = None,
) -> dict[str, Any]:
    config = runtime.config
    active_split = (
        _dataset_split_for_mode(summary.mode)
        if active_split is None
        else active_split
    )
    if not isinstance(active_split, DatasetSplit):
        raise TypeError("active_split must be a DatasetSplit")
    prepared = runtime.prepared_splits.by_split[active_split]
    partition = prepared.task_partition.manifest
    counts = {
        platform_id: {
            "pickup_count": len(
                prepared.task_partition.datasets[
                    platform_id
                ].pickup_parcels
            ),
            "dropoff_count": len(
                prepared.task_partition.datasets[
                    platform_id
                ].dropoff_parcels
            ),
        }
        for platform_id in config.platform_ids
    }
    seed_audit = {
        f"{domain.value}:{platform_id or 'GLOBAL'}": (
            config.derive_seed(domain, platform_id)
        )
        for domain in SeedDomain
        for platform_id in (None, *config.platform_ids)
    }
    resolved_config_fingerprint = config.snapshot_fingerprint()
    data_splits = runtime.prepared_splits.to_manifest_dict(
        active_role=active_split,
        partition_manifest_paths={
            split: str(path)
            for split, path in split_partition_paths.items()
        },
    )
    data_splits["manifest_path"] = str(data_splits_manifest_path)
    payload: dict[str, Any] = {
        "schema_version": EXPERIMENT_MANIFEST_SCHEMA_VERSION,
        "method": runtime.method.value,
        "mode": summary.mode.value,
        "config_fingerprint": resolved_config_fingerprint,
        "resolved_config_fingerprint": resolved_config_fingerprint,
        "config_resolution": (
            runtime.config_resolution.to_manifest_dict()
        ),
        "behavior_versions": behavior_versions(),
        "source_control": source_control_provenance(),
        "runtime_randomness": (
            runtime.randomness_audit.to_manifest_dict()
        ),
        "data_split": {
            "status": "configured",
            "role": active_split.value,
            "held_out": active_split is not DatasetSplit.TRAIN,
            "partition_fingerprint": partition.fingerprint,
            "fleet_fingerprint": (
                prepared.fleet_fingerprint
            ),
        },
        "data_splits": data_splits,
        "config": config.to_snapshot_dict(),
        "partition": {
            "dataset_split": active_split.value,
            "fingerprint": partition.fingerprint,
            "algorithm_version": partition.algorithm_version,
            "entry_count": len(partition.entries),
            "platform_counts": counts,
            "path": str(summary.partition_manifest_path),
        },
        "seed_audit": dict(sorted(seed_audit.items())),
        "model": {
            "decision_model": (
                "private_ddqn"
                if runtime.method is ExperimentMethod.FLTA
                else "deterministic_greedy"
            ),
            "private_model_count": len(runtime.ddqn_agents),
            "federated_round_id": runtime.federated_round_id,
            "federated_model_version": (
                runtime.federated_model_version
            ),
        },
        "execution": summary.to_dict(),
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    payload["manifest_fingerprint"] = sha256(
        canonical.encode("utf-8")
    ).hexdigest()
    return payload


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(
                dict(payload),
                stream,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            )
            stream.write("\n")
        temporary.replace(target)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _zero_rewards(config: ExperimentConfig) -> dict[str, float]:
    return {
        platform_id: 0.0 for platform_id in config.platform_ids
    }


def observations_are_platform_private(
    observations: Mapping[str, PlatformObservation],
) -> bool:
    """Return whether every observation contains only its own platform state."""
    return all(
        observation.platform_id == platform_id
        and all(
            pickup.origin_platform_id == platform_id
            for pickup in observation.waiting_pickups
        )
        and all(
            vehicle.platform_id == platform_id
            for vehicle in observation.vehicles
        )
        for platform_id, observation in observations.items()
    )
