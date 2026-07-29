"""Production assembly and execution for greedy and FLTA experiments."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
import json
from math import fsum, isclose, isfinite
from pathlib import Path
import secrets
from tempfile import NamedTemporaryFile
from types import MappingProxyType
from typing import Any, Mapping, TextIO

from artifact_schema import (
    EXPERIMENT_MANIFEST_SCHEMA_VERSION,
    PROFIT_REPORT_SCHEMA_VERSION,
    behavior_versions,
    source_control_provenance,
)
from baseline.Greedy import (
    GreedyLocalMatcher,
    GreedyParcelPolicy,
    build_neutral_greedy_context,
)
from config import (
    ConfigSource,
    DatasetSplit,
    ExperimentConfig,
    ResolvedExperimentConfig,
    SeedDomain,
)
from env.Domain import (
    DecisionOutcomeCode,
    ParcelAction,
    PlatformObservation,
    PlatformProfitBreakdown,
)
from env.Environment import (
    Environment,
    PreparedEnvironment,
    PreparedEnvironmentSplits,
)
from flta.Auction import PaperAuctioneer, ServingQualityLedger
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
from training.Trainer import MultiPlatformTrainer
from training.utils.ProgressUtils import JsonlEventLogger, TerminalProgress
from utility import (
    add_platform_profit_breakdowns,
    platform_profit_total,
)


class ExperimentMethod(str, Enum):
    """Supported decision implementations."""

    GREEDY = "greedy"
    FLTA = "flta"


class RunMode(str, Enum):
    """Supported entry-point modes."""

    TRAIN = "train"
    EVAL = "eval"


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

    def __post_init__(self) -> None:
        self.config_resolution.validate()
        if self.config_resolution.config != self.config:
            raise ValueError(
                "runtime config resolution differs from config"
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

        return self.prepared_splits.train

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


def _zero_profit_breakdowns(
    config: ExperimentConfig,
) -> dict[str, PlatformProfitBreakdown]:
    return {
        platform_id: PlatformProfitBreakdown()
        for platform_id in config.platform_ids
    }


def _profit_report_dict(
    *,
    platform_profit_totals: Mapping[str, float],
    platform_profit_breakdowns: Mapping[
        str,
        PlatformProfitBreakdown,
    ],
    action_reward_totals: Mapping[str, float],
) -> dict[str, Any]:
    return {
        "profit_report_schema_version": PROFIT_REPORT_SCHEMA_VERSION,
        "platform_profit_totals": dict(platform_profit_totals),
        "platform_profit_breakdowns": {
            platform_id: breakdown.to_dict()
            for platform_id, breakdown
            in platform_profit_breakdowns.items()
        },
        "action_reward_totals": dict(action_reward_totals),
        "platform_reward_totals": dict(action_reward_totals),
        "deprecated_aliases": {
            "platform_reward_totals": "action_reward_totals"
        },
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
    action_reward_totals: Mapping[str, float]
    process_audit: Mapping[str, Any]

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
            in sorted(self.action_reward_totals.items())
        }
        if any(
            not isinstance(platform_id, str)
            or not platform_id
            or not isfinite(profits[platform_id])
            or not isfinite(rewards.get(platform_id, float("nan")))
            for platform_id in profits
        ):
            raise ValueError(
                "summary profit and reward totals must be finite"
            )
        if not (
            profits.keys()
            == breakdowns.keys()
            == rewards.keys()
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
            "action_reward_totals",
            MappingProxyType(rewards),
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
            "profit_report_schema_version": (
                PROFIT_REPORT_SCHEMA_VERSION
            ),
            "platform_profit_totals": dict(
                self.platform_profit_totals
            ),
            "platform_profit_breakdowns": {
                platform_id: breakdown.to_dict()
                for platform_id, breakdown
                in self.platform_profit_breakdowns.items()
            },
            "action_reward_totals": dict(
                self.action_reward_totals
            ),
            "platform_reward_totals": dict(
                self.action_reward_totals
            ),
            "deprecated_aliases": {
                "platform_reward_totals": "action_reward_totals"
            },
            "process_audit": dict(self.process_audit),
        }

    @property
    def platform_reward_totals(self) -> Mapping[str, float]:
        """Deprecated alias for action-attributable rewards."""
        return self.action_reward_totals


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
    action_reward_totals: Mapping[str, float]
    process_audit: Mapping[str, Any]


def build_experiment_runtime(
    *,
    config: ExperimentConfig,
    method: ExperimentMethod | str,
    checkpoint_path: Path | None = None,
    config_resolution: ResolvedExperimentConfig | None = None,
) -> ExperimentRuntime:
    """Build a complete runtime without reading legacy JSON settings."""
    resolved_method = ExperimentMethod(method)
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
    config.prepare_output_directories()
    prepared_splits = (
        Environment.prepare_split_bundle_from_config(config)
    )
    prepared = prepared_splits.train
    services = _build_environment_services(
        config=config,
        prepared=prepared,
    )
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
        )

    agents = {
        platform_id: PrivateDDQNAgent.from_experiment_config(
            platform_id=platform_id,
            experiment_config=config,
            device=config.training.device,
        )
        for platform_id in config.platform_ids
    }
    checkpoint = (
        None
        if checkpoint_path is None
        else MultiPlatformTrainer.load_checkpoint_file(
            Path(checkpoint_path)
        )
    )
    if (
        checkpoint is not None
        and config.flta_mode.federation_enabled
    ):
        server, clients = (
            MultiPlatformTrainer.resume_federation_components(
                config=config,
                checkpoint=checkpoint,
                pairwise_key_providers=(
                    _build_pairwise_providers(config)
                ),
                device=config.training.device,
            )
        )
    else:
        server, clients = _build_federated_components(config)
    flta = FLTA(
        config=config,
        ddqn_agents=agents,
        local_observation_encoders={
            platform_id: ConfiguredLocalObservationEncoder(
                platform_id=platform_id,
                config=config,
                road_network=prepared.road_network,
            )
            for platform_id in config.platform_ids
        },
        authorized_feature_encoders=(
            {
                platform_id: ConfiguredAuthorizedFeatureEncoder(
                    platform_id=platform_id,
                    config=config,
                )
                for platform_id in config.platform_ids
            }
            if config.flta_mode.federation_enabled
            else {}
        ),
        federated_clients=clients,
        environment_services=services,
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
    )
    if checkpoint is not None:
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
    )


def execute_experiment(
    *,
    runtime: ExperimentRuntime,
    mode: RunMode | str,
    progress_stream: TextIO | None = None,
) -> ExperimentRunSummary:
    """Execute one configured run and write partition/experiment manifests."""
    resolved_mode = RunMode(mode)
    config = runtime.config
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
    partition_path = split_partition_paths[DatasetSplit.TRAIN]
    data_splits_manifest_path = (
        config.paths.manifest_dir
        / f"{artifact_stem}-data-splits.json"
    )
    full_data_splits_manifest = (
        runtime.prepared_splits.to_manifest_dict(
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

    totals = (
        _execute_flta(
            runtime=runtime,
            mode=resolved_mode,
            artifact_stem=artifact_stem,
            progress_stream=progress_stream,
        )
        if runtime.method is ExperimentMethod.FLTA
        else _execute_greedy(
            runtime=runtime,
            mode=resolved_mode,
            artifact_stem=artifact_stem,
            progress_stream=progress_stream,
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
        partition_fingerprint=runtime.partition_fingerprint,
        partition_manifest_path=partition_path,
        experiment_manifest_path=manifest_path,
        platform_profit_totals=totals.platform_profit_totals,
        platform_profit_breakdowns=(
            totals.platform_profit_breakdowns
        ),
        action_reward_totals=totals.action_reward_totals,
        process_audit=totals.process_audit,
    )
    _write_json_atomic(
        manifest_path,
        _experiment_manifest(
            runtime,
            summary,
            data_splits_manifest_path=data_splits_manifest_path,
            split_partition_paths=split_partition_paths,
        ),
    )
    return summary


def _build_environment_services(
    *,
    config: ExperimentConfig,
    prepared: PreparedEnvironment,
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
    providers = {
        platform_id: HMACPrivateRandomProvider(
            secrets.token_bytes(32),
            provider_name=config.privacy.dp_rng_provider_name,
        )
        for platform_id in platform_ids
    }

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
        auctioneer=PaperAuctioneer(config=config.auction),
        serving_quality_tracker=ServingQualityLedger.from_config(
            platform_ids=platform_ids,
            config=config.auction,
        ),
    )


def _build_federated_components(
    config: ExperimentConfig,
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
        _build_pairwise_providers(config)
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


def _build_pairwise_providers(
    config: ExperimentConfig,
) -> Mapping[str, HMACPairwiseKeyProvider]:
    platform_ids = config.platform_ids
    pair_keys = {
        (left, right): secrets.token_bytes(32)
        for left_index, left in enumerate(platform_ids)
        for right in platform_ids[left_index + 1 :]
    }
    return MappingProxyType(
        {
            platform_id: HMACPairwiseKeyProvider(
                platform_id=platform_id,
                provider_name=(
                    config.federated.pairwise_mask_provider_name
                ),
                shared_secrets_by_peer_id={
                    peer_id: pair_keys[
                        tuple(sorted((platform_id, peer_id)))
                    ]
                    for peer_id in platform_ids
                    if peer_id != platform_id
                },
            )
            for platform_id in platform_ids
        }
    )


def _execute_flta(
    *,
    runtime: ExperimentRuntime,
    mode: RunMode,
    artifact_stem: str,
    progress_stream: TextIO | None,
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
            action_reward_totals=result.action_reward_totals,
            process_audit=trainer.audit_snapshot.to_dict(),
        )

    with JsonlEventLogger(event_log_path) as event_log:
        with TerminalProgress(
            total=1,
            enabled=config.progress.enabled,
            min_interval_s=config.progress.min_interval_s,
            description="evaluation",
            stream=progress_stream,
        ) as progress:
            result = trainer.run_episode(
                seed=config.derive_seed(
                    SeedDomain.EVALUATION
                ),
                explore=False,
                learning=False,
            )
            event_log.emit(
                "evaluation_completed",
                episode_id=result.episode_id,
                global_steps=result.global_step_count,
                **result.profit_report_dict(),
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
        action_reward_totals=result.action_reward_totals,
        process_audit=trainer.audit_snapshot.to_dict(),
    )


def _execute_greedy(
    *,
    runtime: ExperimentRuntime,
    mode: RunMode,
    artifact_stem: str,
    progress_stream: TextIO | None,
) -> _ExecutionTotals:
    config = runtime.config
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
    action_rewards = _zero_rewards(config)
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
                    else SeedDomain.EVALUATION
                )
                (
                    steps,
                    episode_action_rewards,
                    episode_profit_breakdowns,
                    episode_actions,
                    episode_outcomes,
                    episode_lifecycle,
                ) = _run_greedy_episode(
                    runtime=runtime,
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
                action_rewards = {
                    platform_id: fsum(
                        (
                            action_rewards[platform_id],
                            episode_action_rewards[platform_id],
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
                    **_profit_report_dict(
                        platform_profit_totals=(
                            episode_profit_totals
                        ),
                        platform_profit_breakdowns=(
                            episode_profit_breakdowns
                        ),
                        action_reward_totals=(
                            episode_action_rewards
                        ),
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
            1 if mode is RunMode.EVAL else 0
        ),
        global_step_count=total_steps,
        platform_profit_totals=profit_totals,
        platform_profit_breakdowns=profit_breakdowns,
        action_reward_totals=action_rewards,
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
    )


def _run_greedy_episode(
    *,
    runtime: ExperimentRuntime,
    seed: int,
) -> tuple[
    int,
    Mapping[str, float],
    Mapping[str, PlatformProfitBreakdown],
    Mapping[str, int],
    Mapping[str, int],
    Mapping[str, int],
]:
    config = runtime.config
    observations = runtime.environment.reset(seed)
    rewards = _zero_rewards(config)
    action_counts = {action.name: 0 for action in ParcelAction}
    outcome_counts = {
        outcome.value: 0 for outcome in DecisionOutcomeCode
    }
    step_count = 0
    while not runtime.environment.done:
        if (
            config.training.max_steps_per_episode is not None
            and step_count >= config.training.max_steps_per_episode
        ):
            raise RuntimeError(
                "max_steps_per_episode reached before terminal"
            )
        actions = {
            platform_id: runtime.greedy_policies[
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
        joint_result = runtime.environment.step(actions)
        for platform_result in joint_result.platform_results.values():
            for outcome in platform_result.decision_outcomes:
                outcome_counts[outcome.outcome_code.value] += 1
        rewards = {
            platform_id: fsum(
                (
                    rewards[platform_id],
                    *(
                        outcome.reward_amount
                        for outcome in joint_result.platform_results[
                            platform_id
                        ].decision_outcomes
                    ),
                    *(
                        adjustment.reward_adjustment_amount
                        for adjustment in joint_result.platform_results[
                            platform_id
                        ].boundary_adjustments
                    ),
                )
            )
            for platform_id in config.platform_ids
        }
        observations = joint_result.next_platform_observations
        step_count += 1
    metrics = runtime.environment.metrics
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
        MappingProxyType(rewards),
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
) -> dict[str, Any]:
    config = runtime.config
    partition = runtime.prepared.task_partition.manifest
    counts = {
        platform_id: {
            "pickup_count": len(
                runtime.prepared.task_partition.datasets[
                    platform_id
                ].pickup_parcels
            ),
            "dropoff_count": len(
                runtime.prepared.task_partition.datasets[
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
        "data_split": {
            "status": "configured",
            "role": DatasetSplit.TRAIN.value,
            "held_out": False,
            "partition_fingerprint": partition.fingerprint,
            "fleet_fingerprint": (
                runtime.prepared.fleet_fingerprint
            ),
        },
        "data_splits": data_splits,
        "config": config.to_snapshot_dict(),
        "partition": {
            "dataset_split": DatasetSplit.TRAIN.value,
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
