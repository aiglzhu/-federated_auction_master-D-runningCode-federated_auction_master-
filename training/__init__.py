"""Synchronous multi-platform training orchestration."""

from training.Trainer import (
    EpisodeTrainingResult,
    FederationRoundResult,
    MultiPlatformTrainer,
    OwnReleaseHistoryCheckpoint,
    OwnReleaseHistoryLedger,
    OwnReleaseHistoryPreview,
    OwnReleaseOutcomeRecord,
    ReleaseDecisionEvidence,
    TrainerCheckpoint,
    TrainingAuditSnapshot,
    TrainingRunResult,
    TrainingStepResult,
)
from training.Experiment import (
    ExperimentMethod,
    ExperimentRunSummary,
    ExperimentRuntime,
    RunMode,
    build_experiment_runtime,
    execute_experiment,
)

__all__ = [
    "EpisodeTrainingResult",
    "FederationRoundResult",
    "MultiPlatformTrainer",
    "OwnReleaseHistoryCheckpoint",
    "OwnReleaseHistoryLedger",
    "OwnReleaseHistoryPreview",
    "OwnReleaseOutcomeRecord",
    "ReleaseDecisionEvidence",
    "TrainerCheckpoint",
    "TrainingAuditSnapshot",
    "TrainingRunResult",
    "TrainingStepResult",
    "ExperimentMethod",
    "ExperimentRunSummary",
    "ExperimentRuntime",
    "RunMode",
    "build_experiment_runtime",
    "execute_experiment",
]
