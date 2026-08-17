"""Post-phase real-environment smoke: build, train 3, eval 1, check invariants.

Uses the batch-shared opportunity-loss contract: origin and platform
reconciliation identities must hold within float tolerance, lifecycle must
fire, and the final evaluation must be economically positive.  The config
profile mirrors the historical 0816 ablation overrides minus the deleted
shaping parameters.
"""

from __future__ import annotations

from dataclasses import replace
from math import isclose
from pathlib import Path

from config import smoke_experiment_config

TRAIN_EPISODES = 3
EVAL_SEED_OFFSET = 999


def build_config(output_root: Path):
    cfg = smoke_experiment_config(output_root=output_root)
    cfg = replace(
        cfg,
        dataset=replace(
            cfg.dataset,
            pickup_count_per_platform=24,
            dropoff_count_per_platform=8,
        ),
        parcel=replace(
            cfg.parcel,
            pickup_deadline_min_s=120,
            pickup_deadline_max_s=600,
        ),
        ev=replace(
            cfg.ev,
            vehicles_per_platform=8,
            vehicle_capacity=10,
            dropoff_load_target=5,
            platform_overrides=(),
        ),
        ddqn=replace(
            cfg.ddqn,
            epsilon_start=1.0,
            epsilon_end=0.05,
            epsilon_decay_batches=240,
            batch_size=16,
            replay_capacity=4000,
            warmup_transitions=16,
            target_sync_interval_steps=8,
        ),
        federated=replace(
            cfg.federated,
            round_interval_episodes=10_000,
        ),
        training=replace(
            cfg.training,
            total_episodes=TRAIN_EPISODES,
            max_steps_per_episode=30,
            evaluation_interval_episodes=10_000,
            checkpoint_interval_episodes=10_000,
        ),
    )
    cfg.validate()
    return cfg


def main() -> None:
    cfg = build_config(Path("output") / "_smoke_check")
    from training.Experiment import ExperimentMethod, build_experiment_runtime

    runtime = build_experiment_runtime(
        config=cfg,
        method=ExperimentMethod.FLTA,
    )
    trainer = runtime.trainer
    assert trainer is not None
    try:
        for episode in range(TRAIN_EPISODES):
            result = trainer.run_episode(
                seed=cfg.master_seed + episode,
                explore=True,
                learning=True,
            )
            for platform_id in cfg.platform_ids:
                for name in (
                    "origin_reconciliation_errors",
                    "platform_reconciliation_errors",
                ):
                    value = getattr(result, name)[platform_id]
                    assert isclose(value, 0.0, abs_tol=1e-9), (
                        f"reconciliation drift: {platform_id} {name} {value}"
                    )
        eval_result = trainer.run_episode(
            seed=cfg.master_seed + EVAL_SEED_OFFSET,
            explore=False,
            learning=False,
        )
        lifecycle = dict(trainer.audit_snapshot.lifecycle_counts)
        assert lifecycle.get("station_return_started", 0) > 0, lifecycle
        assert lifecycle.get("dropoff_delivered", 0) > 0, lifecycle
        assert sum(eval_result.platform_profit_totals.values()) > 0.0
        print("SMOKE OK", lifecycle)
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
