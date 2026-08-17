"""Platform-level batch-shared opportunity-loss return contract.

These tests pin the update-0817 contract: every origin pickup contributes
exactly one terminal RL loss event (-cost, -payment, or -fare), serving and
drop-off income never enter the RL reward, and each finalized replay batch
carries one shared normalized reward over one shared successor.
"""

from __future__ import annotations

from math import fsum
from pathlib import Path

import pytest

from config import synthetic_experiment_config
from env.Domain import RLLossEventType
from training.Experiment import ExperimentMethod, build_experiment_runtime


def test_synthetic_episode_rl_loss_events_are_exactly_once_and_shared(
    tmp_path: Path,
) -> None:
    """§29 G/H/I/K: exactly-once terminal events and batch-shared replay totals."""

    config = synthetic_experiment_config(output_root=tmp_path / "run")
    runtime = build_experiment_runtime(
        config=config,
        method=ExperimentMethod.FLTA,
    )
    try:
        trainer = runtime.trainer
        assert trainer is not None
        trainer.start_episode(
            seed=config.master_seed,
            explore=True,
            learning=True,
        )
        events_by_platform: dict[str, list] = {
            platform_id: [] for platform_id in config.platform_ids
        }
        while not runtime.environment.done:
            step = trainer.step()
            for platform_id, platform_result in (
                step.joint_result.platform_results.items()
            ):
                events_by_platform[platform_id].extend(
                    platform_result.rl_loss_events
                )
        result = trainer.finish_episode()

        fare = config.parcel.synthetic_pickup_fare_amount
        scale = config.reward.normalization_scale
        for platform_id in config.platform_ids:
            events = events_by_platform[platform_id]
            parcel_ids = [event.parcel_id for event in events]
            # Exactly-once: a parcel never contributes two terminal events.
            assert len(set(parcel_ids)) == len(parcel_ids)
            for event in events:
                assert event.origin_platform_id == platform_id
                if event.event_type is RLLossEventType.UNSERVED_FARE_LOSS:
                    # §29 G/I: expiry / terminal-unserved is exactly -own fare.
                    assert event.raw_amount == pytest.approx(-fare)
                    assert event.assignment_id is None
                elif event.event_type is RLLossEventType.CROSS_PAYMENT:
                    # §29 F: -frozen payment (payment <= fare), never bid/f-p.
                    assert event.assignment_id is not None
                    assert -fare <= event.raw_amount <= 0.0
                elif event.event_type is RLLossEventType.LOCAL_EXECUTION_COST:
                    assert event.raw_amount <= 0.0
                    assert event.assignment_id is None
                else:  # pragma: no cover - defensive
                    raise AssertionError(f"unexpected event: {event!r}")

            # The step-level raw event sum matches the raw component totals.
            raw_local = result.rl_local_cost_totals[platform_id]
            raw_cross = result.rl_cross_payment_totals[platform_id]
            raw_lost = result.rl_lost_fare_totals[platform_id]
            assert fsum(event.raw_amount for event in events) == pytest.approx(
                -(raw_local + raw_cross + raw_lost),
                abs=1e-9,
            )

            # Episode-level: every finalized replay batch keeps the shared
            # reward contract and the batch totals reconstruct the result.
            agent = runtime.ddqn_agents[platform_id]
            batches = tuple(
                batch
                for batch in agent.replay.state_dict()["storage"]
                if batch is not None
            )
            for batch in batches:
                assert batch.raw_opportunity_loss_total == pytest.approx(
                    -(batch.raw_local_cost_total + batch.raw_cross_payment_total
                      + batch.raw_lost_fare_total),
                    abs=1e-9,
                )
                assert batch.reward_amount == pytest.approx(
                    batch.raw_opportunity_loss_total / scale,
                    abs=1e-9,
                )
            assert fsum(batch.reward_amount for batch in batches) == pytest.approx(
                result.rl_opportunity_loss_totals[platform_id],
                abs=1e-9,
            )
    finally:
        runtime.close()
