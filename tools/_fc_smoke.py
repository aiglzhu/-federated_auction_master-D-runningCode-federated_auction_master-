"""Reward-scheme smoke: train a bounded Chengdu profile and greedily evaluate.

Used to A/B reward schemes (opportunity-loss -c, LOCAL f-c only, and the
final controllable-value contract f-c + f-p) against greedy action mix,
Q differentiation, RL return, and profit.
"""

from __future__ import annotations

from dataclasses import replace
from math import fsum
from pathlib import Path

from config import smoke_experiment_config

TRAIN_EPISODES = 200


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
            epsilon_decay_batches=1200,
            batch_size=16,
            replay_capacity=4000,
            warmup_transitions=16,
            target_sync_interval_steps=8,
        ),
        federated=replace(cfg.federated, round_interval_episodes=10_000),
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
    cfg = build_config(Path("output") / "_fc_smoke")
    from training.Experiment import ExperimentMethod, build_experiment_runtime

    runtime = build_experiment_runtime(config=cfg, method=ExperimentMethod.FLTA)
    trainer = runtime.trainer
    assert trainer is not None
    try:
        for episode in range(TRAIN_EPISODES):
            trainer.run_episode(seed=cfg.master_seed + episode, explore=True, learning=True)
        eval_result = trainer.run_episode(
            seed=cfg.master_seed + 999, explore=False, learning=False
        )
        total = {"LOCAL": 0, "WAIT": 0, "RELEASE": 0}
        for platform_id in cfg.platform_ids:
            counts = eval_result.action_counts_by_platform[platform_id]
            for action in total:
                total[action] += counts[action]
        decisions = sum(total.values()) or 1
        q_l = []
        q_w = []
        for platform_id in cfg.platform_ids:
            q = eval_result.q_means_by_platform[platform_id]
            if q[0] is not None:
                q_l.append(q[0])
            if q[1] is not None:
                q_w.append(q[1])
        print("GREEDY local%:", round(100 * total["LOCAL"] / decisions, 1),
              "wait%:", round(100 * total["WAIT"] / decisions, 1),
              "release%:", round(100 * total["RELEASE"] / decisions, 1))
        print("GREEDY q_local_mean:", round(fsum(q_l) / len(q_l), 2) if q_l else None,
              "q_wait_mean:", round(fsum(q_w) / len(q_w), 2) if q_w else None,
              "diff(L-W):", round(fsum(q_l) / len(q_l) - fsum(q_w) / len(q_w), 2) if q_l and q_w else None)
        print("GREEDY rl_return:", round(fsum(eval_result.rl_opportunity_loss_totals.values()), 2),
              "profit:", round(fsum(eval_result.platform_profit_totals.values()), 1))
        print("GREEDY expiry counts:", dict(eval_result.expiry_counts_by_platform))
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
