"""Release-penalty ablation over the real Chengdu environment.

Measures whether the update-0816 platform ordered return plus the batch
RELEASE opportunity penalty restores local > wait > release in learned
behavior, and confirms the station-return cycle still fires when the
horizon allows it (progression logic unchanged).
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from config import smoke_experiment_config
from env.Domain import ParcelAction
from training.Experiment import ExperimentMethod, build_experiment_runtime

PENALTIES = (0.0, -2.0, -4.0, -6.0)
EPISODES = 28
EVAL_SEED_OFFSET = 999


def build_config(penalty: float, output_root: Path) -> object:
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
            wait_optimistic_prior_enabled=True,
            wait_optimistic_prior_decay_batches=240,
            batch_size=16,
            replay_capacity=4000,
            warmup_transitions=16,
            target_sync_interval_steps=8,
        ),
        reward=replace(
            cfg.reward,
            release_opportunity_penalty_amount=penalty,
        ),
        federated=replace(
            cfg.federated,
            round_interval_episodes=10_000,
        ),
        training=replace(
            cfg.training,
            total_episodes=EPISODES,
            max_steps_per_episode=30,
            evaluation_interval_episodes=10_000,
            checkpoint_interval_episodes=10_000,
        ),
    )
    cfg.validate()
    return cfg


def action_rates(
    counts_by_platform: dict[str, dict[str, int]],
) -> dict[str, int]:
    totals = {action.name: 0 for action in ParcelAction}
    for counts in counts_by_platform.values():
        for action in ParcelAction:
            totals[action.name] += counts.get(action.name, 0)
    return totals


def run_one(penalty: float, output_root: Path) -> dict:
    cfg = build_config(penalty, output_root)
    runtime = build_experiment_runtime(
        config=cfg,
        method=ExperimentMethod.FLTA,
    )
    trainer = runtime.trainer
    assert trainer is not None
    episode_rates: list[dict] = []
    try:
        for episode in range(EPISODES):
            result = trainer.run_episode(
                seed=cfg.master_seed + episode,
                explore=True,
                learning=True,
            )
            totals = action_rates(result.action_counts_by_platform)
            total_actions = sum(totals.values())
            episode_rates.append(
                {
                    "episode": episode,
                    "release_rate": totals["RELEASE"] / max(1, total_actions),
                    "wait_rate": totals["WAIT"] / max(1, total_actions),
                    "local_rate": totals["LOCAL"] / max(1, total_actions),
                    "profit": sum(result.platform_profit_totals.values()),
                }
            )
        eval_result = trainer.run_episode(
            seed=cfg.master_seed + EVAL_SEED_OFFSET,
            explore=False,
            learning=False,
        )
        eval_totals = action_rates(eval_result.action_counts_by_platform)
        eval_actions = sum(eval_totals.values())
        audit = trainer.audit_snapshot
        lifecycle = dict(audit.lifecycle_counts)
        last10 = episode_rates[-10:]
        summary = {
            "penalty": penalty,
            "eval_release_rate": eval_totals["RELEASE"] / max(1, eval_actions),
            "eval_wait_rate": eval_totals["WAIT"] / max(1, eval_actions),
            "eval_local_rate": eval_totals["LOCAL"] / max(1, eval_actions),
            "eval_profit": sum(eval_result.platform_profit_totals.values()),
            "train_last10_release_rate": sum(
                row["release_rate"] for row in last10
            )
            / len(last10),
            "train_last10_wait_rate": sum(row["wait_rate"] for row in last10)
            / len(last10),
            "train_last10_local_rate": sum(row["local_rate"] for row in last10)
            / len(last10),
            "train_last10_profit": sum(row["profit"] for row in last10)
            / len(last10),
            "lifecycle": lifecycle,
            "wait_penalty_total": sum(
                eval_result.finalized_wait_policy_penalty_totals.values()
            ),
            "release_penalty_total": sum(
                eval_result.finalized_release_policy_penalty_totals.values()
            ),
            "episodes": episode_rates,
        }
        return summary
    finally:
        runtime.close()


def main() -> None:
    import sys

    only = None
    if len(sys.argv) > 1:
        only = [float(token) for token in sys.argv[1:]]
    out = Path("output") / "_ablation0816"
    for penalty in PENALTIES:
        if only is not None and penalty not in only:
            continue
        tag = f"p{abs(penalty):g}"
        print(f"== penalty {penalty} ==", flush=True)
        summary = run_one(penalty, out / tag)
        (out / f"summary_{tag}.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        print(
            f"  train(last10): local={summary['train_last10_local_rate']:.3f} "
            f"wait={summary['train_last10_wait_rate']:.3f} "
            f"release={summary['train_last10_release_rate']:.3f} "
            f"profit={summary['train_last10_profit']:.1f}",
            flush=True,
        )
        print(
            f"  eval(greedy):  local={summary['eval_local_rate']:.3f} "
            f"wait={summary['eval_wait_rate']:.3f} "
            f"release={summary['eval_release_rate']:.3f} "
            f"profit={summary['eval_profit']:.1f}",
            flush=True,
        )
        print(
            f"  lifecycle: {summary['lifecycle']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
