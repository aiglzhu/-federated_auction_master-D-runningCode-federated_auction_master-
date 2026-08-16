"""Post-phase real-environment smoke: build, train 3, eval 1, check invariants."""

from __future__ import annotations

from math import isclose
from pathlib import Path

from tools._ablation0816 import build_config  # noqa: F401  (real-data profile)


def main() -> None:
    cfg = build_config(-4.0, Path("output") / "_smoke_check")
    from training.Experiment import ExperimentMethod, build_experiment_runtime

    runtime = build_experiment_runtime(
        config=cfg,
        method=ExperimentMethod.FLTA,
    )
    trainer = runtime.trainer
    assert trainer is not None
    try:
        for episode in range(3):
            result = trainer.run_episode(
                seed=cfg.master_seed + episode,
                explore=True,
                learning=True,
            )
            for platform_id in cfg.platform_ids:
                assert isclose(
                    result.economic_reconciliation_errors[platform_id],
                    0.0,
                    abs_tol=1e-9,
                ), (
                    f"reconciliation drift: {platform_id} "
                    f"{result.economic_reconciliation_errors[platform_id]}"
                )
        eval_result = trainer.run_episode(
            seed=cfg.master_seed + 999,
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
