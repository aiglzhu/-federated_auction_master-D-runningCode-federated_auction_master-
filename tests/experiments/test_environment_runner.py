from __future__ import annotations

from types import SimpleNamespace

from baseline.Greedy import GreedyLocalMatcher
from config import synthetic_experiment_config
from env.Domain import DecisionOutcomeCode
from env.Environment import Environment
from experiments.environment_runner import (
    _consume_step,
    _empty_episode_accumulators,
)
from training.Experiment import ExperimentMethod, build_experiment_runtime


def _step_result(*outcomes: tuple[str, DecisionOutcomeCode], timestamp: int):
    return SimpleNamespace(
        platform_results={
            "P1": SimpleNamespace(
                decision_outcomes=tuple(
                    SimpleNamespace(
                        parcel_id=parcel_id,
                        outcome_code=outcome_code,
                    )
                    for parcel_id, outcome_code in outcomes
                ),
                origin_assignment_receipts=(),
                ledger_delta=SimpleNamespace(
                    local_utility_amount=0.0,
                    origin_cross_utility_amount=0.0,
                    serving_cross_utility_amount=0.0,
                ),
                next_observation=SimpleNamespace(
                    frame=SimpleNamespace(current_time_s=timestamp),
                ),
            ),
        },
    )


def test_ar_counts_unique_committed_outcomes_without_origin_receipts() -> None:
    config = SimpleNamespace(platform_ids=("P1",))
    prepared = SimpleNamespace(
        task_partition=SimpleNamespace(
            datasets={
                "P1": SimpleNamespace(pickup_parcels=("p1", "p2")),
            },
        ),
    )
    series, matched, matched_parcel_ids = _empty_episode_accumulators(config)

    _consume_step(
        result=_step_result(
            ("p1", DecisionOutcomeCode.LOCAL_COMMITTED),
            ("p2", DecisionOutcomeCode.CROSS_COMMITTED),
            timestamp=1,
        ),
        prepared=prepared,
        series=series,
        matched=matched,
        matched_parcel_ids=matched_parcel_ids,
        step_index=0,
        bpt_by_platform={"P1": 0.0},
    )
    _consume_step(
        result=_step_result(
            ("p1", DecisionOutcomeCode.LOCAL_COMMITTED),
            ("p2", DecisionOutcomeCode.CROSS_COMMITTED),
            timestamp=2,
        ),
        prepared=prepared,
        series=series,
        matched=matched,
        matched_parcel_ids=matched_parcel_ids,
        step_index=1,
        bpt_by_platform={"P1": None},
    )

    assert matched == {"P1": 2}
    assert series["P1"][-1].matched_orders == 2


def test_flta_runtime_accepts_local_matcher_override(tmp_path) -> None:
    config = synthetic_experiment_config(output_root=tmp_path / "run")
    prepared_splits = Environment.prepare_split_bundle_from_config(config)
    matchers = {
        platform_id: GreedyLocalMatcher(platform_id=platform_id)
        for platform_id in config.platform_ids
    }

    runtime = build_experiment_runtime(
        config=config,
        method=ExperimentMethod.FLTA,
        prepared_splits_override=prepared_splits,
        local_matchers_override=matchers,
    )
    try:
        assert all(
            runtime.services.local_matchers[platform_id] is matchers[platform_id]
            for platform_id in config.platform_ids
        )
    finally:
        runtime.close()
