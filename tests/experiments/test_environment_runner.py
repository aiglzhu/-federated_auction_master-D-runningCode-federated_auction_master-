from __future__ import annotations

from types import SimpleNamespace

import pytest

from baseline.Greedy import GreedyLocalMatcher
from config import synthetic_experiment_config
from env.Domain import DecisionOutcomeCode
from env.Environment import Environment
from experiments.environment_runner import (
    ChengduPointRunner,
    _consume_step,
    _empty_episode_accumulators,
)
from experiments.metrics import AlgorithmResult
from training.Experiment import (
    CheckpointCompatibilityError,
    ExperimentMethod,
    build_experiment_runtime,
)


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


def test_flta_without_explicit_checkpoint_is_unavailable_without_numeric_curve(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = SimpleNamespace()

    omitted = ChengduPointRunner(checkpoint_path=None)
    assert omitted.checkpoint_path is None
    omitted_result = omitted._run_flta(prepared, seed=7)

    missing = ChengduPointRunner(checkpoint_path=tmp_path / "missing.pt")
    missing_result = missing._run_flta(prepared, seed=7)

    for result in (omitted_result, missing_result):
        assert isinstance(result, AlgorithmResult)
        assert result.status == "unavailable"
        assert result.reason
        assert result.platform_series == {}
        payload = result.to_dict()
        assert payload["status"] == "unavailable"
        assert payload["reason"]
        assert "overall_profit" not in payload

    config = synthetic_experiment_config(output_root=tmp_path / "runtime")
    prepared_point = SimpleNamespace(
        config=config,
        splits=Environment.prepare_split_bundle_from_config(config),
    )
    selected = tmp_path / "selected.pt"
    selected.write_bytes(b"checkpoint")
    selected_runner = ChengduPointRunner(checkpoint_path=selected)

    def ordinary_build_error(**_kwargs):
        raise ValueError("ordinary runtime construction bug")

    monkeypatch.setattr(
        "experiments.environment_runner.build_experiment_runtime",
        ordinary_build_error,
    )
    with pytest.raises(ValueError, match="ordinary runtime construction bug"):
        selected_runner._run_flta(prepared_point, seed=7)

    def incompatible_checkpoint(**_kwargs):
        raise CheckpointCompatibilityError("checkpoint tensor shape mismatch")

    monkeypatch.setattr(
        "experiments.environment_runner.build_experiment_runtime",
        incompatible_checkpoint,
    )
    unavailable = selected_runner._run_flta(prepared_point, seed=7)
    assert unavailable.status == "unavailable"
    assert unavailable.reason == (
        "FLTA checkpoint is incompatible: checkpoint tensor shape mismatch"
    )
