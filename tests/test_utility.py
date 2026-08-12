from __future__ import annotations

import json
import math

import pytest
import torch

import utility as utility_module
from env.Domain import (
    CrossEconomicTerms,
    DecisionOutcomeCode,
    PlatformLedgerDelta,
    PlatformProfitBreakdown,
)
from utility import (
    add_platform_profit_breakdowns,
    adaptive_fusion_weight,
    auction_social_welfare,
    clear_cooperation_fee,
    cross_combined_utility,
    cross_origin_utility,
    cross_serving_utility,
    decision_attributable_ledger_total,
    decision_attributable_reward,
    double_dqn_target,
    federated_sample_weight,
    laplace_scale,
    local_net_utility,
    modeled_execution_cost,
    nondecision_ledger_total,
    normalize_decision_reward,
    normalize_elapsed_delay,
    release_policy_change,
    origin_platform_utility,
    paper_dp_bid,
    paper_private_bid,
    platform_profit_breakdown,
    platform_profit_total,
    platform_ledger_total,
    settled_batch_revenue,
    potential_service_quality,
    quality_based_fee_offer,
    reverse_vickrey_payment,
    travel_cost,
    winning_platform_utility,
)


def test_local_utility_formula_uses_exact_extra_distance() -> None:
    assert travel_cost(3.5, 0.8) == pytest.approx(2.8)
    assert local_net_utility(20.0, 3.5, 0.8) == pytest.approx(17.2)
    assert local_net_utility(1.0, 3.0, 1.0) == pytest.approx(-2.0)


def test_cooperation_fee_contract_uses_only_fare_quality_and_frozen_terms() -> None:
    assert modeled_execution_cost(10.0, 0.30) == pytest.approx(3.0)
    assert quality_based_fee_offer(10.0, 0.0, 0.20, 0.20) == pytest.approx(2.0)
    assert quality_based_fee_offer(10.0, 1.0, 0.20, 0.20) == pytest.approx(4.0)
    assert clear_cooperation_fee((2.0,), 1.0) == pytest.approx(1.0)
    assert clear_cooperation_fee((4.0, 2.0, 3.0), 1.0) == pytest.approx(3.0)

    terms = CrossEconomicTerms(
        fare_amount=10.0,
        modeled_execution_cost_amount=3.0,
        winner_offer_amount=4.0,
        clearing_cooperation_fee_amount=3.0,
        origin_min_margin_amount=1.0,
        serving_min_margin_amount=1.0,
        contract_version="cooperation-fee-v1",
    )

    assert cross_origin_utility(terms) == pytest.approx(3.0)
    assert cross_serving_utility(terms) == pytest.approx(4.0)
    assert cross_combined_utility(terms) == pytest.approx(7.0)


@pytest.mark.parametrize(
    "factory",
    (
        lambda: modeled_execution_cost(0.0, 0.30),
        lambda: modeled_execution_cost(10.0, 1.0),
        lambda: quality_based_fee_offer(10.0, -0.01, 0.20, 0.20),
        lambda: clear_cooperation_fee((2.0,), 0.0),
        lambda: CrossEconomicTerms(
            fare_amount=10.0,
            modeled_execution_cost_amount=3.0,
            winner_offer_amount=2.0,
            clearing_cooperation_fee_amount=2.0,
            origin_min_margin_amount=1.0,
            serving_min_margin_amount=5.1,
            contract_version="cooperation-fee-v1",
        ),
    ),
)
def test_cooperation_fee_contract_rejects_invalid_boundary_values(factory: object) -> None:
    with pytest.raises(ValueError):
        factory()  # type: ignore[operator]


@pytest.mark.parametrize(
    ("regional", "total", "expected"),
    ((0, 0, 0.0), (0, 12, 0.0), (3, 12, 0.25), (12, 12, 1.0)),
)
def test_potential_service_quality(
    regional: int,
    total: int,
    expected: float,
) -> None:
    assert potential_service_quality(regional, total) == pytest.approx(expected)


def test_private_and_dp_bid_hand_calculations() -> None:
    common = {
        "basic_fare_amount": 2.0,
        "revenue_sharing_ratio": 0.5,
        "parcel_fare_amount": 10.0,
        "public_historical_quality_score": 0.8,
    }

    assert paper_private_bid(
        **common,
        true_potential_component=0.2,
        true_beta=0.3,
        valid_candidate_count=3,
    ) == pytest.approx(4.2)
    assert paper_private_bid(
        **common,
        true_potential_component=0.2,
        true_beta=0.3,
        valid_candidate_count=1,
    ) == pytest.approx(7.0)
    assert paper_dp_bid(
        **common,
        noisy_potential_component=0.3,
        noisy_beta=0.25,
    ) == pytest.approx(4.5)
    assert paper_dp_bid(
        basic_fare_amount=0.0,
        revenue_sharing_ratio=1.0,
        parcel_fare_amount=10.0,
        noisy_potential_component=-1.0,
        noisy_beta=0.0,
        public_historical_quality_score=0.0,
    ) == pytest.approx(-10.0)


def test_laplace_scale_has_no_randomness_or_clipping() -> None:
    assert laplace_scale(1.0, 0.5) == pytest.approx(2.0)
    assert laplace_scale(0.0, 0.5) == 0.0
    with pytest.raises(ValueError):
        laplace_scale(1.0, 0.0)


def test_reverse_vickrey_and_utility_identity_for_multiple_bidders() -> None:
    payment = reverse_vickrey_payment((4.5, 5.1, 6.0))
    origin = origin_platform_utility(10.0, payment)
    winner = winning_platform_utility(payment, 4.2)
    welfare = auction_social_welfare(10.0, 4.2)

    assert payment == pytest.approx(5.1)
    assert origin == pytest.approx(4.9)
    assert winner == pytest.approx(0.9)
    assert welfare == pytest.approx(5.8)
    assert origin + winner == pytest.approx(welfare)


def test_single_bidder_uses_project_payment_rule_and_true_private_bid() -> None:
    payment = reverse_vickrey_payment((4.5,))
    origin = origin_platform_utility(10.0, payment)
    winner = winning_platform_utility(payment, 7.0)
    welfare = auction_social_welfare(10.0, 7.0)

    assert payment == pytest.approx(4.5)
    assert origin == pytest.approx(5.5)
    assert winner == pytest.approx(-2.5)
    assert welfare == pytest.approx(3.0)
    assert origin + winner == pytest.approx(welfare)


def test_reverse_vickrey_requires_nonempty_sorted_finite_bids() -> None:
    with pytest.raises(ValueError):
        reverse_vickrey_payment(())
    with pytest.raises(ValueError):
        reverse_vickrey_payment((5.0, 4.0))
    with pytest.raises(ValueError):
        reverse_vickrey_payment((4.0, math.nan))


@pytest.mark.parametrize(
    ("noisy_cost", "expected_bonus", "expected_effective_cost"),
    (
        (10.0, 6.0, 4.0),
        (-5.0, 6.0, 0.0),
        (100.0, 6.0, 20.0),
    ),
)
def test_contribution_aware_cost_v1_has_bounded_hand_calculated_outputs(
    noisy_cost: float,
    expected_bonus: float,
    expected_effective_cost: float,
) -> None:
    bonus, effective_cost = utility_module.contribution_aware_cost_v1(
        origin_budget_amount=20.0,
        noisy_candidate_cost_amount=noisy_cost,
        potential_quality=0.5,
        service_reliability=0.5,
        bounded_contribution=0.5,
        potential_quality_weight=4.0,
        reliability_weight=6.0,
        contribution_weight=2.0,
    )

    assert bonus == pytest.approx(expected_bonus)
    assert effective_cost == pytest.approx(expected_effective_cost)
    assert 0.0 <= bonus <= 20.0
    assert 0.0 <= effective_cost <= 20.0


@pytest.mark.parametrize(
    "increased_field",
    (
        "potential_quality",
        "service_reliability",
        "bounded_contribution",
    ),
)
def test_contribution_aware_cost_v1_is_monotone_in_positive_signals(
    increased_field: str,
) -> None:
    inputs = {
        "origin_budget_amount": 20.0,
        "noisy_candidate_cost_amount": 12.0,
        "potential_quality": 0.25,
        "service_reliability": 0.25,
        "bounded_contribution": 0.25,
        "potential_quality_weight": 4.0,
        "reliability_weight": 4.0,
        "contribution_weight": 4.0,
    }
    _, baseline = utility_module.contribution_aware_cost_v1(**inputs)
    inputs[increased_field] = 0.75

    _, improved = utility_module.contribution_aware_cost_v1(**inputs)

    assert improved <= baseline


def test_contribution_aware_cost_v1_is_monotone_in_noisy_cost() -> None:
    effective_costs = tuple(
        utility_module.contribution_aware_cost_v1(
            origin_budget_amount=20.0,
            noisy_candidate_cost_amount=noisy_cost,
            potential_quality=0.5,
            service_reliability=0.5,
            bounded_contribution=0.5,
            potential_quality_weight=4.0,
            reliability_weight=6.0,
            contribution_weight=2.0,
        )[1]
        for noisy_cost in (-5.0, 5.0, 10.0, 30.0)
    )

    assert effective_costs == tuple(sorted(effective_costs))


def test_contribution_aware_threshold_payment_v1_handles_bidder_counts() -> None:
    single_bidder = (
        utility_module.contribution_aware_threshold_payment_v1(
            winner_raw_cost_amount=8.0,
            winner_bonus_amount=3.0,
            runner_up_effective_cost_amount=None,
            origin_budget_amount=20.0,
        )
    )
    multiple_bidders = (
        utility_module.contribution_aware_threshold_payment_v1(
            winner_raw_cost_amount=8.0,
            winner_bonus_amount=3.0,
            runner_up_effective_cost_amount=7.0,
            origin_budget_amount=20.0,
        )
    )

    assert single_bidder == pytest.approx(20.0)
    assert multiple_bidders == pytest.approx(10.0)
    for payment in (single_bidder, multiple_bidders):
        assert math.isfinite(payment)
        assert 8.0 <= payment <= 20.0


def test_contribution_aware_v1_rejects_invalid_mechanism_inputs() -> None:
    with pytest.raises(ValueError, match="weight must be non-negative"):
        utility_module.contribution_aware_cost_v1(
            origin_budget_amount=20.0,
            noisy_candidate_cost_amount=10.0,
            potential_quality=0.5,
            service_reliability=0.5,
            bounded_contribution=0.5,
            potential_quality_weight=-1.0,
            reliability_weight=1.0,
            contribution_weight=1.0,
        )
    with pytest.raises(ValueError, match="weight must be non-negative"):
        utility_module.contribution_aware_cost_v1(
            origin_budget_amount=20.0,
            noisy_candidate_cost_amount=10.0,
            potential_quality=1.0,
            service_reliability=0.5,
            bounded_contribution=0.5,
            potential_quality_weight=20.0,
            reliability_weight=1.0,
            contribution_weight=-1.0,
        )
    with pytest.raises(ValueError, match="winner raw cost exceeds origin budget"):
        utility_module.contribution_aware_threshold_payment_v1(
            winner_raw_cost_amount=21.0,
            winner_bonus_amount=3.0,
            runner_up_effective_cost_amount=None,
            origin_budget_amount=20.0,
        )
    with pytest.raises(ValueError, match="runner-up effective cost"):
        utility_module.contribution_aware_threshold_payment_v1(
            winner_raw_cost_amount=8.0,
            winner_bonus_amount=3.0,
            runner_up_effective_cost_amount=4.0,
            origin_budget_amount=20.0,
        )
    with pytest.raises(ValueError, match="must be finite"):
        utility_module.contribution_aware_threshold_payment_v1(
            winner_raw_cost_amount=8.0,
            winner_bonus_amount=math.nan,
            runner_up_effective_cost_amount=7.0,
            origin_budget_amount=20.0,
        )


def test_adaptive_fusion_weight_matches_threshold_and_is_monotone() -> None:
    low_distance = adaptive_fusion_weight(0.0, beta=2.0, delta=1.0)
    at_threshold = adaptive_fusion_weight(1.0, beta=2.0, delta=1.0)
    high_distance = adaptive_fusion_weight(2.0, beta=2.0, delta=1.0)

    assert low_distance == pytest.approx(0.88079707798)
    assert at_threshold == pytest.approx(0.5)
    assert high_distance == pytest.approx(0.11920292202)
    assert low_distance > at_threshold > high_distance
    assert adaptive_fusion_weight(1e9, beta=2.0, delta=1.0) == pytest.approx(0.0)


def test_federated_sample_weight() -> None:
    assert federated_sample_weight(30, 120) == pytest.approx(0.25)
    assert federated_sample_weight(0, 120) == 0.0
    with pytest.raises(ValueError):
        federated_sample_weight(121, 120)
    with pytest.raises(ValueError):
        federated_sample_weight(0, 0)


def test_double_dqn_target_uses_online_argmax_and_target_evaluation() -> None:
    reward = torch.tensor([1.0, -2.0, 0.5])
    done = torch.tensor([False, True, False])
    online_next_q = torch.tensor(
        [[1.0, 5.0, 4.0], [9.0, 8.0, 7.0], [2.0, 2.0, 1.0]],
        requires_grad=True,
    )
    target_next_q = torch.tensor(
        [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0], [7.0, 9.0, 11.0]],
        requires_grad=True,
    )
    action_mask = torch.tensor(
        [[True, False, True], [False, False, False], [True, True, False]]
    )
    online_before = online_next_q.detach().clone()
    target_before = target_next_q.detach().clone()

    result = double_dqn_target(
        reward=reward,
        done=done,
        gamma=0.9,
        online_next_q=online_next_q,
        target_next_q=target_next_q,
        next_action_mask=action_mask,
    )

    assert torch.allclose(result, torch.tensor([28.0, -2.0, 6.8]))
    assert not result.requires_grad
    assert torch.equal(online_next_q.detach(), online_before)
    assert torch.equal(target_next_q.detach(), target_before)


def test_double_dqn_rejects_nonterminal_state_without_legal_action() -> None:
    with pytest.raises(ValueError):
        double_dqn_target(
            reward=torch.tensor([0.0]),
            done=torch.tensor([False]),
            gamma=0.9,
            online_next_q=torch.tensor([[1.0, 2.0, 3.0]]),
            target_next_q=torch.tensor([[4.0, 5.0, 6.0]]),
            next_action_mask=torch.tensor([[False, False, False]]),
        )


@pytest.mark.parametrize(
    ("outcome_code", "expected"),
    (
        (DecisionOutcomeCode.LOCAL_COMMITTED, 8.0),
        (DecisionOutcomeCode.CROSS_COMMITTED, 4.9),
        (DecisionOutcomeCode.WAIT_CONTINUES, -0.5),
        (DecisionOutcomeCode.NO_VALID_BIDDER, 0.0),
        (DecisionOutcomeCode.PRIVACY_ENCODING_FAILED, 0.0),
        (DecisionOutcomeCode.LOCAL_RESOURCE_CONFLICT, -1.0),
        (DecisionOutcomeCode.EXPIRED, -10.0),
        (DecisionOutcomeCode.TERMINAL_UNSERVED, -10.0),
    ),
)
def test_decision_reward_mapping(
    outcome_code: DecisionOutcomeCode,
    expected: float,
) -> None:
    reward = decision_attributable_reward(
        outcome_code,
        local_utility_amount=8.0,
        origin_cross_utility_amount=4.9,
        wait_delay_penalty_amount=-0.5,
        local_conflict_penalty_amount=-1.0,
        expiry_penalty_amount=-10.0,
        terminal_unserved_penalty_amount=-10.0,
    )

    assert reward == pytest.approx(expected)


def test_wait_shaping_reward_is_not_part_of_platform_profit_ledger() -> None:
    wait_reward = decision_attributable_reward(
        DecisionOutcomeCode.WAIT_CONTINUES,
        local_utility_amount=0.0,
        origin_cross_utility_amount=0.0,
        wait_delay_penalty_amount=-0.5,
        local_conflict_penalty_amount=-1.0,
        expiry_penalty_amount=-10.0,
        terminal_unserved_penalty_amount=-10.0,
    )

    assert wait_reward == pytest.approx(-0.5)
    assert decision_attributable_ledger_total(
        PlatformLedgerDelta(platform_id="P1")
    ) == 0.0


def test_decision_and_nondecision_ledgers_reconcile_exactly() -> None:
    ledger = PlatformLedgerDelta(
        platform_id="P1",
        local_utility_amount=8.0,
        origin_cross_utility_amount=4.9,
        serving_cross_utility_amount=0.9,
        dropoff_operational_utility_amount=0.6,
        conflict_penalty_amount=-1.0,
    )
    normalized_rewards = tuple(
        normalize_decision_reward(value, normalization_scale=20.0)
        for value in (8.0, 4.9, -1.0, 0.0)
    )

    assert decision_attributable_ledger_total(ledger) == pytest.approx(11.9)
    assert nondecision_ledger_total(ledger) == pytest.approx(1.5)
    assert settled_batch_revenue(ledger) == pytest.approx(14.4)
    assert platform_ledger_total(ledger) == pytest.approx(13.4)
    assert sum(normalized_rewards) == pytest.approx(0.595)
    assert sum(normalized_rewards) * 20.0 == pytest.approx(
        decision_attributable_ledger_total(ledger)
    )


def test_platform_profit_breakdown_has_stable_json_safe_zero_schema() -> None:
    breakdown = platform_profit_breakdown(
        PlatformLedgerDelta(platform_id="P1")
    )
    expected = {
        "local_utility_amount": 0.0,
        "origin_cross_utility_amount": 0.0,
        "serving_cross_utility_amount": 0.0,
        "dropoff_operational_utility_amount": 0.0,
        "expiry_penalty_amount": 0.0,
        "conflict_penalty_amount": 0.0,
        "terminal_unserved_penalty_amount": 0.0,
    }

    assert isinstance(breakdown, PlatformProfitBreakdown)
    assert type(breakdown.to_dict()) is dict
    assert breakdown.to_dict() == expected
    assert json.loads(json.dumps(breakdown.to_dict())) == expected
    assert platform_ledger_total(
        PlatformLedgerDelta(platform_id="P1")
    ) == pytest.approx(0.0)


def test_platform_profit_breakdown_preserves_all_amounts_and_precision() -> None:
    ledger = PlatformLedgerDelta(
        platform_id="P1",
        local_utility_amount=8.125000000000002,
        origin_cross_utility_amount=-0.25,
        serving_cross_utility_amount=0.9000000000000001,
        dropoff_operational_utility_amount=0.625,
        expiry_penalty_amount=-1.5,
        conflict_penalty_amount=-0.125,
        terminal_unserved_penalty_amount=-2.0,
    )

    breakdown = platform_profit_breakdown(ledger)

    assert breakdown.local_utility_amount == ledger.local_utility_amount
    assert breakdown.origin_cross_utility_amount == -0.25
    assert breakdown.serving_cross_utility_amount == 0.9000000000000001
    assert breakdown.dropoff_operational_utility_amount == 0.625
    assert breakdown.expiry_penalty_amount == -1.5
    assert breakdown.conflict_penalty_amount == -0.125
    assert breakdown.terminal_unserved_penalty_amount == -2.0
    assert platform_ledger_total(ledger) == pytest.approx(
        8.125000000000002
        - 0.25
        + 0.9000000000000001
        + 0.625
        - 1.5
        - 0.125
        - 2.0
    )


def test_platform_profit_breakdowns_add_componentwise_with_one_total() -> None:
    combined = add_platform_profit_breakdowns(
        PlatformProfitBreakdown(
            local_utility_amount=1.5,
            serving_cross_utility_amount=2.0,
        ),
        PlatformProfitBreakdown(
            local_utility_amount=0.5,
            expiry_penalty_amount=-1.0,
        ),
    )

    assert combined.to_dict() == {
        "local_utility_amount": 2.0,
        "origin_cross_utility_amount": 0.0,
        "serving_cross_utility_amount": 2.0,
        "dropoff_operational_utility_amount": 0.0,
        "expiry_penalty_amount": -1.0,
        "conflict_penalty_amount": 0.0,
        "terminal_unserved_penalty_amount": 0.0,
    }
    assert platform_profit_total(combined) == pytest.approx(3.0)


@pytest.mark.parametrize(
    "value",
    (math.nan, math.inf, -math.inf),
    ids=("nan", "positive-infinity", "negative-infinity"),
)
def test_platform_profit_breakdown_rejects_nonfinite_amounts(
    value: float,
) -> None:
    with pytest.raises(ValueError, match="local_utility_amount must be finite"):
        PlatformProfitBreakdown(local_utility_amount=value)


def test_release_target_normalization_is_explicit_and_finite() -> None:
    assert normalize_elapsed_delay(
        arrival_time_s=100,
        observation_time_s=160,
        normalization_window_s=300,
    ) == pytest.approx(0.2)
    assert normalize_elapsed_delay(
        arrival_time_s=100,
        observation_time_s=80,
        normalization_window_s=300,
    ) == 0.0
    assert release_policy_change(
        normalized_cross_return=0.4,
        previous_normalized_cross_return=0.1,
    ) == pytest.approx(0.3)
    with pytest.raises(ValueError):
        normalize_elapsed_delay(
            arrival_time_s=0,
            observation_time_s=1,
            normalization_window_s=0,
        )


def test_ledger_rejects_positive_penalty_amounts() -> None:
    with pytest.raises(ValueError):
        PlatformLedgerDelta(
            platform_id="P1",
            conflict_penalty_amount=1.0,
        )
