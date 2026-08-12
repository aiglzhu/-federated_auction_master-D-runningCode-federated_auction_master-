"""Canonical paper, DDQN, federation, and reward formulas.

Random sampling, state mutation, and winner selection do not belong here.
Callers pass already-sanitized scalar values and receive deterministic results.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import exp, fsum, isfinite
from typing import TYPE_CHECKING

from env.Domain import (
    CrossEconomicTerms,
    DecisionOutcomeCode,
    PlatformLedgerDelta,
    PlatformProfitBreakdown,
    QualityOfferInput,
)

if TYPE_CHECKING:
    from torch import Tensor


def travel_cost(extra_distance_km: float, cost_per_km: float) -> float:
    """Return the operational cost of exact incremental road distance."""
    _require_nonnegative("extra_distance_km", extra_distance_km)
    _require_nonnegative("cost_per_km", cost_per_km)
    return extra_distance_km * cost_per_km


def local_net_utility(
    fare_amount: float,
    extra_distance_km: float,
    cost_per_km: float,
) -> float:
    """Paper Eq. (1): parcel fare minus incremental travel cost."""
    _require_nonnegative("fare_amount", fare_amount)
    return fare_amount - travel_cost(extra_distance_km, cost_per_km)


def modeled_execution_cost(
    fare_amount: float,
    execution_cost_ratio: float,
) -> float:
    """Return the frozen fare-ratio execution cost for one tradable pickup."""

    _require_positive("fare_amount", fare_amount)
    _require_probability("execution_cost_ratio", execution_cost_ratio)
    if execution_cost_ratio >= 1:
        raise ValueError("execution_cost_ratio must be less than 1")
    return fare_amount * execution_cost_ratio


def quality_based_fee_offer(
    fare_amount: float,
    static_service_quality: float,
    offer_base_ratio: float,
    offer_quality_weight_ratio: float,
) -> float:
    """Build a privacy-safe fee offer from fare, static quality and ratios."""

    _require_positive("fare_amount", fare_amount)
    _require_probability("static_service_quality", static_service_quality)
    _require_nonnegative("offer_base_ratio", offer_base_ratio)
    _require_nonnegative(
        "offer_quality_weight_ratio",
        offer_quality_weight_ratio,
    )
    return fare_amount * (
        offer_base_ratio
        + offer_quality_weight_ratio * static_service_quality
    )


def frozen_quality_offer(offer_input: QualityOfferInput) -> float:
    """Price a quality offer from its narrow, public-only input DTO."""

    if type(offer_input) is not QualityOfferInput:
        raise TypeError("offer_input must be exactly QualityOfferInput")
    return quality_based_fee_offer(
        offer_input.fare_amount,
        offer_input.static_service_quality,
        offer_input.offer_base_ratio,
        offer_input.offer_quality_weight_ratio,
    )


def clear_cooperation_fee(
    frozen_offer_amounts: Sequence[float],
    origin_reserve_amount: float,
) -> float:
    """Clear a fee from frozen offers and the origin reserve only."""

    if not frozen_offer_amounts:
        raise ValueError("cooperation fee clearing requires at least one offer")
    _require_positive("origin_reserve_amount", origin_reserve_amount)
    offers = tuple(float(offer) for offer in frozen_offer_amounts)
    for offer in offers:
        _require_positive("frozen offer amount", offer)
    if len(offers) == 1:
        return origin_reserve_amount
    return max(sorted(offers, reverse=True)[1], origin_reserve_amount)


def cross_origin_utility(terms: CrossEconomicTerms) -> float:
    """Derive the origin model utility from frozen contract terms."""

    return terms.clearing_cooperation_fee_amount


def cross_serving_utility(terms: CrossEconomicTerms) -> float:
    """Derive the serving model utility from frozen contract terms."""

    return (
        terms.fare_amount
        - terms.clearing_cooperation_fee_amount
        - terms.modeled_execution_cost_amount
    )


def cross_combined_utility(terms: CrossEconomicTerms) -> float:
    """Derive the bilateral model utility from frozen contract terms."""

    return terms.fare_amount - terms.modeled_execution_cost_amount


def potential_service_quality(
    available_evs_in_region: int,
    total_available_evs: int,
) -> float:
    """Project definition of candidate supply quality in an obfuscated Region."""
    _require_nonnegative_int(
        "available_evs_in_region", available_evs_in_region
    )
    _require_nonnegative_int("total_available_evs", total_available_evs)
    if available_evs_in_region > total_available_evs:
        raise ValueError("regional available EV count exceeds platform total")
    if total_available_evs == 0:
        return 0.0
    return available_evs_in_region / total_available_evs


def paper_private_bid(
    basic_fare_amount: float,
    revenue_sharing_ratio: float,
    parcel_fare_amount: float,
    true_potential_component: float,
    true_beta: float,
    public_historical_quality_score: float,
    valid_candidate_count: int,
) -> float:
    """Paper Eq. (2), including the project's single-candidate branch."""
    _validate_bid_public_inputs(
        basic_fare_amount=basic_fare_amount,
        revenue_sharing_ratio=revenue_sharing_ratio,
        parcel_fare_amount=parcel_fare_amount,
        public_historical_quality_score=public_historical_quality_score,
    )
    _require_probability(
        "true_potential_component", true_potential_component
    )
    _require_probability("true_beta", true_beta)
    if true_potential_component + true_beta > 1.0 + 1e-12:
        raise ValueError("true potential and beta components exceed paper bound")
    _require_positive_int("valid_candidate_count", valid_candidate_count)
    shared_revenue = revenue_sharing_ratio * parcel_fare_amount
    if valid_candidate_count == 1:
        return basic_fare_amount + shared_revenue
    quality = (
        true_potential_component
        + true_beta * public_historical_quality_score
    )
    return basic_fare_amount + quality * shared_revenue


def laplace_scale(sensitivity: float, epsilon: float) -> float:
    """Paper Eq. (16) Laplace scale; sampling occurs in ``flta/Privacy.py``."""
    _require_nonnegative("sensitivity", sensitivity)
    _require_positive("epsilon", epsilon)
    return sensitivity / epsilon


def paper_dp_bid(
    basic_fare_amount: float,
    revenue_sharing_ratio: float,
    parcel_fare_amount: float,
    noisy_potential_component: float,
    noisy_beta: float,
    public_historical_quality_score: float,
) -> float:
    """Paper Eq. (17) from unbounded, already-noised DP components."""
    _validate_bid_public_inputs(
        basic_fare_amount=basic_fare_amount,
        revenue_sharing_ratio=revenue_sharing_ratio,
        parcel_fare_amount=parcel_fare_amount,
        public_historical_quality_score=public_historical_quality_score,
    )
    _require_finite("noisy_potential_component", noisy_potential_component)
    _require_finite("noisy_beta", noisy_beta)
    quality = (
        noisy_potential_component
        + noisy_beta * public_historical_quality_score
    )
    return (
        basic_fare_amount
        + quality * revenue_sharing_ratio * parcel_fare_amount
    )


def contribution_aware_cost_v1(
    *,
    origin_budget_amount: float,
    noisy_candidate_cost_amount: float,
    potential_quality: float,
    service_reliability: float,
    bounded_contribution: float,
    potential_quality_weight: float,
    reliability_weight: float,
    contribution_weight: float,
) -> tuple[float, float]:
    """Return bounded bonus and effective cost for contribution-aware v1.

    The three weights are non-negative monetary bonus coefficients. The total
    bonus and the noise-adjusted effective cost are both projected into the
    origin budget interval. This is a new pure scoring formula; it does not
    alter the paper-baseline bid or payment formulas.
    """

    _require_nonnegative("origin_budget_amount", origin_budget_amount)
    _require_finite(
        "noisy_candidate_cost_amount",
        noisy_candidate_cost_amount,
    )
    for name, value in (
        ("potential_quality", potential_quality),
        ("service_reliability", service_reliability),
        ("bounded_contribution", bounded_contribution),
    ):
        _require_probability(name, value)
    weighted_signals = (
        (
            potential_quality,
            potential_quality_weight,
            "potential_quality_weight",
        ),
        (
            service_reliability,
            reliability_weight,
            "reliability_weight",
        ),
        (
            bounded_contribution,
            contribution_weight,
            "contribution_weight",
        ),
    )
    for _, weight, name in weighted_signals:
        _require_nonnegative(name, weight)
    bonus_amount = 0.0
    for signal, weight, _ in weighted_signals:
        remaining_budget = origin_budget_amount - bonus_amount
        bonus_amount += min(remaining_budget, signal * weight)
        if bonus_amount == origin_budget_amount:
            break
    effective_cost_amount = min(
        origin_budget_amount,
        max(0.0, noisy_candidate_cost_amount - bonus_amount),
    )
    return bonus_amount, effective_cost_amount


def contribution_aware_threshold_payment_v1(
    *,
    winner_raw_cost_amount: float,
    winner_bonus_amount: float,
    runner_up_effective_cost_amount: float | None,
    origin_budget_amount: float,
) -> float:
    """Return the IR- and budget-bounded threshold payment for v1.

    Multiple bidders use the runner-up effective cost plus the winner's bonus.
    A single bidder uses the origin budget as its reserve threshold.
    """

    _require_nonnegative(
        "winner_raw_cost_amount",
        winner_raw_cost_amount,
    )
    _require_nonnegative(
        "winner_bonus_amount",
        winner_bonus_amount,
    )
    _require_nonnegative(
        "origin_budget_amount",
        origin_budget_amount,
    )
    if winner_raw_cost_amount > origin_budget_amount:
        raise ValueError("winner raw cost exceeds origin budget")
    if winner_bonus_amount > origin_budget_amount:
        raise ValueError("winner bonus exceeds origin budget")
    if runner_up_effective_cost_amount is None:
        return origin_budget_amount

    _require_nonnegative(
        "runner_up_effective_cost_amount",
        runner_up_effective_cost_amount,
    )
    winner_effective_cost_amount = max(
        0.0,
        winner_raw_cost_amount - winner_bonus_amount,
    )
    if (
        runner_up_effective_cost_amount
        < winner_effective_cost_amount
    ):
        raise ValueError(
            "runner-up effective cost is below winner effective cost"
        )
    payment_amount = min(
        origin_budget_amount,
        runner_up_effective_cost_amount + winner_bonus_amount,
    )
    if payment_amount < winner_raw_cost_amount:
        raise ValueError(
            "threshold payment violates winner individual rationality"
        )
    return payment_amount


def reverse_vickrey_payment(
    sorted_valid_bid_amounts: Sequence[float],
) -> float:
    """Return self-payment for one bidder, otherwise the second-lowest bid."""
    if len(sorted_valid_bid_amounts) == 0:
        raise ValueError("reverse Vickrey payment requires at least one bid")
    previous = float(sorted_valid_bid_amounts[0])
    _require_finite("bid amount", previous)
    for bid in sorted_valid_bid_amounts[1:]:
        current = float(bid)
        _require_finite("bid amount", current)
        if current < previous:
            raise ValueError("bid amounts must be sorted in ascending order")
        previous = current
    payment_index = 0 if len(sorted_valid_bid_amounts) == 1 else 1
    return float(sorted_valid_bid_amounts[payment_index])


def origin_platform_utility(
    fare_amount: float,
    legacy_payment_amount: float,
) -> float:
    """Legacy reverse-auction utility; not used by cooperation-fee settlement."""

    _require_nonnegative("fare_amount", fare_amount)
    _require_finite("legacy_payment_amount", legacy_payment_amount)
    return fare_amount - legacy_payment_amount


def winning_platform_utility(
    legacy_payment_amount: float,
    true_private_bid_amount: float,
) -> float:
    """Legacy reverse-auction utility; not used by cooperation-fee settlement."""

    _require_finite("legacy_payment_amount", legacy_payment_amount)
    _require_finite("true_private_bid_amount", true_private_bid_amount)
    return legacy_payment_amount - true_private_bid_amount


def auction_social_welfare(
    fare_amount: float,
    true_private_bid_amount: float,
) -> float:
    _require_nonnegative("fare_amount", fare_amount)
    _require_finite("true_private_bid_amount", true_private_bid_amount)
    return fare_amount - true_private_bid_amount


def double_dqn_target(
    reward: Tensor,
    done: Tensor,
    gamma: float,
    online_next_q: Tensor,
    target_next_q: Tensor,
    next_action_mask: Tensor,
) -> Tensor:
    """Double-DQN target: online argmax, target-network evaluation."""
    import torch

    _require_finite("gamma", gamma)
    if not 0 <= gamma < 1:
        raise ValueError("gamma must be in [0, 1)")
    if online_next_q.ndim != 2 or online_next_q.shape[1] != 3:
        raise ValueError("online_next_q must have shape [batch, 3]")
    if target_next_q.shape != online_next_q.shape:
        raise ValueError("online and target Q tensors must have equal shape")
    if next_action_mask.shape != online_next_q.shape:
        raise ValueError("next_action_mask must match Q tensor shape")
    batch_size = online_next_q.shape[0]
    if batch_size == 0:
        raise ValueError("DDQN target batch cannot be empty")
    if reward.shape != (batch_size,) or done.shape != (batch_size,):
        raise ValueError("reward and done must have shape [batch]")
    if next_action_mask.dtype != torch.bool or done.dtype != torch.bool:
        raise TypeError("action mask and done tensors must be boolean")
    if not (
        reward.is_floating_point()
        and online_next_q.is_floating_point()
        and target_next_q.is_floating_point()
    ):
        raise TypeError("reward and Q tensors must be floating point")
    if not (
        reward.dtype == online_next_q.dtype == target_next_q.dtype
        and reward.device
        == done.device
        == online_next_q.device
        == target_next_q.device
        == next_action_mask.device
    ):
        raise ValueError("DDQN target tensors must share dtype and device")
    if not bool(torch.isfinite(reward).all()):
        raise ValueError("reward must be finite")
    if not bool(torch.isfinite(online_next_q[next_action_mask]).all()):
        raise ValueError("legal online Q values must be finite")
    if not bool(torch.isfinite(target_next_q[next_action_mask]).all()):
        raise ValueError("legal target Q values must be finite")
    has_legal_action = next_action_mask.any(dim=1)
    if bool((~done & ~has_legal_action).any()):
        raise ValueError("nonterminal next state has no legal action")

    with torch.no_grad():
        masked_online_q = online_next_q.masked_fill(
            ~next_action_mask,
            -torch.inf,
        )
        next_actions = masked_online_q.argmax(dim=1, keepdim=True)
        selected_target_q = target_next_q.gather(1, next_actions).squeeze(1)
        bootstrap = torch.where(
            done,
            torch.zeros_like(selected_target_q),
            selected_target_q,
        )
        return (reward + gamma * bootstrap).detach()


def federated_sample_weight(
    local_sample_count: int,
    total_sample_count: int,
) -> float:
    _require_nonnegative_int("local_sample_count", local_sample_count)
    _require_positive_int("total_sample_count", total_sample_count)
    if local_sample_count > total_sample_count:
        raise ValueError("local sample count exceeds federated total")
    return local_sample_count / total_sample_count


def adaptive_fusion_weight(
    parameter_distance: float,
    beta: float,
    delta: float,
) -> float:
    """Numerically stable paper Eq. (13) global-model fusion weight."""
    _require_nonnegative("parameter_distance", parameter_distance)
    _require_positive("beta", beta)
    _require_nonnegative("delta", delta)
    scaled_distance = beta * (parameter_distance - delta)
    if scaled_distance >= 0:
        inverse_exponential = exp(-scaled_distance)
        return inverse_exponential / (1.0 + inverse_exponential)
    return 1.0 / (1.0 + exp(scaled_distance))


def decision_attributable_reward(
    outcome_code: DecisionOutcomeCode,
    *,
    local_utility_amount: float,
    origin_cross_utility_amount: float,
    wait_delay_penalty_amount: float,
    local_conflict_penalty_amount: float,
    expiry_penalty_amount: float,
    terminal_unserved_penalty_amount: float,
) -> float:
    """Map one exclusive decision outcome to its raw, signed reward."""
    if not isinstance(outcome_code, DecisionOutcomeCode):
        raise TypeError("outcome_code must be a DecisionOutcomeCode")
    for name, value in (
        ("local_utility_amount", local_utility_amount),
        ("origin_cross_utility_amount", origin_cross_utility_amount),
        ("wait_delay_penalty_amount", wait_delay_penalty_amount),
        ("local_conflict_penalty_amount", local_conflict_penalty_amount),
        ("expiry_penalty_amount", expiry_penalty_amount),
        ("terminal_unserved_penalty_amount", terminal_unserved_penalty_amount),
    ):
        _require_finite(name, value)
    for name, value in (
        ("wait_delay_penalty_amount", wait_delay_penalty_amount),
        ("local_conflict_penalty_amount", local_conflict_penalty_amount),
        ("expiry_penalty_amount", expiry_penalty_amount),
        ("terminal_unserved_penalty_amount", terminal_unserved_penalty_amount),
    ):
        if value > 0:
            raise ValueError(f"{name} must be non-positive")

    if outcome_code is DecisionOutcomeCode.LOCAL_COMMITTED:
        return local_utility_amount
    if outcome_code is DecisionOutcomeCode.CROSS_COMMITTED:
        return origin_cross_utility_amount
    if outcome_code is DecisionOutcomeCode.WAIT_CONTINUES:
        return wait_delay_penalty_amount
    if outcome_code in {
        DecisionOutcomeCode.NO_VALID_BIDDER,
        DecisionOutcomeCode.PRIVACY_ENCODING_FAILED,
    }:
        return 0.0
    if outcome_code is DecisionOutcomeCode.LOCAL_RESOURCE_CONFLICT:
        return local_conflict_penalty_amount
    if outcome_code is DecisionOutcomeCode.EXPIRED:
        return expiry_penalty_amount
    if outcome_code is DecisionOutcomeCode.TERMINAL_UNSERVED:
        return terminal_unserved_penalty_amount
    raise AssertionError(f"unhandled decision outcome: {outcome_code}")


def discounted_wait_then_terminal_return(
    *,
    wait_steps: int,
    wait_delay_penalty_amount: float,
    terminal_unserved_penalty_amount: float,
    gamma: float,
) -> float:
    """Return the discounted reward for waiting before terminal failure."""
    _require_nonnegative_int("wait_steps", wait_steps)
    _require_finite(
        "wait_delay_penalty_amount",
        wait_delay_penalty_amount,
    )
    _require_finite(
        "terminal_unserved_penalty_amount",
        terminal_unserved_penalty_amount,
    )
    _require_probability("gamma", gamma)
    if gamma >= 1:
        raise ValueError("gamma must be less than 1")
    if wait_delay_penalty_amount > 0:
        raise ValueError(
            "wait_delay_penalty_amount must be non-positive"
        )
    if terminal_unserved_penalty_amount > 0:
        raise ValueError(
            "terminal_unserved_penalty_amount must be non-positive"
        )
    return fsum(
        gamma**step * wait_delay_penalty_amount
        for step in range(wait_steps)
    ) + gamma**wait_steps * terminal_unserved_penalty_amount


def normalize_decision_reward(
    raw_reward_amount: float,
    normalization_scale: float,
) -> float:
    _require_finite("raw_reward_amount", raw_reward_amount)
    _require_positive("normalization_scale", normalization_scale)
    return raw_reward_amount / normalization_scale


def normalize_elapsed_delay(
    *,
    arrival_time_s: int,
    observation_time_s: int,
    normalization_window_s: int,
) -> float:
    """Normalize an origin-visible wait duration for a RELEASE target.

    The non-negative projection makes the formula safe for a frame that
    precedes an arrival while keeping the configured time window as the sole
    scale.
    """

    _require_nonnegative_int("arrival_time_s", arrival_time_s)
    _require_nonnegative_int("observation_time_s", observation_time_s)
    _require_positive_int(
        "normalization_window_s",
        normalization_window_s,
    )
    return max(0, observation_time_s - arrival_time_s) / (
        normalization_window_s
    )


def release_policy_change(
    *,
    normalized_cross_return: float,
    previous_normalized_cross_return: float,
) -> float:
    """Project-defined local auxiliary target for RELEASE value change."""

    _require_finite(
        "normalized_cross_return",
        normalized_cross_return,
    )
    _require_finite(
        "previous_normalized_cross_return",
        previous_normalized_cross_return,
    )
    return (
        normalized_cross_return
        - previous_normalized_cross_return
    )


@dataclass(frozen=True, slots=True)
class EconomicProfitDelta:
    """The sole realized economic increment for one platform and frame.

    Decision shaping and lifecycle diagnostics deliberately do not appear
    here.  A zero-valued instance therefore represents WAIT, expiry, conflict,
    terminal-unserved, or an unresolved RELEASE without implying a loss.
    """

    local_net_utility: float = 0.0
    origin_cross_utility: float = 0.0
    serving_cross_utility: float = 0.0
    dropoff_operational_utility: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "local_net_utility",
            "origin_cross_utility",
            "serving_cross_utility",
            "dropoff_operational_utility",
        ):
            _require_finite(name, getattr(self, name))

    @property
    def total(self) -> float:
        return fsum(
            (
                self.local_net_utility,
                self.origin_cross_utility,
                self.serving_cross_utility,
                self.dropoff_operational_utility,
            )
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "local_net_utility": float(self.local_net_utility),
            "origin_cross_utility": float(self.origin_cross_utility),
            "serving_cross_utility": float(self.serving_cross_utility),
            "dropoff_operational_utility": float(
                self.dropoff_operational_utility
            ),
        }


def economic_profit_delta(
    ledger_delta: PlatformLedgerDelta,
) -> EconomicProfitDelta:
    """Project a ledger entry onto the four realized economic components."""

    if type(ledger_delta) is not PlatformLedgerDelta:
        raise TypeError("ledger_delta must be PlatformLedgerDelta")
    return EconomicProfitDelta(
        local_net_utility=ledger_delta.local_utility_amount,
        origin_cross_utility=ledger_delta.origin_cross_utility_amount,
        serving_cross_utility=ledger_delta.serving_cross_utility_amount,
        dropoff_operational_utility=(
            ledger_delta.dropoff_operational_utility_amount
        ),
    )


def economic_profit_from_breakdown(
    breakdown: PlatformProfitBreakdown,
) -> EconomicProfitDelta:
    """Read the same four components from a persisted report breakdown."""

    if type(breakdown) is not PlatformProfitBreakdown:
        raise TypeError("breakdown must be PlatformProfitBreakdown")
    return EconomicProfitDelta(
        local_net_utility=breakdown.local_utility_amount,
        origin_cross_utility=breakdown.origin_cross_utility_amount,
        serving_cross_utility=breakdown.serving_cross_utility_amount,
        dropoff_operational_utility=(
            breakdown.dropoff_operational_utility_amount
        ),
    )


def decision_outcome_score_total(
    ledger_delta: PlatformLedgerDelta,
) -> float:
    """Return diagnostic decision shaping; it is never economic profit."""

    return (
        ledger_delta.local_utility_amount
        + ledger_delta.origin_cross_utility_amount
        + ledger_delta.expiry_penalty_amount
        + ledger_delta.conflict_penalty_amount
        + ledger_delta.terminal_unserved_penalty_amount
    )


def decision_attributable_ledger_total(
    ledger_delta: PlatformLedgerDelta,
) -> float:
    """Deprecated compatibility alias for diagnostic decision scoring."""

    return decision_outcome_score_total(ledger_delta)


def platform_profit_breakdown(
    ledger_delta: PlatformLedgerDelta,
) -> PlatformProfitBreakdown:
    """Return the complete platform-profit components for one ledger delta."""
    return PlatformProfitBreakdown(
        local_utility_amount=ledger_delta.local_utility_amount,
        origin_cross_utility_amount=ledger_delta.origin_cross_utility_amount,
        serving_cross_utility_amount=ledger_delta.serving_cross_utility_amount,
        dropoff_operational_utility_amount=(
            ledger_delta.dropoff_operational_utility_amount
        ),
        expiry_penalty_amount=ledger_delta.expiry_penalty_amount,
        conflict_penalty_amount=ledger_delta.conflict_penalty_amount,
        terminal_unserved_penalty_amount=(
            ledger_delta.terminal_unserved_penalty_amount
        ),
    )


def nondecision_ledger_total(ledger_delta: PlatformLedgerDelta) -> float:
    """Serving/drop-off utility that must not be spread across DDQN actions."""
    return (
        ledger_delta.serving_cross_utility_amount
        + ledger_delta.dropoff_operational_utility_amount
    )


def settled_batch_revenue(ledger_delta: PlatformLedgerDelta) -> float:
    """Return the frame's realized economic total, never diagnostics."""

    return economic_profit_delta(ledger_delta).total


def platform_profit_total(
    breakdown: PlatformProfitBreakdown,
) -> float:
    """Deprecated name for the authoritative realized economic total."""

    return economic_profit_from_breakdown(breakdown).total


def add_platform_profit_breakdowns(
    left: PlatformProfitBreakdown,
    right: PlatformProfitBreakdown,
) -> PlatformProfitBreakdown:
    """Add two complete breakdowns without losing component identity."""
    left_values = left.to_dict()
    right_values = right.to_dict()
    return PlatformProfitBreakdown(
        **{
            name: fsum((left_values[name], right_values[name]))
            for name in left_values
        }
    )


def platform_ledger_total(ledger_delta: PlatformLedgerDelta) -> float:
    return platform_profit_total(
        platform_profit_breakdown(ledger_delta)
    )


def _validate_bid_public_inputs(
    *,
    basic_fare_amount: float,
    revenue_sharing_ratio: float,
    parcel_fare_amount: float,
    public_historical_quality_score: float,
) -> None:
    _require_nonnegative("basic_fare_amount", basic_fare_amount)
    _require_probability("revenue_sharing_ratio", revenue_sharing_ratio)
    _require_nonnegative("parcel_fare_amount", parcel_fare_amount)
    _require_probability(
        "public_historical_quality_score",
        public_historical_quality_score,
    )


def _require_finite(name: str, value: float) -> None:
    if not isfinite(float(value)):
        raise ValueError(f"{name} must be finite")


def _require_nonnegative(name: str, value: float) -> None:
    _require_finite(name, value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _require_positive(name: str, value: float) -> None:
    _require_finite(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _require_probability(name: str, value: float) -> None:
    _require_finite(name, value)
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")


def _require_nonnegative_int(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _require_positive_int(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
