"""Pure-function tests for the batch-shared opportunity-loss RL contract.

Covers spec update_0817 §29 items A, B, J, and the ``OriginRLLossEvent`` /
``DDQNConfig`` validation invariants.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from config import DDQNConfig
from env.Domain import (
    CrossEconomicTerms,
    OriginRLLossEvent,
    RLLossEventType,
)
from utility import (
    batch_opportunity_loss,
    cross_opportunity_loss,
    cross_origin_utility,
    double_dqn_target,
    local_net_utility,
    local_opportunity_loss,
    travel_cost,
    unserved_fare_loss,
)


def test_local_opportunity_loss_equals_profit_minus_fare() -> None:
    """§29 A: fare=15, local cost=3 -> profit 12, reward -3."""
    fare = 15.0
    cost = 3.0
    profit = local_net_utility(fare, extra_distance_km=3.0, cost_per_km=1.0)
    reward = local_opportunity_loss(travel_cost(3.0, 1.0))

    assert profit == pytest.approx(12.0)
    assert reward == pytest.approx(-3.0)
    assert profit - fare == pytest.approx(reward)


def test_cross_opportunity_loss_equals_profit_minus_fare() -> None:
    """§29 A: fare=15, payment=5 -> profit 10, reward -5."""
    fare = 15.0
    payment = 5.0
    terms = CrossEconomicTerms(
        fare_amount=fare,
        payment_amount=payment,
        travel_cost_amount=2.0,
        winner_bid_amount=4.0,
        contract_version="reverse-vickrey-v1",
    )
    profit = cross_origin_utility(terms)
    reward = cross_opportunity_loss(payment)

    assert profit == pytest.approx(10.0)
    assert reward == pytest.approx(-5.0)
    assert profit - fare == pytest.approx(reward)


def test_unserved_fare_loss_equals_zero_profit_minus_fare() -> None:
    """§29 A: failed fare=15 -> economic profit 0, reward -15."""
    fare = 15.0
    reward = unserved_fare_loss(fare)
    assert reward == pytest.approx(-15.0)
    assert 0.0 - fare == pytest.approx(reward)


def test_wait_has_zero_immediate_opportunity_loss() -> None:
    """§29 A: WAIT contributes no term, so an empty batch loss is zero."""
    assert batch_opportunity_loss([], [], [], [], []) == 0.0


def test_batch_opportunity_loss_sums_components() -> None:
    total = batch_opportunity_loss(
        local_fares=[15.0],
        local_costs=[3.0, 1.0],
        payments=[5.0],
        lost_fares=[],
        serving_costs=[2.0],
    )
    # v5-exp0: expiry contributes nothing, so lost_fares is passed empty.
    assert total == pytest.approx(15.0 - (3.0 + 1.0) - 5.0 - 2.0)


def test_opportunity_loss_helpers_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        local_opportunity_loss(-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        cross_opportunity_loss(-1.0)
    with pytest.raises(ValueError, match="positive"):
        unserved_fare_loss(0.0)
    with pytest.raises(ValueError, match="positive"):
        unserved_fare_loss(-1.0)


def _target_tensors() -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    reward = torch.tensor((1.0, -3.0))
    done = torch.tensor((False, True))
    online = torch.tensor(((3.0, 2.0, 1.0), (0.0, 0.0, 0.0)))
    target = torch.tensor(((8.0, 7.0, 6.0), (9.0, 9.0, 9.0)))
    mask = torch.tensor(((True, True, True), (False, False, False)))
    return reward, done, online, target, mask


def test_double_dqn_target_gamma_one_returns_reward_plus_bootstrap() -> None:
    """Fallback contract fixes gamma=1.0: target = reward + bootstrap."""
    reward, done, online, target, mask = _target_tensors()
    result = double_dqn_target(
        reward=reward,
        done=done,
        gamma=1.0,
        online_next_q=online,
        target_next_q=target,
        next_action_mask=mask,
    )
    # Row 0: reward 1.0 + argmax target 8.0 = 9.0.
    # Row 1: terminal, bootstrap zeroed -> reward -3.0.
    assert torch.allclose(result, torch.tensor((9.0, -3.0)))


def test_double_dqn_target_rejects_any_gamma_but_one() -> None:
    """gamma != 1.0 is rejected (0.95 and 0.99 included)."""
    reward, done, online, target, mask = _target_tensors()
    for gamma in (0.95, 0.99):
        with pytest.raises(ValueError, match="gamma"):
            double_dqn_target(
                reward=reward,
                done=done,
                gamma=gamma,
                online_next_q=online,
                target_next_q=target,
                next_action_mask=mask,
            )


def test_double_dqn_target_rejects_gamma_above_one() -> None:
    """gamma > 1.0 is rejected by the target."""
    reward, done, online, target, mask = _target_tensors()
    with pytest.raises(ValueError, match="gamma"):
        double_dqn_target(
            reward=reward,
            done=done,
            gamma=1.0001,
            online_next_q=online,
            target_next_q=target,
            next_action_mask=mask,
        )


def test_ddqn_config_requires_unit_gamma() -> None:
    """The fallback DDQN config accepts only gamma == 1.0."""
    replace(DDQNConfig(), gamma=1.0).validate()
    for gamma in (0.95, 0.99, 1.0001):
        with pytest.raises(ValueError, match="gamma"):
            replace(DDQNConfig(), gamma=gamma).validate()


def test_origin_rl_loss_event_rejects_positive_amount() -> None:
    with pytest.raises(ValueError, match="non-positive"):
        OriginRLLossEvent(
            parcel_id="p1",
            origin_platform_id="P1",
            event_type=RLLossEventType.UNSERVED_FARE_LOSS,
            raw_amount=5.0,
            resolved_time_s=0,
        )


def test_non_payment_event_cannot_carry_assignment() -> None:
    with pytest.raises(ValueError, match="assignment"):
        OriginRLLossEvent(
            parcel_id="p1",
            origin_platform_id="P1",
            event_type=RLLossEventType.LOCAL_EXECUTION_COST,
            raw_amount=-3.0,
            resolved_time_s=0,
            fare_amount=15.0,
            assignment_id="a1",
        )
    # A payment event is the only type allowed (and required) to name one.
    with pytest.raises(ValueError, match="assignment"):
        OriginRLLossEvent(
            parcel_id="p1",
            origin_platform_id="P1",
            event_type=RLLossEventType.CROSS_PAYMENT,
            raw_amount=-5.0,
            resolved_time_s=0,
        )


def test_origin_rl_loss_event_enforces_fare_amount_rules() -> None:
    """LOCAL requires a positive frozen fare; non-LOCAL cannot carry one."""
    with pytest.raises(ValueError, match="fare"):
        OriginRLLossEvent(
            parcel_id="p1",
            origin_platform_id="P1",
            event_type=RLLossEventType.LOCAL_EXECUTION_COST,
            raw_amount=-3.0,
            resolved_time_s=0,
        )
    with pytest.raises(ValueError, match="positive"):
        OriginRLLossEvent(
            parcel_id="p1",
            origin_platform_id="P1",
            event_type=RLLossEventType.LOCAL_EXECUTION_COST,
            raw_amount=-3.0,
            resolved_time_s=0,
            fare_amount=0.0,
        )
    with pytest.raises(ValueError, match="fare"):
        OriginRLLossEvent(
            parcel_id="p1",
            origin_platform_id="P1",
            event_type=RLLossEventType.UNSERVED_FARE_LOSS,
            raw_amount=-15.0,
            resolved_time_s=0,
            fare_amount=15.0,
        )
