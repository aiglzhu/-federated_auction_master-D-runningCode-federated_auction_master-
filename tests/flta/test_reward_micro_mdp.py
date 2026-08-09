from __future__ import annotations

from dataclasses import replace

import pytest

import utility
from config import ExperimentConfig


def test_default_wait_penalty_removes_discounted_terminal_delay_arbitrage() -> None:
    config = ExperimentConfig()
    immediate_terminal = utility.discounted_wait_then_terminal_return(
        wait_steps=0,
        wait_delay_penalty_amount=(
            config.reward.wait_delay_penalty_amount
        ),
        terminal_unserved_penalty_amount=(
            config.reward.terminal_unserved_penalty_amount
        ),
        gamma=config.ddqn.gamma,
    )

    assert config.to_snapshot_dict()["schema_version"] == 20
    assert config.reward.wait_delay_penalty_amount == -0.5
    for wait_steps in range(1, 101):
        delayed_terminal = utility.discounted_wait_then_terminal_return(
            wait_steps=wait_steps,
            wait_delay_penalty_amount=(
                config.reward.wait_delay_penalty_amount
            ),
            terminal_unserved_penalty_amount=(
                config.reward.terminal_unserved_penalty_amount
            ),
            gamma=config.ddqn.gamma,
        )
        assert delayed_terminal <= immediate_terminal + 1e-12


def test_config_rejects_wait_penalty_above_discount_safety_boundary() -> None:
    base = ExperimentConfig()
    invalid = replace(
        base,
        reward=replace(
            base.reward,
            wait_delay_penalty_amount=-0.49,
        ),
    )

    with pytest.raises(
        ValueError,
        match=r"wait.*penalty.*\(1 - gamma\).*terminal",
    ):
        invalid.validate()

    replace(
        base,
        reward=replace(
            base.reward,
            wait_delay_penalty_amount=-0.51,
        ),
    ).validate()
