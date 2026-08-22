from __future__ import annotations

from types import SimpleNamespace

import pytest

from training.Experiment import (
    _checkpoint_source_platform,
    _load_checkpoint_weights_by_platform_cycle,
)


class _NetworkProbe:
    def __init__(self) -> None:
        self.loaded = None
        self.requires_grad = None
        self.eval_called = False

    def load_state_dict(self, state) -> None:
        self.loaded = state

    def requires_grad_(self, enabled: bool) -> None:
        self.requires_grad = enabled

    def eval(self) -> None:
        self.eval_called = True


def _agent_probe():
    return SimpleNamespace(
        online_network=_NetworkProbe(),
        target_network=_NetworkProbe(),
    )


def test_checkpoint_platform_cycle_is_one_based_modulo_four() -> None:
    assert {
        platform_id: _checkpoint_source_platform(platform_id)
        for platform_id in ("P1", "P4", "P5", "P9", "P16")
    } == {
        "P1": "P1",
        "P4": "P4",
        "P5": "P1",
        "P9": "P1",
        "P16": "P4",
    }
    with pytest.raises(ValueError, match="P<number>"):
        _checkpoint_source_platform("platform-1")


def test_weights_only_loader_reuses_ddqn_and_federated_model_slots() -> None:
    agents = {"P5": _agent_probe(), "P10": _agent_probe()}
    clients = {
        platform_id: SimpleNamespace(behavior_network=_NetworkProbe())
        for platform_id in agents
    }
    checkpoint = SimpleNamespace(
        ddqn_states_by_platform={
            "P1": {"online_network": "online-1", "target_network": "target-1"},
            "P2": {"online_network": "online-2", "target_network": "target-2"},
        },
        federated_clients_by_platform={
            "P1": SimpleNamespace(behavior_network_state="federated-1"),
            "P2": SimpleNamespace(behavior_network_state="federated-2"),
        },
    )

    _load_checkpoint_weights_by_platform_cycle(
        checkpoint=checkpoint,
        agents=agents,
        federated_clients=clients,
    )

    assert agents["P5"].online_network.loaded == "online-1"
    assert agents["P10"].online_network.loaded == "online-2"
    assert agents["P5"].target_network.loaded == "target-1"
    assert agents["P5"].target_network.requires_grad is False
    assert agents["P5"].target_network.eval_called
    assert clients["P5"].behavior_network.loaded == "federated-1"
    assert clients["P10"].behavior_network.loaded == "federated-2"
    assert clients["P5"].behavior_network.eval_called
