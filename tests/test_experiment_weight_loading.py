from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from artifact_schema import MECHANISM_LINEAGE
from training.Experiment import (
    CheckpointLoadMode,
    _load_runtime_checkpoint,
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
    checkpoint = {
        "ddqn_states_by_platform": {
            "P1": {"online_network": "online-1", "target_network": "target-1"},
            "P2": {"online_network": "online-2", "target_network": "target-2"},
        },
        "federated_behavior_networks_by_platform": {
            "P1": {"behavior": "federated-1"},
            "P2": {"behavior": "federated-2"},
        },
    }

    # The helper only indexes the source slot; the probes do not require real
    # tensors for this focused platform-cycle contract test.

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
    assert clients["P5"].behavior_network.loaded == {"behavior": "federated-1"}
    assert clients["P10"].behavior_network.loaded == {"behavior": "federated-2"}
    assert clients["P5"].behavior_network.eval_called


def test_weights_only_runtime_loader_uses_safe_tensor_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tensor = torch.zeros(1)
    artifact = {
        "schema_version": 1,
        "kind": "flta_tensor_weights",
        "mechanism_lineage": MECHANISM_LINEAGE,
        "source_checkpoint_schema_version": 10,
        "ddqn_states_by_platform": {
            platform_id: {
                "online_network": {"weight": tensor},
                "target_network": {"weight": tensor},
            }
            for platform_id in ("P1", "P2", "P3", "P4")
        },
        "federated_behavior_networks_by_platform": {
            platform_id: {"weight": tensor}
            for platform_id in ("P1", "P2", "P3", "P4")
        },
    }
    path = tmp_path / "weights.pt"
    torch.save(artifact, path)

    def fail_full_loader(_path: Path):
        pytest.fail("weights-only loading called the full checkpoint loader")

    monkeypatch.setattr(
        "training.Experiment.MultiPlatformTrainer.load_checkpoint_file",
        fail_full_loader,
    )
    loaded = _load_runtime_checkpoint(path, CheckpointLoadMode.WEIGHTS_ONLY)

    assert set(loaded["ddqn_states_by_platform"]) == {"P1", "P2", "P3", "P4"}
    assert loaded["ddqn_states_by_platform"]["P1"]["online_network"][
        "weight"
    ].device.type == "cpu"

    artifact["mechanism_lineage"] = (
        "update-0817-batch-shared-opportunity-loss"
    )
    torch.save(artifact, path)
    with pytest.raises(ValueError, match="checkpoint rejected"):
        _load_runtime_checkpoint(path, CheckpointLoadMode.WEIGHTS_ONLY)

    artifact["mechanism_lineage"] = MECHANISM_LINEAGE
    artifact["source_checkpoint_schema_version"] = 9
    torch.save(artifact, path)
    with pytest.raises(
        ValueError,
        match="source checkpoint schema is invalid",
    ):
        _load_runtime_checkpoint(path, CheckpointLoadMode.WEIGHTS_ONLY)
