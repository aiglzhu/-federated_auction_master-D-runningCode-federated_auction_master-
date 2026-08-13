"""Lean regression tests for item-level DDQN credit contracts."""

from __future__ import annotations

from torch import nn

from config import DDQNConfig
from flta.DDQN import PrivateQNetwork


def test_private_q_input_matches_configured_state_dimensions() -> None:
    config = DDQNConfig()
    network = PrivateQNetwork(config)
    first_linear = next(
        layer
        for layer in network.hidden_layers
        if isinstance(layer, nn.Linear)
    )

    assert first_linear.in_features == (
        config.local_feature_dim
        + config.release_history_dim
        + config.federated_embedding_dim
    )
